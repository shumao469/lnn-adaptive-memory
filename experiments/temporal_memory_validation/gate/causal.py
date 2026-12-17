"""Prospective causal Reacher diagnostics on fresh simulation scenes. CPU only."""
import os, sys, time, hashlib, importlib.util, json, traceback
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from bisect import bisect_left,bisect_right
from collections import deque
import ctypes
import msvcrt

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['LNN_WORKSPACE'])
OLD=ROOT/'reacher_gate'
SIM=ROOT/'adaptive_memory'
ALG=ROOT/'observer'
RUNTIME=Path(os.environ['LNN_OPERATOR_RUN'])
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 TEMP=str(HERE.parent/'tmp'),TMP=str(HERE.parent/'tmp'),PYTHONDONTWRITEBYTECODE='1')
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
DEV=tuple(range(97729001,97729013))
CAL=tuple(range(97729201,97729209))
TEST=tuple(range(97730001,97730065))
SEEDS=(8361001,8361002,8361003)
CELLS=tuple((r,d) for r in ('q_up','r_up') for d in (0,2,4,'jitter'))
GATES=('age','innovation','learned','huber_learned')
ARMS=(*GATES,'keep','skip_once','huber_full')
COUNTS=[len(DEV)*len(CELLS)*3,len(CAL)*len(CELLS)*3*len(GATES),len(TEST)*len(CELLS)*(3*(len(ARMS)-1)+1)]
TOTAL=sum(COUNTS)
START=time.monotonic()
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def now():return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')
def write(file,x,freeze=False):
    file=HERE/file
    if freeze and file.exists():
        if load(file)!=json.loads(json.dumps(x)): raise ValueError('Frozen artifact drift '+str(file))
        return
    tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    for retry in range(50):
        try:
            tmp.replace(file)
            return
        except PermissionError:time.sleep(.05)
    raise RuntimeError('Cannot publish '+str(file))
def status(stage,detail='',state='running'):
    elapsed=time.monotonic()-START
    n=progress['done']-progress['previous']
    eta=None if n<4 else round((TOTAL-progress['done'])*elapsed/n)
    write('status.json',dict(stage=stage,detail=detail,state=state,done=progress['done'],total=TOTAL,
           updated=now(),pid=os.getpid(),eta_s=0 if state=='complete' else eta,elapsed_s=round(elapsed,1)))
progress={'done':0,'previous':0}
def protocol():
    files=[Path(__file__),OLD/'run.py',OLD/'labels.jsonl',OLD/'gate_reacher.npz',OLD/'gate_calibration.json',
           ALG/'adaptive_observer.py',ALG/'outputs/protocol.json',ALG/'outputs/training_summary.json',
           *(ALG/f'outputs/adaptive_gain_{s}.pt' for s in SEEDS),
           *(SIM/f'{n}.py' for n in ('run','memory','reacher','run_reacher_margin','run_reacher_retest',
             'run_reacher_case','run_reacher_ff','reacher_retest_residual','reacher_retest_kalman',
             'reacher_accel_ff','factorial_model')),
           ROOT/'reacher_objectives/evaluate_objectives.py', ROOT/'reacher_baselines/run_baselines.py',
           *(RUNTIME/f'public_training_snapshot/scripts/{n}.py' for n in ('nc_robots','nc_stage2_classical')),
           RUNTIME/'public_training_snapshot/control/s3_20261110/public/training_environment.json',
           RUNTIME/'operator_train_reacher.npz']
    return dict(scope='Simulation only. New paired development diagnostics conditional on three trained observers and an old frozen ridge gate. No protected S3 data. DI prediction screen was inconclusive.',
        cells=CELLS,development=DEV,rate_check=CAL,evaluation=TEST,fits=SEEDS,arms=ARMS,stage_sizes=COUNTS,
        schedule='150 ticks of 20 ms. Q and R step per prior Reacher protocol. Primary: fixed delays 0/40/80 ms, shift 60. Stress: per-channel uniform gap 1..2 ticks, dropout 8%, uniform delay 1..3 ticks, shift uniform 48..72. All timing hidden from gate except delivered observations and their age.',
        controller='PD with reference acceleration feedforward, common velocity retention 0.70. Control is post-shift squared applied commanded torque integrated with dt, N² m² s. Tracking is fingertip RMSE in mm. Whole-trajectory writes and post-shift writes both recorded. All modes use every accepted observation for the KF.',
        policy='Learned score = negative predicted keep-minus-skip RMSE and squared-torque integral, each divided by its original development SD, summed. Age and innovation scores are negative packet age and negative standardized innovation norm. Scores ranked over 24 previous accepted events plus eight pooled DEV reference quantiles. Conditional uniform tie break. Write iff randomized fractional rank + 0.5*(0.5*past_count-past_writes) > 0.5. No access to change time, remaining events, condition or state truth. No end-of-series forced writes. Test weights frozen.',
        robust='Huber KF alone uses every observation and clips capture innovations at 2.5 sigma. Separate Huber+learned uses the same write rule on top of clipped updates. Write fractions refer to neural innovation increments only, not KF corrections or recurrent propagation.',
        future='Only physical exogenous generator and offline evaluation use switch. An extra single-write diagnostic skips accepted event 65 in an otherwise always-write rollout and contrasts full-postshift RMSE against keep. Frozen ridge sign compared with original training majority. Event 65 is fixed in advance and independent of the remaining event count.',
        calibration='Pooled reference ranks from all-write DEV; independent online CAL rate check before evaluation. Stop if a gated method deviates by over 2 percentage points in any full-episode calibration cell. No retuning. Report each observed rate. Actual rate match requires learned-reference difference <=2 pp in both full and post-shift epochs within each cell.',
        statistics='Average three fixed observer fits per scene. Paired t intervals with Bonferroni family 8 cells x 21 contrasts = 168 (two-sided family confidence 95%). Five references x tracking delta mm and 20% cost-margin residual J_learned-0.8J_ref, plus five cost deltas, three postshift rate deltas, absolute RMSE, prediction advantage and predicted-direction accuracy. Conditional on trained models, diagnostic only. Percent savings = ratio of mean costs. All failures reported. Incomplete action costs invalidate benefit checks.',
        thresholds='Diagnostics only. For each cell require no failures, upper bounds learned RMSE <=5 mm, tracking excess <=0.10 mm and 20% cost-margin residual <=0 vs age, innovation and Huber full, with gated rates matched. Prediction requires >=5 pp mean advantage vs original training constant and lower bound >0. Report all cells. No automatic promotion.',
        source_sha256={str(p):sha(p) for p in files},python=sys.executable)
def boot():
    global np,torch,base,prior,robust,params
    spec=importlib.util.spec_from_file_location('reacher_runner',OLD/'run.py')
    base=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=base
    spec.loader.exec_module(base)
    np=base.np
    torch=base.torch
    base.boot()
    prior=base.prior
    assert base.SEEDS==SEEDS and prior.reacher.HORIZON==150
    with np.load(OLD/'gate_reacher.npz') as archive:
        params={k:archive[k] for k in archive.files}
    for k,v in params.items():
        np.testing.assert_array_equal(v,load(OLD/'gate_calibration.json')['thresholds'][k])
    class Huber(base.nominal):
        def _assimilate(self,mean,covariance,measurements):
            clean={}
            for j,value in measurements.items():
                sd=np.sqrt(max(covariance[j,j]+self.r[j],1e-12))
                clean[j]=mean[j]+np.clip(value-mean[j],-2.5*sd,2.5*sd)
            return super()._assimilate(mean,covariance,clean)
    robust=Huber
def exogenous(scene,d,r):
    sim=prior.reacher
    if d!='jitter':
        return (*sim.exogenous(np,base.robots,scene,d,r),60)
    shift=int(np.random.default_rng([scene,4774]).integers(48,73))
    plant,sens=base.robots._episode_stream(scene)
    schedule=base.robots.Condition(gap_min=1,gap_max=2,delay_min=1,delay_max=3,dropout=.08,noise_sd=sim.NOISE_SD)
    sensor=base.robots.PositionPackets(sens,150,schedule)
    tape=np.zeros((150,2),np.float64)
    if r=='q_up':
        rng=np.random.default_rng(np.random.SeedSequence([scene,11721293]))
        tape[shift:]=rng.normal(0.,sim.TORQUE_SD,size=(150-shift,2))
    elif r=='r_up':
        sensor.acquisition=[{t:(arr,val*(sim.NOISE_MULTIPLIER if t>=shift else 1.)) for t,(arr,val) in chan.items()} for chan in sensor.acquisition]
    sensor.schedule_sha256=sim.sha(repr(sensor.acquisition).encode('ascii'))
    return plant,sensor,tape,sim.sha(tape.astype('<f8',copy=False).tobytes()),shift
def scores(x):
    pred=np.r_[1.,(x-params['mu'])/params['sd']]@params['weights']
    return dict(age=float(-x[0]),innovation=float(-x[1]),learned=float(-(pred/params['target_scale']).sum())),pred
class Causal:
    def __init__(self,model,mode,key,cal):
        self.model=model
        self.mode=mode
        self.rng=np.random.default_rng(key)
        self.cal=cal
        self.recent=deque(maxlen=24)
        self.events=[]
        self.writes=0
        self.scores=[]
        self.label=None
        self.feedback_flips=0
    def initial(self,n):return self.model.initial(n)
    def gated(self,*args):return self.model.gated(*args)
    def step(self,raw,kf,event,carry):
        mask=event[0,:2]>.5
        if not bool(mask.any()):
            self.events.append(None)
            return self.model.step(raw,kf,event,carry)
        z=event[0,2:4][mask].numpy()
        age=event[0,4:6][mask].numpy()
        hist=carry[2][0].numpy()
        feat=np.array([np.mean(age),np.linalg.norm(z),np.log(max(hist[0],.01)),np.log(max(hist[1],.01)),
                       hist[2],hist[3],np.linalg.norm(raw[0,9:11].numpy())],dtype=float)
        ranks,pred=scores(feat)
        n=len(self.scores)
        if n==64:
            self.label=dict(features=feat.tolist(),pred=pred.tolist(),tick=len(self.events))
        keep=True
        if self.mode in GATES:
            name='learned' if self.mode=='huber_learned' else self.mode
            value=ranks[name]
            ref=sorted([*self.recent,*self.cal[name]])
            lo,hi=bisect_left(ref,value),bisect_right(ref,value)
            rank=(lo+self.rng.random()*(hi-lo))/len(ref)
            keep=bool(rank+.50*(.50*n-self.writes)>.50)
            self.feedback_flips+=int(keep!=(rank>.50))
            self.recent.append(value)
        elif self.mode=='skip_once':keep=n!=64
        self.events.append(int(keep))
        self.scores.append(ranks)
        self.writes+=int(keep)
        if self.mode in GATES and abs(self.writes-.5*(n+1))>1.5:raise RuntimeError('Causal write discrepancy bound')
        result,new=self.model.step(raw,kf,event,carry)
        if not keep:
            null=event.clone()
            null[:,2:4]=0.
            _,skip=self.model.step(raw,kf,null,carry)
            new=(skip[0],*new[1:])
            result=torch.tanh(self.model.readout(new[0]))*self.model.residual_cap
        return result,new
def rollout(task):
    scene,r,d,seed,mode,cal=task
    if scene not in base.tables:
        base.tables.update(base.ff.build_tables(base.robots,base.plant,base.nomplant,[scene]))
    plant=base.ff.FeedforwardPlant(base.plant,base.tables[scene])
    sim=base.ff.speed.DiagnosticSimulator(plant,base.local,retention=.70)
    plant_seed,sensor,torque,torque_hash,shift=exogenous(scene,d,r)
    observer=(robust if mode.startswith('huber') else base.nominal)(sim.info)
    policy=None if mode=='huber_full' else Causal(base.models[seed],mode,[scene,seed,22771],cal)
    residual=prior.predictor(policy,observer) if policy else None
    sim.reset(plant_seed)
    ref=[sim.amplitudes.tolist(),sim.angular_frequency.tolist(),sim.phases.tolist()]
    key=digest([sim.state().tolist(),ref,sensor.schedule_sha256,torque_hash,shift])
    action=np.zeros(2)
    errors=[]
    actions=[]
    estimates=[]
    reason=None
    for t in range(150):
        state=sim.state()
        raw=base.robots._feature(sensor,t,state,sim.dt,action)
        estimate=observer(raw)
        if residual is not None:estimate+=residual(raw,estimate)
        if not np.isfinite(estimate).all():
            reason='nonfinite_estimate'
            break
        estimates.append((estimate-state).tolist())
        action=sim.command(estimate,t)
        sim.data.qfrc_applied[:]=0.
        sim.data.qfrc_applied[:2]=torque[t]
        sim.step(action,t+1)
        reason=sim.failure(sim.state())
        error=sim.tracking_error(sim.state())
        if not np.isfinite(error):reason=reason or 'nonfinite_tracking'
        errors.append(float(error) if not reason else float(base.robots._PENALTY['reacher']))
        actions.append(action)
        if reason:break
    post=np.array(actions).reshape(-1,2)[shift:]
    err=np.array(errors+[float(base.robots._PENALTY['reacher'])]*(150-len(errors)))
    dif=np.asarray(estimates).reshape(-1,4)[shift:]
    row=dict(scene=scene,regime=r,delay=d,fit=seed,mode=mode,shift=shift,key=key,failed=bool(reason),reason=reason,
        n_action=len(actions),tracking_mm=float(1000*np.sqrt(np.mean(np.square(err[shift:])))),
        torque_cost=float(np.square(post).sum()*sim.dt),
        saturation=float((np.abs(post)>=sim.limit).any(axis=1).sum()/max(1,len(post))),
        joint_position_rmse=float(np.sqrt(np.mean(np.square(dif[:,:2])))) if len(dif) else None,
        joint_velocity_rmse=float(np.sqrt(np.mean(np.square(dif[:,2:])))) if len(dif) else None)
    if policy:
        seq=[t for t,i in enumerate(policy.events) if i is not None]
        postseq=[t for t in seq if t>=shift]
        row.update(events=len(seq),writes=policy.writes,post_events=len(postseq),
                   post_writes=sum(policy.events[t] for t in postseq),flips=policy.feedback_flips,
                   action_log=''.join('.' if t is None else str(t) for t in policy.events))
        if mode in ('keep','skip_once'):row['label']=policy.label
        if mode=='collect':row['scores']=policy.scores
    return row
def constant():
    fit={base.key(r):r for r in base.readrows('labels.jsonl')}
    directions=[]
    for k,r in fit.items():
        if k[-1]=='keep':
            y=fit[(*k[:-1],'skip_once')]
            directions.append(r['metrics']['tracking_rmse']<y['metrics']['tracking_rmse'])
    assert len(directions)==288
    return bool(sum(directions)>len(directions)/2)
def stats(rows,majority):
    from scipy.stats import t
    # All intervals are conditional on the three existing fits. Scenes are the units.
    crit=float(t.ppf(1-.025/(len(CELLS)*21),len(TEST)-1))
    def ci(x):
        x=np.asarray(x,dtype=float)
        assert x.shape==(len(TEST),)
        centre=float(x.mean())
        width=float(crit*x.std(ddof=1)/np.sqrt(len(TEST)))
        return dict(mean=centre,lo=centre-width,hi=centre+width)
    result=dict(family_size=168,confidence=.95,method='two-sided Bonferroni paired t across 64 scenes, fixed fits averaged within each scene',
                prediction_training_constant_improves=majority,conditions={},failure_count=sum(x['failed'] for x in rows))
    for r,d in CELLS:
        by={(x['scene'],x['fit'],x['mode']):x for x in rows if (x['regime'],x['delay'])==(r,d)}
        assert len(by)==len(TEST)*19
        def item(scene,seed,mode):return by[scene,None if mode=='huber_full' else seed,mode]
        def array(mode,fn):return np.array([[fn(item(c,s,mode)) for s in SEEDS] for c in TEST],float).mean(1)
        def rate(a,post=False):
            p='post_' if post else ''
            return 100*a[p+'writes']/max(1,a[p+'events'])
        complete=True
        labels=[]
        for c in TEST:
            scene_values=[]
            for s in SEEDS:
                group=[item(c,s,m) for m in ARMS]
                assert len({x['key'] for x in group})==1
                if not any(x['failed'] for x in group):
                    assert len({x['events'] for x in group if x['mode']!='huber_full'})==1
                a,b=item(c,s,'keep'),item(c,s,'skip_once')
                if a['failed'] or b['failed'] or a['label'] is None:
                    complete=False
                    continue
                assert a['label']==b['label'] and a['writes']-b['writes']==1
                truth=a['tracking_mm']<b['tracking_mm']
                pred=a['label']['pred'][0]<0.
                scene_values.append([int(pred==truth),int(majority==truth),int(truth),int(pred)])
            if len(scene_values)==3:labels.append(np.mean(scene_values,0))
        cell={'failures':sum(x['failed'] for x in by.values()),'arms':{},'paired':{},'single_write':dict(complete=complete)}
        if complete:
            x=np.array(labels)*100
            adv=ci(x[:,0]-x[:,1])
            cell['single_write'].update(accuracy_pct=ci(x[:,0]),baseline_pct=float(x[:,1].mean()),gain_pp=adv,
               observed_improvement_pct=float(x[:,2].mean()),predicted_improvement_pct=float(x[:,3].mean()),
               screen=bool(adv['mean']>=5 and adv['lo']>0))
        else:cell['single_write']['screen']=False
        for m in ARMS:
            group=[q for q in by.values() if q['mode']==m]
            z={k:float(np.mean([a[k] for a in group if a[k] is not None])) if any(a[k] is not None for a in group) else None
               for k in ('tracking_mm','torque_cost','saturation','joint_position_rmse','joint_velocity_rmse')}
            z.update(n=len(group),failed=sum(q['failed'] for q in group))
            if m!='huber_full':
                z['write_pct']=float(array(m,rate).mean())
                z['post_write_pct']=float(array(m,lambda a:rate(a,True)).mean())
                z['rate_feedback_flip_pct']=100*sum(q['flips'] for q in group)/max(1,sum(q['events'] for q in group))
            cell['arms'][m]=z
        learned=array('learned',lambda a:a['tracking_mm'])
        cost=array('learned',lambda a:a['torque_cost'])
        absval=ci(learned)
        cell['absolute_rmse_mm']=absval
        for m in ('age','innovation','huber_full','huber_learned','keep'):
            tracking=ci(learned-array(m,lambda a:a['tracking_mm']))
            j=array(m,lambda a:a['torque_cost'])
            delta=ci(cost-j)
            margin=ci(cost-.80*j)
            pair=dict(learned_minus_ref_tracking_mm=tracking,learned_minus_ref_cost=delta,
                  cost_minus_80pct_reference=margin,mean_saving_pct=float(100*(1-cost.mean()/j.mean())) if j.mean()>0 else None)
            match=True
            if m in GATES:
                post=ci(array('learned',lambda a:rate(a,True))-array(m,lambda a:rate(a,True)))
                full=float((array('learned',rate)-array(m,rate)).mean())
                match=bool(abs(post['mean'])<=2 and abs(full)<=2)
                pair.update(full_write_delta_pp=full,post_write_delta_pp=post,rate_match=match)
            pair['performance_screen']=bool(match and not cell['failures'] and absval['hi']<=5 and tracking['hi']<=.1 and margin['hi']<=0.)
            cell['paired'][m]=pair
        cell['joint_screen']=all(cell['paired'][m]['performance_screen'] for m in ('age','innovation','huber_full'))
        result['conditions'][r+'_'+(str(20*d)+'ms' if d!='jitter' else 'jitter')]=cell
    result['prediction_cells_passed']=sum(z['single_write']['screen'] for z in result['conditions'].values())
    result['joint_cells_passed']=sum(z['joint_screen'] for z in result['conditions'].values())
    result['rate_cells_passed']=sum(all(z['paired'][m]['rate_match'] for m in ('age','innovation','huber_learned')) for z in result['conditions'].values())
    return result
def run_stage(pool,stage,tasks):
    path=HERE/(stage+'.jsonl')
    completed=[]
    if path.exists():
        with path.open('rb+') as file:
            while True:
                pos=file.tell()
                line=file.readline()
                if not line:break
                if not line.endswith(b'\n'):
                    file.truncate(pos)
                    break
                completed.append(json.loads(line))
    keys=lambda row:(row['scene'],row['regime'],row['delay'],row['fit'],row['mode'])
    for i,row in enumerate(completed):assert keys(row)==tasks[i][:5]
    before=progress['done']
    progress['previous']+=len(completed)
    progress['done']+=len(completed)
    status(stage,'Starting paired rollouts')
    with path.open('a',encoding='utf-8',buffering=1) as f:
        for row in pool.map(rollout,tasks[len(completed):],chunksize=2):
            if keys(row)!=tasks[len(completed)][:5]:raise RuntimeError('Rollout key mismatch')
            f.write(json.dumps(row,allow_nan=False)+'\n')
            completed.append(row)
            progress['done']=before+len(completed)
            if len(completed)%4==0 or len(completed)==len(tasks):
                status(stage,f"{len(completed)}/{len(tasks)} · {row['regime']} · {row['mode']}")
    assert len(completed)==len(tasks)
    return completed
def tasks(bank,modes,cal):
    return [(c,r,d,s,m,cal) for c in bank for r,d in CELLS for m in modes for s in ((None,) if m=='huber_full' else SEEDS)]
def probe():
    boot()
    start=time.monotonic()
    scene=97728000
    old=base.run_task(('r_up',4,scene,SEEDS[0],'keep',None))
    new=rollout((scene,'r_up',4,SEEDS[0],'keep',None))
    np.testing.assert_allclose(new['tracking_mm'],old['metrics']['tracking_rmse']*1000,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(new['torque_cost'],old['metrics']['control_energy'],atol=1e-10,rtol=1e-10)
    huber=base.robust_task(('q_up',2,scene))
    new=rollout((scene,'q_up',2,None,'huber_full',None))
    np.testing.assert_allclose(new['tracking_mm'],huber['metrics']['tracking_rmse']*1000,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(new['torque_cost'],huber['metrics']['control_energy'],atol=1e-10,rtol=1e-10)
    cal={k:[0.]*8 for k in ('age','innovation','learned')}
    rows=[rollout((scene,'r_up','jitter',SEEDS[0],m,cal)) for m in (*GATES,'keep','skip_once')]
    assert rows[-1]['label']==rows[-2]['label'] and len({v['key'] for v in rows})==1 and not any(v['failed'] for v in rows)
    assert all(abs(v['writes']-.5*v['events'])<=1.5 for v in rows[:4])
    report={'preflight_scene':scene,'old_and_new_agree':True,'jitter_events':rows[0]['events'],'n_rollouts':10,'elapsed_s':round(time.monotonic()-start,3)}
    print(json.dumps(report),flush=True)
    write('probe.json',report)
def main():
    global np,START
    status('preflight','Check frozen source hashes and legacy rollout parity')
    probe()
    assert len(set((*DEV,*CAL,*TEST)))==len(DEV)+len(CAL)+len(TEST)
    old=load(OLD/'protocol.json')
    assert not set((*DEV,*CAL,*TEST)).intersection(old['development_scenarios']+load(OLD/'gate_calibration.json')['online_calibration_scenarios']+old['evaluation_scenarios'])
    plan=protocol()
    write('protocol.json',plan,True)
    write('frozen.json',dict(utc=load(HERE/'frozen.json')['utc'] if (HERE/'frozen.json').exists() else now(),protocol_sha256=sha(HERE/'protocol.json')),True)
    with ProcessPoolExecutor(max_workers=2,initializer=boot) as pool:
        START=time.monotonic()
        obs=run_stage(pool,'development',tasks(DEV,('collect',),None))
        if any(r['failed'] for r in obs):raise RuntimeError('Calibration failures')
        q=[(i+.5)/8 for i in range(8)]
        ranks={k:np.quantile([v[k] for a in obs for v in a['scores']],q).tolist() for k in ('age','innovation','learned')}
        write('rank_reference.json',ranks,True)
        check=run_stage(pool,'online_rate_check',tasks(CAL,GATES,ranks))
        checks={}
        for r,d in CELLS:
            for m in GATES:
                sub=[z for z in check if (z['regime'],z['delay'],z['mode'])==(r,d,m)]
                checks[f'{r}_{d}_{m}']=float(100*np.mean([z['writes']/max(1,z['events']) for z in sub]))
        passed=all(abs(v-50)<=2. for v in checks.values()) and not any(z['failed'] for z in check)
        majority=constant()
        lock=dict(protocol_sha256=sha(HERE/'protocol.json'),rank_reference_sha256=sha(HERE/'rank_reference.json'),
               online_rate_check_sha256=sha(HERE/'online_rate_check.jsonl'),development_sha256=sha(HERE/'development.jsonl'),
               rates_pct=checks,pass_calibration=passed,training_majority_improves=majority,
               locked_time=load(HERE/'evaluation_lock.json')['locked_time'] if (HERE/'evaluation_lock.json').exists() else now())
        write('evaluation_lock.json',lock,True)
        if not passed:
            status('online_rate_check','Calibration exceeds preset rate deviation or a rollout failed','blocked')
            return
        assert plan==protocol() and load(HERE/'frozen.json')['protocol_sha256']==sha(HERE/'protocol.json')
        rows=run_stage(pool,'evaluation',tasks(TEST,ARMS,ranks))
    status('analysis','Paired simultaneous intervals')
    assert progress['done']==TOTAL
    result=stats(rows,majority)
    assert plan==protocol()
    result.update(lock_sha256=sha(HERE/'evaluation_lock.json'),rows_sha256=sha(HERE/'evaluation.jsonl'),completed_at=now())
    write('summary.json',result,True)
    status('analysis',f"{result['rate_cells_passed']}/8 rate-matched, {result['prediction_cells_passed']}/8 prediction, {result['joint_cells_passed']}/8 joint, {result['failure_count']} failed runs",'complete')
if __name__=='__main__':
    with (HERE/'worker.lock').open('ab+') as key:
        key.seek(0)
        msvcrt.locking(key.fileno(),msvcrt.LK_NBLCK,1)
        if (HERE/'summary.json').exists() and load(HERE/'status.json')['state']=='complete':
            print('Run already complete')
        else:
            try:main()
            except Exception as exc:
                traceback.print_exc()
                status('exception',repr(exc),'failed')
                raise

