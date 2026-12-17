# Executed by launcher.py after dependencies are ready.
import itertools
import platform
from functools import partial
sources=[ROOT/p for p in ('study.py','launcher.py','model.py','analysis.py')]
sources += [src/p for p in ('cartpole_interface.py','cartpole_kalman_baselines.py','cartpole_innovation.py',
          'cartpole_neural_train.py','cartpole_kalman_validation.py','cartpole_gain_model.py','cartpole_kalman_validation_protocol.json')]
sources += [Path(robot.__file__),Path(sys.modules['nc_stage2_classical'].__file__)]
prior=json.loads((src/'cartpole_kalman_validation_protocol.json').read_bytes())
assert all(sha(src/k)==v for k,v in prior['source_sha256'].items())
splits={name:list(range(base,base+n)) for name,base,n in
        [('train',38061001,144),('tune',38062001,36),('development',38063001,36),('validation',38064001,128)]}
flat=sum(splits.values(),[])
assert len(set(flat))==len(flat) and not set(flat)&set(prior['evaluation_scenes'])
baseplan=dict(scope='Cart-pole simulation development and conditional new-scene check. Fixed neural fits. Separate from the protected S3 experiment.',
    source_hashes={str(f):sha(f) for f in sources},python=platform.python_version(),torch_version=str(torch.__version__),
    numpy_version=np.__version__,mujoco_version=mujoco.__version__,scipy_version=scipy.__version__,
    splits=splits,conditions=prior['conditions'],fits=[21,22,23],candidate='gated',
    strategies=['continuous','physics','gated'],gain_arms=['fixed','adaptive'],
    observer='Nominal delayed Kalman plus bias-free odd 16-state recurrent correction. Common 200 ms propagation. Fixed learned per-channel gain or adaptive gain from observed age, availability, fast and slow innovation power, and lagged product. No Q/R labels, switch time, future events, ground truth, or actuator constant at inference. Bounded residual caps [0.02 m,0.02 rad,0.15 m/s,0.20 rad/s]. Gated models also have a distinct shared-architecture sigmoid readout gate in both write-gain arms.',
    strategies_source='Adaptation of Grokking/grokking_six/run.py physics and gated_adaptive ideas for a cart-pole local LQR observer. This protocol does not infer delayed generalization.',
    training='Training and tuning each balance all 12 cells using distinct scenario IDs and nominal KF-driven trajectories. State NMSE normalized by train RMS of the KF error, plus 0.5 LQR force mismatch and 0.02 residual penalty. Physics and gated add 0.2 trapezoidal position-velocity loss (both degrees of freedom). 120 AdamW steps, lr 0.003, weight decay 0.01, batch 24 entire trajectories with replacement, fixed initialization and batches within fit. Minimum common tuning loss (without kinematics) over steps 0,10,...,120. No checkpoint changes after tuning.',
    pairing='Same exogenous tape and initial state RNG per condition and seed; observers control their own trajectories. MuJoCo step cost integrates squared applied force. Decision period 40 ms for 120 ticks, Q force SD 0.125 to 0.5 N or R measurement SD 0.001 to 0.004 m/rad at tick 40, 0/40/80 ms observation delay, 0/80 ms actuator lag.',
    screening='Development only. Gated adaptive is the sole prospective candidate, fixed before training. Advance only if all predefined point-estimate targets hold vs both comparators and no rollouts fail. This screen cannot establish validation. No fallback model, endpoint or condition selection.',
    primary='Validation only. Gated adaptive against adaptive-Q and Huber Kalman. Equal weighting over three fits then 12 conditions per scene. Saving as 1 - mean cost / comparator cost per cell. Scene-level Student t, Bonferroni one-sided alpha=.05/8 for four endpoints and two references. Conservative upper bound for failure excess by exact upper Clopper-Pearson on adverse-only event in any paired cell within a scene. Any failure censors effort and blocks release.',
    mechanism='Within each training rule, contrast adaptive minus fixed integrated squared force in Q-up minus same contrast in R-up. More negative favours Q sensitivity. Secondary family Bonferroni two-sided 95 percent over three development rules or one validation rule. Cell and actuator breakdown descriptive, no gate. No claim of universal effect.',
    expected_validation_rollouts=128*12*8,expected_development_rollouts=36*12*20, practical_thresholds=prior['practical_thresholds'])
if (ROOT/'plan.json').exists():
    plan=json.loads((ROOT/'plan.json').read_bytes())
    assert {k:v for k,v in plan.items() if k!='frozen'}==baseplan, 'changed plan or sources'
else:
    plan=dict(frozen=now(),**baseplan)
    save('plan.json',plan)
planhash=sha(ROOT/'plan.json')
def verify():
    assert planhash==sha(ROOT/'plan.json')
    assert all(sha(k)==v for k,v in plan['source_hashes'].items()),'modified sources'
def timed(stage,n,N,beg,detail,offset=0):
    dt=time.monotonic()-beg
    eta=round(dt*(N-n)/(n-offset),1) if n>offset else None
    status(stage,n,N,detail,eta)
def fitdata():
    out=ROOT/'data.npz'
    if not out.exists():
        t0=time.monotonic()
        rows=[]
        for i,seed in enumerate(splits['train']+splits['tune']):
            timed('data',i,180,t0,'采集名义 Kalman 轨迹，训练与调参场景互斥')
            rows.append(teacher.data(seed,i))
        with open(ROOT/'data.pending','wb') as f:
            np.savez_compressed(f,k=np.stack([r[0] for r in rows]),e=np.stack([r[1] for r in rows]),
                y=np.stack([r[2] for r in rows]),tape=np.array([r[3] for r in rows]))
        os.replace(ROOT/'data.pending',out)
    with np.load(out) as data:
        k,e,y=[torch.as_tensor(data[key],dtype=torch.float32) for key in ('k','e','y')]
    assert k.shape==(180,120,4) and e.shape==(180,120,6)
    z,c=model.preprocess(e)
    scale=(y[:144]-k[:144]).square().mean((0,1)).sqrt().clamp(min=1e-5)
    lqr=torch.tensor(robot._pendulum_gain()[0].ravel(),dtype=torch.float32)
    return (z,c,k,y),e,scale,lqr
def fitall():
    dataset,e,scale,lqr=fitdata()
    arms=list(itertools.product(plan['strategies'],plan['gain_arms'],plan['fits']))
    begin=time.monotonic()
    stats=[]
    for j,(s,a,seed) in enumerate(arms):
        filename=f'{s}_{a}_{seed}.pt'
        torch.manual_seed(seed)
        m=model.Observer(a=='adaptive',s=='gated')
        random=torch.Generator().manual_seed(seed+9911)
        opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
        best=float('inf')
        curve=[]
        for step in range(121):
            if step%10==0:
                timed('train',j*120+step,2160,begin,f'训练第 {j+1}/18 组 · {s} / {a} / seed {seed}')
                with torch.no_grad():
                    _,dev=model.objective(m,*[arr[144:] for arr in dataset],scale,lqr,False)
                    assert torch.isfinite(dev)
                    curve.append([step,float(dev)])
                    if float(dev)<best:
                        best=float(dev)
                        chosen=step
                        state={key:v.detach().clone() for key,v in m.state_dict().items()}
            if step==120:break
            ix=torch.randint(144,(24,),generator=random)
            loss,_=model.objective(m,*[arr[ix] for arr in dataset],scale,lqr,s!='continuous')
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        m.load_state_dict(state)
        m.eval()
        with torch.no_grad():
            h=m.initial(4)
            ds=[]
            for i in range(120):
                pred,h,_=m.step(dataset[2][-4:,i],e[-4:,i],h)
                ds.append(pred)
            err=float((torch.stack(ds,1)-m(dataset[0][-4:],dataset[1][-4:])).abs().max())
            if err>2e-6:raise RuntimeError('stepwise replay discrepancy '+str(err))
        torch.save(state,ROOT/filename)
        stats.append(dict(name=filename,sha256=sha(ROOT/filename),step=chosen,score=best,validation_curve=curve,
            batch_online_max_discrepancy=err,params=sum(p.numel() for p in m.parameters() if p.requires_grad)))
        save('training_progress.json',stats)
    save('fits.json',dict(frozen=now(),plan_sha256=planhash,data_sha256=sha(ROOT/'data.npz'),
        scale=scale.tolist(),K=lqr.tolist(),fits=stats))
if not (ROOT/'fits.json').exists():fitall()
fhash=sha(ROOT/'fits.json')
fits=json.loads((ROOT/'fits.json').read_bytes())
assert planhash==fits['plan_sha256'] and len(fits['fits'])==18
def evaluate(bank):
    verify()
    assert sha(ROOT/'fits.json')==fhash and all(sha(ROOT/v['name'])==v['sha256'] for v in fits['fits'])
    branches=[]
    for s in plan['strategies'] if bank=='development' else [plan['candidate']]:
        for a,seed in itertools.product(plan['gain_arms'],plan['fits']):
            m=model.Observer(a=='adaptive',s=='gated')
            m.load_state_dict(torch.load(ROOT/f'{s}_{a}_{seed}.pt',map_location='cpu',weights_only=True))
            branches.append((f'{s}_{a}',seed,m.eval()))
    branches += [('adaptive_kf',None,None),('robust_kf',None,None)]
    n=plan[f'expected_{bank}_rollouts']
    units=list(itertools.product(splits[bank],plan['conditions']))
    assert len(units)*len(branches)==n
    output=ROOT/bank
    output.mkdir(exist_ok=True)
    if not (output/'lock.json').exists():
        save(f'{bank}/lock.json',dict(plan_sha256=planhash,checkpoints_sha256=fhash,phase=bank,start=now(),
             prereq_sha256=sha(ROOT/'development_summary.json') if bank=='validation' else None))
    lock=json.loads((output/'lock.json').read_bytes())
    assert lock['plan_sha256']==planhash and lock['checkpoints_sha256']==fhash
    if bank=='validation':assert lock['prereq_sha256']==sha(ROOT/'development_summary.json')
    rows=[]
    startphase=time.monotonic()
    reused=0
    for scene,(r,d,tau) in units:
        file=f'{bank}/{scene}_{r}_{d}_{tau}.json'
        if (ROOT/file).exists():
            batch=json.loads((ROOT/file).read_bytes())
            assert len(batch)==len(branches)
            reused+=len(batch)
        else:
            batch=[]
            for arm,fit,m in branches:
                row=env.rollout(scene,r,d,tau,arm,m)
                row['fit']=fit
                batch.append(row)
                count=len(rows)+len(batch)
                if count%5==0 or count==n:
                    timed(bank,count,n,startphase,f'配对闭环 · {r} / 延迟 {d*40} ms / 执行器 {int(tau*1000)} ms',reused)
            assert len({row['tape_sha256'] for row in batch})==1
            save(file,batch)
        rows.extend(batch)
    assert len(rows)==n
    verify()
    result=analysis.summarize(rows,plan,bank)
    result.update(plan_sha256=planhash,fits_sha256=fhash,completed=now(),elapsed_s=time.monotonic()-startphase)
    name=bank+'_summary.json'
    if not (ROOT/name).exists():save(name,result)
    else:
        saved=json.loads((ROOT/name).read_bytes())
        assert all(saved[k]==v for k,v in result.items() if k not in ('elapsed_s','completed'))
    return result
dev=evaluate('development')
if dev['launch_validation']:
    final=evaluate('validation')
    summary='新场景配对验证达到全部门槛' if final['validated'] else '新场景配对验证完成，联合门槛未通过'
else:
    final=dev
    why=sorted({key for c in dev['comparisons'].values() for key,v in c['development_point_screen'].items() if not v})
    desc={'force':'施力节省','angle':'摆杆角度','cart':'小车位置','risk':'失败风险','no_failures':'失稳'}
    summary='开发筛查完成，未过'+ '、'.join(desc[k] for k in why)+'门槛，保留验证场景'
out=final['comparisons']
save('result.json',dict(development=dev,validation=final if dev['launch_validation'] else None,
    validated=final['validated'],detail=summary,finished=now()))
total=dev['rollouts']+(final['rollouts'] if dev['launch_validation'] else 0)
detail=summary+'。相对自适应/Huber KF 节省 %.2f%% / %.2f%%'%(100*out['adaptive_kf']['force_saving']['mean'],100*out['robust_kf']['force_saving']['mean'])
status('finished',total,total,detail,0,'complete',passed=final['validated'],validation_launched=dev['launch_validation'])

