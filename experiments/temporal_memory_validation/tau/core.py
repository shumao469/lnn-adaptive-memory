import os
"""Read-only transfer of public operator checkpoint subset and linked closed loops."""
import os,sys,json,hashlib,shutil,io,time
from pathlib import Path
B=Path(__file__).resolve().parent
SRC=B/'source'
T=Path(os.environ['LNN_OPERATOR_RUN'])
OP=Path(os.environ['LNN_OPERATOR_TOOLS'])
SN=T/'public_training_snapshot'
OLD=Path(os.environ['LNN_PREVIOUS_EVALUATION'])
TASKS=['inverted_pendulum','reacher']
MODES=['normal','identity_sham','median_tau_clamp','tau_permute','tau_age_off','learned_static']
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,x):
    p=path.with_suffix('.temp'+str(os.getpid()))
    p.write_text(json.dumps(x,allow_nan=False,ensure_ascii=False,indent=2),encoding='utf8')
    for i in range(24):
        try:os.replace(p,path);return
        except PermissionError:time.sleep(.08)
    raise IOError(str(path))
def need(flag,what):
    if not flag:raise ValueError(str(what))
def collect():
    SRC.mkdir(exist_ok=True)
    def take(src,name=None,digest=None):
        dst=SRC/(name or src.name)
        if not dst.exists():shutil.copyfile(src,dst)
        need(sha(dst)==(digest or sha(src)),src)
        return dst
    old=read(take(OLD/'protocol.json','previous.json','1a1b42089cc749f3becd23681520449df228f6e5e61eff8d61fa56a8e14cf1d8'))
    man=read(take(SN/'control/s3_20261110/execution_manifest.json',digest=old['source_execution_sha256']))
    for src in sorted((SN/'scripts').glob('*.py')):
        take(src,digest=man['files']['scripts/'+src.name])
    cfg='configs/s3_execution_draft_20261111.json'
    take(SN/cfg,'config.json',man['files'][cfg])
    inv=read(take(T/'operator_training_checkpoints.json','inventory.json',old['source_checkpoints_sha256']))
    need(len(inv['checkpoints'])==728,'inventory')
    for n in ('run_operator_s3_validation.py','start_operator_s3_training.py'):take(OP/n)
    items={i['job_id']:i for i in inv['checkpoints']}
    for task in TASKS:
        for arm in ('state_age','learned_static'):
            for opt in old['efficacy_optimizers'][task]:
                key=f'{task}__{arm}__seed{opt}'
                it=items[key];take(T/it['file'],key+'.pt',it['sha256'])
    return old
def init():
    global torch,np,models,data,robots,operator,cfg,old,items
    sys.path.insert(0,str(SRC))
    import torch,numpy as np,nc_s3_models as models,nc_s2b_data as data,nc_robots as robots,run_operator_s3_validation as operator
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=read(SRC/'config.json');old=read(SRC/'previous.json')
    items={i['job_id']:i for i in read(SRC/'inventory.json')['checkpoints']}
def factories(task,opt):
    acts={}
    for arm in ['state_age','learned_static']:
        key=f'{task}__{arm}__seed{opt}';path=SRC/(key+'.pt')
        need(sha(path)==items[key]['sha256'],key)
        raw=path.read_bytes()
        fs,_,_=operator.checkpoint_factories(torch,models,cfg,task,opt,arm,(key,items[key]['sha256'],raw),old['training_dataset_and_control_scales'],old['operator_nonce'])
        if arm=='learned_static':
            acts[arm]=fs['normal'];continue
        acts.update(fs)
        ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        m=models.make_model(arm,task,cfg,ck['norm'])
        m.load_state_dict(ck['state_dict'])
        with torch.no_grad():
            need(m.rate_head.weight.shape[1]==2,'age column')
            m.rate_head.weight[:,1].zero_()
        acts['tau_age_off']=models.factory(m)
    return acts
def sim(task,case,cell,mode,fn):
    row,trace=data._evaluate_pair(task,cfg,fn,robots.Condition(**cell['spec']),case,old['training_dataset_and_control_scales'][task][0],trace=True)
    need(row['horizon']==150 and row['oracle_full_state'] is False and row['seed']==case and row['task']==task,'bad rollout')
    d={k:row[k] for k in ('failed','completed_steps','tracking_rmse','tracking_units','state_rmse','mean_squared_command','saturation_fraction','engagement_fraction','dynamics_shift_tick','failure_reason','schedule_sha256','initial_state')}
    # Controller command, not measured actuator energy. Report truncated cost separately on early failures.
    u=trace['applied_command']
    d['command_sq_integral_executed']=float(np.sum(u*u)*robots.metadata(task)['dt'])
    d['trace_sha256']=hashlib.sha256(b''.join(trace[k].tobytes() for k in sorted(trace))).hexdigest()
    d.update(mode=mode,scenario=case,cell=cell['id'])
    return d
if __name__=='__main__':
    t=time.perf_counter()
    print('loading public operator subset',flush=True);collect()
    print('imports',time.perf_counter()-t,flush=True);init()
    import mujoco,gymnasium
    print('environment',torch.__version__,np.__version__,mujoco.__version__,gymnasium.__version__,flush=True)
    speeds=[]
    for task in TASKS:
        opt=old['efficacy_optimizers'][task][0]
        fs=factories(task,opt)
        arch=read(OLD/'chunks'/f'{task}__state_age__seed{opt}.json')['rows']
        for cell in [c for c in old['cells'] if c['primary_stress'] or c['id']=='nominal']:
            case=old['main_cases'][task][0]
            r=next(r for r in arch if r['scenario_seed']==case and r['lane']=='main' and r['cell_id']==cell['id'])
            out={}
            for mode in MODES+['kf']:
                begin=time.perf_counter();a=sim(task,case,cell,mode,fs.get(mode));out[mode]=a
                if mode!='kf' and len(out)>1:speeds.append(time.perf_counter()-begin)
            need(out['normal']['trace_sha256']==out['identity_sham']['trace_sha256'],'sham')
            need(all(out['normal'][k]==r[k] for k in ['tracking_rmse','failed','mean_squared_command','schedule_sha256','initial_state']),'reproduction')
            print(task,cell['id'],'exact match',len(out),'arms',flush=True)
    save(B/'preflight.json',dict(archived_cases_only=True,prior_cells=4,rollouts=28,exact_sham=True,exact_archived_metrics=True,seconds_per_rollout=sum(speeds)/len(speeds),elapsed=time.perf_counter()-t))
    print(read(B/'preflight.json'))
