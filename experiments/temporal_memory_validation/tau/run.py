import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[var]='1'
from core import *
import core
import ctypes,datetime,traceback,secrets,concurrent.futures as cf
now=lambda:datetime.datetime.now().astimezone().isoformat(timespec='seconds')
start=time.perf_counter()
def low():ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def initworker():
    low();core.init()
def report(state,stage,done,total,detail,eta=None):
    save(B/'status.json',dict(pid=os.getpid(),updated=now(),state=state,stage=stage,done=done,total=total,detail=detail,eta_s=round(eta) if eta is not None else None,elapsed_s=round(time.perf_counter()-start,1)))
def fingerprint():
    return {str(p.relative_to(B)):sha(p) for p in sorted([B/'core.py',B/'run.py',B/'analyse.py',B/'preflight.json']+list(SRC.glob('*'))) if p.is_file() and p.suffix in ('.json','.pt','.py')}
def freeze():
    proof=read(B/'preflight.json');need(proof['exact_sham'] and proof['exact_archived_metrics'],'preflight')
    if (B/'lock.json').exists():
        d=read(B/'lock.json')['hash']
        need(sha(B/'protocol.json')==d,'digest')
        plan=read(B/'protocol.json');need(plan['files']==fingerprint(),'implementation changed')
        return plan,d
    need(not (B/'protocol.json').exists(),'pre-existing plan')
    old=read(SRC/'previous.json')
    cells=[c for c in old['cells'] if c['primary_stress'] or c['id']=='nominal']
    need([c['id'] for c in cells]==['nominal','factorial_09'],'cells')
    ids=secrets.SystemRandom().sample(range(182000000,183000000),256)
    plan=dict(scope='New prospective simulation after model development. Frozen operator checkpoint fits, new scenarios. Conditional on shared training data. Independent protected S3 is outside this run.',
      frozen=now(),cases={t:ids[i*128:(i+1)*128] for i,t in enumerate(TASKS)},fits=old['efficacy_optimizers'],batch=4,
      cells=cells,conditions=[x['id'] for x in cells],arms=MODES+['kf'],draws=60000,bootstrap_seed=202612173,
      sampling='SystemRandom without replacement in a new public namespace [182000000,183000000). Neither protected seeds nor prior cases are sampled.',
      total=37376,
      design='Two tasks x 128 new cases x 2 settings x (12 shared model seeds x 6 arms + one nominal delayed KF). Same paired initial state, dynamics and sensor tape within a condition. Each observer controls its own plant. No oracle supplied.',
      controls='Adaptive and identity-sham action, estimate and state trace checksums must match. Same checkpoint with training-only per-unit median clamp, training-only permuted tau tape, and removal of age column ONLY in the rate head. Learned static is independently fitted, matched by optimizer seed. Delayed KF once per scenario/condition.',
      estimand='For each of four alternatives vs sham: mean paired natural log ratio (alternative RMSE + 1e-6)/(sham RMSE + 1e-6), nominal, primary stress, and stress minus nominal. Full failure-padded horizon. Benefit % = 100 (1-exp(-effect)), for interaction refers to relative ratio change. Positive favors dynamic. No pooling between tasks. Command integral, saturation and failure counts descriptive. Full controller commands, not measured physical energy.',
      uncertainty='24 simultaneous contrasts, two-sided 95% Bonferroni percentile intervals with 60000 crossed bootstrap draws of scene and optimizer independently within each task and common draws across cells and arms. Model seeds share training data. Limited fit count. No equivalence claim.',
      gate='Preserve 10% planning target. To support strong stress-specific tau schedule benefit require corrected lower bound above -log(.90) vs BOTH clamp and permuted training tape at stress AND on interaction in each task. Separately test learned-static interaction using same bound. Rate head age ablation and nominal contrasts assist attribution.',
      files=fingerprint())
    save(B/'protocol.json',plan);d=sha(B/'protocol.json');save(B/'lock.json',dict(hash=d,time=now()))
    return plan,d
def run_chunk(args):
    task,opt,batch,ids,cells,first,digest=args
    path=B/'chunks'/f'{task}_{opt}_{batch}.json'
    expected=len(ids)*2*(len(MODES)+int(first))
    if path.is_file():
        obj=read(path);need(obj['digest']==digest and len(obj['rows'])==expected and obj['ids']==ids,'resume');return path.name,expected
    fs=core.factories(task,opt);rows=[]
    for case in ids:
        for cell in cells:
            group=[core.sim(task,case,cell,m,fs.get(m)) for m in MODES+(['kf'] if first else [])]
            need(group[0]['trace_sha256']==group[1]['trace_sha256'],'identity-sham mismatch')
            for r in group:
                need(all(group[0][k]==r[k] for k in ('initial_state','schedule_sha256','tracking_units','dynamics_shift_tick')),'paired exogenous mismatch')
            rows.extend(group)
    need(len(rows)==expected,'incomplete')
    save(path,dict(task=task,opt=opt,ids=ids,digest=digest,rows=rows))
    return path.name,len(rows)
def audit(plan,d):
    inv={};pairs={};n=0
    for task in TASKS:
        for opt in plan['fits'][task]:
            for b in range(0,128,plan['batch']):
                p=B/'chunks'/f'{task}_{opt}_{b}.json'
                obj=read(p);need((obj['task'],obj['opt'],obj['digest'])==(task,opt,d),'job id');inv[p.name]=sha(p)
                for a in obj['rows']:
                    key=(task,a['scenario'],a['cell']);identity=(a['initial_state'],a['schedule_sha256'])
                    need(pairs.setdefault(key,identity)==identity,'inconsistent tape across fits');n+=1
    need(n==plan['total'] and len(pairs)==512 and sha(B/'protocol.json')==d and plan['files']==fingerprint(),'final checks')
    save(B/'verified.json',dict(total=n,conditions=len(pairs),chunks=inv,lock=d))
def main():
    low()
    mutex=ctypes.windll.kernel32.CreateMutexW(None,True,'Local\\RoboticsTauDec17Main')
    if not mutex or ctypes.windll.kernel32.GetLastError()==183:return
    (B/'chunks').mkdir(exist_ok=True)
    total=37376;done=0
    try:
        report('running','核对预检与冻结方案',0,total,'48 份检查点，两个任务，分别锁定 128 个新场景')
        plan,d=freeze()
        args=[(t,opt,b,plan['cases'][t][b:b+plan['batch']],plan['cells'],i==0,d)
              for b in range(0,128,plan['batch']) for i in range(12) for t in TASKS for opt in [plan['fits'][t][i]]]
        todo=[]
        for a in args:
            if (B/'chunks'/f'{a[0]}_{a[1]}_{a[2]}.json').is_file():done+=run_chunk(a)[1]
            else:todo.append(a)
        initial=done;start_clock=time.perf_counter()
        with cf.ProcessPoolExecutor(max_workers=4,initializer=initworker) as pool:
            pending={pool.submit(run_chunk,a) for a in todo}
            while pending:
                win,pending=cf.wait(pending,timeout=12,return_when=cf.FIRST_COMPLETED)
                for fut in win:done+=fut.result()[1]
                runtime=time.perf_counter()-start_clock
                eta=(total-done)*runtime/(done-initial) if done>initial else (total-done)*read(B/'preflight.json')['seconds_per_rollout']/4
                report('running','动态 τ 配对闭环',done,total,f'倒立摆与 Reacher · {len(args)-len(pending)}/{len(args)} 块 · 原模型、假干预、钳制、置换、仅移除 τ 的包龄输入、静态 τ 和延迟 Kalman',eta)
        report('running','跨种子配对核验与联合区间',done,total,'核对整条假干预轨迹，按场景与训练种子交叉重采样 60,000 次',15)
        audit(plan,d)
        from analyse import analyze
        res=analyze(plan)
        decision='两任务均达到机制判据' if res['both_tasks_mechanism'] else '两任务未同时达到 10% 机制判据'
        report('complete','仿真和统计核验完成',done,total,decision+'。详见 tau/analysis.json，24 项同时区间。',0)
    except BaseException as ex:
        traceback.print_exc()
        report('failed','执行异常，已保留完整分块',done,total,str(ex)[:240])
        raise
if __name__=='__main__':main()