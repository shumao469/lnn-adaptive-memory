import os
"""Frozen-predictor robustness experiment. Separate from the original fixed-event screen."""
import sys,os,json,time,itertools,hashlib,traceback,datetime,ctypes
from pathlib import Path
B=Path(__file__).resolve().parent;P=B.parent/'prediction'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['TEMP']=os.environ['TMP']=str(B.parent/'tmp')
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
sys.path.insert(0,str(P))
import di_batch as di
import numpy as np,torch
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def save(path,z):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,path)
def put(state,done,msg,eta=None):
    save(B/'status.json',dict(stage='写入时点与参考轨迹迁移',state=state,done=done,total=324,detail=msg,pid=os.getpid(),updated=now(),eta_s=eta))
    if not (B.parent/'tau/analysis.json').exists():
        p=B.parent/'tau/brief.txt'
        t=p.with_suffix('.transfer')
        t.write_text(f"另行检验单次写入时点及轨迹变化　{done}/324　"+msg,encoding='utf8')
        os.replace(t,p)
def verify(v):
    if not v:raise ValueError('Integrity or numerical validation failed')
def main():
    put('running',0,'核对冻结模型与基线')
    models,hashes=di.eng.models()
    orig=read(P/'summary.json')['summary'];prior=read(P/'protocol.json')
    verify(sha(P/'checkpoint.pt')==orig['checkpoint'] and sha(P/'protocol.json')==orig['code_and_design'] and orig['pass'])
    verify(json.loads(json.dumps(hashes))==prior['observer_hashes'])
    ids=list(range(188200000,188200384));N=len(ids);nboot=30000
    cases=list(itertools.product(('nominal','modulated'),[1,80,200],[.5,1.,1.5],['q_up','r_up'],[0,2,4],di.eng.FITS))
    verify(len(cases)==324 and di.cfg.change_tick+200+4+di.window<=di.cfg.horizon)
    lock=dict(scope='Additional prospective sensitivity study after fixed-event confirmation. New scene bank. Frozen previously trained predictor and residual fits. Same simulation structure. No hardware, no protected data.',
      ids=ids,cells=cases,keys=['reference','capture_ticks_after_change','strength','source','latency_ticks','fit'],
      intervention='Same retain/sham/skip branches with a 50-tick (1 s) tracking endpoint. Perturbation capture offsets 1,80,200 ticks. Prior offset 20 deliberately excluded. Reference is either original or 0.7 sin(0.85t+phase+0.35 sin(1.25t)) with analytic velocity. Both use same per-scene phase and noise. Predictor sees current reference and velocity but keeps its original constant 0.85 rad/s projection.',
      inference='36 two-sided paired scene-bootstrap intervals. Each 2 references x 3 event offsets x 3 strengths compared to both frozen training constants, 18 source/delay/fit cells averaged within scene. 30,000 common draws with Bonferroni family 95%. Gate requires >=5 pp point advantage and lower bound >0 for both constants in every stratum. Other measures descriptive.',
      rng=18812754,source={p.name:sha(p) for p in (P/'checkpoint.pt',P/'protocol.json',P/'di_batch.py',Path(__file__))},observer_hashes=hashes)
    if not (B/'lock.json').exists():
        verify(not (B/'protocol.json').exists());save(B/'protocol.json',lock);save(B/'lock.json',dict(frozen=now(),sha256=sha(B/'protocol.json')))
    verify(sha(B/'protocol.json')==read(B/'lock.json')['sha256'] and read(B/'protocol.json')==json.loads(json.dumps(lock)))
    ck=torch.load(P/'checkpoint.pt',map_location='cpu',weights_only=True)
    nets=[]
    for s in ck['models']['physics24']:
        m=torch.nn.Sequential(torch.nn.Linear(24,16),torch.nn.Tanh(),torch.nn.Linear(16,1));m.load_state_dict(s);nets.append(m.eval())
    a=di.bank(ids)
    t=np.arange(di.cfg.horizon)*di.cfg.dt
    phi=np.arctan2(a[1][:,0,0]/.7,a[1][:,0,1]/(.7*.85))
    theta=.85*t+phi[:,None]+.35*np.sin(1.25*t)
    z=np.stack([.7*np.sin(theta),.7*np.cos(theta)*(.85+.35*1.25*np.cos(1.25*t))],axis=-1)
    mod=(a[0],z,a[2],a[3])
    begin=time.monotonic();work=0;ys=[];idx={}
    folder=B/'cells';folder.mkdir(exist_ok=True)
    for i,(fam,offset,s,reg,d,fit) in enumerate(cases):
        di.cap=di.cfg.change_tick+offset
        path=folder/f'{i:03d}.npz'
        if not path.exists():
            feat,E,J=di.sim(a if fam=='nominal' else mod,s,reg,d,models[fit])
            with torch.inference_mode():
                X=(torch.tensor(feat,dtype=torch.float32)-ck['xm'])/ck['xs']
                p=torch.stack([net(X).sigmoid()[:,0] for net in nets]).mean(0).numpy()
            tmp=folder/f'{i:03d}.tmp.npz'
            np.savez_compressed(tmp,prob=p,E=E,J=J,lock=sha(B/'protocol.json'),index=i);os.replace(tmp,path);work+=1
        with np.load(path,allow_pickle=False) as f:
            verify(str(f['lock'])==sha(B/'protocol.json') and int(f['index'])==i)
            p,E,J=f['prob'],f['E'],f['J']
        verify(np.isfinite(p).all() and np.isfinite(E).all() and np.isfinite(J).all() and np.array_equal(E[0],E[1]) and np.array_equal(J[0],J[1]))
        de=E[0]-E[2];dj=J[0]-J[2];hit=((p>=.5)==(de<0))
        ys.append(np.stack([hit,de<0,(p<.5)*(-de),(p<.5)*(-dj)]));idx[path.name]=sha(path)
        eta=round((time.monotonic()-begin)*(323-i)/work) if work else None
        put('running',i+1,f'{fam} · 切换后第 {offset} 步 · {s}× · {reg} · {d*20} ms',eta)
    y=np.stack(ys).reshape(18,18,4,N).mean(1)
    rng=np.random.default_rng(lock['rng']);weights=rng.multinomial(N,[1/N]*N,nboot)/N
    rows=[];tail=.025/36
    for i,(fam,offset,s) in enumerate(itertools.product(('nominal','modulated'),[1,80,200],[.5,1.,1.5])):
        h,b,dt,dj=y[i];res={}
        for name,base in [('keep',b),('skip',1-b)]:
            v=(h-base)*100;l,u=np.quantile(weights@v,[tail,1-tail])
            res[name]={'gain_pp':float(v.mean()),'simultaneous_95_pp':[float(l),float(u)],'pass':bool(v.mean()>=5 and l>0)}
        rows.append(dict(reference=fam,offset_ticks=offset,strength=s,accuracy_pct=float(100*h.mean()),mean_tracking_difference_vs_keep=float(dt.mean()),mean_effort_difference_vs_keep=float(dj.mean()),versus=res,passed=all(q['pass'] for q in res.values())))
    total=sum(r['passed'] for r in rows)
    save(B/'summary.json',dict(completed=now(),matched_triples=N*324,protocol=sha(B/'protocol.json'),pair_hashes=idx,passed_strata=total,passed=total==18,rows=rows))
    put('complete',324,f'{total}/18 个轨迹、时点与强度组合通过双对照判据',0)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        traceback.print_exc();put('failed',0,repr(e));raise