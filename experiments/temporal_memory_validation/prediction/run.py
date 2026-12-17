"""Locked controllability-aware tracking utility study. Run python -B run.py to resume."""
import os,sys
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import time,itertools,datetime,json,hashlib,traceback,io
HERE=Path(__file__).resolve().parent
os.environ.update(TEMP=str(HERE.parent/'tmp'),TMP=str(HERE.parent/'tmp'))
start=time.monotonic()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,data):
    path=HERE/path
    temp=path.with_suffix(path.suffix+'.partial')
    if isinstance(data,bytes): temp.write_bytes(data)
    else: temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for i in range(8):
        try: os.replace(temp,path);return
        except PermissionError: time.sleep(.05)
    os.replace(temp,path)
def status(stage,done,total,detail,eta=None,state='running',**kw):
    record=dict(stage=stage,done=done,total=total,detail=detail,state=state,pid=os.getpid(),updated=now(),
                elapsed_s=round(time.monotonic()-start,1),eta_s=None if eta is None else round(eta,1),**kw)
    save('status.json',record);print(json.dumps(record,ensure_ascii=False),flush=True)
def lock(path,record):
    path=HERE/path
    if path.exists():
        if json.loads(path.read_bytes())!=json.loads(json.dumps(record)): raise RuntimeError('Frozen input changed '+str(path))
    else:save(path,record)
status('preflight',0,1,'核对仿真器及三份冻结的双积分器观测器权重')
import di_batch as di
import torch,numpy as np
STRENGTHS=(.5,1.,1.5)
CELLS=list(itertools.product(STRENGTHS,('q_up','r_up'),(0,2,4),di.eng.FITS))
SPLIT={s:list(range(b,b+n)) for s,b,n in [('train',16320000,768),('development',16330000,384),('confirmation',16340000,768)]}
ARMS={'regression7':7, 'classification7':7, 'context18':18, 'physics24':24}
CANDIDATE='physics24'
SEEDS=[16315101,16315102,16315103]
EPOCHS=120
BOOT=10000
def config(hashes):
    sources=[Path(__file__),HERE/'di_batch.py',Path(di.eng.__file__),*[di.eng.BASE/f for f in ('linear.py','factorial_events.py','factorial_model.py','memory.py')]]
    return dict(scope='DI single neural write, paired simulated control. Independent scenes conditional on three existing frozen observers. Not protected S3 or continuous gating.',
        cells=CELLS,cell_keys=['strength','source','delay_ticks','observer_fit'],scene_ids=SPLIT,columns=di.NAMES,
        capture=di.cap,post_arrival_horizon=di.window,dt=di.cfg.dt,baselines=['always_skip','always_keep','pooled training-majority sign','pooled training-mean sign','forecast alone',*ARMS],
        input_rule='No future measurement, true plant state, noise source, scene ID, strength, observer ID or switch time as predictor features. Two instantaneous virtual PD decisions computed before applying an action. Known sinusoid propagated from current reference and velocity, nominal feedback projection, zero future disturbances assumed.',
        target='Direction of observed keep-minus-skip position RMSE over 50 ticks at one fixed event. Auxiliary control integral assessed separately. Strict decrease is improvement. Sham required.',
        primary=CANDIDATE,arms=ARMS,training_seeds=SEEDS,epochs=EPOCHS,criterion='fixed final epoch, train-only standardization, 16 tanh hidden units, Adam lr .005 wd .001, regression7 normalized dual MSE, other arms logistic BCE; average ensemble predictions. threshold 0.5 (regression 0).',
        release='At all strengths: physics24 accuracy minus pooled training-majority >= 5 pp with simultaneous two-sided 95% lower endpoint >0. Also require same over training mean direction (legacy) if distinct. Development pass unlocks confirmation once with identical predeclared rule. No reselection.',
        inference='Paired scene-cluster bootstrap using all 18 rows per strength (2 noise x 3 delays x 3 frozen observers), 10000 draws. Bonferroni over 3 strengths and distinct primary direction controls. Additional arm diagnostics descriptive only.',
        bootstrap_seeds=[16314101,16314102],paired_check='6 wiring cells on IDs 16319991-16319994 compared to scalar implementation, absolute error <=2e-7 on seven original features, tracking RMSE and control integral.',
        algorithms={str(p):sha(p) for p in sources},observer_hashes=hashes)
def simulate(split,models):
    folder=HERE/split; folder.mkdir(exist_ok=True)
    ids=SPLIT[split]
    title={'train':'训练场景','development':'开发筛查','confirmation':'冻结后新场景复验'}[split]
    status(split,0,len(CELLS),title+'，生成保留、假干预与跳过配对数据')
    base=di.bank(ids)
    tic=time.monotonic(); completed=0; xs=[]; ys=[]
    for i,(s,r,d,k) in enumerate(CELLS):
        f=folder/f'cell_{i:02d}.npz'
        if not f.exists():
            x,e,j=di.sim(base,s,r,d,models[k])
            b=io.BytesIO()
            np.savez(b,features=x,rmse=e,effort=j,scene=ids)
            save(f,b.getvalue());completed+=1
        with np.load(f) as z:
            x,e,j=z['features'],z['rmse'],z['effort']
            assert np.array_equal(z['scene'],ids) and x.shape==(len(ids),24)
            assert np.array_equal(e[0],e[1]) and np.array_equal(j[0],j[1])
            assert np.isfinite(x).all() and np.isfinite(e).all() and np.isfinite(j).all()
        xs.append(x)
        ys.append(np.column_stack((e[0]-e[2],j[0]-j[2])))
        rate=(time.monotonic()-tic)/max(1,completed)
        status(split,i+1,len(CELLS),f'{title}，{len(ids)} 场景 × 54 工况与拟合组合，当前 {s}× {r} {d*20} ms',
               rate*(len(CELLS)-i-1) if completed else None,completed_pairs=(i+1)*len(ids),stage_pairs=len(ids)*54)
    lock(folder/'checksums.json',{p.name:sha(p) for p in sorted(folder.glob('cell*.npz'))})
    return np.vstack(xs),np.vstack(ys)
def net_for(name):
    return torch.nn.Sequential(torch.nn.Linear(ARMS[name],16),torch.nn.Tanh(),torch.nn.Linear(16,2 if name=='regression7' else 1))
def train(x,y):
    checkpoint=HERE/'checkpoint.pt'
    if checkpoint.exists():
        z=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert z['protocol']==sha(HERE/'protocol.json')
        return z
    xt=torch.tensor(x,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    xm=xt.mean(0); xs=xt.std(0).clamp_min(1e-9)
    ym=yt.mean(0); ys=yt.std(0).clamp_min(1e-9)
    xt=(xt-xm)/xs
    out={'protocol':sha(HERE/'protocol.json'),'xm':xm,'xs':xs,'ym':ym,'ys':ys,'models':{}}
    t=time.monotonic(); total=len(ARMS)*len(SEEDS); done=0
    for name,n in ARMS.items():
        py=(yt-ym)/ys if name=='regression7' else (yt[:,0:1]<0).float()
        lossfn=torch.nn.MSELoss() if name=='regression7' else torch.nn.BCEWithLogitsLoss()
        out['models'][name]=[]
        xx=xt[:,:n].contiguous()
        for seed in SEEDS:
            torch.manual_seed(seed); m=net_for(name)
            opt=torch.optim.Adam(m.parameters(),lr=.005,weight_decay=.001)
            for ep in range(EPOCHS):
                opt.zero_grad(); loss=lossfn(m(xx),py)
                if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                loss.backward();opt.step()
            out['models'][name].append(m.state_dict());done+=1
            status('train_predictors',done,total,f'{name}，训练种子 {seed}，{EPOCHS} 轮',(time.monotonic()-t)*(total-done)/done)
    b=io.BytesIO();torch.save(out,b);save(checkpoint,b.getvalue());return out

def summarize(pred,true,ye,yj):
    improved=pred>=.5; hit=improved==true
    return dict(accuracy=float(hit.mean()),balanced_accuracy=float(.5*(hit[true].mean()+hit[~true].mean())),
        predicted_benefit=float(improved.mean()),actual_benefit=float(true.mean()),
        rmse_delta_vs_skip=float(np.mean(improved*ye)),effort_delta_vs_skip=float(np.mean(improved*yj)),
        rmse_delta_vs_keep=float(np.mean((improved.astype(float)-1)*ye)),effort_delta_vs_keep=float(np.mean((improved.astype(float)-1)*yj)))
@torch.inference_mode()
def assess(split,x,y,checkpoint,controls):
    n=len(SPLIT[split]); shape=(3,18,n)
    yt=y[:,0].reshape(shape); jt=y[:,1].reshape(shape); true=yt<0
    probs={'always_skip':np.zeros(shape),'always_keep':np.ones(shape),'forecast_only':(x[:,-1].reshape(shape)<0).astype(float)}
    xx=(torch.tensor(x,dtype=torch.float32)-checkpoint['xm'])/checkpoint['xs']
    for name,dim in ARMS.items():
        out=[]
        for weights in checkpoint['models'][name]:
            net=net_for(name);net.load_state_dict(weights)
            p=net.eval()(xx[:,:dim])[:,0]
            out.append(p*checkpoint['ys'][0]+checkpoint['ym'][0] if name=='regression7' else torch.sigmoid(p))
        avg=torch.stack(out).mean(0)
        probs[name]=((avg<0).float() if name=='regression7' else avg).numpy().reshape(shape)
    b=io.BytesIO();np.savez(b,**probs,tracking_delta=yt,effort_delta=jt);save(HERE/split/'predictions.npz',b.getvalue())
    baselines=sorted(set(controls.values()))
    metrics={}; rng=np.random.default_rng(16314101 if split=='development' else 16314102)
    draws=rng.integers(0,n,(BOOT,n),dtype=np.int32)
    alpha=.05/(2*3*len(baselines))
    for i,s in enumerate(STRENGTHS):
        detail={}
        for name,a in probs.items():
            rec=summarize(a[i],true[i],yt[i],jt[i])
            if name in ARMS and name!='regression7':
                rec['brier_score']=float(((a[i]-true[i])**2).mean())
                rec['calibration_bins']=[]
                for left in np.arange(5)/5:
                    mask=(a[i]>=left)&(a[i]<(left+.2 if left<.79 else 1.01))
                    if mask.any():
                        rec['calibration_bins'].append([int(mask.sum()),float(a[i][mask].mean()),float(true[i][mask].mean())])
            detail[name]=rec
        rel={}
        for base in baselines:
            hit=(probs[CANDIDATE][i]>=.5)==true[i]
            prior=(probs[base][i]>=.5)==true[i]
            d=hit.mean(0)-prior.mean(0)
            lo,hi=np.quantile(d[draws].mean(1),[alpha,1-alpha])
            rel[base]=dict(accuracy_gain_pp=float(100*d.mean()),familywise_95_pp=[float(100*lo),float(100*hi)],
                        passed=bool(d.mean()>=.05 and lo>0))
        strata={}
        for j,reg in enumerate(['Q','R']):
            for k,delay in enumerate([0,40,80]):
                ix=slice(9*j+3*k,9*j+3*k+3)
                strata[f'{reg}_{delay}ms']={name:summarize(p[i,ix],true[i,ix],yt[i,ix],jt[i,ix]) for name,p in probs.items()}
        small=np.abs(yt[i])<=1e-4
        acc=((probs[CANDIDATE][i]>=.5)==true[i])
        metrics[str(s)]={'arms':detail,'by_condition':strata,'primary':rel,
            'diagnostics':{'near_zero_fraction':float(small.mean()),'near_zero_accuracy':float(acc[small].mean()),
            'other_accuracy':float(acc[~small].mean()),'median_abs_tracking_delta':float(np.median(abs(yt[i])))},
            'pass':all(v['passed'] for v in rel.values())}
    result={'phase':split,'training_direction_controls':controls,'prespecified_predictor':CANDIDATE,'scene_count':n,'n_pairs':54*n,
           'metrics':metrics,'pass':all(q['pass'] for q in metrics.values()),'checkpoint':sha(HERE/'checkpoint.pt'),
           'code_and_design':sha(HERE/'protocol.json'),'paired_values':sha(HERE/split/'checksums.json')}
    save(HERE/split/'summary.json',result)
    return result

def main():
    models,hashes=di.eng.models()
    lock('protocol.json',config(hashes))
    if not (HERE/'freeze.json').exists():save('freeze.json',dict(time=now(),protocol_sha256=sha(HERE/'protocol.json')))
    assert json.loads((HERE/'freeze.json').read_bytes())['protocol_sha256']==sha(HERE/'protocol.json')
    lock('solver_checks.json',di.verify(models))
    x,y=simulate('train',models)
    controls={'training_majority':'always_keep' if (y[:,0]<0).mean()>.5 else 'always_skip',
              'training_mean_sign':'always_keep' if y[:,0].mean()<0 else 'always_skip'}
    checkpoint=train(x,y)
    lock('model_lock.json',dict(training_checksums=sha(HERE/'train'/'checksums.json'),checkpoint=sha(HERE/'checkpoint.pt'),
                protocol=sha(HERE/'protocol.json'),controls=controls,train_benefit_rate=float((y[:,0]<0).mean()),train_tracking_mean=float(y[:,0].mean())))
    for split in ('development','confirmation'):
        if split=='confirmation':
            record={'model_lock':sha(HERE/'model_lock.json'),'development':sha(HERE/'development'/'summary.json'),'protocol':sha(HERE/'protocol.json')}
            if not (HERE/'confirmation_lock.json').exists():save('confirmation_lock.json',dict(now=now(),**record))
            frozen=json.loads((HERE/'confirmation_lock.json').read_bytes())
            assert all(frozen[k]==v for k,v in record.items())
        x,y=simulate(split,models)
        status('analysis_'+split,0,1,'按配对场景聚类重采样，校正三档强度')
        result=assess(split,x,y,checkpoint,controls)
        if not result['pass']:break
    detail='，'.join(f"{s}× {v['primary'][controls['training_majority']]['accuracy_gain_pp']:+.2f} pp" for s,v in result['metrics'].items())
    stage='新场景复验' if split=='confirmation' else '开发筛查'
    flag='通过' if result['pass'] else '未通过'
    final={'finished':now(),'decision_phase':split,'pass':result['pass'],'summary':result,'timing_s':round(time.monotonic()-start,1),
           'interpretation':'A single fixed event and independent scene draws conditional on frozen fits. Diagnostics are descriptive. No repeated-write deployment claim.'}
    save('summary.json',final)
    status(split+'_complete',54,54,f'{stage}{flag}，相对训练多数方向 {detail}',0,state='complete',
           passed=result['pass'],phase=split,assessed_pairs=54*sum(len(SPLIT[k]) for k in (['train','development','confirmation'] if split=='confirmation' else ['train','development'])))
if __name__=='__main__':
    try:main()
    except Exception as e:
        traceback.print_exc()
        status('exception',0,1,repr(e),state='failed')
        raise
