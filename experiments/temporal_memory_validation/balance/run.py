"""Fresh repeated-policy validation, conditional on frozen single-decision models."""
from pathlib import Path
import os, time, datetime, sys, hashlib, itertools, traceback, json,io
root=Path(__file__).resolve().parent
os.environ.update(TEMP=str(root.parent/'tmp'),TMP=str(root.parent/'tmp'))
start=time.monotonic()
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(f,x):
    p=root/f
    tmp=p.with_suffix(p.suffix+'.tmp')
    if isinstance(x,bytes):tmp.write_bytes(x)
    else:tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for _ in range(10):
        try:os.replace(tmp,p);return
        except PermissionError:time.sleep(.05)
    os.replace(tmp,p)
def freeze(f,d):
    p=root/f
    if not p.exists():save(f,d)
    if json.loads(p.read_bytes())!=json.loads(json.dumps(d)):raise RuntimeError('Frozen material drift '+str(f))
def update(stage,done,total,detail,eta=None,state='running',**kw):
    event=dict(state=state,stage=stage,done=done,total=total,detail=detail,pid=os.getpid(),updated=now(),elapsed_s=round(time.monotonic()-start,1),eta_s=None if eta is None else round(eta,1),**kw)
    save('status.json',event)
    q=root.parent/'policy'/'brief.txt'
    a=q.with_suffix('.bal')
    a.write_text(f'严格匹配写入率复验 {stage} {done}/{total} · {detail}',encoding='utf8')
    os.replace(a,q)
    print(json.dumps(event,ensure_ascii=False),flush=True)
def main():
    update('preflight',0,1,'核对权重、24项输入与未来扰动独立性')
    import engine as e
    import numpy as np
    models,hashes=e.eng.models()
    old=json.loads((e.P/'protocol.json').read_bytes())
    if any(sha(f)!=h for f,h in old['algorithms'].items()): raise RuntimeError('changed observer dependency')
    assert hashes==old['observer_hashes']
    assert sha(e.P/'checkpoint.pt')=='e8dda0d808976688536e5b349a81041fafccd1a8d1b3e44a5f58c56a787afb29'
    assert json.loads((e.P/'summary.json').read_bytes())['pass']
    nets=e.load()
    cells=list(itertools.product((.5,1.,1.5),('q_up','r_up'),(0,2,4),e.eng.FITS))
    modes=list(e.MODES)
    split={'calibration':list(range(189100001,189100033)),'evaluation':list(range(189200001,189200385))}
    assert not set(sum(split.values(),[]))&set(sum(old['scene_ids'].values(),[]))
    freeze('protocol.json',dict(scope='Follow-up after the original postshift innovation rate gap of 1.052 pp exceeded 1 pp. New, separately calibrated paired double-integrator policy evaluation with 3 frozen observer fits. Separate from single-write confirmation and the protected S3 holdout.',
        cells=cells,order=['strength','noise source','delay in ticks','observer fit'],scene_ids=split,methods=modes,
        repeated_policy='The frozen 24-input classifier is applied at every accepted event after the common 24-tick residual startup. Keep and skip actions are virtual outputs from the same pre-action carry. Only the selected trajectory advances. Kalman updates and innovation history always continue.',
        predictors='The nominal projection uses current reference and its derivative with the task-known sinusoid, 0.85 rad/s, and current estimated state. Future observations, actual plant state, disturbance regime, switch, horizon and future event counts are excluded.',
        controls='Frozen same-training 7-input classifier, randomized ties for age under constant delays, low absolute standardized innovation, low nominal projected MSE change and its inverse (challenging baseline motivated by previous single-event results), always write and nominal delayed KF clipping normalized innovations at 2.5 SD.',
        calibration='32 separate scenes always-write trajectories. Within observed age stratum, pool all calibration times, noise types, strengths and observer fits to fix each score median and interquartile width. No policy optimization on evaluation outcomes.',
        budget='At each eligible arrival write if normalized score > 0.24 times (prior number of writes minus 0.50 times prior opportunities). For age use a uniform tie priority on [-1,1]. When prior imbalance reaches +1 skip and when -1 write for each limited policy. No terminal quota, threshold reset, switch signal or remaining count. Control all accepted events after startup. Evaluate achieved write fractions over eligible, post-switch, and full windows.',
        comparability='Mark restricted-rate contrasts matched only if absolute mean rate gaps at most one percentage point both on eligible and post-switch windows, and also at most one percentage point in each of the 18 strength/source/delay strata. Report original pooled criterion and this stricter per-cell check. Full always-write and Huber are unrestricted controls. Huber has no neural memory.',
        endpoints='Per-trajectory post-switch position RMSE and dt times summed squared control for 300 ticks. Average over 54 cells within scene. Primary contrasts are physics24 minus comparator in native units. Negative favors physics24. Report descriptive effects by source and delay.',
        inference='10000 paired scene-cluster bootstrap replicates, percentile Bonferroni two-sided 95% family over seven comparisons x two endpoints, shared scene bootstrap indices. All 384 scenarios, conditional on fits. No independently validated deployment threshold.',
        bootstrap_seed=189170001,tie_rng='189300001+cell index, paired across methods, independent of plant streams',
        hashes={str(p):sha(p) for p in [Path(__file__),root/'engine.py',e.P/'protocol.json',e.P/'checkpoint.pt',e.P/'summary.json']},observers=hashes))
    if not (root/'lock.json').exists():save('lock.json',dict(protocol=sha(root/'protocol.json'),time=now()))
    assert json.loads((root/'lock.json').read_bytes())['protocol']==sha(root/'protocol.json')
    freeze('causality_checks.json',e.verify(models,nets))
    calibration={}
    for stage,ids in split.items():
        path=root/stage;path.mkdir(exist_ok=True)
        title='独立校准' if stage=='calibration' else '新场景逐包闭环'
        update(stage,0,54,title+'，固定门控权重，配对8种控制方案')
        base=e.di.bank(ids);t=time.monotonic();num=0
        for i,(s,r,d,fit) in enumerate(cells):
            dest=path/f'cell_{i:02d}.npz'
            if not dest.exists():
                out=e.run(base,s,r,d,models[fit],nets,189300001+i,calibration.get(d))
                if not all(np.isfinite(x).all() for x in out.values()):raise ArithmeticError('nonfinite')
                if stage=='calibration':
                    np.testing.assert_allclose(out['rmse'][:6],np.tile(out['rmse'][6],(6,1)),atol=1e-9,rtol=0)
                    np.testing.assert_allclose(out['effort'][:6],np.tile(out['effort'][6],(6,1)),atol=1e-9,rtol=0)
                data=io.BytesIO();np.savez(data,ids=ids,**out);save(dest,data.getvalue());num+=1
            with np.load(dest) as f:
                assert np.array_equal(ids,f['ids']) and f['rmse'].shape==(8,len(ids))
            eta=(time.monotonic()-t)/max(num,1)*(53-i)
            update(stage,i+1,54,f'{title}，{len(ids)} 场景，{s}× {r} {d*20} ms',eta,scene_count=len(ids),policy_runs=(i+1)*len(ids)*8 if stage=='evaluation' else 0)
        freeze(path/'checksums.json',{p.name:sha(p) for p in sorted(path.glob('cell*.npz'))})
        if stage=='calibration':
            for d in (0,2,4):
                vals=[]
                for i,c in enumerate(cells):
                    if c[2]==d:
                        with np.load(path/f'cell_{i:02d}.npz') as f:vals.append(f['calibration'].reshape(6,-1))
                calibration[d]=e.calibrate(np.concatenate(vals,axis=1))
            freeze('calibration_by_age.json',{str(k*20):[x.tolist() for x in v] for k,v in calibration.items()})
            if not (root/'evaluation_lock.json').exists():save('evaluation_lock.json',dict(time=now(),protocol=sha(root/'protocol.json'),calibration=sha(root/'calibration_by_age.json'),sources=sha(path/'checksums.json')))
            fixed=json.loads((root/'evaluation_lock.json').read_bytes())
            assert fixed['protocol']==sha(root/'protocol.json') and fixed['calibration']==sha(root/'calibration_by_age.json') and fixed['sources']==sha(path/'checksums.json')
    update('paired_analysis',0,1,'配对场景重采样，14项同时区间')
    arr={key:[] for key in ('rmse','effort','eligible_rate','post_rate','whole_rate')}
    for i in range(54):
        with np.load(root/'evaluation'/f'cell_{i:02d}.npz') as f:
            for key in arr:arr[key].append(f[key])
    arr={k:np.stack(v) for k,v in arr.items()}
    n=len(split['evaluation']);rng=np.random.default_rng(189170001)
    idx=rng.integers(0,n,(10000,n),dtype=np.int32);alpha=.05/28
    results={};conditions={}
    def means(a):
        return {k:dict(zip(modes,v.mean(axis=(0,2)).tolist())) for k,v in a.items()}
    for s,r,d in itertools.product((.5,1.,1.5),('q_up','r_up'),(0,2,4)):
        ix=[i for i,c in enumerate(cells) if tuple(c[:3])==(s,r,d)]
        conditions[f'{s}_{r}_{d*20}ms']=means({k:v[ix] for k,v in arr.items()})
    for i,name in enumerate(modes[1:],1):
        rec={}
        if i<=5:
            gaps={k:float(100*(arr[k][:,0]-arr[k][:,i]).mean()) for k in ('eligible_rate','post_rate')}
            rec['rate_gap_pp']=gaps;rec['rate_match']=all(abs(v)<=1 for v in gaps.values())
            rec['max_abs_condition_gap_pp']={k:max(abs(100*(z[k][modes[0]]-z[k][name])) for z in conditions.values()) for k in gaps}
            rec['pooled_rate_match']=rec['rate_match']
            rec['rate_match']=bool(rec['rate_match'] and max(rec['max_abs_condition_gap_pp'].values())<=1)
        for key in ('rmse','effort'):
            u=arr[key][:,0].mean(0);v=arr[key][:,i].mean(0);diff=u-v
            lo,hi=np.quantile(diff[idx].mean(1),[alpha,1-alpha])
            rec[key]={'mean_difference':float(diff.mean()),'pct_of_comparator_mean':float(100*diff.mean()/v.mean()),
                      'simultaneous95':[float(lo),float(hi)]}
        results[name]=rec
    summary=dict(scope='Repeated policy with prospectively independent scenarios, conditional on frozen weights. Implicit time reference available from task command. Simulation only.',
        method_order=modes,policy_contrast='physics24 minus comparator. Negative favors learned gate.',scenario_count=n,rollouts=54*n*8,
        means=means(arr),results=results,by_condition=conditions,protocol=sha(root/'protocol.json'),eval=sha(root/'evaluation'/'checksums.json'),finished=now())
    save('summary.json',summary)
    d=results['innovation']
    update('policy_complete',54,54,f"相对创新阈值门，跟踪变化 {d['rmse']['pct_of_comparator_mean']:+.2f}% ，控制代价变化 {d['effort']['pct_of_comparator_mean']:+.2f}%",0,state='complete',policy_runs=summary['rollouts'],rate_matched=all(q.get('rate_match',True) for q in results.values()))
if __name__=='__main__':
    try:main()
    except Exception as exc:
        traceback.print_exc();update('exception',0,1,repr(exc),state='failed');raise
