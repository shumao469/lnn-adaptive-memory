from core import *
import math,numpy as np
def analyze(plan):
    rng=np.random.default_rng(plan['bootstrap_seed'])
    tail=.025/24
    summary={'scope':plan['scope'],'primary_family_comparisons':24,'protocol_sha256':sha(B/'protocol.json'),'tasks':{}}
    for task in TASKS:
        cases=plan['cases'][task];fits=plan['fits'][task]
        arms=MODES+['kf']
        idx={arm:i for i,arm in enumerate(arms)}
        h=np.full((2,len(fits),len(cases),len(arms),4),np.nan)
        for f,opt in enumerate(fits):
            for batch in range(0,len(cases),plan['batch']):
                chunk=read(B/'chunks'/f'{task}_{opt}_{batch}.json')
                need(chunk['digest']==summary['protocol_sha256'],'protocol')
                for a in chunk['rows']:
                    i=plan['conditions'].index(a['cell']);j=cases.index(a['scenario']);k=idx[a['mode']]
                    need(batch<=j<batch+plan['batch'] and np.isnan(h[i,f,j,k,0]),'row index')
                    h[i,f,j,k]=a['tracking_rmse'],a['failed'],a['command_sq_integral_executed'],a['saturation_fraction'] or 0.
        need(np.isfinite(h[:,:,:,:-1]).all() and np.isfinite(h[:,0,:,-1]).all() and np.isnan(h[:,1:,:,-1]).all(),'rows')
        h[:,1:,:,-1]=h[:,0:1,:,-1]
        need(np.array_equal(h[:,:,:,0],h[:,:,:,1]),'sham metrics')
        y=np.log(h[:,:,:,:,0]+1.e-6)
        v=y[:,:,:,2:6]-y[:,:,:,1:2]
        v=np.concatenate([v,(v[1]-v[0])[None]],axis=0)
        a=np.moveaxis(v,-1,1).reshape(12,len(fits),len(cases))
        dat={'comparisons':[],'raw':{},'unique_new_scenarios':len(cases),'fit_seeds':len(fits),'all_shams_equal':True}
        for i,cell in enumerate(plan['conditions']):
            dat['raw'][cell]={}
            for k,arm in enumerate(arms):
                vals=h[i,:1 if arm=='kf' else len(fits),:,k]
                dat['raw'][cell][arm]=dict(mean_tracking_rmse=float(vals[:,:,0].mean()),failures=int(vals[:,:,1].sum()),mean_executed_command_squared_integral=float(vals[:,:,2].mean()),rollouts=vals.shape[0]*vals.shape[1],mean_saturation=float(vals[:,:,3].mean()))
        n=plan['draws'];ns=len(fits);nc=len(cases)
        reps=np.empty((n,12))
        for b in range(0,n,1000):
            sw=rng.multinomial(ns,[1/ns]*ns,size=1000)/ns
            cw=rng.multinomial(nc,[1/nc]*nc,size=1000)/nc
            reps[b:b+1000]=np.einsum('bs,ksc,bc->bk',sw,a,cw,optimize=True)
        means=a.mean((1,2));limits=np.quantile(reps,[tail,1-tail],axis=0)
        for k,(cell,arm) in enumerate((c,m) for c in plan['conditions']+['stress_minus_nominal'] for m in MODES[2:]):
            l,u=limits[:,k];z=means[k]
            dat['comparisons'].append(dict(contrast=cell,arm=arm,mean_log_ratio=float(z),simultaneous_95_log=[float(l),float(u)],
                benefit_pct=100*(-math.expm1(-z)),benefit_pct_simultaneous_95=[100*(-math.expm1(-l)),100*(-math.expm1(-u))],
                lower_exceeds_10pct=bool(l>-math.log(.90)),positive_lower=bool(l>0),upper_below_10pct=bool(u<-math.log(.90))))
        dat['mechanism_pass']=all(i['lower_exceeds_10pct'] for i in dat['comparisons'] if i['arm'] in ['median_tau_clamp','tau_permute'] and i['contrast'] in [plan['conditions'][1],'stress_minus_nominal'])
        dat['static_interaction_pass']=next(i['lower_exceeds_10pct'] for i in dat['comparisons'] if i['arm']=='learned_static' and i['contrast']=='stress_minus_nominal')
        summary['tasks'][task]=dat
    summary['scope_note']='10% is an engineering threshold. Interactions refer to a ratio of ratios. Success is specific to the stated tracking contrasts. Additional intervals are descriptive only.'
    summary['both_tasks_mechanism']=all(d['mechanism_pass'] for d in summary['tasks'].values())
    summary['both_tasks_static']=all(d['static_interaction_pass'] for d in summary['tasks'].values())
    save(B/'analysis.json',summary)
    return summary