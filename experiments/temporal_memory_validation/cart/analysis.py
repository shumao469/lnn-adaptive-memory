"""Scene-cluster analysis, conditional on the fixed fitted networks."""
import numpy as np
from scipy.stats import t,beta
from collections import defaultdict
import math
K=('applied_force_squared_integral_N2s','pole_angle_rmse_rad','cart_position_rmse_m')
C=('adaptive_kf','robust_kf')
def bound(v,alpha=.05/8,two=False):
    n=len(v)
    m=float(np.mean(v))
    u=float(t.ppf(1-alpha/(2 if two else 1),n-1)*np.std(v,ddof=1)/math.sqrt(n))
    return dict(mean=m,lower=m-u,upper=m+u,n=n)
def summarize(rows,plan,bank):
    phase=plan['splits'][bank]
    conds=[(r,d*40,a) for r,d,a in plan['conditions']]
    slots=defaultdict(list)
    tapes=defaultdict(set)
    methods=['fixed','adaptive']
    strategies=plan['strategies'] if bank=='development' else [plan['candidate']]
    candidates=[f'{s}_{a}' for s in strategies for a in methods]
    names=candidates+list(C)
    for row in rows:
        key=(row['seed'],row['regime'],row['delay_ms'],row['tau_actuator_s'])
        assert key[0] in phase and key[1:] in conds and row['arm'] in names
        tapes[key].add(row['tape_sha256'])
        slots[key+(row['arm'],)].append(row)
    assert len(tapes)==len(phase)*len(conds) and all(len(v)==1 for v in tapes.values())
    shape=(len(phase),len(conds))
    arrays={n:np.empty((*shape,4)) for n in names}
    for i,id in enumerate(phase):
        for j,cond in enumerate(conds):
            for n in names:
                runs=slots[(id,*cond,n)]
                assert len(runs)==(3 if n in candidates else 1)
                assert set(v['fit'] for v in runs)==(set(plan['fits']) if n in candidates else {None})
                assert all(v['failure'] or v['ticks']==120 for v in runs)
                arrays[n][i,j]=[np.mean([v[k] for v in runs]) for k in K]+[any(v['failure'] for v in runs)]
    assert all(np.isfinite(a).all() and np.all(a[:,:,0]>0) for a in arrays.values())
    failures=sum(bool(r['failure']) for r in rows)
    out=dict(stage=bank,rollouts=len(rows),paired_conditions=len(tapes),tape_check=True,failures=failures,
             inference='Scene units, fixed training fits. Development results descriptive. Cost invalid for incomplete runs.',
             units=[*K,'failure_any_fit'], raw_means={n:a.mean((0,1)).tolist() for n,a in arrays.items()},
             mechanism={},comparisons={})
    for s in strategies:
        delta=arrays[s+'_adaptive']-arrays[s+'_fixed']
        q=np.array([r=='q_up' for r,_,_ in conds])
        diff=delta[:,q].mean(1)-delta[:,~q].mean(1)
        mi={'units':'adaptive minus fixed Q contrast minus R contrast, applied force squared integral N^2 s',
            'simultaneous_secondary_cost_interaction':bound(diff[:,0],.05/len(strategies),True),
            'mean_delta_Q':delta[:,q].mean((0,1)).tolist(),'mean_delta_R':delta[:,~q].mean((0,1)).tolist(),
            'descriptive_cell_deltas':{'|'.join(map(str,c)):delta[:,i].mean(0).tolist() for i,c in enumerate(conds)},
            'by_actuator_lag_descriptive':{}}
        for a in [0,.08]:
            ix=np.array([l==a for _,_,l in conds])
            mi['by_actuator_lag_descriptive'][str(a)]=(delta[:,q&ix].mean((0,1))-delta[:,~q&ix].mean((0,1))).tolist()
        out['mechanism'][s]=mi
    a=arrays[plan['candidate']+'_adaptive']
    for comp in C:
        b=arrays[comp]
        pair=a-b
        pair[:,:,0]=1-a[:,:,0]/b[:,:,0]
        d=pair.mean(1)
        n=len(d)
        events=int(((a[:,:,3]>0)&(b[:,:,3]==0)).any(1).sum())
        risk=float(beta.ppf(1-.05/8,events+1,n-events)) if events<n else 1.
        metrics={k:bound(d[:,i]) for i,k in enumerate(('force_saving','angle_delta_rad','position_delta_m'))}
        point=dict(force=metrics['force_saving']['mean']>=.20,angle=metrics['angle_delta_rad']['mean']<=.01,
            cart=metrics['position_delta_m']['mean']<=.045,risk=float(d[:,3].mean())<=.05,no_failures=failures==0)
        final=dict(force=metrics['force_saving']['lower']>=.20,angle=metrics['angle_delta_rad']['upper']<=.01,
            cart=metrics['position_delta_m']['upper']<=.045,risk=risk<=.05,no_failures=failures==0)
        out['comparisons'][comp]=dict(**metrics,adverse_scene_events=events,conservative_risk_increase_upper=risk,
            mean_failure_difference=float(d[:,3].mean()),development_point_screen=point,
            adjusted_criteria=final,by_cell_descriptive={'|'.join(map(str,c)):pair[:,i].mean(0).tolist() for i,c in enumerate(conds)})
    out['launch_validation']=bank=='development' and all(all(v['development_point_screen'].values()) for v in out['comparisons'].values())
    out['validated']=bank=='validation' and all(all(v['adjusted_criteria'].values()) for v in out['comparisons'].values())
    return out

