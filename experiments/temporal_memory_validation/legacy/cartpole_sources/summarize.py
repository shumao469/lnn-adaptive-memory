"""Summarize completed hinge pilot by scenario, treating fitted seeds as nested."""
import hashlib,json,collections
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
state=json.loads((root/'development_progress.json').read_text(encoding='utf8'))
if state['status']!='completed':raise RuntimeError('Development batch is incomplete')
rows=[json.loads(x) for x in (root/'development_rows.jsonl').read_text(encoding='utf8').splitlines()]
plan=json.loads((root/'development_protocol.json').read_text(encoding='utf8'))
if len(rows)!=state['rows']:raise RuntimeError('Row count differs from completion state')
per=collections.defaultdict(list)
for r in rows:per[(r['scenario_id'],r['regime'],r['delay_ms'],r['lag_s'],r['arm'])].append(r)
metrics=('tracking_rmse','position_rmse','velocity_rmse','applied_control_integral','command_integral','saturation_rate','failed')
rng=np.random.default_rng(9719911);B=10000;out=[]
for lag in plan['lags_s']:
 for delay in [20*d for d in plan['delays_ticks']]:
  samples={}
  for reg in plan['regimes']:
   for case in plan['scenarios']:
    key=(case,reg,delay,lag)
    fs=per[key+('fixed_tau_fixed_gain',)];ads=per[key+('fixed_tau_adaptive_gain',)];kfs=per[key+('adaptive_kf',)]
    if len(fs)!=3 or len(ads)!=3 or len(kfs)!=1:raise RuntimeError(f'Unexpected seed count: {key}')
    if len({r['tape_sha256'] for r in fs+ads+kfs})!=1:raise RuntimeError(f'Pair digest mismatch: {key}')
    if {r['model_seed'] for r in fs}!={r['model_seed'] for r in ads}:raise RuntimeError('Unpaired fits')
    vals={arm:{m:float(np.mean([r[m] for r in rr])) for m in metrics} for arm,rr in [('fixed',fs),('adaptive_gain',ads),('adaptive_kf',kfs)]}
    samples[case,reg]=vals
  ids=np.array(plan['scenarios']);draw=rng.integers(0,len(ids),size=(B,len(ids)))
  item={'delay_ms':delay,'lag_s':lag,'scenarios':len(ids),'model_seeds':3,'conditions':{}}
  for reg in plan['regimes']:
   block={}
   for metric in metrics:
    fixed=np.array([samples[int(c),reg]['fixed'][metric] for c in ids])
    adaptive=np.array([samples[int(c),reg]['adaptive_gain'][metric] for c in ids])
    kalman=np.array([samples[int(c),reg]['adaptive_kf'][metric] for c in ids])
    diff=adaptive-fixed; boot=diff[draw].mean(axis=1)
    block[metric]={'fixed':float(fixed.mean()),'adaptive_gain':float(adaptive.mean()),'adaptive_kf':float(kalman.mean()),'difference_adaptive_minus_fixed':float(diff.mean()),'pointwise_95_ci':np.quantile(boot,[.025,.975]).tolist()}
   item['conditions'][reg]=block
  for metric in ('tracking_rmse','applied_control_integral'):
   q=np.array([samples[int(c),'q_up']['adaptive_gain'][metric]-samples[int(c),'q_up']['fixed'][metric] for c in ids]);r=np.array([samples[int(c),'r_up']['adaptive_gain'][metric]-samples[int(c),'r_up']['fixed'][metric] for c in ids])
   v=q-r;boots=v[draw].mean(axis=1);alpha=.05/6
   item[metric+'_QminusR_interaction']={'mean':float(v.mean()),'bonferroni_6_95_ci':np.quantile(boots,[alpha/2,1-alpha/2]).tolist()}
  out.append(item)
data={'scope':'post-hoc descriptive analysis of developmental hinge pilot, not preregistered confirmatory evidence',
      'independent_unit':'scenario ID; average over three matched checkpoint pairs within each scenario; KF one per scenario',
      'uncertainty':'scenario bootstrap 10000; pointwise per condition; 6-cell Bonferroni interaction intervals within each metric family',
      'comparison_direction':'adaptive neural gain minus fixed neural gain, and Q-minus-R interaction',
      'limitations':'integrator-based nominal filters on nonlinear hinged plant; existing checkpoints trained on double integrator; actuator response simulated; no physics-aware calibrated KF; no hardware',
      'source_sha256':hashlib.sha256((root/'development_rows.jsonl').read_bytes()).hexdigest(),'cells':out}
(root/'development_summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
print('Summarized',len(rows),'rollouts across',len(out),'delay-by-lag cells.')
