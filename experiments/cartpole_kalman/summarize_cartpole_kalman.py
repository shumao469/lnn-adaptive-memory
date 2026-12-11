"""Analyze frozen paired cart-pole Kalman validation with scene-cluster bounds."""
import json,math
from pathlib import Path
import numpy as np
from scipy.stats import t,beta
H=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (H/'cartpole_kalman_validation_rows.jsonl').read_text().splitlines() if x]
fits={}
for r in rows:
 if r['arm'] in ('fixed','adaptive'):
  fits.setdefault((r['seed'],r['regime'],r['delay_ms'],r['tau_actuator_s'],r['arm']),[]).append(r)
cells={}
for key,arr in fits.items():
 cells[key]={k:float(np.mean([x[k] for x in arr])) for k in ('pole_angle_rmse_rad','cart_position_rmse_m','applied_force_squared_integral_N2s')}
 cells[key]['failure']=int(any(x['failure'] for x in arr))
lookup={(r['seed'],r['regime'],r['delay_ms'],r['tau_actuator_s'],r['arm']):r for r in rows if r['arm'] not in ('fixed','adaptive')}
seeds=sorted({r['seed'] for r in rows});conditions=sorted({(r['regime'],r['delay_ms'],r['tau_actuator_s']) for r in rows})
comp_specs={'adaptive_kf':'Adaptive innovation Kalman','robust_kf':'Huber robust Kalman'}
alpha=.05/8;crit=float(t.ppf(1-alpha,len(seeds)-1))
comparisons={}
for comp,label in comp_specs.items():
 vals={k:[] for k in ('effort_saving','angle_rmse_difference','cart_rmse_difference','failure_risk_difference')}
 per_condition={}
 for seed in seeds:
  scene={k:[] for k in vals}
  for regime,delay,tau in conditions:
   neural=cells[(seed,regime,delay,tau,'adaptive')];base=lookup[(seed,regime,delay,tau,comp)]
   if neural['applied_force_squared_integral_N2s']<=0 or base['applied_force_squared_integral_N2s']<=0:raise RuntimeError('nonpositive control cost')
   scene['effort_saving'].append(1-neural['applied_force_squared_integral_N2s']/base['applied_force_squared_integral_N2s'])
   scene['angle_rmse_difference'].append(neural['pole_angle_rmse_rad']-base['pole_angle_rmse_rad'])
   scene['cart_rmse_difference'].append(neural['cart_position_rmse_m']-base['cart_position_rmse_m'])
   scene['failure_risk_difference'].append(neural['failure']-int(bool(base['failure'])))
  for k in vals:vals[k].append(float(np.mean(scene[k])))
 for i,(regime,delay,tau) in enumerate(conditions):
  q={k:[] for k in vals}
  for seed in seeds:
   neural=cells[(seed,regime,delay,tau,'adaptive')];base=lookup[(seed,regime,delay,tau,comp)]
   q['effort_saving'].append(1-neural['applied_force_squared_integral_N2s']/base['applied_force_squared_integral_N2s'])
   q['angle_rmse_difference'].append(neural['pole_angle_rmse_rad']-base['pole_angle_rmse_rad'])
   q['cart_rmse_difference'].append(neural['cart_position_rmse_m']-base['cart_position_rmse_m'])
   q['failure_risk_difference'].append(neural['failure']-int(bool(base['failure'])))
  per_condition[f'{regime}|{delay}ms|tau={tau}s']={k:round(float(np.mean(v)),7) for k,v in q.items()}
 def bound(a):
  a=np.asarray(a,float);m=float(a.mean());se=float(a.std(ddof=1)/math.sqrt(len(a)))
  return {'mean':m,'lower_simultaneous_95_one_sided':m-crit*se,'upper_simultaneous_95_one_sided':m+crit*se,'scene_clusters':len(a)}
 summary={k:bound(v) for k,v in vals.items()}
 no_fail=all(not r['failure'] for r in rows)
 # Zero events make the paired t interval degenerate and unsuitable for a
 # rare-event non-inferiority claim. Add a conservative scene-cluster exact bound.
 ncluster=len(seeds); alpha_arm=.05/8
 neural_events=sum(any(bool(r['failure']) for r in rows if r['seed']==s and r['arm']=='adaptive') for s in seeds)
 comp_events=sum(any(bool(r['failure']) for r in rows if r['seed']==s and r['arm']==comp) for s in seeds)
 neural_upper=float(beta.ppf(1-alpha_arm,neural_events+1,ncluster-neural_events)) if neural_events<ncluster else 1.0
 comp_lower=float(beta.ppf(alpha_arm,comp_events,ncluster-comp_events+1)) if comp_events>0 else 0.0
 conservative_failure_diff_upper=max(-1.0,min(1.0,neural_upper-comp_lower))
 gates={
  'force_effort_at_least_20pct':bool(no_fail and summary['effort_saving']['lower_simultaneous_95_one_sided']>=.20),
  'pole_angle_noninferior_0_01rad':bool(summary['angle_rmse_difference']['upper_simultaneous_95_one_sided']<=.01),
  'cart_position_noninferior_0_045m':bool(summary['cart_rmse_difference']['upper_simultaneous_95_one_sided']<=.045),
  'failure_risk_increase_at_most_5pp':bool(conservative_failure_diff_upper<=.05),
  'no_failures_for_effort_claim':bool(no_fail)}
 summary['failure_risk_difference_conservative_exact_upper_sensitivity']={
  'neural_scene_clusters_with_any_failure':neural_events,'comparator_scene_clusters_with_any_failure':comp_events,
  'per_arm_alpha':alpha_arm,'neural_cluster_failure_upper':neural_upper,
  'comparator_cluster_failure_lower':comp_lower,'risk_difference_upper':conservative_failure_diff_upper,
  'note':'Sensitivity correction because all paired failure differences were zero and the prespecified t interval collapses to zero; do not infer failure risk is zero.'}
 comparisons[comp]={'label':label,'metrics':summary,'gates':gates,'joint_pass':all(gates.values()),'condition_means_descriptive':per_condition}
result={'status':'completed','scope':'frozen new-scene paired validation; development observer fits reused; not original S3 holdout',
 'n_independent_scenario_seeds':len(seeds),'n_conditions':len(conditions),'methods':sorted({r['arm'] for r in rows}),
 'critical_t_one_sided':crit,'familywise_alpha':.05,'comparisons':comparisons,
 'overall_pass':all(x['joint_pass'] for x in comparisons.values()),
 'note':'No threshold tuning from evaluation outcomes. Fixed-gain neural results remain secondary; 12 condition means are descriptive. For the rare-event safety endpoint, a post-analysis conservative exact sensitivity bound supersedes a degenerate zero-variance t interval for interpretation.'}
(H/'cartpole_kalman_validation_analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(json.dumps(result,indent=2,ensure_ascii=False))
