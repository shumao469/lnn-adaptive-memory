"""Paired development-only comparison of hinge-aware EKF to archived neural fits."""
import collections,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
states=[json.loads((P/f).read_text(encoding='utf8')) for f in ('development_progress.json','physics_ekf_development_progress.json')]
if any(s['status']!='completed' for s in states):raise RuntimeError('Required batch incomplete')
neural=[json.loads(x) for x in (P/'development_rows.jsonl').read_text(encoding='utf8').splitlines()]
physics=[json.loads(x) for x in (P/'physics_ekf_development_rows.jsonl').read_text(encoding='utf8').splitlines()]
if len(neural)!=1344 or len(physics)!=192:raise RuntimeError('Unexpected counts')
groups=collections.defaultdict(list)
for x in neural:groups[(x['scenario_id'],x['regime'],x['delay_ms'],x['lag_s'],x['arm'])].append(x)
rng=np.random.default_rng(9720111);cells=[]
for reg in ('q_up','r_up'):
 for delay in (0,40,80):
  for lag in (.02,.1):
   selected=sorted((x for x in physics if (x['regime'],x['delay_ms'],x['lag_s'])==(reg,delay,lag)),key=lambda x:x['scenario_id'])
   if len(selected)!=16:raise ValueError('Mismatch scenario count')
   for arm in ('fixed_tau_fixed_gain','fixed_tau_adaptive_gain'):
    t=[];c=[];baseline=[];neuraltrack=[];predelta=[];fail=[]
    for r in selected:
     q=groups[(r['scenario_id'],reg,delay,lag,arm)]
     if len(q)!=3 or any(r['tape_sha256']!=x['tape_sha256'] for x in q):raise ValueError('Pair mismatch')
     nt=np.mean([x['tracking_rmse'] for x in q]);nc=np.mean([x['applied_control_integral'] for x in q])
     t.append(nt-r['tracking_rmse']);c.append(nc-r['applied_control_integral']);baseline.append(r['applied_control_integral']);neuraltrack.append(nt);predelta.append(r['tracking_rmse']);fail.append(r['failed'])
    t=np.array(t);c=np.array(c);bs=rng.integers(0,16,(10000,16));a=.05/48
    cells.append({'regime':reg,'delay_ms':delay,'lag_s':lag,'scenarios':16,'neural_arm':arm,'mean_tracking_neural_minus_physics_ekf':float(t.mean()),'tracking_48_comparison_bonferroni_95ci':np.quantile(t[bs].mean(axis=1),[a/2,1-a/2]).tolist(),
     'mean_applied_effort_neural_minus_physics_ekf':float(c.mean()),'effort_48_comparison_bonferroni_95ci':np.quantile(c[bs].mean(axis=1),[a/2,1-a/2]).tolist(),
     'effort_relative_difference_percent':float(c.mean()/np.mean(baseline)*100),'tracking_neural':float(np.mean(neuraltrack)),'tracking_ekf':float(np.mean(predelta)),'ekf_failures':int(sum(fail))})
out={'scope':'development comparison, chosen after pilot outcomes; descriptive Bonferroni bootstrap, not independent confirmatory evidence',
     'paired_unit':'scenario, three neural fits averaged within scenario, EKF run once per scenario','comparison':'fixed-tau fixed neural gain and fixed-tau adaptive neural gain, each minus dynamics-aware adaptive EKF; 48-comparison Bonferroni adjustment',
     'physics_model_privilege':'EKF is given correct nominal nonlinear sine/damping model and applied control; no true Q/R or switch labels; neural residual uses old integrator KF.',
     'input_sha256':{f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ('development_rows.jsonl','physics_ekf_development_rows.jsonl')},'cells':cells}
(P/'physics_ekf_comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
print('summarized',len(physics),'physics EKF rollouts over',len(cells),'paired cells')
