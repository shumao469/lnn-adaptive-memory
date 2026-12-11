"""Read-only grouped development diagnostics and indicative sample planning."""
import json, math, os, sys
from pathlib import Path
from statistics import NormalDist
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'double_integrator'))
import run as pipeline

def main():
 out=HERE/'run'; proto=json.loads((out/'protocol.json').read_text()); ck=torch.load(out/'development_checkpoint.pt',map_location='cpu',weights_only=False)
 rows=[]
 for p in sorted((out/'develop_pairs').glob('cell_*.json')): rows.extend(json.loads(p.read_text()))
 val=set(proto['development_validation_scenes']); train=set(proto['train_scenes']); subset=[r for r in rows if r['scene'] in val]
 x=np.array([[r[k] for k in pipeline.COLUMNS] for r in subset],np.float32); mu=ck['xmean']; sd=ck['xstd']; ym=ck['ymean']; ys=ck['ystd']
 nets=[]
 for state in ck['states']:
  n=torch.nn.Sequential(torch.nn.Linear(7,16),torch.nn.Tanh(),torch.nn.Linear(16,2));n.load_state_dict(state);n.eval();nets.append(n)
 with torch.no_grad(): pred=np.stack([n(torch.tensor((x-mu)/sd)).numpy()*ys+ym for n in nets]).mean(0)[:,0]<0
 labels=np.array([r['tracking_rmse_delta']<0 for r in subset]); baseline=bool(ym[0]<0)
 rng=np.random.default_rng(521203); z=NormalDist().inv_cdf(1-.05/6); zp=NormalDist().inv_cdf(1-.20/3)
 metrics={}
 def required(d,s):
  if d<=.05:return None
  return int(math.ceil(max(((z+zp)*s/d)**2,(zp*s/(d-.05))**2)))
 for strength in (.5,1.,1.5):
  ii=np.array([i for i,r in enumerate(subset) if r['strength']==strength]); actual=labels[ii]; estimate=pred[ii]; neg=int(actual.sum()); pos=int((~actual).sum())
  tn=int((~estimate & ~actual).sum()); tp=int((estimate & actual).sum()); fp=int((estimate & ~actual).sum()); fn=int((~estimate & actual).sum())
  diffs=[]
  for scene in sorted(val):
   idx=np.array([i for i in ii if subset[i]['scene']==scene]); diffs.append(float(np.mean((pred[idx]==labels[idx]).astype(float)-(baseline==labels[idx]).astype(float))))
  d=np.array(diffs); mean=float(d.mean()); sd_scene=float(d.std(ddof=1)); n=required(mean,sd_scene)
  draws=[]; not_estimable=0
  for _ in range(3000):
   b=d[rng.integers(0,len(d),len(d))]; r=required(float(b.mean()),float(b.std(ddof=1)))
   if r is None:not_estimable+=1
   else:draws.append(r)
  metrics[str(strength)]={'true_negative_target_fraction':neg/len(ii),'model_predicts_negative_fraction':float(estimate.mean()),
    'confusion':{'true_negative_target_pred_negative':tp,'true_negative_target_pred_nonnegative':fn,'true_nonnegative_target_pred_negative':fp,'true_nonnegative_target_pred_nonnegative':tn},
    'balanced_accuracy':(tp/neg+tn/pos)/2,'frozen_train_constant_accuracy':float(np.mean(baseline==actual)),
    'validation_majority_oracle_accuracy_descriptive':max(neg,pos)/len(ii),'model_accuracy':float(np.mean(estimate==actual)),
    'scene_level_difference_mean':mean,'scene_level_sd':sd_scene,'scene_level_variance':float(d.var(ddof=1)),
    'planning_scenes_per_strength_approx':n,'bootstrap_sample_plan_finite_percentiles_5_50_95':list(map(float,np.quantile(draws,[.05,.5,.95]))) if draws else None,
    'bootstrap_fraction_effect_le_5pp_no_finite_plan':not_estimable/3000}
 report={'validation_rows':len(subset),'validation_scenes':len(val),'training_scenes':len(train),'training_target_mean':float(ym[0]),
   'frozen_constant_negative':baseline,'metrics':metrics,
   'planning_assumptions':'Normal approximation to 32 scene-cluster differences with Bonferroni alpha 0.05/3 and union-bound family power >=80% under stable effects, requiring both effect >=5 percentage points and lower CI >0. Bootstrap uncertainty is descriptive, conditioned on the selected model and small development sample, and finite-percentiles exclude replicates whose effect <=5pp. Cross-strength correlation is ignored and power is not guaranteed.',
   'estimated_walltime':'Observed 128 scenarios x 54 cells required ~210 s paired data generation (before fitting) in current load. Extrapolate new scenarios linearly, plus initialization, inference and analysis; machine throughput can change.',
   'boundaries':'Retrospective developer diagnosis. Do not use validation majority as an online deployable predictor. Do not touch original conditional 64 confirmation scenes.'}
 p=HERE/'development_diagnostic.json';p.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

