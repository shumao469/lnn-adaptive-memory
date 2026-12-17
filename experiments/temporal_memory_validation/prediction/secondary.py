"""Separate descriptive paired secondary analyses. This script cannot change the locked release."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[name]='1'
import numpy as np
import json
P=Path(__file__).resolve().parent
top=json.loads((P/'summary.json').read_bytes())
s=top['decision_phase']; data=np.load(P/s/'predictions.npz'); n=data['tracking_delta'].shape[-1]
out={'scope':'Post-protocol diagnostic contrasts, separate from the primary release.', 'phase':s,'scenes':n,'results':{}}
methods=['regression7','classification7','context18','forecast_only']
rng=np.random.default_rng(16316101)
ix=rng.integers(0,n,(10000,n),dtype=np.int32)
def summarize(d,scope):
    draws=d[ix].mean(1);alpha=.05/(2*scope)
    return {'mean':float(d.mean()),'bonferroni_95':[float(t) for t in np.quantile(draws,[alpha,1-alpha])]}
for i,key in enumerate(['0.5','1.0','1.5']):
    y=data['tracking_delta'][i];j=data['effort_delta'][i]
    true=y<0; pred=data['physics24'][i]>=.5
    acc=(pred==true).mean(0)
    detail={}
    for m in methods:
        alt=((data[m][i]>=.5)==true).mean(0)
        detail[m]=summarize((acc-alt)*100,len(methods)*3)
    costs={}
    for name,mask in [('skip',pred.astype(float)),('keep',pred.astype(float)-1)]:
        costs[name]={k:summarize((v*mask).mean(0),12) for k,v in [('tracking',y),('effort',j)]}
    out['results'][key]={'accuracy_gain_pp':detail,'single_event_policy_minus_control':costs}
(P/'secondary_diagnostics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
print('Evaluated',s,'using',n,'scene groups')
for key,v in top['summary']['metrics'].items():
    print(key,v['primary'], {m:round(100*v['arms'][m]['accuracy'],2) for m in methods+['physics24']})
    print(v['diagnostics'],out['results'][key])
