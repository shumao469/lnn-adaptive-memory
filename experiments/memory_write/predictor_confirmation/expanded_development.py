"""Prospective expanded *development* check of a frozen single-write ensemble."""
import argparse,hashlib,itertools,json,os,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ORIGINAL=ROOT/'double_integrator'
sys.path.insert(0,str(ORIGINAL));import run as pipeline;import pilot_engine as engine
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 out=HERE/('expanded_smoke' if a.smoke else 'expanded_development');out.mkdir(exist_ok=True)
 torch.set_num_threads(1);engine.GATE_MODEL=None;bank,hashes=engine.models()
 checkpoint=HERE/'run/development_checkpoint.pt';original_proto=json.loads((HERE/'run/protocol.json').read_text())
 scenes=list(range(9523001,9523193)) if not a.smoke else list(range(9524001,9524003))
 forbidden=set(original_proto['train_scenes']+original_proto['development_validation_scenes']+original_proto['conditional_confirmation_scenes'])
 assert not forbidden.intersection(scenes)
 tasks=list(itertools.product((.5,1.,1.5),('q_up','r_up'),(0,2,4),engine.FITS))
 if a.smoke:tasks=[(.5,'q_up',0,engine.FITS[0]),(1.5,'r_up',4,engine.FITS[0])]
 proto={'kind':'wiring smoke only' if a.smoke else 'expanded post-failure development check, not independent confirmation',
   'scenes':scenes,'strengths':[.5,1.,1.5],'regimes':['q_up','r_up'],'delay_ms':[0,40,80], 'observer_fits':list(engine.FITS),
   'no_retraining':'existing three-network checkpoint and training statistics fixed before generation',
   'original_development_gate':'each strength model accuracy >= training-constant accuracy + 5 percentage points AND Bonferroni simultaneous scene-cluster 95% bootstrap lower > 0',
   'other_descriptive_metrics':'balanced accuracy and validation-sample majority class oracle; oracle is not deployable',
   'bootstrap_seed':12011976,'bootstrap_draws':10000,'base_observer_hashes':hashes,
   'source_sha256':{q.relative_to(ROOT).as_posix():sha(q) for q in [Path(__file__),checkpoint,HERE/'run/protocol.json',ORIGINAL/'pilot_engine.py',ORIGINAL/'run.py']},
   'scope':'Post-failure additional development. Original conditional 64 scenes reserved; no protected S3 holdout claim.'}
 proto=json.loads(json.dumps(proto));path=out/'protocol.json'
 if path.exists():
  if json.loads(path.read_text(encoding='utf-8'))!=proto:raise RuntimeError('frozen protocol or source changed')
 else:write(path,proto)
 chk=torch.load(checkpoint,map_location='cpu',weights_only=False);nets=[]
 for state in chk['states']:
  n=torch.nn.Sequential(torch.nn.Linear(7,16),torch.nn.Tanh(),torch.nn.Linear(16,2));n.load_state_dict(state);n.eval();nets.append(n)
 start=time.monotonic();rows=[]
 def progress(done,stage='paired_development',**extra):
  elapsed=time.monotonic()-start;d={'status':'running','stage':stage,'completed':done,'total':len(tasks),'pid':os.getpid(),'updated_at':now(),
   'elapsed_seconds':round(elapsed,2),'eta_seconds':round(elapsed*(len(tasks)-done)/done,1) if done else None}
  d.update(extra);write(out/'progress.json',d);print(json.dumps(d),flush=True)
 progress(0)
 for done,(strength,regime,delay,fit) in enumerate(tasks,1):
  p=out/'cells'/f'cell_{strength:g}_{regime}_{delay}_{fit}.json'
  if p.exists(): vals=json.loads(p.read_text(encoding='utf-8'))
  else:
   vals=pipeline.rows_for(regime,delay,strength,fit,bank[fit],tuple(scenes))
   if len(vals)!=len(scenes):raise RuntimeError('missing or duplicate paired rows')
   write(p,vals)
  rows.extend(vals);progress(done,rows=len(rows),cell=[strength,regime,delay*20,fit])
 if a.smoke:
  write(out/'summary.json',{'status':'completed','role':'wiring only','rows':len(rows)});
  write(out/'progress.json',{'status':'completed','stage':'smoke','updated_at':now(),'elapsed_seconds':round(time.monotonic()-start,2)});return
 x=np.array([[r[k] for k in pipeline.COLUMNS] for r in rows],np.float32)
 with torch.no_grad():pred=np.stack([n(torch.tensor((x-chk['xmean'])/chk['xstd'])).numpy()*chk['ystd']+chk['ymean'] for n in nets]).mean(0)[:,0]<0
 actual=np.array([r['tracking_rmse_delta']<0 for r in rows]);baseline=bool(chk['ymean'][0]<0)
 rng=np.random.default_rng(12011976);metrics={}
 for strength in (.5,1.,1.5):
  idx=np.array([i for i,r in enumerate(rows) if r['strength']==strength]);y=actual[idx];p=pred[idx]
  tp=int((y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum());fp=int((~y&p).sum());v=[]
  for scene in scenes:
   sel=np.array([i for i in idx if rows[i]['scene']==scene]);
   if len(sel)!=18:raise RuntimeError('bad grouped sample count')
   v.append(np.mean((pred[sel]==actual[sel]).astype(float)-(baseline==actual[sel]).astype(float)))
  v=np.asarray(v);boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1);lo,hi=map(float,np.quantile(boot,[.05/6,1-.05/6]));mean=float(v.mean())
  metrics[str(strength)]={'accuracy':float(np.mean(p==y)),'baseline_accuracy':float(np.mean(baseline==y)),
   'accuracy_difference':mean,'familywise_95_ci':[lo,hi],'balanced_accuracy':float((tp/(tp+fn)+tn/(tn+fp))/2),
   'majority_oracle_accuracy_descriptive':float(max(np.mean(y),np.mean(~y))), 'negative_prevalence':float(np.mean(y)),
   'confusion':{'tp_improvement':tp,'fn_improvement':fn,'tn_no_improvement':tn,'fp_improvement':fp},'scene_clusters':len(v),'pass':bool(mean>=.05 and lo>0)}
 result={'status':'completed','scope':'additional development following failed original development gate, not original independent confirmation',
  'metrics':metrics,'passes_development_check':all(m['pass'] for m in metrics.values()),'original_confirmation_launched':False,
  'checkpoint_sha256':sha(checkpoint),'elapsed_seconds':round(time.monotonic()-start,2)}
 write(out/'summary.json',result);write(out/'progress.json',{'status':'completed','stage':'expanded_development_complete','completed':len(tasks),'total':len(tasks),
   'updated_at':now(),'elapsed_seconds':result['elapsed_seconds'],'eta_seconds':0,'passes_development_check':result['passes_development_check']})
if __name__=='__main__':
 try:main()
 except Exception as e:
  traceback.print_exc();out=HERE/('expanded_smoke' if '--smoke' in sys.argv else 'expanded_development')
  write(out/'progress.json',{'status':'failed','stage':'exception','error':repr(e),'updated_at':now(),'pid':os.getpid()});raise

