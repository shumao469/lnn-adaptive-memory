"""Predeclared watcher: confirm on fresh seeds only if expanded development passes."""
import hashlib,itertools,json,os,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ORIGINAL=ROOT/'double_integrator'
sys.path.insert(0,str(ORIGINAL));import run as pipeline;import pilot_engine as engine
OUT=HERE/'new_conditional_confirmation';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);t=path.with_suffix(path.suffix+'.tmp')
 t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,path)
def main():
 torch.set_num_threads(1);engine.GATE_MODEL=None
 old=json.loads((HERE/'run/protocol.json').read_text());exp=HERE/'expanded_development'; exproto=json.loads((exp/'protocol.json').read_text())
 scenes=list(range(9525001,9525193))
 forbidden=set(old['train_scenes']+old['development_validation_scenes']+old['conditional_confirmation_scenes']+exproto['scenes'])
 assert not forbidden.intersection(scenes)
 checkpoint=HERE/'run/development_checkpoint.pt';tasks=list(itertools.product((.5,1.,1.5),('q_up','r_up'),(0,2,4),engine.FITS))
 proto={'kind':'predeclared new scenario confirmation conditional on expanded development, not original S3 or original 64-scene protocol',
  'scenes':scenes,'strengths':[.5,1.,1.5],'regimes':['q_up','r_up'],'delay_ms':[0,40,80],'observer_fits':list(engine.FITS),
  'release_rule':'each strength improvement >=5 percentage points versus frozen training constant and Bonferroni scene-cluster 95% lower >0',
  'activation':'Only after expanded development summary reports all three strengths pass and the recorded frozen checkpoint matches',
  'bootstrap_seed':12011976,'bootstrap_draws':10000,
  'source_sha256':{q.relative_to(ROOT).as_posix():sha(q) for q in [Path(__file__),checkpoint,HERE/'run/protocol.json',exp/'protocol.json',ORIGINAL/'pilot_engine.py',ORIGINAL/'run.py']},
  'scope':'fresh scenarios with same frozen learned model and same observer fits; not independently implemented model, not protected S3 holdout.'}
 proto=json.loads(json.dumps(proto));protocol=OUT/'protocol.json'
 if protocol.exists():
  if json.loads(protocol.read_text(encoding='utf-8'))!=proto:raise RuntimeError('source or frozen confirmation protocol drift')
 else:write(protocol,proto)
 progress=OUT/'progress.json';summary=exp/'summary.json';prior=exp/'progress.json';start=time.monotonic()
 while not summary.exists():
  if prior.exists():
   st=json.loads(prior.read_text(encoding='utf-8'))
   if st.get('status')=='failed':
    write(progress,{'status':'stopped','stage':'expanded_development_failed','updated_at':now(),'source_error':st.get('error')});return
  write(progress,{'status':'waiting','stage':'await_expanded_development','updated_at':now(),'pid':os.getpid(),'elapsed_seconds':round(time.monotonic()-start,2)})
  time.sleep(8)
 result=json.loads(summary.read_text(encoding='utf-8'))
 checks=[result['metrics'][str(s)] for s in (.5,1.,1.5)]
 passed=all(m['accuracy_difference']>=.05 and m['familywise_95_ci'][0]>0 and m['pass'] for m in checks)
 if result.get('checkpoint_sha256')!=sha(checkpoint):raise RuntimeError('expanded checkpoint checksum mismatch')
 if not passed:
  write(progress,{'status':'stopped','stage':'expanded_gate_not_passed','updated_at':now(),'release':False,'summary_sha256':sha(summary)});return
 bank,hashes=engine.models();chk=torch.load(checkpoint,map_location='cpu',weights_only=False);nets=[]
 if hashes!=exproto['base_observer_hashes']:raise RuntimeError('observer checkpoint hash mismatch')
 for state in chk['states']:
  n=torch.nn.Sequential(torch.nn.Linear(7,16),torch.nn.Tanh(),torch.nn.Linear(16,2));n.load_state_dict(state);n.eval();nets.append(n)
 rows=[];begin=time.monotonic()
 for done,(strength,regime,delay,fit) in enumerate(tasks,1):
  dest=OUT/'cells'/f'cell_{strength:g}_{regime}_{delay}_{fit}.json'
  if dest.exists(): vals=json.loads(dest.read_text(encoding='utf-8'))
  else:
   vals=pipeline.rows_for(regime,delay,strength,fit,bank[fit],tuple(scenes))
   if len(vals)!=len(scenes):raise RuntimeError('bad paired row count')
   write(dest,vals)
  rows.extend(vals);elapsed=time.monotonic()-begin
  write(progress,{'status':'running','stage':'new_scenario_confirmation','completed':done,'total':len(tasks),'rows':len(rows),'pid':os.getpid(),
   'cell':[strength,regime,delay*20,fit],'updated_at':now(),'elapsed_seconds':round(elapsed,2),'eta_seconds':round(elapsed*(len(tasks)-done)/done,1)})
 x=np.array([[r[k] for k in pipeline.COLUMNS] for r in rows],np.float32)
 with torch.no_grad():pred=np.stack([n(torch.tensor((x-chk['xmean'])/chk['xstd'])).numpy()*chk['ystd']+chk['ymean'] for n in nets]).mean(0)[:,0]<0
 actual=np.array([r['tracking_rmse_delta']<0 for r in rows]);baseline=bool(chk['ymean'][0]<0);rng=np.random.default_rng(12011976);metrics={}
 for strength in (.5,1.,1.5):
  idx=np.array([i for i,r in enumerate(rows) if r['strength']==strength]);y=actual[idx];p=pred[idx];v=[]
  tp=int((y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum());fp=int((~y&p).sum())
  for scene in scenes:
   sel=np.array([i for i in idx if rows[i]['scene']==scene])
   if len(sel)!=18:raise RuntimeError('bad scene cluster size')
   v.append(np.mean((pred[sel]==actual[sel]).astype(float)-(baseline==actual[sel]).astype(float)))
  v=np.array(v);boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(1);lo,hi=map(float,np.quantile(boot,[.05/6,1-.05/6]));m=float(v.mean())
  metrics[str(strength)]={'accuracy':float(np.mean(p==y)),'baseline_accuracy':float(np.mean(baseline==y)),'accuracy_difference':m,
   'familywise_95_ci':[lo,hi],'balanced_accuracy':float((tp/(tp+fn)+tn/(tn+fp))/2),
   'majority_oracle_accuracy_descriptive':float(max(np.mean(y),np.mean(~y))),'scene_clusters':len(v),'pass':bool(m>=.05 and lo>0)}
 final={'status':'completed','scope':proto['scope'],'metrics':metrics,'pass':all(m['pass'] for m in metrics.values()),
   'checkpoint_sha256':sha(checkpoint),'expanded_summary_sha256':sha(summary),'elapsed_seconds':round(time.monotonic()-begin,2)}
 write(OUT/'summary.json',final);write(progress,{'status':'completed','stage':'new_scenario_confirmation_complete','updated_at':now(),
  'elapsed_seconds':final['elapsed_seconds'],'completed':len(tasks),'total':len(tasks),'eta_seconds':0,'pass':final['pass']})
if __name__=='__main__':
 try:main()
 except Exception as e:
  traceback.print_exc();write(OUT/'progress.json',{'status':'failed','stage':'exception','error':repr(e),'updated_at':now(),'pid':os.getpid()});raise

