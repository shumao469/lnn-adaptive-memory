"""Frozen paired cart-pole validation against adaptive and robust Kalman filters."""
import os,sys,json,math,time,hashlib,traceback,argparse
from pathlib import Path
from datetime import datetime,timezone
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
import numpy as np, torch
from cartpole_interface import _Simulator,_feature,metadata,make_tape,_FRAME_SKIP
from cartpole_innovation import InstrumentedDelayedKalman,event_vector
from cartpole_kalman_baselines import AdaptiveInnovationKalman,RobustHuberKalman
from cartpole_gain_model import GainResidual
torch.set_num_threads(1)

def write(path,obj):
 p=HERE/path;q=p.with_suffix(p.suffix+'.tmp');payload=json.dumps(obj,indent=2,allow_nan=False)
 q.write_text(payload,encoding='utf8')
 for attempt in range(30):
  try:os.replace(q,p);return
  except PermissionError:
   if attempt==29:
    p.write_text(payload,encoding='utf8');q.unlink(missing_ok=True);return
   time.sleep(.05)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(arm,fit):
 p=HERE/f'cartpole_train_development_{arm}_seed_{fit}.pt';c=torch.load(p,map_location='cpu',weights_only=True)
 m=GainResidual(c['adaptive'],hidden=c['hidden']);m.load_state_dict(c['state_dict'],strict=True);return m.eval()

def rollout(seed,regime,delay,tau,arm,model,horizon=120):
 plant,packets,forces,tape_sha,switch=make_tape(seed,regime,delay,horizon)
 sim=_Simulator('inverted_pendulum');info=metadata('inverted_pendulum')
 if arm=='adaptive_kf':obs=AdaptiveInnovationKalman(info)
 elif arm=='robust_kf':obs=RobustHuberKalman(info,clip=2.5)
 else:obs=InstrumentedDelayedKalman(info)
 sim.reset(plant);previous=np.zeros(1);actual=0.;ang=[];cart=[];energy=0.;sat=0;reason=None
 hidden=model.initial(1) if model is not None else None;events=0
 try:
  with torch.inference_mode():
   for tick in range(horizon):
    truth=sim.state();raw=_feature(packets,tick,truth,sim.dt,previous);base=obs(raw);estimate=base
    if model is not None:
     ev=event_vector(obs,tick,sim.dt)
     residual,hidden,_=model.step(torch.as_tensor(base,dtype=torch.float32)[None,:],torch.as_tensor(ev)[None,:],hidden)
     estimate=base+residual[0].numpy();events+=int(ev[2:4].sum())
    if arm=='oracle_state':estimate=truth
    request=float(sim.command(estimate,tick)[0]);sat+=int(abs(request)>=sim.limit[0])
    start=actual;step=float(sim.model.opt.timestep);subforces=[];sim.data.qfrc_applied[:]=0.;sim.data.qfrc_applied[0]=forces[tick]
    for j in range(_FRAME_SKIP):
     applied=request if tau<=0 else request+(start-request)*math.exp(-(j+.5)*step/tau)
     sim.data.ctrl[:]=applied/sim.gears;subforces.append(applied);sim.mj.mj_step(sim.model,sim.data,nstep=1)
    energy+=step*sum(v*v for v in subforces)
    actual=request if tau<=0 else request+(start-request)*math.exp(-sim.dt/tau)
    sim.mj.mj_forward(sim.model,sim.data);new=sim.state();reason=sim.failure(new)
    ang.append(float(new[1]));cart.append(float(new[0]));previous=np.array([float(np.mean(subforces))])
    if reason:break
  n=len(ang)
  if reason:
   ang += [math.copysign(.35,ang[-1] if ang else 1.)]*(horizon-n)
   cart += [math.copysign(.90,cart[-1] if cart else 1.)]*(horizon-n)
  return {'seed':seed,'regime':regime,'delay_ms':delay*40,'tau_actuator_s':tau,'arm':arm,
   'tape_sha256':tape_sha,'ticks':n,'failure':reason,
   'pole_angle_rmse_rad':float(np.sqrt(np.mean(np.square(ang)))),
   'cart_position_rmse_m':float(np.sqrt(np.mean(np.square(cart)))),
   'applied_force_squared_integral_N2s':float(energy),'energy_incomplete_if_failed':bool(reason),
   'saturation_fraction_observed':sat/max(n,1),'accepted_events':events,
   'adaptive_q_scale':float(obs.q_scale) if arm=='adaptive_kf' else None}
 finally:sim.close()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 protocol=json.loads((HERE/'cartpole_kalman_validation_protocol.json').read_text(encoding='utf8'))
 smoke=a.smoke
 seeds=[1959001,1959002] if smoke else protocol['evaluation_scenes']
 conditions=[('r_up',2,.08),('q_up',1,0.)] if smoke else [tuple(x) for x in protocol['conditions']]
 fits=[21] if smoke else protocol['fits']
 tag='cartpole_kalman_smoke' if smoke else 'cartpole_kalman_validation'
 models={(arm,fit):load(arm,fit) for arm in ('fixed','adaptive') for fit in fits}
 rows=[];total=len(seeds)*len(conditions)*(2*len(fits)+4);done=0;start=time.monotonic()
 outpath=HERE/(tag+'_rows.jsonl');prog=HERE/(tag+'_progress.json')
 def progress(status='running',**kw):
  write(Path(prog.name),{'status':status,'phase':tag,'completed':done,'total':total,'rows':len(rows),
   'pid':os.getpid(),'elapsed_seconds':round(time.monotonic()-start,2),
   'eta_seconds':round((time.monotonic()-start)*(total-done)/max(done,1),2),
   'updated_at':datetime.now(timezone.utc).isoformat(),**kw})
 progress()
 with outpath.open('w',encoding='utf8') as f:
  for regime,delay,tau in conditions:
   for seed in seeds:
    methods=[(arm,fit,models[(arm,fit)]) for arm in ('fixed','adaptive') for fit in fits]
    methods += [('nominal_kf',None,None),('adaptive_kf',None,None),('robust_kf',None,None),('oracle_state',None,None)]
    for arm,fit,model in methods:
     row=rollout(int(seed),str(regime),int(delay),float(tau),arm,model);row['fit']=fit
     f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();rows.append(row);done+=1
     if done%8==0 or done==total:progress()
 keys={}
 for row in rows:keys.setdefault((row['seed'],row['regime'],row['delay_ms'],row['tau_actuator_s']),set()).add(row['tape_sha256'])
 if any(len(v)!=1 for v in keys.values()):raise RuntimeError('paired exogenous tape hashes differ')
 result={'status':'completed','scope':'smoke only' if smoke else 'frozen new-scene paired development validation; not original S3 holdout',
  'rollouts':done,'paired_scene_conditions':len(keys),'all_tape_hashes_match':True,
  'failures':sum(bool(r['failure']) for r in rows),'elapsed_seconds':round(time.monotonic()-start,2),
  'rows':str(outpath),'protocol_sha256':sha(HERE/'cartpole_kalman_validation_protocol.json')}
 write(Path(tag+'_summary.json'),result)
 if not smoke:write(Path('next_robot_progress.json'),{'status':'completed','phase':'cartpole_kalman_validation','completed':done,'total':total,
  'elapsed_seconds':result['elapsed_seconds'],'message':'新场景配对 Kalman 比较完成，等待锁定统计脚本分析。','summary':str(HERE/'cartpole_kalman_validation_summary.json')})
if __name__=='__main__':
 try:main()
 except Exception as e:
  tag='cartpole_kalman_smoke' if '--smoke' in sys.argv else 'cartpole_kalman_validation'
  write(Path(tag+'_progress.json'),{'status':'failed','phase':tag,'error':repr(e),'traceback':traceback.format_exc(),'updated_at':datetime.now(timezone.utc).isoformat()});raise
