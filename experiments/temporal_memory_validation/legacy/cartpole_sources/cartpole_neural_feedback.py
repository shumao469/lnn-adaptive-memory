"""New-scenario cart-pole neural gain paired DEVELOPMENT feedback evaluation."""
import os,sys,json,math,time,hashlib,traceback
from pathlib import Path
from datetime import datetime,timezone
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
import numpy as np, torch
from cartpole_interface import _Simulator,_feature,metadata,make_tape,_FRAME_SKIP
from cartpole_innovation import InstrumentedDelayedKalman,event_vector
from cartpole_gain_model import GainResidual
torch.set_num_threads(1)
def write(name,obj):
 p=HERE/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');os.replace(q,p)
def load(arm,fit):
 p=HERE/f'cartpole_train_development_{arm}_seed_{fit}.pt'; chk=torch.load(p,map_location='cpu',weights_only=True)
 m=GainResidual(chk['adaptive'],hidden=chk['hidden']);m.load_state_dict(chk['state_dict'],strict=True);return m.eval()
def one(seed,regime,delay,tau,arm,model,horizon=120):
 plant,packets,forces,sha,switch=make_tape(seed,regime,delay,horizon);sim=_Simulator('inverted_pendulum');info=metadata('inverted_pendulum');kf=InstrumentedDelayedKalman(info);sim.reset(plant)
 prev=np.zeros(1);actual=0.; errors=[]; energy=0.;saturation=0;reason=None;hidden=model.initial(1) if model else None;events=0
 try:
  with torch.inference_mode():
   for tick in range(horizon):
    truth=sim.state();raw=_feature(packets,tick,truth,sim.dt,prev);base=kf(raw);ev=event_vector(kf,tick,sim.dt);estimate=base
    if model is not None:
     residual,hidden,diag=model.step(torch.as_tensor(base,dtype=torch.float32)[None,:],torch.as_tensor(ev)[None,:],hidden);estimate=base+residual[0].numpy();events+=int(ev[2:4].sum())
    if arm=='oracle_state':estimate=truth
    request=float(sim.command(estimate,tick)[0]);saturation+=int(abs(request)>=sim.limit[0]);start=actual;step=float(sim.model.opt.timestep);forces_applied=[];sim.data.qfrc_applied[:]=0.;sim.data.qfrc_applied[0]=forces[tick];before=sim.data.time
    for j in range(_FRAME_SKIP):
     u=request if tau<=0 else request+(start-request)*math.exp(-(j+.5)*step/tau);sim.data.ctrl[:]=u/sim.gears;forces_applied.append(u);sim.mj.mj_step(sim.model,sim.data,nstep=1)
    energy+=step*sum(u*u for u in forces_applied);actual=request if tau<=0 else request+(start-request)*math.exp(-sim.dt/tau);sim.mj.mj_forward(sim.model,sim.data);sim.numerical_failure=not math.isclose(sim.data.time,before+sim.dt,abs_tol=1e-9)
    new=sim.state();reason=sim.failure(new);err=sim.tracking_error(new);errors.append(float(max(.35,err) if reason else err));prev=np.array([np.mean(forces_applied)])
    if reason:break
  n=len(errors); errors+= [max(.35,errors[-1] if errors else .35)]*(horizon-n)
  return {'seed':seed,'regime':regime,'delay_ms':delay*40,'tau_actuator_s':tau,'arm':arm,'tape_sha256':sha,'ticks':n,'failure':reason,'pole_angle_rmse_rad':float(np.sqrt(np.mean(np.square(errors)))),'applied_force_squared_integral_N2s':float(energy),'energy_incomplete_if_failed':bool(reason),'saturation_fraction_observed':saturation/max(n,1),'accepted_events':events}
 finally:sim.close()
def main():
 seeds=list(range(1434001,1434009));fits=[21,22,23];conditions=[(r,d,t) for r in ['q_up','r_up'] for d in [0,1,2] for t in [0.,.08]];models={(a,f):load(a,f) for a in ['fixed','adaptive'] for f in fits}
 summary=json.loads((HERE/'cartpole_train_development_summary.json').read_text()); ck={m['checkpoint']:m['sha256'] for m in summary['metrics']}
 for name,sha in ck.items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha
 config={'scope':'new-scenario development feedback, not independent confirmation or protected S3','seeds':seeds,'conditions':conditions,'fits':fits,'methods':'fixed/adaptive gain each 3 fits, fixed nominal delayed KF, and full-state oracle','preprocessing':'common controller, same exogenous disturbance tapes and source-aligned delays, applied actuator force in observers','checkpoint_hashes':ck,'comparison':'scenario-paired summaries only, no prospective statistical hypothesis claim','failure':'failure counted and angle error padded .35 rad; cost is incomplete if failure and not used for efficacy','thresholds':'existing 20% effort threshold not changed; pole angle physical tolerance not yet preregistered'}
 write('cartpole_feedback_development_protocol.json',config);total=len(conditions)*len(seeds)*(2*len(fits)+2);done=0;beg=time.monotonic();rows=[];f=(HERE/'cartpole_feedback_development_rows.jsonl').open('w',encoding='utf8')
 try:
  for regime,delay,tau in conditions:
   for seed in seeds:
    for arm,fit in [('fixed',x) for x in fits]+[('adaptive',x) for x in fits]+[('kf',None),('oracle_state',None)]:
     row=one(seed,regime,delay,tau,arm,models.get((arm,fit)));row['fit']=fit;f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();rows.append(row);done+=1
     if done%8==0:
      elapsed=time.monotonic()-beg;write('next_robot_progress.json',{'status':'running','phase':'cartpole_neural_feedback_development','completed':done,'total':total,'elapsed_seconds':round(elapsed,2),'eta_seconds':round(elapsed*(total-done)/done,2),'pid':os.getpid(),'neural_gain_training':'completed_offline_only','message':'新场景配对闭环开发评价；尚非独立确证。'})
 finally:f.close()
 groups={}
 for row in rows:groups.setdefault((row['seed'],row['regime'],row['delay_ms'],row['tau_actuator_s']),set()).add(row['tape_sha256'])
 if any(len(v)!=1 for v in groups.values()):raise RuntimeError('paired tape drift')
 result={'status':'completed','scope':'development feedback, not independent confirmation','total':done,'matched_pairs':len(groups),'hashes_match':True,'failed':sum(bool(r['failure']) for r in rows),'elapsed_seconds':round(time.monotonic()-beg,2),'rows':str(HERE/'cartpole_feedback_development_rows.jsonl')};write('cartpole_feedback_development_summary.json',result)
 write('next_robot_progress.json',{'status':'completed','phase':'cartpole_neural_feedback_development','completed':done,'total':total,'elapsed_seconds':result['elapsed_seconds'],'message':'新场景配对闭环开发评价完成；尚需分析与独立确认。','summary':str(HERE/'cartpole_feedback_development_summary.json'),'neural_gain_training':'completed_offline_only'})
if __name__=='__main__':
 try:main()
 except Exception as e:write('next_robot_progress.json',{'status':'failed','phase':'cartpole_neural_feedback_development','message':str(e),'traceback':traceback.format_exc()});raise
