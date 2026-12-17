"""Development-only cart-pole paired plant/sensor/actuator interface audit.
KF vs true-state oracle checks simulation, not the neural gain mechanism.
"""
import os, sys, json, math, time, hashlib, traceback
from pathlib import Path
from datetime import datetime, timezone
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ['LNN_OPERATOR_RUN']) / 'public_training_snapshot/scripts'
sys.path.insert(0,str(SRC))
import numpy as np
from nc_robots import _Simulator, Condition, PositionPackets, _episode_stream, _feature, metadata, _FRAME_SKIP
from nc_stage2_classical import factory as kf_factory

def write(name,obj):
 p=HERE/name; tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def make_tape(seed,regime,delay,horizon):
 plant,sensor=_episode_stream(seed); rng=np.random.default_rng(np.random.SeedSequence([seed,144913]))
 packets=PositionPackets(sensor,horizon,Condition(delay_min=delay,delay_max=delay,noise_sd=1.0))
 switch=horizon//3
 for channel,schedule in enumerate(packets.acquisition):
  for tick,(arrival,z) in schedule.items():
   sd=(.001 if tick<switch or regime=='q_up' else .004)
   schedule[tick]=(arrival,float(z*sd))
 force=rng.normal(size=horizon)*np.where((np.arange(horizon)>=switch)&(regime=='q_up'),.5,.125)
 payload=json.dumps({'sensor':packets.acquisition,'force':force.tolist()},sort_keys=True).encode()
 return plant,packets,force,hashlib.sha256(payload).hexdigest(),switch

def rollout(seed,regime,delay,tau,arm,horizon):
 plant,packets,forces,sha,switch=make_tape(seed,regime,delay,horizon)
 sim=_Simulator('inverted_pendulum'); info=metadata('inverted_pendulum'); observer=kf_factory(dict(info)); sim.reset(plant)
 previous=np.zeros(1); actual=0.; tracking=[]; applied=[]; applied_integral=0.; requested=[]; reasons=[]; trace=[]
 try:
  for tick in range(horizon):
   truth=sim.state(); raw=_feature(packets,tick,truth,sim.dt,previous); estimate=truth if arm=='oracle_state' else observer(raw)
   req=float(sim.command(estimate,tick)[0]); start=actual; h=float(sim.model.opt.timestep); before=float(sim.data.time)
   sim.data.qfrc_applied[:]=0.; sim.data.qfrc_applied[0]=forces[tick]
   physical=[]
   for j in range(_FRAME_SKIP):
    u=req if tau<=0 else req+(start-req)*math.exp(-(j+.5)*h/tau)
    sim.data.ctrl[:]=u/sim.gears; physical.append(u); sim.mj.mj_step(sim.model,sim.data,nstep=1)
   applied_integral+=h*sum(x*x for x in physical)
   actual=req if tau<=0 else req+(start-req)*math.exp(-sim.dt/tau)
   sim.mj.mj_forward(sim.model,sim.data);sim.numerical_failure=not math.isclose(sim.data.time,before+sim.dt,abs_tol=1e-9)
   nxt=sim.state(); reason=sim.failure(nxt); error=sim.tracking_error(nxt)
   tracking.append(float(error if reason is None else max(.35,error)));applied.append(float(np.mean(physical)));requested.append(req)
   trace.append({'tick':tick,'request_N':req,'applied_mean_N':float(np.mean(physical)),'applied_substep_N':physical,'process_force_N':float(forces[tick]),'state':truth.tolist()})
   previous=np.array([float(np.mean(physical))]);
   if reason: reasons.append(reason);break
  count=len(tracking); scored=tracking+[max(.35,tracking[-1] if tracking else .35)]*(horizon-count)
  return {'seed':seed,'regime':regime,'delay_ms':delay*40,'actuator_tau_s':tau,'arm':arm,'tape_sha256':sha,'switch_tick':switch,'ticks':count,'failure':reasons[0] if reasons else None,'tracking_rmse_rad':float(np.sqrt(np.mean(np.square(scored)))),'applied_force_squared_integral_N2s':float(applied_integral),'requested_force_squared_integral_N2s':float(np.sum(np.square(requested))*sim.dt),'trace':trace}
 finally: sim.close()

def main():
 smoke='--smoke' in sys.argv; seeds=[1431001] if smoke else list(range(1431001,1431009)); arms=['delayed_nominal_kf','oracle_state']; configs=[(r,d,t) for r in ['q_up','r_up'] for d in [0,1,2] for t in [0.,.08]]; configs=[('q_up',0,0.),('r_up',2,.08)] if smoke else configs
 kind='cartpole_smoke' if smoke else 'cartpole_development'; total=len(configs)*len(seeds)*len(arms); t0=time.monotonic(); rows=[]
 write(kind+'_protocol.json',{'scope':'development interface validation only; not protected holdout or trained neural gain mechanism','source':str(SRC),'seed_set':seeds,'arms':arms,'conditions':configs,'dt_seconds':.04,'horizon':120,'nominal_Q_force_sd_N':.125,'Q_up_force_sd_N':.5,'nominal_R_sd':.001,'R_up_sd':.004,'switch_fraction':1/3,'actuator':'first-order force response, exact analytical substep midpoint force; squared-force integral sums substep squared force times physics timestep','pairing':'same seed, delay, regime, and external tape; each method drives own plant','tracking':'pole angle RMSE with failure padding .35 rad','analysis':'diagnostic only; no candidate or confirmation threshold selection'})
 path=HERE/(kind+'_rows.jsonl');
 with path.open('w',encoding='utf8') as f:
  for r,d,t in configs:
   for seed in seeds:
    for arm in arms:
     row=rollout(seed,r,d,t,arm,120); f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();rows.append(row)
     elapsed=time.monotonic()-t0; write('next_robot_progress.json',{'status':'running','phase':'cartpole_interface_development','completed':len(rows),'total':total,'elapsed_seconds':round(elapsed,2),'eta_seconds':round(elapsed*(total-len(rows))/len(rows),2),'updated_at':datetime.now(timezone.utc).isoformat(),'progress_file':str(path),'message':'小车摆仿真：延迟 Kalman 对真状态参考的接口开发，不代表神经记忆机制验证。'})
  keys={}
  for row in rows: keys.setdefault((row['seed'],row['regime'],row['delay_ms'],row['actuator_tau_s']),set()).add(row['tape_sha256'])
  if any(len(x)!=1 for x in keys.values()):raise RuntimeError('paired tape hashes disagree')
  write(kind+'_summary.json',{'status':'completed','rollouts':len(rows),'paired_keys':len(keys),'matched_all':True,'failures':sum(bool(x['failure']) for x in rows),'elapsed_seconds':round(time.monotonic()-t0,2),'rows':str(path),'scope':'development-only plant and estimator interface; no neural mechanism inference'})
  if not smoke:write('next_robot_progress.json',{'status':'completed','phase':'cartpole_interface_development','completed':total,'total':total,'elapsed_seconds':round(time.monotonic()-t0,2),'message':'小车摆 Q/R、延迟和执行器接口开发完成；仅为 Kalman 与真状态参考的接口验证，非神经增益机制复验。','summary':str(HERE/(kind+'_summary.json'))})
if __name__=='__main__':
 try:main()
 except Exception as e:
  write('next_robot_progress.json',{'status':'failed','phase':'cartpole_interface_development','message':str(e),'traceback':traceback.format_exc()});raise
