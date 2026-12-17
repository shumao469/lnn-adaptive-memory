"""Paired developmental transfer to a nonlinear hinged plant with actuator lag.

Reuses factorial double-integrator checkpoints without refitting.  This is
an out-of-domain simulation pilot, not a protected test or physical robot.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, time, traceback
from datetime import datetime,timezone
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'adaptive_memory'
MECH=HERE.parent/'nc_nme_mechanism_20261124'
sys.path.insert(0,str(BASE))
import numpy as np
import torch
import linear, factorial_events as events
spec=importlib.util.spec_from_file_location('cross_robot_prior',MECH/'run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
torch.set_num_threads(1)
CFG=linear.Config()
SEEDS=(8210001,8210002,8210003)
ARMS=('fixed_tau_fixed_gain','fixed_tau_adaptive_gain','adaptive_kf')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):
    dst=HERE/name;tmp=HERE/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,dst)

def batch(tapes,model,lag,method):
    """Every model sees its own loop and identical exogenous tape for each case."""
    n,T=len(tapes),CFG.horizon
    sensors=[events.CausalSensor(CFG,t) for t in tapes]
    if method=='adaptive_kf':
        for s in sensors:s.observer=linear.AdaptiveKF(CFG)
    truth=np.empty((n,T,2));est=np.empty_like(truth)
    u=np.zeros((n,T));command=np.zeros((n,T))
    noise=np.stack([t.process_increments for t in tapes]);ref=np.stack([t.reference for t in tapes])
    truth[:,0]=np.stack([t.truth[0] for t in tapes])
    raw=np.empty((n,8),np.float32);kf=np.empty((n,2),np.float32);event=np.empty((n,6),np.float32)
    actual=np.zeros(n);cmd=np.zeros(n)
    alpha=1.0 if lag==0 else -math.expm1(-CFG.dt/lag)
    with torch.inference_mode():
        carry=model.initial(n) if model is not None else None
        for tick in range(T):
            if tick:
                # Applied actuator follows the previous command; torque has no look-ahead.
                actual=actual+alpha*(cmd-actual)
                angle,velocity=truth[:,tick-1,0],truth[:,tick-1,1]
                acc=actual-1.0*np.sin(angle)-0.4*velocity
                truth[:,tick,0]=angle+CFG.dt*velocity+.5*CFG.dt**2*acc+noise[:,tick,0]
                truth[:,tick,1]=velocity+CFG.dt*acc+noise[:,tick,1]
            for i,sensor in enumerate(sensors):raw[i],kf[i],event[i]=sensor.step(tick,truth[i,tick],actual[i])
            if model is None:est[:,tick]=kf
            else:
                rt=torch.from_numpy(raw);delta,carry,_=model.step(rt,torch.from_numpy(kf),torch.from_numpy(event),carry)
                est[:,tick]=kf+model.gate(delta,rt,tick).numpy()
            e=ref[:,tick]-est[:,tick]
            cmd=np.clip(CFG.kp*e[:,0]+CFG.kd*e[:,1],-CFG.max_abs_action,CFG.max_abs_action)
            u[:,tick]=actual;command[:,tick]=cmd
    start=CFG.change_tick
    if not np.isfinite(truth).all() or not np.isfinite(est).all():raise RuntimeError('nonfinite trajectory')
    result=[]
    for i,tape in enumerate(tapes):
        result.append({'scenario_id':int(tape.scenario.seed),
          'tracking_rmse':float(np.sqrt(np.mean((truth[i,start:,0]-ref[i,start:,0])**2))),
          'position_rmse':float(np.sqrt(np.mean((est[i,start:,0]-truth[i,start:,0])**2))),
          'velocity_rmse':float(np.sqrt(np.mean((est[i,start:,1]-truth[i,start:,1])**2))),
          'applied_control_integral':float(CFG.dt*np.sum(u[i,start:]**2)),
          'command_integral':float(CFG.dt*np.sum(command[i,start:]**2)),
          'saturation_rate':float(np.mean(np.abs(command[i,start:])>=CFG.max_abs_action)),
          'max_abs_angle':float(np.max(np.abs(truth[i,:,0]))),
          'failed':bool(np.max(np.abs(truth[i,:,0]))>math.pi)})
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=int,default=16);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    if not 1<=a.cases<=128:raise ValueError('cases must be 1..128')
    start=time.monotonic()
    bank,hashes=prior.load_models()
    # Initial smoke pilot exposed 9711001/2; development uses a disjoint range.
    start_case=9711001 if a.smoke else 9711201
    scenarios=list(range(start_case,start_case+a.cases))
    regimes=['q_up','r_up'];delays=[0,2,4];lags=[0.02,0.10]
    if a.smoke:regimes=['q_up'];delays=[2];lags=[0.02]
    runid='smoke' if a.smoke else 'development'
    plan={'run_type':runid,'created_at_utc':datetime.now(timezone.utc).isoformat(),
      'scope':'Exploratory zero-shot transfer of fixed/adaptive neural-gain checkpoints to a nonlinear single-joint simulation. Not a protected holdout or real robot.',
      'plant':'x0_next=x0+dt*x1+dt²/2*(u_applied-sin(x0)-0.4*x1)+w0; x1_next=x1+dt*(u_applied-sin(x0)-0.4*x1)+w1',
      'actuator':'first-order actuator; exact zero-order held update at dt=.02 s; compare applied control integral',
      'fixed_tau':True,'lags_s':lags,'delays_ticks':delays,'regimes':regimes,'scenarios':scenarios,
      'observer': 'identical integrator-based nominal delayed KF in both learned arms; adaptive change-blind KF comparator has same nominal family. This intentionally probes model mismatch; no physics-aware KF or performance claim.',
      'paired_design':'same initial state, reference, exogenous process and measurement draws, and packet schedule; independent feedback trajectories per observer',
      'outcomes':['post-switch tracking RMSE','post-switch applied-control squared integral','command integral','saturation','angle threshold'],
      'interpretation':'pilot, report results and uncertainty rather than assert replication or a pre-existing practical threshold for angular control',
      'confirmation_gate':'Before a disjoint confirmation bank, freeze a joint criterion: at least 20% applied-effort reduction and a task-appropriate tracking ceiling. The prior 5 mm Reacher threshold is not physically transferable to this radian-scale hinge. The Q-versus-R interaction effect, its sign, and error control must be frozen separately; this pilot does not tune on confirmation outcomes.',
      'checkpoint_sha256':hashes,'code_sha256':sha(__file__),
      'source_hashes':{p.name:sha(p) for p in (BASE/'factorial_events.py',BASE/'factorial_model.py',BASE/'linear.py')}}
    write(runid+'_protocol.json',plan)
    # Fixed condition plan; continuously flush rows and progress.
    output=HERE/(runid+'_rows.jsonl');tmp=HERE/(runid+'_rows.tmp')
    total=len(regimes)*len(delays)*len(lags)*(len(SEEDS)*2+1);done=0
    with tmp.open('w',encoding='utf-8') as f:
        for regime in regimes:
          for delay in delays:
            tapes,th=events.novel_tape_bank(CFG,regime,delay,scenarios)
            for lag in lags:
              for arm in ARMS:
                for seed in (SEEDS if arm!='adaptive_kf' else (None,)):
                  for row,tape_digest in zip(batch(tapes,bank[arm,seed] if seed is not None else None,lag,arm),th,strict=True):
                    row.update(regime=regime,delay_ms=delay*20,lag_s=lag,arm=arm,model_seed=seed,tape_sha256=tape_digest)
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                  f.flush();done+=1;elapsed=time.monotonic()-start
                  write(runid+'_progress.json',{'status':'running','done_batches':done,'total_batches':total,'per_batch_cases':a.cases,'elapsed_seconds':round(elapsed,1),'eta_seconds':round(elapsed*(total-done)/done,1),'current':[regime,delay*20,lag,arm,seed],'updated_utc':datetime.now(timezone.utc).isoformat()})
    os.replace(tmp,output)
    write(runid+'_progress.json',{'status':'completed','done_batches':total,'total_batches':total,'rows':total*a.cases,'elapsed_seconds':round(time.monotonic()-start,1),'updated_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':
 try:main()
 except BaseException as e:
  details={'error':repr(e),'traceback':traceback.format_exc(),'utc':datetime.now(timezone.utc).isoformat()}
  write('error.json',details)
  write(('smoke' if '--smoke' in sys.argv else 'development')+'_progress.json',{'status':'failed',**details})
  raise
