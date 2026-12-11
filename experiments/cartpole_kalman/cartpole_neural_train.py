"""Cart-pole gain-factorial DEVELOPMENT supervised offline pilot.
Nominal-KF behaviour supplies paired training samples; never a deployment test.
"""
import os,sys,json,time,math,hashlib,traceback,argparse
from pathlib import Path
from datetime import datetime,timezone
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(Path(__file__).resolve().parent/'torch_cache'))
HERE=Path(__file__).resolve().parent
import numpy as np
import torch
from cartpole_interface import _Simulator,_feature,metadata,make_tape,_FRAME_SKIP
from cartpole_innovation import InstrumentedDelayedKalman,event_vector
from cartpole_gain_model import GainResidual
torch.set_num_threads(1)

def write(name,obj):
 p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');os.replace(t,p)
def data(seed,idx,horizon=120):
 regime=('q_up','r_up')[idx%2]; delay=(0,1,2)[(idx//2)%3];tau=(0.,.08)[(idx//6)%2]
 plant,packets,forces,sha,switch=make_tape(seed,regime,delay,horizon)
 sim=_Simulator('inverted_pendulum');info=metadata('inverted_pendulum');observer=InstrumentedDelayedKalman(info);sim.reset(plant)
 prev=np.zeros(1);actual=0.; events=[];ks=[];truths=[]
 try:
  for tick in range(horizon):
   truth=sim.state();raw=_feature(packets,tick,truth,sim.dt,prev);kf=observer(raw);ev=event_vector(observer,tick,sim.dt)
   events.append(ev);ks.append(kf);truths.append(truth)
   requested=float(sim.command(kf,tick)[0]);start=actual;step=float(sim.model.opt.timestep);physical=[]
   sim.data.qfrc_applied[:]=0.;sim.data.qfrc_applied[0]=forces[tick];before=sim.data.time
   for j in range(_FRAME_SKIP):
    u=requested if tau<=0 else requested+(start-requested)*math.exp(-(j+.5)*step/tau)
    sim.data.ctrl[:]=u/sim.gears;physical.append(u);sim.mj.mj_step(sim.model,sim.data,nstep=1)
   actual=requested if tau<=0 else requested+(start-requested)*math.exp(-sim.dt/tau)
   sim.mj.mj_forward(sim.model,sim.data);sim.numerical_failure=not math.isclose(sim.data.time,before+sim.dt,abs_tol=1e-9)
   reason=sim.failure(sim.state())
   if reason:raise RuntimeError(f'KF data rollout failure seed={seed} tick={tick} reason={reason}; no data dropped')
   prev=np.array([np.mean(physical)])
  return np.asarray(ks,np.float32),np.asarray(events,np.float32),np.asarray(truths,np.float32),sha
 finally:sim.close()

def loss(model,k,e,y):
 h=model.initial(k.shape[0]);terms=[]
 for t in range(k.shape[1]):
  delta,h,_=model.step(k[:,t,:],e[:,t,:],h);terms.append(((delta-(y[:,t,:]-k[:,t,:]))/model.residual_cap).square().mean())
 return torch.stack(terms).mean()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 smoke=a.smoke;train_ids=list(range(1432001,1432005 if smoke else 1432065));val_ids=list(range(1433001,1433003 if smoke else 1433017));fits=[21] if smoke else [21,22,23];epochs=1 if smoke else 12
 fixed=GainResidual(False,hidden=22);adaptive=GainResidual(True,hidden=16)
 counts={label:sum(p.numel() for p in model.parameters() if p.requires_grad) for label,model in [('fixed',fixed),('adaptive',adaptive)]}
 assert abs(counts['fixed']-counts['adaptive'])/counts['adaptive']<=.05
 prefix='cartpole_train_smoke' if smoke else 'cartpole_train_development'
 write(prefix+'_protocol.json',{'scope':'supervised offline development only, not closed-loop evaluation, not confirmation','train_scenarios':train_ids,'validation_scenarios':val_ids,'fits':fits,'epochs':epochs,'fixed_hidden':22,'adaptive_hidden':16,'trainable_parameter_counts':counts,'fixed_dt_tau_seconds':[.04,.20],'input':'two source-aligned innovations, masks, ages, nominal KF baseline, applied action only','data_policy':'same nominal delayed-KF-controlled development distribution for both; true state used only as training target','optimizer':'Adam lr 0.002 full batch equal epochs, no reweighting','selection':'lowest validation loss by arm and fit','risk':'no claim on noise-source identification, cross-robot control or 20% threshold'})
 begin=time.monotonic(); n=len(train_ids)+len(val_ids); rows=[]
 for i,seed in enumerate(train_ids+val_ids):
  k,e,y,sha=data(seed,i); rows.append((k,e,y,sha));write('next_robot_progress.json',{'status':'running','phase':'cartpole_neural_training_data','completed':i+1,'total':n,'elapsed_seconds':round(time.monotonic()-begin,2),'message':'开发数据：使用相同 Kalman 控制轨迹生成两组训练样本，尚非闭环神经比较。','neural_gain_training':'data_generation','pid':os.getpid()})
 def tensors(sub):return [torch.from_numpy(np.stack([r[j] for r in sub])) for j in range(3)]
 train=tensors(rows[:len(train_ids)]);val=tensors(rows[len(train_ids):]);hashes=[r[3] for r in rows];np.savez_compressed(HERE/(prefix+'_data.npz'),train_k=train[0].numpy(),train_event=train[1].numpy(),train_truth=train[2].numpy(),val_k=val[0].numpy(),val_event=val[1].numpy(),val_truth=val[2].numpy())
 metrics=[];done=0;total=len(fits)*2*epochs
 for fit in fits:
  for arm,hd in [('fixed',22),('adaptive',16)]:
   torch.manual_seed(fit); model=GainResidual(arm=='adaptive',hidden=hd);optim=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.002);best=float('inf');beststate=None
   for epoch in range(epochs):
    model.train();optim.zero_grad();l=loss(model,*train)
    if not torch.isfinite(l):raise RuntimeError('nonfinite training loss')
    l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optim.step();model.eval()
    with torch.no_grad():v=float(loss(model,*val))
    if not math.isfinite(v):raise RuntimeError('nonfinite validation loss')
    if v<best:best=v;beststate={k:v.detach().clone() for k,v in model.state_dict().items()}
    done+=1;elapsed=time.monotonic()-begin;write('next_robot_progress.json',{'status':'running','phase':'cartpole_neural_gain_training','completed':done,'total':total,'elapsed_seconds':round(elapsed,2),'eta_seconds':round(elapsed*(total-done)/done,2),'message':'四维固定/自适应神经增益离线开发训练；尚未做新场景闭环比较。','neural_gain_training':'running','pid':os.getpid()})
   filename=f'{prefix}_{arm}_seed_{fit}.pt';torch.save({'state_dict':beststate,'hidden':hd,'adaptive':arm=='adaptive','fit':fit},HERE/filename); metrics.append({'arm':arm,'fit':fit,'best_val_loss':best,'checkpoint':filename,'sha256':hashlib.sha256((HERE/filename).read_bytes()).hexdigest()})
 write(prefix+'_summary.json',{'status':'completed','scope':'offline training only; independent closed loop pending','rollouts_train_val':n,'scenario_hashes':hashes,'counts':counts,'epochs':epochs,'fits':fits,'metrics':metrics,'elapsed_seconds':round(time.monotonic()-begin,2)})
 if not smoke:write('next_robot_progress.json',{'status':'completed','phase':'cartpole_neural_gain_offline_training','completed':done,'total':total,'elapsed_seconds':round(time.monotonic()-begin,2),'message':'四维固定/自适应神经增益离线开发训练完成；新场景闭环及强基线验证仍待开展。','neural_gain_training':'completed_offline_only','summary':str(HERE/(prefix+'_summary.json'))})
if __name__=='__main__':
 try:main()
 except Exception as e:write('next_robot_progress.json',{'status':'failed','phase':'cartpole_neural_gain_development','message':str(e),'traceback':traceback.format_exc(),'neural_gain_training':'failed'});raise
