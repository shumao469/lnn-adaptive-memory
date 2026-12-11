"""Deterministic instrumentation and neural forward tests, no training."""
import json,sys,math,traceback
from pathlib import Path
import numpy as np
import torch
from cartpole_innovation import InstrumentedDelayedKalman,event_vector
from cartpole_gain_model import GainResidual
from nc_robots import metadata,Condition,PositionPackets,_feature
from nc_stage2_classical import DelayedLocalKalman
from nc_robots import nominal_local_model
HERE=Path(__file__).resolve().parent

def check_filter(delay):
 info=metadata('inverted_pendulum'); inst=InstrumentedDelayedKalman(info)
 base=DelayedLocalKalman(info,nominal_local_model(info['task']))
 sensor=PositionPackets(771193,80,Condition(delay_min=delay,delay_max=delay,noise_sd=.001))
 max_est=max_cov=max_innov=0.;events=0
 for t in range(80):
  state=np.array([.01*np.sin(.2*t),.02*np.cos(.13*t),0.,0.]); raw=_feature(sensor,t,state,info['dt'],np.array([.03*np.sin(t)]))
  _, candidates=base._raw_candidates(raw,t)
  valid=sorted((int(c),int(s),float(v)) for c,s,v in candidates if s>base.last_source[c] and s>=max(0,t-base.max_delay))
  expected=[]
  if valid:
   sources={x[1] for x in valid}; assert len(sources)==1
   source=valid[0][1]; prior=base.history.get(source-1);mean,cov=base.anchor if prior is None else prior['posterior']; mean=mean.copy();cov=cov.copy()
   if source>0:
    action=(base.history[source]['previous_action'] if source<t else raw[base.command]);mean=base.a@mean+base.b@action+base.c;cov=base.a@cov@base.a.T+base.q
   for ch,_,v in valid:
    var=cov[ch,ch]+base.r[ch]; innovation=v-mean[ch]; expected.append((ch,source,innovation,var))
    gain=cov[:,ch]/var;mean=mean+gain*innovation;joseph=np.eye(4);joseph[:,ch]-=gain;cov=joseph@cov@joseph.T+base.r[ch]*np.outer(gain,gain);cov=(cov+cov.T)*.5
  x=base(raw); y=inst(raw);max_est=max(max_est,float(np.max(np.abs(x-y))))
  max_cov=max(max_cov,float(np.max(np.abs(base.history[t]['posterior'][1]-inst.history[t]['posterior'][1]))))
  assert len(inst.events)==len(expected)
  for observed,(_,source,innovation,var) in zip(inst.events,expected):
   assert observed['source_tick']==source and source<=t
   max_innov=max(max_innov,abs(observed['innovation']-innovation),abs(observed['variance']-var));events+=1
  v=event_vector(inst,t,info['dt']);assert np.isfinite(v).all() and int(v[2:4].sum())==len(expected)
 assert max_est<1e-12 and max_cov<1e-12 and max_innov<1e-12
 return {'delay_ms':delay*40,'max_estimate_difference':max_est,'max_covariance_difference':max_cov,'max_innovation_variance_difference':max_innov,'accepted_events':events}

def check_model(adaptive):
 torch.manual_seed(17);model=GainResidual(adaptive);event=torch.tensor([[1.,-2.,1.,1.,.04,.08]]);kf=torch.randn(1,4);hidden=model.initial(1)
 value,next_state,diag=model.step(kf,event,hidden);assert value.shape==(1,4) and torch.isfinite(value).all()
 assert (diag['gain']>0).all() and (diag['gain']<1).all()
 empty=event.clone();empty[:,2:4]=0.;_,_,d=model.step(kf,empty,hidden);assert torch.equal(d['neural_write'],torch.zeros_like(d['neural_write']))
 (value.square().sum()+next_state.square().sum()).backward();assert model.innovation_map.weight.grad is not None
 return {'adaptive':adaptive,'total_parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'accepted_packet_write_check':True,'finite_gradient_check':True}

try:
 result={'status':'passed','scope':'untrained interface tests only, no neural comparison or training','filter':[check_filter(d) for d in (0,1,2)],'model':[check_model(False),check_model(True)]}
 (HERE/'cartpole_neural_interface_test.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
except Exception:
 (HERE/'cartpole_neural_interface_test.json').write_text(json.dumps({'status':'failed','traceback':traceback.format_exc()},indent=2),encoding='utf8');raise
