"""Development-only nonlinear dynamics-aware delayed EKF mixture.

The observer knows the nominal hinge model and receives delivered packets and
applied input. It does not receive the regime, truth, noise draws or switch time.
Results are separate from, and do not change, the completed frozen pilot.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as cross
import numpy as np

CFG=cross.CFG

class HingeEKF(cross.linear.DelayedKalman):
    def __init__(self,cfg,q,r):
        super().__init__(cfg);self.q=np.array(q);self.r=float(r)
    def step(self,tick,previous_action,delivered):
        if tick!=self.tick+1:raise ValueError('nonconsecutive tick')
        self.tick=tick;self.actions[tick]=previous_action;new={}
        for packet in delivered:
            source=packet.source_tick
            if not 0<=source<=packet.arrival_tick==tick or source in self.accepted or source in new:raise ValueError('invalid packet')
            new[source]=packet
        first=min(new,default=tick);self.accepted.update(new);scores={}
        dt=self.cfg.dt
        for k in range(first,tick+1):
            if k>0:
                theta,v=self.mean[k-1];acc=self.actions[k]-np.sin(theta)-.4*v
                prior=np.array([theta+dt*v+.5*dt*dt*acc,v+dt*acc])
                A=np.array([[1-.5*dt*dt*np.cos(theta),dt-.2*dt*dt],[-dt*np.cos(theta),1-.4*dt]])
                p=A@self.cov[k-1]@A.T+self.q
            else:prior,p=np.zeros(2),self.initial_cov.copy()
            if k in self.accepted:
                innovation=self.accepted[k].value-prior[0];variance=p[0,0]+self.r
                gain=p[:,0]/variance
                if k in new:scores[k]=(float(innovation),float(variance),float(gain[0]))
                prior=prior+gain*innovation
                j=np.eye(2)-np.outer(gain,np.array([1.,0.]))
                p=j@p@j.T+self.r*np.outer(gain,gain)
            self.mean[k]=prior;self.cov[k]=(p+p.T)*.5
        return self.mean[tick].copy(),scores

class AdaptiveHingeEKF:
    """Four constant covariance hypotheses, updated by delivered likelihood."""
    def __init__(self,cfg):
        _,_,q0,r0=cross.linear.dynamics(cfg,'nominal')
        _,_,qq,_=cross.linear.dynamics(cfg,'q_up')
        _,_,_,rr=cross.linear.dynamics(cfg,'r_up')
        self.filters=[HingeEKF(cfg,q,r) for q,r in ((q0,r0),(qq,r0),(q0,rr),(qq,rr))]
        self.cfg=cfg;self.log_weight=np.zeros(4);self.weights=np.full(4,.25)
    def step(self,tick,previous_action,delivered):
        states,recs=zip(*(f.step(tick,previous_action,delivered) for f in self.filters),strict=True)
        if delivered:
            scores=np.array([-.5*sum(math.log(v)+e*e/v for e,v,_ in rec.values()) for rec in recs])
            self.log_weight=self.cfg.adaptive_forgetting*self.log_weight+scores/self.cfg.adaptive_temperature
            self.log_weight-=self.log_weight.max();w=np.exp(self.log_weight);self.weights=w/w.sum()
        return self.weights@np.stack(states),recs[0]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):
    dst=HERE/name;tmp=HERE/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(tmp,dst)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    base=json.loads((HERE/'development_protocol.json').read_text(encoding='utf8'))
    cases=(list(range(9709001,9709005)) if a.smoke else base['scenarios'])
    regimes=(['q_up'] if a.smoke else base['regimes']);delays=([2] if a.smoke else base['delays_ticks']);lags=([.02] if a.smoke else base['lags_s'])
    key='physics_ekf_smoke' if a.smoke else 'physics_ekf_development'
    plan={'kind':'development-only physics-aware baseline','created_utc':datetime.now(timezone.utc).isoformat(),
      'uses_plant_dynamics':'EKF knows sine and damping; receives measured/known applied control; capture-aligned update and replay',
      'candidate_covariances':'all combinations of original nominal and raised Q and nominal and raised R, uniform priors, discounted causal innovations; no actual regime or switch time is input',
      'calibration':'fixed candidate set and priors; no target-domain tuning',
      'cases':cases,'regimes':regimes,'delays_ticks':delays,'lags_s':lags,
      'related_pilot_sha256':sha(HERE/'development_protocol.json'),'code_sha256':sha(__file__),'batch_code_sha256':sha(HERE/'run.py')}
    write(key+'_protocol.json',plan)
    orig=cross.events.CausalSensor
    class Sensor(orig):
        def __init__(self,cfg,tape):super().__init__(cfg,tape);self.observer=AdaptiveHingeEKF(cfg)
    cross.events.CausalSensor=Sensor
    total=len(regimes)*len(delays)*len(lags);done=0;start=time.monotonic()
    tmp=HERE/(key+'_rows.tmp');dest=HERE/(key+'_rows.jsonl')
    with tmp.open('w',encoding='utf8') as f:
      for reg in regimes:
       for delay in delays:
        tapes,hashes=cross.events.novel_tape_bank(CFG,reg,delay,cases)
        for lag in lags:
         for row,digest in zip(cross.batch(tapes,None,lag,'physics_ekf'),hashes,strict=True):
          row.update(regime=reg,delay_ms=delay*20,lag_s=lag,arm='adaptive_hinge_ekf',model_seed=None,tape_sha256=digest)
          f.write(json.dumps(row,allow_nan=False)+'\n')
         f.flush();done+=1;elapsed=time.monotonic()-start
         write(key+'_progress.json',{'status':'running','done':done,'total':total,'elapsed_s':round(elapsed,2),'eta_s':round(elapsed*(total-done)/done,2),'cases':len(cases),'current':[reg,delay*20,lag],'updated_utc':datetime.now(timezone.utc).isoformat()})
    os.replace(tmp,dest);write(key+'_progress.json',{'status':'completed','done':total,'total':total,'rows':total*len(cases),'elapsed_s':round(time.monotonic()-start,2),'updated_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':
 try:main()
 except BaseException as e:
  name='physics_ekf_smoke' if '--smoke' in sys.argv else 'physics_ekf_development'
  write(name+'_progress.json',{'status':'failed','error':repr(e),'traceback':traceback.format_exc()});raise
