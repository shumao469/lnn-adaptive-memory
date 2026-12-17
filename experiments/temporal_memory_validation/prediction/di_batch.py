import os
"""Vectorized exact fixed-latency DI simulation. No simulator-only state enters the features."""
from pathlib import Path
import os, sys
from dataclasses import replace
import numpy as np
import torch
ROOT=Path(os.environ['LNN_WORKSPACE'])
sys.path.insert(0, str(ROOT/'memory_gate'))
import pilot_engine as eng
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
cfg=eng.linear.Config()
cap,window=eng.CAPTURE,eng.WINDOW
NAMES=('age_s','normalized_innovation','fast_innovation_power','slow_innovation_power','innovation_lag_product','prior_innovation','prior_action',
       'delta_command','delta_position_estimate','delta_velocity_estimate','skip_position_error','skip_velocity_error',
       'kf_position_error','kf_velocity_error','reference_position','reference_velocity','mean_neural_gain','full_write_l2',
       'command_sign_x_skip_position_error','command_sign_x_skip_velocity_error','command_sign_x_reference_position','command_sign_x_reference_velocity',
       'nominal_alignment','linear_forecast_delta_mse')
F,B,Q,R=eng.linear.dynamics(cfg)
def bank(ids):
    # Same RNG substreams and draw order as linear.generate_tape. Pair by scene across all factors.
    x0=[]; ref=[]; w=[]; v=[]
    for seed in ids:
        g=[np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(6)]
        t=np.arange(cfg.horizon)*cfg.dt
        phase,_=g[0].uniform(-np.pi,np.pi,size=2)
        ref.append(np.column_stack((.7*np.sin(.85*t+phase), .7*.85*np.cos(.85*t+phase))))
        w.append(g[1].normal(size=(cfg.horizon,2)))
        v.append(g[2].normal(size=cfg.horizon))
        x0.append(g[3].normal(0,[.12,.15]))
    return tuple(np.asarray(a) for a in (x0,ref,w,v))

def context(err,kferr,ref,d_est,d_u):
    # Local prediction uses current reference and velocity, plus known oscillator dynamics.
    # Two actions are available as virtual controller outputs before choosing a write.
    sgn=np.sign(d_u)
    d=np.zeros_like(kferr); x=ref-err
    ref_p,ref_v=ref.T
    cumul=np.zeros(len(d_u)); opp=np.zeros(len(d_u))
    for t in range(window):
        target=ref_p*np.cos(.85*t*cfg.dt)+ref_v/.85*np.sin(.85*t*cfg.dt)
        vel=ref_v*np.cos(.85*t*cfg.dt)-.85*ref_p*np.sin(.85*t*cfg.dt)
        err_p=x[:,0]-target
        cumul+=2*err_p*d[:,0]+d[:,0]**2
        opp+=2*err_p*d[:,0]
        u=np.clip(-cfg.kp*err_p+cfg.kd*(vel-x[:,1]), -cfg.max_abs_action,cfg.max_abs_action)
        du=d_u if t==0 else -cfg.kp*d[:,0]-cfg.kd*d[:,1]
        d=d@F.T+du[:,None]*B
        x=x@F.T+u[:,None]*B
    return [sgn*err[:,0],sgn*err[:,1],sgn*ref[:,0],sgn*ref[:,1], opp/(np.abs(d_u)+1e-9)/window,cumul/window]

@torch.inference_mode()
def sim(base,strength,regime,delay,model):
    init, ref, w, v=base
    arrival=cap+delay
    end=arrival+window
    n=len(init); m=3*n
    C=replace(cfg, q_add_position_sd=.07*strength, q_add_velocity_sd=.07*strength)
    wf=np.repeat(np.diag(Q)[None],end,axis=0)
    vr=np.full(end,R)
    _,_,cq,cr=eng.linear.dynamics(C,regime)
    wf[cfg.change_tick:]=np.diag(cq)
    vr[cfg.change_tick:]=cr
    wt=w[:,:end]*np.sqrt(wf)
    vt=v[:,:end]*np.sqrt(vr)
    truth=np.tile(init,(3,1))
    act=np.zeros((end,m)); measurements=np.empty((end,m)); E=np.zeros(m); J=E.copy()
    carry=model.initial(m)
    post=np.zeros((m,2))
    P=np.diag([.12**2,.15**2])
    def suppress(module, inp, out):
        z=out.clone(); z[2*n:]=0.; return z
    for t in range(end):
        prev=act[t-1] if t else np.zeros(m)
        if t: truth=truth@F.T+prev[:,None]*B+np.tile(wt[:,t],(3,1))
        measurements[t]=truth[:,0]+np.tile(vt[:,t],3)
        raw=np.zeros((m,8),np.float32)
        ev=np.zeros((m,6),np.float32)
        raw[:,4]=cfg.dt; raw[:,5]=prev
        k=t-delay
        if k>=0:
            if k>0:
                post=post@F.T+act[k-1,:,None]*B
                P=F@P@F.T+Q
            y=measurements[k]; innov=y-post[:,0]; var=P[0,0]+R
            gain=P[:,0]/var
            post=post+innov[:,None]*gain
            j=np.eye(2)-np.outer(gain,[1.,0.])
            P=j@P@j.T+R*np.outer(gain,gain)
            nominal=post
            raw[:,0]=y; raw[:,1:3]=1.; raw[:,3]=delay*cfg.dt
            ev[:,0]=1.; ev[:,1]=innov; ev[:,2]=var; ev[:,3]=delay*cfg.dt
        else:
            nominal=np.zeros_like(post)
            raw[:,3]=(t+1)*cfg.dt
        for r in range(max(k,0), t):
            nominal=nominal@F.T+act[r,:,None]*B
        if t==arrival:
            h=carry[2][:n].numpy().copy()
            pre=[ev[:n,3],ev[:n,1]/np.sqrt(ev[:n,2]),*h[:,:4].T,prev[:n].copy()]
            hook=model.innovation_direction.register_forward_hook(suppress)
        rt=torch.from_numpy(raw)
        try:
            delta,carry,info=model.step(rt,torch.from_numpy(nominal.astype(np.float32)),torch.from_numpy(ev),carry)
        finally:
            if t==arrival: hook.remove()
        est=nominal+model.gate(delta,rt,t).numpy()
        err=np.tile(ref[:,t],(3,1))-est
        u=np.clip(cfg.kp*err[:,0]+cfg.kd*err[:,1],-cfg.max_abs_action,cfg.max_abs_action)
        act[t]=u
        if not np.array_equal(u[:n],u[n:2*n]): raise RuntimeError('identity sham drift')
        if t<arrival and not np.array_equal(u[:n],u[2*n:]): raise RuntimeError('pre-intervention actions differ')
        if t==arrival:
            if np.any(info['innovation_update'][2*n:].numpy()): raise RuntimeError('write skip failed')
            if not np.array_equal(carry[2][:n].numpy(),carry[2][2*n:].numpy()): raise RuntimeError('history changed')
            du=u[:n]-u[2*n:]; de=est[:n]-est[2*n:]; ek=ref[:,t]-nominal[:n]
            feat=np.column_stack([*pre,du,*de.T,*err[2*n:].T,*ek.T,*ref[:,t].T,
                 info['gain'][:n].mean(dim=1).numpy(), info['innovation_update'][:n].norm(dim=1).numpy(),
                 *context(err[2*n:],ek,ref[:,t],de,du)])
        if t>=arrival:
            E+=(truth[:,0]-np.tile(ref[:,t,0],3))**2
            J+=u**2
    E=np.sqrt(E/window).reshape(3,n); J=(J*cfg.dt).reshape(3,n)
    if not np.array_equal(E[0],E[1]) or not np.array_equal(J[0],J[1]): raise RuntimeError('sham')
    assert feat.shape==(n,len(NAMES))
    return feat,E,J

def verify(models):
    ids=tuple(range(16319991,16319995)); base=bank(ids); report=[]
    for i,(s,reg,d) in enumerate([(.5,'q_up',0),(1.,'r_up',2),(1.5,'q_up',4),(1.5,'r_up',0),(.5,'r_up',4),(1.,'q_up',2)]):
        model=models[eng.FITS[i%3]]
        f,e,j=sim(base,s,reg,d,model)
        eng.CFG=replace(cfg,q_add_position_sd=.07*s,q_add_velocity_sd=.07*s)
        tapes,_=eng.events.novel_tape_bank(eng.CFG,reg,d,ids)
        x,y,z=eng.rollout(tapes,model,d)
        old=np.column_stack([x[k] for k in NAMES[:7]])
        ds=[float(np.max(np.abs(a-b))) for a,b in ((f[:,:7],old),(e,y),(j,z))]
        if max(ds)>2e-7: raise ValueError(str(ds))
        report.append([s,reg,d,*ds])
    eng.CFG=cfg
    return report
if __name__=='__main__':
    models,_=eng.models()
    print(verify(models))
    import time
    b=bank(range(16318000,16318128))
    t=time.monotonic()
    sim(b,1.,'q_up',4,models[eng.FITS[2]])
    print('128 scenes at 80ms, one fit',time.monotonic()-t)
