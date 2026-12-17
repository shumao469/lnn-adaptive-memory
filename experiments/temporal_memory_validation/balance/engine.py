"""Online write policies. Decisions receive only pre-action estimates, packet and reference context."""
from pathlib import Path
import os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np, torch
from dataclasses import replace
P=Path(__file__).resolve().parent.parent/'prediction'
sys.path.insert(0,str(P))
import di_batch as di
from di_batch import cfg,F,B,Q,R,eng
MODES=('physics24','classifier7','age','innovation','nominal_projection','inverse_projection','always','huber_kf')
# Nominal plant under PD and a known sinusoidal reference. Matrix form of di.context.
def kernel():
    direct=[]; errs=[]; commands=[]; d=np.zeros(2)
    z=np.eye(4)[:2]
    for i in range(di.window):
        a=.85*cfg.dt*i; c=np.cos(a);s=np.sin(a)
        e=z[0]-np.array([0.,0.,c,s/.85])
        v=z[1]-np.array([0.,0.,-.85*s,c])
        cmd=-cfg.kp*e-cfg.kd*v
        direct.append(d[0]);errs.append(e);commands.append(cmd)
        d=F@d+B*(1. if i==0 else -cfg.kp*d[0]-cfg.kd*d[1])
        z=F@z+np.outer(B,cmd)
    return np.asarray(direct),np.asarray(errs),np.asarray(commands)
H,EP,CM=kernel()
M=2*H@EP/di.window; V=H@H/di.window
def project(err,ref,du):
    z=np.column_stack((ref-err,ref))
    cross=(z@M)*du
    a=cross/(abs(du)+1e-9);b=cross+V*du**2
    active=(abs(z@CM.T)>cfg.max_abs_action).any(1)
    if np.any(active):
        more=di.context(err[active],err[active],ref[active],None,du[active])
        a[active],b[active]=more[-2:]
    return a,b
def load():
    chk=torch.load(P/'checkpoint.pt',map_location='cpu',weights_only=True)
    nets=[]
    for key,k in [('physics24',24),('classification7',7)]:
        ens=[]
        for st in chk['models'][key]:
            m=torch.nn.Sequential(torch.nn.Linear(k,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
            m.load_state_dict(st);ens.append(m.eval())
        nets.append((ens,chk['xm'][:k],chk['xs'][:k]))
    return nets
def probability(net,x):
    ens,xm,xs=net
    t=(torch.tensor(x,dtype=torch.float32)-xm)/xs
    return torch.stack([torch.sigmoid(m(t)) for m in ens]).mean(0).numpy().ravel()
def pd(err):
    return np.clip(cfg.kp*err[:,0]+cfg.kd*err[:,1],-cfg.max_abs_action,cfg.max_abs_action)

def score(n,nets,ref,pre,node,kf,skip,keep,ev,hist,only_first=False):
    # Read-only counterfactual estimates from the same pre-action recurrent state.
    sl=slice(0,n)
    rk=ref-kf[sl]; err=ref-skip[sl]; du=pd(ref-keep[sl])-pd(err)
    x=np.column_stack((ev[:,3],ev[:,1]/np.sqrt(ev[:,2]),hist[:,:4],pre))
    a,b=project(err,ref,du)
    xx=np.column_stack((x[sl],du,keep[sl]-skip[sl],err,rk,ref,node['gain'][sl].mean(dim=1).numpy(),
                       node['innovation_update'][sl].norm(dim=1).numpy(),np.sign(du)[:,None]*err,
                       np.sign(du)[:,None]*ref,a,b))
    if only_first:return xx
    start,end=4*n,6*n
    d=pd(np.tile(ref,(2,1))-keep[start:end])-pd(np.tile(ref,(2,1))-skip[start:end])
    _,pr=project(np.tile(ref,(2,1))-skip[start:end],np.tile(ref,(2,1)),d)
    return np.vstack((probability(nets[0],xx),probability(nets[1],x[n:2*n]),-x[2*n:3*n,0],-np.abs(x[3*n:4*n,1]),-pr[:n],pr[n:]))

def decide(values,cal,bal,rng):
    # A bounded integral correction based only on accepted events so far.
    # If an age stratum is tied, independent random priorities break the tie.
    med,width=cal
    x=(values-med[:,None])/width[:,None]
    x[2]=rng.uniform(-1.,1.,size=values.shape[1])
    # At most one write away from the 50% cumulative target.
    # Only running counts are visible. No horizon, switch indicator or forced terminal quota.
    assert np.max(abs(bal))<=1
    return np.where(bal >= 1, False, np.where(bal <= -1, True, x>.24*bal))

def calibrate(samples):
    med=np.median(samples,axis=1)
    width=np.maximum(np.diff(np.quantile(samples,[.25,.75],axis=1),axis=0)[0],1e-9)
    return med,width

@torch.inference_mode()
def run(base, strength, regime, delay, model, nets, seed, cal=None, check=False, perturb_at=None):
    init,ref,w,v=base
    n=len(init); m=n*len(MODES); h=cfg.horizon
    C=replace(cfg,q_add_position_sd=.07*strength,q_add_velocity_sd=.07*strength)
    wf=np.repeat(np.diag(Q)[None],h,axis=0);vr=np.full(h,R)
    _,_,cq,cr=eng.linear.dynamics(C,regime)
    wf[cfg.change_tick:]=np.diag(cq); vr[cfg.change_tick:]=cr
    wt=w*np.sqrt(wf);vt=v*np.sqrt(vr)
    if perturb_at is not None:
        wt[:,perturb_at:]*=-3;vt[:,perturb_at:]*=3
    truth=np.tile(init,(8,1));act=np.zeros((h,m));measure=np.empty((h,m))
    post=np.zeros((m,2));P0=np.diag([.12**2,.15**2])
    E=np.zeros(m);J=E.copy();bal=np.zeros((6,n));writes=np.zeros((7,n));postwrites=writes.copy()
    count=0;after=0;allaccepted=0;before=np.zeros((7,n))
    rng=np.random.default_rng(seed);carry=model.initial(m)
    scores=[];histories=[];trace=None
    def suppress(module,args,out):
        z=out.clone();z[m:]=0;return z
    # Simulate all eight policies, and six separate trial skips from the same pre-action state.
    hook=model.innovation_direction.register_forward_hook(suppress)
    try:
        for t in range(h):
            prev=act[t-1] if t else np.zeros(m)
            if t: truth=truth@F.T+prev[:,None]*B+np.tile(wt[:,t],(8,1))
            measure[t]=truth[:,0]+np.tile(vt[:,t],8)
            raw=np.zeros((m,8),np.float32);ev=np.zeros((m,6),np.float32)
            raw[:,4]=cfg.dt;raw[:,5]=prev
            k=t-delay
            if k>=0:
                if k>0:
                    post=post@F.T+act[k-1,:,None]*B
                    P0=F@P0@F.T+Q
                y=measure[k];innov=y-post[:,0];var=P0[0,0]+R
                cutoff=2.5*np.sqrt(var);innov[-n:]=np.clip(innov[-n:],-cutoff,cutoff)
                gain=P0[:,0]/var;post=post+innov[:,None]*gain
                j=np.eye(2)-np.outer(gain,[1.,0.]);P0=j@P0@j.T+R*np.outer(gain,gain)
                nominal=post
                raw[:,0]=y;raw[:,1:3]=1.;raw[:,3]=delay*cfg.dt
                ev[:,0]=1.;ev[:,1]=innov;ev[:,2]=var;ev[:,3]=delay*cfg.dt
                allaccepted+=1
            else:
                nominal=np.zeros_like(post);raw[:,3]=(t+1)*cfg.dt
            for r in range(max(k,0),t): nominal=nominal@F.T+act[r,:,None]*B
            def expand(x):return torch.cat((x,x[:6*n]),dim=0)
            rt=expand(torch.from_numpy(raw))
            delta,updated,node=model.step(rt,expand(torch.from_numpy(nominal.astype(np.float32))),
                          expand(torch.from_numpy(ev)),tuple(expand(g) for g in carry))
            correction=model.gate(delta,rt,t).numpy()
            keep=nominal+correction[:m];keep[-n:]=nominal[-n:]
            choice=keep.copy()
            if k>=0 and t>=model.cfg.startup_ticks:
                skip=nominal[:6*n]+correction[m:]
                if check and t==di.cap+delay:
                    trace=score(n,nets,ref[:,t],prev[:6*n],node,nominal,skip,keep,ev[:6*n],carry[2][:6*n].numpy(),True)
                val=score(n,nets,ref[:,t],prev[:6*n],node,nominal,skip,keep,ev[:6*n],carry[2][:6*n].numpy())
                if cal is None:
                    accept=np.ones((6,n),dtype=bool)
                    scores.append(val)
                else:accept=decide(val,cal,bal,rng)
                if check:histories.append(accept.copy())
                bal+=accept.astype(float)-.5
                mask=accept.ravel()
                choice[:6*n]=np.where(mask[:,None],keep[:6*n],skip)
                updated[0][:6*n].copy_(torch.where(torch.from_numpy(mask)[:,None],updated[0][:6*n],updated[0][m:]))
                count+=1;writes[:6]+=accept;writes[6]+=1
                if t>=cfg.change_tick:
                    postwrites[:6]+=accept;postwrites[6]+=1;after+=1
            elif k>=0:before+=1
            carry=tuple(a[:m] for a in updated)
            act[t]=pd(np.tile(ref[:,t],(8,1))-choice)
            if t>=cfg.change_tick:
                E+=(truth[:,0]-np.tile(ref[:,t,0],8))**2;J+=act[t]**2
    finally:hook.remove()
    result={'rmse':np.sqrt(E/(cfg.horizon-cfg.change_tick)).reshape(8,n),'effort':(cfg.dt*J).reshape(8,n),
          'eligible_rate':writes/count,'post_rate':postwrites/after,'whole_rate':(writes+before)/allaccepted}
    if cal is None:result['calibration']=np.stack(scores,axis=2)
    if check:result.update(trace=trace,actions=act,choices=np.stack(histories))
    return result
def verify(models,nets):
    seeds=list(range(16400011,16400015));b=di.bank(seeds)
    c=(1.,'q_up',4,models[eng.FITS[1]])
    x,_,_=di.sim(b,*c)
    a=run(b,*c,nets,1511,check=True)
    err=float(abs(a['trace']-x).max())
    if err>2e-7:raise ValueError(err)
    cal=calibrate(a['calibration'].reshape(6,-1))
    left=run(b,*c,nets,1511,cal,check=True)
    right=run(b,*c,nets,1511,cal,check=True,perturb_at=261)
    np.testing.assert_array_equal(left['actions'][:261],right['actions'][:261])
    np.testing.assert_array_equal(left['choices'][:261-c[-1].cfg.startup_ticks],right['choices'][:261-c[-1].cfg.startup_ticks])
    np.testing.assert_allclose(left['actions'][:,6*len(seeds):7*len(seeds)],a['actions'][:,6*len(seeds):7*len(seeds)],atol=1e-9,rtol=0)
    assert not np.array_equal(left['actions'][261:],right['actions'][261:])
    return {'max_feature_error':err,'future_perturbation_tick':261,'same_prior_choices_and_commands':True,'always_write_identity':True}
if __name__=='__main__':
    import time
    m,hashes=eng.models();nets=load()
    print(verify(m,nets))
    b=di.bank(list(range(16400301,16400429)))
    t=time.monotonic();a=run(b,.5,'q_up',0,m[eng.FITS[0]],nets,16400256)
    print('One 128-scene eight-controller benchmark',time.monotonic()-t)

