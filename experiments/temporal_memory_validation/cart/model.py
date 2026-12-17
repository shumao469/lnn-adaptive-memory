"""Fixed-tau innovation observer with paired constant and adaptive write gains."""
import torch
import numpy as np
from torch import nn
import math

DT=.04
DECAY=math.exp(-DT/.20)
FAST=math.exp(-DT/.08)
SLOW=math.exp(-DT/.40)
T=120
def history(x,decay):
    """Time-axis causal first-order sum, initialized at zero."""
    n=x.size(1)
    ix=torch.arange(n,device=x.device)
    lags=ix[:,None]-ix[None,:]
    mat=(decay**lags.clamp(min=0).to(x.dtype))*(lags>=0).to(x.dtype)
    return mat@x

def preprocess(ev):
    z=ev[:,:,:2]*ev[:,:,2:4]
    p=z.square()
    fast=history((1-FAST)*p,FAST)
    slow=history((1-SLOW)*p,SLOW)
    lag=history((1-FAST)*torch.cat((torch.zeros_like(z[:,:1]),z[:,1:]*z[:,:-1]),1),FAST)
    context=torch.cat((ev[:,:,4:]/.08,ev[:,:,2:4],fast.log1p(),slow.log1p(),lag.tanh()),dim=-1)
    return z,context

class Observer(nn.Module):
    def __init__(self,adaptive,gated):
        super().__init__()
        self.adaptive=adaptive
        self.gated=gated
        self.base=nn.Parameter(torch.zeros(2))
        self.drive=nn.Linear(2,16,bias=False)
        self.head=nn.Linear(16,4,bias=False)
        self.gain=nn.Linear(10,2,bias=False)
        nn.init.zeros_(self.gain.weight)
        if not adaptive:self.gain.weight.requires_grad_(False)
        self.gate=nn.Linear(10,1)
        if not gated:
            for p in self.gate.parameters():p.requires_grad_(False)
        nn.init.normal_(self.head.weight,std=.004)
        self.register_buffer("cap",torch.tensor([.02,.02,.15,.20]))
    def writes(self,z,c):
        g=self.base+(self.gain(c) if self.adaptive else 0)
        return torch.tanh(self.drive(z*g.sigmoid()))
    def read(self,h,c):
        return self.cap*torch.tanh(self.head(h))*(self.gate(c).sigmoid() if self.gated else 1.)
    def forward(self,z,c):
        return self.read(history(self.writes(z,c),DECAY),c)
    def initial(self,batch):
        return self.base.new_zeros((batch,24))
    def step(self,kf,event,hidden):
        z=event[:,:2]*event[:,2:4]
        fast=FAST*hidden[:,16:18]+(1-FAST)*z.square()
        slow=SLOW*hidden[:,18:20]+(1-SLOW)*z.square()
        lag=FAST*hidden[:,20:22]+(1-FAST)*z*hidden[:,22:24]
        c=torch.cat((event[:,4:]/.08,event[:,2:4],fast.log1p(),slow.log1p(),lag.tanh()),dim=-1)
        h=DECAY*hidden[:,:16]+self.writes(z,c)
        return self.read(h,c),torch.cat((h,fast,slow,lag,z),-1),{}
def objective(m,z,c,k,y,scale,lqr,physical):
    pred=m(z,c)
    err=pred-(y-k)
    state=(err/scale).square().mean()
    action=((err@lqr)/(scale*lqr).norm()).square().mean()
    est=pred+k
    dq=est[:,1:,:2]-est[:,:-1,:2]
    dv=DT*.5*(est[:,1:,2:]+est[:,:-1,2:])
    phys=((dq-dv)/scale[:2]).square().mean()
    score=state+.5*action+.02*(pred/scale).square().mean()
    return score+(.2*phys if physical else 0),score

