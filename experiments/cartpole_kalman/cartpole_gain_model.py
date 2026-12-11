"""Four-state gain-factorial development interface; untrained."""
import torch
from torch import nn

class GainResidual(nn.Module):
    """Fixed tau and shared structure; gain adapts only to causal event history.

    Inputs: four normalized nominal-KF states and six packet values
    [standardized innovations (2), arrival masks (2), ages in seconds (2)].
    No true state, disturbance label, or future packet enters forward().
    """
    def __init__(self, adaptive_gain, hidden=16, dt=.04, tau=.20):
        super().__init__()
        self.adaptive_gain=bool(adaptive_gain);self.hidden=int(hidden)
        if not 0<dt<=tau:raise ValueError('expected positive dt no larger than tau')
        self.dt=float(dt);self.tau=float(tau)
        self.innovation_map=nn.Linear(2,hidden,bias=False)
        self.gain_base=nn.Parameter(torch.zeros(2))
        self.gain_head=nn.Linear(hidden+4,2,bias=False)
        if not self.adaptive_gain:
            self.gain_head.weight.requires_grad_(False)
        self.readout=nn.Linear(hidden,4)
        self.register_buffer('residual_cap',torch.tensor([.02,.02,.15,.20]))
    def initial(self,batch):
        return self.gain_base.new_zeros((batch,self.hidden))
    def step(self,kf,event,hidden):
        if kf.shape[-1]!=4 or event.shape[-1]!=6 or hidden.shape[-1]!=self.hidden:
            raise ValueError('expected KF[4], event[6], hidden[H]')
        z,mask,age=event[:,:2],event[:,2:4],event[:,4:6]
        context=torch.cat((hidden,age,mask),dim=-1)
        gate=self.gain_base.expand_as(z)
        if self.adaptive_gain:gate=gate+self.gain_head(context)
        gain=torch.sigmoid(gate)
        drive=self.innovation_map(z*mask*gain)
        decay=torch.exp(hidden.new_tensor(-self.dt/self.tau))
        updated=decay*hidden+torch.tanh(drive)
        residual=self.residual_cap*torch.tanh(self.readout(updated))
        return residual,updated,{'gain':gain,'neural_write':drive}
