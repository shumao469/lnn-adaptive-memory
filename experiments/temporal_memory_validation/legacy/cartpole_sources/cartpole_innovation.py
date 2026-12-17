"""Development-only, capture-aligned multichannel innovation instrumentation."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
SRC=Path(os.environ['LNN_OPERATOR_RUN']) / 'public_training_snapshot/scripts'
sys.path.insert(0,str(SRC))
from nc_stage2_classical import DelayedLocalKalman
from nc_robots import nominal_local_model

class InstrumentedDelayedKalman(DelayedLocalKalman):
    """Exact base KF with accepted innovations captured at original source ticks.

    Causal outputs are made available only on delivery. Existing replayed packets
    are not reported again. Channel ordering and Joseph update match the base KF.
    """
    def __init__(self,info):
        super().__init__(info,nominal_local_model(info['task']))
        self.events=[]
        self._wanted=set()
        self._scan_tick=0

    def __call__(self,raw):
        t=self.tick+1
        _,candidates=self._raw_candidates(raw,t)
        oldest=max(0,t-self.max_delay)
        self._wanted={(ch,source) for ch,source,_ in candidates
                      if source>self.last_source[ch] and source>=oldest}
        self._scan_tick=min([t]+[source for _,source in self._wanted])
        self.events=[]
        mean=super().__call__(raw)
        if {(e['channel'],e['source_tick']) for e in self.events} != self._wanted:
            raise RuntimeError('Accepted event instrumentation did not match KF replay')
        return mean

    def _assimilate(self,mean,covariance,measurements):
        source=self._scan_tick
        for channel,value in sorted(measurements.items()):
            variance=covariance[channel,channel]+self.r[channel]
            if not np.isfinite(variance) or variance<=0:
                raise RuntimeError('Nonpositive delayed KF innovation variance')
            innovation=value-mean[channel]
            if (channel,source) in self._wanted:
                self.events.append({'channel':int(channel),'source_tick':int(source),
                                    'innovation':float(innovation),'variance':float(variance)})
            gain=covariance[:,channel]/variance
            mean=mean+gain*innovation
            joseph=np.eye(4);joseph[:,channel]-=gain
            covariance=joseph@covariance@joseph.T+self.r[channel]*np.outer(gain,gain)
            covariance=(covariance+covariance.T)*.5
        self._scan_tick+=1
        return mean,covariance

def event_vector(observer,tick,dt):
    """Only delivered packet data: standardized innovation, mask and age."""
    z=np.zeros(2,np.float32);mask=np.zeros(2,np.float32);age=np.zeros(2,np.float32)
    for e in observer.events:
        channel=e['channel']; source=e['source_tick']
        if source>tick or mask[channel]:raise ValueError('Noncausal or duplicate event')
        z[channel]=np.clip(e['innovation']/np.sqrt(e['variance']),-10.,10.)
        mask[channel]=1.;age[channel]=(tick-source)*dt
    return np.concatenate([z,mask,age])
