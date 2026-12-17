"""Causal delayed Kalman comparators for cart-pole development evaluation."""
import numpy as np
from nc_stage2_classical import DelayedLocalKalman
from cartpole_innovation import InstrumentedDelayedKalman


class AdaptiveInnovationKalman(InstrumentedDelayedKalman):
    """Innovation-adaptive process covariance scale, updated causally at delivery.

    The accepted normalized innovation squared updates a bounded EWMA. The new
    scale applies only to future transitions. Historical transitions keep the
    scale assigned when they were first filtered, including during replay.
    No Q/R labels, true state, or change-point timing are used.
    """
    def __init__(self, info, alpha=0.10, lower=0.5, upper=4.0):
        super().__init__(info)
        self.alpha=float(alpha); self.lower=float(lower); self.upper=float(upper)
        self.q_scale=1.0; self.q_for_transition={}
        self.nis_updates=0

    def __call__(self, raw):
        t=self.tick+1
        _,candidates=self._raw_candidates(raw,t)
        oldest=max(0,t-self.max_delay)
        self._wanted={(ch,source) for ch,source,_ in candidates
                      if source>self.last_source[ch] and source>=oldest}
        self._scan_tick=min([t]+[source for _,source in self._wanted])
        self.events=[]
        action,candidates=self._raw_candidates(raw,t)
        self.tick=t
        self.history[t]={"previous_action":action,"measurements":{},"posterior":None}
        first=t
        for channel,source,value in candidates:
            if source<=self.last_source[channel]:
                self.ignored_stale_packets+=1;continue
            self.last_source[channel]=source
            if source<oldest:
                self.ignored_out_of_window_packets+=1;continue
            self.history[source]["measurements"][channel]=value
            self.accepted_packets+=1;first=min(first,source)
        prior_record=self.history.get(first-1)
        mean,cov=(self.anchor if prior_record is None else prior_record["posterior"])
        for source in range(first,t+1):
            record=self.history[source]
            if source>0:
                mean=self.a@mean+self.b@record["previous_action"]+self.c
                scale=self.q_for_transition.get(source,1.0)
                cov=self.a@cov@self.a.T+self.q*scale
            self._scan_tick=source
            mean,cov=self._assimilate(mean,cov,record["measurements"])
            if not np.isfinite(mean).all() or not np.isfinite(cov).all():
                raise RuntimeError('Nonfinite adaptive Kalman replay')
            record['posterior']=(mean,cov)
        while len(self.history)>self.max_delay+1:
            _,pruned=self.history.popitem(last=False);self.anchor=pruned['posterior']
        if self.events:
            nis=float(np.mean([e['innovation']**2/e['variance'] for e in self.events]))
            if not np.isfinite(nis):raise RuntimeError('Nonfinite adaptive NIS')
            self.q_scale=float(np.clip((1-self.alpha)*self.q_scale+self.alpha*nis,
                                       self.lower,self.upper))
            self.nis_updates+=len(self.events)
        self.q_for_transition[t+1]=self.q_scale
        return mean.copy()


class RobustHuberKalman(InstrumentedDelayedKalman):
    """Capture-aligned delayed KF with standardized Huber innovation clipping."""
    def __init__(self, info, clip=2.5):
        super().__init__(info);self.clip=float(clip)

    def _assimilate(self,mean,covariance,measurements):
        source=self._scan_tick
        for channel,value in sorted(measurements.items()):
            variance=covariance[channel,channel]+self.r[channel]
            if not np.isfinite(variance) or variance<=0:
                raise RuntimeError('Nonpositive robust KF innovation variance')
            innovation=value-mean[channel]
            if (channel,source) in self._wanted:
                self.events.append({'channel':int(channel),'source_tick':int(source),
                                    'innovation':float(innovation),'variance':float(variance)})
            clipped=float(np.clip(innovation,-self.clip*np.sqrt(variance),
                                  self.clip*np.sqrt(variance)))
            gain=covariance[:,channel]/variance
            mean=mean+gain*clipped
            joseph=np.eye(4);joseph[:,channel]-=gain
            covariance=joseph@covariance@joseph.T+self.r[channel]*np.outer(gain,gain)
            covariance=(covariance+covariance.T)*.5
        self._scan_tick+=1
        return mean,covariance
