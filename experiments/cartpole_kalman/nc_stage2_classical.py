"""Fixed nominal local Kalman filter with bounded delayed-packet replay.

The observer sees the same causal raw features as learned models. The only
model is a fixed nominal one-step linearization; no live simulator state,
perturbation label, time of a future delivery, or true shifted dynamics enter.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from nc_robots import nominal_local_model


DELAYED_KF_SPEC = {
    "name": "delayed_nominal_local_kf",
    "model": "fixed discrete nominal MuJoCo local linearization x_next=A*x+B*u+c; no dynamics-shift oracle",
    "measurement": "position only; fresh and present packets acquired at tick-round(age/dt)",
    "control": "previous actual saturated controller command, aligned to transition into current tick",
    "history_max_delay_ticks": 32,
    "too_old_packet_policy": "discard",
    "duplicate_or_older_per_channel_policy": "discard",
    "process_std_per_tick": [0.004, 0.006, 0.12, 0.20],
    "measurement_std": [0.002, 0.002],
    "initial_std": [0.05, 0.08, 0.35, 0.40],
    "noise_notes": "Fixed development settings, diagonal independent noise in each task's physical units; not optimized against development or test outcomes",
    "initial_mean": "nominal operating-point trim",
    "fit_on_development_outcomes": False,
}


class DelayedLocalKalman:
    """Posterior ring plus one older anchor; deterministic single-thread replay."""

    def __init__(self, info, local_model):
        self.dt = float(info["dt"])
        self.input_dim = int(info["input_dim"])
        self.action_dim = int(info["action_dim"])
        self.dt_index = int(info["dt_index"])
        self.position = slice(*info["position_slice"])
        self.present = slice(*info["present_slice"])
        self.fresh = slice(*info["fresh_slice"])
        self.age = slice(*info["age_slice"])
        self.command = slice(*info["command_slice"])
        self.a, self.b, self.c, trim = (np.array(v, dtype=np.float64, copy=True) for v in local_model)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Delayed KF requires a positive fixed control period")
        if (self.a.shape, self.b.shape, self.c.shape, trim.shape) != ((4, 4), (4, self.action_dim), (4,), (4,)):
            raise ValueError("Nominal KF expects a four-state model and matching actuation dimension")
        if not all(np.isfinite(v).all() for v in (self.a, self.b, self.c, trim)):
            raise ValueError("Nonfinite nominal KF model")
        self.q = np.diag(np.square(DELAYED_KF_SPEC["process_std_per_tick"]))
        self.r = np.square(DELAYED_KF_SPEC["measurement_std"])
        self.anchor = (trim, np.diag(np.square(DELAYED_KF_SPEC["initial_std"])))
        self.max_delay = DELAYED_KF_SPEC["history_max_delay_ticks"]
        self.history = OrderedDict()
        self.last_source = np.full(2, -1, dtype=int)
        self.tick = -1
        self.accepted_packets = 0
        self.ignored_stale_packets = 0
        self.ignored_out_of_window_packets = 0

    def _raw_candidates(self, raw, tick):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (self.input_dim,) or not np.isfinite(raw).all():
            raise ValueError("Invalid raw KF input vector")
        if not np.isclose(raw[self.dt_index], self.dt, rtol=1e-6, atol=1e-9):
            raise ValueError("Raw dt differs from fixed nominal KF discretization")
        present, fresh = raw[self.present], raw[self.fresh]
        if (present.shape != (2,) or fresh.shape != (2,)
                or not np.isin(present, (0.0, 1.0)).all() or not np.isin(fresh, (0.0, 1.0)).all()
                or np.any(fresh > present)):
            raise ValueError("Inconsistent position present/fresh flags")
        position, age, action = raw[self.position], raw[self.age], raw[self.command]
        if position.shape != (2,) or age.shape != (2,) or action.shape != (self.action_dim,):
            raise ValueError("Invalid raw KF feature layout")
        candidates = []
        for channel in np.flatnonzero(fresh):
            age_in_ticks = age[channel] / self.dt
            if not 0 <= age_in_ticks <= tick + 0.0001:
                raise ValueError("Fresh packet has a future or pre-episode acquisition time")
            delay = round(age_in_ticks)
            if abs(age_in_ticks - delay) > 1e-4:
                raise ValueError("Fresh packet acquisition age must be an integer control-tick multiple")
            candidates.append((int(channel), tick - delay, float(position[channel])))
        return action.copy(), candidates

    def _assimilate(self, mean, covariance, measurements):
        # Scalar Joseph-form update; deterministic channel ordering is fixed.
        for channel, value in sorted(measurements.items()):
            variance = covariance[channel, channel] + self.r[channel]
            if not np.isfinite(variance) or variance <= 0:
                raise RuntimeError("Nonpositive delayed KF innovation variance")
            gain = covariance[:, channel] / variance
            mean = mean + gain * (value - mean[channel])
            joseph = np.eye(4)
            joseph[:, channel] -= gain
            covariance = joseph @ covariance @ joseph.T + self.r[channel] * np.outer(gain, gain)
            covariance = (covariance + covariance.T) * 0.5
        return mean, covariance

    def __call__(self, raw):
        tick = self.tick + 1
        action, candidates = self._raw_candidates(raw, tick)
        self.tick = tick
        self.history[tick] = {"previous_action": action, "measurements": {}, "posterior": None}
        first = tick
        oldest = max(0, tick - self.max_delay)
        for channel, source, value in candidates:
            if source <= self.last_source[channel]:
                self.ignored_stale_packets += 1
                continue
            self.last_source[channel] = source
            if source < oldest:
                self.ignored_out_of_window_packets += 1
                continue
            self.history[source]["measurements"][channel] = value
            self.accepted_packets += 1
            first = min(first, source)
        prior_record = self.history.get(first - 1)
        mean, covariance = self.anchor if prior_record is None else prior_record["posterior"]
        for source_tick in range(first, tick + 1):
            record = self.history[source_tick]
            if source_tick > 0:
                mean = self.a @ mean + self.b @ record["previous_action"] + self.c
                covariance = self.a @ covariance @ self.a.T + self.q
            mean, covariance = self._assimilate(mean, covariance, record["measurements"])
            if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
                raise RuntimeError("Nonfinite delayed KF state")
            record["posterior"] = (mean, covariance)
        while len(self.history) > self.max_delay + 1:
            _, pruned = self.history.popitem(last=False)
            self.anchor = pruned["posterior"]
        return mean.copy()


def factory(info):
    """Fresh causal observer instance for exactly one closed-loop episode."""
    return DelayedLocalKalman(info, nominal_local_model(info["task"]))
