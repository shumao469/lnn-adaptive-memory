"""Deterministic encoder and actuator components for a virtual Reacher bench."""

import math
from numbers import Integral

import numpy as np


def quantized_state(state, counts=16384):
    """Quantize the two angles to the nearest encoder count and leave velocity intact.

    Pass the result into the frozen position packet interface so sensor noise is
    applied at acquisition, before the packet delivery schedule.
    """
    if isinstance(counts, bool) or not isinstance(counts, Integral) or counts < 2:
        raise ValueError("Encoder counts per turn must be an integer of at least two")
    quantized = np.array(state, dtype=np.float64, copy=True)
    if quantized.shape != (4,) or not np.isfinite(quantized).all():
        raise ValueError("Expected finite joint angles and velocities")
    resolution = math.tau / counts
    quantized[:2] = np.rint(quantized[:2] / resolution) * resolution
    return quantized


class FirstOrderActuator:
    """First-order applied joint torque driven by a held clipped command.

    The boundary state follows the exact one-pole update. With
    interval_average enabled, the simulator receives the exact time average
    over the current interval as a single held torque. Otherwise it receives
    the updated boundary torque. In either case, the returned torque is the
    plant input to log and feed to the observer at the next sample.
    """

    def __init__(self, dt=.02, lag_seconds=.01, limit=None, *, interval_average=False):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Control interval must be finite and positive")
        if not math.isfinite(lag_seconds) or lag_seconds < 0:
            raise ValueError("Actuator lag must be finite and nonnegative")
        self.dt = float(dt)
        self.lag_seconds = float(lag_seconds)
        self.interval_average = bool(interval_average)
        self._limit = None if limit is None else np.broadcast_to(np.asarray(limit, dtype=np.float64), (2,)).copy()
        if self._limit is not None and (not np.isfinite(self._limit).all() or np.any(self._limit <= 0)):
            raise ValueError("Actuator limits must be finite and positive")
        if self.lag_seconds > 0:
            dt_over_lag = self.dt / self.lag_seconds
            self._command_boundary_weight = -math.expm1(-dt_over_lag)
            self._prior_average_weight = self._command_boundary_weight / dt_over_lag if dt_over_lag else 1.0
        else:
            self._command_boundary_weight = 1.0
            self._prior_average_weight = 0.0
        self.reset()

    def reset(self):
        self._boundary = np.zeros(2)
        self._applied = np.zeros(2)

    @property
    def applied(self):
        return self._applied.copy()

    @property
    def boundary_torque(self):
        return self._boundary.copy()

    def step(self, command):
        command = np.asarray(command, dtype=np.float64)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite joint torque commands")
        if self._limit is not None:
            command = np.clip(command, -self._limit, self._limit)
        previous = self._boundary
        w = self._command_boundary_weight
        self._boundary = (1.0 - w) * previous + w * command
        if self.interval_average:
            mean_prior = self._prior_average_weight
            self._applied = mean_prior * previous + (1.0 - mean_prior) * command
        else:
            self._applied = self._boundary
        return self.applied
