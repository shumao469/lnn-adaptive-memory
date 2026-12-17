"""Causal delayed Kalman variants for the Reacher feedback comparison."""
from __future__ import annotations

import math

import numpy as np


HYPOTHESES = (
    "nominal", "higher_process_variance",
    "low_measurement_variance", "low_measurement_higher_process_variance",
    "high_measurement_variance", "high_measurement_higher_process_variance",
)


def _check_parameters(torque_sd, sensor_sd, sensor_sd_scale, forgetting):
    if not math.isfinite(torque_sd) or torque_sd <= 0:
        raise ValueError("Process torque standard deviation must be positive")
    if not math.isfinite(sensor_sd) or sensor_sd <= 0:
        raise ValueError("Sensor standard deviation must be positive")
    if not math.isfinite(sensor_sd_scale) or sensor_sd_scale <= 1:
        raise ValueError("Measurement standard-deviation scale must exceed one")
    if not math.isfinite(forgetting) or not 0 < forgetting <= 1:
        raise ValueError("Discount must be in (0, 1]")


def observer_spec(robots, classical, *, torque_sd=.50, sensor_sd=.001, sensor_sd_scale=3., forgetting=.98):
    """Return the fixed hypotheses and the inference rule in JSON-ready form."""
    _check_parameters(torque_sd, sensor_sd, sensor_sd_scale, forgetting)
    nominal = classical.factory(robots.metadata("reacher"))
    added_process_covariance = torque_sd**2 * (nominal.b @ nominal.b.T)
    return {
        "nominal_process_covariance": nominal.q.tolist(),
        "nominal_measurement_variance": nominal.r.tolist(),
        "added_process_covariance": added_process_covariance.tolist(),
        "relative_process_variance_added_diagonal": (
            np.diag(added_process_covariance) / np.diag(nominal.q)
        ).tolist(),
        "torque_sd_Nm": torque_sd,
        "low_sensor_sd_rad": sensor_sd,
        "high_sensor_sd_rad": sensor_sd * sensor_sd_scale,
        "sensor_sd_scale": sensor_sd_scale,
        "process_augmentation": "torque_sd^2 B B^T under the frozen nominal input map B",
        "hypotheses": list(HYPOTHESES),
        "forgetting_per_delivery": forgetting,
        "initial_hypothesis_weights": [1 / len(HYPOTHESES)] * len(HYPOTHESES),
        "shared_initial_state": "Frozen nominal prior mean and covariance in every hypothesis",
        "observed_inputs": "Causal position packets, capture age and previous applied saturated action",
        "score": "Capture-aligned scalar Gaussian predictive log likelihood in frozen channel order",
        "score_note": (
            "Same-source channels use sequential conditional scores. Late measurements replay the bounded "
            "observer history; cached scores are never retrospectively accumulated. The mixture does not "
            "observe the scenario regime, disturbance torque, or shift schedule."
        ),
    }


def make_factories(robots, classical, *, torque_sd=.50, sensor_sd=.001, sensor_sd_scale=3., forgetting=.98):
    """Create fresh callable nominal and adaptive KF observers per episode."""
    _check_parameters(torque_sd, sensor_sd, sensor_sd_scale, forgetting)

    class CaptureScoredKalman(classical.DelayedLocalKalman):
        """Use the frozen filter and collect scores only for newly accepted packets."""

        def __init__(self, info):
            super().__init__(info, robots.nominal_local_model(info["task"]))
            self.capture_mask = np.zeros(2, dtype=bool)
            self.capture_age_seconds = np.zeros(2)
            self.capture_innovation = np.zeros(2)
            self.capture_innovation_raw = np.zeros(2)
            self.capture_innovation_variance = np.zeros(2)
            self.log_likelihood = 0.
            self._new_packets = set()
            self._replay_source = 0

        def _raw_candidates(self, raw, tick):
            action, candidates = super()._raw_candidates(raw, tick)
            oldest = max(0, tick - self.max_delay)
            self._new_packets = {(channel, source) for channel, source, _ in candidates
                                 if source > self.last_source[channel] and source >= oldest}
            self._replay_source = min((source for _, source in self._new_packets), default=tick)
            return action, candidates

        def _assimilate(self, mean, covariance, measurements):
            source = self._replay_source
            self._replay_source += 1
            if not any((channel, source) in self._new_packets for channel in measurements):
                return super()._assimilate(mean, covariance, measurements)
            for channel, value in sorted(measurements.items()):
                if (channel, source) in self._new_packets:
                    variance = covariance[channel, channel] + self.r[channel]
                    if not math.isfinite(variance) or variance <= 0:
                        raise RuntimeError("Nonpositive capture innovation variance")
                    innovation = value - mean[channel]
                    whitened = innovation / math.sqrt(variance)
                    self.capture_mask[channel] = True
                    self.capture_age_seconds[channel] = (self.tick - source) * self.dt
                    self.capture_innovation[channel] = whitened
                    self.capture_innovation_raw[channel] = innovation
                    self.capture_innovation_variance[channel] = variance
                    self.log_likelihood -= .5 * (math.log(variance) + whitened**2)
                mean, covariance = super()._assimilate(mean, covariance, {channel: value})
            return mean, covariance

        def __call__(self, raw):
            self.capture_mask.fill(False)
            self.capture_age_seconds.fill(0.)
            self.capture_innovation.fill(0.)
            self.capture_innovation_raw.fill(0.)
            self.capture_innovation_variance.fill(0.)
            self.log_likelihood = 0.
            return super().__call__(raw)

    class AdaptiveKalman:
        def __init__(self, info):
            self.filters = tuple(CaptureScoredKalman(info) for _ in HYPOTHESES)
            for index in (1, 3, 5):
                filt = self.filters[index]
                filt.q += torque_sd**2 * (filt.b @ filt.b.T)
            for index in (2, 3):
                self.filters[index].r.fill(sensor_sd**2)
            for index in (4, 5):
                self.filters[index].r.fill((sensor_sd * sensor_sd_scale)**2)
            self.weights = np.full(len(HYPOTHESES), 1 / len(HYPOTHESES))
            self._log_weights = np.zeros(len(HYPOTHESES))

        def __call__(self, raw):
            states = np.stack([filt(raw) for filt in self.filters])
            if self.filters[0].capture_mask.any():
                likelihoods = np.array([filt.log_likelihood for filt in self.filters])
                if not np.isfinite(likelihoods).all():
                    raise RuntimeError("Nonfinite capture likelihood")
                self._log_weights = forgetting * self._log_weights + likelihoods
                self._log_weights -= self._log_weights.max()
                weights = np.exp(self._log_weights)
                self.weights = weights / weights.sum()
            return self.weights @ states

    return CaptureScoredKalman, AdaptiveKalman
