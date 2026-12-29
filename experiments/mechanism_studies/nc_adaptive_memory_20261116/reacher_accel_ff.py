"""Nominal inertial feedforward for the frozen Reacher trajectory controller."""

from __future__ import annotations

import numpy as np

from reacher import HORIZON, TASK


KP = np.array([52., 48.])
KD = np.array([9., 8.])


def reference_accel_table(sim, nominal_sim, *, horizon=HORIZON, verify_inertia=False):
    """Return joint torques in N m from desired acceleration alone.

    The episode simulator supplies its scheduled reference, after reset. The
    separate nominal simulator supplies the inertia of the same robot. Its
    model is evaluated in scratch data at the desired joint positions.
    """
    if sim.task != TASK or nominal_sim.task != TASK or nominal_sim.model is sim.model:
        raise ValueError("Reacher feedforward requires a separate nominal model")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Positive integer reference horizon required")
    model, mj = nominal_sim.model, nominal_sim.mj
    data = mj.MjData(model)
    inertia = np.empty((model.nv, model.nv), dtype=np.float64)
    indices = np.arange(horizon, dtype=np.float64)
    phase = sim.angular_frequency * indices[:, None] * sim.dt + sim.phases
    qdd = -sim.amplitudes * sim.angular_frequency**2 * (
        np.sin(phase) + .72 * np.sin(2 * phase)
    )
    feedforward = np.empty((horizon, 2), dtype=np.float64)
    for tick, acceleration in enumerate(qdd):
        position, velocity = sim.reference(tick)
        data.qpos[:2] = position
        data.qvel[:2] = velocity
        mj.mj_forward(model, data)
        mj.mj_fullM(model, data, inertia)
        feedforward[tick] = inertia[:2, :2] @ acceleration
        if verify_inertia:
            data.qacc[:] = 0.
            mj.mj_inverse(model, data)
            zero_acceleration = data.qfrc_inverse[:2].copy()
            data.qacc[:2] = acceleration
            mj.mj_inverse(model, data)
            torque_difference = data.qfrc_inverse[:2] - zero_acceleration
            if not np.allclose(feedforward[tick], torque_difference, rtol=1e-11, atol=1e-12):
                raise RuntimeError("Reference inertia torque disagrees with inverse dynamics")
    if not np.isfinite(feedforward).all():
        raise RuntimeError("Nonfinite reference acceleration torque")
    return feedforward


def acceleration_ff_command(sim, estimate, tick, feedforward):
    """Apply the frozen PD gains with one actuator limit on the summed torque."""
    q, v = sim.reference(tick)
    feedback = KP * (q - estimate[:2]) + KD * (v - estimate[2:])
    return np.clip(feedback + feedforward[tick], -sim.limit, sim.limit)
