"""Independent development-only MuJoCo observer-in-controller tasks.

No npj trajectories, checkpoints, seeds, protocols or result files are read.
Reacher uses the Gymnasium v5 plant, not the original fixed-target RL task.
No physical hardware, held-out confirmatory evaluation, or transfer is implied.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import heapq
import math
import time

import numpy as np


TASKS = ("inverted_pendulum", "reacher")
_ENV_IDS = {
    "inverted_pendulum": "InvertedPendulum-v5",
    "reacher": "Reacher-v5",
}
_FRAME_SKIP = 2
_DT = {"inverted_pendulum": 0.04, "reacher": 0.02}
_PENALTY = {"inverted_pendulum": 0.35, "reacher": 0.50}
_TEACHER_RMSE_LIMIT = {
    "inverted_pendulum": {"nominal": 0.035, "dynamics": 0.050},
    "reacher": {"nominal": 0.035, "dynamics": 0.050},
}


def metadata(task):
    """Feature layout and physical units; no fitted statistics or data access."""
    env_id = _ENV_IDS[task]
    pendulum = task == "inverted_pendulum"
    action_dim = 1 if pendulum else 2
    return {
        "task": task,
        "env_id": env_id,
        "input_dim": 9 + action_dim,
        "output_dim": 4,
        "obs_dim": 2,
        "q_dim": 2,
        "action_dim": action_dim,
        "dt": _DT[task],
        "frame_skip": _FRAME_SKIP,
        "position_slice": (0, 2),
        "present_slice": (2, 4),
        "fresh_slice": (4, 6),
        "age_slice": (6, 8),
        "dt_index": 8,
        "command_slice": (9, 9 + action_dim),
        "state_units": ("m", "rad", "m/s", "rad/s") if pendulum else
        ("rad", "rad", "rad/s", "rad/s"),
        "age_units": "s",
        "command_units": "N" if pendulum else "N m",
        "command_limit": (300.0,) if pendulum else (200.0, 200.0),
        "tracking_units": "rad" if pendulum else "m",
        "teacher": "nominal_discrete_lqr" if pendulum else "fixed_joint_pd",
        "dynamics_mass_scale": "pole mass/inertia" if pendulum else
        "arm links' mass/inertia and joint-reflected armature",
        "development_only": True,
    }


@dataclass(frozen=True)
class Condition:
    gap_min: int = 1
    gap_max: int = 1
    delay_min: int = 0
    delay_max: int = 0
    dropout: float = 0.0
    noise_sd: float = 0.001
    mass_scale: float = 1.0
    damping_scale: float = 1.0
    shift_fraction: float = 0.40

    def __post_init__(self):
        for lo, hi, lower in (
            (self.gap_min, self.gap_max, 1), (self.delay_min, self.delay_max, 0)
        ):
            if not isinstance(lo, int) or not isinstance(hi, int) or not lower <= lo <= hi:
                raise ValueError("Invalid integer acquisition gap/delivery delay")
        if not 0 <= self.dropout <= 1 or not math.isfinite(self.noise_sd) or self.noise_sd < 0:
            raise ValueError("Invalid dropout/noise")
        if not all(math.isfinite(s) and s > 0 for s in (self.mass_scale, self.damping_scale)):
            raise ValueError("Dynamics scales must be finite and positive")
        if not 0 <= self.shift_fraction < 1:
            raise ValueError("Shift fraction must be in [0,1)")


CONDITIONS = {
    "nominal": Condition(),
    "sparse": Condition(gap_min=2, gap_max=4),
    "delay": Condition(delay_min=1, delay_max=3),
    "dynamics": Condition(mass_scale=1.30, damping_scale=1.35),
    "combined": Condition(gap_min=2, gap_max=4, delay_min=1, delay_max=3,
                          dropout=0.08, mass_scale=1.30, damping_scale=1.35),
}


class PositionPackets:
    """Per-channel exogenous schedules; payloads come only from the current plant.

    Packet ages are based on acquisition, not arrival. Older packets do not
    replace a newer sample already seen. Each channel can start unobserved.
    """

    def __init__(self, seed, horizon, condition, n_channels=2):
        streams = np.random.SeedSequence(seed).spawn(n_channels)
        self.acquisition = []
        for stream in streams:
            gap_rng, delay_rng, drop_rng, noise_rng = [
                np.random.default_rng(s) for s in stream.spawn(4)
            ]
            # Tick-indexed draws retain common random numbers when gap schedules change.
            delays = delay_rng.integers(condition.delay_min, condition.delay_max + 1,
                                        size=horizon)
            drops = drop_rng.random(horizon)
            noise = noise_rng.normal(0, condition.noise_sd, size=horizon)
            tick = 0
            schedule = {}
            while tick < horizon:
                if drops[tick] >= condition.dropout:
                    schedule[tick] = (tick + int(delays[tick]), float(noise[tick]))
                tick += int(gap_rng.integers(condition.gap_min, condition.gap_max + 1))
            self.acquisition.append(schedule)
        self.pending = []
        self.source = np.full(n_channels, -1, dtype=np.int64)
        self.values = np.zeros(n_channels)
        self.last_tick = -1
        # Hash only the exogenous schedule, not method-dependent payloads.
        self.schedule_sha256 = hashlib.sha256(repr(self.acquisition).encode("ascii")).hexdigest()

    def observe(self, tick, position, dt):
        if tick != self.last_tick + 1:
            raise ValueError("Call sensor once per consecutive control tick")
        self.last_tick = tick
        for channel, schedule in enumerate(self.acquisition):
            if tick in schedule:
                arrival, noise = schedule[tick]
                heapq.heappush(self.pending, (arrival, tick, channel, float(position[channel]) + noise))
        fresh = np.zeros_like(self.values)
        while self.pending and self.pending[0][0] <= tick:
            arrival, source, channel, value = heapq.heappop(self.pending)
            if not 0 <= source <= arrival <= tick:
                raise RuntimeError("Noncausal position packet")
            if source > self.source[channel]:
                self.source[channel] = source
                self.values[channel] = value
                fresh[channel] = 1
        present = self.source >= 0
        age = np.where(present, tick - self.source, tick + 1) * dt
        return self.values.copy(), present, fresh, age


def _make_env(task):
    import gymnasium as gym
    # Unwrap only the time limit and observation/reward API. Physics is unchanged.
    return gym.make(_ENV_IDS[task], frame_skip=_FRAME_SKIP).unwrapped


def _make_trim(model, task):
    """Known nominal reference state, not estimated from development outcomes."""
    if task == "reacher":
        return np.array([0., -0.65, 0., 0.])
    import mujoco
    from scipy.optimize import brentq

    scratch = mujoco.MjData(model)

    def angular_force(angle):
        scratch.qpos[:] = [0.0, angle]
        scratch.qvel[:] = 0.0
        scratch.qacc[:] = 0.0
        mujoco.mj_inverse(model, scratch)
        return scratch.qfrc_inverse[1]

    angle = brentq(angular_force, -0.05, 0.05)
    return np.array([0., angle, 0., 0.])


@lru_cache(maxsize=2)
def _nominal_local_model(task):
    """Discrete MuJoCo finite differences about a fixed nominal operating point."""
    import mujoco
    env = _make_env(task)
    try:
        model = env.model
        info = metadata(task)
        scratch = mujoco.MjData(model)
        trim = _make_trim(model, task)
        gears = model.actuator_gear[:, 0].copy()

        def transition(x, u):
            mujoco.mj_resetData(model, scratch)
            scratch.qpos[:2] = x[:2]
            scratch.qvel[:2] = x[2:]
            scratch.ctrl[:] = u / gears
            mujoco.mj_forward(model, scratch)
            mujoco.mj_step(model, scratch, nstep=_FRAME_SKIP)
            return np.concatenate((scratch.qpos[:2], scratch.qvel[:2]))

        zero = np.zeros(info["action_dim"])
        dx = np.eye(4) * 1e-5
        du = np.eye(info["action_dim"]) * 1e-3
        a = np.column_stack([(transition(trim + d, zero) - transition(trim - d, zero)) / 2e-5
                             for d in dx])
        b = np.column_stack([(transition(trim, d) - transition(trim, -d)) / 2e-3 for d in du])
        c = transition(trim, zero) - a @ trim
        if not all(np.all(np.isfinite(v)) for v in (a, b, c)):
            raise RuntimeError("Nonfinite nominal transition")
        return a, b, c, trim
    finally:
        env.close()


def nominal_local_model(task):
    """Return independent copies of A, B, c, trim for x_next=A x+B u+c.

    Local linearization, not an oracle full nonlinear/dynamics-shift model.
    Use actual known timestamps and actions to handle delayed measurements.
    """
    return tuple(array.copy() for array in _nominal_local_model(task))


@lru_cache(maxsize=1)
def _pendulum_gain():
    from scipy.linalg import solve_discrete_are
    a, b, _, trim = _nominal_local_model("inverted_pendulum")
    q = np.diag([4.0, 80.0, 1.0, 3.0])
    r = np.array([[0.006]])
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(b.T @ p @ b + r, b.T @ p @ a)
    return gain, trim


class _Simulator:
    def __init__(self, task):
        import mujoco
        self.mj = mujoco
        self.task = task
        self.info = metadata(task)
        self.env = _make_env(task)
        self.model, self.data = self.env.model, self.env.data
        self._constant_data = mujoco.MjData(self.model)
        self.gears = self.model.actuator_gear[:, 0].copy()
        self.dt = float(self.env.dt)
        self.limit = np.asarray(self.info["command_limit"])
        if not math.isclose(self.dt, self.info["dt"], abs_tol=1e-12):
            self.close()
            raise RuntimeError("Unexpected simulator control interval")
        if not np.allclose(self.model.actuator_ctrlrange[:, 1] * self.gears, self.limit):
            self.close()
            raise RuntimeError("Unexpected actuator calibration")
        body_names = ("pole",) if task == "inverted_pendulum" else ("body0", "body1", "fingertip")
        self.body_ids = [self.model.body(name).id for name in body_names]
        self.mass = self.model.body_mass[self.body_ids].copy()
        self.inertia = self.model.body_inertia[self.body_ids].copy()
        self.armature = self.model.dof_armature[:2].copy()
        self.damping = self.model.dof_damping[:2].copy()
        self.bad_warnings = [
            int(getattr(mujoco.mjtWarning, name))
            for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL")
        ]
        if self.task == "reacher":
            self.tip_id = self.model.body("fingertip").id
            self.target_id = self.model.body("target").id
            self.lengths = [self.model.body("body1").pos[0], self.model.body("fingertip").pos[0]]
        else:
            self.gain, self.trim = _pendulum_gain()

    def close(self):
        self.env.close()

    def set_dynamics(self, mass_scale, damping_scale):
        self.model.body_mass[self.body_ids] = self.mass * mass_scale
        self.model.body_inertia[self.body_ids] = self.inertia * mass_scale
        # The standard Reacher's joint armature dominates link inertia, so
        # change reflected inertia as part of the explicit effective-load shift.
        self.model.dof_armature[:2] = self.armature * mass_scale
        self.model.dof_damping[:2] = self.damping * damping_scale
        # Use scratch data so changing derived model constants cannot reset the live state.
        self.mj.mj_setConst(self.model, self._constant_data)
        self.mj.mj_forward(self.model, self.data)

    def reset(self, seed):
        self.numerical_failure = False
        self.mj.mj_resetData(self.model, self.data)
        self.set_dynamics(1.0, 1.0)
        rng = np.random.default_rng(seed)
        if self.task == "reacher":
            self.amplitudes = rng.uniform([0.19, 0.16], [0.41, 0.35])
            self.angular_frequency = 2 * np.pi * rng.uniform([0.17, 0.25], [0.31, 0.43])
            self.phases = rng.uniform(-np.pi, np.pi, 2)
            q, v = self.reference(0)
            self.data.qpos[:2] = q + rng.uniform(-0.10, 0.10, 2)
            self.data.qvel[:2] = v + rng.uniform(-0.12, 0.12, 2)
            self._set_target(q)
        else:
            self.data.qpos[:2] = self.trim[:2] + rng.uniform([-0.045, -0.028], [0.045, 0.028])
            self.data.qvel[:2] = rng.uniform([-0.05, -0.05], [0.05, 0.05])
        self.mj.mj_forward(self.model, self.data)

    def state(self):
        return np.concatenate((self.data.qpos[:2], self.data.qvel[:2]))

    def reference(self, tick):
        if self.task == "inverted_pendulum":
            return self.trim[:2], self.trim[2:]
        phase = self.angular_frequency * tick * self.dt + self.phases
        # Mixed fundamental / harmonic references, independently seeded for this study.
        q = np.array([0.0, -0.65]) + self.amplitudes * (np.sin(phase) + 0.18 * np.sin(2 * phase))
        v = self.amplitudes * self.angular_frequency * (np.cos(phase) + 0.36 * np.cos(2 * phase))
        return q, v

    def _set_target(self, qref):
        l1, l2 = self.lengths
        q1, q2 = qref
        self.data.qpos[2:] = [l1 * math.cos(q1) + l2 * math.cos(q1 + q2),
                             l1 * math.sin(q1) + l2 * math.sin(q1 + q2)]
        self.data.qvel[2:] = 0

    def command(self, estimate, tick):
        if self.task == "inverted_pendulum":
            u = -self.gain @ (estimate - self.trim)
        else:
            q, v = self.reference(tick)
            u = np.array([52., 48.]) * (q - estimate[:2]) + np.array([9., 8.]) * (v - estimate[2:])
        return np.clip(u, -self.limit, self.limit)

    def step(self, command, next_tick):
        before_time = self.data.time
        before_warnings = self.data.warning.number[self.bad_warnings].copy()
        self.data.ctrl[:] = command / self.gears
        self.mj.mj_step(self.model, self.data, nstep=_FRAME_SKIP)
        if self.task == "reacher":
            self._set_target(self.reference(next_tick)[0])
        self.mj.mj_forward(self.model, self.data)
        self.numerical_failure = bool(
            not math.isclose(self.data.time, before_time + self.dt, abs_tol=1e-9)
            or np.any(self.data.warning.number[self.bad_warnings] > before_warnings)
        )

    def tracking_error(self, x):
        if self.task == "inverted_pendulum":
            return abs(float(x[1] - self.trim[1]))
        return float(np.linalg.norm(self.data.xipos[self.tip_id, :2] -
                                    self.data.xipos[self.target_id, :2]))

    def failure(self, x):
        if self.numerical_failure:
            return "simulator_numerical_warning"
        if not np.all(np.isfinite(x)):
            return "nonfinite_plant_state"
        if self.task == "inverted_pendulum":
            if abs(x[1]) > 0.20:
                return "pole_fall"
            if abs(x[0]) >= 0.90:
                return "cart_rail_limit"
        elif abs(x[0]) > math.pi or abs(x[1]) > 2.90:
            return "joint_excursion"
        if max(abs(x[2:])) > 30.0:
            return "velocity_limit"
        return None


def _feature(sensor, tick, x, dt, prior_command):
    values, present, fresh, age = sensor.observe(tick, x[:2], dt)
    return np.concatenate((values, present, fresh, age, [dt], prior_command)).astype(np.float32)


def _shift_tick(condition, horizon):
    if condition.mass_scale == condition.damping_scale == 1.0:
        return None
    return min(horizon - 1, int(horizon * condition.shift_fraction))


def _episode_stream(seed):
    plant, sensor = np.random.SeedSequence(seed).spawn(2)
    return plant, sensor.generate_state(4).tolist()


def _training_condition(rng, index):
    if index % 4 == 0:
        return CONDITIONS["nominal"]
    return Condition(gap_max=3, delay_max=2, dropout=0.05,
                     mass_scale=float(rng.uniform(0.90, 1.15)),
                     damping_scale=float(rng.uniform(0.90, 1.15)),
                     shift_fraction=float(rng.uniform(0.30, 0.60)))


def teacher_data(task, cfg):
    """Generate new, complete causal expert episodes; reject teacher failures.

    Returns raw physical x/y; scales must be estimated from these training arrays
    only. Datasets are intentionally generated in a new NC development namespace.
    """
    n, horizon = int(cfg["train_episodes"]), int(cfg["train_ticks"])
    if n < 1 or horizon < 2:
        raise ValueError("Need at least one training episode and two control ticks")
    streams = np.random.SeedSequence([int(cfg["training_data_seed"]), TASKS.index(task)]).spawn(n)
    sim = _Simulator(task)
    try:
        info = dict(sim.info)
        xs = np.empty((n, horizon, info["input_dim"]), dtype=np.float32)
        ys = np.empty((n, horizon, info["output_dim"]), dtype=np.float32)
        conditions = []
        schedule_hashes = []
        tracking = np.empty((n, horizon), dtype=np.float64)
        for index, stream in enumerate(streams):
            con_seed, roll_seed = stream.spawn(2)
            condition = _training_condition(np.random.default_rng(con_seed), index)
            plant_seed, sensor_seed = _episode_stream(roll_seed.generate_state(4).tolist())
            sim.reset(plant_seed)
            sensor = PositionPackets(sensor_seed, horizon, condition)
            conditions.append(asdict(condition))
            schedule_hashes.append(sensor.schedule_sha256)
            prior = np.zeros(info["action_dim"])
            shift = _shift_tick(condition, horizon)
            for tick in range(horizon):
                if tick == shift:
                    sim.set_dynamics(condition.mass_scale, condition.damping_scale)
                state = sim.state()
                xs[index, tick] = _feature(sensor, tick, state, sim.dt, prior)
                ys[index, tick] = state
                prior = sim.command(state, tick)
                sim.step(prior, tick + 1)
                next_state = sim.state()
                reason = sim.failure(next_state)
                if reason is not None:
                    raise RuntimeError(f"Training teacher failed: {task} episode={index} tick={tick} {reason}")
                tracking[index, tick] = sim.tracking_error(next_state)
        info.update({
            "training_data_seed": int(cfg["training_data_seed"]),
            "training_episodes": n,
            "training_ticks": horizon,
            "teacher_failures": 0,
            "teacher_tracking_rmse": float(np.sqrt(np.mean(tracking ** 2))),
            "teacher_worst_episode_rmse": float(np.max(np.sqrt(np.mean(tracking ** 2, axis=1)))),
            "training_conditions": conditions,
            "training_schedule_sha256": schedule_hashes,
            "training_array_sha256": hashlib.sha256(xs.tobytes() + ys.tobytes()).hexdigest(),
        })
        return xs, ys, info
    finally:
        sim.close()


def evaluate(task, cfg, predictor_factory, condition, seed):
    """One feedback rollout; callable sees only causal features in physical units.

    A None predictor factory denotes the full-state oracle controller reference.
    The estimate is compared with the pre-action state, tracking with the
    post-action state/reference. Failure cannot shorten the tracking denominator.
    """
    name = condition if isinstance(condition, str) else "custom"
    condition = CONDITIONS[condition] if isinstance(condition, str) else condition
    if not isinstance(condition, Condition):
        raise TypeError("Expected a named condition or Condition")
    horizon = int(cfg["validation_ticks"])
    if horizon < 2:
        raise ValueError("Need at least two control ticks")
    info = metadata(task)
    predictor = None if predictor_factory is None else predictor_factory(dict(info))
    if predictor_factory is not None and not callable(predictor):
        raise TypeError("predictor_factory must return a callable")
    plant_seed, sensor_seed = _episode_stream(int(seed))
    packets = PositionPackets(sensor_seed, horizon, condition)
    sim = _Simulator(task)
    penalty = _PENALTY[task]
    errors, state_errors, commands, latencies = [], [], [], []
    sat_count = 0
    reason = None
    try:
        sim.reset(plant_seed)
        initial_state = sim.state().tolist()
        prior = np.zeros(info["action_dim"])
        shift = _shift_tick(condition, horizon)
        for tick in range(horizon):
            if tick == shift:
                sim.set_dynamics(condition.mass_scale, condition.damping_scale)
            state = sim.state()
            features = _feature(packets, tick, state, sim.dt, prior)
            if predictor is None:
                estimate = state
            else:
                start = time.perf_counter_ns()
                estimate = np.asarray(predictor(features), dtype=np.float64)
                latencies.append((time.perf_counter_ns() - start) * 1e-6)
            if estimate.shape != (info["output_dim"],):
                raise ValueError(f"Expected state shape ({info['output_dim']},), received {estimate.shape}")
            if not np.all(np.isfinite(estimate)):
                reason = "nonfinite_estimate"
                break
            state_errors.append((estimate - state) ** 2)
            prior = sim.command(estimate, tick)
            sat_count += int(np.any(np.abs(prior) >= sim.limit))
            commands.append(prior.copy())
            sim.step(prior, tick + 1)
            next_state = sim.state()
            reason = sim.failure(next_state)
            error = sim.tracking_error(next_state)
            if not math.isfinite(error):
                reason = reason or "nonfinite_tracking"
            if reason is not None:
                errors.append(max(penalty, error) if math.isfinite(error) else penalty)
                break
            errors.append(error)
        completed_steps = len(commands)
        scored = errors + [max(penalty, errors[-1] if errors else penalty)] * (horizon - len(errors))
        return {
            "task": task,
            "condition": name,
            "condition_spec": asdict(condition),
            "seed": int(seed),
            "initial_state": initial_state,
            "horizon": horizon,
            "completed_steps": completed_steps,
            "failed": reason is not None,
            "failure_reason": reason,
            "tracking_rmse": float(np.sqrt(np.mean(np.square(scored)))),
            "tracking_mean_abs": float(np.mean(scored)),
            "tracking_units": info["tracking_units"],
            "tracking_penalty": penalty,
            "state_rmse": (np.sqrt(np.mean(state_errors, axis=0)).tolist()
                           if state_errors else None),
            "state_rmse_steps": len(state_errors),
            "mean_squared_command": (float(np.mean(np.square(commands))) if commands else None),
            "saturation_fraction": sat_count / completed_steps if completed_steps else None,
            "predictor_latency_ms_p95": float(np.quantile(latencies, 0.95)) if latencies else None,
            "schedule_sha256": packets.schedule_sha256,
            "dynamics_shift_tick": shift,
            "oracle_full_state": predictor is None,
            "development_only": True,
        }
    finally:
        sim.close()


def teacher_feasibility(task, cfg, seeds, conditions=("nominal", "dynamics")):
    """Check every declared oracle episode against development feasibility limits."""
    seeds = [int(s) for s in seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Feasibility requires nonempty independent seed IDs")
    records = [evaluate(task, cfg, None, condition, seed)
               for condition in conditions for seed in seeds]
    by_condition = {}
    for condition in conditions:
        subset = [r for r in records if r["condition"] == condition]
        limit = _TEACHER_RMSE_LIMIT[task][condition]
        worst = max(r["tracking_rmse"] for r in subset)
        failures = sum(r["failed"] for r in subset)
        by_condition[condition] = {
            "episodes": len(subset), "failures": failures,
            "worst_episode_rmse": worst, "episode_rmse_limit": limit,
            "tracking_units": metadata(task)["tracking_units"],
            "passed": failures == 0 and worst <= limit,
        }
    return {
        "task": task,
        "passed": all(item["passed"] for item in by_condition.values()),
        "by_condition": by_condition,
        "records": records,
        "development_only": True,
    }
