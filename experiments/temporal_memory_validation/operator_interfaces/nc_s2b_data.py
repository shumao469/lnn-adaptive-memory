"""Fresh, causal NC S2b development training data on KF-controlled rollouts.

There is no path to old training files, checkpoints, or formal held-out data.
The estimator is a fixed nominal delayed KF and never gets simulator truth.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
import time

import numpy as np

from nc_robots import (
    CONDITIONS, TASKS, Condition, PositionPackets, _PENALTY, _Simulator, _feature,
    _episode_stream, _shift_tick, evaluate, metadata,
)
from nc_stage2_classical import DELAYED_KF_SPEC, factory as delayed_kf_factory


_STREAM_TAG = 0x4E435242  # Independent NC residual-development generator namespace.


def _episode_condition(rng, index):
    # Train on the same perturbation axes but not on development schedules.
    # Severity remains moderate; shifted dynamics may increase or decrease.
    family = ("nominal", "sparse", "delay", "dynamics", "combined")[index % 5]
    if family == "nominal":
        return family, CONDITIONS["nominal"]
    values = {}
    if family in {"sparse", "combined"}:
        values.update(gap_max=3)
    if family in {"delay", "combined"}:
        values.update(delay_max=2)
    if family == "combined":
        values.update(dropout=0.05)
    if family in {"dynamics", "combined"}:
        values.update(mass_scale=float(rng.uniform(0.88, 1.18)),
                      damping_scale=float(rng.uniform(0.88, 1.18)),
                      shift_fraction=float(rng.uniform(0.30, 0.60)))
    return family, Condition(**values)


def build_data(task, cfg):
    """Return raw features, KF estimates, physical residual labels, and receipt.

    raw[N,T,F] contains actual previous applied controls; kf[N,T,4] and
    target[N,T,4] are physical units, with target = true_state - kf_state.
    All three arrays are float32. A failed teacher rollout aborts the whole
    dataset rather than silently dropping a seed, shortening an episode,
    or fabricating successful continuation.
    """
    for forbidden in ("formal_test_enabled", "reuse_npj_data", "reuse_npj_checkpoints"):
        if cfg.get(forbidden, False) is not False:
            raise ValueError(f"Forbidden S2b training option: {forbidden}")
    episodes, horizon = int(cfg["train_episodes"]), int(cfg["train_ticks"])
    seed = int(cfg["training_data_seed"])
    warmup = int(cfg.get("warmup_ticks", 24))
    excitation_fraction = float(cfg.get("training_excitation_fraction", 0.0))
    if episodes < 1 or horizon < 2 or seed < 0 or not 0 <= warmup < horizon:
        raise ValueError("Invalid S2b training budget, seed or warm-up")
    if not math.isfinite(excitation_fraction) or not 0 <= excitation_fraction <= 0.01:
        raise ValueError("Command excitation must be ≤1% of each actuator limit")
    info = metadata(task)
    streams = np.random.SeedSequence([seed, TASKS.index(task), _STREAM_TAG]).spawn(episodes)
    raw = np.empty((episodes, horizon, info["input_dim"]), dtype=np.float32)
    estimates = np.empty((episodes, horizon, info["output_dim"]), dtype=np.float32)
    targets = np.empty_like(estimates)
    physical_command = np.empty((episodes, horizon, info["action_dim"]), dtype=np.float64)
    baseline_command = np.empty_like(physical_command)
    tracking = np.empty((episodes, horizon), dtype=np.float64)
    episode_records = []
    sim = _Simulator(task)
    try:
        for idx, stream in enumerate(streams):
            condition_stream, plant_stream, packet_stream, excitation_stream = stream.spawn(4)
            family, condition = _episode_condition(np.random.default_rng(condition_stream), idx)
            plant_seed = plant_stream.generate_state(4).tolist()
            packet_seed = packet_stream.generate_state(4).tolist()
            excitation_rng = np.random.default_rng(excitation_stream)
            sim.reset(plant_seed)
            observer = delayed_kf_factory(dict(info))
            sensor = PositionPackets(packet_seed, horizon, condition)
            shift = _shift_tick(condition, horizon)
            previous = np.zeros(info["action_dim"], dtype=np.float64)
            for tick in range(horizon):
                if tick == shift:
                    sim.set_dynamics(condition.mass_scale, condition.damping_scale)
                truth = sim.state()
                features = _feature(sensor, tick, truth, sim.dt, previous)
                estimate = observer(features)
                nominal = sim.command(estimate, tick)
                if excitation_fraction > 0 and tick >= warmup:
                    delta = excitation_rng.uniform(-1., 1., size=info["action_dim"])
                    applied = np.clip(nominal + delta * excitation_fraction * sim.limit,
                                      -sim.limit, sim.limit)
                else:
                    applied = nominal
                raw[idx, tick] = features
                estimates[idx, tick] = estimate
                targets[idx, tick] = truth - estimate
                baseline_command[idx, tick] = nominal
                physical_command[idx, tick] = applied
                sim.step(applied, tick + 1)
                next_state = sim.state()
                reason = sim.failure(next_state)
                tracking[idx, tick] = sim.tracking_error(next_state)
                if reason is not None or not np.isfinite(tracking[idx, tick]):
                    raise RuntimeError(
                        f"S2b training KF teacher failed: {task} episode={idx} tick={tick} "
                        f"reason={reason or 'nonfinite_tracking'}; no trajectories excluded"
                    )
                previous = applied
            episode_records.append({
                "index": idx,
                "condition_family": family,
                "condition_spec": asdict(condition),
                "dynamics_shift_tick": shift,
                "plant_seed_words": plant_seed,
                "packet_seed_words": packet_seed,
                "schedule_sha256": sensor.schedule_sha256,
                "completed_steps": horizon,
                "tracking_rmse": float(np.sqrt(np.mean(tracking[idx] ** 2))),
            })
    finally:
        sim.close()
    if not all(np.isfinite(v).all() for v in (raw, estimates, targets)):
        raise RuntimeError("S2b dataset contains nonfinite inputs or labels")
    command = slice(*info["command_slice"])
    if not np.array_equal(raw[:, 0, command], np.zeros((episodes, info["action_dim"]))) \
            or not np.array_equal(raw[:, 1:, command], physical_command[:, :-1].astype(np.float32)):
        raise RuntimeError("S2b prior command is not the previous actually applied action")
    kf_rms = float(np.sqrt(np.mean(baseline_command ** 2)))
    if not math.isfinite(kf_rms) or kf_rms <= 0:
        raise RuntimeError("Degenerate KF control reference for engagement scale")
    arrays = {"raw": raw, "kf": estimates, "target": targets}
    hashes = {key: hashlib.sha256(value.tobytes(order="C")).hexdigest()
              for key, value in arrays.items()}
    receipt = {
        "schema_version": 1,
        "scope": "NC only; development training; no held-out evaluation",
        "task": task,
        "metadata": info,
        "training_data_seed": seed,
        "seed_namespace": _STREAM_TAG,
        "training_episodes": episodes,
        "training_ticks": horizon,
        "teacher_failures": 0,
        "controller": "frozen task controller driven by delayed nominal local KF",
        "kf_spec": dict(DELAYED_KF_SPEC),
        "target": "true physical plant state minus causal delayed-KF estimate",
        "training_excitation_fraction": excitation_fraction,
        "training_excitation_start_tick": warmup,
        "training_kf_command_rms": kf_rms,
        "training_only_kf_command_rms": kf_rms,
        "training_kf_command_rms_definition": "sqrt(mean of squared KF-only command across episodes, ticks, and action components)",
        "training_actual_command_rms": float(np.sqrt(np.mean(physical_command ** 2))),
        "training_tracking_rmse": float(np.sqrt(np.mean(tracking ** 2))),
        "worst_episode_tracking_rmse": max(row["tracking_rmse"] for row in episode_records),
        "array_shapes": {key: list(v.shape) for key, v in arrays.items()},
        "array_sha256": hashes,
        "training_array_sha256": hashlib.sha256(b"".join(v.tobytes(order="C") for v in arrays.values())).hexdigest(),
        "episodes": episode_records,
    }
    return raw, estimates, targets, receipt


def _evaluate_pair(task, cfg, residual_factory, condition, seed, training_only_kf_command_rms,
                   *, trace=False):
    """Development-only residual-in-loop; no true state enters either observer."""
    info = metadata(task)
    name = condition if isinstance(condition, str) else "custom"
    condition = CONDITIONS[condition] if isinstance(condition, str) else condition
    if not isinstance(condition, Condition):
        raise TypeError("Expected named condition or Condition")
    horizon, warmup = int(cfg["validation_ticks"]), int(cfg.get("warmup_ticks", 24))
    max_age = float(cfg.get("max_observation_age_seconds", 0.65))
    kf_command_rms = float(training_only_kf_command_rms)
    if horizon < 2 or not 0 <= warmup < horizon or not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("Invalid rollout horizon, warm-up or age bound")
    if not math.isfinite(kf_command_rms) or kf_command_rms <= 0:
        raise ValueError("A positive training-only KF command RMS is required")
    threshold = 0.01 * kf_command_rms
    residual_fn = None if residual_factory is None else residual_factory(dict(info))
    if residual_factory is not None and not callable(residual_fn):
        raise TypeError("residual_factory must return a callable")
    observer = delayed_kf_factory(dict(info))
    plant_seed, sensor_seed = _episode_stream(int(seed))
    packets = PositionPackets(sensor_seed, horizon, condition)
    sim = _Simulator(task)
    penalty = _PENALTY[task]
    errors, state_errors, commands, latencies = [], [], [], []
    changed, eligible, fallback, applied_ticks, saturations = 0, 0, 0, 0, 0
    reason = None
    if trace:
        trace_rows = {"kf": [], "applied_command": [], "post_state": [], "raw": []}
    try:
        sim.reset(plant_seed)
        initial_state = sim.state().tolist()
        prior = np.zeros(info["action_dim"])
        shift = _shift_tick(condition, horizon)
        for tick in range(horizon):
            if tick == shift:
                sim.set_dynamics(condition.mass_scale, condition.damping_scale)
            truth = sim.state()
            raw = _feature(packets, tick, truth, sim.dt, prior)
            start = time.perf_counter_ns()
            kf = observer(raw)
            estimate = kf
            present = bool(np.all(raw[slice(*info["present_slice"])] > 0.5))
            # All executed post-startup steps count, even missing/stale fallback.
            is_eligible = tick >= warmup
            if residual_fn is not None:
                # Advance recurrent state at all ticks, including fallback/start-up.
                # Residual bounds belong to the registered model; here only
                # the fixed controller's physical actuator clipping is applied.
                delta = np.asarray(residual_fn(raw.copy(), kf.copy()), dtype=np.float64)
                if delta.shape != (info["output_dim"],):
                    raise ValueError(f"Residual shape mismatch: {delta.shape}")
                if not np.all(np.isfinite(delta)):
                    reason = "nonfinite_residual"
                    break
                if is_eligible and present and np.max(raw[slice(*info["age_slice"])]) <= max_age:
                    estimate = kf + delta
                    applied_ticks += 1
                else:
                    fallback += 1
            latencies.append((time.perf_counter_ns() - start) * 1e-6)
            if not np.all(np.isfinite(estimate)):
                reason = "nonfinite_estimate"
                break
            state_errors.append((estimate - truth) ** 2)
            baseline_action = sim.command(kf, tick)
            prior = sim.command(estimate, tick)
            if is_eligible:
                eligible += 1
                changed += int(np.sqrt(np.mean((prior - baseline_action) ** 2)) > threshold)
            saturations += int(np.any(np.abs(prior) >= sim.limit))
            commands.append(prior.copy())
            sim.step(prior, tick + 1)
            next_state = sim.state()
            if trace:
                trace_rows["kf"].append(kf.copy())
                trace_rows["applied_command"].append(prior.copy())
                trace_rows["post_state"].append(next_state.copy())
                trace_rows["raw"].append(raw.copy())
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
        row = {
            "task": task, "condition": name, "condition_spec": asdict(condition), "seed": int(seed),
            "initial_state": initial_state, "horizon": horizon, "completed_steps": completed_steps,
            "failed": reason is not None, "failure_reason": reason,
            "tracking_rmse": float(np.sqrt(np.mean(np.square(scored)))),
            "tracking_mean_abs": float(np.mean(scored)),
            "tracking_units": info["tracking_units"], "tracking_penalty": penalty,
            "state_rmse": (np.sqrt(np.mean(state_errors, axis=0)).tolist() if state_errors else None),
            "state_rmse_steps": len(state_errors),
            "mean_squared_command": (float(np.mean(np.square(commands))) if commands else None),
            "saturation_fraction": saturations / completed_steps if completed_steps else None,
            "predictor_latency_ms_p95": float(np.quantile(latencies, 0.95)) if latencies else None,
            "schedule_sha256": packets.schedule_sha256, "dynamics_shift_tick": shift,
            "oracle_full_state": False, "development_only": True,
            "changed_ticks": changed, "eligible_ticks": eligible, "fallback_ticks": fallback,
            "residual_applied_ticks": applied_ticks,
            "engagement_fraction": changed / eligible if eligible else None,
            "engagement_threshold_command_rms": threshold,
            "eligible_ticks_definition": "all executed post-startup ticks including missing/stale fallback",
            "max_observation_age_seconds": max_age,
            "warmup_ticks": warmup,
        }
        if trace:
            return row, {key: np.asarray(values) for key, values in trace_rows.items()}
        return row
    finally:
        sim.close()


def evaluate_pair(task, cfg, residual_factory, condition, seed, training_only_kf_command_rms):
    """Run one actual closed loop and count same-tick command engagement."""
    return _evaluate_pair(task, cfg, residual_factory, condition, seed, training_only_kf_command_rms)


def check_zero_equivalence(task, cfg, seed):
    """Forced-zero residual must reproduce both KF traces and legacy aggregates."""
    keys = ("task", "condition", "condition_spec", "seed", "initial_state", "horizon",
            "completed_steps", "failed", "failure_reason", "tracking_rmse", "tracking_mean_abs",
            "tracking_units", "tracking_penalty", "state_rmse", "state_rmse_steps",
            "mean_squared_command", "saturation_fraction", "schedule_sha256", "dynamics_shift_tick")
    conditions = {}
    for condition in ("nominal", "delay", "combined"):
        standalone, ref = _evaluate_pair(task, cfg, None, condition, seed, 1., trace=True)
        forced, candidate = _evaluate_pair(
            task, cfg, lambda info: lambda _raw, _kf: np.zeros(info["output_dim"]),
            condition, seed, 1., trace=True,
        )
        old = evaluate(task, cfg, delayed_kf_factory, condition, seed)
        trace_equal = {name: bool(np.array_equal(ref[name], candidate[name])) for name in ref}
        equal_aggregates = all(standalone[k] == forced[k] == old[k] for k in keys)
        conditions[condition] = {
            "trace_equal": trace_equal,
            "aggregates_match_existing_kf_evaluate": equal_aggregates,
            "schedule_sha256": standalone["schedule_sha256"],
            "zero_changed_ticks": forced["changed_ticks"],
            "passed": all(trace_equal.values()) and equal_aggregates and forced["changed_ticks"] == 0,
        }
    return {"task": task, "seed": int(seed), "by_condition": conditions,
            "passed": all(item["passed"] for item in conditions.values())}
