"""Frozen-checkpoint Reacher development stress probe, never a formal test.

The four cells vary only their named post-shift stressor (or none). All
methods receive the same exogenous scenario tapes but control independent
simulated trajectories. KF tuning and learned weights remain unchanged.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import sys


TRAIN = Path(os.environ.get("LNN_OPERATOR_RUN", "operator_run_required"))
SNAP = TRAIN / "public_training_snapshot"
PRIOR_VALIDATION = TRAIN.parent.parent / "validation_20261112" / "operator_validation_plan.json"
EXECUTION = "e9370ba578bde7849846824ddabdd126bf07cdec53a74dd924d7259a0155bab5"
TRAIN_SUMMARY = "ead720aac7af47c07f5e7192d6b3a8d32c7606251b20c6b33610415facb60e8c"
INVENTORY = "3511db4db149c0df7ac22e02342ff47b5f0e1a7e072dec0c4cc8f9b0bb7dd362"
PRIOR_PLAN = "8789ae0a9ce60a91a2078330469cf7eae5c7fd8c78492065114cfd06c0ecb5ac"
MANIFEST = "control/s3_20261110/execution_manifest.json"
REGISTRY = "control/s3_20261110/registry.json"
DRAFT = "configs/s3_execution_draft_20261111.json"
TASK = "reacher"
ARMS = ("learned_static", "state_age")
CLASSICAL = "fixed_kf"
CELLS = ("nominal", "q_up", "r_up", "ab_switch")
DELAYS = (0, 2, 4)
SCENARIOS = tuple(range(8_160_001, 8_160_017))
OPTIMIZERS = tuple(range(4_020_001, 4_020_006))
LOCAL_OPTIMIZERS = tuple(range(8_110_001, 8_110_006))
HORIZON, SHIFT, TORQUE_SD, NOISE_SD, NOISE_MULTIPLIER = 150, 60, .50, .001, 3.
MASS_SCALE, DAMPING_SCALE = 1.30, 1.35
REACHER_TOTAL = len(CELLS) * len(DELAYS) * len(SCENARIOS) * (1 + len(ARMS) * len(OPTIMIZERS))
NAMES = ("nc_robots", "nc_stage2_classical", "nc_s3_models", "nc_s2b_models", "nc_stage2_models")
FLAGS = {"operator_authorized": True, "formal_training_authorized": False, "formal_checkpoint_registration": False,
         "formal_test_authorized": False, "heldout_seed_material_accessed": False, "gpu_enabled": False,
         "automatic_submission_enabled": False}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(path, expected=None):
    check(path.resolve() == path and path.is_file(), f"Missing or redirected source: {path.name}")
    data = path.read_bytes()
    check(expected is None or sha(data) == expected, f"Source digest changed: {path.name}")
    return data


def setup_plan():
    """Parameters available to the parent freeze without loading simulation libraries."""
    return {"scope": "fixed-checkpoint operator-only Reacher development probe", "task": TASK,
            "cases": list(SCENARIOS), "optimizer_seeds": list(LOCAL_OPTIMIZERS), "checkpoint_optimizer_seeds": list(OPTIMIZERS),
            "arms": [CLASSICAL, *ARMS],
            "cells": list(CELLS), "exact_delivery_delays_ticks": list(DELAYS), "acquisition_every_tick": True,
            "horizon_ticks": HORIZON, "shift_tick": SHIFT, "observed_position_sd_rad": NOISE_SD,
            "q_like_post_shift_iid_external_joint_torque_sd_Nm": TORQUE_SD,
            "r_like_post_shift_acquisition_noise_sd_multiplier": NOISE_MULTIPLIER,
            "ab_like_post_shift_effective_mass_inertia_multiplier": MASS_SCALE,
            "ab_like_post_shift_damping_multiplier": DAMPING_SCALE,
            "source_execution_manifest_sha256": EXECUTION, "operator_training_summary_sha256": TRAIN_SUMMARY,
            "operator_checkpoint_inventory_sha256": INVENTORY, "prior_development_plan_sha256": PRIOR_PLAN,
            "scheduled_rollouts": REACHER_TOTAL, "heldout_seed_material_accessed": False,
            "formal_test_authorized": False, "new_training": False,
            "scope_note": "Shift mechanisms are analogues in Reacher, not direct changes to observer Q/R matrices or independent A/B identification."}


def preflight():
    summary = json.loads(raw(TRAIN / "operator_training_summary.json", TRAIN_SUMMARY))
    inventory = json.loads(raw(TRAIN / "operator_training_checkpoints.json", INVENTORY))
    earlier = json.loads(raw(PRIOR_VALIDATION, PRIOR_PLAN))
    manifest = json.loads(raw(SNAP / MANIFEST, EXECUTION))
    prior_cases = {n for case_list in earlier["case_seeds_by_task"].values() for n in case_list}
    check(not set(SCENARIOS) & prior_cases and len(set(SCENARIOS)) == 16, "New Reacher case bank overlaps past development cases")
    nonce = summary["run_nonce"]
    for data, kind in ((summary, "nc_operator_only_train_completion"), (inventory, "nc_operator_only_checkpoint_inventory")):
        check(data.get("kind") == kind and data.get("run_nonce") == nonce and data.get("source_execution_manifest_sha256") == EXECUTION
              and all(data.get(k) is v for k, v in FLAGS.items()), "Source is not the frozen operator training run")
    check(summary.get("status") == "completed" and summary.get("completed_training_jobs") == 728
          and summary.get("operator_checkpoint_inventory_sha256") == INVENTORY, "Incomplete source training")
    expected = manifest["files"]
    cfg, registry = (json.loads(raw(SNAP / rel, expected[rel])) for rel in (DRAFT, REGISTRY))
    check(cfg.get("validation_ticks") == HORIZON and cfg.get("optimizer_steps") == 640 and cfg.get("device") == "cpu",
          "Incompatible frozen Reacher model configuration")
    check(registry["training_jobs"] == manifest["training_jobs"] and
          tuple(registry["design_lanes"][TASK]["efficacy_optimizer_seeds"][:5]) == OPTIMIZERS, "Optimizer registry drift")
    for name in NAMES:
        rel = f"scripts/{name}.py"
        raw(SNAP / rel, expected[rel])
    items = {r["job_id"]: r for r in inventory["checkpoints"]}
    jobs = {r["job_id"]: r for r in manifest["training_jobs"]}
    check(len(inventory["checkpoints"]) == len(items) == len(jobs) == 728 and items.keys() == jobs.keys(), "Operator registry coverage mismatch")
    receipt = json.loads(raw(TRAIN / "operator_train_reacher_receipt.json"))
    rms, archive = receipt["training_only_kf_command_rms"], receipt["dataset_sha256"]
    check(receipt.get("kind") == "nc_operator_training_data_receipt" and receipt.get("task") == TASK and receipt.get("operator_authorized") is True
          and math.isfinite(rms) and rms > 0, "Bad source training-only scale receipt")
    raw(TRAIN / "operator_train_reacher.npz", archive)
    env_rel = "control/s3_20261110/public/training_environment.json"
    env = json.loads(raw(SNAP / env_rel, expected[env_rel]))["scientific_runtime"]
    check(all(importlib.metadata.version(name) == version for name, version in env["packages"].items()), "Scientific package version drift")
    selected = {}
    for seed in OPTIMIZERS:
        for arm in ARMS:
            ident = f"reacher__{arm}__seed{seed}"
            job, item = jobs[ident], items[ident]
            rel = f"operator_checkpoints/{ident}.operator.pt"
            check(item["file"] == rel and (job["task"], job["model"], job["optimizer_seed"]) == (TASK, arm, seed), "Selected checkpoint identity mismatch")
            selected[(arm, seed)] = (ident, item["sha256"], raw(TRAIN / rel, item["sha256"]))
    return cfg, nonce, rms, archive, selected


def models_load(cfg, nonce, rms, archive, selected):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SNAP / "scripts"))
    try:
        modules = {name: importlib.import_module(name) for name in NAMES}
        for name, module in modules.items():
            check(Path(module.__file__).resolve() == SNAP / "scripts" / f"{name}.py", "Imported from an unverified simulator snapshot")
    finally:
        sys.path.remove(str(SNAP / "scripts"))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = modules["nc_s3_models"]
    task_cfg = {**cfg, "external_hidden_sizes": cfg["external_hidden_sizes_by_task"][TASK]}
    factories = {}
    for (arm, seed), (job, digest, body) in selected.items():
        ck = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
        check(isinstance(ck, dict) and ck.get("kind") == "nc_operator_only_checkpoint" and ck.get("job_id") == job and
              ck.get("task") == TASK and ck.get("model") == arm and ck.get("optimizer_seed") == seed and ck.get("step") == 640 and
              ck.get("source_execution_manifest_sha256") == EXECUTION and ck.get("operator_run_nonce") == nonce and
              ck.get("training_dataset_sha256") == archive and ck.get("training_only_kf_command_rms") == rms and
              all(ck.get(key) is val for key, val in FLAGS.items()), "Selected checkpoint content or origin mismatch")
        model = models.make_model(arm, TASK, task_cfg, ck["norm"])
        model.load_state_dict(ck["state_dict"], strict=True)
        check(all(not v.is_floating_point() or bool(torch.isfinite(v).all()) for v in model.state_dict().values()), "Nonfinite weights")
        model.eval()
        factories[(arm, seed)] = (models.factory(model), digest)
    return np, modules["nc_robots"], modules["nc_stage2_classical"], factories


def exogenous(np, robots, seed, delay, cell):
    plant_seed, sensor_seed = robots._episode_stream(seed)
    condition = robots.Condition(delay_min=delay, delay_max=delay, noise_sd=NOISE_SD)
    sensor = robots.PositionPackets(sensor_seed, HORIZON, condition)
    if cell == "r_up":
        sensor.acquisition = [{tick: (arr, value * (NOISE_MULTIPLIER if tick >= SHIFT else 1.))
                               for tick, (arr, value) in chan.items()} for chan in sensor.acquisition]
    sensor.schedule_sha256 = sha(repr(sensor.acquisition).encode("ascii"))
    tape = np.zeros((HORIZON, 2), dtype=np.float64)
    if cell == "q_up":
        rng = np.random.default_rng(np.random.SeedSequence([seed, 11721293]))
        tape[SHIFT:] = rng.normal(0., TORQUE_SD, size=(HORIZON-SHIFT, 2))
    return plant_seed, sensor, tape, sha(tape.astype("<f8", copy=False).tobytes())


def rollout(np, robots, classical, sim, cfg, factory, *, seed, delay, cell, rms):
    plant_seed, sensor, torque, torque_hash = exogenous(np, robots, seed, delay, cell)
    info = robots.metadata(TASK)
    observer = classical.factory(dict(info))
    residual = factory(dict(info)) if factory else None
    sim.reset(plant_seed)
    start = sim.state().tolist()
    prior = np.zeros(info["action_dim"])
    penalty = robots._PENALTY[TASK]
    residual_active = fallback = saturation = 0
    errors, executed, fault = [], 0, None
    for tick in range(HORIZON):
        if tick == SHIFT and cell == "ab_switch":
            sim.set_dynamics(MASS_SCALE, DAMPING_SCALE)
        supplied = robots._feature(sensor, tick, sim.state(), sim.dt, prior)
        estimate = kf = observer(supplied)
        if residual is not None:
            delta = np.asarray(residual(supplied.copy(), kf.copy()), dtype=np.float64)
            if delta.shape != (4,) or not np.isfinite(delta).all():
                fault = "nonfinite_or_mismatched_residual"
                break
            if (tick >= cfg["warmup_ticks"] and np.all(supplied[slice(*info["present_slice"])] > .5)
                    and np.max(supplied[slice(*info["age_slice"])]) <= cfg["max_observation_age_seconds"]):
                estimate = kf + delta
                residual_active += 1
            else:
                fallback += 1
        if not np.isfinite(estimate).all():
            fault = "nonfinite_estimate"
            break
        prior = sim.command(estimate, tick)
        saturation += int(np.any(np.abs(prior) >= sim.limit))
        # The actuator input and observer-visible prior are unchanged; this
        # independent disturbance acts on the generalized coordinates only.
        sim.data.qfrc_applied[:] = 0.
        sim.data.qfrc_applied[:2] = torque[tick]
        sim.step(prior, tick + 1)
        executed += 1
        fault = sim.failure(sim.state())
        err = sim.tracking_error(sim.state())
        if not math.isfinite(err):
            fault = fault or "nonfinite_tracking"
        if fault:
            errors.append(max(penalty, err) if math.isfinite(err) else penalty)
            break
        errors.append(float(err))
    scores = np.asarray(errors + [max(penalty, errors[-1] if errors else penalty)] * (HORIZON-len(errors)))
    return {"case_seed": seed, "delay_ticks": delay, "cell": cell, "initial_state": start,
            "sensor_tape_sha256": sensor.schedule_sha256, "external_torque_tape_sha256": torque_hash,
            "completed_steps": executed, "failed": fault is not None, "failure_reason": fault,
            "fixed_horizon_rmse_m": float(np.sqrt(np.mean(scores ** 2))), "fallback_ticks": fallback,
            "post_shift_rmse_m": float(np.sqrt(np.mean(scores[SHIFT:] ** 2))),
            "residual_applied_ticks": residual_active, "saturation_ticks": saturation,
            "post_shift_external_torque_rms_Nm": float(np.sqrt(np.mean(torque[SHIFT:] ** 2))),
            "training_only_kf_command_rms": rms}


def evaluate(case_seeds, optimizer_seeds, *, conditions):
    """Yield one frozen-model rollout per registered cell, case and identity.

    conditions is a sequence of (regime, delay) pairs or equivalent dictionaries.
    Fixed KF is evaluated once per case/condition, with optimizer_seed null.
    """
    case_seeds, optimizer_seeds = tuple(case_seeds), tuple(optimizer_seeds)
    check(case_seeds == SCENARIOS and optimizer_seeds == LOCAL_OPTIMIZERS, "Reacher case/optimizer IDs differ from prespecified bank")
    scheduled = tuple((x["regime"], x.get("delay", x.get("delay_ticks"))) if isinstance(x, dict) else tuple(x) for x in conditions)
    check(len(scheduled) == len(set(scheduled)) and set(scheduled) == {(c, d) for c in CELLS for d in DELAYS},
          "Reacher condition list must be the full registered four regimes × three delays")
    cfg, nonce, rms, archive, selected = preflight()
    np, robots, classical, factories = models_load(cfg, nonce, rms, archive, selected)
    paired = {}
    local_id = dict(zip(OPTIMIZERS, LOCAL_OPTIMIZERS))
    sim = robots._Simulator(TASK)
    try:
        for cell, delay in scheduled:
            for seed in case_seeds:
                for (arm, opt), (factory, digest) in [((CLASSICAL, None), (None, None)), *factories.items()]:
                    row = rollout(np, robots, classical, sim, cfg, factory, seed=seed, delay=delay, cell=cell, rms=rms)
                    row.update(regime=cell, delay=delay, arm=arm, optimizer_seed=local_id.get(opt), checkpoint_optimizer_seed=opt,
                               checkpoint_sha256=digest, tracking_rmse=row["post_shift_rmse_m"], source_training_run_nonce=nonce,
                               training_archive_sha256=archive, source_execution_manifest_sha256=EXECUTION)
                    identity = (row["sensor_tape_sha256"], row["external_torque_tape_sha256"], row["initial_state"])
                    check(paired.setdefault((cell, delay, seed), identity) == identity, "Reacher pairing/tape provenance mismatch")
                    yield row
    finally:
        sim.close()


def run_reacher(on_progress=None):
    """Convenience wrapper returning source-bound records and descriptive summaries."""
    output = []
    for row in evaluate(SCENARIOS, LOCAL_OPTIMIZERS, conditions=[(c, d) for c in CELLS for d in DELAYS]):
        output.append(row)
        if on_progress and (len(output) % 12 == 0 or len(output) == REACHER_TOTAL):
            on_progress(len(output), REACHER_TOTAL, {"cell": row["cell"], "delay_ticks": row["delay_ticks"], "arm": row["arm"]})
    check(len(output) == REACHER_TOTAL, "Reacher rollout coverage incomplete")
    stats = []
    for cell in CELLS:
        for delay in DELAYS:
            for arm in (CLASSICAL, *ARMS):
                rows = [r for r in output if (r["cell"], r["delay_ticks"], r["arm"]) == (cell, delay, arm)]
                stats.append({"cell": cell, "delay_ticks": delay, "arm": arm, "count": len(rows),
                              "failures": sum(r["failed"] for r in rows), "mean_rmse_m": float(np.mean([r["fixed_horizon_rmse_m"] for r in rows])),
                              "mean_post_shift_rmse_m": float(np.mean([r["post_shift_rmse_m"] for r in rows]))})
    return {"plan": setup_plan(), "operator_training_run_nonce": output[0]["source_training_run_nonce"], "selected_checkpoint_hashes_verified": len(ARMS)*len(OPTIMIZERS),
            "training_archive_sha256": output[0]["training_archive_sha256"], "paired_scenario_cells": len(CELLS)*len(DELAYS)*len(SCENARIOS), "rollout_counts": dict(Counter(r["arm"] for r in output)),
            "summary": stats, "rollouts": output}
