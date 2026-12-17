"""One-shot operator-only development validation; no formal/custody interfaces."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import traceback
import uuid

from start_operator_s3_training import (
    CONTROL, DRAFT, ENVIRONMENT, FLAGS, MANIFEST, OPERATOR_ROOT, PUBLIC_TRAIN_FILES,
    REGISTRY, WORK, hash_bytes, new_json, now, resource_check, runtime_identity, sha,
)

OUT = OPERATOR_ROOT / "validation_20261112"
TRAIN = OPERATOR_ROOT / WORK
SNAP = TRAIN / "public_training_snapshot"
TASKS = ("inverted_pendulum", "reacher")
ARMS = ("learned_static", "state_age")
MODES = ("identity_sham", "median_tau_clamp", "tau_permute")
CELLS = ("nominal", "primary_stress")
COUNTS = {"main": 3072, "classical": 128, "interventions": 4608}
WINDOWS = {"pre_shift": [40, 60], "early_post_shift": [60, 80], "late_post_shift": [120, 150]}
PUBLIC_ANCHOR = "e9370ba578bde7849846824ddabdd126bf07cdec53a74dd924d7259a0155bab5"
SUMMARY = "operator_training_summary.json"
INVENTORY = "operator_training_checkpoints.json"
PLAN_COPY = "operator_validation_plan.json"
METRICS = ("tracking_rmse", "tracking_mean_abs", "tracking_units", "horizon", "completed_steps",
           "failed", "failure_reason", "tracking_penalty", "dynamics_shift_tick", "state_rmse",
           "state_rmse_steps", "mean_squared_command", "saturation_fraction", "changed_ticks",
           "eligible_ticks", "fallback_ticks", "residual_applied_ticks", "engagement_fraction")
SCOPE = "operator-only new paired development validation; no formal held-out data or approval"


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def exact(path):
    resolved = path.resolve(strict=True)
    need(resolved == path.absolute() and resolved.is_file(), f"Unavailable or aliased input: {path.name}")
    return resolved


def blob(path, digest):
    need(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "Malformed SHA-256 anchor")
    raw = exact(path).read_bytes()
    need(hash_bytes(raw) == digest, f"SHA-256 mismatch: {path.name}")
    return raw


def read(path):
    return json.loads(exact(path).read_bytes())


def plan_read(path, anchor):
    allowed = {Path(__file__).resolve().parent / "operator_s3_validation_freeze_20261112.json", OUT / PLAN_COPY}
    need(path.absolute() in allowed, "Plan must be the dedicated public operator validation freeze")
    raw = blob(path.absolute(), anchor)
    plan = json.loads(raw)
    need(plan.get("schema_version") == 1 and plan.get("kind") == "nc_operator_s3_validation_freeze"
         and plan.get("operator_authorized") is True
         and plan.get("source_execution_manifest_sha256") == PUBLIC_ANCHOR,
         "Invalid operator-only validation freeze")
    for flag in ("formal_training_authorized", "formal_test_authorized", "heldout_seed_material_accessed",
                 "gpu_enabled", "automatic_submission_enabled"):
        need(plan.get(flag, False) is False, f"Forbidden validation scope: {flag}")
    need(plan["worker_source_sha256"] == sha(Path(__file__).resolve()), "Worker source not bound to freeze")
    analysis = Path(__file__).resolve().with_name("analyze_operator_s3_validation.py")
    blob(analysis, plan["analysis_source_sha256"])
    cases = plan["case_seeds_by_task"]
    need(set(cases) == set(TASKS) and all(len(cases[t]) == 32 for t in TASKS),
         "Require 32 new cases per task")
    seeds = [s for task in TASKS for s in cases[task]]
    need(len(set(seeds)) == 64 and all(type(s) is int and 6_000_000 <= s < 7_000_000 for s in seeds),
         "Operator case bank must use 64 distinct public validation seeds")
    return plan, raw


def cells_from_design(design):
    design = design["confirmatory_design"]
    grid = design["factorial_grid"]
    need(design["tasks"] == list(TASKS) and design["horizon_control_ticks_each_task"] == 150,
         "Task or horizon drift in anchored design")
    return {
        name: {"gap_min": cfg["acquisition_gap_ticks"][0], "gap_max": cfg["acquisition_gap_ticks"][1],
               "delay_min": cfg["delivery_delay_ticks"][0], "delay_max": cfg["delivery_delay_ticks"][1],
               "dropout": cfg["packet_drop_probability"],
               "noise_sd": cfg.get("noise_sd_native_position_units", grid["noise_sd_native_position_units"]),
               "mass_scale": cfg["mass_scale"], "damping_scale": cfg["damping_scale"],
               "shift_fraction": grid["dynamics_change_fraction"]}
        for name, cfg in (("nominal", design["nominal_reference"]), ("primary_stress", design["primary_stress_cell"]))
    }, design["failure_penalty_native_units"]


def preflight(plan):
    summary = json.loads(blob(TRAIN / SUMMARY, plan["operator_training_summary_sha256"]))
    inventory = json.loads(blob(TRAIN / INVENTORY, plan["operator_checkpoint_inventory_sha256"]))
    need(summary.get("operator_checkpoint_inventory_sha256") == plan["operator_checkpoint_inventory_sha256"]
         and summary.get("kind") == "nc_operator_only_train_completion"
         and summary.get("status") == "completed" and summary.get("completed_training_jobs") == 728
         and summary.get("optimizer_steps") == 465920
         and inventory.get("kind") == "nc_operator_only_checkpoint_inventory",
         "Operator training completion/inventory is not complete")
    nonce = summary["run_nonce"]
    uuid.UUID(nonce)
    provenance = read(TRAIN / "operator_training_provenance.json")
    claim = read(TRAIN / "operator_train_claim.json")
    for obj, kind in ((summary, "nc_operator_only_train_completion"),
                      (inventory, "nc_operator_only_checkpoint_inventory"),
                      (claim, "nc_s3_operator_only_train_claim"),
                      (provenance, "nc_operator_only_public_training_provenance")):
        need(obj.get("kind") == kind and obj.get("schema_version") == 1
             and obj.get("run_nonce") == nonce and obj.get("source_execution_manifest_sha256") == PUBLIC_ANCHOR
             and all(obj.get(k) is v for k, v in FLAGS.items()), f"Operator origin mismatch: {kind}")
    need(Path(provenance["public_training_snapshot"]) == SNAP, "Public snapshot path drift")
    manifest = json.loads(blob(SNAP / MANIFEST, PUBLIC_ANCHOR))
    public = {}
    for rel in PUBLIC_TRAIN_FILES:
        d = manifest["files"][rel.as_posix()]
        need(provenance["public_files_sha256"].get(rel.as_posix()) == d,
             f"Public snapshot provenance mismatch: {rel.as_posix()}")
        public[rel] = blob(SNAP / rel, d)
    env = json.loads(public[ENVIRONMENT])["scientific_runtime"]
    need(runtime_identity() == env == provenance["scientific_runtime"], "Scientific runtime drift")
    cfg, registry = json.loads(public[DRAFT]), json.loads(public[REGISTRY])
    need(registry["training_jobs"] == manifest["training_jobs"] and cfg["optimizer_steps"] == 640
         and cfg["validation_ticks"] == 150 and cfg["threads"] == 1 and cfg["device"] == "cpu",
         "Operator source budget differs from anchored registry")
    optimizers = {task: registry["design_lanes"][task]["efficacy_optimizer_seeds"] for task in TASKS}
    need(optimizers == plan["optimizer_seeds_by_task"] and all(len(v) == 12 for v in optimizers.values()),
         "Validation optimizer identities are not the 12 registered shared efficacy seeds")
    all_items = {item["job_id"]: item for item in inventory["checkpoints"]}
    all_jobs = {job["job_id"]: job for job in registry["training_jobs"]}
    need(len(inventory["checkpoints"]) == len(all_items) == len(all_jobs) == 728
         and set(all_items) == set(all_jobs), "Operator checkpoint inventory differs from training registry")
    selected = {}
    for task in TASKS:
        for seed in optimizers[task]:
            for arm in ARMS:
                identity = f"{task}__{arm}__seed{seed}"
                item, job = all_items[identity], all_jobs[identity]
                expected_path = f"operator_checkpoints/{identity}.operator.pt"
                need(item["file"] == expected_path and (job["task"], job["model"], job["optimizer_seed"]) == (task, arm, seed),
                     "Operator checkpoint path or optimizer identity mismatch")
                # Keep the verified bytes so deserialization never opens a later version.
                selected[task, seed, arm] = (identity, item["sha256"], blob(TRAIN / expected_path, item["sha256"]))
    scale_and_data = {}
    for task in TASKS:
        receipt = read(TRAIN / f"operator_train_{task}_receipt.json")
        scale, digest = receipt["training_only_kf_command_rms"], receipt["dataset_sha256"]
        need(receipt.get("kind") == "nc_operator_training_data_receipt" and receipt.get("task") == task
             and receipt.get("operator_authorized") is True and type(scale) in (int, float)
             and math.isfinite(scale) and scale > 0
             and sha(exact(TRAIN / f"operator_train_{task}.npz")) == digest,
             "Training-only scale/archive identity mismatch")
        scale_and_data[task] = (scale, digest)
    cells, penalties = cells_from_design(json.loads(public[Path("configs/stage3_20261110.json")]))
    return cfg, cells, penalties, selected, scale_and_data, nonce


def scientific_imports():
    sys.path.insert(0, str(SNAP / "scripts"))
    import numpy as np
    import torch
    import nc_robots as robots
    import nc_s2b_data as data
    import nc_s3_models as models
    for module in (robots, data, models):
        need(Path(module.__file__).resolve() == SNAP / "scripts" / f"{module.__name__}.py",
             "Import not from the verified operator training snapshot")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return np, torch, robots, data, models


def checkpoint_factories(torch, models, cfg, task, seed, arm, verified, scales, training_nonce):
    identity, digest, body = verified
    ck = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
    rms, archive = scales[task]
    need(isinstance(ck, dict) and ck.get("kind") == "nc_operator_only_checkpoint"
         and ck.get("schema_version") == 1 and ck.get("job_id") == identity
         and ck.get("task") == task and ck.get("model") == arm and ck.get("optimizer_seed") == seed
         and ck.get("step") == 640 and ck.get("operator_run_nonce") == training_nonce
         and ck.get("source_execution_manifest_sha256") == PUBLIC_ANCHOR
         and ck.get("training_dataset_sha256") == archive and ck.get("training_only_kf_command_rms") == rms
         and all(ck.get(k) is v for k, v in FLAGS.items()), "Checkpoint scientific or operator identity mismatch")
    tc = {**cfg, "external_hidden_sizes": cfg["external_hidden_sizes_by_task"][task]}
    model = models.make_model(arm, task, tc, ck["norm"])
    model.load_state_dict(ck["state_dict"], strict=True)
    need(all(not value.is_floating_point() or bool(torch.isfinite(value).all())
             for value in model.state_dict().values()), "Nonfinite operator checkpoint")
    result = {"normal": models.factory(model)}
    if arm == "state_age":
        payload = ck["tau_prescription"]
        need(isinstance(payload, dict) and len(payload["permuted_tau_tape"]) == 150,
             "Missing exact training-only tau tape")
        result.update(identity_sham=models.factory(model, "identity_sham"),
                      median_tau_clamp=models.factory(model, "median_tau_clamp", payload["median_tau"]),
                      tau_permute=models.factory(model, "tau_permute", payload["permuted_tau_tape"]))
    return result, identity, digest


def reference_bank(np, robots, task, seeds, horizon):
    sim = robots._Simulator(task)
    try:
        if task == "inverted_pendulum":
            return {seed: (None, float(sim.trim[1])) for seed in seeds}
        bank = {}
        for seed in seeds:
            sim.reset(robots._episode_stream(seed)[0])
            q = np.stack([sim.reference(k + 1)[0] for k in range(horizon)])
            bank[seed] = (np.asarray(sim.lengths).copy(), q)
        return bank
    finally:
        sim.close()


def temporal_metrics(np, task, row, trace, reference):
    """Reconstruct native tracking from the frozen evaluator's true post-step trace.

    These are diagnostic outputs only, never observer features. Enforce agreement
    with the original fixed-horizon endpoint before emitting secondary windows.
    """
    count, horizon = row["completed_steps"], row["horizon"]
    state = trace["post_state"].reshape((-1, 4))
    need(len(state) == count, "Post-state trace length differs from the actual step count")
    lengths, qref = reference
    with np.errstate(invalid="ignore", over="ignore"):
        if task == "inverted_pendulum":
            error = np.abs(state[:, 1] - qref)
        else:
            def xy(q):
                phase = np.cumsum(q[:, :2], axis=1)
                return np.column_stack((np.cos(phase) @ lengths, np.sin(phase) @ lengths))
            error = np.linalg.norm(xy(state) - xy(qref[:count]), axis=1)
    penalty = row["tracking_penalty"]
    scores = error.tolist()
    if row["failed"] and count and row["failure_reason"] not in ("nonfinite_residual", "nonfinite_estimate"):
        scores[-1] = max(penalty, scores[-1]) if math.isfinite(scores[-1]) else penalty
    pad = max(penalty, scores[-1] if scores else penalty)
    scores = np.asarray(scores + [pad] * (horizon - count), dtype=np.float64)
    need(np.all(np.isfinite(scores)) and
         math.isclose(float(np.sqrt(np.mean(scores ** 2))), row["tracking_rmse"], abs_tol=2e-11, rel_tol=1e-9)
         and math.isclose(float(np.mean(scores)), row["tracking_mean_abs"], abs_tol=2e-11, rel_tol=1e-9),
         "Reconstructed tracking trace does not reproduce the original endpoint")
    values = {name + "_rmse": float(np.sqrt(np.mean(scores[lo:hi] ** 2)))
              for name, (lo, hi) in WINDOWS.items()}
    stress = row["dynamics_shift_tick"] is not None
    threshold = 1.2 * values["pre_shift_rmse"] if stress else None
    recovery = None
    if stress and not row["failed"]:
        run = 0
        for i, value in enumerate(error[60:count], start=1):
            run = run + 1 if value <= threshold else 0
            if run == 10:
                recovery = i
                break
    return {**values, "analysis_windows": WINDOWS, "recovery_ticks": recovery,
            "recovery_censored": recovery is None if stress else None, "recovery_threshold": threshold}


class Progress:
    def __init__(self, out, state):
        with (out / "validation_progress.sqlite3").open("xb"):
            pass
        self.db = sqlite3.connect(out / "validation_progress.sqlite3", timeout=10)
        self.state = state
        need(self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal", "SQLite WAL unavailable")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, payload_json TEXT NOT NULL)")
        self.db.commit()

    def publish(self, **values):
        self.state.update(values, updated_at=now())
        with self.db:
            self.db.execute("INSERT INTO events(created_at,payload_json) VALUES (?,?)",
                            (self.state["updated_at"], json.dumps(self.state, allow_nan=False, ensure_ascii=False)))


def evaluate_plan(out, plan, prechecked, progress):
    cfg, specs, penalties, selected, scales, training_nonce = prechecked
    np, torch, robots, data, models = scientific_imports()
    cells = {key: robots.Condition(**value) for key, value in specs.items()}
    counts, seen, initials, schedules = dict.fromkeys(COUNTS, 0), set(), {}, {}
    start = last = time.perf_counter()

    def run_one(task, seed, case, cell, predict, rms, references):
        row, trace = data._evaluate_pair(task, cfg, predict, cells[cell], seed, rms, trace=True)
        need(row["task"] == task and row["seed"] == seed and row["condition_spec"] == specs[cell]
             and row["horizon"] == 150 and row["tracking_penalty"] == penalties[task]
             and row["oracle_full_state"] is False and row["development_only"] is True
             and row["dynamics_shift_tick"] == (60 if cell == "primary_stress" else None)
             and type(row["failed"]) is bool and type(row["completed_steps"]) is int
             and 0 <= row["completed_steps"] <= 150
             and (row["failed"] or row["completed_steps"] == 150), "Invalid rollout identity/endpoint")
        need(initials.setdefault((task, case), row["initial_state"]) == row["initial_state"],
             "Pair initial state mismatch")
        schedule = row["schedule_sha256"]
        need(re.fullmatch("[0-9a-f]{64}", schedule) and schedules.setdefault((task, case, cell), schedule) == schedule,
             "Pair exogenous schedule mismatch")
        diagnostics = temporal_metrics(np, task, row, trace, references[seed])
        return {"task": task, "cell_id": cell, "condition": cell, "case_id": case, "scenario_id": case,
                "scenario_seed": seed, "schedule_sha256": schedule, "initial_state": row["initial_state"],
                "condition_spec": row["condition_spec"], **{k: row[k] for k in METRICS}, **diagnostics}

    with ExitStack() as stack:
        streams = {lane: stack.enter_context((out / f"{lane}.jsonl").open("x", encoding="utf-8", newline="\n"))
                   for lane in COUNTS}

        def emit(lane, row):
            nonlocal last
            key = (lane, row["task"], row["optimizer_seed"], row["model"], row["case_id"],
                   row["cell_id"], row.get("intervention"))
            need(key not in seen and counts[lane] < COUNTS[lane], "Duplicate or excess validation outcome")
            seen.add(key)
            streams[lane].write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            counts[lane] += 1
            current = time.perf_counter()
            if current - last >= 5:
                for stream in streams.values():
                    stream.flush()
                elapsed = current - start
                done = sum(counts.values())
                remaining = elapsed / done * (sum(COUNTS.values()) - done)
                progress.publish(phase="evaluation", rollouts_completed=dict(counts),
                                 eta_remaining_seconds_range=[.65 * remaining, 1.8 * remaining],
                                 eta_basis="elapsed single-thread operator validation rollouts")
                last = current

        for task in TASKS:
            cases = list(enumerate(plan["case_seeds_by_task"][task], 1))
            references = reference_bank(np, robots, task, [s for _, s in cases], 150)
            rms, _ = scales[task]
            progress.publish(phase="evaluation", current_task=task, current_model="delayed_nominal_local_kf", optimizer_seed=None)
            for cell in CELLS:
                progress.publish(current_condition=cell, rollouts_completed=dict(counts))
                for ix, case_seed in cases:
                    row = run_one(task, case_seed, f"{task}:{ix:02d}", cell, None, rms, references)
                    emit("classical", {**row, "model": "delayed_nominal_local_kf", "optimizer_seed": None, "checkpoint_sha256": None})
            for opt in plan["optimizer_seeds_by_task"][task]:
                for arm in ARMS:
                    factories, job_id, digest = checkpoint_factories(
                        torch, models, cfg, task, opt, arm, selected[task, opt, arm], scales, training_nonce)
                    tags = {"model": arm, "optimizer_seed": opt, "job_id": job_id, "checkpoint_sha256": digest}
                    progress.publish(current_model=arm, optimizer_seed=opt)
                    for cell in CELLS:
                        progress.publish(current_condition=cell, rollouts_completed=dict(counts))
                        for ix, case_seed in cases:
                            case = f"{task}:{ix:02d}"
                            normal = run_one(task, case_seed, case, cell, factories["normal"], rms, references)
                            emit("main", {**normal, **tags})
                            if arm == "state_age":
                                for mode in MODES:
                                    row = run_one(task, case_seed, case, cell, factories[mode], rms, references)
                                    if mode == "identity_sham":
                                        need(row == normal, "Identity sham differs from its paired deterministic outcome")
                                    emit("interventions", {**row, **tags, "intervention": mode})
        for stream in streams.values():
            stream.flush()
            os.fsync(stream.fileno())
    need(counts == COUNTS and len(initials) == 64 and len(schedules) == 128, "Incomplete validation inventory")
    return counts


def launch(plan, raw, plan_path, digest):
    os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    nonce = str(uuid.uuid4())
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", NC_RUN_NONCE=nonce)
    sys.dont_write_bytecode = True
    need(OUT.resolve() == OUT.absolute(), "Operator output root is aliased")
    OUT.mkdir(parents=True, exist_ok=True)
    shared = {**FLAGS, "schema_version": 1, "pid": os.getpid(), "run_nonce": nonce, "scope": SCOPE,
              "plan_sha256": digest, **{k: plan[k] for k in ("source_execution_manifest_sha256",
              "operator_training_summary_sha256", "operator_checkpoint_inventory_sha256")}}
    new_json(OUT / "operator_validation_claim.json",
             {**shared, "kind": "nc_operator_s3_validation_claim", "claimed_at_utc": now()})
    with (OUT / "operator_validation_worker.log").open("x", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            progress = None
            started = time.perf_counter()
            try:
                progress = Progress(OUT, {**shared, "status": "running", "started_at": now(), "device": "cpu",
                    "threads": 1, "rollouts_expected": COUNTS, "rollouts_completed": dict.fromkeys(COUNTS, 0),
                    "checkpoint_hashes_verified": 0})
                progress.publish(phase="preflight")
                resources = resource_check(OUT, lower_priority=True)
                checked = preflight(plan)
                if plan_path.absolute() != OUT / PLAN_COPY:
                    with (OUT / PLAN_COPY).open("xb") as stream:
                        stream.write(raw)
                need(sha(exact(OUT / PLAN_COPY)) == digest, "Output plan copy differs")
                progress.publish(checkpoint_hashes_verified=len(checked[3]), **resources)
                counts = evaluate_plan(OUT, plan, checked, progress)
                files = {f"{lane}.jsonl": sha(OUT / f"{lane}.jsonl") for lane in COUNTS}
                new_json(OUT / "operator_validation_summary.json",
                         {**shared, "kind": "nc_operator_s3_validation_completion", "status": "completed",
                          "completed_at_utc": now(), "elapsed_seconds": time.perf_counter() - started,
                          "rollout_counts": counts, "files_sha256": files, "checkpoint_hashes_verified": len(checked[3]),
                          "analysis_source_sha256": plan["analysis_source_sha256"], "operator_training_run_nonce": checked[5]})
                progress.publish(phase="complete", status="completed", rollouts_completed=counts,
                                 eta_remaining_seconds_range=[0., 0.])
            except BaseException as exc:
                traceback.print_exc()
                if progress is not None:
                    progress.publish(status="needs_attention", error=f"{type(exc).__name__}: {exc}")
                return 1
            finally:
                if progress is not None:
                    progress.db.close()
    return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--expected-plan-sha256", required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--start", action="store_true")
    args = cli.parse_args()
    digest = args.expected_plan_sha256.lower()
    plan, raw = plan_read(args.plan, digest)
    if args.verify_only:
        checked = preflight(plan)
        print(json.dumps({**FLAGS, "status": "operator_validation_preflight_pass", "validation_started": False,
                          "plan_sha256": digest, "checkpoint_hashes_verified": len(checked[3]),
                          "rollouts_expected": COUNTS, **resource_check(OUT)}, ensure_ascii=False))
        return 0
    return launch(plan, raw, args.plan, digest)


if __name__ == "__main__":
    raise SystemExit(main())
