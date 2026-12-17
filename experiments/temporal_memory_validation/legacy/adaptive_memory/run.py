"""Run the new adaptive memory pilot with an immutable pre-outcome protocol."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

import linear
import memory


HOME = Path(__file__).resolve().parent
OUT = HOME / "runs/pilot_20261116"
ARMS = ("learned_static", "state_age")
CLASSICAL = ("fixed_kf", "oracle_kf", "adaptive_kf")
REGIMES = ("nominal", "q_up", "r_up", "ab_switch")
DELAYS = (0, 2, 4)
CELLS = [(regime, delay) for regime in REGIMES for delay in DELAYS]
NUM_TRAIN = 12
NUM_TEST = 100
NUM_FEEDBACK = 32
N_OPT = 5
N_KERNEL = 3
STEPS = 260
BOOTSTRAP = 4000
REACHER_CASES = 16
OPT_SEEDS = tuple(range(8110001, 8110001 + N_OPT))
CAL_CASES = tuple(range(8120001, 8120033))
CAL_CHECK = tuple(range(8121001, 8121025))
TEST_CASES = tuple(range(8140001, 8140001 + NUM_TEST))
FEEDBACK_CASES = tuple(range(8150001, 8150001 + NUM_FEEDBACK))
REACH_CASES = tuple(range(8160001, 8160001 + REACHER_CASES))
EPS = 1e-8
STATUS = {"status": "running", "phase": "preflight", "pid": os.getpid(),
          "jobs_completed": 0, "jobs_expected": 0, "run_kind": "new_development_pilot"}
t0 = time.perf_counter()
stage_start = t0
last_status = 0.


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite value in pilot result")
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def encoded(value):
    return (json.dumps(clean(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def new_json(name, value):
    with (OUT / name).open("xb") as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fsync(stream.fileno())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update(*, force=False, **extra):
    global last_status
    STATUS.update(extra)
    tick = time.perf_counter()
    if not force and tick - last_status < 1.5:
        return
    last_status = tick
    elapsed = tick - stage_start
    done, total = STATUS["jobs_completed"], STATUS["jobs_expected"]
    remaining = max(total-done, 0)
    eta = elapsed * remaining / done if done and remaining else None
    stamp = {**STATUS, "updated_at": now(), "elapsed_seconds_total": tick - t0,
             "eta_remaining_seconds_range": [.75*eta, 1.45*eta] if eta else None,
             "eta_basis": "current stage, estimated from observed pilot throughput"}
    tmp = OUT / f"progress.{os.getpid()}.tmp"
    tmp.write_bytes(encoded(stamp))
    for attempt in range(4):
        try:
            tmp.replace(OUT / "progress.json")
            break
        except PermissionError:
            if attempt == 3:
                print("Could not publish progress snapshot", flush=True)
                break
            time.sleep(.08)


def stage(phase, total):
    global stage_start
    stage_start = time.perf_counter()
    update(force=True, phase=phase, jobs_completed=0, jobs_expected=total)
    print(f"{now()} {phase} expected={total}", flush=True)


def progress():
    update(jobs_completed=STATUS["jobs_completed"]+1)


def fixed_metrics(est, truth, change):
    delta = np.asarray(est)[change:] - np.asarray(truth)[change:]
    if delta.ndim != 2 or delta.shape[1] != 2 or not np.isfinite(delta).all():
        raise ValueError("Bad linear estimation trajectory")
    err = np.sqrt(np.mean(delta**2, axis=0))
    return {"position_rmse": float(err[0]), "velocity_rmse": float(err[1])}


def onset_metrics(row, tick):
    matches = [p for p in row["event_records"] if p["source_tick"] == tick]
    if len(matches) != 1:
        raise ValueError("Expected one event from the change-point acquisition")
    event = matches[0]
    return {"onset_innovation": float(event["innovation"]),
            "onset_predicted_innovation_variance": float(event["innovation_var"]),
            "onset_capture_tick": tick, "onset_arrival_tick": event["arrival_tick"],
            "onset_position_gain": float(event["position_gain"])}


def linear_feedback_metrics(cfg, row):
    error = np.abs(np.asarray(row["truth"])[:,0] - np.asarray(row["reference"])[:,0])
    action = np.asarray(row["action"])
    if not (np.isfinite(error).all() and np.isfinite(action).all()):
        raise ValueError("Non-finite feedback rollout")
    change = cfg.change_tick
    pre = np.sqrt(np.mean(error[change-50:change]**2))
    post = error[change:]
    hits = np.flatnonzero(np.convolve(post <= 1.2*pre, np.ones(10), mode="valid") == 10)
    return {"tracking_rmse": row["post_change_tracking_rmse"],
            "whole_tracking_rmse": float(np.sqrt(np.mean(error**2))),
            "post_position_rmse": row["post_change_state_rmse"][0],
            "post_velocity_rmse": row["post_change_state_rmse"][1],
            "command_rms": float(np.sqrt(np.mean(action**2))),
            "saturated_ticks": int(np.count_nonzero(np.abs(action) >= cfg.max_abs_action)),
            "post_recovery_tick": int(hits[0] + 10) if len(hits) else None}


def append(stream, row):
    stream.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def summarize(rows, case_ids, metric, *, seed=73123):
    ys = {}
    for row in rows:
        arm = row["arm"]
        if arm in ARMS:
            key = (row["regime"], row["delay"], row["optimizer_seed"], row["case_seed"], arm)
            if key in ys:
                raise ValueError(f"Duplicate paired outcome {key}")
            y = row[metric]
            if y < 0 or not math.isfinite(y):
                raise ValueError("Bad paired metric")
            ys[key] = y
    rng = np.random.default_rng(seed)
    nr, nc = N_OPT, len(case_ids)
    wrow = rng.multinomial(nr, np.ones(nr)/nr, BOOTSTRAP)/nr
    wcol = rng.multinomial(nc, np.ones(nc)/nc, BOOTSTRAP)/nc

    def interval(a):
        draws = np.einsum("bi,ij,bj->b", wrow, a, wcol, optimize=True)
        return {"estimate": float(a.mean()), "descriptive_ci95": np.quantile(draws, [.025, .975]).tolist()}

    matrices = {}
    for r, d in CELLS:
        matrices[r, d] = np.array([
            [math.log((ys[r,d,i,j,ARMS[0]]+EPS)/(ys[r,d,i,j,ARMS[1]]+EPS)) for j in case_ids]
            for i in OPT_SEEDS
        ])
    by_delay = {str(d): {r: interval(matrices[r,d]) for r in REGIMES} for d in DELAYS}
    q = sum(matrices["q_up", d] for d in DELAYS) / len(DELAYS)
    r = sum(matrices["r_up", d] for d in DELAYS) / len(DELAYS)
    return {"metric": metric, "sign": "positive favors state_age",
            "optimizer_seeds": nr, "paired_scenarios": nc, "by_delay": by_delay,
            "q_average": interval(q), "r_average": interval(r),
            "q_minus_r": interval(q-r), "by_delay_q_minus_r": {
                str(d): interval(matrices["q_up", d] - matrices["r_up", d]) for d in DELAYS},
            "direction_flip": bool(q.mean() > 0 > r.mean()),
            "direction_flip_supported_in_pilot": bool(
                interval(q)["descriptive_ci95"][0] > 0 > interval(r)["descriptive_ci95"][1]),
            "scope": "pilot crossed-bootstrap intervals; no confirmatory risk or safety inference"}


def plan_data(cfg, memcfg):
    from importlib.metadata import version

    inputs = {p.name: digest(p) for p in (Path(__file__).resolve(), HOME/"linear.py",
                                         HOME/"memory.py", HOME/"reacher.py")}
    return {
        "schema_version": 1, "kind": "adaptive_memory_development_pilot",
        "created_at_utc": now(), "source_sha256": inputs,
        "config": asdict(cfg), "memory_config": asdict(memcfg),
        "seed_namespaces": {"calibration_train": list(CAL_CASES), "calibration_validation": list(CAL_CHECK),
                            "learning_tapes": {f"{r}:{d}": [8130001 + cell*100 + j for j in range(NUM_TRAIN)]
                                               for cell, (r, d) in enumerate(CELLS)},
                            "optimizer": OPT_SEEDS, "linear_estimation": TEST_CASES,
                            "linear_feedback": FEEDBACK_CASES, "nonlinear_feedback": REACH_CASES},
        "conditions": CELLS, "learned_arms": ARMS, "linear_kf_arms": CLASSICAL,
        "primary": "paired log RMSE learned static / adaptive in Q-up versus R-up after tick 200; average delays and report all simple contrasts",
        "uncertainty": {"crossed_bootstrap_draws": BOOTSTRAP, "seed": 73123,
                        "independent_optimizer_and_case_resampling": True,
                        "identical_draws_across_regimes_and_delays": True},
        "frozen_action_history_for_memory": True, "kernel_cases_per_cell": N_KERNEL,
        "kernel_source_tick": cfg.change_tick+12, "kernel_epsilon_native_units": .001,
        "scope": "development; independent of S3 and of hardware acquisition",
        "runtime": {p: version(p) for p in ("numpy", "scipy", "torch", "mujoco", "gymnasium")},
    }


def run():
    import reacher

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = linear.Config()
    memcfg = memory.MemoryConfig(optimizer_steps=STEPS)
    plan = plan_data(cfg, memcfg)
    plan["reacher_known_checkpoint_protocol"] = reacher.setup_plan()
    plan["attribution_quality_cue"] = "simulated noisy sensor-quality proxy for attribution only; unavailable to matched learned arms"
    new_json("protocol.json", plan)
    protocol_sha = digest(OUT/"protocol.json")
    update(force=True, protocol_sha256=protocol_sha, started_at=now())
    if cfg.horizon != 500 or cfg.change_tick != 200:
        raise ValueError("Unexpected proposed linear horizon or change point")

    stage("innovation_calibration", len(DELAYS))
    calibration = {"first_innovation": linear.calibration_report(cfg), "causal_attribution": {}}
    for delay in DELAYS:
        calibration["causal_attribution"][str(delay)] = linear.causal_attribution(cfg, CAL_CASES, CAL_CHECK, delay)
        progress()
    new_json("innovation_calibration.json", calibration)

    stage("linear_training_data", NUM_TRAIN * len(CELLS))
    train = []
    for r, d in CELLS:
        for c in plan["seed_namespaces"]["learning_tapes"][f"{r}:{d}"]:
            tape = linear.generate_tape(cfg, r, d, c)
            train.append(linear.rollout(cfg, tape, method="fixed_kf"))
            progress()
    stage("matched_observer_training", N_OPT*STEPS*2)
    model_bank = {}
    for i, opt in enumerate(OPT_SEEDS):
        update(force=True, current_optimizer_seed=opt)
        models, receipt = memory.train_pair(
            train, memcfg, opt, callback=lambda step, _: update(jobs_completed=2*(i*STEPS + step))
        )
        model_bank[opt] = models
        checkpoint = {arm: memory.checkpoint(models[arm]) for arm in ARMS}
        with (OUT / f"linear_seed{opt}.pt").open("xb") as stream:
            torch.save(checkpoint, stream)
        new_json(f"linear_seed{opt}_receipt.json", receipt)
    del train

    stage("linear_open_loop_estimation", len(CELLS)*NUM_TEST*len(CLASSICAL)+len(CELLS)*N_OPT*len(ARMS))
    with (OUT/"linear_estimation.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        estimates = []
        for r, d in CELLS:
            update(force=True, current_regime=r, current_delay=d)
            cell = []
            for c in TEST_CASES:
                tape = linear.generate_tape(cfg, r, d, c)
                for method in CLASSICAL:
                    v = linear.rollout(cfg, tape, method=method)
                    row = {"regime": r, "delay": d, "case_seed": c, "optimizer_seed": None, "arm": method,
                           **fixed_metrics(v["estimate"], v["truth"], cfg.change_tick)}
                    if method in ("fixed_kf", "oracle_kf"):
                        row.update(onset_metrics(v, cfg.change_tick))
                    estimates.append(row)
                    append(stream, row)
                    if method == "fixed_kf":
                        cell.append(v)
                    progress()
            for opt, models in model_bank.items():
                for arm in ARMS:
                    prediction = memory.predict_many(models[arm], cell)
                    for c, pred, v in zip(TEST_CASES, prediction, cell, strict=True):
                        row = {"regime": r, "delay": d, "case_seed": c, "optimizer_seed": opt, "arm": arm,
                               **fixed_metrics(pred, v["truth"], cfg.change_tick)}
                        estimates.append(row)
                        append(stream, row)
                    progress()
    primary = summarize(estimates, TEST_CASES, "position_rmse")
    velocity = summarize(estimates, TEST_CASES, "velocity_rmse")
    onset = {}
    for r, d in CELLS:
        onset[f"{r}:{d}"] = {}
        for m in ("fixed_kf", "oracle_kf"):
            rows = [x for x in estimates if x["regime"] == r and x["delay"] == d and x["arm"] == m]
            onset[f"{r}:{d}"][m] = {
                "innovation_empirical_sd": float(np.std([x["onset_innovation"] for x in rows], ddof=1)),
                "position_gain_mean": float(np.mean([x["onset_position_gain"] for x in rows])),
                "n": len(rows)
            }
    new_json("linear_estimation_summary.json", {"position": primary, "velocity": velocity, "onset": onset})

    stage("measurement_memory_kernel", len(CELLS)*N_OPT*N_KERNEL)
    with (OUT/"memory_kernel.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for r, d in CELLS:
            update(force=True, current_regime=r, current_delay=d)
            for opt, models in model_bank.items():
                for c in TEST_CASES[:N_KERNEL]:
                    tape = linear.generate_tape(cfg, r, d, c)
                    response = memory.effective_memory(
                        cfg, tape, models, source_tick=cfg.change_tick+12, horizon_ticks=60, delta=.001
                    )
                    append(stream, {"regime": r, "delay": d, "case_seed": c, "optimizer_seed": opt,
                                    "response": response})
                    progress()

    stage("linear_feedback", len(CELLS)*NUM_FEEDBACK*(N_OPT*len(ARMS)+len(CLASSICAL)))
    feedback = []
    with (OUT/"linear_feedback.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for r, d in CELLS:
            update(force=True, current_regime=r, current_delay=d)
            for c in FEEDBACK_CASES:
                tape = linear.generate_tape(cfg, r, d, c)
                observers = [(None, method, None) for method in CLASSICAL]
                observers.extend((opt, arm, memory.new_observer(m))
                                 for opt, bank in model_bank.items() for arm, m in bank.items())
                for opt, arm, residual in observers:
                    method = "fixed_kf" if residual is not None else arm
                    v = linear.rollout(cfg, tape, method=method, residual=residual, closed_loop=True)
                    row = {"regime": r, "delay": d, "case_seed": c, "optimizer_seed": opt, "arm": arm,
                           **linear_feedback_metrics(cfg, v)}
                    feedback.append(row)
                    append(stream, row)
                    progress()
    linear_ctrl = summarize(feedback, FEEDBACK_CASES, "tracking_rmse")
    new_json("linear_feedback_summary.json", linear_ctrl)

    stage("reacher_feedback", len(CELLS)*REACHER_CASES*(N_OPT*len(ARMS)+1))
    nonlinear = []
    with (OUT/"reacher_feedback.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for row in reacher.evaluate(REACH_CASES, OPT_SEEDS, conditions=CELLS):
            nonlinear.append(row)
            append(stream, row)
            update(current_regime=row["regime"], current_delay=row["delay"],
                   jobs_completed=STATUS["jobs_completed"]+1)
    reach_ctrl = summarize(nonlinear, REACH_CASES, "tracking_rmse")
    new_json("reacher_feedback_summary.json", reach_ctrl)
    complete = {"status": "completed", "protocol_sha256": protocol_sha, "completed_at_utc": now(),
                "duration_seconds": time.perf_counter()-t0, "estimation_position": primary,
                "linear_feedback": linear_ctrl, "reacher_feedback": reach_ctrl,
                "n_feedback_rollouts": {"linear": len(feedback), "reacher": len(nonlinear)},
                "matched_directional_reversal": linear_ctrl["direction_flip"] and reach_ctrl["direction_flip"],
                "matched_reversal_intervals_exclude_zero": (
                    linear_ctrl["direction_flip_supported_in_pilot"] and reach_ctrl["direction_flip_supported_in_pilot"]),
                "physical_robot": "prepare platform and independent measurement only after reviewing pilot evidence"}
    new_json("summary.json", complete)
    update(force=True, phase="complete", status="completed", current_regime=None, current_delay=None)
    print(f"{now()} pilot completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        import reacher
        selected = reacher.preflight()[-1]
        print(json.dumps({"status": "imports_ok", "horizon": linear.Config().horizon,
                          "threshold": linear.Config().change_tick, "checkpoint_hashes_verified": len(selected),
                          "output": str(OUT)}))
        return 0
    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT/"worker.log").open("x", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                run()
            except Exception as error:
                traceback.print_exc()
                update(force=True, status="needs_attention", error=f"{type(error).__name__}: {error}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
