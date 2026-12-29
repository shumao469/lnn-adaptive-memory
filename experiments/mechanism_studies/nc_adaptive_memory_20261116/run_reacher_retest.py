"""Training-only calibration and prospective paired Reacher closed-loop pilot."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import sys
import time
import traceback

import run as support
import reacher
from factorial_model import FactorialConfig
from reacher_retest_kalman import make_factories, observer_spec
from reacher_retest_residual import event_features, fit, predictor
import reacher_retest_stats as stats


np, torch = support.np, support.torch
HOME = Path(__file__).resolve().parent
OUT = HOME / "runs" / "reacher_retest_20261116"
CASES = tuple(range(8360001, 8360017))
OPTIMIZERS = (8361001, 8361002, 8361003)
CELLS = tuple((regime, delay) for regime in ("q_up", "r_up") for delay in reacher.DELAYS)
RESIDUAL, KALMAN = "fixed_gain_residual", "adaptive_kf"
ARCHIVE_DIGEST = "cb0699e9accd3191ee16157bb69dfdb7b4b51e70ad0aca1be885b1e67286946f"
MODEL_CFG = FactorialConfig()
SCHEDULE = {"prepare_inputs": (4, 15), "train_residual": (25, 90),
            "paired_reacher_feedback": (40, 120), "paired_analysis": (2, 12)}
ROLLS = len(CELLS) * len(CASES) * (len(OPTIMIZERS) + 1)


def load():
    manifest = json.loads(reacher.raw(reacher.SNAP / reacher.MANIFEST, reacher.EXECUTION))
    earlier = json.loads(reacher.raw(reacher.PRIOR_VALIDATION, reacher.PRIOR_PLAN))
    occupied = {s for seed_list in earlier["case_seeds_by_task"].values() for s in seed_list}
    occupied.update(reacher.SCENARIOS)
    if set(CASES) & occupied or len(set(CASES)) != len(CASES):
        raise ValueError("Reacher cases overlap a previous evaluation")
    paths = manifest["files"]
    env_path = "control/s3_20261110/public/training_environment.json"
    env = json.loads(reacher.raw(reacher.SNAP / env_path, paths[env_path]))["scientific_runtime"]
    if any(importlib.metadata.version(k) != v for k, v in env["packages"].items()):
        raise RuntimeError("Scientific environment differs from the frozen simulator")
    files = {}
    for name in ("nc_robots", "nc_stage2_classical"):
        rel = f"scripts/{name}.py"
        reacher.raw(reacher.SNAP / rel, paths[rel])
        files[name] = paths[rel]
    sys.path.insert(0, str(reacher.SNAP / "scripts"))
    try:
        robots, classical = (importlib.import_module(name) for name in files)
    finally:
        sys.path.remove(str(reacher.SNAP / "scripts"))
    for name, module in zip(files, (robots, classical), strict=True):
        if Path(module.__file__).resolve() != reacher.SNAP / "scripts" / f"{name}.py":
            raise RuntimeError("Wrong simulator import")
    receipt = json.loads(reacher.raw(reacher.TRAIN / "operator_train_reacher_receipt.json"))
    if receipt.get("dataset_sha256") != ARCHIVE_DIGEST or receipt.get("task") != "reacher":
        raise RuntimeError("Reacher training archive receipt and pinned source disagree")
    body = reacher.raw(reacher.TRAIN / "operator_train_reacher.npz", ARCHIVE_DIGEST)
    with np.load(io.BytesIO(body), allow_pickle=False) as archive:
        raw, kf, target = (archive[key] for key in ("raw", "kf", "target"))
        scales = {key: archive[key] for key in ("x_scale", "k_mean", "k_scale", "residual_rms", "residual_cap")}
    if raw.shape != (128, 150, 11) or kf.shape != (128, 150, 4) or target.shape != kf.shape:
        raise ValueError("Frozen training array shape mismatch")
    if not all(a.dtype == np.float32 and np.isfinite(a).all() for a in (raw, kf, target, *scales.values())):
        raise ValueError("Malformed training input arrays")
    if any((scales[k] <= 0).any() for k in ("x_scale", "k_scale", "residual_rms", "residual_cap")):
        raise ValueError("Invalid training-only scales")
    return robots, classical, files, (raw, kf, target), scales


def update(phase, completed, *, begin=None, condition=None, force=False):
    order = tuple(SCHEDULE)
    if begin is not None:
        support.stage(phase, begin)
    total = support.STATUS["jobs_expected"]
    elapsed = time.perf_counter() - support.stage_start
    later = order[order.index(phase)+1:]
    stage_eta = tuple(t * (total-completed) / total for t in SCHEDULE[phase])
    if elapsed > 3 and completed:
        expected = elapsed * (total-completed) / completed
        stage_eta = .72*expected, 1.5*expected
    eta = [stage_eta[i] + sum(SCHEDULE[p][i] for p in later) for i in range(2)]
    support.update(force=force or begin is not None, jobs_completed=completed,
                   current_condition=condition, total_eta_remaining_seconds_range=eta)


def prepare_training(info, nominal, source):
    raw, kf, target = source
    events = np.empty((*raw.shape[:2], 6), dtype=np.float32)
    for i, sequence in enumerate(raw):
        observer = nominal(info)
        for t, features in enumerate(sequence):
            estimate = observer(features)
            events[i, t] = event_features(observer)
            if not np.allclose(estimate, kf[i,t], rtol=2e-6, atol=3e-7):
                raise ValueError(f"Training-only causal KF parity failed at episode {i}, tick {t}")
        update("prepare_inputs", i+1, condition={"training_episode": i+1})
    if not np.isfinite(events).all() or not np.isin(events[..., :2], (0,1)).all():
        raise ValueError("Malformed training innovations")
    return raw, kf, events, target


def rollout(robots, sim, factory, model, regime, delay, seed):
    plant_seed, sensor, torque, torque_hash = reacher.exogenous(np, robots, seed, delay, regime)
    info = sim.info
    observer = factory(info)
    residual = predictor(model, observer) if model is not None else None
    sim.reset(plant_seed)
    initial = sim.state().tolist()
    reference = [sim.amplitudes.tolist(), sim.angular_frequency.tolist(), sim.phases.tolist()]
    exogenous = reacher.sha(support.encoded({"initial":initial, "reference_parameters":reference,
                            "sensor":sensor.schedule_sha256, "torque":torque_hash}))
    command = np.zeros(info["action_dim"])
    errors, actions = [], []
    fault = None
    for tick in range(reacher.HORIZON):
        supplied = robots._feature(sensor, tick, sim.state(), sim.dt, command)
        estimate = observer(supplied)
        if residual is not None:
            estimate += residual(supplied, estimate)
        if not np.isfinite(estimate).all():
            fault = "nonfinite_estimate"
            break
        command = sim.command(estimate, tick)
        sim.data.qfrc_applied[:] = 0.
        sim.data.qfrc_applied[:2] = torque[tick]
        sim.step(command, tick+1)
        fault = sim.failure(sim.state())
        error = sim.tracking_error(sim.state())
        actions.append(command)
        if not np.isfinite(error):
            fault = fault or "nonfinite_tracking"
        penalty = robots._PENALTY[reacher.TASK]
        errors.append(max(penalty, error) if fault and np.isfinite(error) else penalty if fault else error)
        if fault:
            break
    penalty = robots._PENALTY[reacher.TASK]
    scores = np.asarray(errors + [max(penalty, errors[-1] if errors else penalty)]*(reacher.HORIZON-len(errors)))
    post = np.asarray(actions, dtype=np.float64).reshape(-1, info["action_dim"])[reacher.SHIFT:]
    saturated = int(np.any(np.abs(post) >= sim.limit[None,:], axis=1).sum())
    return {"case_seed":seed, "regime":regime, "delay":delay, "exogenous_sha256":exogenous,
            "sensor_sha256":sensor.schedule_sha256, "torque_sha256":torque_hash,
            "initial_state":initial, "completed_ticks":len(actions), "failed":fault is not None,
            "failure_reason":fault, "saturated_post_ticks":saturated, "observed_post_action_ticks":len(post),
            "metrics":{"tracking_rmse":float(np.sqrt(np.mean(scores[reacher.SHIFT:]**2))),
                       "control_energy":float(np.square(post).sum()*sim.dt),
                       "saturation_fraction":saturated/max(1,len(post))},
            "whole_tracking_rmse":float(np.sqrt(np.mean(scores**2)))}


def run(robots, classical, files, source, scales):
    nominal, adaptive = make_factories(robots, classical)
    spec = observer_spec(robots, classical)
    info = robots.metadata(reacher.TASK)
    local = ("run_reacher_retest.py", "reacher_retest_kalman.py", "reacher_retest_residual.py",
             "reacher_retest_stats.py", "reacher.py", "factorial_model.py", "memory.py", "run.py")
    support.new_json("protocol.json", {
        "scope":"development Reacher simulation replicate of fixed innovation gain concept",
        "source_manifest_sha256":reacher.EXECUTION, "training_archive_sha256":ARCHIVE_DIGEST,
        "code_sha256":{file:support.digest(HOME / file) for file in local},
        "simulator_code_sha256":files, "case_seeds":CASES, "optimizer_seeds":OPTIMIZERS,
        "conditions":CELLS, "arms":[RESIDUAL, KALMAN], "total_rollouts":ROLLS,
        "controller":{"source":"frozen nc_robots._Simulator.command", "kp":[52,48], "kd":[9,8],
                      "torque_limits_Nm":info["command_limit"], "dt_seconds":info["dt"]},
        "residual_training":asdict(MODEL_CFG), "training_only_episodes":len(source[0]),
        "residual_model":"two-joint dimensional extension of fixed tau and fixed gain factorial arm",
        "adaptive_kf":spec, "analysis":stats.analysis_plan(),
        "horizon_ticks":reacher.HORIZON, "shift_tick":reacher.SHIFT,
        "sensor_noise_sd_rad":reacher.NOISE_SD, "r_up_noise_sd_multiplier":reacher.NOISE_MULTIPLIER,
        "q_up_torque_sd_Nm":reacher.TORQUE_SD,
        "metric_window":"actions and resulting fingertip tracking errors from ticks 60 through 149",
        "metrics":{"tracking_rmse":"post-shift Euclidean fingertip error RMSE (m), fixed horizon with failure penalty",
                   "control_energy":"executed post-shift sum of squared applied joint torques times dt (N^2 m^2 s)",
                   "saturation_fraction":"executed post-shift ticks where at least one applied actuator hits its bound / executed post-shift ticks"},
        "failure_analysis":"paired arm counts; energy and saturation on executed ticks are incomplete if a run fails",
        "new_case_data_used_for_fit":False,
    })
    pin = support.digest(OUT / "protocol.json")
    support.update(force=True, protocol_sha256=pin, started_at=support.now())
    update("prepare_inputs",0,begin=len(source[0]))
    inputs = prepare_training(info, nominal, source)
    update("train_residual",0,begin=len(OPTIMIZERS)*MODEL_CFG.optimizer_steps)
    fits, reports, model_hashes = {}, {}, {}
    for i, seed in enumerate(OPTIMIZERS):
        def status(step):
            update("train_residual",i*MODEL_CFG.optimizer_steps+step,
                   condition={"optimizer_seed":seed,"optimizer_step":step})
        model, receipt = fit(MODEL_CFG, inputs, scales, seed, status)
        file = f"fixed_gain_seed{seed}.pt"
        with (OUT / file).open("xb") as stream:
            torch.save({"kind":"reacher_fixed_gain_residual", "seed":seed, "protocol_sha256":pin,
                        "config":asdict(MODEL_CFG), "state_dict":model.state_dict()}, stream)
        model_hashes[file] = support.digest(OUT / file)
        fits[seed], reports[seed] = model, receipt
    support.new_json("training_summary.json", {"optimizer_receipts":reports, "checkpoint_sha256":model_hashes})

    update("paired_reacher_feedback",0,begin=ROLLS)
    rows = []
    sim = robots._Simulator(reacher.TASK)
    try:
        with (OUT / "feedback.jsonl").open("x",encoding="utf-8",buffering=1) as stream:
            for regime, delay in CELLS:
                for seed in CASES:
                    for opt in (None,*OPTIMIZERS):
                        arm = KALMAN if opt is None else RESIDUAL
                        row = rollout(robots,sim,adaptive if opt is None else nominal,fits.get(opt),
                                      regime,delay,seed)
                        row.update(arm=arm,optimizer_seed=opt)
                        rows.append(row)
                        support.append(stream,row)
                        update("paired_reacher_feedback",len(rows),
                               condition={"regime":regime,"delay":delay,"case_seed":seed,"arm":arm})
    finally:
        sim.close()
    update("paired_analysis",0,begin=1)
    analysis = stats.analyze(rows, CASES, OPTIMIZERS)
    failures = {arm:sum(r["failed"] for r in rows if r["arm"]==arm) for arm in (RESIDUAL,KALMAN)}
    support.new_json("analysis.json", analysis)
    hashes = {file:support.digest(OUT/file) for file in ("analysis.json","feedback.jsonl","training_summary.json")}
    support.new_json("summary.json", {"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"rollouts":len(rows),"failure_counts":failures,"result_sha256":hashes,
        "checkpoint_sha256":model_hashes,
        "by_regime":{r:analysis["by_condition"][r] for r in ("q_up","r_up")}})
    support.update(force=True,phase="complete",status="completed",jobs_completed=1,
                   current_condition=None,total_eta_remaining_seconds_range=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = load()
    if args.verify_only:
        robots,classical,_,source,_ = inputs
        factory,adaptive = make_factories(robots,classical)
        info = robots.metadata(reacher.TASK)
        for episode in (0,1,4,127):
            observer = factory(info)
            actual = np.stack([observer(x) for x in source[0][episode]])
            np.testing.assert_allclose(actual,source[1][episode],rtol=2e-6,atol=3e-7)
        sim = robots._Simulator(reacher.TASK)
        try:
            a = rollout(robots,sim,factory,None,"q_up",4,8392001)
            b = rollout(robots,sim,adaptive,None,"q_up",4,8392001)
            assert a["exogenous_sha256"] == b["exogenous_sha256"] and not (a["failed"] or b["failed"])
        finally:
            sim.close()
        print(json.dumps({"status":"ready","training_examples":len(source[0]),"trials":ROLLS,
                          "smoke_metrics":b["metrics"]}))
        return 0
    support.OUT = OUT
    support.t0 = support.stage_start = time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT / "worker.log").open("x",encoding="utf-8",buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            run(*inputs)
        except Exception as exc:
            traceback.print_exc()
            support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                           total_eta_remaining_seconds_range=None)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
