"""Frozen-checkpoint development probe of time-constant modulation."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import functools
import hashlib
import io
import json
import math
from pathlib import Path
import time
import traceback

import run as pilot

np, torch, linear, memory = pilot.np, pilot.torch, pilot.linear, pilot.memory
HOME = Path(__file__).resolve().parent
PILOT = HOME / "runs/pilot_20261116"
OUT = HOME / "runs/tau_probe_20261116"
SOURCE_PIN = "6b4f6d3775f85eeea87e33c7ef742a2a5e9d742074247769dcd8ef600e715bb0"
SUMMARY_PIN = "0ae0fb7a7c6643024d3f994bb9388e1af7a3fd56ff8f49846ca9f6f5a6a9e1c8"
CASES = tuple(range(8170001, 8170009))
CELLS = [(r, d) for r in ("q_up", "r_up") for d in pilot.DELAYS]
REGULAR, CLAMP = "state_age", "median_tau_clamp"
ARMS = ("learned_static", REGULAR, CLAMP)
STEPS = 500
KERNEL_EPS = (.001, .0005)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs():
    plan_bytes = (PILOT/"protocol.json").read_bytes()
    summary_bytes = (PILOT/"summary.json").read_bytes()
    if sha(plan_bytes) != SOURCE_PIN or sha(summary_bytes) != SUMMARY_PIN:
        raise ValueError("Pilot run provenance drift")
    plan, summary = json.loads(plan_bytes), json.loads(summary_bytes)
    if summary["status"] != "completed" or summary["protocol_sha256"] != SOURCE_PIN:
        raise ValueError("Pilot run not completed")
    for file, expected in plan["source_sha256"].items():
        if sha((HOME/file).read_bytes()) != expected:
            raise ValueError(f"Source digest drift: {file}")
    cfg = linear.Config(**plan["config"])
    if cfg.horizon != STEPS:
        raise ValueError("Wrong duration")
    train_ids = plan["seed_namespaces"]["learning_tapes"]
    if set(CASES).intersection(
        s for k, seq in plan["seed_namespaces"].items()
        for s in (sum(seq.values(), []) if k == "learning_tapes" else seq)
    ):
        raise ValueError("New case overlap")
    ids = tuple(plan["seed_namespaces"]["optimizer"])
    models, hashes = {}, {}
    for opt in ids:
        path = PILOT/f"linear_seed{opt}.pt"
        data = path.read_bytes()
        hashes[path.name] = sha(data)
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if tuple(sorted(payload)) != tuple(sorted(pilot.ARMS)):
            raise ValueError("Expected both learned arms for every optimizer seed")
        models[opt] = {arm: memory.restore_checkpoint(payload[arm]) for arm in pilot.ARMS}
    return cfg, train_ids, ids, models, hashes


def calibrate_bank(cfg, train_ids):
    episodes = []
    for key, seeds in train_ids.items():
        r, d = key.split(":")
        for seed in seeds[:2]:
            episodes.append(linear.rollout(cfg, linear.generate_tape(cfg, r, int(d), seed)))
    return [torch.from_numpy(np.stack([e[k] for e in episodes])) for k in ("raw", "kf")]


def clamp_model(model, raw, kf):
    if model.arm != REGULAR:
        raise ValueError("Clamp requires an adaptive checkpoint")
    with torch.inference_mode():
        state = model.initial(len(raw))
        samples = []
        for t in range(raw.shape[1]):
            _, state, tau = model.step(raw[:,t], kf[:,t], state)
            if t >= model.cfg.startup_ticks:
                samples.append(tau)
        median = torch.cat(samples, dim=0).median(dim=0).values
    payload = memory.checkpoint(model)
    state = payload["state_dict"]
    state["rate_head.weight"].zero_()
    low, high = model.cfg.tau_min_seconds, model.cfg.tau_max_seconds
    state["rate"] = torch.logit((median-low)/(high-low), eps=1e-6)
    clamped = memory.restore_checkpoint(payload)
    return clamped, median.numpy().tolist()


def verify_sham(model, control, rows):
    identity = memory.restore_checkpoint(memory.checkpoint(model))
    a = memory.predict_many(model, rows)
    b = memory.predict_many(identity, rows)
    if not np.array_equal(a, b):
        raise ValueError("Checkpoint round-trip changed identity sham output")
    clamp_output = memory.predict_many(control, rows)
    return float(np.sqrt(np.mean((clamp_output-a)**2)))


def kernel_metrics(a, b):
    p = np.array(a["d_position_estimate_d_observation"])
    q = np.array(b["d_position_estimate_d_observation"])
    return {"arrival_sensitivity": a["arrival_position_sensitivity"],
            "window_absolute_area_seconds": a["abs_position_kernel_area_seconds"],
            "weighted_age_seconds": a["sensitivity_weighted_physical_age_seconds"],
            "internal_tau": a["baseline_internal_tau"],
            "half_step_relative_discrepancy_l2": float(np.linalg.norm(p-q)/max(np.linalg.norm(p),1e-9))}


def analyze(feedback, kernels, ids):
    n, m = len(ids), len(CASES)
    ys = {(r["regime"],r["delay"],r["optimizer_seed"],r["case_seed"],r["arm"]):r["tracking_rmse"]
          for r in feedback}
    if len(ys) != len(feedback) or len(feedback) != len(CELLS)*n*m*len(ARMS):
        raise ValueError("Feedback grid incomplete or duplicated")
    rng = np.random.default_rng(8178007)
    wn = rng.multinomial(n, np.ones(n)/n, 4000)/n
    wm = rng.multinomial(m, np.ones(m)/m, 4000)/m

    def stats(a):
        draws = np.einsum("bi,ij,bj->b", wn, a, wm, optimize=True)
        return {"mean_log_ratio": float(a.mean()), "descriptive_ci95": np.quantile(draws,[.025,.975]).tolist()}

    names = {"adaptive_advantage_over_static": (ARMS[0], REGULAR),
             "clamp_cost_relative_to_adaptive": (CLAMP, REGULAR)}
    contrasts = {}
    for label, (first, second) in names.items():
        matrices = {(r,d):np.array([
            [math.log((ys[r,d,i,j,first]+pilot.EPS)/(ys[r,d,i,j,second]+pilot.EPS)) for j in CASES]
            for i in ids]) for r,d in CELLS}
        q = sum(matrices["q_up",d] for d in pilot.DELAYS)/3
        r = sum(matrices["r_up",d] for d in pilot.DELAYS)/3
        contrasts[label] = {"q_up":stats(q), "r_up":stats(r), "q_minus_r":stats(q-r),
                            "all_cells":{f"{r}:{d}":stats(x) for (r,d),x in matrices.items()}}
    diagnostic = {}
    for r,d in CELLS:
        rows = [x for x in kernels if (x["regime"],x["delay"])==(r,d)]
        diagnostic[f"{r}:{d}"] = {}
        for a in ARMS:
            selected = [x[a] for x in rows]
            diagnostic[f"{r}:{d}"][a] = {
                key: float(np.median([x[key] for x in selected]))
                for key in ("arrival_sensitivity", "window_absolute_area_seconds", "weighted_age_seconds",
                            "half_step_relative_discrepancy_l2")
            }
    return {"feedback_contrasts": contrasts, "median_kernel_diagnostics": diagnostic}


def run_probe():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, train_ids, ids, bank, hashes = load_inputs()
    plan = {"kind":"post_pilot_development_tau_probe", "created_at_utc":pilot.now(),
            "pilot_protocol_sha256":SOURCE_PIN, "pilot_summary_sha256":SUMMARY_PIN,
            "source_sha256": sha(Path(__file__).read_bytes()), "checkpoint_sha256":hashes,
            "optimizer_seeds":ids, "case_seeds":CASES, "conditions":CELLS, "arms":ARMS,
            "clamp":"same adaptive checkpoint; only set each unit's tau to training-only median",
            "clamp_calibration_cases": {k:v[:2] for k,v in train_ids.items()},
            "kernel_epsilon":KERNEL_EPS, "kernel_source_tick":212, "kernel_steps":60,
            "kernel_cases_per_cell":1, "crossed_bootstrap_draws":4000, "bootstrap_seed":8178007,
            "confirmatory":False}
    pilot.new_json("protocol.json",plan)
    pilot.update(force=True, protocol_sha256=sha((OUT/"protocol.json").read_bytes()))
    pilot.stage("training_only_tau_clamp",len(ids))
    raw,kf = calibrate_bank(cfg,train_ids)
    example_case = CASES[0]
    reference = [linear.rollout(cfg,linear.generate_tape(cfg,r,d,example_case)) for r,d in CELLS]
    receipts = {}
    for opt in ids:
        bank[opt][CLAMP], median = clamp_model(bank[opt][REGULAR],raw,kf)
        difference = verify_sham(bank[opt][REGULAR],bank[opt][CLAMP],reference)
        receipts[opt] = {"identity_sham_exact":True, "median_tau_seconds":median,
                         "clamp_vs_original_estimate_rms":difference}
        pilot.progress()
    pilot.new_json("clamp_receipts.json",receipts)
    pilot.stage("effective_memory_epsilon_and_clamp",len(CELLS)*len(ids))
    kernels = []
    with (OUT/"kernel.jsonl").open("x",encoding="utf-8",buffering=1) as stream:
        for r,d in CELLS:
            pilot.update(force=True,current_condition=f"{r}/{d}")
            tape = linear.generate_tape(cfg,r,d,example_case)
            for opt in ids:
                norm = {a:bank[opt][a] for a in pilot.ARMS}
                clamp = {ARMS[0]:bank[opt][ARMS[0]],REGULAR:bank[opt][CLAMP]}
                a,b = [
                    [memory.effective_memory(cfg,tape,arms,212,horizon_ticks=60,delta=eps)["methods"]
                     for eps in KERNEL_EPS] for arms in (norm,clamp)
                ]
                row = {"regime":r,"delay":d,"optimizer_seed":opt,"case_seed":example_case,
                       **{arm:kernel_metrics(a[0][arm],a[1][arm]) for arm in pilot.ARMS},
                       CLAMP:kernel_metrics(b[0][REGULAR],b[1][REGULAR])}
                kernels.append(row)
                pilot.append(stream,row)
                pilot.progress()

    pilot.stage("new_paired_linear_feedback",len(CELLS)*len(ids)*len(CASES)*len(ARMS))
    feedback = []
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as stream:
        for r,d in CELLS:
            pilot.update(force=True,current_condition=f"{r}/{d}")
            for case in CASES:
                tape = linear.generate_tape(cfg,r,d,case)
                for opt in ids:
                    for arm in ARMS:
                        rollout = linear.rollout(cfg,tape,residual=memory.new_observer(bank[opt][arm]),closed_loop=True)
                        row = {"regime":r,"delay":d,"case_seed":case,"optimizer_seed":opt,"arm":arm,
                               **pilot.linear_feedback_metrics(cfg,rollout)}
                        feedback.append(row)
                        pilot.append(stream,row)
                        pilot.progress()
    pilot.new_json("summary.json",{"status":"completed","feedback_count":len(feedback),"kernel_groups":len(kernels),
                                   "completed_at_utc":pilot.now(), **analyze(feedback,kernels,ids)})
    pilot.update(force=True,phase="complete",status="completed",current_condition=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--watch",action="store_true")
    args = parser.parse_args()
    if args.watch:
        import watch
        watch.PORT = 8779
        inspect = watch.inspect
        def status():
            report = inspect(OUT)
            return {**report, "title":"NC S4 · τ 钳制与记忆核复核",
                    "scope":"同检查点开发验证，保持原实验与图件"}
        watch.inspect = status
        # watch has its own argument parser and this script has handled --watch.
        import sys
        sys.argv = sys.argv[:1]
        return watch.main()
    if args.verify_only:
        cfg,_,ids,_,hashes = load_inputs()
        print(json.dumps({"status":"ready","pilot_checkpoint_pairs_verified":len(hashes),
                          "fresh_rollouts":len(CELLS)*len(ids)*len(CASES)*len(ARMS),"horizon":cfg.horizon}))
        return 0
    pilot.OUT = OUT
    pilot.t0 = pilot.stage_start = time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:
                run_probe()
            except Exception as exc:
                traceback.print_exc()
                pilot.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
