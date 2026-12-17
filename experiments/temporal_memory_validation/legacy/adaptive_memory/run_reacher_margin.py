"""Prospectively specified Reacher R-up tracking/effort replication."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import time
import traceback

import run as support
import run_reacher_retest as prior
from reacher_retest_residual import FixedGainResidual
import reacher_margin_stats as stats


np, torch = support.np, support.torch
HOME = Path(__file__).resolve().parent
OUT = HOME / "runs" / "reacher_margin_20261116"
SOURCE = prior.OUT
PRIOR_PROTOCOL = "bafa6f50750bc384f68cf534c71e278d9b62aee858526313b5436d386746dbc7"
PRIOR_SUMMARY = "cfa8801ed08c400b53f7c94de8057e7298352f4765688e97df5c55769887612b"
CASES = tuple(range(8370001, 8370129))
DELAYS = (0, 2, 4)
MARGINS = {"tracking_margin_m":0.00010,"tracking_ceiling_m":0.005,"energy_min_reduction_pct":20.0}
ESTIMATE = {"prepare_inputs":(2,8),"paired_reacher_feedback":(120,230),"paired_analysis":(2,12)}


def load():
    old = json.loads(prior.reacher.raw(SOURCE / "protocol.json", PRIOR_PROTOCOL))
    completed = json.loads(prior.reacher.raw(SOURCE / "summary.json", PRIOR_SUMMARY))
    if completed["status"] != "completed" or completed["protocol_sha256"] != PRIOR_PROTOCOL:
        raise RuntimeError("Parent Reacher pilot did not complete")
    for file, digest in old["code_sha256"].items():
        prior.reacher.raw(HOME / file, digest)
    robots, classical, files, _, scales = prior.load()
    nominal, adaptive = prior.make_factories(robots, classical)
    if prior.observer_spec(robots, classical) != old["adaptive_kf"] or files != old["simulator_code_sha256"]:
        raise RuntimeError("Baseline or simulator changed since the previous comparison")
    earlier = json.loads(prior.reacher.raw(prior.reacher.PRIOR_VALIDATION, prior.reacher.PRIOR_PLAN))
    used = set(prior.reacher.SCENARIOS) | set(old["case_seeds"])
    used.update(n for runs in earlier["case_seeds_by_task"].values() for n in runs)
    if len(set(CASES)) != 128 or set(CASES) & used:
        raise ValueError("Reacher replication cases overlap previous evaluated cases")
    models = {}
    for seed in old["optimizer_seeds"]:
        file = f"fixed_gain_seed{seed}.pt"
        payload = torch.load(io.BytesIO(prior.reacher.raw(SOURCE/file, completed["checkpoint_sha256"][file])),
                             map_location="cpu",weights_only=True)
        if (payload["seed"] != seed or payload["protocol_sha256"] != PRIOR_PROTOCOL
                or payload["config"] != old["residual_training"] or payload["kind"] != "reacher_fixed_gain_residual"):
            raise ValueError("Checkpoint metadata mismatch")
        model = FixedGainResidual(prior.FactorialConfig(**payload["config"]), scales)
        model.load_state_dict(payload["state_dict"],strict=True)
        if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
            raise ValueError("Nonfinite checkpoint")
        models[seed] = model.eval()
    receipt = json.loads(prior.reacher.raw(prior.reacher.TRAIN / "operator_train_reacher_receipt.json"))
    base_rmse = receipt["training_tracking_rmse"]
    if receipt["dataset_sha256"] != old["training_archive_sha256"] or not np.isfinite(base_rmse):
        raise ValueError("Invalid training-envelope reference")
    outer = robots._TEACHER_RMSE_LIMIT["reacher"]["nominal"]
    return old, completed["checkpoint_sha256"], robots, nominal, adaptive, models, base_rmse, outer


def update(phase, completed, *, begin=None, condition=None, force=False):
    if begin is not None:
        support.stage(phase,begin)
    total=support.STATUS["jobs_expected"]
    elapsed=time.perf_counter()-support.stage_start
    remaining=total-completed
    estimates=[v*remaining/total for v in ESTIMATE[phase]]
    if completed and elapsed>5:
        expected=elapsed*remaining/completed
        estimates=[.78*expected,1.4*expected]
    if phase!="paired_analysis":
        for later in tuple(ESTIMATE)[tuple(ESTIMATE).index(phase)+1:]:
            estimates=[v+w for v,w in zip(estimates,ESTIMATE[later],strict=True)]
    support.update(force=force or begin is not None,jobs_completed=completed,current_condition=condition,
                   total_eta_remaining_seconds_range=estimates)


def run(old, hashes, robots, nominal, adaptive, models, base_rmse, outer):
    total=len(DELAYS)*len(CASES)*(len(models)+1)
    update("prepare_inputs",0,begin=1)
    support.new_json("protocol.json", {
        "kind":"prospective_simulation_tracking_tolerance_replication","frozen_at_utc":support.now(),
        "prior_protocol_sha256":PRIOR_PROTOCOL,"prior_summary_sha256":PRIOR_SUMMARY,
        "code_sha256":{f:support.digest(HOME/f) for f in
                       ("run_reacher_margin.py","reacher_margin_stats.py")},
        "checkpoint_sha256":hashes,"optimizer_seeds":list(models),"case_seeds":CASES,
        "regime":"r_up","delays_ticks":DELAYS,"rollout_count":total,
        "controller":old["controller"],"adaptive_kf":old["adaptive_kf"],"timing":old["metric_window"],
        "sensor_noise_sd_rad":[old["sensor_noise_sd_rad"],
                               old["sensor_noise_sd_rad"]*old["r_up_noise_sd_multiplier"]],
        "metrics":old["metrics"],"analysis":stats.analysis_plan(**MARGINS),
        "engineering_threshold_basis":{
            "training_archive_tracking_rmse_m":base_rmse,
            "mean_post_shift_tracking_ceiling_m":MARGINS["tracking_ceiling_m"],
            "absolute_ceiling_basis":"5 mm rounded previously frozen training controller tracking scale. A new practical simulation target, not a hardware requirement.",
            "mean_post_shift_paired_excess_margin_m":MARGINS["tracking_margin_m"],
            "excess_margin_basis":"2% of the 5 mm simulation accuracy target, common to the three delay levels",
            "minimum_relative_effort_savings_pct":MARGINS["energy_min_reduction_pct"],
            "energy_basis":"20% minimum effort saving to reproduce a reduction of order 22%",
            "outer_per_scenario_whole_rmse_ceiling_m":outer,
            "outer_ceiling_basis":"Existing nominal-dynamics oracle feasibility guard, used descriptively as an absolute simulation envelope",
        },
        "new_fit":False,"hardware_started":False,
    })
    pin=support.digest(OUT/"protocol.json")
    support.update(force=True,protocol_sha256=pin,started_at=support.now())
    update("prepare_inputs",1)
    update("paired_reacher_feedback",0,begin=total)
    rows=[]
    sim=robots._Simulator(prior.reacher.TASK)
    try:
        with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as log:
            for delay in DELAYS:
                for case in CASES:
                    for seed in (None,*models):
                        arm=prior.KALMAN if seed is None else prior.RESIDUAL
                        row=prior.rollout(robots,sim,adaptive if seed is None else nominal,models.get(seed),
                                          "r_up",delay,case)
                        row.update(arm=arm,optimizer_seed=seed)
                        support.append(log,row)
                        rows.append(row)
                        update("paired_reacher_feedback",len(rows),
                               condition={"regime":"r_up","delay":delay,"case_seed":case,"arm":arm})
    finally:
        sim.close()
    update("paired_analysis",0,begin=1)
    analysis=stats.analyze(rows,CASES,tuple(models),**MARGINS)
    arms=(prior.RESIDUAL,prior.KALMAN)
    envelope={}
    for d in DELAYS:
        envelope[str(d)]={}
        for arm in arms:
            subset=[r for r in rows if r["delay"]==d and r["arm"]==arm]
            envelope[str(d)][arm]={"worst_whole_tracking_rmse_m":max(r["whole_tracking_rmse"] for r in subset),
                "count_above_existing_outer_ceiling":sum(r["whole_tracking_rmse"]>outer for r in subset),
                "count_above_new_post_shift_mean_target":sum(r["metrics"]["tracking_rmse"]>MARGINS["tracking_ceiling_m"] for r in subset)}
    analysis["descriptive_task_envelope"]=envelope
    support.new_json("analysis.json",analysis)
    failures=Counter(r["arm"] for r in rows if r["failed"])
    update("paired_analysis",1)
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"rollouts":len(rows),"paired_scenes":len(DELAYS)*len(CASES),
        "failure_counts":{arm:failures[arm] for arm in arms},"checks_passed":analysis["gates"]["passed"],
        "by_delay":analysis["gates"]["by_delay"],
        "result_sha256":{f:support.digest(OUT/f) for f in ("feedback.jsonl","analysis.json")}})
    support.update(force=True,status="completed",phase="complete",current_condition=None,
                   total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs=load()
    if args.verify_only:
        _,_,robots,nominal,adaptive,models,base,outer=inputs
        sim=robots._Simulator(prior.reacher.TASK)
        try:
            a=prior.rollout(robots,sim,adaptive,None,"r_up",4,8392101)
            b=prior.rollout(robots,sim,nominal,next(iter(models.values())),"r_up",4,8392101)
            if a["exogenous_sha256"]!=b["exogenous_sha256"] or a["failed"] or b["failed"]:
                raise RuntimeError("New code failed paired smoke test")
        finally:
            sim.close()
        print(json.dumps({"status":"ready","paired_scenes":len(DELAYS)*len(CASES),
                          "checkpoints":len(models),"archive_tracking_rmse_m":base,
                          "archived_outer_m":outer,"decision_thresholds":MARGINS}))
        return 0
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run(*inputs)
        except Exception as exc:
            traceback.print_exc()
            support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                           total_eta_remaining_seconds_range=None)
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
