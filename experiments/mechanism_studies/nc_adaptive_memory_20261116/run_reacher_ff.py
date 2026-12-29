"""Paired fast-reference Reacher test of acceleration feedforward."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
import time
import traceback

import run as support
import run_reacher_case as speed
from reacher_accel_ff import acceleration_ff_command, reference_accel_table
from reacher_case_audit import _reference_features
import reacher_ff_stats as stats


np, torch = support.np, support.torch
prior, margin = speed.prior, speed.margin
HOME = Path(__file__).resolve().parent
OUT = HOME / "runs" / "reacher_ff_20261116"
SOURCE = speed.OUT
SOURCE_PROTOCOL = "ced6c604b850917a553533156bcec758de2b82eb863974efe2c09f4a28b6e8d4"
SOURCE_SUMMARY = "adbae7bb1feac7c0f196ffb5a7d668416230df7b95cce8071e3bade05830e49d"
PD, FF = "pd", "pd_accel_ff"
CONTROLLERS = (PD, FF)
POOL = range(8393001, 8393513)
CASE_COUNT = 64
STAGES = {"prepare_inputs": (3,10), "truth_pd_trace": (3,10),
          "paired_reacher_feedback": (125,230), "paired_analysis": (2,10)}


def load():
    parent = json.loads(prior.reacher.raw(SOURCE / "protocol.json", SOURCE_PROTOCOL))
    summary = json.loads(prior.reacher.raw(SOURCE / "summary.json", SOURCE_SUMMARY))
    if (summary["status"]!="completed" or summary["protocol_sha256"]!=SOURCE_PROTOCOL
            or not summary["checks_passed"] or summary["selected_candidate"]!=.70):
        raise RuntimeError("Velocity denoising parent is incompatible")
    for file, digest in parent["code_sha256"].items():
        prior.reacher.raw(HOME/file,digest)
    inputs = margin.load()
    if parent["checkpoint_sha256"]!=inputs[1] or parent["controller"]!=inputs[0]["controller"]:
        raise RuntimeError("Controller or observer origin changed")
    speed.margin_protocol()
    text = prior.reacher.raw(SOURCE/"scene_metrics.csv",summary["result_sha256"]["scene_metrics.csv"]).decode("utf-8-sig")
    old = [r for r in csv.DictReader(io.StringIO(text)) if r["source"]=="replication"]
    historic = [r for r in old if r["delay_ticks"]=="2"]
    threshold = float(np.quantile([float(r["tip_reference_speed_rms_m_s"]) for r in historic],.75))
    tails = sorted({int(r["case_seed"]) for r in old
                    if r["kalman_above_5mm"]=="True" or int(r["fixed_fits_above_5mm"])})
    if len(historic)!=128 or len(tails)!=24 or not 0.<threshold<1.:
        raise ValueError("Historical fast-reference registry is incomplete")
    earlier = json.loads(prior.reacher.raw(prior.reacher.PRIOR_VALIDATION, prior.reacher.PRIOR_PLAN))
    occupied = set(margin.CASES) | set(prior.CASES) | set(prior.reacher.SCENARIOS)
    occupied.update(parent["fresh_evaluation_cases"])
    occupied.update(n for group in earlier["case_seeds_by_task"].values() for n in group)
    if set(POOL) & occupied:
        raise ValueError("Fresh screening namespace overlaps an earlier evaluation")
    return inputs, threshold, tails, summary["selected_candidate"]


def progress(phase, done, *, begin=None, condition=None, force=False):
    if begin is not None:
        support.stage(phase,begin)
    total=support.STATUS["jobs_expected"]
    elapsed=time.perf_counter()-support.stage_start
    remain=total-done
    window=[value*remain/total for value in STAGES[phase]]
    if done and elapsed>5.:
        prediction=elapsed*remain/done
        window=[.78*prediction,1.4*prediction]
    later=tuple(STAGES)[tuple(STAGES).index(phase)+1:]
    eta=[window[i]+sum(STAGES[p][i] for p in later) for i in range(2)]
    support.update(force=force or begin is not None,jobs_completed=done,current_condition=condition,
                   total_eta_remaining_seconds_range=eta)


def select_fast(robots, plant, threshold):
    registry={}
    for seed in POOL:
        plant.reset(robots._episode_stream(seed)[0])
        feature = _reference_features(plant)["tip_reference_speed_rms_m_s"]
        if feature>=threshold:
            registry[seed]=feature
            progress("prepare_inputs",len(registry),condition={"case_seed":seed})
            if len(registry)==CASE_COUNT:
                return registry
    raise RuntimeError("The prespecified screening bank contains too few fast trajectories")


class FeedforwardPlant:
    def __init__(self,plant,table):
        self.plant=plant
        self.table=table

    def __getattr__(self,name):
        return getattr(self.plant,name)

    def command(self,estimate,tick):
        return acceleration_ff_command(self.plant,estimate,tick,self.table)


class TrackingTrace(speed.DiagnosticSimulator):
    def reset(self,seed):
        super().reset(seed)
        self.tips=[]

    def step(self,command,next_tick):
        super().step(command,next_tick)
        self.tips.append(self.sim.data.xipos[self.sim.tip_id,:2].copy())


def lag_metrics(sim, record):
    result=speed.trace_metrics(sim,record)
    start=prior.reacher.SHIFT
    tips=np.asarray(sim.tips)[start:]
    times=np.arange(start+1,prior.reacher.HORIZON+1)
    ms=np.linspace(0.,160.,321)
    phase=(times[None,:,None] - ms[:,None,None]/(1000*sim.dt))*sim.dt*sim.angular_frequency+sim.phases
    q=np.array([0.,-.65])+sim.amplitudes*(np.sin(phase)+.18*np.sin(2*phase))
    l1,l2=sim.lengths
    ref=np.stack((l1*np.cos(q[:,:,0])+l2*np.cos(q.sum(axis=2)),
                  l1*np.sin(q[:,:,0])+l2*np.sin(q.sum(axis=2))),axis=2)
    mse=np.square(tips[None]-ref).sum(axis=-1).mean(axis=1)
    if not np.isclose(np.sqrt(mse[0])*1000,result["rmse_mm"],atol=1e-8):
        raise RuntimeError("Offline target at zero shift disagrees with simulator tracking")
    best=int(np.argmin(mse))
    result.update(best_reference_lag_ms=float(ms[best]),
                  rmse_after_offline_shift_mm=float(np.sqrt(mse[best])*1000),
                  mse_explained_by_shift_fraction=float(1.-mse[best]/mse[0]),
                  along_track_mse_fraction=(result["along_track_error_rms_mm"]/result["rmse_mm"])**2)
    return result


def build_tables(robots,plant,nominal_model,cases):
    tables={}
    for i,seed in enumerate(cases):
        plant.reset(robots._episode_stream(seed)[0])
        tables[seed]=reference_accel_table(plant,nominal_model,horizon=prior.reacher.HORIZON,verify_inertia=i==0)
    return tables


def truth_runs(robots, plant, local, nominal, tables, cases):
    progress("truth_pd_trace",0,begin=2*len(cases))
    trace=[]
    with (OUT/"truth_trace.jsonl").open("x",encoding="utf-8",buffering=1) as log:
        for scene in cases:
            for controller in CONTROLLERS:
                body=FeedforwardPlant(plant,tables[scene]) if controller==FF else plant
                wrapped=TrackingTrace(body,local,perfect_state=True,trace=True)
                row=prior.rollout(robots,wrapped,nominal,None,"r_up",2,scene)
                row.update(controller=controller,trace=lag_metrics(wrapped,row))
                trace.append(row)
                support.append(log,row)
                progress("truth_pd_trace",len(trace),condition={"case_seed":scene,"controller":controller})
    return trace


def paired_runs(robots,plant,local,nominal,adaptive,models,tables,cases,alpha):
    total=len(cases)*len(margin.DELAYS)*len(CONTROLLERS)*(len(models)+1)
    progress("paired_reacher_feedback",0,begin=total)
    rows=[]
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as log:
        for delay in margin.DELAYS:
            for scene in cases:
                for controller in CONTROLLERS:
                    core=FeedforwardPlant(plant,tables[scene]) if controller==FF else plant
                    for optimizer in (None,*models):
                        arm=prior.KALMAN if optimizer is None else prior.RESIDUAL
                        body=core if optimizer is None else speed.DiagnosticSimulator(core,local,retention=alpha)
                        row=prior.rollout(robots,body,adaptive if optimizer is None else nominal,models.get(optimizer),
                                          "r_up",delay,scene)
                        row.update(controller=controller,optimizer_seed=optimizer,arm=arm)
                        rows.append(row)
                        support.append(log,row)
                        progress("paired_reacher_feedback",len(rows),
                                 condition={"delay":delay,"case_seed":scene,"controller":controller,"arm":arm})
    return rows


def run(inputs,threshold,truth_cases,alpha):
    old,hashes,robots,nominal,adaptive,models,_,_=inputs
    plant=robots._Simulator(prior.reacher.TASK)
    detached=robots._Simulator(prior.reacher.TASK)
    try:
        progress("prepare_inputs",0,begin=CASE_COUNT)
        fast=select_fast(robots,plant,threshold)
        cases=tuple(fast)
        local=robots.nominal_local_model(prior.reacher.TASK)
        support.new_json("protocol.json",{
            "kind":"reacher_r_up_fast_reference_acceleration_feedforward", "created_at_utc":support.now(),
            "source_denoising_protocol_sha256":SOURCE_PROTOCOL,"source_denoising_summary_sha256":SOURCE_SUMMARY,
            "checkpoint_sha256":hashes,"velocity_innovation_retention":alpha,
            "code_sha256":{f:support.digest(HOME/f) for f in ("run_reacher_ff.py","reacher_ff_stats.py","reacher_accel_ff.py",
                                                            "run_reacher_case.py","reacher_case_audit.py")},
            "design":{"controllers":CONTROLLERS,"shared_original_PD":old["controller"],
                      "added_feedforward":"tau_ff = M_nominal(q_ref)[:2,:2] * qdd_ref; single shared clip after combining",
                      "allowed_online_inputs":"reference q/v/acceleration; fixed nominal model; own causal observer state",
                      "simulate_truth_as_controller_input_for_diagnostic_only":True,
                      "truth_cases":"Known previously exceeding cases (ascertained descriptive); both controllers at 40 ms",
                      "lag_diagnostic":"Offline nonnegative reference shifts 0..160 ms by .5 ms, same 90 post-shift ticks",
                      "evaluation_selection":"First 64 candidate seeds meeting previous reference-speed P75. Uses only reference kinematics.",
                      "pool":[POOL.start,POOL.stop-1],"minimum_reference_tip_speed_rms_m_s":threshold,
                      "r_up_measurement_sd_rad":[.001,.003],"delays_ticks":margin.DELAYS,
                      "torque_cost":"post-shift squared applied total torque integral, includes feedforward"},
            "truth_case_seeds":truth_cases,"fresh_fast_case_speed_rms_m_s":fast,
            "optimizer_seeds":list(models),"analysis":stats.analysis_plan(thresholds=margin.MARGINS),
        })
        pin=support.digest(OUT/"protocol.json")
        support.update(force=True,protocol_sha256=pin,started_at=support.now())
        tables=build_tables(robots,plant,detached,(*truth_cases,*cases))
        trace=truth_runs(robots,plant,local,nominal,tables,truth_cases)
        truth=stats.analyze_truth(trace,truth_cases)
        support.new_json("truth_analysis.json",truth)
        rows=paired_runs(robots,plant,local,nominal,adaptive,models,tables,cases,alpha)
    finally:
        plant.close()
        detached.close()
    progress("paired_analysis",0,begin=1)
    a=stats.analyze(rows,cases,tuple(models),thresholds=margin.MARGINS)
    support.new_json("analysis.json",a)
    failures=Counter(f"{r['controller']}/{r['arm']}" for r in rows if r["failed"])
    names=("truth_trace.jsonl","truth_analysis.json","feedback.jsonl","analysis.json")
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"truth_rollouts":len(trace),"rollouts":len(rows),
        "paired_scenes":len(cases)*len(margin.DELAYS),"fast_case_count":len(cases),
        "checks_passed":a["gates"]["passed"],"failure_counts":dict(failures),
        "result_sha256":{f:support.digest(OUT/f) for f in names}})
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,
                   current_condition=None,total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data=load()
    if args.verify_only:
        inputs,threshold,truth_cases,alpha=data
        _,_,robots,nominal,_,models,_,_=inputs
        plant=robots._Simulator(prior.reacher.TASK)
        scratch=robots._Simulator(prior.reacher.TASK)
        try:
            scene=8393901
            local=robots.nominal_local_model(prior.reacher.TASK)
            tables=build_tables(robots,plant,scratch,(scene,))
            wrapper=TrackingTrace(FeedforwardPlant(plant,tables[scene]),local,perfect_state=True,trace=True)
            row=prior.rollout(robots,wrapper,nominal,None,"r_up",2,scene)
            trace=lag_metrics(wrapper,row)
            base=prior.rollout(robots,plant,nominal,None,"r_up",2,scene)
            if base["exogenous_sha256"]!=row["exogenous_sha256"] or base["failed"] or row["failed"]:
                raise RuntimeError("Feedforward pairing smoke test failed")
        finally:
            plant.close()
            scratch.close()
        print(json.dumps({"status":"ready","truth_cases":len(truth_cases),"fast_cases":CASE_COUNT,
                          "speed_threshold":threshold,"smoke":trace,"denoising_retention":alpha}))
        return 0
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run(*data)
        except Exception as exc:
            traceback.print_exc()
            support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                           total_eta_remaining_seconds_range=None)
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
