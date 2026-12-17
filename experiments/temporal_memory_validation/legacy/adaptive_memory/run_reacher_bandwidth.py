"""Locked virtual Reacher actuator-bandwidth sweep and encoder ablation."""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from collections import Counter
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time
import traceback

import run as support
import run_reacher_bench as bench
import reacher_bandwidth_stats as stats


np,torch=bench.np,bench.torch
ff,prior,margin=bench.ff,bench.prior,bench.margin
HOME=Path(__file__).resolve().parent
OUT=HOME/"runs"/"reacher_bandwidth_20261116"
PLAN_PIN="2037f60cdac201b41c42e4ff37a3adc8055b61b4fd20695432a5f27d9f3be317"
SUMMARY_PIN="e8b16b8219066d1a0101420993ffbabe86d1d3f25f054fc3fb419e879320219e"
TAU_MS=(0.,.25,.50,1.,1.5,2.,3.,5.,7.5,10.,15.,20.)
PROFILES={f"encoder14_tau_{ms:g}ms":{"encoder_counts":16384,"actuator_lag_seconds":ms/1000} for ms in TAU_MS}
PROFILES.update({f"encoder_ideal_tau_{ms:g}ms":{"encoder_counts":None,"actuator_lag_seconds":ms/1000}
                 for ms in (0.,10.)})
POOL=range(8412001,8412513)
CASE_COUNT=48
WORKERS=6
CHUNK_SIZE=8
STAGES={"prep":(4,12),"commissioning":(1,6),"bandwidth_rollouts":(200,420),"paired_analysis":(8,65)}
CONTEXT=None


def load():
    data,parent,cutoff,alpha=bench.load()
    plan=json.loads(prior.reacher.raw(bench.OUT/"protocol.json",PLAN_PIN))
    summary=json.loads(prior.reacher.raw(bench.OUT/"summary.json",SUMMARY_PIN))
    if (summary["status"]!="completed" or summary["protocol_sha256"]!=PLAN_PIN
            or plan["analysis"]!=margin.stats.analysis_plan(**margin.MARGINS)
            or plan["checkpoint_sha256"]!=data[1] or plan["controller"]!=parent["design"]["shared_original_PD"]
            or plan["velocity_innovation_retention"]!=alpha):
        raise RuntimeError("Prior virtual bench plan or scope changed")
    for name,digest in plan["code_sha256"].items():
        prior.reacher.raw(HOME/name,digest)
    previous=set(ff.POOL)|set(bench.POOL)
    earlier=json.loads(prior.reacher.raw(prior.reacher.PRIOR_VALIDATION,prior.reacher.PRIOR_PLAN))
    previous.update(n for group in earlier["case_seeds_by_task"].values() for n in group)
    if set(POOL)&previous:
        raise RuntimeError("New trajectory namespace overlaps an earlier evaluation")
    return data,plan,cutoff,alpha


def one_thread():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def status(phase,done,*,begin=None,condition=None,profile_progress=None):
    if begin is not None:
        support.stage(phase,begin)
    total=support.STATUS["jobs_expected"]
    elapsed=time.perf_counter()-support.stage_start
    left=total-done
    estimate=[value*left/total for value in STAGES[phase]]
    if done and elapsed>7.:
        speed=elapsed*left/done
        estimate=[.80*speed,1.40*speed]
    later=tuple(STAGES)[tuple(STAGES).index(phase)+1:]
    estimate=[estimate[i]+sum(STAGES[p][i] for p in later) for i in range(2)]
    fields={"jobs_completed":done,"current_condition":condition,"total_eta_remaining_seconds_range":estimate}
    if profile_progress is not None:
        fields["profile_progress"]=profile_progress
    support.update(force=begin is not None,**fields)


def select_fast(robots,plant,cutoff):
    accepted={}
    for seed in POOL:
        plant.reset(robots._episode_stream(seed)[0])
        speed=ff._reference_features(plant)["tip_reference_speed_rms_m_s"]
        if speed>=cutoff:
            accepted[seed]=speed
            status("prep",len(accepted),condition={"case_seed":seed})
            if len(accepted)==CASE_COUNT:
                return accepted
    raise ValueError("Too few fast references in fixed bank")


def calibrate(robots,plant,scenes):
    result=bench.verify_chain(robots,plant,scenes)
    response={}
    for ms in TAU_MS:
        tau=ms/1000
        if tau==0.:
            response[str(ms)]={"declared_tau_ms":ms,"fit_tau_ms":0.,"bandwidth_hz":None}
            continue
        step=min(tau/16,.0005)
        motor=bench.FirstOrderActuator(step,tau,plant.limit,interval_average=True)
        traces=[]
        for tick in range(1,int(5*tau/step)+1):
            motor.step(np.ones(2))
            traces.append((tick*step,float(motor.boundary_torque[0])))
        stamp,rise=np.asarray(traces).T
        fit=-1./np.polyfit(stamp,np.log1p(-rise),1)[0]
        if not np.isclose(fit,tau,rtol=1e-10,atol=1e-13):
            raise RuntimeError("Synthetic step-response fit did not recover the registered actuator pole")
        response[str(ms)]={"declared_tau_ms":ms,"fit_tau_ms":fit*1000,"synthetic_sample_period_ms":step*1000,
                           "bandwidth_hz":1./(math.tau*fit),"step_tail_end":float(rise[-1])}
    result.update(actuator_components=response,
                  procedure="software step response, no externally calibrated actuator or torque transducer",
                  profile_test="one-pole interval mean used by plant, fast virtual telemetry independently verifies boundary pole")
    return result


def initialize(cases,lock_sha):
    global CONTEXT
    one_thread()
    if support.digest(OUT/"protocol.json")!=lock_sha:
        raise RuntimeError("Worker received a changing protocol")
    data,_,_,alpha=load()
    _,_,robots,nominal,adaptive,models,_,_=data
    plant=robots._Simulator(prior.reacher.TASK)
    detached=robots._Simulator(prior.reacher.TASK)
    try:
        tables=ff.build_tables(robots,plant,detached,cases)
    finally:
        detached.close()
    atexit.register(plant.close)
    local=robots.nominal_local_model(prior.reacher.TASK)
    bench.PROFILES=PROFILES
    CONTEXT=(robots,plant,nominal,adaptive,models,tables,local,alpha)


def simulate(profile,delay,scenes):
    robots,plant,nominal,adaptive,models,tables,local,alpha=CONTEXT
    rows=[]
    for scene in scenes:
        for optimizer in (None,*models):
            observer=adaptive if optimizer is None else nominal
            row=bench.rollout(robots,plant,observer,models.get(optimizer),tables[scene],local,profile,alpha,delay,scene)
            row.update(optimizer_seed=optimizer,arm=prior.KALMAN if optimizer is None else prior.RESIDUAL)
            rows.append(row)
    return rows


def sweep(cases,optimizers,lock_sha):
    scenes=tuple(cases)
    chunks=[scenes[i:i+CHUNK_SIZE] for i in range(0,len(scenes),CHUNK_SIZE)]
    tasks=[(profile,delay,chunk) for profile in PROFILES for delay in margin.DELAYS for chunk in chunks]
    rows=[]
    each=len(scenes)*len(margin.DELAYS)*(len(optimizers)+1)
    progress={
        p:{"completed":0,"expected":each,"tau_ms":s["actuator_lag_seconds"]*1000,
           "encoder_bits":14 if s["encoder_counts"] else None} for p,s in PROFILES.items()}
    total=len(PROFILES)*each
    status("bandwidth_rollouts",0,begin=total,profile_progress=progress)
    seen={}
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as log, \
        ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context("spawn"),
                            initializer=initialize,initargs=(scenes,lock_sha)) as pool:
        running={pool.submit(simulate,*task):task for task in tasks}
        for future in as_completed(running):
            name,delay,chunk=running[future]
            batch=future.result()
            expected={(seed,optimizer) for seed in chunk for optimizer in (None,*optimizers)}
            if (len(batch)!=len(expected) or expected!={(r["case_seed"],r["optimizer_seed"]) for r in batch}
                    or any(r["profile"]!=name or r["delay"]!=delay for r in batch)):
                raise RuntimeError("Worker returned an incomplete or wrong batch")
            for row in batch:
                key=(delay,row["case_seed"])
                if seen.setdefault(key,row["exogenous_sha256"])!=row["exogenous_sha256"]:
                    raise RuntimeError("Pairing or exogenous payload differs among profiles and arms")
                support.append(log,row)
            rows.extend(batch)
            progress[name]["completed"]+=len(batch)
            status("bandwidth_rollouts",len(rows),condition={"profile":name,"delay":delay,
                "case_seed":chunk[-1],"tau_ms":progress[name]["tau_ms"],"encoder_bits":progress[name]["encoder_bits"]},
                profile_progress=progress)
    if len(rows)!=total:
        raise RuntimeError("Sweep census mismatch")
    return rows


def run(data,parent,cutoff,alpha):
    _,checkpoints,robots,_,_,models,_,_=data
    plant=robots._Simulator(prior.reacher.TASK)
    try:
        status("prep",0,begin=CASE_COUNT)
        cases=select_fast(robots,plant,cutoff)
        support.new_json("protocol.json",{
            "kind":"virtual_2R_encoder_actuator_ablation_and_bandwidth","frozen_at_utc":support.now(),
            "source_virtual_bench_protocol_sha256":PLAN_PIN,"source_virtual_bench_summary_sha256":SUMMARY_PIN,
            "code_sha256":{f:support.digest(HOME/f) for f in ("run_reacher_bandwidth.py","reacher_bandwidth_stats.py",
               "run_reacher_bench.py","reacher_virtual_bench.py","reacher_margin_stats.py")},
            "checkpoint_sha256":checkpoints,"optimizer_seeds":list(models),"fresh_fast_seed_speed_rms_m_s":cases,
            "case_selection":"first 48 seeds satisfying frozen parent reference tip velocity RMS cutoff",
            "reference_tip_speed_cutoff_m_s":cutoff,"delays_ticks":margin.DELAYS,"r_up_noise_sd_rad":[.001,.003],
            "controller":parent["controller"],"feedforward":parent["feedforward"],
            "velocity_innovation_retention":alpha,"analysis":stats.analysis_plan(PROFILES,thresholds=margin.MARGINS),
            "actuator_interface":"frozen parent exact interval mean torque held across each 20 ms MuJoCo interval",
            "profiles":PROFILES,"grid_rule":"finite grid, slower untested or noncontiguous profiles not eligible",
            "worker_count":WORKERS,"physical_hardware_run":False,
        })
        pin=support.digest(OUT/"protocol.json")
        support.update(force=True,protocol_sha256=pin,started_at=support.now())
        status("commissioning",0,begin=1)
        report=calibrate(robots,plant,tuple(cases))
        support.new_json("virtual_commissioning.json",report)
        status("commissioning",1)
    finally:
        plant.close()
    rows=sweep(tuple(cases),tuple(models),pin)
    status("paired_analysis",0,begin=1)
    results=stats.analyze(rows,tuple(cases),tuple(models),PROFILES,thresholds=margin.MARGINS)
    support.new_json("analysis.json",results)
    bandwidth=results["bandwidth_range"]
    failures=Counter(r["profile"] for r in rows if r["failed"])
    names=("feedback.jsonl","analysis.json","virtual_commissioning.json")
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"rollouts":len(rows),"paired_scenes":len(cases)*len(margin.DELAYS),
        "profiles":len(PROFILES),"checks_passed":bool(bandwidth["passing_tau_ms"]),"bandwidth_range":bandwidth,
        "failure_counts":dict(failures),"result_sha256":{f:support.digest(OUT/f) for f in names}})
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,
                   current_condition=None,total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    one_thread()
    inputs=load()
    if args.verify_only:
        data,_,cutoff,alpha=inputs
        _,_,robots,nominal,_,models,_,_=data
        plant=robots._Simulator(prior.reacher.TASK)
        detached=robots._Simulator(prior.reacher.TASK)
        try:
            seed=8412901
            table=ff.build_tables(robots,plant,detached,(seed,))[seed]
            local=robots.nominal_local_model(prior.reacher.TASK)
            cfg=calibrate(robots,plant,(seed,))
            model=next(iter(models.values()))
            bench.PROFILES=PROFILES
            proof=[bench.rollout(robots,plant,nominal,model,table,local,p,alpha,2,seed) for p in
                   ("encoder14_tau_0ms","encoder14_tau_20ms")]
            if len({r["exogenous_sha256"] for r in proof})!=1 or any(r["failed"] for r in proof):
                raise RuntimeError("End-point smoke pair failed")
            stats.analysis_plan(PROFILES,thresholds=margin.MARGINS)
        finally:
            detached.close()
            plant.close()
        print(json.dumps({"status":"ready","profiles":len(PROFILES),"fast_cases":CASE_COUNT,
            "rollouts":len(PROFILES)*len(margin.DELAYS)*CASE_COUNT*(len(models)+1),
            "workers":WORKERS,"calibrated_tau_count":len(cfg["actuator_components"]),"speed_cutoff":cutoff}))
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
