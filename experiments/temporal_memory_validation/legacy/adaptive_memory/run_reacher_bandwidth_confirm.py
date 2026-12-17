"""Fresh, single-point confirmation after the exploratory bandwidth scan."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import json
from multiprocessing import get_context
from pathlib import Path
import time
import traceback

import run_reacher_bandwidth as scan


support,bench,margin,prior=scan.support,scan.bench,scan.margin,scan.prior
OUT=Path(__file__).resolve().parent/"runs"/"reacher_bandwidth_confirm_20261116"
SOURCE=scan.OUT
SOURCE_PIN="d78fada5d64bbefed81b8f15f25da96189200f4a985f25c01e93b849f1008320"
PROFILE="encoder14_tau_0.5ms"
ONE_PROF={PROFILE:scan.PROFILES[PROFILE]}
CASE_COUNT=144
POOL=range(8421001,8422501)
ORIGINAL_INIT=scan.initialize


def initialize(cases,pin):
    scan.OUT=OUT
    scan.PROFILES=ONE_PROF
    ORIGINAL_INIT(cases,pin)


def run():
    cfg,pin_parent,threshold,alpha=scan.load()
    _,hashes,robots,_,_,models,_,_=cfg
    parent=json.loads(prior.reacher.raw(SOURCE/"protocol.json",SOURCE_PIN))
    summary=json.loads(prior.reacher.raw(SOURCE/"summary.json"))
    outcomes=json.loads(prior.reacher.raw(SOURCE/"analysis.json",summary["result_sha256"]["analysis.json"]))
    if (summary["status"]!="completed" or summary["protocol_sha256"]!=SOURCE_PIN
            or parent["profiles"][PROFILE]!=ONE_PROF[PROFILE] or not outcomes["scan"][PROFILE]["point_estimates_passed"]):
        raise RuntimeError("A complete exploratory lock with the eligible candidate is required")
    if set(POOL)&(set(scan.POOL)|set(bench.POOL)|set(scan.ff.POOL)|{int(x) for x in parent["fresh_fast_seed_speed_rms_m_s"]}):
        raise RuntimeError("Confirmation seeds overlap the scan or an earlier bank")
    scan.OUT=OUT
    scan.POOL=POOL
    scan.CASE_COUNT=CASE_COUNT
    scan.STAGES={"prep":(1,5),"commissioning":(1,4),"bandwidth_rollouts":(55,115),"paired_analysis":(1,4)}
    plant=robots._Simulator(prior.reacher.TASK)
    try:
        scan.status("prep",0,begin=CASE_COUNT)
        cases=tuple(scan.select_fast(robots,plant,threshold))
        support.new_json("protocol.json",{
            "kind":"prospective_fresh_confirm_14bit_0p5ms","created_at_utc":support.now(),
            "source_scan_protocol_sha256":SOURCE_PIN,"source_scan_analysis_sha256":summary["result_sha256"]["analysis.json"],
            "candidate_selection":"0.5 ms frozen from scan before generating any outcome on the new scenes",
            "profile":ONE_PROF,"case_seeds":cases,"optimizer_seeds":list(models),
            "checkpoint_sha256":hashes,"code_sha256":{
                f:support.digest(Path(__file__).resolve().parent/f) for f in
                ("run_reacher_bandwidth_confirm.py","run_reacher_bandwidth.py","run_reacher_bench.py","reacher_margin_stats.py")},
            "controller":parent["controller"],"feedforward":parent["feedforward"],"velocity_innovation_retention":alpha,
            "reference_tip_speed_cutoff_m_s":threshold,"delays_ticks":margin.DELAYS,"r_up_noise_sd_rad":[.001,.003],
            "analysis":margin.stats.analysis_plan(**margin.MARGINS),"physical_hardware_run":False})
        frozen=support.digest(OUT/"protocol.json")
        support.update(force=True,protocol_sha256=frozen,started_at=support.now())
        scan.status("commissioning",0,begin=1)
        verification=scan.calibrate(robots,plant,cases)
        support.new_json("virtual_commissioning.json",verification)
        scan.status("commissioning",1)
    finally:
        plant.close()
    methods=(None,*models)
    total=len(cases)*len(margin.DELAYS)*len(methods)
    chunks=[cases[i:i+scan.CHUNK_SIZE] for i in range(0,len(cases),scan.CHUNK_SIZE)]
    tasks=[(delay,chunk) for delay in margin.DELAYS for chunk in chunks]
    tracker={PROFILE:{"completed":0,"expected":total,"tau_ms":.5,"encoder_bits":14}}
    scan.status("bandwidth_rollouts",0,begin=total,profile_progress=tracker)
    rows=[]
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as log, ProcessPoolExecutor(
            max_workers=scan.WORKERS,mp_context=get_context("spawn"),initializer=initialize,initargs=(cases,frozen)) as pool:
        futures={pool.submit(scan.simulate,PROFILE,delay,chunk):(delay,chunk) for delay,chunk in tasks}
        for future in as_completed(futures):
            delay,chunk=futures[future]
            result=future.result()
            if len(result)!=len(chunk)*len(methods) or any(r["profile"]!=PROFILE or r["delay"]!=delay for r in result):
                raise RuntimeError("Confirmation batch mismatch")
            for row in result:
                support.append(log,row)
            rows.extend(result)
            tracker[PROFILE]["completed"]=len(rows)
            scan.status("bandwidth_rollouts",len(rows),condition={"delay":delay,"tau_ms":.5,"encoder_bits":14,"profile":PROFILE},
                        profile_progress=tracker)
    scan.status("paired_analysis",0,begin=1)
    result=margin.stats.analyze(rows,cases,tuple(models),**margin.MARGINS)
    support.new_json("analysis.json",result)
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":frozen,"rollouts":len(rows),"paired_scenes":len(cases)*len(margin.DELAYS),
        "checks_passed":result["gates"]["passed"],
        "failure_counts":{arm:sum(r["failed"] for r in rows if r["arm"]==arm) for arm in (prior.RESIDUAL,prior.KALMAN)},
        "result_sha256":{f:support.digest(OUT/f) for f in ("feedback.jsonl","analysis.json","virtual_commissioning.json")}})
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,current_condition=None,
                   total_eta_remaining_seconds_range=None)


def main():
    scan.one_thread()
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run()
        except Exception as exc:
            traceback.print_exc()
            support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                           total_eta_remaining_seconds_range=None)
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
