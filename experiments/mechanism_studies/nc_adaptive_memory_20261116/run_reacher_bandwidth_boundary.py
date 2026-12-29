"""Independently test 1.0 ms, followed by the one prespecified boundary branch."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time
import traceback

import run_reacher_bandwidth as scan


support, bench, margin, prior = scan.support, scan.bench, scan.margin, scan.prior
HOME = Path(__file__).resolve().parent
OUT = HOME / "runs" / "reacher_bandwidth_boundary_20261117"
CONFIRM = HOME / "runs" / "reacher_bandwidth_confirm_20261116"
CONFIRM_PROTOCOL = "7cf85af0a5548574ff22a4a6ceafbc0c137ed4f113fd27d114bb3c06b96352c9"
CONFIRM_SUMMARY = "d50bd68e6978da25875c1730bc4bf6b45245489d6a880525154eb232d1c24eae"
DOC = HOME / "Reacher_2R_Commissioning.md"
HEADING = "## 本轮仿真的装调参考点"
CASE_COUNT = 192
FIRST_POOL = range(8431001, 8433001)
SECOND_POOL = range(8434001, 8436001)
FIRST_MS, PASS_MS, FAIL_MS = 1.0, 1.25, .75
PROFILES = {f"encoder14_tau_{value:g}ms": {"encoder_counts": 16384, "actuator_lag_seconds": value / 1000}
            for value in (FIRST_MS, PASS_MS, FAIL_MS)}
STAGES = {"prep": (1, 7), "commissioning": (1, 5), "initial_1ms": (100, 260),
          "first_analysis": (1, 5), "branch_rollouts": (100, 260), "paired_analysis": (1, 5)}


def profile(value):
    return f"encoder14_tau_{value:g}ms"


def load():
    inputs, parent, cutoff, alpha = scan.load()
    protocol = json.loads(prior.reacher.raw(CONFIRM / "protocol.json", CONFIRM_PROTOCOL))
    summary = json.loads(prior.reacher.raw(CONFIRM / "summary.json", CONFIRM_SUMMARY))
    result = json.loads(prior.reacher.raw(CONFIRM / "analysis.json", summary["result_sha256"]["analysis.json"]))
    if (summary["status"] != "completed" or summary["protocol_sha256"] != CONFIRM_PROTOCOL
            or not summary["checks_passed"] or not result["gates"]["passed"]
            or protocol["analysis"] != margin.stats.analysis_plan(**margin.MARGINS)
            or protocol["checkpoint_sha256"] != inputs[1]
            or protocol["controller"] != parent["controller"]
            or protocol["feedforward"] != parent["feedforward"]
            or protocol["velocity_innovation_retention"] != alpha
            or protocol["profile"]["encoder14_tau_0.5ms"]["actuator_lag_seconds"] != .0005):
        raise RuntimeError("Prior 0.5 ms confirmation or controller lock differs")
    discovery = json.loads(prior.reacher.raw(scan.OUT / "protocol.json",
                                            protocol["source_scan_protocol_sha256"]))
    occupied = set(protocol["case_seeds"]) | {int(k) for k in discovery["fresh_fast_seed_speed_rms_m_s"]}
    occupied.update(scan.POOL)
    occupied.update(bench.POOL)
    earlier = json.loads(prior.reacher.raw(prior.reacher.PRIOR_VALIDATION, prior.reacher.PRIOR_PLAN))
    occupied.update(n for group in earlier["case_seeds_by_task"].values() for n in group)
    first, second = set(FIRST_POOL), set(SECOND_POOL)
    if first & second or (first | second) & occupied:
        raise RuntimeError("Fresh scenario namespaces overlap")
    return inputs, parent, cutoff, alpha


def status(phase, done, *, begin=None, condition=None, **metadata):
    if begin is not None:
        support.stage(phase, begin)
    n = support.STATUS["jobs_expected"]
    t = time.perf_counter() - support.stage_start
    left = n - done
    estimate = [x * left / n for x in STAGES[phase]]
    if done and t > 6:
        estimate = [.8*t*left/done, 1.4*t*left/done]
    for stage in tuple(STAGES)[tuple(STAGES).index(phase)+1:]:
        estimate = [x+y for x, y in zip(estimate, STAGES[stage], strict=True)]
    support.update(force=begin is not None, jobs_completed=done, current_condition=condition,
                   total_eta_remaining_seconds_range=estimate, **metadata)


def bank(robots, plant, cutoff, pool, offset):
    cases = {}
    for seed in pool:
        plant.reset(robots._episode_stream(seed)[0])
        speed = scan.ff._reference_features(plant)["tip_reference_speed_rms_m_s"]
        if speed >= cutoff:
            cases[seed] = speed
            status("prep", offset + len(cases), condition={"case_seed": seed})
            if len(cases) == CASE_COUNT:
                return cases
    raise RuntimeError("The frozen seed bank did not contain enough fast references")


def init_worker(cases, pin):
    scan.OUT = OUT
    scan.PROFILES = PROFILES
    scan.initialize(cases, pin)


def paired(pool, cases, optimizers, tau, stage, name, **metadata):
    expected = len(cases) * len(margin.DELAYS) * (1 + len(optimizers))
    status(stage, 0, begin=expected, **metadata)
    chunks = [cases[i:i+scan.CHUNK_SIZE] for i in range(0, len(cases), scan.CHUNK_SIZE)]
    tasks = [(delay, chunk) for delay in margin.DELAYS for chunk in chunks]
    jobs = {pool.submit(scan.simulate, profile(tau), delay, chunk): (delay, chunk) for delay, chunk in tasks}
    rows = []
    with (OUT / name).open("x", encoding="utf-8", buffering=1) as log:
        for future in as_completed(jobs):
            delay, chunk = jobs[future]
            records = future.result()
            needed = {(seed, optimizer) for seed in chunk for optimizer in (None, *optimizers)}
            if (len(records) != len(needed) or {(r["case_seed"], r["optimizer_seed"]) for r in records} != needed
                    or any(r["profile"] != profile(tau) or r["delay"] != delay for r in records)):
                raise RuntimeError("Incomplete paired batch")
            for row in records:
                support.append(log, row)
            rows.extend(records)
            status(stage, len(rows), condition={"delay": delay, "tau_ms": tau, "encoder_bits": 14,
                                              "profile": profile(tau), "case_seed": chunk[-1]}, **metadata)
    if len(rows) != expected:
        raise RuntimeError("Paired stage census differs from lock")
    return rows


def decision_row(tau, rows, result):
    passed = result["gates"]["passed"]
    return {"tau_ms": tau, "equivalent_bandwidth_hz": 1000 / (math.tau * tau),
            "passed": passed, "rollouts": len(rows),
            "by_delay": {str(delay): {
                "tracking_rmse_fixed_mm": 1000*result["by_condition"][f"r_up_delay_{delay}"]["tracking_rmse"]
                    [prior.RESIDUAL]["estimate"],
                "effort_reduction_pct": result["by_condition"][f"r_up_delay_{delay}"]["control_energy"]
                    ["energy_reduction_pct"]["estimate"],
                "effort_reduction_lower_pct": result["gates"]["by_delay"][str(delay)]["energy_reduction"]["bound"],
                "passed": result["gates"]["by_delay"][str(delay)]["passed"],
            } for delay in margin.DELAYS},
            "failed_rollouts": sum(r["failed"] for r in rows),
            "saturation_ticks": sum(r["requested_limit_ticks"] + r["applied_limit_ticks"] for r in rows),
            "above_5mm_rollouts": sum(r["metrics"]["tracking_rmse"] > .005 for r in rows)}


def update_doc(original, first, second, confirmed):
    parent, separator, _ = original.partition(HEADING)
    if not separator or original.count(HEADING) != 1:
        raise ValueError("Commissioning document heading is ambiguous")
    first_ms, second_ms = first["tau_ms"], second["tau_ms"]
    hz = 1000 / (math.tau * confirmed)
    pick = next((x for x in (second, first) if x["passed"] and x["tau_ms"] == confirmed), None)
    lowers = [pick["by_delay"][str(delay)]["effort_reduction_lower_pct"] for delay in margin.DELAYS] if pick else [22.96,24.70,25.39]
    bandwidth = f"**{confirmed:g} ms（约 {hz:.1f} Hz）**"
    counterpoints = "、".join(f"{v:.2f}%" for v in lowers)
    state = lambda row: "通过" if row["passed"] else "未过原判据"
    if first["passed"] and second["passed"]:
        boundary = "本次两个格点均通过，较慢方向的统计边界仍待确认。1.5 ms 的上一轮扫描点估计可作为后续比较参考。"
    else:
        failed = second_ms if first["passed"] else (first_ms if second["passed"] else second_ms)
        boundary = f"当前由通过格点 **{confirmed:g} ms** 和相邻复验未过点 **{failed:g} ms** 夹住。中间区间尚待验证。"
    text = (
        f"{HEADING}\n\n"
        f"2026-11-17 的独立复验使用两套互不重叠的新快轨迹，每套 {CASE_COUNT} 条。"
        f"1.0 ms {state(first)}，自动转至 {second_ms:g} ms 并{state(second)}。"
        f"当前较慢的已验证力矩响应点为 {bandwidth}。"
        f"在 0、40、80 ms 附加观测延迟下，施加力矩代价降幅校正下界依次为 {counterpoints}。{boundary}\n\n"
        "现场优先测两轴在实际负载下的输出力矩响应，分别记录时间常数、纯延时、稳态增益和随负载变化。"
        f"用 {confirmed:g} ms 估算计量分辨能力。以每个时间常数 10 个样本作为装调目标，对应采样率约 "
        f"{10/confirmed:.1f} kHz，并按两轴中的更快瞬态和采集链自身带宽留出余量。"
        "等效带宽对应一阶执行器模型。50 Hz 任务外环、附加包延迟和台架实际频响单独核验。"
        "实机按原跟踪容差和实测输出力矩判据评估。\n\n"
        "[独立边界复验](runs/reacher_bandwidth_boundary_20261117/summary.json) · "
        "[原扫描](runs/reacher_bandwidth_20261116/analysis.json) · "
        "[0.5 ms 复验](runs/reacher_bandwidth_confirm_20261116/analysis.json)\n"
    )
    with (OUT / "commissioning_update.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(parent + text)
    if DOC.read_bytes().decode("utf-8") != original:
        return False
    temp = DOC.with_name(".Reacher_2R_Commissioning.boundary.tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(parent + text)
    temp.replace(DOC)
    return True


def run(data, parent, cutoff, alpha):
    _, checkpoint_hashes, robots, _, _, models, _, _ = data
    original = DOC.read_bytes().decode("utf-8")
    plant = robots._Simulator(prior.reacher.TASK)
    try:
        status("prep", 0, begin=2*CASE_COUNT)
        first_bank = bank(robots, plant, cutoff, FIRST_POOL, 0)
        second_bank = bank(robots, plant, cutoff, SECOND_POOL, CASE_COUNT)
        support.new_json("protocol.json", {
            "kind": "independent_reacher_1ms_with_prespecified_branch",
            "frozen_at_utc": support.now(), "prior_confirm_protocol_sha256": CONFIRM_PROTOCOL,
            "prior_confirm_summary_sha256": CONFIRM_SUMMARY, "profiles": PROFILES,
            "first_tau_ms": FIRST_MS, "if_pass_tau_ms": PASS_MS, "if_fail_tau_ms": FAIL_MS,
            "branch_rule": "First original gate across all delays passes: 1.25 ms. Otherwise: 0.75 ms.",
            "first_fast_cases_m_s": first_bank, "branch_fast_cases_m_s": second_bank,
            "reference_tip_speed_cutoff_m_s": cutoff,
            "r_up_noise_sd_rad": [.001,.003], "delays_ticks": margin.DELAYS,
            "controller": parent["controller"], "feedforward": parent["feedforward"],
            "velocity_innovation_retention": alpha, "checkpoint_sha256": checkpoint_hashes,
            "optimizer_seeds": list(models), "analysis": margin.stats.analysis_plan(**margin.MARGINS),
            "code_sha256": {f: support.digest(HOME/f) for f in
                ("run_reacher_bandwidth_boundary.py","run_reacher_bandwidth.py","run_reacher_bench.py",
                 "reacher_virtual_bench.py","reacher_margin_stats.py")},
            "commissioning_document_initial_sha256": support.digest(DOC),
            "actuator_metric": parent["control_cost"],
        })
        pin = support.digest(OUT/"protocol.json")
        support.update(force=True, protocol_sha256=pin, started_at=support.now())
        status("commissioning", 0, begin=1)
        calibration = scan.calibrate(robots, plant, (*first_bank, *second_bank))
        support.new_json("virtual_commissioning.json", calibration)
        status("commissioning", 1)
    finally:
        plant.close()
    first_ids, second_ids = tuple(first_bank), tuple(second_bank)
    optimizer_ids = tuple(models)
    with ProcessPoolExecutor(max_workers=scan.WORKERS, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=((*first_ids,*second_ids),pin)) as pool:
        first_rows = paired(pool, first_ids, optimizer_ids, FIRST_MS,"initial_1ms","first_feedback.jsonl")
        status("first_analysis", 0, begin=1)
        first_analysis = margin.stats.analyze(first_rows, first_ids, optimizer_ids, **margin.MARGINS)
        support.new_json("first_analysis.json", first_analysis)
        first = decision_row(FIRST_MS, first_rows, first_analysis)
        branch = PASS_MS if first["passed"] else FAIL_MS
        support.new_json("branch_decision.json", {"first": first, "second_tau_ms": branch,
                                                "decided_at_utc": support.now()})
        status("first_analysis", 1, first_passed=first["passed"], second_tau_ms=branch)
        second_rows = paired(pool, second_ids, optimizer_ids, branch,"branch_rollouts","branch_feedback.jsonl",
                             first_passed=first["passed"], second_tau_ms=branch)
    status("paired_analysis", 0, begin=1)
    second_analysis = margin.stats.analyze(second_rows, second_ids, optimizer_ids, **margin.MARGINS)
    second = decision_row(branch, second_rows, second_analysis)
    confirmed = max([.5]+[r["tau_ms"] for r in (first,second) if r["passed"]])
    details = {"first":first, "second":second, "first_analysis":first_analysis, "second_analysis":second_analysis,
               "highest_confirmed_tau_ms":confirmed,"confirmed_cutoff_hz":1000/(math.tau*confirmed),
               "gates":second_analysis["gates"]}
    support.new_json("analysis.json",details)
    updated = update_doc(original, first, second, confirmed)
    files=("first_feedback.jsonl","first_analysis.json","branch_decision.json","branch_feedback.jsonl",
           "analysis.json","virtual_commissioning.json","commissioning_update.md")
    support.new_json("summary.json",{
        "status":"completed","elapsed_seconds":time.perf_counter()-support.t0,"protocol_sha256":pin,
        "first_tau_ms":FIRST_MS,"second_tau_ms":branch,"first_passed":first["passed"],"second_passed":second["passed"],
        "highest_confirmed_tau_ms":confirmed,"confirmed_cutoff_hz":details["confirmed_cutoff_hz"],
        "commissioning_doc_updated":updated,"checks_passed":second["passed"],
        "rollouts":len(first_rows)+len(second_rows),
        "result_sha256":{f:support.digest(OUT/f) for f in files}})
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,
                   current_condition=None,total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    scan.one_thread()
    data=load()
    if args.verify_only:
        if DOC.read_text(encoding="utf-8").count(HEADING)!=1:
            raise RuntimeError("Commissioning document update target is ambiguous")
        print(json.dumps({"status":"ready","first_tau_ms":FIRST_MS,"if_pass_tau_ms":PASS_MS,
                          "if_fail_tau_ms":FAIL_MS,"per_stage_fast_cases":CASE_COUNT,
                          "rollouts":2*CASE_COUNT*len(margin.DELAYS)*(len(data[0][5])+1)}))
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
