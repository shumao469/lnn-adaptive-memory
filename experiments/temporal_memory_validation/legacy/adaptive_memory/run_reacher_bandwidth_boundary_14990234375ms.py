"""Replicate the Reacher 1.4990234375 ms point and its prespecified adjacent point."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time
import traceback

import run_reacher_bandwidth_boundary_149609375ms as ancestor


previous = ancestor.previous


scan, support, prior, margin = previous.scan, previous.support, previous.prior, previous.margin
HOME = Path(__file__).resolve().parent
OUT = HOME / "runs" / "reacher_bandwidth_boundary_14990234375ms_20261117"
BASE = ancestor.OUT
BASE_PLAN = "9748c948e568a0d9399bd8353b3c214dbda1178167358f17764df80ff07937cf"
BASE_SUMMARY = "2f4eb47c0191d7ccf6639c722ceda5195a3e64a166e14123d135fc617c5bfabe"
FIRST_MS, PASS_MS, FAIL_MS = 1.4990234375, 1.49951171875, 1.49853515625
FIRST_POOL = range(8481001, 8483001)
SECOND_POOL = range(8484001, 8486001)


def profile(tau):
    return f"encoder14_tau_{tau}ms"


PROFILES = {profile(tau): {"encoder_counts": 16384, "actuator_lag_seconds": tau / 1000}
            for tau in (FIRST_MS, PASS_MS, FAIL_MS)}
DOC = previous.DOC
CASE_COUNT = previous.CASE_COUNT


def load():
    data, parent, cutoff, alpha, _ = ancestor.load()
    protocol = json.loads(prior.reacher.raw(BASE / "protocol.json", BASE_PLAN))
    summary = json.loads(prior.reacher.raw(BASE / "summary.json", BASE_SUMMARY))
    evidence = json.loads(prior.reacher.raw(BASE / "analysis.json", summary["result_sha256"]["analysis.json"]))
    for name, digest in protocol["code_sha256"].items():
        prior.reacher.raw(HOME / name, digest)
    if (summary["status"] != "completed" or summary["protocol_sha256"] != BASE_PLAN
            or summary["highest_confirmed_tau_ms"] != 1.498046875 or not summary["second_passed"]
            or evidence["second"]["tau_ms"] != 1.498046875 or not evidence["second"]["passed"]
            or evidence["first"]["tau_ms"] != 1.49609375 or not evidence["first"]["passed"]
            or protocol["analysis"] != margin.stats.analysis_plan(**margin.MARGINS)
            or protocol["checkpoint_sha256"] != data[1] or protocol["controller"] != parent["controller"]
            or protocol["feedforward"] != parent["feedforward"] or protocol["velocity_innovation_retention"] != alpha):
        raise RuntimeError("The prerequisite 1.498046875 ms confirmation or its execution lock does not match")
    occupied = set(previous.FIRST_POOL) | set(previous.SECOND_POOL) | set(scan.POOL) | set(previous.bench.POOL)
    occupied.update(ancestor.FIRST_POOL)
    occupied.update(ancestor.SECOND_POOL)
    occupied.update(ancestor.ancestor.FIRST_POOL)
    occupied.update(ancestor.ancestor.SECOND_POOL)
    occupied.update(ancestor.ancestor.ancestor.FIRST_POOL)
    occupied.update(ancestor.ancestor.ancestor.SECOND_POOL)
    occupied.update(ancestor.ancestor.ancestor.ancestor.FIRST_POOL)
    occupied.update(ancestor.ancestor.ancestor.ancestor.SECOND_POOL)
    occupied.update(int(s) for k in ("first_fast_cases_m_s", "branch_fast_cases_m_s") for s in protocol[k])
    if set(FIRST_POOL) & set(SECOND_POOL) or (set(FIRST_POOL) | set(SECOND_POOL)) & occupied:
        raise ValueError("A new scenario namespace overlaps a previous experiment")
    return data, parent, cutoff, alpha, evidence["second"]


def configure():
    previous.OUT = OUT
    previous.PROFILES = PROFILES
    previous.profile = profile


def worker(cases, pin):
    configure()
    previous.init_worker(cases, pin)


def update_commissioning(original, first, second, anchor):
    heading = previous.HEADING
    prefix, separator, _ = original.partition(heading)
    if not separator or original.count(heading) != 1:
        raise ValueError("The commissioning reference section is ambiguous")
    confirmed = max((r for r in (anchor, first, second) if r["passed"]), key=lambda row: row["tau_ms"])
    tau = confirmed["tau_ms"]
    hz = confirmed["equivalent_bandwidth_hz"]
    limits = "、".join(f"{confirmed['by_delay'][str(d)]['effort_reduction_lower_pct']:.2f}%" for d in margin.DELAYS)

    def result(row):
        return "通过" if row["passed"] else "未过原判据"

    failed = sorted([1.5]+[row["tau_ms"] for row in (first,second) if not row["passed"] and row["tau_ms"]>tau])
    bracket = (f"当前通过点和相邻未过原判据的点分别为 **{tau} ms** 和 **{failed[0]} ms**，"
               f"格点间距为 **{(failed[0]-tau)*1000:.8f} μs**，中间位置尚待确认。"
               if failed else "本轮较慢测试点也通过，较慢方向的置信边界尚待确认。")
    text = (
        f"{heading}\n\n"
        f"2026-11-17 的边界复验在两套互不重叠的新快轨迹上各使用 {CASE_COUNT} 条。"
        f"{first['tau_ms']} ms {result(first)}，自动转至 {second['tau_ms']} ms 并{result(second)}。"
        f"最慢独立验证通过的格点为 **{tau} ms（约 {hz:.1f} Hz）**。"
        f"在 0、40、80 ms 附加延迟下，该格点的施加力矩代价降幅校正下界依次为 **{limits}**。{bracket}\n\n"
        "优先在实际负载下同步测两轴的输出力矩响应，分别记录时间常数、纯延时、稳态增益和重复辨识的不确定度。"
        f"按每个时间常数约 10 个样本，{tau} ms 参考点需约 {10/tau:.1f} kHz 同步采样。"
        "本轮格点各用独立快轨迹库。通过与未过的判定受场景抽样影响，间距表示离散测试设置。"
        "20 kHz 对应 50 μs 样本间隔。"
        "现场分辨能力由共用时钟的触发时差、"
        "输出力矩测量链的动态响应和带载重复拟合的不确定度共同确定。若实测不确定度覆盖相邻格点，"
        "现场按实测区间和有依据的有效数字报告。"
        "等效带宽对应一阶执行器模型，"
        "单独核验 50 Hz 外环、传输纯延时、实际响应和输出力矩。"
        "实机保留原跟踪容差与实测输出力矩判据。\n\n"
        "[本轮边界复验](runs/reacher_bandwidth_boundary_14990234375ms_20261117/analysis.json) · "
        "[1.49609375/1.498046875 ms 复验](runs/reacher_bandwidth_boundary_149609375ms_20261117/analysis.json) · "
        "[原扫描](runs/reacher_bandwidth_20261116/analysis.json)\n"
    )
    revised = (prefix + text).encode("utf-8")
    with (OUT/"commissioning_update.md").open("xb") as stream:
        stream.write(revised)
    if DOC.read_bytes() != original.encode("utf-8"):
        return confirmed, False
    temp = DOC.with_name(".Reacher_2R_Commissioning.boundary_14990234375ms.tmp")
    with temp.open("xb") as stream:
        stream.write(revised)
    temp.replace(DOC)
    return confirmed, True


def run(data, parent, cutoff, alpha, anchor):
    configure()
    _, weights, robots, _, _, models, _, _ = data
    original = DOC.read_bytes().decode("utf-8")
    progress = previous.status
    plant = robots._Simulator(prior.reacher.TASK)
    try:
        progress("prep", 0, begin=CASE_COUNT*2)
        first_bank = previous.bank(robots,plant,cutoff,FIRST_POOL,0)
        second_bank = previous.bank(robots,plant,cutoff,SECOND_POOL,CASE_COUNT)
        support.new_json("protocol.json",{
            "kind":"independent_reacher_1p4990234375ms_with_prespecified_branch","frozen_at_utc":support.now(),
            "previous_protocol_sha256":BASE_PLAN,"previous_summary_sha256":BASE_SUMMARY,
            "first_tau_ms":FIRST_MS,"if_pass_tau_ms":PASS_MS,"if_fail_tau_ms":FAIL_MS,
            "branch_rule":"Select 1.49951171875 ms if all original first-stage gates pass, otherwise select 1.49853515625 ms.",
            "profiles":PROFILES,"first_fast_cases_m_s":first_bank,"branch_fast_cases_m_s":second_bank,
            "reference_tip_speed_cutoff_m_s":cutoff,"delays_ticks":margin.DELAYS,"r_up_noise_sd_rad":[.001,.003],
            "controller":parent["controller"],"feedforward":parent["feedforward"],"velocity_innovation_retention":alpha,
            "checkpoint_sha256":weights,"optimizer_seeds":list(models),"analysis":margin.stats.analysis_plan(**margin.MARGINS),
            "code_sha256":{f:support.digest(HOME/f) for f in (
                "run_reacher_bandwidth_boundary_14990234375ms.py","run_reacher_bandwidth_boundary_149609375ms.py",
                "run_reacher_bandwidth_boundary_1484375ms.py",
                "run_reacher_bandwidth_boundary_14375ms.py",
                "run_reacher_bandwidth_boundary_15ms.py",
                "run_reacher_bandwidth_boundary.py",
                "run_reacher_bandwidth.py","run_reacher_bench.py","reacher_virtual_bench.py","reacher_margin_stats.py")},
            "actuator_metric":parent["control_cost"],
            "commissioning_document_initial_sha256":hashlib.sha256(original.encode("utf-8")).hexdigest(),
        })
        pin=support.digest(OUT/"protocol.json")
        support.update(force=True,protocol_sha256=pin,started_at=support.now())
        progress("commissioning",0,begin=1)
        scan.TAU_MS=tuple(sorted((FIRST_MS,PASS_MS,FAIL_MS)))
        support.new_json("virtual_commissioning.json",scan.calibrate(robots,plant,(*first_bank,*second_bank)))
        progress("commissioning",1)
    finally:
        plant.close()
    first_ids, second_ids, opt = tuple(first_bank), tuple(second_bank), tuple(models)
    with ProcessPoolExecutor(max_workers=scan.WORKERS,mp_context=get_context("spawn"),
                             initializer=worker,initargs=((*first_ids,*second_ids),pin)) as pool:
        first_rows=previous.paired(pool,first_ids,opt,FIRST_MS,"initial_1ms","first_feedback.jsonl")
        progress("first_analysis",0,begin=1)
        first_analysis=margin.stats.analyze(first_rows,first_ids,opt,**margin.MARGINS)
        first=previous.decision_row(FIRST_MS,first_rows,first_analysis)
        branch=PASS_MS if first["passed"] else FAIL_MS
        support.new_json("first_analysis.json",first_analysis)
        support.new_json("branch_decision.json",{"first":first,"second_tau_ms":branch,"decided_at_utc":support.now()})
        progress("first_analysis",1,first_passed=first["passed"],second_tau_ms=branch)
        second_rows=previous.paired(pool,second_ids,opt,branch,"branch_rollouts","branch_feedback.jsonl",
                                    first_passed=first["passed"],second_tau_ms=branch)
    progress("paired_analysis",0,begin=1)
    second_analysis=margin.stats.analyze(second_rows,second_ids,opt,**margin.MARGINS)
    second=previous.decision_row(branch,second_rows,second_analysis)
    whole_sets={r["case_seed"] for r in first_rows},{r["case_seed"] for r in second_rows}
    if not whole_sets[0].isdisjoint(whole_sets[1]):
        raise RuntimeError("Fresh case banks overlapped at execution time")
    confirmed, updated=update_commissioning(original,first,second,anchor)
    tau=confirmed["tau_ms"]
    hz=1000/(math.tau*tau)
    support.new_json("analysis.json",{"first":first,"second":second,"previous_passed":anchor,
        "first_analysis":first_analysis,"second_analysis":second_analysis,"highest_confirmed_tau_ms":tau,
        "confirmed_cutoff_hz":hz,"gates":second_analysis["gates"]})
    artifacts=("first_feedback.jsonl","branch_feedback.jsonl","first_analysis.json","branch_decision.json",
               "analysis.json","commissioning_update.md","virtual_commissioning.json")
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"first_tau_ms":FIRST_MS,"second_tau_ms":branch,
        "first_passed":first["passed"],"second_passed":second["passed"],"highest_confirmed_tau_ms":tau,
        "confirmed_cutoff_hz":hz,"commissioning_doc_updated":updated,"checks_passed":second["passed"],
        "rollouts":len(first_rows)+len(second_rows),"result_sha256":{f:support.digest(OUT/f) for f in artifacts}})
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,
                   current_condition=None,total_eta_remaining_seconds_range=None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only",action="store_true")
    args=ap.parse_args()
    scan.one_thread()
    inputs=load()
    if args.verify_only:
        if DOC.read_text(encoding="utf-8").count(previous.HEADING)!=1:
            raise RuntimeError("Commissioning document update target is ambiguous")
        print(json.dumps({"status":"ready","first_tau_ms":FIRST_MS,"if_pass_tau_ms":PASS_MS,
            "if_fail_tau_ms":FAIL_MS,"cases_each_stage":CASE_COUNT,"rollouts":2*CASE_COUNT*len(margin.DELAYS)*(len(inputs[0][5])+1)}))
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
