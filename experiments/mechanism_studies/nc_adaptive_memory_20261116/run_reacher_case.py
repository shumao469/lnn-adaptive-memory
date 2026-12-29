"""Audit Reacher scenario composition and test causal velocity denoising if indicated."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
import json
from pathlib import Path
import time
import traceback

from scipy.fft import dct

import run as support
import run_reacher_margin as margin
from reacher_case_audit import audit


np, torch = support.np, support.torch
prior = margin.prior
stats = margin.stats
HOME = Path(__file__).resolve().parent
OUT = HOME / "runs" / "reacher_case_20261116"
OLD_MARGIN_PLAN = "409514df2e764391e50967730ac7fe1d3d82ddd31e4e86edc0cda9097e3d56c5"
OLD_MARGIN_SUMMARY = "0153dccfc23c19a178fa732e9f5d3b2af879e26ca627ec1dc5dcbe203f1c15f9"
NEW_CASES = tuple(range(8381001, 8381049))
ALPHAS = (.70, .82, .92)
HIGH_HZ = 4.
FORECAST_LIMIT = {"scene_audit": (12,30), "exploratory_calibration": (30,65),
                  "paired_reacher_feedback": (90,155), "paired_analysis": (1,6)}


def rows_for(path, digest):
    summary = json.loads(prior.reacher.raw(path / "summary.json", digest))
    rows = [json.loads(line) for line in
            prior.reacher.raw(path/"feedback.jsonl",summary["result_sha256"]["feedback.jsonl"]).splitlines()]
    return [r for r in rows if r["regime"]=="r_up"]


def freeze(pilot, full):
    used = set(prior.reacher.SCENARIOS) | set(margin.CASES) | {r["case_seed"] for r in pilot+full}
    if set(NEW_CASES) & used:
        raise RuntimeError("Fresh validation bank conflicts with a historical scenario")
    ranked = sorted((r["case_seed"] for r in full if r["delay"]==2 and r["arm"]==prior.KALMAN),
                    key=lambda c: next(r["metrics"]["tracking_rmse"] for r in full
                                       if r["case_seed"]==c and r["delay"]==2 and r["arm"]==prior.KALMAN))
    midpoints = lambda k: [ranked[int((j+.5)*len(ranked)/k)] for j in range(k)]
    return midpoints(24), midpoints(12)


def progress(phase, completed, *, begin=None, condition=None, follow=()):
    if begin is not None:
        support.stage(phase,begin)
    total=support.STATUS["jobs_expected"]
    elapsed=time.perf_counter()-support.stage_start
    fraction=(total-completed)/total
    estimate=[x*fraction for x in FORECAST_LIMIT[phase]]
    if elapsed>5 and completed:
        remaining=elapsed*(total-completed)/completed
        estimate=[.78*remaining,1.4*remaining]
    estimate=[estimate[i]+sum(FORECAST_LIMIT[p][i] for p in follow) for i in range(2)]
    support.update(force=begin is not None,jobs_completed=completed,current_condition=condition,
                   total_eta_remaining_seconds_range=estimate)


class DiagnosticSimulator:
    """Use the frozen PD and identical plant while recording or changing observer output."""

    def __init__(self, sim, local, *, retention=None, perfect_state=False, trace=False):
        self.sim=sim
        self.a,self.b,self.c,_=local
        self.retention=retention
        self.perfect_state=perfect_state
        self.trace=trace

    def __getattr__(self,name):
        return getattr(self.sim,name)

    def reset(self, seed):
        self.sim.reset(seed)
        self.previous=None
        self.last_command=np.zeros(2)
        self.commands,self.error,self.along,self.cross = [],[],[],[]
        self.previous_target=self.sim.data.xipos[self.sim.target_id,:2].copy()

    def command(self, estimate, tick):
        if self.perfect_state:
            estimate=self.sim.state()
        elif self.retention is not None and self.previous is not None and tick>=prior.MODEL_CFG.startup_ticks:
            projected=self.a[2:]@self.previous + self.b[2:]@self.last_command + self.c[2:]
            estimate=estimate.copy()
            estimate[2:]=projected+self.retention*(estimate[2:]-projected)
        self.previous=estimate.copy()
        self.last_command=self.sim.command(estimate,tick)
        if self.trace:
            self.commands.append(self.last_command.copy())
        return self.last_command

    def step(self, command, next_tick):
        self.sim.step(command,next_tick)
        if not self.trace:
            return
        target=self.sim.data.xipos[self.sim.target_id,:2].copy()
        actual=self.sim.data.xipos[self.sim.tip_id,:2]
        offset=actual-target
        tangent=target-self.previous_target
        length=float(np.linalg.norm(tangent))
        along=tangent/length if length>1e-12 else np.zeros_like(tangent)
        self.error.append(float(np.linalg.norm(offset)))
        self.along.append(float(along@offset))
        self.cross.append(float(np.array([-along[1],along[0]])@offset))
        self.previous_target=target


def trace_metrics(sim, row):
    start=prior.reacher.SHIFT
    if row["failed"] or len(sim.commands)!=prior.reacher.HORIZON:
        raise ValueError("Cannot analyze partial torque or tracking trace")
    duration=(len(sim.commands)-start)*sim.dt
    commands=np.asarray(sim.commands)[start:]
    coefficients=dct(commands,axis=0,norm="ortho")
    high=np.arange(len(commands))/(2*duration)>=HIGH_HZ
    energy=np.square(coefficients).sum(axis=1)*sim.dt
    if not np.isclose(energy.sum(),row["metrics"]["control_energy"],rtol=1e-11):
        raise RuntimeError("Command cost spectral sum mismatch")
    err=np.asarray(sim.error)[start:]
    return {"total_cost":float(energy.sum()),"cost_at_or_above_4_hz":float(energy[high].sum()),
            "cost_below_4_hz":float(energy[~high].sum()),
            "rmse_mm":float(np.sqrt(np.mean(err**2))*1000),"max_error_mm":float(err.max()*1000),
            "peak_error_tick":int(start+err.argmax()+1),"samples_above_5_mm":int((err>.005).sum()),
            "signed_along_track_error_mean_mm":float(np.mean(sim.along[start:])*1000),
            "along_track_error_rms_mm":float(np.sqrt(np.mean(np.square(sim.along[start:])))*1000),
            "cross_track_error_rms_mm":float(np.sqrt(np.mean(np.square(sim.cross[start:])))*1000)}


def check_trace(robots, plant, local, nominal, adaptive, models, full, cases):
    known={(r["case_seed"],r["optimizer_seed"]):r for r in full if r["delay"]==2}
    traces=[]
    by_arm={}
    for n,case in enumerate(cases,1):
        for seed in (None,*models,"perfect_state"):
            oracle=seed=="perfect_state"
            layer=DiagnosticSimulator(plant,local,perfect_state=oracle,trace=True)
            row=prior.rollout(robots,layer,adaptive if seed is None else nominal,models.get(seed),"r_up",2,case)
            if not oracle:
                original=known[case,seed]
                if (row["exogenous_sha256"]!=original["exogenous_sha256"]
                        or any(not np.isclose(v,original["metrics"][k],rtol=1e-12,atol=1e-14)
                               for k,v in row["metrics"].items())):
                    raise RuntimeError("Traced replay did not reproduce stored historical rollout")
            arm="perfect_state_diagnostic" if oracle else prior.KALMAN if seed is None else prior.RESIDUAL
            metrics=trace_metrics(layer,row)
            traces.append({"case_seed":case,"optimizer_seed":None if oracle else seed,"arm":arm,**metrics})
        progress("scene_audit",n,condition={"case_seed":case,"delay":2},follow=tuple(FORECAST_LIMIT)[1:])
    for arm in (prior.RESIDUAL,prior.KALMAN,"perfect_state_diagnostic"):
        use=[r for r in traces if r["arm"]==arm]
        by_arm[arm]={k:float(np.mean([r[k] for r in use])) for k in
                    ("total_cost","cost_at_or_above_4_hz","cost_below_4_hz","rmse_mm",
                     "signed_along_track_error_mean_mm","along_track_error_rms_mm","cross_track_error_rms_mm")}
    deficit=[]
    for delay in margin.DELAYS:
        means={arm:np.mean([r["metrics"]["control_energy"] for r in full
                            if r["delay"]==delay and r["arm"]==arm]) for arm in (prior.RESIDUAL,prior.KALMAN)}
        deficit.append(float(means[prior.RESIDUAL]-(1-margin.MARGINS["energy_min_reduction_pct"]/100)*means[prior.KALMAN]))
    headroom=by_arm[prior.RESIDUAL]["cost_at_or_above_4_hz"]
    details={"delay_ticks":2,"by_arm":by_arm,"extra_cost_saving_required_by_delay":dict(zip(margin.DELAYS,deficit)),
             "high_frequency_headroom":headroom,"trial_direction_supported":headroom>=max(deficit),
             "interpretation":"DCT is retrospective and partitions observed effort. High-frequency effort is headroom, not a causal or achievable saving.",
             "trace_metrics":traces}
    return details


def calibrate(robots,plant,local,nominal,models,old_rows,cases):
    out=[]
    paths=[]
    total=len(ALPHAS)*len(margin.DELAYS)*len(cases)*len(models)
    progress("exploratory_calibration",0,begin=total,follow=("paired_reacher_feedback","paired_analysis"))
    with (OUT/"calibration.jsonl").open("x",encoding="utf-8",buffering=1) as output:
        for alpha in ALPHAS:
            rows=[]
            for delay in margin.DELAYS:
                for case in cases:
                    for seed,model in models.items():
                        layer=DiagnosticSimulator(plant,local,retention=alpha)
                        row=prior.rollout(robots,layer,nominal,model,"r_up",delay,case)
                        row.update(arm=prior.RESIDUAL,optimizer_seed=seed,velocity_innovation_retention=alpha)
                        rows.append(row)
                        support.append(output,row)
                        progress("exploratory_calibration",len(out)+len(rows),
                                 condition={"delay":delay,"case_seed":case,"velocity_innovation_retention":alpha},
                                 follow=("paired_reacher_feedback","paired_analysis"))
            cells={}
            for delay in margin.DELAYS:
                candidate=[r for r in rows if r["delay"]==delay]
                compare=[r for r in old_rows if r["delay"]==delay and r["case_seed"] in cases and r["arm"]==prior.KALMAN]
                def mean(records,metric):
                    return float(np.mean([r["metrics"][metric] for r in records]))
                base_t=mean(compare,"tracking_rmse")
                track=mean(candidate,"tracking_rmse")
                reduction=100*(1-mean(candidate,"control_energy")/mean(compare,"control_energy"))
                if any(r["exogenous_sha256"]!=next(a["exogenous_sha256"] for a in compare if a["case_seed"]==r["case_seed"])
                       for r in candidate):
                    raise RuntimeError("Calibration pairing differs from historical scenario identity")
                passed=(track<=margin.MARGINS["tracking_ceiling_m"]
                        and track-base_t<=margin.MARGINS["tracking_margin_m"]
                        and reduction>=margin.MARGINS["energy_min_reduction_pct"] and not any(r["failed"] for r in candidate))
                cells[str(delay)]={"tracking_rmse_m":track,"tracking_change_m":track-base_t,
                                   "effort_reduction_pct":reduction,"point_gate":passed}
            out.extend(rows)
            paths.append({"retention":alpha,"per_delay":cells,"eligible":all(x["point_gate"] for x in cells.values()),
                          "worst_delay_effort_reduction_pct":min(x["effort_reduction_pct"] for x in cells.values())})
    chosen=max((r for r in paths if r["eligible"]),key=lambda r:r["worst_delay_effort_reduction_pct"],default=None)
    support.new_json("calibration_summary.json",{"calibration_rollouts":len(out),"variants":paths,"chosen":chosen})
    return chosen


def evaluate(robots,plant,local,nominal,adaptive,models,alpha):
    total=len(margin.DELAYS)*len(NEW_CASES)*(2*len(models)+1)
    progress("paired_reacher_feedback",0,begin=total,follow=("paired_analysis",))
    rows=[]
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as output:
        for delay in margin.DELAYS:
            for case in NEW_CASES:
                for variant, seed in (("kalman",None),*((v,s) for v in ("incumbent","velocity_filtered") for s in models)):
                    layer=DiagnosticSimulator(plant,local,retention=alpha) if variant=="velocity_filtered" else plant
                    row=prior.rollout(robots,layer,adaptive if seed is None else nominal,models.get(seed),"r_up",delay,case)
                    row.update(arm=prior.KALMAN if seed is None else prior.RESIDUAL,optimizer_seed=seed,variant=variant)
                    rows.append(row)
                    support.append(output,row)
                    progress("paired_reacher_feedback",len(rows),condition={"delay":delay,"case_seed":case,"arm":variant},
                             follow=("paired_analysis",))
    progress("paired_analysis",0,begin=1)
    def stats_for(variant):
        subset=[r for r in rows if r["variant"] in (variant,"kalman")]
        return stats.analyze(subset,NEW_CASES,tuple(models),**margin.MARGINS)
    result=stats_for("velocity_filtered")
    result["incumbent"]=stats_for("incumbent")
    result["failures_by_variant"]=dict(Counter(r["variant"] for r in rows if r["failed"]))
    result["exceed_5mm_by_variant_and_delay"]={
        v:{str(d):{"count":sum(r["metrics"]["tracking_rmse"]>.005 for r in rows if r["variant"]==v and r["delay"]==d),
                  "total":sum(r["variant"]==v and r["delay"]==d for r in rows)} for d in margin.DELAYS}
        for v in ("kalman","incumbent","velocity_filtered")}
    support.new_json("analysis.json",result)
    progress("paired_analysis",1)
    return result,len(rows)


def write_csv(items):
    fields=list(dict.fromkeys(k for row in items for k in row))
    with (OUT/"scene_metrics.csv").open("x",encoding="utf-8-sig",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


def margin_protocol():
    plan=json.loads(prior.reacher.raw(margin.OUT/"protocol.json",OLD_MARGIN_PLAN))
    if plan["analysis"]["thresholds"]!=stats.analysis_plan(**margin.MARGINS)["thresholds"]:
        raise RuntimeError("Prior tracking, effort, or failure thresholds changed")
    return plan


def run(inputs,pilot,full,trace_cases,cal_cases):
    _, hashes, robots, nominal, adaptive, models, _, _ = inputs
    margin_plan=margin_protocol()
    support.new_json("protocol.json",{
        "created_at_utc":support.now(),"kind":"Reacher R-up scenario audit and conditional velocity estimate refinement",
        "pilot_summary_sha256":margin.PRIOR_SUMMARY,"replication_summary_sha256":OLD_MARGIN_SUMMARY,
        "replication_protocol_sha256":OLD_MARGIN_PLAN,"checkpoint_sha256":hashes,
        "code_sha256":{f:support.digest(HOME/f) for f in
                       ("run_reacher_case.py","reacher_case_audit.py","reacher_margin_stats.py",
                        "run_reacher_margin.py","run_reacher_retest.py")},
        "analysis":stats.analysis_plan(**margin.MARGINS),"controller":margin_plan["controller"],
        "trace_cases_from_replication":trace_cases,"calibration_cases_from_replication":cal_cases,
        "fresh_evaluation_cases":NEW_CASES,"delays_ticks":margin.DELAYS,
        "audit":{"diagnostic_delay_ticks":2,"dct_threshold_hz":HIGH_HZ,
                 "conditional_probe":"High-frequency residual control cost >= largest incremental cost saving needed across previously observed delays"},
        "candidate":{"description":"Blend velocity innovation with predicted velocity under nominal dynamics and previous applied torque. Fixed PD unchanged.",
                     "retention_candidates":ALPHAS,"fixed_at_evaluation":True,
                     "select":"Old scenario point criteria at every delay, then maximize minimum effort saving across delays.",
                     "no_regime_or_shift_input":True},
    })
    pin=support.digest(OUT/"protocol.json")
    support.update(force=True,protocol_sha256=pin,started_at=support.now())
    progress("scene_audit",0,begin=len(trace_cases),follow=tuple(FORECAST_LIMIT)[1:])
    diagnostics,audit_rows=audit(pilot,full,robots)
    support.new_json("scenario_audit.json",diagnostics)
    write_csv(audit_rows)
    plant=robots._Simulator(prior.reacher.TASK)
    local=robots.nominal_local_model(prior.reacher.TASK)
    chosen=None
    result=None
    count=0
    try:
        tracer=check_trace(robots,plant,local,nominal,adaptive,models,full,trace_cases)
        support.new_json("trace_audit.json",tracer)
        if tracer["trial_direction_supported"]:
            chosen=calibrate(robots,plant,local,nominal,models,full,cal_cases)
        if chosen is not None:
            result,count=evaluate(robots,plant,local,nominal,adaptive,models,chosen["retention"])
    finally:
        plant.close()
    names=("scenario_audit.json","scene_metrics.csv","trace_audit.json","calibration.jsonl",
           "calibration_summary.json","feedback.jsonl","analysis.json")
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"audit_scenes":len(audit_rows),"selected_candidate":None if chosen is None else chosen["retention"],
        "rollouts":count,"paired_scenes":len(margin.DELAYS)*len(NEW_CASES) if result else 0,
        "checks_passed":result["gates"]["passed"] if result else None,
        "failure_counts":result["failures_by_variant"] if result else None,
        "diagnostic_opportunity":tracer["trial_direction_supported"],
        "result_sha256":{f:support.digest(OUT/f) for f in names if (OUT/f).is_file()}})
    support.update(force=True,status="completed",phase="complete",current_condition=None,
                   total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs=margin.load()
    pilot=rows_for(margin.SOURCE,margin.PRIOR_SUMMARY)
    full=rows_for(margin.OUT,OLD_MARGIN_SUMMARY)
    trace_cases,cal_cases=freeze(pilot,full)
    margin_protocol()
    if args.verify_only:
        _,_,robots,nominal,_,models,_,_=inputs
        sim=robots._Simulator(prior.reacher.TASK)
        try:
            local=robots.nominal_local_model(prior.reacher.TASK)
            adapter=DiagnosticSimulator(sim,local,trace=True)
            model=next(iter(models.values()))
            direct=prior.rollout(robots,sim,nominal,model,"r_up",2,8392201)
            probe=prior.rollout(robots,adapter,nominal,model,"r_up",2,8392201)
            assert direct==probe
            result=trace_metrics(adapter,probe)
            filtered=DiagnosticSimulator(sim,local,retention=ALPHAS[0])
            changed=prior.rollout(robots,filtered,nominal,model,"r_up",2,8392201)
            assert (direct["exogenous_sha256"]==changed["exogenous_sha256"] and not changed["failed"]
                    and direct["metrics"]!=changed["metrics"])
        finally:
            sim.close()
        print(json.dumps({"status":"ready","pilot_rows":len(pilot),"replication_rows":len(full),
                          "trace_cases":len(trace_cases),"conditional_new_cases":len(NEW_CASES),"smoke":result}))
        return 0
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run(inputs,pilot,full,trace_cases,cal_cases)
        except Exception as exc:
            traceback.print_exc()
            support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                           total_eta_remaining_seconds_range=None)
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
