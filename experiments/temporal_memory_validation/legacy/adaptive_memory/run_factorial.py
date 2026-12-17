"""Run the pre-specified double-integrator factorial development study."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback

import run as support

import factorial_events as events
import factorial_model as factors
import factorial_stats as stats

linear, np, torch = support.linear, support.np, support.torch
BASE = Path(__file__).resolve().parent
OUT = BASE / "runs" / "factorial_20261116"
PARENT_PLAN = BASE / "runs" / "pilot_20261116" / "protocol.json"
PARENT_PIN = "6b4f6d3775f85eeea87e33c7ef742a2a5e9d742074247769dcd8ef600e715bb0"
CELLS = tuple((r,d) for r in linear.REGIMES for d in linear.DELAYS)
OPTIMIZERS = tuple(range(8210001,8210006))
SCENARIOS = tuple(range(8240001,8240017))
TRAINING = {f"{r}:{d}":[8230001+100*i+j for j in range(12)] for i,(r,d) in enumerate(CELLS)}
BASELINES = ("fixed_kf","adaptive_kf")
TRAIN_STEPS = 192
TOTAL_CASE_ROWS = len(CELLS)*len(SCENARIOS)*(len(OPTIMIZERS)*4+len(BASELINES))

# Conservative planning seconds for later stages. A completed fraction of
# the current stage replaces its prior range with observed throughput.
STAGE_BUDGET = {
    "generate_common_training":(8.,25.),
    "train_four_observers":(170.,350.),
    "paired_fixed_action_estimation":(60.,180.),
    "paired_feedback":(125.,350.),
    "crossed_pair_analysis":(5.,35.),
}
ORDER = tuple(STAGE_BUDGET)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight():
    if digest(PARENT_PLAN) != PARENT_PIN:
        raise ValueError("Prior public linear protocol identity changed")
    parent = json.loads(PARENT_PLAN.read_bytes())
    expected = parent["source_sha256"]["linear.py"]
    if digest(BASE/"linear.py") != expected:
        raise ValueError("Prior frozen linear simulator changed")
    old_seeds = set()
    for value in parent["seed_namespaces"].values():
        if isinstance(value,dict):
            for values in value.values():
                old_seeds.update(values)
        else:
            old_seeds.update(value)
    all_seeds = list(OPTIMIZERS)+list(SCENARIOS)+[v for seq in TRAINING.values() for v in seq]
    if len(set(all_seeds)) != len(all_seeds) or old_seeds.intersection(all_seeds):
        raise ValueError("Training and validation streams must be disjoint from all prior pilot streams")
    if factors.EVENT_FEATURES != events.EVENT_FEATURES:
        raise ValueError("Event lane model/simulator contract mismatch")
    cfg = linear.Config(**parent["config"])
    if cfg.horizon != 500 or cfg.change_tick != 200 or cfg.acquisition_every != 1 or cfg.delay_jitter_max != 0:
        raise ValueError("Expected exact fixed-delay linear design")
    return cfg, factors.FactorialConfig(optimizer_steps=TRAIN_STEPS)


def telemetry(stage_name, *, advance=0, condition=None, begin_total=None, force=False):
    if begin_total is not None:
        support.stage(stage_name, begin_total)
    start = ORDER.index(stage_name)
    done = support.STATUS["jobs_completed"]+advance
    total = support.STATUS["jobs_expected"]
    dt = time.perf_counter()-support.stage_start
    pending = [0.,0.]
    for later in ORDER[start+1:]:
        for i, value in enumerate(STAGE_BUDGET[later]):
            pending[i] += value
    if done and dt >= 7:
        remaining = dt*max(0,total-done)/done
        pending[0] += .72*remaining
        pending[1] += 1.48*remaining
    elif done < total:
        for i,value in enumerate(STAGE_BUDGET[stage_name]):
            pending[i] += value*max(0,total-done)/total
    update = {"jobs_completed":done, "total_eta_remaining_seconds_range":pending if max(pending)>0 else None}
    if condition is not None:
        update["current_condition"] = condition
    support.update(force=force or begin_total is not None,**update)


def freeze(cfg, options):
    names = ("run_factorial.py","factorial_model.py","factorial_events.py","factorial_stats.py","linear.py",
             "memory.py","run.py")
    plan = {"schema_version":1,"kind":"double_integrator_factorial_development",
            "scope":"new synthetic paired exploration; no prior validation scenarios, real robot, or Reacher",
            "created_at_utc":support.now(),"parent_linear_protocol_sha256":PARENT_PIN,
            "code_sha256":{n:digest(BASE/n) for n in names},"runtime":{p:version(p) for p in ("numpy","torch","scipy")},
            "config":asdict(cfg),"optimizer_config":asdict(options),
            "training_seed_by_condition":TRAINING,"optimizer_seeds":OPTIMIZERS,"validation_scenario_seeds":SCENARIOS,
            "conditions":CELLS,"learned_arms":factors.ARMS,"classical_arms":BASELINES,
            "core_information":"Same raw data, nominal delayed KF, and identical accepted capture-aligned innovations. Neural gain is an additional learned correction of the recurrent residual, distinct from the underlying Kalman gain.",
            "availability":"No regime labels, oracle covariances, or simulated quality indicators supplied to learned arms.",
            "estimation_protocol":"Fixed common applied action history. Each model independently scores post-change states.",
            "closed_loop_protocol":"Every arm executes its own commands in a distinct paired plant simulation. Shared initial state, disturbance tape, reference, fixed PD, and horizon.",
            "analysis":stats.analysis_plan(),
            "planned_rows_per_lane":TOTAL_CASE_ROWS,
            "finite_simulation_policy":"Nonfinite or misaligned trajectories stop with an explicit error; no episodes dropped, and no physical safety inference.",
            "operation":"No evaluation-driven model selection or retuning. Per-arm final fixed-step checkpoints."}
    support.new_json("protocol.json",plan)
    return digest(OUT/"protocol.json")


def train(cfg, options):
    phase="generate_common_training"
    telemetry(phase,begin_total=sum(map(len,TRAINING.values())))
    rows=[]
    for r,d in CELLS:
        key=f"{r}:{d}"
        telemetry(phase,condition=key,force=True)
        for seed in TRAINING[key]:
            rows.append(events.open_history(cfg,linear.generate_tape(cfg,r,d,seed)))
            telemetry(phase,advance=1)
    phase="train_four_observers"
    updates=TRAIN_STEPS*len(factors.ARMS)
    telemetry(phase,begin_total=updates*len(OPTIMIZERS))
    bank={}
    for opt in OPTIMIZERS:
        telemetry(phase,condition={"optimizer_seed":opt},force=True)
        count=0
        def callback(step,total):
            nonlocal count
            if total != TRAIN_STEPS or not count < step <= total:
                raise ValueError("Invalid training progress callback")
            telemetry(phase,advance=4*(step-count))
            count=step
        models,receipt=factors.train_four(rows,opt,options,callback=callback)
        if set(models)!=set(factors.ARMS) or count!=TRAIN_STEPS:
            raise ValueError("Four learned arms and full optimization budget required")
        ckpt=OUT/f"seed_{opt}.pt"
        with ckpt.open("xb") as stream:
            torch.save({arm:factors.checkpoint(models[arm]) for arm in factors.ARMS},stream)
        support.new_json(f"train_{opt}.json",{"checkpoint_sha256":digest(ckpt),"training_receipt":receipt})
        bank[opt]=models
    return bank


def evaluate(cfg,bank,*,closed):
    phase="paired_feedback" if closed else "paired_fixed_action_estimation"
    telemetry(phase,begin_total=TOTAL_CASE_ROWS)
    lane="feedback" if closed else "estimation"
    rows=[]
    with (OUT/f"{lane}.jsonl").open("x",encoding="utf-8",buffering=1) as stream:
        for r,d in CELLS:
            tapes,sha=events.novel_tape_bank(cfg,r,d,SCENARIOS)

            def add(group,arm,opt):
                for seed,key,metric in zip(SCENARIOS,sha,group,strict=True):
                    if not closed:
                        metric = {k:v for k,v in metric.items() if k not in ("tracking_rmse","whole_tracking_rmse")}
                    row={"regime":r,"delay":d,"case_seed":seed,"optimizer_seed":opt,
                         "arm":arm,"exogenous_sha256":key,"horizon":cfg.horizon,"closed_loop":closed,**metric}
                    support.append(stream,row)
                    rows.append(row)
                telemetry(phase,advance=len(SCENARIOS),
                          condition={"regime":r,"delay":d,"optimizer_seed":opt,"arm":arm})

            histories=None
            for method in BASELINES:
                loop=[linear.rollout(cfg,t,method=method,closed_loop=True) if closed else
                      events.open_history(cfg,t,method) for t in tapes]
                if not closed and method=="fixed_kf":
                    histories=loop
                add([events.summary_metrics(cfg,x["truth"],x["estimate"],x["reference"],x["action"])
                     for x in loop],method,None)
            for opt,models in bank.items():
                for arm in factors.ARMS:
                    model=models[arm]
                    if closed:
                        group=events.feedback_batch(cfg,tapes,model)
                    else:
                        est=factors.predict_many(model,histories)
                        group=[events.summary_metrics(cfg,x["truth"],y,x["reference"],x["action"])
                               for x,y in zip(histories,est,strict=True)]
                    add(group,arm,opt)
    if len(rows)!=TOTAL_CASE_ROWS:
        raise ValueError("Incomplete paired output")
    return rows


def activation(rows):
    output={}
    for arm in factors.ARMS:
        output[arm]={}
        for regime in linear.REGIMES:
            values=[r for r in rows if r["regime"]==regime and r["arm"]==arm]
            keys=("post_tau_mean","post_tau_temporal_sd","post_gain_mean",
                  "post_gain_temporal_sd","post_innovation_update_l2_mean")
            output[arm][regime]={key:float(np.mean([x[key] for x in values])) for key in keys}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,options=preflight()
    if args.verify_only:
        print(json.dumps({"status":"ready","arms":factors.ARMS,"cases":len(SCENARIOS),"optimizer_seeds":len(OPTIMIZERS),
                          "expected_rows_per_lane":TOTAL_CASE_ROWS},allow_nan=False))
        return 0
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:
                pin=freeze(cfg,options)
                support.update(force=True,protocol_sha256=pin,started_at=support.now())
                bank=train(cfg,options)
                est=evaluate(cfg,bank,closed=False)
                feedback=evaluate(cfg,bank,closed=True)
                telemetry("crossed_pair_analysis",begin_total=2)
                first=stats.analyze(est,OPTIMIZERS,SCENARIOS,phase="open_loop")
                support.new_json("estimation_summary.json",first)
                telemetry("crossed_pair_analysis",advance=1)
                second=stats.analyze(feedback,OPTIMIZERS,SCENARIOS,phase="closed_loop")
                support.new_json("feedback_summary.json",second)
                telemetry("crossed_pair_analysis",advance=1)
                support.new_json("summary.json",{"status":"completed","protocol_sha256":pin,
                    "completed_at_utc":support.now(),"elapsed_seconds":time.perf_counter()-support.t0,
                    "paired_rows_each_lane":TOTAL_CASE_ROWS,"trained_arms":4*len(OPTIMIZERS),
                    "checkpoint_files":{path.name:digest(path) for path in OUT.glob("seed_*.pt")},
                    "result_files":{name:digest(OUT/name) for name in
                        ("feedback.jsonl","estimation.jsonl","feedback_summary.json","estimation_summary.json")},
                    "event_and_tau_activation_diagnostics":activation(feedback)})
                support.update(force=True,status="completed",phase="complete",current_condition=None,
                               total_eta_remaining_seconds_range=None)
            except Exception as error:
                traceback.print_exc()
                support.update(force=True,status="needs_attention",error=f"{type(error).__name__}: {error}",
                               total_eta_remaining_seconds_range=None)
                return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
