"""Run a frozen-model double-integrator feedback discrepancy diagnostic."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import time
import traceback

import run as support
import factorial_events as events
import factorial_model as factors
import feedback_diag_stats as stats
import feedback_diag_decomp as decomp


np,torch,linear = support.np,support.torch,support.linear
HOME = Path(__file__).resolve().parent
SOURCE = HOME / "runs" / "factorial_20261116"
OUT = HOME / "runs" / "feedback_diag_20261116"
PLAN_PIN = "534b7099de77397115c87e19a9c2eedc26c15003bb3f3cf12f9202ff6d06cd07"
SUMMARY_PIN = "5b53afdca1df00ef0fc301841afe8b0f645a0e2871f4afcb7142d045b0ea9918"
STATIC, ADAPTIVE, KF = "fixed_tau_fixed_gain", "fixed_tau_adaptive_gain", "adaptive_kf"
ARMS = (STATIC,ADAPTIVE,KF)
CELLS = tuple((r,d) for r in ("q_up","r_up") for d in linear.DELAYS)
CASES = tuple(range(8340001,8340025))
ESTIMATE_SECONDS = {"freeze_inputs":(1.,6.),"common_action_replay":(17.,60.),
                    "paired_own_feedback":(50.,150.),"paired_attribution":(8.,40.)}
PHASES = tuple(ESTIMATE_SECONDS)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Frozen parent hash differs: {path.name}")
    return data


def load():
    prior=json.loads(checked(SOURCE/"protocol.json",PLAN_PIN))
    summary=json.loads(checked(SOURCE/"summary.json",SUMMARY_PIN))
    if summary["status"]!="completed" or summary["protocol_sha256"]!=PLAN_PIN:
        raise ValueError("Complete source factorial run required")
    for name,sha in prior["code_sha256"].items():
        checked(HOME/name,sha)
    existing = set(prior["validation_scenario_seeds"]) | set(prior["optimizer_seeds"])
    existing.update(s for group in prior["training_seed_by_condition"].values() for s in group)
    for plan in (HOME/"runs/pilot_20261116/protocol.json",HOME/"runs/tau_probe_20261116/protocol.json"):
        if plan.is_file():
            obj=json.loads(plan.read_bytes())
            existing.update(obj.get("case_seeds", []))
            for seq in obj.get("seed_namespaces",{}).values():
                existing.update([s for group in seq.values() for s in group] if isinstance(seq,dict) else seq)
    if set(CASES)&existing or len(set(CASES)) != 24:
        raise ValueError("New scenario bank overlaps existing seeds")
    cfg=linear.Config(**prior["config"])
    models={}
    for opt in prior["optimizer_seeds"]:
        name=f"seed_{opt}.pt"
        payload=torch.load(io.BytesIO(checked(SOURCE/name,summary["checkpoint_files"][name])),
                           map_location="cpu",weights_only=True)
        bank={}
        for arm in ARMS[:2]:
            item=payload[arm]
            if item["arm"] != arm or item["config"] != prior["optimizer_config"]:
                raise ValueError("Expected prior fixed-tau checkpoint")
            state=item["state_dict"]
            norm={k:state[k].numpy().copy() for k in ("raw_scale","kf_mean","kf_scale","residual_rms","residual_cap")}
            model=factors.FactorialObserver(arm,factors.FactorialConfig(**item["config"]),norm)
            model.load_state_dict(state,strict=True)
            if model.rate_context_head is not None or not all(torch.isfinite(t).all() for t in state.values()):
                raise ValueError("Nonfinite checkpoint or dynamic time constant")
            bank[arm]=model.eval()
        models[opt]=bank
    return cfg,models,summary["checkpoint_files"]


def status(phase,*,begin=None,increase=0,condition=None,force=False):
    if begin is not None:
        support.stage(phase,begin)
    seen=support.STATUS["jobs_completed"]+increase
    total=support.STATUS["jobs_expected"]
    elapsed=time.perf_counter()-support.stage_start
    after=PHASES[PHASES.index(phase)+1:]
    pair=[sum(ESTIMATE_SECONDS[p][i] for p in after) for i in range(2)]
    if total and seen > 0 and elapsed >= 4:
        end=elapsed*(total-seen)/seen
        pair[0]+=.72*end
        pair[1]+=1.5*end
    elif total:
        pair=[p+e*(total-seen)/total for p,e in zip(pair,ESTIMATE_SECONDS[phase],strict=True)]
    kwargs={"jobs_completed":seen,"total_eta_remaining_seconds_range":pair if pair[1]>0 else None}
    if condition is not None:
        kwargs["current_condition"]=condition
    support.update(force=force or begin is not None,**kwargs)


def trace_item(trace,i):
    return {k:trace[k][i] for k in ("truth","estimate","action")}


def adaptive_history(cfg,tape,truth,actions):
    sensor=events.CausalSensor(cfg,tape)
    sensor.observer=linear.AdaptiveKF(cfg)
    xhat=np.empty_like(truth)
    for t in range(cfg.horizon):
        _,xhat[t],_=sensor.step(t,truth[t],actions[t-1] if t else 0.)
    return xhat


def adaptive_feedback(cfg,tape):
    sensor=events.CausalSensor(cfg,tape)
    sensor.observer=linear.AdaptiveKF(cfg)
    truth=np.zeros_like(tape.truth)
    xhat=np.empty_like(truth)
    action=np.empty(cfg.horizon)
    truth[0]=tape.truth[0]
    past=0.
    for t in range(cfg.horizon):
        if t:
            truth[t]=tape.f[t]@truth[t-1]+tape.b[t]*past+tape.process_increments[t]
        _,xhat[t],_=sensor.step(t,truth[t],past)
        error=tape.reference[t]-xhat[t]
        past=float(np.clip(cfg.kp*error[0]+cfg.kd*error[1],-cfg.max_abs_action,cfg.max_abs_action))
        action[t]=past
    return {"truth":truth,"estimate":xhat,"action":action}


def metrics(cfg,tape,trace,*,replay,start=None,end=None):
    i=cfg.change_tick if start is None else start
    j=cfg.horizon if end is None else end
    truth,estimate,actions=(np.asarray(trace[k])[i:j] for k in ("truth","estimate","action"))
    if not len(truth) or not all(np.isfinite(a).all() for a in (truth,estimate,actions)):
        raise ValueError("Invalid trajectory")
    ref=tape.reference[i:j]
    e=estimate-truth
    pos=-cfg.kp*e[:,0]
    vel=-cfg.kd*e[:,1]
    oracle=cfg.kp*(ref[:,0]-truth[:,0])+cfg.kd*(ref[:,1]-truth[:,1])
    raw=cfg.kp*(ref[:,0]-estimate[:,0])+cfg.kd*(ref[:,1]-estimate[:,1])
    clip=lambda u:np.clip(u,-cfg.max_abs_action,cfg.max_abs_action)
    cmd=clip(raw)
    if not np.allclose(raw-oracle,pos+vel,atol=1e-12,rtol=1e-11) or (
            not replay and not np.allclose(cmd,actions,atol=1e-10,rtol=1e-9)):
        raise ValueError("Command decomposition or causal feedback mismatch")
    mse=lambda x:float(np.mean(np.square(x)))
    track=truth[:,0]-ref[:,0]
    return {"pos_rmse":mse(e[:,0])**.5,"vel_rmse":mse(e[:,1])**.5,"track_rmse":mse(track)**.5,
            "unc_action_error_mse":mse(raw-oracle),"position_ms_term":mse(pos),"velocity_ms_term":mse(vel),
            "cross_term":float(2*np.mean(pos*vel)),"cmd_error_mse":mse(cmd-clip(oracle)),
            "command_rms":mse(actions)**.5,"applied_action_rms":mse(actions)**.5,"candidate_command_rms":mse(cmd)**.5,
            "saturation_fraction":float(np.mean(abs(raw)>=cfg.max_abs_action)),
            "tracking_q95":float(np.quantile(np.abs(track),.95)),"control_energy":mse(actions)*len(actions)*cfg.dt,
            "signed_raw_action_error_mean":float(np.mean(raw-oracle)),
            "actual_command_change_mse":mse(cmd-actions)}


def make_row(cfg,tape,r,d,seed,opt,arm,trace,sha,*,replay,behavior=None):
    row={"regime":r,"delay":d,"case_seed":seed,"optimizer_seed":opt,"arm":arm,
         "exogenous_sha256":sha,"metrics":metrics(cfg,tape,trace,replay=replay)}
    if behavior is not None:
        row["behavior_action_sha256"]=behavior
    split=cfg.change_tick+50
    row["windows"]={
        "first_50_post_switch":metrics(cfg,tape,trace,replay=replay,end=split),
        "later_post_switch":metrics(cfg,tape,trace,replay=replay,start=split)}
    return row


def replay_lane(cfg, models, banks):
    total=len(CELLS)*len(CASES)*(2*len(models)+1)
    stage="common_action_replay"
    status(stage,begin=total)
    rows=[]
    with (OUT/"replay.jsonl").open("x",encoding="utf-8",buffering=1) as stream:
        for r,d in CELLS:
            tapes,identities=banks[r,d]
            _,fixed=events.feedback_batch(cfg,tapes,None,return_traces=True)
            inputs=[torch.from_numpy(fixed[k]) for k in ("raw","kf","event")]
            hashes=[digest(np.asarray(a,dtype="<f8").tobytes()) for a in fixed["action"]]
            kf_est=[adaptive_history(cfg,t,fixed["truth"][i],fixed["action"][i]) for i,t in enumerate(tapes)]
            blocks=[(None,KF,kf_est)]
            for opt,arms in models.items():
                for arm,model in arms.items():
                    with torch.inference_mode():
                        residual=model(*inputs).numpy()
                    blocks.append((opt,arm,fixed["estimate"]+residual))
            for opt,arm,estimates in blocks:
                status(stage,condition={"regime":r,"delay":d,"arm":arm,"optimizer_seed":opt})
                for i,(tape,case,key) in enumerate(zip(tapes,CASES,identities,strict=True)):
                    trace={"truth":fixed["truth"][i],"action":fixed["action"][i],"estimate":estimates[i]}
                    row=make_row(cfg,tape,r,d,case,opt,arm,trace,key,replay=True,behavior=hashes[i])
                    rows.append(row)
                    support.append(stream,row)
                    status(stage,increase=1)
    if len(rows)!=total:
        raise ValueError("Invalid common replay lane count")
    return rows


def feedback_lane(cfg,models,banks):
    total=len(CELLS)*len(CASES)*(2*len(models)+1)
    stage="paired_own_feedback"
    status(stage,begin=total)
    rows,parts=[],[]
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as stream, (
            OUT/"feedback_decomposition.jsonl").open("x",encoding="utf-8",buffering=1) as details:
        for r,d in CELLS:
            tapes,identities=banks[r,d]
            kf_traces=[adaptive_feedback(cfg,t) for t in tapes]

            def save(opt,arm,block):
                status(stage,condition={"regime":r,"delay":d,"arm":arm,"optimizer_seed":opt},force=True)
                for tape,case,key,trace in zip(tapes,CASES,identities,block,strict=True):
                    row=make_row(cfg,tape,r,d,case,opt,arm,trace,key,replay=False)
                    rows.append(row)
                    support.append(stream,row)
                    status(stage,increase=1)

            save(None,KF,kf_traces)
            for opt,arms in models.items():
                own={}
                for arm,model in arms.items():
                    _,trace=events.feedback_batch(cfg,tapes,model,return_traces=True)
                    own[arm]=[trace_item(trace,i) for i in range(len(tapes))]
                    save(opt,arm,own[arm])
                for a,b in ((ADAPTIVE,STATIC),(STATIC,KF),(ADAPTIVE,KF)):
                    baseline=kf_traces if b==KF else own[b]
                    for i,t in enumerate(tapes):
                        item={"regime":r,"delay":d,"case_seed":CASES[i],"optimizer_seed":opt,
                              "comparison":f"{a}_vs_{b}","metrics":decomp.decompose(cfg,t,own[a][i],baseline[i])}
                        support.append(details,item)
                        parts.append(item)
    if len(rows)!=total or len(parts)!=len(CELLS)*len(CASES)*len(models)*3:
        raise ValueError("Invalid closed-loop or decomposition lane count")
    return rows,parts


def run(cfg,models,hashes):
    modules=("run_feedback_diag.py","feedback_diag_decomp.py","feedback_diag_stats.py",
             "factorial_events.py","factorial_model.py","linear.py")
    plan={"kind":"double_integrator_feedback_discrepancy","created_at_utc":support.now(),
          "source_factorial_protocol_sha256":PLAN_PIN,"source_factorial_summary_sha256":SUMMARY_PIN,
          "code_sha256":{x:digest((HOME/x).read_bytes()) for x in modules},"checkpoint_sha256":hashes,
          "config":asdict(cfg),"arms":ARMS,"new_case_seeds":CASES,"optimizer_seeds":list(models),"cells":CELLS,
          "replay":"one shared nominal fixed KF feedback action/state/packet history per paired scene; three observer arms record hypothetical commands",
          "own_feedback":"independently evolve each plant; same initial state, disturbance, reference and fixed PD",
          "action_diagnostic":"PD under known true states is a reference for command deviation only, not an additional deployed observer",
          "tracking_attribution":"Exact realized trajectory MSE expansion using time-varying F-BK and separate position, velocity, clipping and pre-shift carry terms. It is not a causal mediation effect.",
          "analysis":stats.analysis_plan(),"scope":"development simulation with frozen checkpoints, no model fitting or transfer"}
    support.new_json("protocol.json",plan)
    pin=digest((OUT/"protocol.json").read_bytes())
    support.update(force=True,protocol_sha256=pin,started_at=support.now())
    status("freeze_inputs",begin=len(CELLS))
    banks={}
    for r,d in CELLS:
        banks[r,d]=events.novel_tape_bank(cfg,r,d,CASES)
        status("freeze_inputs",increase=1)
    replay=replay_lane(cfg,models,banks)
    feedback,parts=feedback_lane(cfg,models,banks)
    status("paired_attribution",begin=2)
    analysis=stats.analyze(feedback,replay,tuple(models),CASES)
    status("paired_attribution",increase=1)
    contributions=decomp.aggregate(parts)
    status("paired_attribution",increase=1)
    support.new_json("analysis.json",analysis)
    support.new_json("tracking_attribution.json",contributions)
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"trial_counts":{"replay":len(replay),"feedback":len(feedback),"decomposition":len(parts)},
        "result_sha256":{k:digest((OUT/k).read_bytes()) for k in
          ("replay.jsonl","feedback.jsonl","feedback_decomposition.jsonl","analysis.json","tracking_attribution.json")}})
    support.update(force=True,phase="complete",status="completed",current_condition=None,
                   total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,models,hashes=load()
    if args.verify_only:
        print(json.dumps({"status":"ready","checkpoints":len(hashes),"horizon":cfg.horizon,"conditions":len(CELLS),
                          "new_scenarios":len(CASES),"paired_arms":ARMS}))
        return 0
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log:
        with redirect_stderr(log),redirect_stdout(log):
            try:
                run(cfg,models,hashes)
            except Exception as error:
                traceback.print_exc()
                support.update(force=True,status="needs_attention",error=f"{type(error).__name__}: {error}",
                               total_eta_remaining_seconds_range=None)
                return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
