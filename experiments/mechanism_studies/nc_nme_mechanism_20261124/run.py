"""Independent development replay of linear observer mechanisms and matched Q/R shifts."""
from __future__ import annotations
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "nc_adaptive_memory_20261116"
DUAL = ROOT.parent / "nc_dual_memory_20261123"
OUT = ROOT / "outputs"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(DUAL))
import factorial_events as events
import factorial_model as factorial
import linear
import run as dual
import numpy as np
import torch

CFG = linear.Config()
DEV = tuple(range(9320001, 9320017))
TEST = tuple(range(9321001, 9321017))
FACTOR_SEEDS = (8210001, 8210002, 8210003)
DUAL_SEEDS = (9231101, 9231102, 9231103)
REGIMES = ("q_up", "r_up")
DELAYS = (0, 2, 4)
ARMS = ("fixed_tau_fixed_gain", "fixed_tau_adaptive_gain",
        "adaptive_tau_fixed_gain", "single_memory", "dual_memory", "timestamp_age_zero")
START = time.perf_counter()
torch.set_num_threads(1)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name, obj):
    p = OUT / name
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    os.replace(temp, p)

def progress(phase, done, total, stage_start=None, **more):
    elapsed = time.perf_counter() - START
    remaining = ((time.perf_counter()-stage_start)*(total-done)/done
                 if stage_start and done and total else None)
    write("progress.json", {"status":"running","phase":phase,"completed":done,
          "total":total,"pid":os.getpid(),"updated_at_utc":datetime.now(timezone.utc).isoformat(),
          "elapsed_seconds":round(elapsed,2),"remaining_seconds":round(remaining,1) if remaining is not None else None,
          **more})

def load_models():
    manifest = json.loads((BASE/"runs/factorial_20261116/summary.json").read_bytes())
    old = BASE/"runs/factorial_20261116"
    dsum = json.loads((DUAL/"results/summary.json").read_bytes())
    bank = {}
    source_hashes = {}
    for seed in FACTOR_SEEDS:
        name = f"seed_{seed}.pt"
        p = old/name
        if sha(p) != manifest["checkpoint_files"][name]:
            raise ValueError("Factorial checkpoint digest mismatch")
        source_hashes[name] = sha(p)
        payload = torch.load(io.BytesIO(p.read_bytes()), weights_only=True, map_location="cpu")
        for arm in ARMS[:3]:
            item = payload[arm]
            state = item["state_dict"]
            norm = {k:state[k] for k in ("raw_scale","kf_mean","kf_scale","residual_rms","residual_cap")}
            model = factorial.FactorialObserver(arm, factorial.FactorialConfig(**item["config"]), norm)
            model.load_state_dict(state, strict=True)
            bank[arm,seed] = model.eval()
        bank["timestamp_age_zero",seed] = bank["fixed_tau_adaptive_gain",seed]
    for seed in DUAL_SEEDS:
        name = f"seed_{seed}.pt"
        p = DUAL/"results"/name
        if sha(p) != dsum["checkpoint_sha256"][name]:
            raise ValueError("Dual-memory checkpoint digest mismatch")
        source_hashes[name] = sha(p)
        payload = torch.load(io.BytesIO(p.read_bytes()), weights_only=True, map_location="cpu")
        for arm in ("single_memory","dual_memory"):
            state = payload[arm]["state_dict"]
            norm = {k:state[k] for k in ("raw_scale","kf_mean","kf_scale","residual_rms","residual_cap")}
            model = dual.InnovationMemory(arm, norm)
            model.load_state_dict(state, strict=True)
            bank[arm,seed] = model.eval()
    return bank,source_hashes

def tapes(regime,delay,seeds):
    result, hashes = events.novel_tape_bank(CFG,regime,delay,seeds)
    return result,hashes

def batch(tapes_, model, age_zero):
    n,horizon=len(tapes_),CFG.horizon
    sensors=[events.CausalSensor(CFG,t) for t in tapes_]
    f,b,noise,ref=(np.stack([getattr(t,k) for t in tapes_]) for k in ("f","b","process_increments","reference"))
    truth=np.empty((n,horizon,2)); estimate=np.empty_like(truth); kalman=np.empty_like(truth)
    actions=np.empty((n,horizon)); raws=np.empty((n,horizon,8),np.float32)
    packet=np.empty((n,horizon,6),np.float32); taus=np.empty((n,horizon,2),np.float32)
    gains=np.empty((n,horizon),np.float32); hist=np.empty((n,horizon,5),np.float32)
    truth[:,0]=np.stack([t.truth[0] for t in tapes_])
    past=np.zeros(n)
    carry=model.initial(n)
    with torch.inference_mode():
        for tick in range(horizon):
            if tick:
                truth[:,tick]=np.einsum("bij,bj->bi",f[:,tick],truth[:,tick-1])+b[:,tick]*past[:,None]+noise[:,tick]
            for i,s in enumerate(sensors):
                raws[i,tick],kalman[i,tick],packet[i,tick]=s.step(tick,truth[i,tick],past[i])
            r=raws[:,tick].copy(); e=packet[:,tick].copy()
            if age_zero:
                # Only the residual's age input is ablated; arrivals and KF replay are unaltered.
                r[:,3]=0.; e[:,3]=0.
            inp=torch.from_numpy(r); kf=torch.from_numpy(kalman[:,tick].astype(np.float32))
            delta,carry,diag=model.step(inp,kf,torch.from_numpy(e),carry)
            estimate[:,tick]=kalman[:,tick]+model.gate(delta,inp,tick).numpy()
            tau=diag["tau"].numpy()
            taus[:,tick,0]=np.mean(tau[:,:tau.shape[1]//2],axis=1)
            taus[:,tick,1]=np.mean(tau[:,tau.shape[1]//2:],axis=1)
            gains[:,tick]=diag["gain"].numpy().mean(axis=1)
            hist[:,tick]=carry[2].numpy()
            err=ref[:,tick]-estimate[:,tick]
            past=np.clip(CFG.kp*err[:,0]+CFG.kd*err[:,1],-CFG.max_abs_action,CFG.max_abs_action)
            actions[:,tick]=past
    if not all(np.isfinite(x).all() for x in (truth,estimate,actions,taus,gains,hist)):
        raise ValueError("Non-finite model rollout")
    return {"truth":truth,"estimate":estimate,"action":actions,"raw":raws,
            "kf":kalman,"event":packet,"tau":taus,"gain":gains,"history":hist}

def metrics(tape,trace):
    start=CFG.change_tick
    err=trace["estimate"]-trace["truth"]
    track=trace["truth"][:,0]-tape.reference[:,0]
    out={"position_rmse":float(np.sqrt(np.mean(err[start:,0]**2))),
         "velocity_rmse":float(np.sqrt(np.mean(err[start:,1]**2))),
         "tracking_rmse":float(np.sqrt(np.mean(track[start:]**2))),
         "control_energy":float(np.sum(trace["action"][start:]**2)*CFG.dt),
         "saturation":float(np.mean(np.abs(trace["action"])>=CFG.max_abs_action))}
    # First 25-tick window post change satisfying the pre-change RMSE, with right censoring.
    baseline=np.sqrt(np.mean(track[start-100:start]**2))
    recovery=None
    for index in range(start,CFG.horizon-24):
        if np.sqrt(np.mean(track[index:index+25]**2))<=baseline:
            recovery=(index-start)*CFG.dt
            break
    out["recovery_seconds"]=recovery
    return out

def fixed_history_predict(model, raw, actions, delay, capture, perturbation, target, age_zero=False):
    """Replay same received packet values and actions, perturb one captured observation."""
    sensor=linear.DelayedKalman(CFG)
    carry=model.initial(1)
    output=None
    with torch.inference_mode():
        for tick in range(target+1):
            r=raw[tick].copy()
            delivered=[]
            if r[2]>.5:
                source=tick-delay
                value=float(r[0])+(perturbation if source==capture else 0.)
                delivered=[linear.Packet(source,tick,value)]
            kf,scores=sensor.step(tick,float(actions[tick-1]) if tick else 0.,delivered)
            e=np.zeros(6,dtype=np.float32)
            if delivered:
                p=delivered[0]; score=scores[p.source_tick]
                e[:4]=(1.,score[0],score[1],delay*CFG.dt)
            if tick-delay==capture:
                r[0]+=perturbation
            if age_zero:
                r[3]=0.; e[3]=0.
            rt=torch.from_numpy(r.reshape(1,-1))
            d,carry,_=model.step(rt,torch.from_numpy(kf.astype(np.float32).reshape(1,2)),
                                  torch.from_numpy(e.reshape(1,6)),carry)
            output=kf+model.gate(d,rt,tick).numpy()[0]
    return output

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    progress("preflight",0,1)
    bank,models_sha=load_models()
    plan={"created_utc":datetime.now(timezone.utc).isoformat(),"code_sha256":sha(Path(__file__)),
          "source_code_sha256":{name:sha(BASE/name) for name in ("linear.py","factorial_events.py","factorial_model.py")},
          "model_sha256":models_sha, "kind":"prospective double integrator development pilot",
          "development_seeds":DEV,"new_evaluation_seeds":TEST,"conditions":[[r,d] for r in REGIMES for d in DELAYS],
          "shift_match":"Equal .07^2 variance added to position process noise or observation noise at switch. Equal first capture-time innovation variance at onset under identical pre-change history; no match asserted for delayed arrival or subsequent feedback.",
          "arms":ARMS+("adaptive_kf",),"factorial_fit_seeds":FACTOR_SEEDS,"single_dual_fit_seeds":DUAL_SEEDS,
          "training_note":"Existing checkpoint families trained separately with different source data and seeds. Within-family comparisons are strongest.",
          "timestamp_intervention":"Set packet age to zero for residual model only; KF capture time and physical packet schedule unchanged. No future observations.",
          "sensitivity":"Centered differences in one captured measurement; fixed future received values, control actions and arrival schedule; KF states and innovations recomputed. eps=.001 and .0005.",
          "recovery":"First sliding 25 tick tracking-RMSE window below same rollout's 100-tick prechange RMSE; absent crossing right censored.",
          "no_test_for_selection":True}
    write("protocol.json",plan)
    # Pre-comparison development check computes mean onset |whitened innovation|.
    stage=time.perf_counter(); checks=[]; total=2*3*len(DEV); done=0
    for regime in REGIMES:
        for delay in DELAYS:
            batch_tapes,_=tapes(regime,delay,DEV)
            for t in batch_tapes:
                row=events.open_history(CFG,t)
                event=row["event"]
                onset=CFG.change_tick+delay
                e=event[onset]
                checks.append({"regime":regime,"delay":delay,"seed":t.scenario.seed,
                               "z":float(e[1]/np.sqrt(e[2])) if e[0] else None})
                done+=1
            progress("development_innovation_matching",done,total,stage)
    write("development_match.json",checks)
    # Same-shift development results are reported before new evaluation.
    write("development_match_report.json",{
        f"{r}_{d*20}ms": {"mean_abs_z":float(np.mean([abs(x["z"]) for x in checks if x["regime"]==r and x["delay"]==d])),
                          "mean_z2":float(np.mean([x["z"]**2 for x in checks if x["regime"]==r and x["delay"]==d]))}
        for r in REGIMES for d in DELAYS})
    stage=time.perf_counter(); done=0
    total=len(REGIMES)*len(DELAYS)*len(TEST)*(len(ARMS)*3+1)
    rows=[]; traces_for_kernel={}
    for regime in REGIMES:
        for delay in DELAYS:
            batch_tapes,identities=tapes(regime,delay,TEST)
            for arm in ARMS:
                seeds=DUAL_SEEDS if arm in ("single_memory","dual_memory") else FACTOR_SEEDS
                for seed in seeds:
                    tr=batch(batch_tapes,bank[arm,seed],arm=="timestamp_age_zero")
                    name=f"trace_{regime}_{delay}_{arm}_{seed}.npz"
                    np.savez_compressed(OUT/name,**tr)
                    for i,(t,identity) in enumerate(zip(batch_tapes,identities)):
                        row={"regime":regime,"delay_ms":delay*20,"case_seed":t.scenario.seed,
                             "seed":seed,"arm":arm,"tape_sha256":identity,"metrics":metrics(t,{k:v[i] for k,v in tr.items()})}
                        rows.append(row)
                    if delay==2 and seed==seeds[0] and arm in ("fixed_tau_fixed_gain","single_memory","dual_memory"):
                        traces_for_kernel[regime,arm]=(tr["raw"][0],tr["action"][0],bank[arm,seed])
                    done+=len(TEST); progress("paired_closed_loop",done,total,stage,arm=arm,regime=regime,delay_ms=delay*20)
            for t,identity in zip(batch_tapes,identities):
                tr=linear.rollout(CFG,t,method="adaptive_kf",closed_loop=True)
                rows.append({"regime":regime,"delay_ms":delay*20,"case_seed":t.scenario.seed,"seed":None,
                             "arm":"adaptive_kf","tape_sha256":identity,"metrics":metrics(t,tr)})
            done+=len(TEST); progress("paired_closed_loop",done,total,stage,arm="adaptive_kf",regime=regime,delay_ms=delay*20)
    write("feedback.json",rows)
    write("trace_inventory.json", {"files": {
        path.name: sha(path) for path in sorted(OUT.glob("trace_*.npz"))
    }})
    stage=time.perf_counter(); result=[]; target=300; delay=2
    ages=(2,5,10,20,40,80)
    total=len(traces_for_kernel)*len(ages)*4; done=0
    for (regime,arm),(raw,action,model) in traces_for_kernel.items():
        for age in ages:
            capture=target-age-delay
            slopes=[]
            for eps in (.001,.0005):
                plus=fixed_history_predict(model,raw,action,delay,capture,eps,target)
                minus=fixed_history_predict(model,raw,action,delay,capture,-eps,target)
                slopes.append(((plus-minus)/(2*eps)).tolist())
                done+=2; progress("fixed_history_memory_kernel",done,total,stage,arm=arm,age_ticks=age)
            result.append({"regime":regime,"arm":arm,"case_seed":TEST[0],"seed":
                           DUAL_SEEDS[0] if arm in ("single_memory","dual_memory") else FACTOR_SEEDS[0],
                           "target_tick":target,"capture_tick":capture,"age_after_arrival_ticks":age,
                           "slope_eps_001":slopes[0],"slope_eps_0005":slopes[1],
                           "finite_difference_error":float(np.max(np.abs(np.array(slopes[0])-np.array(slopes[1]))))})
    write("kernel.json",result)
    write("summary.json",{"status":"completed","protocol_sha256":sha(OUT/"protocol.json"),
          "n_feedback":len(rows),"paired_scenarios":len(TEST),"diagnostic_kernel_points":len(result),
          "elapsed_seconds":round(time.perf_counter()-START,2),
          "hashes":{name:sha(OUT/name) for name in ("feedback.json","kernel.json","development_match.json","development_match_report.json")}})
    write("progress.json",{"status":"completed","phase":"completed","completed":done,"total":total,
          "updated_at_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":round(time.perf_counter()-START,2)})

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        traceback.print_exc()
        write("progress.json",{"status":"failed","phase":"failed","updated_at_utc":datetime.now(timezone.utc).isoformat(),
                               "error":str(exc),"pid":os.getpid()})
        raise
