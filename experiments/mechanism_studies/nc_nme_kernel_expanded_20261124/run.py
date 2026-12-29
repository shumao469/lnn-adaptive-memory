"""Descriptive grouped measurement-perturbation kernel on archived trajectories."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "nc_nme_mechanism_20261124"
OUT = ROOT / "outputs"
START = time.perf_counter()
ARMS = ("fixed_tau_fixed_gain", "fixed_tau_adaptive_gain", "adaptive_tau_fixed_gain",
        "single_memory", "dual_memory")
REGIMES = ("q_up", "r_up")
DELAYS = (0,2,4)
AGES = (2,5,10,20,40,80)
TARGET = 300
EPS = (.001,.0005)
SCENES = tuple(range(9321001,9321017))
WORKERS = 4

def module():
    sys.path.insert(0,str(PREVIOUS))
    spec=importlib.util.spec_from_file_location("mechanism_expanded_parent",PREVIOUS/"run.py")
    p=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    ds=importlib.util.spec_from_file_location("dual_memory_kernel",p.DUAL/"run.py")
    dual=importlib.util.module_from_spec(ds)
    ds.loader.exec_module(dual)
    p.dual=dual
    return p

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name,obj):
    target=OUT/name
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,target)

def progress(phase,done,total,**kw):
    elapsed=time.perf_counter()-START
    save("progress.json",{"status":"running","phase":phase,"completed":done,"total":total,
         "updated_at_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":round(elapsed,2),
         "remaining_seconds":round(elapsed*(total-done)/done,1) if done else None,**kw})

def verify_source():
    inventory=json.loads((PREVIOUS/"outputs/trace_inventory.json").read_bytes())
    summary=json.loads((PREVIOUS/"outputs/summary.json").read_bytes())
    if sha(PREVIOUS/"outputs/protocol.json")!=summary["protocol_sha256"]:
        raise ValueError("Parent protocol differs from receipt")
    for regime in REGIMES:
        for delay in DELAYS:
            for arm in ARMS:
                seeds=(9231101,9231102,9231103) if arm in ("single_memory","dual_memory") else (8210001,8210002,8210003)
                for seed in seeds:
                    name=f"trace_{regime}_{delay}_{arm}_{seed}.npz"
                    if sha(PREVIOUS/"outputs"/name)!=inventory["files"][name]:
                        raise ValueError(f"Source trace mismatch: {name}")
    return sha(PREVIOUS/"outputs/trace_inventory.json"),summary["protocol_sha256"]

def worker(task):
    import numpy as np
    import torch
    p=module()
    torch.set_num_threads(1)
    regime,delay,arm,seed=task
    bank,_=p.load_models()
    model=bank[(arm,seed)]
    with np.load(PREVIOUS/"outputs"/f"trace_{regime}_{delay}_{arm}_{seed}.npz") as f:
        raw=np.array(f["raw"][:,:TARGET+1],dtype=np.float32)
        action=np.array(f["action"][:,:TARGET+1],dtype=np.float64)
        recorded=np.array(f["estimate"][:,TARGET],dtype=np.float64)
    n=len(raw); length=TARGET+1
    baseline=np.empty((length,n,2),np.float64)
    innovation=np.zeros((length,n),np.float64)
    variance=np.zeros((length,n),np.float64)
    for i in range(n):
        kf=p.linear.DelayedKalman(p.CFG)
        for tick in range(length):
            packets=[]
            if raw[i,tick,2]>.5:
                packets=[p.linear.Packet(tick-delay,tick,float(raw[i,tick,0]))]
            state,scores=kf.step(tick,float(action[i,tick-1]) if tick else 0.,packets)
            baseline[tick,i]=state
            if packets:
                innovation[tick,i],variance[tick,i],_=scores[tick-delay]
    # For fixed covariance and packet schedule, an observation perturbation's
    # Kalman response is linear and independent of packet values and controls.
    response=np.zeros((len(AGES),length,2),np.float64)
    innovation_response=np.zeros((len(AGES),length),np.float64)
    for a,age in enumerate(AGES):
        capture=TARGET-age-delay
        sensor=p.linear.DelayedKalman(p.CFG)
        for tick in range(length):
            arrived=tick-delay
            packets=[p.linear.Packet(arrived,tick,float(arrived==capture))] if arrived>=0 else []
            state,scores=sensor.step(tick,0.,packets)
            response[a,tick]=state
            if packets: innovation_response[a,tick]=scores[arrived][0]
    # Order variants as baseline then (+eps, -eps, +eps/2, -eps/2) per age.
    variant_count=1+4*len(AGES)
    age_index=np.repeat(np.arange(len(AGES)),4)
    pert=np.tile(np.array([EPS[0],-EPS[0],EPS[1],-EPS[1]]),len(AGES))
    batch=n*variant_count
    carry=model.initial(batch)
    with torch.inference_mode():
        for tick in range(length):
            features=np.repeat(raw[:,tick,None,:],variant_count,axis=1)
            kf=np.repeat(baseline[tick,:,None,:],variant_count,axis=1)
            event=np.zeros((n,variant_count,6),np.float32)
            arrived=raw[:,tick,2]>.5
            event[:,0,0]=arrived
            event[:,0,1]=innovation[tick]
            event[:,0,2]=variance[tick]
            event[:,0,3]=delay*p.CFG.dt*arrived
            event[:,1:]=event[:,:1]
            kf[:,1:]+=response[age_index,tick][None,:,:]*pert[None,:,None]
            event[:,1:,1]+=innovation_response[age_index,tick][None,:]*pert[None,:]
            for j,age in enumerate(AGES):
                if tick==TARGET-age:
                    features[:,1+j*4:1+j*4+4,0]+=pert[j*4:j*4+4]
            rt=torch.from_numpy(features.reshape(batch,8))
            et=torch.from_numpy(event.reshape(batch,6))
            kt=torch.from_numpy(kf.astype(np.float32).reshape(batch,2))
            delta,carry,_=model.step(rt,kt,et,carry)
            estimate=kf.reshape(batch,2)+model.gate(delta,rt,tick).numpy()
    estimate=estimate.reshape(n,variant_count,2)
    parity=np.max(np.abs(estimate[:,0]-recorded),axis=1)
    if np.max(parity)>2e-6:
        raise ValueError(f"zero perturbation mismatch {task}: {np.max(parity)}")
    rows=[]
    for i,case in enumerate(SCENES):
        for j,age in enumerate(AGES):
            sub=estimate[i,1+4*j:5+4*j]
            slopes=(sub[0]-sub[1])/(2*EPS[0])
            half=(sub[2]-sub[3])/(2*EPS[1])
            rows.append({"regime":regime,"delay_ms":delay*20,"arm":arm,"seed":seed,
                "case_seed":case,"age_after_arrival_ticks":age,"position_sensitivity":float(slopes[0]),
                "velocity_sensitivity":float(slopes[1]),"max_epsilon_halving_error":float(np.max(np.abs(slopes-half))),
                "zero_replay_max_error":float(parity[i])})
    return rows

def analyze(rows):
    import numpy as np
    rng=np.random.default_rng(9328776)
    out={}
    for regime in REGIMES:
        for delay in (0,40,80):
            for arm in ARMS:
                seeds=(9231101,9231102,9231103) if arm in ("single_memory","dual_memory") else (8210001,8210002,8210003)
                for age in AGES:
                    cell=[r for r in rows if (r["regime"],r["delay_ms"],r["arm"],r["age_after_arrival_ticks"])==(regime,delay,arm,age)]
                    values=np.array([[next(r["position_sensitivity"] for r in cell if r["seed"]==s and r["case_seed"]==c) for c in SCENES] for s in seeds])
                    # Resample checkpoint and scenario IDs as crossed clusters.
                    draws=np.empty(5000)
                    for k in range(len(draws)):
                        draws[k]=values[rng.integers(0,3,3)][:,rng.integers(0,len(SCENES),len(SCENES))].mean()
                    out[f"{regime}_{delay}ms_{arm}_age{age}"]={
                        "position_sensitivity_mean":float(values.mean()),
                        "descriptive_crossed95":np.quantile(draws,[.025,.975]).tolist(),
                        "n_scenes":len(SCENES),"n_checkpoints":3}
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"protocol.json").exists():
        raise FileExistsError("Existing frozen protocol; choose a fresh output path")
    progress("verify_sources",0,1)
    inventory,previous=verify_source()
    plan={"kind":"descriptive perturbation kernel using already-evaluated archived closed-loop histories",
        "locked_utc":datetime.now(timezone.utc).isoformat(),"source_protocol_sha256":previous,
        "source_trace_inventory_sha256":inventory,"code_sha256":sha(Path(__file__)),
        "scenes":SCENES,"regimes":REGIMES,"delay_ticks":DELAYS,"arms":ARMS,"ages_after_arrival":AGES,
        "target_tick":TARGET,"epsilons":EPS,"fit_seeds":"three source fits per arm",
        "prediction":"per-tick known observations and actions fixed. Capture value perturbed, KF and innovation recomputed; linear superposition precomputed with unit observation response.",
        "statistical_scope":"5000 crossed scene and checkpoint cluster percentile resamples, descriptive, no multiplicity correction; reused source histories.",
        "primary_outcome":"signed current position estimate sensitivity per unit measurement perturbation",
        "fallback":"fail entire cell when zero-perturbation replay differs >2e-6"}
    save("protocol.json",plan)
    tasks=[(r,d,a,s) for r in REGIMES for d in DELAYS for a in ARMS
           for s in ((9231101,9231102,9231103) if a in ("single_memory","dual_memory") else (8210001,8210002,8210003))]
    progress("kernel_replay",0,len(tasks))
    rows=[]
    with ProcessPoolExecutor(WORKERS) as pool:
        for n,result in enumerate(pool.map(worker,tasks,chunksize=1),1):
            rows.extend(result)
            progress("kernel_replay",n,len(tasks))
    save("kernel_rows.json",rows)
    progress("bootstrap",0,1)
    analysis=analyze(rows)
    save("analysis.json",analysis)
    save("summary.json",{"status":"completed","elapsed_seconds":round(time.perf_counter()-START,2),
         "cells":len(tasks),"kernel_points":len(rows),"protocol_sha256":sha(OUT/"protocol.json"),
         "max_parity_error":max(r["zero_replay_max_error"] for r in rows),
         "max_step_halving_error":max(r["max_epsilon_halving_error"] for r in rows),
         "hashes":{name:sha(OUT/name) for name in ("kernel_rows.json","analysis.json")}})
    save("progress.json",{"status":"completed","phase":"completed","completed":len(tasks),"total":len(tasks),
         "updated_at_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":round(time.perf_counter()-START,2)})

if __name__=="__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        OUT.mkdir(parents=True,exist_ok=True)
        save("progress.json",{"status":"failed","phase":"failed","error":str(e),
             "updated_at_utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid()})
        raise
