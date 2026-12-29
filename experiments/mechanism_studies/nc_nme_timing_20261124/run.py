"""Prospective paired capture-timestamp ablation and onset equivalence check."""
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"nc_adaptive_memory_20261116"
CORE=ROOT.parent/"nc_nme_mechanism_20261124"
OUT=ROOT/"outputs"
sys.path.insert(0,str(BASE))
import linear
import factorial_events as events
import numpy as np
from scipy.stats import t as student_t

spec=importlib.util.spec_from_file_location("mechanism_core", CORE/"run.py")
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

START=time.perf_counter()
MATCH_IDS=tuple(range(9340001,9344097))
TEST_IDS=tuple(range(9350001,9350033))
FIT_IDS=core.FACTOR_SEEDS
MODES=("aligned","residual_age_zero","all_age_zero")
MARGIN=.4

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name,value):
    tmp=OUT/(name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,OUT/name)

def progress(phase,done,total,started,**extra):
    seconds=time.perf_counter()-started
    write("progress.json",{"status":"running","phase":phase,"completed":done,
          "total":total,"pid":os.getpid(),"updated_at_utc":datetime.now(timezone.utc).isoformat(),
          "elapsed_seconds":round(time.perf_counter()-START,2),
          "remaining_seconds":round(seconds*(total-done)/done,1) if done else None,**extra})

def first_pair(seed):
    cfg=replace(linear.Config(),horizon=201)
    result={}
    for regime in ("q_up","r_up"):
        tape=linear.generate_tape(cfg,regime,0,seed,quality_available=False)
        event=linear.rollout(cfg,tape,method="fixed_kf",closed_loop=False)["event_records"][-1]
        if event["source_tick"]!=cfg.change_tick:
            raise ValueError("Unexpected first source")
        result[regime]=event["innovation"]/math.sqrt(event["innovation_var"])
    return result["q_up"],result["r_up"]

class ArrivalStampedSensor(events.CausalSensor):
    """Treat every available delayed observation as if captured when it arrives."""
    def step(self,tick,state,previous_action):
        if tick in self.captures:
            packet=self.captures[tick]
            value=float(state[0]+self.noise[tick])
            self.queue[packet.arrival_tick]=linear.Packet(
                tick,packet.arrival_tick,value,packet.quality,packet.quality_present)
        actual=self.queue.pop(tick,None)
        reported=linear.Packet(tick,tick,actual.value,actual.quality,actual.quality_present) if actual else None
        current,scores=self.observer.step(tick,float(previous_action),[reported] if reported else ())
        event=(0.,)*len(events.EVENT_FEATURES)
        if reported:
            innovation,variance,_=scores[tick]
            event=(1.,innovation,variance,0.,reported.quality,reported.quality_present)
            self.latest=reported
        last=self.latest
        age=(tick-last.source_tick)*self.dt if last else (tick+1)*self.dt
        raw=(last.value if last else 0.,last is not None,reported is not None,
             age,self.dt,previous_action,last.quality if last else 0.,
             last.quality_present if last else 0.)
        return raw,current,event

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bank,hashes=core.load_models()
    model_hash={name:sha for name,sha in hashes.items() if name.startswith("seed_821")}
    plan={"locked_at_utc":datetime.now(timezone.utc).isoformat(),
          "scope":"Post-development simulation, no protected holdout.",
          "code_sha256":digest(Path(__file__)),"core_sha256":digest(CORE/"run.py"),
          "linear_sha256":digest(BASE/"linear.py"),"factorial_events_sha256":digest(BASE/"factorial_events.py"),
          "checkpoint_sha256":model_hash,
          "equivalence":{"seed_range":[MATCH_IDS[0],MATCH_IDS[-1]],"n_pairs":len(MATCH_IDS),
                         "endpoint":"paired mean whitened innovation squared, Q minus R",
                         "criterion":"two one-sided paired t tests, 5% each, equivalently 90% two-sided t interval inside [-0.4,0.4]",
                         "margin":MARGIN,"margin_basis":"approximately 10% of expected normalized post-change variance (about 4), chosen as an engineering similarity target before sampling",
                         "scope":"zero delay, identical prehistory and fixed-action, first post-change sample only"},
          "closed_loop":{"seed_range":[TEST_IDS[0],TEST_IDS[-1]],"scenarios":len(TEST_IDS),
                         "checkpoint_seed":FIT_IDS,"regimes":["q_up","r_up"],
                         "physical_delay_ms":[0,40,80],"modes":MODES,
                         "all_age_zero":"at real arrival, mislabel capture as current control tick to both KF and residual; no future observation",
                         "residual_age_zero":"true capture timestamp retained by KF, only residual age inputs zeroed",
                         "aligned":"both receive correct capture time",
                         "metrics":["position_rmse","velocity_rmse","tracking_rmse","control_energy"],
                         "bootstrap":"paired scenario and fit crossed bootstrap 20,000 draws, Bonferroni family 2 interventions × 6 cells × 2 outcomes =24",
                         "zero_delay_check":"all_age_zero must match aligned trajectory exactly at zero physical delay",
                         "controller":"same frozen PD and plant paired random tape",
                         "interpretation":"scored on plant trajectories produced by each observer; mislabelled observations remain available only upon arrival."}}
    write("protocol.json",plan)
    stage=time.perf_counter()
    progress("first_innovation_equivalence",0,len(MATCH_IDS),stage)
    pairs=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for pair in pool.map(first_pair,MATCH_IDS,chunksize=16):
            pairs.append(pair)
            if len(pairs)%64==0:
                progress("first_innovation_equivalence",len(pairs),len(MATCH_IDS),stage)
    pairs=np.asarray(pairs)
    delta=pairs[:,0]**2-pairs[:,1]**2
    n=len(delta); mean=float(delta.mean()); se=float(delta.std(ddof=1)/math.sqrt(n))
    quantile=float(student_t.ppf(.95,n-1))
    ci=[mean-quantile*se,mean+quantile*se]
    equivalence={"n_pairs":n,"q_mean_z2":float(np.mean(pairs[:,0]**2)),
                 "r_mean_z2":float(np.mean(pairs[:,1]**2)),"mean_q_minus_r":mean,
                 "standard_error":se,"margin":MARGIN,"confidence_90_t":ci,
                 "tost_p_lower":float(student_t.sf((mean+MARGIN)/se,n-1)),
                 "tost_p_upper":float(student_t.cdf((mean-MARGIN)/se,n-1)),
                 "equivalent":bool(ci[0]>-MARGIN and ci[1]<MARGIN)}
    write("equivalence.json",equivalence)
    stage=time.perf_counter()
    total=2*3*len(MODES)*len(FIT_IDS)*len(TEST_IDS)
    done=0
    rows=[]
    original_sensor=events.CausalSensor
    try:
        for regime in ("q_up","r_up"):
            for delay in (0,2,4):
                tapes,identities=core.tapes(regime,delay,TEST_IDS)
                for seed in FIT_IDS:
                    model=bank["fixed_tau_adaptive_gain",seed]
                    aligned_trace=None
                    for mode in MODES:
                        events.CausalSensor=ArrivalStampedSensor if mode=="all_age_zero" else original_sensor
                        trace=core.batch(tapes,model,mode=="residual_age_zero")
                        if mode=="aligned":
                            aligned_trace=trace
                        if delay==0:
                            for variable in ("truth","estimate","action"):
                                if not np.allclose(trace[variable],aligned_trace[variable],rtol=0,atol=1e-10):
                                    raise ValueError("Zero-delay negative control differs: "+variable)
                        for i,tape in enumerate(tapes):
                            value=core.metrics(tape,{k:v[i] for k,v in trace.items()})
                            rows.append({"regime":regime,"delay_ms":delay*20,"seed":seed,
                                         "case_seed":tape.scenario.seed,"mode":mode,
                                         "tape_sha256":identities[i],"metrics":value})
                        done+=len(tapes)
                        progress("paired_timing_closed_loop",done,total,stage,mode=mode,regime=regime,delay_ms=delay*20)
    finally:
        events.CausalSensor=original_sensor
    write("feedback.json",rows)
    stage=time.perf_counter()
    progress("paired_analysis",0,1,stage)
    lookup={(r["regime"],r["delay_ms"],r["seed"],r["case_seed"],r["mode"]):r["metrics"] for r in rows}
    generator=np.random.default_rng(9359991)
    seedw=generator.multinomial(len(FIT_IDS),[1/len(FIT_IDS)]*len(FIT_IDS),20000)
    scenew=generator.multinomial(len(TEST_IDS),[1/len(TEST_IDS)]*len(TEST_IDS),20000)
    weights=(seedw[:,:,None]*scenew[:,None,:]).reshape(20000,-1)/(len(FIT_IDS)*len(TEST_IDS))
    results={}
    for regime in ("q_up","r_up"):
        for delay in (0,40,80):
            key=f"{regime}_{delay}ms"
            results[key]={}
            for mode in MODES[1:]:
                results[key][mode]={}
                for metric in ("tracking_rmse","position_rmse","velocity_rmse","control_energy"):
                    diff=np.array([lookup[regime,delay,seed,case,mode][metric]-
                                   lookup[regime,delay,seed,case,"aligned"][metric]
                                   for seed in FIT_IDS for case in TEST_IDS])
                    draw=weights@diff
                    bounds=[.025,.975] if metric not in ("tracking_rmse","control_energy") else [.05/24/2,1-.05/24/2]
                    results[key][mode][metric]={"difference":float(diff.mean()),
                        "interval":np.quantile(draw,bounds).tolist(),
                        "interval_kind":"Bonferroni family 24" if metric in ("tracking_rmse","control_energy") else "descriptive 95%"}
    write("analysis.json",{"scope":"matched checkpoints and scenarios, 3 fits, 32 new scenes",
                           "zero_delay_negative_control":"passed for both interventions",
                           "conditions":results})
    write("summary.json",{"status":"completed","n_match_pairs":len(MATCH_IDS),
          "n_closed_loop_rollouts":len(rows),"elapsed_seconds":round(time.perf_counter()-START,2),
          "hashes":{name:digest(OUT/name) for name in ("protocol.json","equivalence.json","feedback.json","analysis.json")}})
    write("progress.json",{"status":"completed","phase":"completed","completed":total,"total":total,
          "updated_at_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":round(time.perf_counter()-START,2)})

if __name__=="__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        OUT.mkdir(parents=True,exist_ok=True)
        write("progress.json",{"status":"failed","phase":"failed","error":str(error),
              "pid":os.getpid(),"updated_at_utc":datetime.now(timezone.utc).isoformat()})
        raise
