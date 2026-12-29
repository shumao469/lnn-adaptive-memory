"""Larger independent paired check of first-event innovation matching."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "nc_adaptive_memory_20261116"
OUT = ROOT / "outputs"
sys.path.insert(0, str(SOURCE))
import linear
import numpy as np

CFG = replace(linear.Config(), horizon=201)
SEEDS = tuple(range(9330001, 9330513))
START = time.monotonic()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name, value):
    temp = OUT / (name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(temp, OUT / name)

def progress(stage, done, total, start):
    elapsed = time.monotonic() - start
    remaining = (total-done)*elapsed/done if done else None
    write("progress.json", {"status":"running", "phase":stage, "completed":done, "total":total,
         "pid":os.getpid(), "updated_at_utc":datetime.now(timezone.utc).isoformat(),
         "elapsed_seconds":round(time.monotonic()-START,2),
         "remaining_seconds":round(remaining,1) if remaining is not None else None})

def sample(seed):
    result = {"seed":seed}
    for regime in ("q_up","r_up"):
        tape = linear.generate_tape(CFG, regime, 0, seed, quality_available=False)
        row = linear.rollout(CFG, tape, method="fixed_kf", closed_loop=False)
        event = row["event_records"][-1]
        if event["source_tick"] != CFG.change_tick or event["arrival_tick"] != CFG.change_tick:
            raise ValueError("First postchange event was not delivered at onset")
        result[regime] = event["innovation"] / np.sqrt(event["innovation_var"])
    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {
        "kind":"supplementary_predeclared_onset_innovation_development_check",
        "locked_at_utc":datetime.now(timezone.utc).isoformat(),
        "source_sha256":digest(SOURCE/"linear.py"),"code_sha256":digest(Path(__file__)),
        "seed_range_inclusive":[SEEDS[0],SEEDS[-1]],"n_paired_seeds":len(SEEDS),
        "distinct_from_core_development":[9320001,9320016],"distinct_from_core_evaluation":[9321001,9321016],
        "config":asdict(CFG),"delay_ticks":0,
        "outcomes":"Q-R paired mean differences of squared whitened innovation and absolute whitened innovation; 95% percentile paired-bootstrap intervals. Ratios of variances and mean squares are descriptive.",
        "bootstrap_seed":9339991,"bootstrap_replicates":20000,
        "scope":"independent development samples, first post-switch capture, nominal fixed KF and replayed fixed actions; later closed-loop innovations are not assumed equal",
    }
    write("protocol.json",plan)
    stage=time.monotonic()
    progress("paired_first_innovation",0,len(SEEDS),stage)
    rows=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for result in pool.map(sample,SEEDS,chunksize=4):
            rows.append(result)
            if len(rows)%16==0:
                progress("paired_first_innovation",len(rows),len(SEEDS),stage)
    q=np.array([v["q_up"] for v in rows])
    r=np.array([v["r_up"] for v in rows])
    rng=np.random.default_rng(9339991)
    idx=rng.integers(0,len(rows),size=(20000,len(rows)))
    contrasts={}
    for name,left,right in (("z_squared",q*q,r*r),("absolute_z",abs(q),abs(r))):
        diff=left-right
        sampled=diff[idx].mean(axis=1)
        contrasts[name]={"q_mean":float(left.mean()),"r_mean":float(right.mean()),
                         "paired_q_minus_r":float(diff.mean()),
                         "paired_bootstrap95":np.quantile(sampled,[.025,.975]).tolist(),
                         "sample_standard_error":float(np.std(diff,ddof=1)/np.sqrt(len(diff)))}
    write("paired_innovations.json",rows)
    write("analysis.json",{"calibration_theory":linear.calibration_report(CFG),"n":len(rows),
                          "first_event":contrasts,
                          "interpretation":"Equal theoretical variance at first capture with matching prior is by design. The bootstrap intervals quantify sample uncertainty; equivalence requires a prespecified tolerance."})
    write("summary.json",{"status":"completed","n_paired":len(rows),
         "elapsed_seconds":round(time.monotonic()-START,2),
         "hashes":{name:digest(OUT/name) for name in ("protocol.json","analysis.json","paired_innovations.json")}})
    write("progress.json",{"status":"completed","phase":"completed","completed":len(rows),"total":len(rows),
         "updated_at_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":round(time.monotonic()-START,2)})

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        OUT.mkdir(parents=True,exist_ok=True)
        write("progress.json",{"status":"failed","phase":"failed","error":str(exc),
              "updated_at_utc":datetime.now(timezone.utc).isoformat()})
        raise
