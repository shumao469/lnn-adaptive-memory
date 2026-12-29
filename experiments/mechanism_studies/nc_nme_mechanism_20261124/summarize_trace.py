"""Summarize recorded trajectories by condition, checkpoint and time."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
REGIMES=("q_up","r_up")
DELAYS=(0,2,4)
ARMS=("fixed_tau_fixed_gain","fixed_tau_adaptive_gain","adaptive_tau_fixed_gain",
      "single_memory","dual_memory","timestamp_age_zero")
FACTOR=(8210001,8210002,8210003)
DUAL=(9231101,9231102,9231103)

def main():
    entries={}
    for regime in REGIMES:
        for delay in DELAYS:
            for arm in ARMS:
                seeds=DUAL if arm in ("single_memory","dual_memory") else FACTOR
                per_seed=[]
                for seed in seeds:
                    with np.load(OUT/f"trace_{regime}_{delay}_{arm}_{seed}.npz") as tr:
                        error=tr["estimate"]-tr["truth"]
                        good=tr["event"][:,:,0]>0
                        values={
                            "gain":tr["gain"],
                            "tau_group1_seconds":tr["tau"][:,:,0],
                            "tau_group2_seconds":tr["tau"][:,:,1],
                            "fast_whitened_innovation_power":tr["history"][:,:,0],
                            "slow_whitened_innovation_power":tr["history"][:,:,1],
                            "innovation_lag_product":tr["history"][:,:,2],
                            "absolute_position_error":np.abs(error[:,:,0]),
                            "absolute_velocity_error":np.abs(error[:,:,1]),
                            "accepted_event_fraction":good.astype(float),
                            "squared_command":tr["action"]**2,
                        }
                        per_seed.append({k:np.asarray(v).mean(axis=0) for k,v in values.items()})
                entries[f"{regime}_{delay*20}ms_{arm}"]={
                    k:{"mean":np.mean([s[k] for s in per_seed],axis=0).tolist(),
                       "std_across_fit_seed_means":np.std([s[k] for s in per_seed],axis=0,ddof=1).tolist()}
                    for k in values}
    out={"dt_seconds":0.02,"intervention_tick":200,"samples_per_curve":16,
         "training_seeds_per_arm":3,"scope":"Arithmetic across scenes then across fitted checkpoints; descriptive SD is across three seed means. Historical scalar summaries are part of preexisting models, not a causal memory kernel.",
         "curves":entries}
    (OUT/"timeseries_summary.json").write_text(json.dumps(out,separators=(",",":"),allow_nan=False),encoding="utf8")
    print(len(entries),"condition-by-model time series")
if __name__=="__main__":
    main()
