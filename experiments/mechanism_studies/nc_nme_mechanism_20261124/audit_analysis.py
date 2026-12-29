"""Audit completed exploratory mechanism run and paired within-family contrasts."""
import hashlib
import json
from pathlib import Path
import time
import importlib.util
import numpy as np
import run as experiment

# The original driver is run as __main__; importing it as "run" for this
# read-only audit would otherwise resolve its own dual-memory import to itself.
spec=importlib.util.spec_from_file_location("dual_memory_audit", experiment.DUAL/"run.py")
dual_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dual_module)
experiment.dual=dual_module

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
def read(name):
    return json.loads((OUT/name).read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    receipt=read("summary.json")
    for name,h in receipt["hashes"].items():
        assert digest(OUT/name)==h, name
    assert digest(OUT/"protocol.json")==receipt["protocol_sha256"]
    rows=read("feedback.json")
    lookup={(r["regime"],r["delay_ms"],r["case_seed"],r["arm"],r["seed"]):r for r in rows}
    assert len(lookup)==len(rows)==1824
    for r in experiment.REGIMES:
        for d in (0,40,80):
            for case in experiment.TEST:
                ids={x["tape_sha256"] for x in rows if (x["regime"],x["delay_ms"],x["case_seed"])==(r,d,case)}
                assert len(ids)==1
    pairs=(("fixed_tau_adaptive_gain","fixed_tau_fixed_gain",experiment.FACTOR_SEEDS),
           ("adaptive_tau_fixed_gain","fixed_tau_fixed_gain",experiment.FACTOR_SEEDS),
           ("dual_memory","single_memory",experiment.DUAL_SEEDS),
           ("timestamp_age_zero","fixed_tau_adaptive_gain",experiment.FACTOR_SEEDS))
    metrics=("position_rmse","velocity_rmse","tracking_rmse","control_energy","saturation")
    rng=np.random.default_rng(9323411)
    k=4000
    seed_ix=rng.integers(0,3,size=(k,3))
    scene_ix=rng.integers(0,len(experiment.TEST),size=(k,len(experiment.TEST)))
    output={}
    for a,b,seeds in pairs:
        cells={}
        for regime in experiment.REGIMES:
            for delay in (0,40,80):
                values=np.array([[[lookup[(regime,delay,c,a,s)]["metrics"][m]-
                                      lookup[(regime,delay,c,b,s)]["metrics"][m] for m in metrics]
                                  for c in experiment.TEST] for s in seeds])
                resampled=np.empty((k,len(metrics)))
                for i in range(k):
                    resampled[i]=values[seed_ix[i]][:,scene_ix[i]].mean(axis=(0,1))
                ra=[lookup[(regime,delay,c,a,s)]["metrics"]["recovery_seconds"] for s in seeds for c in experiment.TEST]
                rb=[lookup[(regime,delay,c,b,s)]["metrics"]["recovery_seconds"] for s in seeds for c in experiment.TEST]
                cells[f"{regime}_{delay}ms"]={m:{"difference":float(values[:,:,j].mean()),
                    "paired95":np.quantile(resampled[:,j],[.025,.975]).tolist()} for j,m in enumerate(metrics)}
                cells[f"{regime}_{delay}ms"]["recovery"]={"candidate_censored":sum(v is None for v in ra),
                    "control_censored":sum(v is None for v in rb),"per_arm":len(ra),
                    "candidate_observed_median_s":float(np.median([v for v in ra if v is not None])) if any(v is not None for v in ra) else None,
                    "control_observed_median_s":float(np.median([v for v in rb if v is not None])) if any(v is not None for v in rb) else None}
        output[f"{a}_minus_{b}"]=cells
    bank,_=experiment.load_models()
    parity=[]
    for regime in experiment.REGIMES:
        for arm in ("fixed_tau_fixed_gain","single_memory","dual_memory"):
            seed=experiment.DUAL_SEEDS[0] if arm in ("single_memory","dual_memory") else experiment.FACTOR_SEEDS[0]
            p=OUT/f"trace_{regime}_2_{arm}_{seed}.npz"
            with np.load(p) as trace:
                replay=experiment.fixed_history_predict(bank[(arm,seed)],trace["raw"][0],trace["action"][0],
                                                        2,278,0.,300)
                diff=float(np.max(np.abs(replay-trace["estimate"][0,300])))
            parity.append({"regime":regime,"arm":arm,"absolute_max_state_difference":diff})
    kernel=read("kernel.json")
    summary={"scope":"Exploratory within-family comparisons, crossed scenario and fit percentile bootstrap, no multiple-comparison correction. 3 fits and 16 scenes, separate training histories across single/dual vs factorial. Recovery uses per-rollout baseline; observed medians exclude censored runs.",
             "pairs":output,"replay_zero_perturbation_parity":parity,
             "kernel_max_eps_halving_difference":max(x["finite_difference_error"] for x in kernel),
             "kernel_pass_parity_2e-6":all(x["absolute_max_state_difference"]<2e-6 for x in parity)}
    (OUT/"paired_analysis.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print("written", "max replay discrepancy",max(x["absolute_max_state_difference"] for x in parity),
          "max finite diff discrepancy",summary["kernel_max_eps_halving_difference"])

if __name__=="__main__":
    main()
