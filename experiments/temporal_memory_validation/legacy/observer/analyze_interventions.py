"""Analyze matched continued-training and within-checkpoint gain interventions."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "outputs"
summary = json.loads((ROOT/"summary.json").read_bytes())
source = ROOT/"evaluate_frozen_filters.jsonl"
if hashlib.sha256(source.read_bytes()).hexdigest() != summary["result_sha256"][source.name]:
    raise ValueError("Evaluation receipt mismatch")
rows = [json.loads(line) for line in source.read_text().splitlines()]
choices = json.loads((ROOT/"frozen_filters.json").read_bytes())["choices"]
cases = sorted({r["case_seed"] for r in rows})
seeds = sorted({r["optimizer_seed"] for r in rows if r["optimizer_seed"] is not None})
index = {(r["regime"],r["delay"],r["case_seed"],r["optimizer_seed"],r["arm"],r["velocity_filter"]):r
         for r in rows}
result = {}
rng = np.random.default_rng(2026112401)
scenario_weights = rng.multinomial(len(cases), np.full(len(cases), 1/len(cases)), 20000)
fit_weights = rng.multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), 20000)
weights = (fit_weights[:,:,None] * scenario_weights[:,None,:]).reshape(20000,-1)/(len(cases)*len(seeds))
for regime in ("q_up","r_up"):
    for delay in (0,2,4):
        key = f"{regime}_{delay*20}ms"
        result[key] = {}
        for mode in ("calibrated","common_070"):
            result[key][mode] = {}
            for reference in ("fixed_continued","gain_clamped"):
                sample = []
                for seed in seeds:
                    for case in cases:
                        vals = []
                        for arm in ("adaptive_gain",reference):
                            alpha = choices[arm]["chosen"]["alpha"] if mode == "calibrated" else .7
                            row = index[regime,delay,case,seed,arm,alpha]
                            vals.append([row["metrics"]["tracking_rmse"],row["metrics"]["control_energy"]])
                        sample.append(vals)
                arr = np.array(sample)
                means = arr.mean(axis=0)
                draws = np.einsum("ij,jkl->ikl",weights,arr)
                diff = 1000*(draws[:,0,0]-draws[:,1,0])
                gain = 100*(1-draws[:,0,1]/draws[:,1,1])
                result[key][mode][reference] = {
                    "adaptive_minus_reference_tracking_mm":1000*(means[0,0]-means[1,0]),
                    "tracking_diff_95_mm":np.quantile(diff,[.025,.975]).tolist(),
                    "adaptive_torque_saving_pct":100*(1-means[0,1]/means[1,1]),
                    "torque_saving_95_pct":np.quantile(gain,[.025,.975]).tolist(),
                }
output = {"study":"matched adaptive gain comparisons", "fit_seeds":seeds,"scenarios":len(cases),
          "interval":"descriptive crossed scenario/fit percentile bootstrap, 20000 draws",
          "conditions":result}
(ROOT/"gain_contrasts.json").write_text(json.dumps(output,indent=2), encoding="utf8")
