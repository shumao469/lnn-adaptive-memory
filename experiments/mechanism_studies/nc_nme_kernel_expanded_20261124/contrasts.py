"""Paired exploratory kernel contrasts across archived closed-loop histories."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
summary=json.loads((OUT/"summary.json").read_bytes())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(OUT/"kernel_rows.json")==summary["hashes"]["kernel_rows.json"]
rows=json.loads((OUT/"kernel_rows.json").read_bytes())
lookup={(r["regime"],r["delay_ms"],r["arm"],r["seed"],r["case_seed"],r["age_after_arrival_ticks"]):r for r in rows}
f=(8210001,8210002,8210003)
d=(9231101,9231102,9231103)
cases=tuple(range(9321001,9321017))
comparisons=(("fixed_tau_adaptive_gain","fixed_tau_fixed_gain",f),
             ("adaptive_tau_fixed_gain","fixed_tau_fixed_gain",f),
             ("dual_memory","single_memory",d))
conditions=[(a,b,seeds,r,delay,age) for a,b,seeds in comparisons for r in ("q_up","r_up")
            for delay in (0,40,80) for age in (2,5,10,20,40,80)]
values=np.stack([np.array([[lookup[r,delay,a,seed,case,age]["position_sensitivity"]-
                            lookup[r,delay,b,seed,case,age]["position_sensitivity"]
                            for case in cases] for seed in seeds]).reshape(-1)
                 for a,b,seeds,r,delay,age in conditions],axis=1)
rng=np.random.default_rng(9328779)
n=100000
fit=rng.multinomial(3,[1/3]*3,size=n)/3
scene=rng.multinomial(16,[1/16]*16,size=n)/16
weights=(fit[:,:,None]*scene[:,None,:]).reshape(n,48)
draws=weights@values
alpha=.05/len(conditions)
lo,hi=np.quantile(draws,[alpha/2,1-alpha/2],axis=0)
out={"scope":"exploratory paired kernel contrasts on previously evaluated histories, 100000 crossed-cluster bootstrap replicates, 108 two-sided Bonferroni comparisons; 3 source fits, 16 shared scenario IDs, no independent confirmatory inference",
     "tests":len(conditions),"family_alpha":.05,"quantile_tail_count_approx":n*alpha/2,
     "source_kernel_sha256":digest(OUT/"kernel_rows.json"),"contrasts":[]}
for i,(a,b,seeds,r,delay,age) in enumerate(conditions):
    out["contrasts"].append({"regime":r,"delay_ms":delay,"candidate":a,"control":b,
        "age_after_arrival_ticks":age,"signed_position_sensitivity_difference":float(values[:,i].mean()),
        "bonferroni_crossed95":[float(lo[i]),float(hi[i])]})
(OUT/"paired_kernel_contrasts.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
print("Saved paired contrasts", len(conditions), "tail bootstrap count", out["quantile_tail_count_approx"])
