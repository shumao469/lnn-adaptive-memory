"""Write and freeze the cart-pole paired-validation manifest before evaluation."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
summary=json.loads((H/'cartpole_train_development_summary.json').read_text())
checks={m['checkpoint']:m['sha256'] for m in summary['metrics']}
for name,digest in checks.items():
 if sha(H/name)!=digest:raise RuntimeError(f'checkpoint hash mismatch: {name}')
protocol={
 'title':'Cart-pole adaptive and robust Kalman paired new-scene validation',
 'status':'frozen before restart evaluation; fresh scenes after interrupted partial run; development and smoke seeds excluded',
 'scope':'new scenario validation of existing frozen neural checkpoints; not protected S3 holdout',
 'evaluation_scenes':list(range(1951001,1951065)),
 'conditions':[[r,d,t] for r in ('q_up','r_up') for d in (0,1,2) for t in (0.0,0.08)],
 'fits':[21,22,23],
 'methods':'fixed-gain neural residual (3 fits), adaptive-gain neural residual (3 fits), nominal delayed KF, innovation-adaptive delayed KF, Huber robust delayed KF, full-state controller oracle',
 'adaptive_kalman':'bounded EWMA of accepted capture-aligned normalized innovation squared; alpha=0.10; process covariance multiplier clipped to [0.5,4.0]; update used only for future transitions; no Q/R regime or switch labels',
 'robust_kalman':'capture-aligned nominal delayed KF with standardized innovation clipped at +/-2.5 predicted SD',
 'shared_design':'same nominal KF residual base, controller, force/sensor exogenous tapes, acquisition/delivery times, and first-order actuator; force-squared integral accumulated at MuJoCo substeps; all methods drive their own plant',
 'primary_unit':'scenario seed; average the three neural fits within each seed and condition; then equally average the 12 condition-specific paired effects within seed',
 'primary_comparisons':['adaptive-gain neural vs innovation-adaptive KF','adaptive-gain neural vs Huber robust KF'],
 'practical_thresholds':{
   'control_effort':'For each comparator, the one-sided familywise 95% lower confidence bound for relative reduction in integrated applied force squared must be at least 20%.',
   'pole_tracking':'One-sided familywise 95% upper bound for neural minus comparator pole-angle RMSE must be <=0.010 rad. This equals 5% of the simulator fall boundary (0.20 rad).',
   'cart_tracking':'One-sided familywise 95% upper bound for neural minus comparator cart-position RMSE must be <=0.045 m. This equals 5% of the rail boundary (0.90 m).',
   'failure':'One-sided familywise 95% upper bound for neural minus comparator failure-risk difference must be <=0.05.',
   'joint_release':'All four criteria must pass against both Kalman comparators. If any arm has failures, force-cost benefit is reported as censored and the joint release fails.'},
 'inference':'Per-seed paired contrasts, Student t one-sided bounds with Bonferroni alpha=0.05/8 over 2 comparators x 4 endpoints; all condition-wise results are secondary and descriptive. No outcomes from evaluation scenes used to tune observers or thresholds.',
 'failure_definition':'Existing MuJoCo cart/pole termination rules: pole angle exceeds 0.20 rad, cart displacement reaches 0.90 m, velocity exceeds 30 SI units, or numerical failure; padded RMSE is reported as implemented.',
 'source_sha256':{n:sha(H/n) for n in ('cartpole_kalman_baselines.py','cartpole_kalman_validation.py','cartpole_interface.py','cartpole_innovation.py','cartpole_gain_model.py')},
 'checkpoint_sha256':checks,
 'smoke_scenes':[1959001,1959002],
 'created_utc':datetime.now(timezone.utc).isoformat()
}
out=H/'cartpole_kalman_validation_protocol.json'
if out.exists():raise RuntimeError('refusing to overwrite frozen protocol')
out.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(json.dumps({'protocol':str(out),'sha256':sha(out),'scenes':len(protocol['evaluation_scenes']),'conditions':len(protocol['conditions']),'rollouts':64*12*(2*3+4)},indent=2))
