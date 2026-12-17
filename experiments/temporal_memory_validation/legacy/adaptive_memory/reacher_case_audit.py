"""Summarize archived Reacher R-up pairs and their commanded reference motion."""

from collections import Counter, defaultdict
import math
from statistics import fmean

import numpy as np

import reacher
import run as support


KALMAN = "adaptive_kf"
RESIDUAL = "fixed_gain_residual"
TRACK_MM = 5.0
DELAYS = (0, 2, 4)
FIT_COUNT = 3


def _pair_rows(records):
    groups = defaultdict(dict)
    for row in records:
        if row["regime"] != "r_up":
            continue
        seed, optimizer, delay = (row[key] for key in ("case_seed", "optimizer_seed", "delay"))
        arm = row["arm"]
        if delay not in DELAYS or (arm, optimizer is None) not in ((KALMAN, True), (RESIDUAL, False)):
            raise ValueError("Unexpected Reacher arm, optimizer or delay")
        key = (seed, delay)
        if optimizer in groups[key]:
            raise ValueError(f"Duplicate Reacher episode {key} ({optimizer})")
        groups[key][optimizer] = row
    if not groups:
        raise ValueError("No R-up records")
    seeds = {seed for seed, _ in groups}
    if len(groups) != len(seeds) * len(DELAYS):
        raise ValueError("Incomplete R-up scenario by delay census")
    all_fits = {fit for group in groups.values() for fit in group if fit is not None}
    if len(all_fits) != FIT_COUNT:
        raise ValueError("Unexpected checkpoint census")
    for key, group in groups.items():
        if set(group) != {None, *all_fits}:
            raise ValueError(f"Incomplete R-up scene {key}")
        if any(len({r[field] for r in group.values()}) != 1
               for field in ("exogenous_sha256", "sensor_sha256", "torque_sha256")):
            raise ValueError(f"R-up tapes differ among paired arms {key}")
    return groups, sorted(all_fits)


def _reference_features(sim):
    times = np.arange(reacher.SHIFT, reacher.HORIZON)
    q, v = (np.stack(component) for component in zip(*(sim.reference(int(t)) for t in times)))
    phase = times[:, None] * sim.dt * sim.angular_frequency + sim.phases
    a = -sim.amplitudes * sim.angular_frequency**2 * (np.sin(phase) + .72*np.sin(2*phase))
    l1, l2 = sim.lengths
    q1, q12 = q[:, 0], q.sum(axis=1)
    v1, v12 = v[:, 0], v.sum(axis=1)
    vx = -l1*np.sin(q1)*v1 - l2*np.sin(q12)*v12
    vy = l1*np.cos(q1)*v1 + l2*np.cos(q12)*v12
    columns = {
        "amplitude_rad": sim.amplitudes, "frequency_hz": sim.angular_frequency/(2*np.pi),
        "phase_rad": sim.phases, "velocity_rms_rad_s": np.sqrt(np.mean(v*v, axis=0)),
        "acceleration_rms_rad_s2": np.sqrt(np.mean(a*a, axis=0)),
    }
    return {
        **{f"joint_{i+1}_reference_{label}": float(vals[i]) for label, vals in columns.items() for i in range(2)},
        "tip_reference_speed_rms_m_s": float(np.sqrt(np.mean(vx*vx + vy*vy))),
    }


def _audit_rows(records, robots, sim, source):
    groups, fit_seeds = _pair_rows(records)
    rows = []
    for (seed, delay), group in sorted(groups.items()):
        kalman = group[None]
        plant_seed, sensor, _, torque_hash = reacher.exogenous(np, robots, seed, delay, "r_up")
        sim.reset(plant_seed)
        state = sim.state().tolist()
        reference = [sim.amplitudes.tolist(), sim.angular_frequency.tolist(), sim.phases.tolist()]
        tape_hash = reacher.sha(support.encoded({"initial": state, "reference_parameters": reference,
                                             "sensor": sensor.schedule_sha256, "torque": torque_hash}))
        if tape_hash != kalman["exogenous_sha256"] or any(r["initial_state"] != state for r in group.values()):
            raise ValueError(f"Cannot reproduce R-up tape and initial states {(seed, delay)}")
        fit_costs = [group[s]["metrics"]["control_energy"] for s in fit_seeds]
        fit_rmse = [1000*group[s]["metrics"]["tracking_rmse"] for s in fit_seeds]
        kalman_cost = kalman["metrics"]["control_energy"]
        kalman_rmse = 1000 * kalman["metrics"]["tracking_rmse"]
        stats = [*fit_costs, *fit_rmse, kalman_cost, kalman_rmse]
        if not all(math.isfinite(x) and x >= 0 for x in stats) or kalman_cost <= 0:
            raise ValueError(f"Invalid Reacher costs or tracking metrics {(seed, delay)}")
        residual_cost = fmean(fit_costs)
        residual_rmse = fmean(fit_rmse)
        rows.append({
            "source": source, "case_seed": seed, "delay_ticks": delay, "delay_ms": round(sim.dt*1000*delay),
            "exogenous_sha256": tape_hash, "kalman_rmse_mm": kalman_rmse,
            "fixed_mean_rmse_mm": residual_rmse,
            "tracking_difference_mm": residual_rmse - kalman_rmse,
            "kalman_above_5mm": kalman_rmse > TRACK_MM, "fixed_mean_above_5mm": residual_rmse > TRACK_MM,
            "fixed_fits_above_5mm": sum(x > TRACK_MM for x in fit_rmse),
            "kalman_effort_nm2s": kalman_cost, "fixed_mean_effort_nm2s": residual_cost,
            "effort_saved_nm2s": kalman_cost - residual_cost,
            "effort_saved_pct": 100*(1-residual_cost/kalman_cost),
            **{f"fixed_{s}_rmse_mm": x for s, x in zip(fit_seeds, fit_rmse)},
            **{f"fixed_{s}_above_5mm": x > TRACK_MM for s, x in zip(fit_seeds, fit_rmse)},
            **{f"fixed_{s}_effort_nm2s": x for s, x in zip(fit_seeds, fit_costs)},
            **_reference_features(sim),
        })
    return rows, fit_seeds


def _mean(rows, field):
    return fmean(r[field] for r in rows)


def _summarize(rows):
    n = len(rows)
    exceeds = Counter((r["kalman_above_5mm"], r["fixed_mean_above_5mm"]) for r in rows)
    kalman_cost = _mean(rows, "kalman_effort_nm2s")
    saved = _mean(rows, "effort_saved_nm2s")
    return {
        "paired_case_delays": n, "kalman_effort_nm2s": kalman_cost,
        "fixed_mean_effort_nm2s": _mean(rows, "fixed_mean_effort_nm2s"),
        "effort_saved_nm2s": saved, "effort_saved_pct_pooled": 100*saved/kalman_cost,
        "mean_scene_effort_saved_pct": _mean(rows, "effort_saved_pct"),
        "kalman_rmse_mm": _mean(rows, "kalman_rmse_mm"), "fixed_mean_rmse_mm": _mean(rows, "fixed_mean_rmse_mm"),
        "tracking_above_5mm": {
            "kalman": exceeds[True, True] + exceeds[True, False],
            "fixed_fit_mean": exceeds[True, True] + exceeds[False, True],
            "fixed_any_fit": sum(r["fixed_fits_above_5mm"] > 0 for r in rows),
            "fixed_all_fits": sum(r["fixed_fits_above_5mm"] == FIT_COUNT for r in rows),
            "fixed_fit_rollouts": sum(r["fixed_fits_above_5mm"] for r in rows),
            "both_arms_fit_mean": exceeds[True, True],
            "kalman_only_vs_fixed_fit_mean": exceeds[True, False],
            "fixed_fit_mean_only": exceeds[False, True],
        },
    }


def _ratio_difference(pilot, replication):
    e0, e1 = (r["kalman_effort_nm2s"] for r in (pilot, replication))
    d0, d1 = (r["effort_saved_nm2s"] for r in (pilot, replication))
    return {
        "relative_savings_change_percentage_points": 100*(d1/e1 - d0/e0),
        "absolute_savings_contribution_percentage_points": 50*(d1-d0)*(1/e0+1/e1),
        "baseline_effort_contribution_percentage_points": 50*(d1+d0)*(1/e1-1/e0),
    }


def _describe(rows):
    zero = [r for r in rows if r["delay_ticks"] == 0]
    ranks = sorted(zero, key=lambda r: r["kalman_effort_nm2s"])
    quartile = {
        str(i): _summarize(list(g)) for i, g in enumerate(np.array_split(ranks, 4), 1) if len(g)
    }
    acc_fields = [f"joint_{i}_reference_acceleration_rms_rad_s2" for i in (1, 2)]
    reference = acc_fields + [f"joint_{i}_reference_velocity_rms_rad_s" for i in (1, 2)]
    motion = {
        "all": {key: _mean(zero, key) for key in reference},
        "kalman_above_5mm": None, "kalman_at_most_5mm": None, "pearson_by_feature": {},
    }
    for flag, label in ((True, "kalman_above_5mm"), (False, "kalman_at_most_5mm")):
        group = [r for r in zero if r["kalman_above_5mm"] == flag]
        if group:
            motion[label] = {key: _mean(group, key) for key in reference}
    for key in reference:
        x = [r[key] for r in zero]
        corrs = {}
        for outcome in ("kalman_effort_nm2s", "effort_saved_nm2s", "kalman_rmse_mm"):
            y = [r[outcome] for r in zero]
            corrs[outcome] = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else None
        motion["pearson_by_feature"][key] = corrs
    tails = defaultdict(list)
    for r in rows:
        if r["kalman_above_5mm"] or r["fixed_fits_above_5mm"] > 0:
            tails[r["case_seed"]].append(r["delay_ticks"])
    cols = ("case_seed", "delay_ms", "kalman_rmse_mm", "fixed_mean_rmse_mm", "fixed_fits_above_5mm",
            *acc_fields)
    return {
        "overall": _summarize(rows),
        "by_delay_ticks": {str(d): _summarize([r for r in rows if r["delay_ticks"] == d]) for d in DELAYS},
        "zero_delay_kalman_effort_quartiles": quartile, "zero_delay_reference_motion": motion,
        "scenes_with_any_fit_or_kalman_above_5mm": len(tails),
        "exceeding_delay_ticks_by_scene": {str(k): v for k, v in tails.items()},
        "worst_case_delays_by_larger_arm_mean_rmse": [
            {key: r[key] for key in cols} for r in sorted(
                rows, key=lambda r: max(r["kalman_rmse_mm"], r["fixed_mean_rmse_mm"]), reverse=True)[:12]
        ],
    }


def audit(pilot_rows, replication_rows, robots):
    """Return auditable aggregate fields and a flat paired row per archived R-up scene and delay."""
    sim = robots._Simulator(reacher.TASK)
    try:
        pilot, pilot_fits = _audit_rows(pilot_rows, robots, sim, "pilot")
        replication, replication_fits = _audit_rows(replication_rows, robots, sim, "replication")
    finally:
        sim.close()
    if pilot_fits != replication_fits:
        raise ValueError("The two studies must reuse the same fits")
    p, r = _describe(pilot), _describe(replication)
    summary = {
        "fit_seeds": pilot_fits,
        "tracking_threshold_mm": TRACK_MM,
        "ratio_definition": "Mean paired effort saving divided by mean adaptive KF effort in the same cohort.",
        "difference_decomposition": "Average counterfactual substitution orders for numerator and denominator of the ratio.",
        "reference_associations": "Descriptive correlations within each independent scene bank at 0 ms.",
        "pilot": p, "replication": r,
        "relative_effort_saving_change": _ratio_difference(p["overall"], r["overall"]),
        "relative_effort_saving_change_by_delay_ticks": {
            str(d): _ratio_difference(p["by_delay_ticks"][str(d)], r["by_delay_ticks"][str(d)]) for d in DELAYS
        },
    }
    return summary, pilot + replication
