"""Exact realized-trajectory accounting for paired fixed-PD feedback runs.

This does not estimate causal mediation: the two observers' errors are taken
on their own closed-loop histories. Any exogenous mismatch or inconsistent
controller is rejected. Float64 replay is preferred; quantized float32 traces
are checked against a documented numerical tolerance.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np


COMPONENTS = ("prechange_state", "position_estimation", "velocity_estimation", "actuator_clipping")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_max(real, calculated, atol, label):
    err = np.max(np.abs(np.asarray(real) - np.asarray(calculated)), initial=0.)
    if not np.isfinite(err) or err > atol:
        raise ValueError(f"{label} mismatch: max error {err:.8g} > tolerance {atol:.8g}")
    return float(err)


def _as_trace(inputs, horizon, reference):
    original = [np.asarray(inputs[k]) for k in ("truth", "estimate", "action")]
    _require(all(x.dtype.kind in "f" and x.dtype.itemsize >= 4 for x in original),
             "Expected finite floating trajectory arrays (float32/float64)")
    is_float32 = any(x.dtype.itemsize == 4 for x in original)
    truth, estimate, action = [x.astype(np.float64, copy=False) for x in original]
    if action.shape == (horizon, 1):
        action = action[:, 0]
    _require(truth.shape == estimate.shape == (horizon, 2) and action.shape == (horizon,) and
             all(np.isfinite(x).all() for x in (truth, estimate, action)),
             "Expected truth/estimate [T,2] and action [T] for every paired trajectory")
    if "reference" in inputs:
        supplied = np.asarray(inputs["reference"], dtype=np.float64)
        ref_tol = (2.e-7 if is_float32 else 1.e-12) * max(1., float(np.max(np.abs(reference))))
        _require(supplied.shape == reference.shape, "Reference shape mismatch")
        _check_max(supplied, reference, ref_tol, "Paired reference")
    return truth, estimate, action, is_float32


def _normalized_pct(value, baseline_mse):
    return 100. * value / baseline_mse if baseline_mse > 0. else None


def _action_metrics(trajectory, reference, gains, limit, start, action_atol):
    truth, estimate, action, _ = trajectory
    error = estimate - truth
    # raw u uses the estimate. oracle u* is diagnostic on the *same* true state.
    raw = (reference - estimate) @ gains
    oracle = (reference - truth) @ gains
    p_error, v_error = -gains[0]*error[:, 0], -gains[1]*error[:, 1]
    _check_max(raw-oracle, p_error+v_error, 1.e-11*max(1., float(np.max(np.abs(raw)))),
               "Linear controller position/velocity action decomposition")
    clipping = action - raw
    clip_mismatch = _check_max(action, np.clip(raw, -limit, limit), action_atol,
                               "Recorded clipped fixed-PD action")
    clipped_relative_oracle = action - np.clip(oracle,-limit,limit)
    sl = slice(start, None)
    dp, dv = p_error[sl], v_error[sl]
    unclipped_components = {
        "position": float(np.mean(dp**2)),
        "velocity": float(np.mean(dv**2)),
        "position_velocity_cross": float(2.*np.mean(dp*dv)),
    }
    action_mse = float(np.mean((dp+dv)**2))
    _check_max(action_mse, math.fsum(unclipped_components.values()),
               1.e-12*max(1., action_mse), "Action MSE component accounting")
    return error, clipping, {
        "position_bias": float(np.mean(error[sl, 0])),
        "velocity_bias": float(np.mean(error[sl, 1])),
        "position_rmse": float(np.sqrt(np.mean(error[sl, 0]**2))),
        "velocity_rmse": float(np.sqrt(np.mean(error[sl, 1]**2))),
        "mean_command": float(np.mean(action[sl])),
        "command_rms": float(np.sqrt(np.mean(action[sl]**2))),
        "unclipped_action_error_bias": float(np.mean(dp+dv)),
        "unclipped_action_error_mse": action_mse,
        "unclipped_action_mse_contributions": unclipped_components,
        "clipped_action_error_bias": float(np.mean(clipped_relative_oracle[sl])),
        "clipped_action_error_mse": float(np.mean(clipped_relative_oracle[sl]**2)),
        "actuator_clipping_rms": float(np.sqrt(np.mean(clipping[sl]**2))),
        "saturated_ticks": int(np.count_nonzero(np.abs(action[sl]) >= limit)),
        "max_recorded_action_mismatch": clip_mismatch,
    }


def decompose(cfg, tape, candidate, baseline):
    """Decompose post-change candidate-minus-baseline tracking MSE exactly.

    The realized state difference starts with the actual difference at
    change_tick. From then on the common reference and process increments
    cancel under the fixed PD law and common plant dynamics. For each saved
    tick t, F[t+1], B[t+1] and action[t] generate t+1. Terms are split into
    pre-change carry, position/velocity estimation-error forcing, and clipping.
    """
    horizon, start = int(cfg.horizon), int(cfg.change_tick)
    _require(type(cfg.change_tick) is int and 0 < start < horizon >= 3, "Invalid fixed diagnostic horizon")
    gains = np.array([cfg.kp, cfg.kd], dtype=np.float64)
    limit = float(cfg.max_abs_action)
    f, b, w, reference = [np.asarray(getattr(tape,k),dtype=np.float64) for k in
                          ("f", "b", "process_increments", "reference")]
    _require(f.shape == (horizon,2,2) and b.shape == w.shape == reference.shape == (horizon,2) and
             np.isfinite(gains).all() and np.all(gains > 0.) and math.isfinite(limit) and limit > 0. and
             all(np.isfinite(v).all() for v in (f,b,w,reference)), "Invalid common plant/control tape")
    c, a = _as_trace(candidate,horizon,reference), _as_trace(baseline,horizon,reference)
    truth_scale = max(1., float(np.max(np.abs(c[0]))), float(np.max(np.abs(a[0]))))
    fp32 = c[3] or a[3]
    # A single saved position/velocity can lose an ulp at every tick. The larger
    # decomposition tolerance allows accumulated bounded rounding drift only;
    # individually check every transition against the true common noise tape.
    plant_atol = (7.e-7 if fp32 else 3.e-12) * truth_scale
    reconstruct_atol = (8.e-6 if fp32 else 3.e-10) * truth_scale
    action_scale = max(1.,limit,float(np.sum(gains))*truth_scale,
                       float(np.max(np.abs(c[1] @ gains))),float(np.max(np.abs(a[1] @ gains))))
    action_atol = (6.e-7 if fp32 else 4.e-12) * action_scale
    pair_initial = np.asarray(tape.truth[0], dtype=np.float64)
    _require(pair_initial.shape == (2,) and np.isfinite(pair_initial).all(), "Invalid paired initial condition")
    trans_err = {}
    for name, trace in (("candidate",c),("baseline",a)):
        x, _, u, _ = trace
        _check_max(x[0],pair_initial,plant_atol,f"Common paired initial state for {name}")
        unrolled = np.einsum("tij,tj->ti",f[1:],x[:-1]) + b[1:]*u[:-1,None] + w[1:]
        trans_err[name] = _check_max(x[1:],unrolled,plant_atol,f"Common tape transition for {name}")
    ec, sc, cm = _action_metrics(c,reference,gains,limit,start,action_atol)
    ea, sa, am = _action_metrics(a,reference,gains,limit,start,action_atol)
    de, ds = ec-ea,sc-sa
    observed_delta = c[0][start:]-a[0][start:]
    components = np.zeros((horizon-start,len(COMPONENTS),2),dtype=np.float64)
    components[0,0] = observed_delta[0]
    for k in range(start,horizon-1):
        plant, actuator = f[k+1], b[k+1]
        closed_pd = plant - np.outer(actuator,gains)
        j = k - start
        components[j+1] = components[j] @ closed_pd.T
        components[j+1,1] -= actuator*gains[0]*de[k,0]
        components[j+1,2] -= actuator*gains[1]*de[k,1]
        components[j+1,3] += actuator*ds[k]
    total_delta = components.sum(axis=1)
    mismatch = _check_max(observed_delta,total_delta,reconstruct_atol,"Paired state recurrence")
    y_base = a[0][start:,0]-reference[start:,0]
    y_candidate = c[0][start:,0]-reference[start:,0]
    z = components[:,:,0]
    p_delta = total_delta[:,0]
    base_mse = float(np.mean(y_base**2))
    candidate_mse = float(np.mean(y_candidate**2))
    delta_mse = candidate_mse-base_mse
    # Allocate the pairwise quadratic cross-terms symmetrically across factors.
    # sum_j[(2e_base+delta_position)*delta_position_j]
    # = 2e_base*delta_position + (delta_position)^2.
    values = np.mean((2.*y_base+p_delta)[:,None]*z,axis=0)
    contrib = {k:float(v) for k,v in zip(COMPONENTS,values,strict=True)}
    accounting_error = _check_max(delta_mse,math.fsum(contrib.values()),
        (2.*max(1.,float(np.max(np.abs(y_base))))+float(np.max(np.abs(observed_delta[:,0])))+
         float(np.max(np.abs(p_delta))))*reconstruct_atol + 1.e-12,"Tracking MSE accounting")
    return {
        "schema_version": 1,
        "effect_direction": "candidate_minus_baseline; negative tracking-MSE difference favors candidate",
        "post_change_start_tick": start,
        "post_change_ticks": horizon-start,
        "candidate_tracking_mse": candidate_mse,
        "baseline_tracking_mse": base_mse,
        "candidate_tracking_rmse": math.sqrt(candidate_mse),
        "baseline_tracking_rmse": math.sqrt(base_mse),
        "tracking_mse_difference": delta_mse,
        "tracking_mse_difference_pct_of_baseline": _normalized_pct(delta_mse,base_mse),
        "tracking_mse_contributions": contrib,
        "tracking_mse_contributions_pct_of_baseline": {k:_normalized_pct(v,base_mse) for k,v in contrib.items()},
        "candidate_action_diagnostics": cm,
        "baseline_action_diagnostics": am,
        "initial_post_change_state_difference": observed_delta[0].tolist(),
        "max_state_reconstruction_error": mismatch,
        "max_candidate_transition_error": trans_err["candidate"],
        "max_baseline_transition_error": trans_err["baseline"],
        "tracking_mse_accounting_error": accounting_error,
        "numeric_precision": "includes_float32_input" if fp32 else "float64",
        "interpretation": "realized paired fixed-controller trajectory accounting, not causal mediation",
    }


def aggregate(rows):
    """Unweighted paired means by regime/comparison; no selection/inference."""
    groups = defaultdict(list)
    identities = set()
    for row in rows:
        key = tuple(row[k] for k in ("regime","comparison","delay","case_seed","optimizer_seed"))
        _require(key not in identities, f"Duplicate paired diagnostic row: {key}")
        identities.add(key)
        groups[key[:2]].append(row)
    _require(bool(groups), "No paired feedback decomposition rows")
    result = {}
    for (regime, comp), group in sorted(groups.items()):
        metrics = [row["metrics"] for row in group]
        def mean(values):
            values = tuple(values)
            _require(bool(values) and all(math.isfinite(v) for v in values),"Missing or nonfinite paired metric")
            return math.fsum(values)/len(values)
        base_mse = mean(m["baseline_tracking_mse"] for m in metrics)
        candidate_mse = mean(m["candidate_tracking_mse"] for m in metrics)
        diff = mean(m["tracking_mse_difference"] for m in metrics)
        split = {k:mean(m["tracking_mse_contributions"][k] for m in metrics) for k in COMPONENTS}
        result.setdefault(regime,{})[comp] = {
            "paired_rows": len(group),
            "case_seeds": len({r["case_seed"] for r in group}),
            "optimizer_seeds": len({r["optimizer_seed"] for r in group if r["optimizer_seed"] is not None}),
            "delays": sorted({r["delay"] for r in group}),
            "candidate_tracking_mse": candidate_mse,
            "baseline_tracking_mse": base_mse,
            "candidate_tracking_rmse_mean": mean(m["candidate_tracking_rmse"] for m in metrics),
            "baseline_tracking_rmse_mean": mean(m["baseline_tracking_rmse"] for m in metrics),
            "tracking_mse_difference": diff,
            "tracking_mse_difference_pct_of_baseline": _normalized_pct(diff,base_mse),
            "tracking_mse_contributions": split,
            "tracking_mse_contributions_pct_of_baseline": {k:_normalized_pct(v,base_mse) for k,v in split.items()},
            "max_state_reconstruction_error": max(m["max_state_reconstruction_error"] for m in metrics),
            "max_tracking_mse_accounting_error": max(m["tracking_mse_accounting_error"] for m in metrics),
        }
    return {
        "schema_version": 1,
        "by_regime_and_comparison": result,
        "n_paired_rows": len(identities),
        "aggregation": "equal weight per paired row; component percentages are mean component / mean baseline MSE × 100",
        "effect_direction": "candidate_minus_baseline; negative tracking-MSE difference favors candidate",
        "interpretation": "descriptive realized trajectory accounting, not causal mediation or efficacy inference",
    }
