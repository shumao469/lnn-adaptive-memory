"""Paired Reacher analysis for frozen PD versus acceleration feedforward."""

from collections.abc import Mapping
import re

import numpy as np

import reacher_margin_stats as margin


PD, FF = "pd", "pd_accel_ff"
CONTROLLERS = (PD, FF)
EXCEED = "exceeds_5mm_pct"
ENDPOINTS = (*margin.METRICS, EXCEED)
TRUTH_TRACE = (
    "signed_along_track_error_mean_mm",
    "along_track_error_rms_mm",
    "cross_track_error_rms_mm",
)
LAG_TRACE = ("best_reference_lag_ms", "rmse_after_offline_shift_mm", "mse_explained_by_shift_fraction")
EXCEEDANCE_M = .005
BOOTSTRAP_SEED = 2026111624


def analysis_plan(*, thresholds):
    """Record the prior observer gates and distinct controller contrasts."""
    original = margin.analysis_plan(**thresholds)
    return {
        "controller_comparison": "Acceleration feedforward with frozen PD gains minus original PD",
        "controllers": list(CONTROLLERS),
        "observer_gates": original,
        "primary_gate_controller": FF,
        "controller_endpoints": list(ENDPOINTS),
        "excess_rule": "Post-shift episode tracking RMSE strictly above 0.005 meters",
        "pooled_weighting": "Equal weight per delay and scene, with a shared checkpoint weight for the residual arm",
        "controller_bootstrap": {
            "draws": margin.BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "unit": ("Case resampling for Kalman and crossed case/checkpoint resampling for residual. "
                     "Both controllers and all delays reuse each case draw."),
            "interval": "Pointwise two-sided 95% percentile intervals.",
            "tail_familywise_upper_bound": ("One-sided Bonferroni over the six observer-delay "
                                            "tail contrasts, separate from the preserved observer gates."),
        },
        "truth_diagnostic": ("Paired perfect-state interventions are diagnostic only. "
                             "Negative signed along-track error denotes trailing the instantaneous reference tangent."),
    }


def _shared_tape(tapes, identity, digest):
    if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or tapes.setdefault(identity, digest) != digest):
        raise ValueError(f"Paired exogenous input mismatch {identity}")


def _weights(case_counts, fit_counts=None):
    if fit_counts is None:
        return case_counts / case_counts.shape[1]
    n_fits, n_cases = fit_counts.shape[1], case_counts.shape[1]
    return (fit_counts[:, :, None] * case_counts[:, None, :]).reshape(-1, n_fits * n_cases) / (n_fits * n_cases)


def _outcomes(pd_exceeds, ff_exceeds):
    return {
        PD: int(pd_exceeds.sum()),
        FF: int(ff_exceeds.sum()),
        "both": int((pd_exceeds & ff_exceeds).sum()),
        "pd_only": int((pd_exceeds & ~ff_exceeds).sum()),
        "ff_only": int((~pd_exceeds & ff_exceeds).sum()),
        "neither": int((~pd_exceeds & ~ff_exceeds).sum()),
        "pairs": int(pd_exceeds.size),
    }


def _contrasts(by_controller, weights, endpoints):
    means = {c: v.mean(axis=0) for c, v in by_controller.items()}
    draws = {c: weights @ v for c, v in by_controller.items()}
    diffs = means[FF] - means[PD]
    diff_draws = draws[FF] - draws[PD]
    return {
        endpoint: {
            PD: margin._interval(means[PD][i], draws[PD][:, i]),
            FF: margin._interval(means[FF][i], draws[FF][:, i]),
            "difference": margin._interval(diffs[i], diff_draws[:, i]),
        }
        for i, endpoint in enumerate(endpoints)
    }, diff_draws


def _controller_effects(records, cases, optimizers):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = margin.BOOTSTRAP_REPS
    case_counts = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), draws)
    fit_counts = rng.multinomial(len(optimizers), np.ones(len(optimizers)) / len(optimizers), draws)
    result = {}
    for arm in margin.ARMS:
        fits = optimizers if arm == margin.RESIDUAL else (None,)
        weights = _weights(case_counts, fit_counts if arm == margin.RESIDUAL else None)
        scores = {}
        for controller, data in records.items():
            values = np.array([
                [[data[margin.REGIME, delay, case, arm, fit] for case in cases] for fit in fits]
                for delay in margin.DELAYS
            ])
            shape = (*values.shape[:-1], 1)
            exceeds = (values[..., 0] > EXCEEDANCE_M).reshape(shape)
            scores[controller] = np.concatenate((values, 100. * exceeds), axis=-1)
        summaries = {}
        for i, label in enumerate(margin.LABELS):
            cell = {c: v.mean(axis=0) if i == 0 else v[i - 1] for c, v in scores.items()}
            summaries[label], diff_draws = _contrasts(
                {c: v.reshape(-1, len(ENDPOINTS)) for c, v in cell.items()}, weights, ENDPOINTS)
            if i == 0:
                excess = {c: v[..., -1] > 0 for c, v in scores.items()}
            else:
                excess = {c: v[..., -1] > 0 for c, v in cell.items()}
            tail = summaries[label][EXCEED]
            tail["counts"] = _outcomes(excess[PD], excess[FF])
            if i > 0:
                alpha = margin.ALPHA / (len(margin.DELAYS) * len(margin.ARMS))
                tail["familywise_upper_bound_pp"] = float(np.percentile(diff_draws[:, -1], 100. * (1. - alpha)))
        result[arm] = summaries
    return result


def analyze(rows, case_seeds, optimizer_seeds, *, thresholds):
    """Compare both observers under the same controller and both controllers per observer."""
    cases = margin._seeds(case_seeds, "case seed")
    optimizers = margin._seeds(optimizer_seeds, "checkpoint seed")
    plan = analysis_plan(thresholds=thresholds)
    groups = {controller: [] for controller in CONTROLLERS}
    tapes = {}
    for row in rows:
        controller = row["controller"]
        if controller not in groups:
            raise ValueError(f"Unexpected Reacher controller {controller}")
        identity = (row["regime"], row["delay"], row["case_seed"])
        _shared_tape(tapes, identity, row["exogenous_sha256"])
        groups[controller].append(row)
    by_controller = {c: margin.analyze(v, cases, optimizers, **thresholds) for c, v in groups.items()}
    records = {c: margin._records(v, cases, optimizers)[0] for c, v in groups.items()}
    return {
        "analysis_plan": plan,
        "by_controller": by_controller,
        "paired_controller_effects": _controller_effects(records, cases, optimizers),
        "gates": by_controller[FF]["gates"],
        "total_rollouts": sum(len(group) for group in groups.values()),
        "exogenous_pairing_verified": True,
    }


def analyze_truth(rows, case_seeds):
    """Diagnostic paired controller contrast with privileged simulator state."""
    cases = margin._seeds(case_seeds, "truth diagnostic case seed")
    rows = list(rows)
    optional = tuple(name for name in LAG_TRACE if any(name in row["trace"] for row in rows))
    trace_metrics = (*TRUTH_TRACE, *optional)
    signed = {TRUTH_TRACE[0], LAG_TRACE[0], LAG_TRACE[2]}
    expected = {(c, seed) for c in CONTROLLERS for seed in cases}
    records, failures, tapes = {}, {}, {}
    for row in rows:
        controller, seed = row["controller"], row["case_seed"]
        key = controller, seed
        if type(seed) is not int or key not in expected or key in records:
            raise ValueError(f"Invalid or duplicate truth diagnostic identity {key}")
        _shared_tape(tapes, seed, row["exogenous_sha256"])
        metrics, trace, failed = row["metrics"], row["trace"], row["failed"]
        if not isinstance(metrics, Mapping) or not isinstance(trace, Mapping) or type(failed) is not bool:
            raise ValueError(f"Malformed truth diagnostic record {key}")
        scores = [metrics[m] for m in margin.METRICS]
        trace_values = [trace[m] for m in trace_metrics]
        if (not all(margin._real(value, 0, greatest=1 if name == "saturation_fraction" else np.inf)
                    for name, value in zip(margin.METRICS, scores, strict=True))
                or not all(margin._real(value, -np.inf if name in signed else 0)
                           for name, value in zip(trace_metrics, trace_values, strict=True))):
            raise ValueError(f"Nonfinite or out-of-range truth diagnostic metrics {key}")
        records[key] = [*scores, 100. * (scores[0] > EXCEEDANCE_M), *trace_values]
        failures[key] = failed
    if missing := expected - records.keys():
        raise ValueError(f"Missing truth diagnostic records: {len(missing)}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), margin.BOOTSTRAP_REPS)
    data = {c: np.array([records[c, seed] for seed in cases]) for c in CONTROLLERS}
    summary, _ = _contrasts(data, _weights(counts), (*ENDPOINTS, *trace_metrics))
    summary[EXCEED]["counts"] = _outcomes(*(data[c][:, len(margin.METRICS)] > 0 for c in CONTROLLERS))
    summary["position_error_along_track_power_fraction"] = {}
    for c, values in data.items():
        start = len(ENDPOINTS) + 1
        along, cross = np.square(values[:, start:start + 2]).mean(axis=0)
        summary["position_error_along_track_power_fraction"][c] = float(along / (along + cross)) if along + cross else None
    return {
        "mode": "True simulator state supplied to each controller; no observer comparison",
        "pairs": len(cases),
        "exogenous_pairing_verified": True,
        "failures": {c: sum(failures[c, seed] for seed in cases) for c in CONTROLLERS},
        "paired_controller_effects": summary,
    }
