"""Prospectively gated paired analysis for Reacher measurement-noise repeats."""

from collections.abc import Mapping
import math
from numbers import Real
import re

import numpy as np

from reacher_retest_stats import DELAYS, KALMAN, METRICS, RESIDUAL, _interval, _seeds


REGIME = "r_up"
ARMS = (RESIDUAL, KALMAN)
LABELS = (REGIME, *(f"{REGIME}_delay_{d}" for d in DELAYS))
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 2026111621
ALPHA = .05


def _real(value, least, *, greatest=math.inf, inclusive=True):
    return (not isinstance(value, bool) and isinstance(value, Real)
            and math.isfinite(value) and (value >= least if inclusive else value > least)
            and value <= greatest)


def analysis_plan(*, tracking_margin_m, tracking_ceiling_m=None, energy_min_reduction_pct,
                  bootstrap_reps=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED):
    """Thresholds and resampling rules recorded before closed-loop evaluation."""
    if not _real(tracking_margin_m, 0):
        raise ValueError("The tracking difference margin must be a finite nonnegative number of meters")
    if tracking_ceiling_m is not None and not _real(tracking_ceiling_m, 0, inclusive=False):
        raise ValueError("The absolute tracking ceiling must be a finite positive number of meters")
    if not _real(energy_min_reduction_pct, 0, greatest=100):
        raise ValueError("The minimum control-cost reduction must be between 0 and 100 percent")
    if type(bootstrap_reps) is not int or bootstrap_reps < 1:
        raise ValueError("Bootstrap repetitions must be a positive integer")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("Bootstrap seed must be a nonnegative integer")
    tests = len(DELAYS) * (3 if tracking_ceiling_m is not None else 2)
    return {
        "conditions": [[REGIME, delay] for delay in DELAYS],
        "arms": list(ARMS),
        "metrics": list(METRICS),
        "contrast": "fixed gain residual minus adaptive Kalman",
        "energy_reduction_pct": "100 times (one minus residual control-cost mean divided by comparator mean)",
        "weighting": ("Equal weight for each new scene and each frozen residual checkpoint. A single "
                      "Kalman trajectory per condition and scene is shared across checkpoints. Pooling "
                      "gives equal weight to each delay and reuses the same matched scene draws."),
        "scope": ("Reacher simulator and the supplied legacy checkpoint set. Crossed bootstrap intervals "
                   "describe scene variability and empirical checkpoint sensitivity. A small set of "
                   "checkpoints provides limited information about variability across retraining runs."),
        "thresholds": {
            "tracking_margin_m": float(tracking_margin_m),
            "tracking_ceiling_m": None if tracking_ceiling_m is None else float(tracking_ceiling_m),
            "energy_min_reduction_pct": float(energy_min_reduction_pct),
            "allowed_failed_rollouts_per_arm_and_delay": 0,
        },
        "bootstrap": {
            "draws": bootstrap_reps,
            "seed": bootstrap_seed,
            "unit": "Cross-scene and checkpoint resampling, matched across arms and all delays.",
            "interval": "Pointwise two-sided 95% percentile intervals for descriptive results.",
            "familywise_alpha": ALPHA,
            "familywise_tests": tests,
            "one_sided_alpha_per_test": ALPHA / tests,
            "decision_interval": "One-sided percentile bounds with Bonferroni correction across all active delay-by-endpoint gates.",
        },
        "decision": ("All active per-delay bounds must meet their tracking or control-cost thresholds. "
                     "Each delay must also have zero observed failures on both arms. "
                     "Saturation and pooled results are descriptive."),
    }


def _records(rows, cases, optimizers):
    expected = {(REGIME, delay, scene, arm, checkpoint)
                for delay in DELAYS for scene in cases
                for arm, checkpoints in ((RESIDUAL, optimizers), (KALMAN, (None,)))
                for checkpoint in checkpoints}
    records, failures, tapes = {}, {}, {}
    for row in rows:
        key = tuple(row[k] for k in ("regime", "delay", "case_seed", "arm", "optimizer_seed"))
        _, delay, case, _, optimizer = key
        if (type(delay) is not int or type(case) is not int
                or optimizer is not None and type(optimizer) is not int
                or key not in expected or key in records):
            raise ValueError(f"Invalid or duplicate rollout identity {key}")
        tape = row.get("exogenous_sha256")
        if (not isinstance(tape, str) or re.fullmatch(r"[0-9a-f]{64}", tape) is None
                or tapes.setdefault(key[:3], tape) != tape):
            raise ValueError(f"Invalid shared exogenous tape for {key[:3]}")
        metrics, failed = row.get("metrics"), row.get("failed")
        if type(failed) is not bool or not isinstance(metrics, Mapping):
            raise ValueError(f"Missing metrics or boolean failure status for {key}")
        scores = []
        for name in METRICS:
            value = metrics.get(name)
            if not _real(value, 0, greatest=1 if name == "saturation_fraction" else math.inf):
                raise ValueError(f"Invalid {name} for {key}: {value!r}")
            scores.append(float(value))
        records[key], failures[key] = scores, failed
    missing = expected - records.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} rollouts, including {next(iter(missing))}")
    return records, failures


def _failure_summary(failures, delays, cases, optimizers):
    per_case = np.zeros((2, len(cases)), dtype=np.int64)
    totals = {}
    for i, (arm, checkpoints) in enumerate(((RESIDUAL, optimizers), (KALMAN, (None,)))):
        for j, case in enumerate(cases):
            per_case[i, j] = sum(failures[(REGIME, delay, case, arm, checkpoint)]
                                 for delay in delays for checkpoint in checkpoints)
        n_failed_cases = int(np.count_nonzero(per_case[i]))
        totals[arm] = {
            "failed_rollouts": int(per_case[i].sum()),
            "total_rollouts": len(delays) * len(cases) * len(checkpoints),
            "cases_with_any_failure": n_failed_cases,
            "case_count": len(cases),
            "zero_failure_one_sided_95_upper_case_risk": (
                -math.expm1(math.log(ALPHA) / len(cases)) if n_failed_cases == 0 else None),
        }
    residual_fails, kalman_fails = per_case > 0
    return {
        **totals,
        "paired_cases": {
            "neither_failed": int((~residual_fails & ~kalman_fails).sum()),
            "residual_only": int((residual_fails & ~kalman_fails).sum()),
            "kalman_only": int((~residual_fails & kalman_fails).sum()),
            "both_failed": int((residual_fails & kalman_fails).sum()),
        },
    }


def _bound(draws, threshold, *, upper, alpha):
    if threshold is None:
        return {"active": False, "passed": None, "bound": None, "threshold": None, "direction": None}
    limit = float(np.percentile(draws, 100 * (1 - alpha if upper else alpha))) if np.isfinite(draws).all() else None
    return {
        "active": True,
        "passed": limit is not None and bool(limit <= threshold if upper else limit >= threshold),
        "bound": limit,
        "threshold": threshold,
        "direction": "upper" if upper else "lower",
    }


def analyze(rows, case_seeds, optimizer_seeds, *, tracking_margin_m, tracking_ceiling_m=None,
            energy_min_reduction_pct, bootstrap_reps=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED):
    cases = _seeds(case_seeds, "scene seeds")
    optimizers = _seeds(optimizer_seeds, "checkpoint seeds")
    plan = analysis_plan(tracking_margin_m=tracking_margin_m, tracking_ceiling_m=tracking_ceiling_m,
                         energy_min_reduction_pct=energy_min_reduction_pct,
                         bootstrap_reps=bootstrap_reps, bootstrap_seed=bootstrap_seed)
    records, failures = _records(rows, cases, optimizers)
    rng = np.random.default_rng(bootstrap_seed)
    fit_counts = rng.multinomial(len(optimizers), np.ones(len(optimizers)) / len(optimizers), bootstrap_reps)
    scene_counts = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), bootstrap_reps)
    pair_count = len(optimizers) * len(cases)
    weights = (fit_counts[:, :, None] * scene_counts[:, None, :]).reshape(bootstrap_reps, pair_count)
    weights = weights / pair_count
    means, draws = {}, {}
    for arm in ARMS:
        by_delay = np.array([[[records[(REGIME, delay, case, arm, opt if arm == RESIDUAL else None)]
                               for case in cases] for opt in optimizers] for delay in DELAYS])
        by_label = np.concatenate((by_delay.mean(axis=0, keepdims=True), by_delay))
        means[arm] = by_label.mean(axis=(1, 2))
        draws[arm] = (weights @ by_label.transpose(1, 2, 0, 3).reshape(pair_count, -1)).reshape(
            bootstrap_reps, len(LABELS), len(METRICS))
    diff, diff_draws = means[RESIDUAL] - means[KALMAN], draws[RESIDUAL] - draws[KALMAN]
    with np.errstate(divide="ignore", invalid="ignore"):
        pct, pct_draws = 100 * diff / means[KALMAN], 100 * diff_draws / draws[KALMAN]

    summaries, gates_by_delay = {}, {}
    fail_summary = {LABELS[0]: _failure_summary(failures, DELAYS, cases, optimizers)}
    alpha = plan["bootstrap"]["one_sided_alpha_per_test"]
    thresholds = plan["thresholds"]
    track_index = METRICS.index("tracking_rmse")
    energy_index = METRICS.index("control_energy")
    for i, label in enumerate(LABELS):
        summary = {}
        for j, metric in enumerate(METRICS):
            item = {arm: _interval(means[arm][i, j], draws[arm][:, i, j]) for arm in ARMS}
            item["difference"] = _interval(diff[i, j], diff_draws[:, i, j])
            item["percent_difference"] = _interval(pct[i, j], pct_draws[:, i, j])
            if metric == "control_energy":
                item["energy_reduction_pct"] = _interval(-pct[i, j], -pct_draws[:, i, j])
            if metric == "saturation_fraction":
                item["difference_percentage_points"] = _interval(100 * diff[i, j], 100 * diff_draws[:, i, j])
            summary[metric] = item
        summaries[label] = summary
        if i == 0:
            continue
        delay = DELAYS[i - 1]
        fail_summary[label] = _failure_summary(failures, (delay,), cases, optimizers)
        arm_failures = {arm: fail_summary[label][arm]["failed_rollouts"] for arm in ARMS}
        checks = {
            "tracking_difference": _bound(diff_draws[:, i, track_index], thresholds["tracking_margin_m"],
                                          upper=True, alpha=alpha),
            "tracking_absolute": _bound(draws[RESIDUAL][:, i, track_index], thresholds["tracking_ceiling_m"],
                                        upper=True, alpha=alpha),
            "energy_reduction": _bound(-pct_draws[:, i, energy_index], thresholds["energy_min_reduction_pct"],
                                       upper=False, alpha=alpha),
            "rollout_failures": {"active": True, "passed": sum(arm_failures.values()) == 0,
                                 "counts": arm_failures, "threshold": 0, "direction": "upper"},
        }
        checks["passed"] = all(check["passed"] for check in checks.values() if check["active"])
        gates_by_delay[str(delay)] = checks

    matches = len(cases) * len(DELAYS)
    return {
        "analysis_plan": plan,
        "counts": {
            "total_rollouts": len(records),
            RESIDUAL: matches * len(optimizers),
            KALMAN: matches,
            "paired_scenes": matches,
            "distinct_scene_seeds": len(cases),
            "cases_per_condition": len(cases),
            "observer_fits": len(optimizers),
        },
        "exogenous_pairing_verified": True,
        "by_condition": summaries,
        "failures": fail_summary,
        "gates": {"passed": all(checks["passed"] for checks in gates_by_delay.values()), "by_delay": gates_by_delay},
    }
