"""Matched-scene summaries for the small Reacher closed-loop comparison."""

from collections.abc import Mapping
from itertools import product
import math
from numbers import Real
import re

import numpy as np


REGIMES = ("q_up", "r_up")
DELAYS = (0, 2, 4)
CELLS = tuple(product(REGIMES, DELAYS))
RESIDUAL = "fixed_gain_residual"
KALMAN = "adaptive_kf"
METRICS = ("tracking_rmse", "control_energy", "saturation_fraction")
LABELS = ("pooled_q_r", *REGIMES, *(f"{r}_delay_{d}" for r, d in CELLS))
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 2026111619


def analysis_plan(*, bootstrap_reps=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED):
    if type(bootstrap_reps) is not int or bootstrap_reps < 1:
        raise ValueError("bootstrap repetitions must be a positive integer")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")
    return {
        "arms": [RESIDUAL, KALMAN],
        "metrics": list(METRICS),
        "conditions": [list(c) for c in CELLS],
        "contrast": "fixed gain residual minus adaptive Kalman",
        "weighting": (
            "Equal weight within each condition across scene IDs and trained observer IDs. "
            "One Kalman rollout per condition and scene is shared across trained observer IDs. "
            "Pooled means give equal weight to their included conditions."
        ),
        "bootstrap": {
            "draws": bootstrap_reps,
            "seed": bootstrap_seed,
            "unit": "Cross scene IDs with trained observer IDs. Reuse matched draws across arms and conditions.",
            "interval": "Pointwise exploratory 95% percentile interval",
        },
        "relative_difference": (
            "100 times the signed difference divided by the adaptive Kalman mean, including in each draw. "
            "Zero comparator means yield null ratios. If any draw has a zero comparator mean, the "
            "relative interval is null. The saturation difference in percentage points is always defined."
        ),
    }


def _seeds(values, label):
    values = tuple(values)
    if not values or any(type(seed) is not int or seed < 0 for seed in values) or len(set(values)) != len(values):
        raise ValueError(f"{label} must be a nonempty registry of distinct nonnegative integers")
    return values


def _read(rows, cases, optimizers):
    expected = {
        (r, d, s, arm, o)
        for r, d in CELLS
        for s in cases
        for arm, seeds in ((RESIDUAL, optimizers), (KALMAN, (None,)))
        for o in seeds
    }
    matched = {}
    records = {}
    for row in rows:
        key = tuple(row[name] for name in ("regime", "delay", "case_seed", "arm", "optimizer_seed"))
        _, delay, case_seed, _, optimizer_seed = key
        if (type(delay) is not int or type(case_seed) is not int
                or optimizer_seed is not None and type(optimizer_seed) is not int
                or key not in expected or key in records):
            raise ValueError(f"Invalid or duplicate rollout identity {key}")
        digest = row.get("exogenous_sha256")
        if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or matched.setdefault(key[:3], digest) != digest):
            raise ValueError(f"Invalid exogenous pairing for {key[:3]}")
        metrics = row.get("metrics")
        if not isinstance(metrics, Mapping):
            raise ValueError(f"Missing metric mapping for {key}")
        scores = []
        for name in METRICS:
            value = metrics.get(name)
            if (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)
                    or value < 0 or name == "saturation_fraction" and value > 1):
                raise ValueError(f"Invalid {name} for {key}: {value!r}")
            scores.append(float(value))
        records[key] = scores
    missing = expected - records.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} rollouts, including {next(iter(missing))}")
    return records


def _group_scores(scores):
    """Add an all-condition mean and the two within-regime means."""
    n = len(DELAYS)
    return np.concatenate((scores.mean(axis=0, keepdims=True),
                           scores[:n].mean(axis=0, keepdims=True),
                           scores[n:].mean(axis=0, keepdims=True),
                           scores), axis=0)


def _interval(point, draws):
    return {
        "estimate": float(point) if math.isfinite(point) else None,
        "interval_95": np.percentile(draws, [2.5, 97.5]).tolist() if np.isfinite(draws).all() else None,
    }


def analyze(rows, case_seeds, optimizer_seeds, *,
            bootstrap_reps=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED):
    """Validate the rollout census and quantify paired differences."""
    cases = _seeds(case_seeds, "scene seeds")
    optimizers = _seeds(optimizer_seeds, "optimizer seeds")
    plan = analysis_plan(bootstrap_reps=bootstrap_reps, bootstrap_seed=bootstrap_seed)
    records = _read(rows, cases, optimizers)
    rng = np.random.default_rng(bootstrap_seed)
    fit_weights = rng.multinomial(len(optimizers), np.ones(len(optimizers)) / len(optimizers), bootstrap_reps)
    case_weights = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), bootstrap_reps)
    n = len(optimizers) * len(cases)
    weights = (fit_weights[:, :, None] * case_weights[:, None, :]).reshape(bootstrap_reps, n) / n

    means, draws = {}, {}
    for arm in (RESIDUAL, KALMAN):
        scores = np.array([[[records[r, d, case, arm, opt if arm == RESIDUAL else None]
                             for case in cases] for opt in optimizers] for r, d in CELLS])
        grouped = _group_scores(scores)
        means[arm] = grouped.mean(axis=(1, 2))
        draws[arm] = (weights @ grouped.transpose(1, 2, 0, 3).reshape(n, -1)).reshape(
            bootstrap_reps, len(LABELS), len(METRICS))

    diff = means[RESIDUAL] - means[KALMAN]
    diff_draws = draws[RESIDUAL] - draws[KALMAN]
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = 100 * diff / means[KALMAN]
        relative_draws = 100 * diff_draws / draws[KALMAN]

    summaries = {}
    for i, label in enumerate(LABELS):
        summary = {}
        for j, metric in enumerate(METRICS):
            item = {arm: _interval(means[arm][i, j], draws[arm][:, i, j]) for arm in (RESIDUAL, KALMAN)}
            item["difference"] = _interval(diff[i, j], diff_draws[:, i, j])
            item["percent_difference"] = _interval(relative[i, j], relative_draws[:, i, j])
            if metric == "saturation_fraction":
                item["difference_percentage_points"] = _interval(100 * diff[i, j], 100 * diff_draws[:, i, j])
            summary[metric] = item
        summaries[label] = summary
    matched_count = len(CELLS) * len(cases)
    return {
        "analysis_plan": plan,
        "counts": {
            "fixed_gain_residual": matched_count * len(optimizers),
            "adaptive_kf": matched_count,
            "total_rollouts": len(records),
            "paired_scenes": matched_count,
            "cases_per_condition": len(cases),
            "observer_fits": len(optimizers),
        },
        "exogenous_pairing_verified": True,
        "by_condition": summaries,
    }
