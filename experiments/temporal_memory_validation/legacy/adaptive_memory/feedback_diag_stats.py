"""Paired action-error analysis for the simulated closed-loop diagnostics."""

from collections.abc import Mapping
from itertools import product
from math import isfinite
import re

import numpy as np


REGIMES = ("q_up", "r_up")
DELAYS = (0, 2, 4)
CELLS = tuple(product(REGIMES, DELAYS))
FIXED = "fixed_tau_fixed_gain"
GAIN = "fixed_tau_adaptive_gain"
KF = "adaptive_kf"
ARMS = (FIXED, GAIN, KF)
LANES = ("own_feedback", "common_action_replay")
CONTRASTS = {"adaptive_minus_fixed_gain": (GAIN, FIXED),
             "adaptive_gain_minus_adaptive_kf": (GAIN, KF),
             "fixed_gain_minus_adaptive_kf": (FIXED, KF)}
METRICS = ("pos_rmse", "vel_rmse", "track_rmse", "unc_action_error_mse",
           "position_ms_term", "velocity_ms_term", "cross_term", "cmd_error_mse",
           "command_rms", "candidate_command_rms", "saturation_fraction", "tracking_q95", "control_energy")
PARTS = ("position_ms_term", "velocity_ms_term", "cross_term")
REPLAY_REALIZED = ("track_rmse", "tracking_q95", "command_rms", "control_energy")
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 2026111617
CLOSURE_ATOL = 1e-10
CLOSURE_RTOL = 2e-6


def analysis_plan():
    return {
        "version": 1,
        "regimes": list(REGIMES), "delays_ticks": list(DELAYS),
        "arms": list(ARMS), "lanes": list(LANES),
        "optimizer_count": 5, "case_count_per_cell": 24,
        "expected_rows_per_lane": 1584,
        "bootstrap": {"draws": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED,
                      "unit": "crossed optimizer and case indices, paired across lanes, arms and cells",
                      "interval": "pointwise percentile 95%, exploratory"},
        "contrast_orientation": "candidate minus comparator; negative favors candidate for error metrics",
        "uncertainty": ("Common cases are shared across conditions, policies and lanes. Bootstrap draws resample "
                        "optimizer and case identities, reusing draws throughout. The classical lane contributes one "
                        "trajectory per case. Scope is finite-seed diagnostics in this simulator."),
        "metric_conventions": {
            "command_rms": "RMS of applied commands, including common behavior commands in replay",
            "candidate_command_rms": "RMS of each policy's commands, hypothetical in replay",
            "saturation_fraction": "fraction of candidate commands at the actuator bound, hypothetical in replay",
            "control_energy": "energy computed from applied commands",
            "cross_term": "signed contribution; a negative term represents partial cancellation of errors in control coordinates",
            "track_rmse": "realized plant tracking; common behavior trajectory is shared in replay",
        },
        "action_error_identity": "mean[(K_p e_p + K_v e_v)^2] = position_ms_term + velocity_ms_term + cross_term",
        "estimands": {
            "own_feedback": "performance with the plant and sensor histories produced by each policy",
            "common_action_replay": ("estimation and hypothetical commands with the fixed nominal Kalman "
                                     "behavior actions applied to all policies"),
            "lane_difference": ("own-feedback paired contrast minus common-replay paired contrast. The "
                                "behavior policy defines replay support. This difference does not identify mediation."),
        },
    }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _seed_registry(values, count, label):
    values = tuple(values)
    _require(len(values) == count and all(type(x) is int and x >= 0 for x in values)
             and len(set(values)) == count, f"expected {count} distinct {label}")
    return values


def _valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _read_lane(rows, optimizers, cases, lane):
    expected = {(r, d, s, a, o) for r, d in CELLS for s in cases for a in ARMS
                for o in ((None,) if a == KF else optimizers)}
    records = {}
    max_closure = 0.0
    for row in rows:
        key = (row["regime"], row["delay"], row["case_seed"], row["arm"], row["optimizer_seed"])
        _, delay, seed, _, optimizer = key
        _require(type(delay) is int and type(seed) is int and (optimizer is None or type(optimizer) is int)
                 and key in expected and key not in records, f"{lane}: invalid or duplicate identity {key}")
        metrics = row["metrics"]
        _require(isinstance(metrics, Mapping), f"{lane}: metrics must be a mapping for {key}")
        values = {}
        for name in METRICS:
            value = metrics.get(name)
            _require(isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))
                     and isfinite(value), f"{lane}: nonnumeric or missing {name} for {key}")
            _require(name == "cross_term" or value >= 0, f"{lane}: negative {name} for {key}")
            values[name] = float(value)
        _require(0 <= values["saturation_fraction"] <= 1, f"{lane}: invalid saturation fraction for {key}")
        observed = values["unc_action_error_mse"]
        residual = observed - sum(values[name] for name in PARTS)
        magnitude = max(observed, sum(abs(values[name]) for name in PARTS))
        _require(abs(residual) <= CLOSURE_ATOL + CLOSURE_RTOL * magnitude,
                 f"{lane}: action-error identity failed for {key}: residual={residual:.8g}")
        max_closure = max(max_closure, abs(residual))
        records[key] = (values, row)
    missing = expected - records.keys()
    _require(not missing, f"{lane}: missing {len(missing)} rows, e.g. {next(iter(missing), None)}")
    return records, max_closure


def _check_common_action(own, replay):
    exogenous_available = any("exogenous_sha256" in r for _, r in [*own.values(), *replay.values()])
    behavior_available = any("behavior_action_sha256" in row for _, row in replay.values())
    expected_hashes = {}
    referents = {}
    for lane, records in (("own", own), ("replay", replay)):
        for key, (metrics, row) in records.items():
            case = key[:3]
            if exogenous_available:
                digest = row.get("exogenous_sha256")
                _require(_valid_hash(digest) and digest == expected_hashes.setdefault(case, digest),
                         f"{lane}: exogenous pairing mismatch for {case}")
            if lane == "replay":
                digest = row.get("behavior_action_sha256")
                _require(not behavior_available or _valid_hash(digest), f"missing behavior action identity for {key}")
                observation = tuple(metrics[m] for m in REPLAY_REALIZED)
                ref_observation, ref_digest = referents.setdefault(case, (observation, digest))
                _require(ref_digest == digest and ref_observation == observation,
                         f"common-action realized trajectory check failed for {key}")
    return {"common_replay_matched_cases": len(referents), "realized_metrics_checked": list(REPLAY_REALIZED),
            "behavior_action_sha256_verified": behavior_available, "exogenous_sha256_verified": exogenous_available}


def _stack(records, optimizers, cases):
    values = {}
    for arm in ARMS:
        matrix = np.empty((len(CELLS), len(optimizers), len(cases), len(METRICS)))
        for c, (regime, delay) in enumerate(CELLS):
            for i, optimizer in enumerate(optimizers):
                for j, seed in enumerate(cases):
                    metrics, _ = records[regime, delay, seed, arm, None if arm == KF else optimizer]
                    matrix[c, i, j] = [metrics[name] for name in METRICS]
        values[arm] = matrix
    return values


def _uncertainty(matrices, pair_weights):
    """Average each matrix on the same crossed bootstrap draws."""
    estimates = matrices.mean(axis=(1, 2))
    flat = matrices.transpose(1, 2, 0, 3).reshape(-1, estimates.size)
    draws = (pair_weights @ flat).reshape(-1, *estimates.shape)
    bounds = np.percentile(draws, [2.5, 97.5], axis=0)
    return [{m: {"estimate": float(estimates[i, j]), "interval_95": [float(x) for x in bounds[:, i, j]]}
             for j, m in enumerate(METRICS)} for i in range(len(estimates))]


def _groups(matrices):
    return np.concatenate((matrices.mean(axis=0, keepdims=True),
                           matrices[:len(DELAYS)].mean(axis=0, keepdims=True),
                           matrices[len(DELAYS):].mean(axis=0, keepdims=True), matrices), axis=0)


def _describe(matrices, pair_weights):
    labels = ["pooled_q_r", *REGIMES, *(f"{regime}_delay_{delay}" for regime, delay in CELLS)]
    return dict(zip(labels, _uncertainty(_groups(matrices), pair_weights)))


def analyze(own_rows, replay_rows, optimizer_seeds, case_seeds, *, bootstrap_reps=BOOTSTRAP_REPS,
            bootstrap_seed=BOOTSTRAP_SEED):
    """Validate, decompose and contrast frozen diagnostics supplied as row iterables."""
    optimizers = _seed_registry(optimizer_seeds, 5, "optimizer seeds")
    cases = _seed_registry(case_seeds, 24, "case seeds")
    _require(set(optimizers).isdisjoint(cases), "optimizer and scenario registries overlap")
    _require(type(bootstrap_reps) is int and bootstrap_reps > 0, "invalid bootstrap draws")
    own, own_residual = _read_lane(own_rows, optimizers, cases, LANES[0])
    replay, replay_residual = _read_lane(replay_rows, optimizers, cases, LANES[1])
    common = _check_common_action(own, replay)
    by_lane = dict(zip(LANES, (_stack(own, optimizers, cases), _stack(replay, optimizers, cases))))
    rng = np.random.default_rng(bootstrap_seed)
    optimizer_weights = rng.multinomial(len(optimizers), np.full(len(optimizers), 1 / len(optimizers)), bootstrap_reps)
    case_weights = rng.multinomial(len(cases), np.full(len(cases), 1 / len(cases)), bootstrap_reps)
    weights = (optimizer_weights[:, :, None] * case_weights[:, None, :]).reshape(bootstrap_reps, -1)
    weights = weights / (len(optimizers) * len(cases))
    absolute = {lane: {arm: _describe(v, weights) for arm, v in matrices.items()}
                for lane, matrices in by_lane.items()}
    difference = {lane: {name: matrices[a] - matrices[b] for name, (a, b) in CONTRASTS.items()}
                  for lane, matrices in by_lane.items()}
    difference["own_minus_replay"] = {name: difference[LANES[0]][name] - difference[LANES[1]][name]
                                      for name in CONTRASTS}
    paired = {lane: {comparison: _describe(v, weights) for comparison, v in contrasts.items()}
              for lane, contrasts in difference.items()}
    plan = analysis_plan()
    plan["bootstrap"].update(draws=bootstrap_reps, seed=bootstrap_seed)
    return {"analysis_plan": plan, "row_counts": {LANES[0]: len(own), LANES[1]: len(replay)},
            "action_error_closure": {"checked_all_rows": True, "atol": CLOSURE_ATOL, "rtol": CLOSURE_RTOL,
                                     "max_absolute_residual": {LANES[0]: own_residual, LANES[1]: replay_residual}},
            "common_action_check": common, "absolute": absolute, "paired": paired}
