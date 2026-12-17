"""Matched virtual-bench ablation and simultaneous actuator bandwidth scan."""

from collections.abc import Mapping
import math
import re

import numpy as np

import reacher_margin_stats as margin


BOOTSTRAP_REPS = 20_000
BOOTSTRAP_SEED = 2026111721
QUANTIZED = 16384
ABLATION_LAG = .010
THRESHOLD_M = .005
TAIL_METRIC = "exceeds_5mm_pct"
METRICS = (*margin.METRICS, TAIL_METRIC)
TRACK_INDEX = METRICS.index("tracking_rmse")
ENERGY_INDEX = METRICS.index("control_energy")


def _profiles(profiles):
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError("A nonempty bench profile registry is required")
    index = {}
    for label, spec in profiles.items():
        if not isinstance(label, str) or not label or not isinstance(spec, Mapping):
            raise ValueError(f"Invalid bench profile {label!r}")
        counts = spec["encoder_counts"]
        tau = spec["actuator_lag_seconds"]
        if (counts is not None and (type(counts) is not int or counts != QUANTIZED)) or not margin._real(tau, 0):
            raise ValueError(f"Invalid encoder or actuator setting for {label}")
        identity = counts, float(tau)
        if identity in index:
            raise ValueError(f"Multiple profile labels describe {identity}")
        index[identity] = label
    required = ((None, 0.), (QUANTIZED, 0.), (None, ABLATION_LAG), (QUANTIZED, ABLATION_LAG))
    if any(identity not in index for identity in required):
        raise ValueError("The bench registry needs the full 0/10 ms by unquantized/14-bit ablation")
    sweep = sorted((tau, label) for (counts, tau), label in index.items() if counts == QUANTIZED)
    ablation = dict(zip(("ideal", "quantization_only", "lag_only", "quantization_and_lag"),
                        (index[k] for k in required), strict=True))
    anchors = set(ablation.values()) | {label for _, label in sweep}
    if set(profiles) != anchors:
        raise ValueError("Additional unquantized lag profiles are outside the planned sweep")
    return sweep, ablation


def analysis_plan(profiles, *, thresholds, bootstrap_reps=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED):
    """Freeze the inference family and the grid-to-bandwidth decision rule."""
    sweep, ablation = _profiles(profiles)
    # Original single-profile analyses retain their exact resampling settings.
    original = margin.analysis_plan(**thresholds)
    adjusted = margin.analysis_plan(**thresholds, bootstrap_reps=bootstrap_reps, bootstrap_seed=bootstrap_seed)
    n_tests = adjusted["bootstrap"]["familywise_tests"] * len(sweep)
    return {
        "original_per_profile_rule": original,
        "scan_bootstrap": {
            "draws": bootstrap_reps, "seed": bootstrap_seed,
            "unit": "Common crossed scene/checkpoint draws across scan profiles and delays. Kalman is shared across matched residual checkpoint weights.",
            "familywise_alpha": margin.ALPHA, "familywise_tests": n_tests,
            "one_sided_alpha_per_test": margin.ALPHA / n_tests,
            "decision_interval": "One-sided percentile bounds with Bonferroni over all active delay × endpoint × 14-bit lag profiles.",
            "failure_rule": "Require zero observed failures in both arms at every delay for a qualifying setting.",
        },
        "registry": {label: dict(spec) for label, spec in profiles.items()},
        "sweep": [label for _, label in sweep],
        "bandwidth_rule": ("The last supported tested point in the contiguous ascending-lag prefix starting at zero. "
                           "A nonpassing point ends the prefix. Gaps and the region outside the tested grid are unresolved."),
        "bandwidth_conversion": ("Continuous first-order model cutoff in Hz, 1/(2*pi*tau). "
                                 "Tau zero is the ideal no-lag condition and has no finite model cutoff."),
        "ablation": {
            "profiles": ablation,
            "estimator": ("Paired descriptive changes using the same draws as the scan. "
                          "Energy advantage is comparator minus residual in N² m² s, or relative to the comparator in percent."),
            "interval": "Pointwise two-sided 95% percentile interval.",
            "tail": "Post-shift episode RMSE strictly over 0.005 m. Rates average residual checkpoints within each case.",
        },
    }


def _validate_pairs(rows, profiles):
    groups = {label: [] for label in profiles}
    tapes = {}
    for row in rows:
        label = row["profile"]
        if label not in groups:
            raise ValueError(f"Unknown bench profile {label}")
        identity = row["regime"], row["delay"], row["case_seed"]
        digest = row["exogenous_sha256"]
        if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or tapes.setdefault(identity, digest) != digest):
            raise ValueError(f"Different exogenous tapes in matched scene {identity}")
        groups[label].append(row)
    return groups


def _weights(cases, optimizers, plan):
    rng = np.random.default_rng(plan["seed"])
    f, c = len(optimizers), len(cases)
    fit = rng.multinomial(f, np.full(f, 1 / f), size=plan["draws"])
    scene = rng.multinomial(c, np.full(c, 1 / c), size=plan["draws"])
    return (fit[:, :, None] * scene[:, None, :]).reshape(-1, f * c) / (f * c)


def _summarize_matched(records, cases, optimizers, weights):
    means, draws = {}, {}
    for arm in margin.ARMS:
        scores = np.array([
            [
                [records[margin.REGIME, delay, case, arm, fit if arm == margin.RESIDUAL else None]
                 for case in cases]
                for fit in optimizers
            ]
            for delay in margin.DELAYS
        ])
        tail = 100. * (scores[..., TRACK_INDEX, None] > THRESHOLD_M)
        scores = np.concatenate((scores, tail), axis=-1)
        labeled = np.concatenate((scores.mean(axis=0, keepdims=True), scores))
        means[arm] = labeled.mean(axis=(1, 2))
        shape = len(margin.LABELS), len(METRICS)
        flat = labeled.transpose(1, 2, 0, 3).reshape(weights.shape[1], -1)
        draws[arm] = (weights @ flat).reshape(-1, *shape)
    absolute = means[margin.KALMAN][:, ENERGY_INDEX] - means[margin.RESIDUAL][:, ENERGY_INDEX]
    abs_draws = draws[margin.KALMAN][..., ENERGY_INDEX] - draws[margin.RESIDUAL][..., ENERGY_INDEX]
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = 100. * absolute / means[margin.KALMAN][:, ENERGY_INDEX]
        rel_draws = 100. * abs_draws / draws[margin.KALMAN][..., ENERGY_INDEX]
    return {
        "arm_means": means, "arm_draws": draws,
        "advantage_means": np.stack((absolute, relative), axis=-1),
        "advantage_draws": np.stack((abs_draws, rel_draws), axis=-1),
    }


def _tail_and_saturation(rows):
    cells = {(d, arm): [] for d in margin.DELAYS for arm in margin.ARMS}
    for row in rows:
        cells[row["delay"], row["arm"]].append(row)

    result = {str(d): {} for d in margin.DELAYS}
    for (delay, arm), items in cells.items():
        selected = [r for r in items if r["metrics"]["tracking_rmse"] > THRESHOLD_M]
        result[str(delay)][arm] = {
            "n": len(items), "exceed_5mm": len(selected),
            "exceeding_scene_count": len({r["case_seed"] for r in selected}),
            "exceeding_scene_seeds": sorted({r["case_seed"] for r in selected}),
            "requested_limit_ticks": (sum(r["requested_limit_ticks"] for r in items)
                                      if all("requested_limit_ticks" in r for r in items) else None),
            "applied_limit_ticks": (sum(r["applied_limit_ticks"] for r in items)
                                    if all("applied_limit_ticks" in r for r in items) else None),
        }
    return result


def _scan_gates(sample, original_gates, thresholds, alpha):
    means, draws = sample["arm_means"], sample["arm_draws"]
    advantage = sample["advantage_draws"][..., 1]
    result = {}
    for i, delay in enumerate(margin.DELAYS, 1):
        gap = draws[margin.RESIDUAL][:, i, TRACK_INDEX] - draws[margin.KALMAN][:, i, TRACK_INDEX]
        absolute = draws[margin.RESIDUAL][:, i, TRACK_INDEX]
        previous = original_gates[str(delay)]
        energy = sample["advantage_means"][i, 1]
        tracking_rmse = means[margin.RESIDUAL][i, TRACK_INDEX]
        tracking_difference = tracking_rmse - means[margin.KALMAN][i, TRACK_INDEX]
        endpoint_checks = {
            "tracking_difference": margin._bound(gap, thresholds["tracking_margin_m"], upper=True, alpha=alpha),
            "tracking_absolute": margin._bound(absolute, thresholds["tracking_ceiling_m"], upper=True, alpha=alpha),
            "energy_reduction": margin._bound(advantage[:, i], thresholds["energy_min_reduction_pct"],
                                              upper=False, alpha=alpha),
            "rollout_failures": previous["rollout_failures"],
        }
        point_passed = (
            tracking_difference <= thresholds["tracking_margin_m"]
            and (thresholds["tracking_ceiling_m"] is None or tracking_rmse <= thresholds["tracking_ceiling_m"])
            and math.isfinite(energy) and energy >= thresholds["energy_min_reduction_pct"]
            and previous["rollout_failures"]["passed"]
        )
        result[str(delay)] = {
            **endpoint_checks,
            "passed": all(item["passed"] for item in endpoint_checks.values() if item["active"]),
            "point_estimates": {
                "tracking_difference_m": float(tracking_difference),
                "tracking_absolute_m": float(tracking_rmse),
                "energy_reduction_pct": float(energy) if math.isfinite(energy) else None,
                "passed": bool(point_passed),
            },
        }
    return {
        "passed": all(delay["passed"] for delay in result.values()),
        "point_estimates_passed": all(delay["point_estimates"]["passed"] for delay in result.values()),
        "by_delay": result,
    }


def _cutoff(tau):
    return None if tau == 0 else 1. / (2 * math.pi * tau)


def _range(sweep, scan, gate):
    prefix = []
    first_fail = None
    for tau, label in sweep:
        if not scan[label][gate]:
            first_fail = tau, label
            break
        prefix.append((tau, label))
    last = prefix[-1] if prefix else None
    return {
        "selected_profile": last[1] if last else None,
        "max_passing_tau_ms": 1000 * last[0] if last else None,
        "min_bandwidth_hz": _cutoff(last[0]) if last else None,
        "next_failing_profile": first_fail[1] if first_fail else None,
        "next_failing_tau_ms": 1000 * first_fail[0] if first_fail else None,
        "next_failing_bandwidth_hz": _cutoff(first_fail[0]) if first_fail else None,
        "passing_tau_ms": [1000 * tau for tau, _ in prefix],
        "noncontiguous_passing_profiles": [p for t, p in sweep if first_fail and t > first_fail[0] and scan[p][gate]],
        "all_tested_pass": first_fail is None,
    }


def _ablation(cells, samples, summaries):
    ideal, quantized, lag, both = cells.values()
    contrasts = {
        "quantization_at_zero_lag": {quantized: 1, ideal: -1},
        "quantization_at_10ms_lag": {both: 1, lag: -1},
        "lag_without_quantization": {lag: 1, ideal: -1},
        "lag_with_14bit_quantization": {both: 1, quantized: -1},
        "quantization_by_lag_interaction": {both: 1, quantized: -1, lag: -1, ideal: 1},
    }
    advantage_metrics = ("applied_effort_advantage_nm2s", "applied_effort_relative_advantage_pp")
    effects = {}
    for name, coefficients in contrasts.items():
        means = {}
        draws = {}
        for arm in margin.ARMS:
            means[arm] = sum(weight * samples[label]["arm_means"][arm] for label, weight in coefficients.items())
            draws[arm] = sum(weight * samples[label]["arm_draws"][arm] for label, weight in coefficients.items())
        advantage_means = sum(weight * samples[label]["advantage_means"] for label, weight in coefficients.items())
        advantage_draws = sum(weight * samples[label]["advantage_draws"] for label, weight in coefficients.items())
        by_condition = {}
        for i, label in enumerate(margin.LABELS):
            by_condition[label] = {
                "by_arm": {
                    arm: {metric: margin._interval(means[arm][i, j], draws[arm][:, i, j])
                          for j, metric in enumerate(METRICS)}
                    for arm in margin.ARMS
                },
                "between_arm_advantage": {
                    metric: margin._interval(advantage_means[i, j], advantage_draws[:, i, j])
                    for j, metric in enumerate(advantage_metrics)
                },
            }
        effects[name] = {"profile_coefficients": coefficients, "by_condition": by_condition}
    return {
        "cells": {cell: {"profile": label, "tail_and_saturation": summaries[label]["tail_and_saturation"]}
                  for cell, label in cells.items()},
        "paired_effects": effects,
    }


def analyze(rows, case_seeds, optimizer_seeds, profiles, *, thresholds,
            bootstrap_reps=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED):
    """Validate matched rollouts and report the controller's tested bandwidth range."""
    cases = margin._seeds(case_seeds, "scene seed")
    optimizers = margin._seeds(optimizer_seeds, "checkpoint seed")
    sweep, ablation = _profiles(profiles)
    plan = analysis_plan(profiles, thresholds=thresholds, bootstrap_reps=bootstrap_reps, bootstrap_seed=bootstrap_seed)
    groups = _validate_pairs(rows, profiles)
    weights = _weights(cases, optimizers, plan["scan_bootstrap"])
    alpha = plan["scan_bootstrap"]["one_sided_alpha_per_test"]
    thresholds_for_gates = plan["original_per_profile_rule"]["thresholds"]
    lag_by_label = {label: tau for tau, label in sweep}
    by_profile, scan, saved_ablation = {}, {}, {}
    for label, group in groups.items():
        summary = margin.analyze(group, cases, optimizers, **thresholds)
        summary["tail_and_saturation"] = _tail_and_saturation(group)
        by_profile[label] = summary
        records, _ = margin._records(group, cases, optimizers)
        sample = _summarize_matched(records, cases, optimizers, weights)
        if label in ablation.values():
            saved_ablation[label] = sample
        if label in lag_by_label:
            tau = lag_by_label[label]
            gate = _scan_gates(sample, summary["gates"]["by_delay"], thresholds_for_gates, alpha)
            scan[label] = {
                "tau_ms": 1000 * tau, "bandwidth_hz": _cutoff(tau),
                "original_rule_passed": summary["gates"]["passed"],
                **gate,
            }
    bandwidth = _range(sweep, scan, "passed")
    selected = bandwidth["selected_profile"]
    gate = scan[selected if selected is not None else sweep[0][1]]
    return {
        "analysis_plan": plan,
        "by_profile": by_profile,
        "scan": scan,
        "bandwidth_range": bandwidth,
        "bandwidth_range_using_original_per_profile_rule": _range(sweep, scan, "original_rule_passed"),
        "bandwidth_range_using_point_estimates": _range(sweep, scan, "point_estimates_passed"),
        "ablation": _ablation(ablation, saved_ablation, by_profile),
        "gates": {"passed": selected is not None and gate["passed"],
                  "profile": selected if selected is not None else sweep[0][1],
                  "by_delay": gate["by_delay"]},
        "total_rollouts": sum(len(group) for group in groups.values()),
        "cross_profile_pairing_verified": True,
    }
