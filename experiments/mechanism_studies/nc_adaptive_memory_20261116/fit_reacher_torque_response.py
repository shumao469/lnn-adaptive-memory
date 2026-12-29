"""Fit aligned torque-request and measured-output steps without accessing hardware."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


FIELDS = ("joint", "step_id", "time_s", "command_nm", "output_nm")


def read_steps(path):
    steps = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Required columns: {', '.join(FIELDS)}")
        for row in reader:
            key = tuple(row[field].strip() for field in FIELDS[:2])
            if not all(key):
                raise ValueError(f"Missing joint or step_id at row {reader.line_num}")
            steps[key].append([float(row[field]) for field in FIELDS[2:]])
    if not steps:
        raise ValueError("No step records")
    return {key: np.asarray(values, dtype=float) for key, values in steps.items()}


def fit_step(samples):
    """Fit one delayed step to timestamps already aligned by the recorder."""
    if len(samples) < 16 or not np.isfinite(samples).all():
        raise ValueError("A step needs at least 16 finite samples")
    t, command, measured = samples.T
    dt = np.diff(t)
    if (dt <= 0).any():
        raise ValueError("Step timestamps must strictly increase")
    edges = np.flatnonzero(command[1:] != command[:-1])
    if len(edges) != 1:
        raise ValueError("A step needs one transition between two constant command levels")
    first = int(edges[0]) + 1
    if first < 4 or len(t) - first < 12:
        raise ValueError("Need at least 4 pre-step and 12 post-step samples")
    sampling = float(np.median(dt))
    change_at = float(t[first])
    elapsed = t - change_at
    width = float(elapsed[-1])
    delta_command = float(command[first] - command[first - 1])
    y0 = float(np.median(measured[:first]))
    settled = max(4, (len(t) - first) // 5)
    delta_output = float(np.median(measured[-settled:]) - y0)
    if delta_output * delta_command <= 0:
        raise ValueError("Measured output does not have a settled step in the command direction")

    def predicted(params):
        zero, delta, delay, log_tau = params
        return zero - delta * np.expm1(-np.maximum(0., elapsed - delay) / np.exp(log_tau))

    side = 1 if delta_command > 0 else -1
    lower_delta, upper_delta = (0., np.inf) if side == 1 else (-np.inf, 0.)
    tau_guess = max(sampling, width / 10)
    fit = least_squares(
        lambda params: predicted(params) - measured,
        [y0, delta_output, min(sampling, width / 4), np.log(tau_guess)],
        bounds=([-np.inf, lower_delta, 0., np.log(sampling / 10)],
                [np.inf, upper_delta, width, np.log(width * 4)]),
        x_scale="jac",
    )
    if not fit.success:
        raise ValueError(f"Step fit failed: {fit.message}")
    zero, delta, delay, log_tau = fit.x
    tau = float(np.exp(log_tau))
    residual_rmse = float(np.sqrt(np.mean(np.square(predicted(fit.x) - measured))))
    return {
        "direction": "rising" if side == 1 else "falling",
        "samples": len(t),
        "nominal_sample_rate_hz": 1. / sampling,
        "max_sample_spacing_s": float(dt.max()),
        "command_change_time_s": change_at,
        "command_step_nm": delta_command,
        "output_baseline_nm": float(zero),
        "output_step_nm": float(delta),
        "steady_step_gain": float(delta / delta_command),
        "delay_ms": 1000. * float(delay),
        "time_constant_ms": 1000. * tau,
        "model_equivalent_bandwidth_hz": 1. / (2. * np.pi * tau),
        "fit_rmse_nm": residual_rmse,
        "fit_rmse_fraction_of_output_step": residual_rmse / abs(float(delta)),
        "observed_post_step_duration_over_tau": (width - float(delay)) / tau,
        "median_samples_per_time_constant": tau / sampling,
    }


def analyze(path):
    results = []
    grouped = defaultdict(list)
    for (joint, step_id), samples in read_steps(path).items():
        try:
            fit = fit_step(samples)
        except ValueError as error:
            raise ValueError(f"{joint}/{step_id}: {error}") from error
        results.append({"joint": joint, "step_id": step_id, **fit})
        grouped[joint, fit["direction"]].append(fit)
    summaries = []
    for (joint, direction), fits in sorted(grouped.items()):
        tau = [fit["time_constant_ms"] for fit in fits]
        delay = [fit["delay_ms"] for fit in fits]
        summaries.append({
            "joint": joint,
            "direction": direction,
            "repeats": len(fits),
            "time_constant_ms_median": float(np.median(tau)),
            "time_constant_ms_observed_range": [min(tau), max(tau)],
            "delay_ms_observed_range": [min(delay), max(delay)],
        })
    return {"steps": results, "repeat_summary": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = json.dumps(analyze(args.input), indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(result + "\n")
        else:
            print(result)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
