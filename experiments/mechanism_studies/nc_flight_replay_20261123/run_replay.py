"""Development-only causal delayed-position replay on pinned public Vicon motion.

Only t,px,py,pz are read. Recorded onboard signals, derived velocities, controls,
and future position samples are never supplied to either filter. This is not a
closed-loop flight experiment, not physical latency, and not formal S3 testing.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import html
import json
import math
import os
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
START = time.time()
LAST_STATUS = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def status(stage, done, total, **extra):
    global LAST_STATUS
    elapsed = time.time() - START
    remaining = elapsed / done * (total - done) if done else None
    LAST_STATUS = {"kind": "public_flight_motion_synthetic_sensor_development_replay", "status": stage,
                   "updated_at_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                   "completed": done, "total": total, "elapsed_seconds": round(elapsed, 2),
                   "estimated_remaining_seconds": round(remaining, 1) if remaining is not None else None,
                   "formal_s3": False, "real_closed_loop": False, **extra}
    write_json(OUT / "status.json", LAST_STATUS)
    text = "\n".join(f"{k}: {v}" for k, v in LAST_STATUS.items())
    (OUT / "progress.html").write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="5">'
        '<title>Public flight replay progress</title><style>body{background:#17202c;color:#edf4fb;font:16px/1.6 Arial;padding:30px}pre{white-space:pre-wrap}</style>'
        '<h2>NanoBench public-motion replay</h2><p>Real recorded motion; synthetic sensor corruption and packet timing. Offline development only.</p><pre>'
        + html.escape(text) + '</pre>', encoding="utf-8")
    print(stage, done, "/", total, extra.get("current", ""), flush=True)


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def load_flight(entry):
    data = np.loadtxt(ROOT / "source" / entry["csv"], delimiter=",", skiprows=1, usecols=(0, 1, 2, 3))
    assert np.isfinite(data).all() and np.all(np.diff(data[:, 0]) > 0), entry["flight_id"]
    data[:, 0] -= data[0, 0]
    return data[:, 0], data[:, 1:4]


def channel(flight_id, t, p, condition, replicate):
    rng = np.random.default_rng(stable_seed("synthetic_channel_v1", flight_id, condition, replicate))
    acquisitions = []
    k = 0
    while k < len(t):
        acquisitions.append(k)
        k += 1 + int(rng.random() < .2)
    acq = np.array(acquisitions, dtype=int)
    sigma = np.full(len(acq), .01)
    if condition == "R_step":
        sigma[t[acq] >= .45 * t[-1]] = .05
    y = p[acq] + rng.normal(size=(len(acq), 3)) * sigma[:, None]
    if condition == "outliers":
        contaminated = rng.random(len(acq)) < .02
        y[contaminated] += rng.normal(0, .1, size=(int(contaminated.sum()), 3))
    arrival_jitter = rng.integers(0, 2, size=len(acq)) * .01
    # Extra arrival jitter is nonnegative. Arrival order can tie and is resolved
    # by acquisition order; no packets overtake one another in this pilot.
    return acq, y, arrival_jitter


def replay(t, p, acq, y, arrival_jitter, delay, q, r, tau_r=None):
    arrival = t[acq] + delay + arrival_jitter
    assert np.all(np.diff(arrival) > -1e-5), "Unexpected out-of-order packet"
    post_pos = np.zeros(3)
    post_vel = np.zeros(3)
    p00, p01, p11 = r, 0., 1.
    last_acq = 0.
    r_est = r
    j = 0
    initialized = False
    predictions = np.zeros_like(p)
    for i, now in enumerate(t):
        while j < len(acq) and arrival[j] <= now + 1e-8:
            when = t[acq[j]]
            if not initialized:
                post_pos = y[j].copy()
                last_acq = when
                initialized = True
            else:
                dt = when - last_acq
                post_pos += dt * post_vel
                p00 += 2 * dt * p01 + dt * dt * p11 + q * dt ** 3 / 3
                p01 += dt * p11 + q * dt * dt / 2
                p11 += q * dt
                innovation = y[j] - post_pos
                old_p00, old_p01 = p00, p01
                k0, k1 = p00 / (p00 + r_est), p01 / (p00 + r_est)
                post_pos += k0 * innovation
                post_vel += k1 * innovation
                p00 = (1 - k0) * old_p00
                p01 = (1 - k0) * old_p01
                p11 -= k1 * old_p01
                if tau_r is not None:
                    decay = math.exp(-dt / tau_r)
                    proxy = float(innovation @ innovation / 3) - old_p00
                    r_est = min(.01, max(.000025, decay * r_est + (1 - decay) * proxy))
                last_acq = when
            j += 1
        if initialized:
            predictions[i] = post_pos + (now - last_acq) * post_vel
    mask = t >= 2.0
    distances = np.linalg.norm(predictions[mask] - p[mask], axis=1)
    return {"position_rmse_m": float(np.sqrt(np.mean(distances ** 2))),
            "position_p95_m": float(np.quantile(distances, .95)), "scored_ticks": int(mask.sum()),
            "packets_used": j, "duration_s": float(t[-1])}


def main():
    manifest = json.loads((ROOT / "download_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        assert digest(ROOT / "source" / item["path"]) == item["sha256"], item["path"]
    entries = manifest["whole_flight_split"]
    train = [x for x in entries if x["split"] == "train"]
    evaluation = [x for x in entries if x["split"] == "evaluation"]
    protocol = {"schema_version": 1, "kind": "locked_before_replay_development_protocol",
                "source_manifest_sha256": digest(ROOT / "download_manifest.json"),
                "source_code_sha256": digest(__file__), "train_flights": [x["flight_id"] for x in train],
                "evaluation_flights": [x["flight_id"] for x in evaluation],
                "causal_input_columns": ["t", "px", "py", "pz"],
                "motion_use": "Vicon position is truth and source for synthetic noisy sensor packets; full truth is not estimator input.",
                "forbidden_inputs": "No released IMU, onboard EKF, SG velocity, control, setpoint or future interpolation enters a filter.",
                "synthetic_sensor": {"acquisition_interval_ticks": {"1": .8, "2": .2}, "tick_seconds": .01,
                                     "additional_arrival_jitter_seconds": [0, .01], "jitter_probabilities": [.5, .5],
                                     "nominal_delay_seconds": [0, .04, .08], "noise_base_sigma_m": .01,
                                     "R_step": "At 45% flight duration sigma rises from .01m to .05m",
                                     "outliers": "Independent 2% packets add isotropic Gaussian sigma .1m"},
                "model": "Identical causal constant-velocity white-acceleration KF; only covariance adaptation differs.",
                "fixed_grid": {"q": [.003, .03, .3, 3.], "r": [.0001, .0009, .0025]},
                "adaptive_grid": {"q": [.003, .03, .3, 3.], "innovation_R_ewma_tau_s": [.05, .2, .8], "r_initial": .0001,
                                  "r_floor": .000025, "r_ceiling": .01, "update": "previous innovations only, after current gain is applied"},
                "calibration": "6 whole training flights, nominal and R_step, 40ms nominal delay, synthetic replicate0; choose lowest equal-flight average RMSE.",
                "evaluation": "6 different whole flights, 3 conditions x3 delays x4 paired corruption replicates; score after2s, no alignment.",
                "uncertainty": "Average corruption replicates within flight; percentile bootstrap six flight clusters,10000 draws,seed20261123; descriptive pilot CIs.",
                "formal_S3": False, "physical_closed_loop": False, "real_latency_measured": False,
                "scope": "External real-motion offline development replay with injected timing/noise, not a novel-model or physical-deployment claim."}
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8")) == protocol, "Do not alter locked replay protocol"
    else:
        write_json(protocol_path, protocol)
    status("data_audit", 0, 720)
    data = {}
    audit = []
    for entry in entries:
        t, p = load_flight(entry)
        data[entry["flight_id"]] = (t, p)
        absolute = np.loadtxt(ROOT / "source" / entry["csv"], delimiter=",", skiprows=1, usecols=0)
        audit.append({**entry, "rows": len(t), "duration_s": float(t[-1]), "time_start": float(absolute[0]),
                      "time_end": float(absolute[-1]), "median_dt_s": float(np.median(np.diff(t))),
                      "position_fingerprint": hashlib.sha256(np.round(p, 9).tobytes()).hexdigest()})
    assert len({x["position_fingerprint"] for x in audit}) == len(audit), "Duplicate physical position series"
    for i, a in enumerate(audit):
        for b in audit[i + 1:]:
            assert a["time_end"] < b["time_start"] or b["time_end"] < a["time_start"], "Overlapping recorded flight times"
    write_json(OUT / "flight_audit.json", {"flights": audit, "unique_positions": True, "nonoverlapping_recording_intervals": True,
        "metadata_note": "Some filename repetition values differ from YAML repetition fields. Flight identity uses byte digest, position fingerprint and disjoint recording interval."})
    candidates = []
    for q in protocol["fixed_grid"]["q"]:
        for r in protocol["fixed_grid"]["r"]:
            candidates.append({"model": "fixed_covariance_kf", "q": q, "r": r, "tau_r": None})
        for tau in protocol["adaptive_grid"]["innovation_R_ewma_tau_s"]:
            candidates.append({"model": "innovation_adaptive_R_kf", "q": q, "r": .0001, "tau_r": tau})
    done = 0
    calibration_rows = []
    for candidate in candidates:
        values = []
        for entry in train:
            fid = entry["flight_id"]
            t, p = data[fid]
            for condition in ["nominal", "R_step"]:
                acq, y, jitter = channel(fid, t, p, condition, 0)
                metrics = replay(t, p, acq, y, jitter, .04, **{k: candidate[k] for k in ["q", "r", "tau_r"]})
                values.append(metrics["position_rmse_m"])
                done += 1
                status("train_only_covariance_calibration", done, 720, current=f"{candidate['model']} {fid} {condition}")
        calibration_rows.append({**candidate, "train_mean_position_rmse_m": float(np.mean(values))})
    best = {model: min((x for x in calibration_rows if x["model"] == model), key=lambda x: x["train_mean_position_rmse_m"])
            for model in ["fixed_covariance_kf", "innovation_adaptive_R_kf"]}
    write_json(OUT / "calibration.json", {"all_candidates": calibration_rows, "selected": best, "evaluation_used": False,
                                         "protocol_sha256": digest(protocol_path)})
    rows = []
    for entry in evaluation:
        fid = entry["flight_id"]
        t, p = data[fid]
        for condition in ["nominal", "R_step", "outliers"]:
            for rep in range(4):
                acq, y, jitter = channel(fid, t, p, condition, 100 + rep)
                for delay in [0., .04, .08]:
                    for model, candidate in best.items():
                        metrics = replay(t, p, acq, y, jitter, delay, **{k: candidate[k] for k in ["q", "r", "tau_r"]})
                        rows.append({"flight_id": fid, "family": entry["family"], "speed": entry["speed"], "condition": condition,
                                     "replicate": rep, "nominal_delay_ms": int(round(delay * 1000)), "model": model, **metrics})
                        done += 1
                        status("paired_whole_flight_evaluation", done, 720, current=f"{fid} {condition} rep{rep} {int(delay*1000)}ms {model}")
    with (OUT / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    aggregates = []
    rng = np.random.default_rng(20261123)
    for condition in ["nominal", "R_step", "outliers"]:
        for delay in [0, 40, 80]:
            paired = []
            for entry in evaluation:
                frows = [x for x in rows if x["flight_id"] == entry["flight_id"] and x["condition"] == condition and x["nominal_delay_ms"] == delay]
                fmean = {m: float(np.mean([x["position_rmse_m"] for x in frows if x["model"] == m])) for m in best}
                paired.append([fmean["fixed_covariance_kf"], fmean["innovation_adaptive_R_kf"]])
            paired = np.asarray(paired)
            differences = paired[:, 1] - paired[:, 0]
            boot = differences[rng.integers(0, len(differences), size=(10000, len(differences)))].mean(axis=1)
            aggregates.append({"condition": condition, "nominal_delay_ms": delay, "independent_recorded_flights": len(paired),
                               "synthetic_corruption_replicates_per_flight": 4, "fixed_mean_rmse_m": float(paired[:, 0].mean()),
                               "adaptive_mean_rmse_m": float(paired[:, 1].mean()), "adaptive_minus_fixed_m": float(differences.mean()),
                               "paired_flight_bootstrap95_m": [float(x) for x in np.quantile(boot, [.025, .975])],
                               "mean_relative_reduction_percent": float(np.mean(100 * (1 - paired[:, 1] / paired[:, 0])))})
    summary = {"status": "completed", "kind": "external_recorded_motion_synthetic_sensor_development_replay",
               "completed_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(time.time() - START, 2),
               "training_flights": len(train), "evaluation_flights": len(evaluation), "calibration_filter_runs": 288,
               "evaluation_filter_runs": len(rows), "paired_evaluation_channels": len(rows) // 2,
               "selected_train_only_parameters": best, "aggregates": aggregates,
               "provenance": {"source_commit": manifest["commit"], "download_manifest_sha256": digest(ROOT / "download_manifest.json"),
                              "protocol_sha256": digest(protocol_path), "source_code_sha256": digest(__file__),
                              "results_sha256": digest(OUT / "results.csv"), "flight_audit_sha256": digest(OUT / "flight_audit.json")},
               "evidence_boundary": "6 test flights only; repeats are injected channels. Real motion, artificial noise and packet timing. No controller re-execution, no physical latency, no dynamic-neural-tau claim. Formal S3 untouched."}
    write_json(OUT / "summary.json", summary)
    status("completed", done, done, summary="summary.json", results="results.csv", elapsed_compute_seconds=summary["elapsed_seconds"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", LAST_STATUS.get("completed", 0), LAST_STATUS.get("total", 720), error=str(exc))
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
