"""Calibrate output velocity filters and evaluate matched Reacher loss variants."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
from html import escape
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "reacher_baselines"
TRAIN = HERE / "training"
OUT = HERE / "paired"
sys.path.insert(0, str(OLD))
import run_baselines as base

np, torch = base.np, base.torch
prior, margin, ff = base.prior, base.margin, base.ff
REACHER = prior.reacher
METHODS = ("cfc", "gru_d")
VARIANTS = ("mse", "pv_weighted", "pv_torque")
LEARNED = (prior.RESIDUAL, *(f"{m}__{v}" for m in METHODS for v in VARIANTS))
KF = prior.KALMAN
ARMS = (*LEARNED, KF)
SEEDS = base.SEEDS
CELLS = prior.CELLS
FILTERS = (.40, .55, .70, .85, 1.0)
COMMON_ALPHA = .70
DEV_SIZE, EVAL_SIZE = 12, 32
DEV_POOL = range(8_640_001, 8_640_513)
EVAL_POOL = range(8_641_001, 8_641_513)
WORKERS = 6
HORIZON = REACHER.HORIZON
BOOTSTRAP = 20_000
TEST_COUNT = len(LEARNED) * (3 * 3 + 3 * 2)
MARGIN = .00010
CEILING = .005
MIN_GAIN = 20.
PER_CELL = len(LEARNED) * len(SEEDS) + 1
START = time.perf_counter()
STATUS = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Source digest changed: {path.name}")
    return json.loads(data)


def publish_status(phase, done=0, total=None, **details):
    global STATUS
    STATUS = {
        "phase": phase, "status": "running", "pid": os.getpid(),
        "updated_at_utc": base.support.now(), "completed": done, "expected": total,
        "elapsed_seconds": round(time.perf_counter()-START, 2), **details,
    }
    try:
        tmp = OUT / "progress.tmp"
        tmp.write_bytes(base.support.encoded(STATUS))
        tmp.replace(OUT / "progress.json")
    except PermissionError:
        print("Progress JSON busy", flush=True)
    display = escape(json.dumps(STATUS, indent=2, ensure_ascii=False))
    try:
        (OUT / "progress.html").write_text(
            '<meta charset="utf-8"><meta http-equiv="refresh" content="5">'
            '<title>Reacher paired evaluation</title><h1>Reacher paired evaluation</h1>'
            f'<pre>{display}</pre>', encoding="utf-8")
    except PermissionError:
        print("Progress HTML busy", flush=True)


def write(name, data):
    with (OUT / name).open("xb") as handle:
        handle.write(base.support.encoded(data))


def fresh_cases(robots, cutoff):
    occupied = set(DEV_POOL) | set(EVAL_POOL)
    sources = list((base.PREVIOUS / "runs").glob("*/protocol.json"))
    sources += [OLD / "evaluation" / "protocol.json", REACHER.PRIOR_VALIDATION]
    for path in sources:
        text = path.read_text(encoding="utf-8-sig")
        if occupied & {int(n) for n in re.findall(r"(?<![\d.])864[01]\d{3}(?![\d.])", text)}:
            raise ValueError(f"Development seed collision: {path}")
    sim = robots._Simulator(REACHER.TASK)
    result = []
    try:
        for pool, count in ((DEV_POOL, DEV_SIZE), (EVAL_POOL, EVAL_SIZE)):
            cases = []
            for seed in pool:
                sim.reset(robots._episode_stream(seed)[0])
                if ff._reference_features(sim)["tip_reference_speed_rms_m_s"] >= cutoff:
                    cases.append(seed)
                    if len(cases) == count:
                        break
            if len(cases) != count:
                raise ValueError("Fast-reference screening bank exhausted")
            result.append(cases)
    finally:
        sim.close()
    return result


def await_training():
    path = TRAIN / "summary.json"
    deadline = time.monotonic() + 30*60
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Objective training did not publish its completion receipt")
        publish_status("waiting_for_training")
        time.sleep(5)
    receipt = read(path)
    if receipt["status"] != "completed":
        raise RuntimeError("Objective training failed to complete")
    return receipt


def checkpoint_manifest(training, old):
    result = {}
    original = read(OLD / "result" / "training_summary.json")
    original_protocol = digest(OLD / "result" / "protocol.json")
    new_protocol = training["protocol_sha256"]
    read(TRAIN / "protocol.json", new_protocol)
    for name in METHODS:
        width, _ = old["trained_arms"][name]
        for seed in SEEDS:
            original_name = f"{name}_seed{seed}.pt"
            result[f"{name}__mse",seed] = (
                OLD / "result" / original_name, original[original_name]["sha256"],
                original_protocol, name, width, None)
            for variant in VARIANTS[1:]:
                file = f"{name}__{variant}__seed{seed}.pt"
                result[f"{name}__{variant}",seed] = (
                    TRAIN / file, training["checkpoint_sha256"][file],
                    new_protocol, name, width, variant)
    return result


def initialize_worker(checkpoints):
    global robots, nominal, adaptive, models, local, plant, nominal_plant, tables
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old, _, robots, nominal, adaptive, fixed, _, _ = margin.load()
    _, _, _, _, scales = prior.load()
    spec = robots.metadata(REACHER.TASK)
    snapshot = REACHER.SNAP / "scripts"
    sys.path.insert(0, str(snapshot))
    try:
        from nc_stage2_models import RobotObserver
    finally:
        sys.path.remove(str(snapshot))
    if Path(sys.modules[RobotObserver.__module__].__file__).resolve() != snapshot / "nc_stage2_models.py":
        raise ValueError("Wrong model source")
    models = {(prior.RESIDUAL, seed): model for seed, model in fixed.items()}
    for key, (path, sha, protocol, kind, width, variant) in checkpoints.items():
        arm, seed = key
        payload = torch.load(io.BytesIO(REACHER.raw(path, sha)), weights_only=True, map_location="cpu")
        if (payload["protocol_sha256"], payload["kind"], payload["seed"], payload["width"]) != (
            protocol, kind, seed, width):
            raise ValueError(f"Checkpoint identity: {path}")
        if variant is not None and payload.get("objective_variant") != variant:
            raise ValueError(f"Checkpoint objective: {path}")
        model, _, _ = base.build_baseline(kind, spec, scales, RobotObserver, None, seed, width)
        model.load_state_dict(payload["state_dict"], strict=True)
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError(f"Nonfinite checkpoint: {path}")
        models[arm,seed] = model.eval()
    local = robots.nominal_local_model(REACHER.TASK)
    plant = robots._Simulator(REACHER.TASK)
    nominal_plant = robots._Simulator(REACHER.TASK)
    tables = {}


def evaluate_case(task):
    regime, delay, case, filters = task
    if case not in tables:
        tables.update(ff.build_tables(robots, plant, nominal_plant, [case]))
    rows = []
    identity = None
    for arm, seed in [(KF, None), *models]:
        for alpha in filters[arm]:
            body = ff.FeedforwardPlant(plant, tables[case])
            if alpha < 1.0:
                body = ff.speed.DiagnosticSimulator(body, local, retention=alpha)
            row = prior.rollout(robots, body, adaptive if arm == KF else nominal,
                                models.get((arm, seed)), regime, delay, case)
            row.update(arm=arm, optimizer_seed=seed, velocity_filter=alpha)
            tape = row["exogenous_sha256"]
            if identity is not None and tape != identity:
                raise ValueError(f"Exogenous tape drift for {task[:3]}")
            identity = tape
            if row["completed_ticks"] != HORIZON and not row["failed"]:
                raise ValueError("Partial rollout lacks a recorded failure")
            rows.append(row)
    return rows


def evaluate(executor, phase, cases, filters):
    tasks = [(r, d, case, filters) for r,d in CELLS for case in cases]
    per = sum(len(filters[arm]) * (1 if arm == KF else len(SEEDS)) for arm in ARMS)
    total = len(tasks) * per
    start = time.perf_counter()
    result = []
    publish_status(phase, 0, total)
    with (OUT / f"{phase}.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for group in executor.map(evaluate_case, tasks, chunksize=1):
            if len(group) != per:
                raise ValueError("Mismatch in complete case count")
            for row in group:
                base.support.append(stream, row)
            stream.flush()
            result.extend(group)
            elapsed = time.perf_counter() - start
            eta = elapsed * (total-len(result)) / len(result)
            publish_status(phase, len(result), total, remaining_seconds=round(eta, 1))
    return result


def index(rows):
    mapped = {}
    for row in rows:
        key = tuple(row[key] for key in ("regime","delay","case_seed","arm","optimizer_seed","velocity_filter"))
        if key in mapped:
            raise ValueError(f"Duplicate {key}")
        mapped[key] = row
    return mapped


def calibrate(rows, cases):
    records = index(rows)
    raw_kf = {(r,d): np.mean([records[r,d,z,KF,None,1.0]["metrics"]["tracking_rmse"] for z in cases])
              for r,d in CELLS}
    choices = {}
    for arm in ARMS:
        candidates = []
        seeds = (None,) if arm == KF else SEEDS
        for alpha in FILTERS:
            stats = {}
            for r,d in CELLS:
                bank = [records[r,d,z,arm,s,alpha] for s in seeds for z in cases]
                error = np.mean([row["metrics"]["tracking_rmse"] for row in bank])
                stats[f"{r}_{d*20}ms"] = {
                    "tracking_m": error, "excess_vs_raw_kf_m": error-raw_kf[r,d],
                    "effort": np.mean([row["metrics"]["control_energy"] for row in bank]),
                    "failures": sum(row["failed"] for row in bank),
                }
            qualified = all(v["tracking_m"] <= CEILING and v["excess_vs_raw_kf_m"] <= MARGIN
                            and v["failures"] == 0 for v in stats.values())
            effort = float(np.mean([v["effort"] for cell, v in stats.items() if cell.startswith("r_up")]))
            candidates.append({"alpha": alpha, "eligible": qualified, "mean_r_up_effort": effort,
                               "conditions": stats})
        eligible = [option for option in candidates if option["eligible"]]
        chosen = (min(eligible, key=lambda option: (option["mean_r_up_effort"], -option["alpha"]))
                  if eligible else candidates[-1])
        choices[arm] = {"chosen": chosen, "any_filter_eligible": bool(eligible), "candidates": candidates}
    return choices


def summarize(rows, cases, choices):
    records = index(rows)
    n = len(cases)*len(SEEDS)
    rng = np.random.default_rng(20261123093)
    fit_weights = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), BOOTSTRAP)
    scene_weights = rng.multinomial(len(cases), np.full(len(cases), 1/len(cases)), BOOTSTRAP)
    weights = (fit_weights[:, :, None]*scene_weights[:, None, :]).reshape(BOOTSTRAP,n)/n
    alpha = .05 / TEST_COUNT
    conditions = {}
    gate_ok = Counter()
    for r,d in CELLS:
        means, draws, summary = {}, {}, {}
        for arm in ARMS:
            a = choices[arm]["chosen"]["alpha"]
            bank = [records[r,d,z,arm,None if arm==KF else s,a] for s in SEEDS for z in cases]
            data = np.array([[row["metrics"][key] for key in base.METRICS] for row in bank])
            means[arm], draws[arm] = data.mean(0), weights @ data
            unique = bank[:len(cases)] if arm==KF else bank
            summary[arm] = {"mean": dict(zip(base.METRICS,means[arm],strict=True)),
                            "failures": sum(row["failed"] for row in unique),
                            "above_5mm": sum(row["metrics"]["tracking_rmse"] > CEILING for row in unique),
                            "velocity_filter": a}
        for arm in LEARNED:
            comparators = [KF]
            if "__" in arm:
                original = arm.split("__")[0] + "__mse"
                if original != arm:
                    comparators.append(original)
            summary[arm]["paired"] = {}
            for ref in comparators:
                difference = draws[arm][:,0] - draws[ref][:,0]
                savings = 100*(1 - draws[arm][:,1]/draws[ref][:,1])
                values = {
                    "tracking_diff_m": means[arm][0]-means[ref][0],
                    "tracking_diff_95_m": np.quantile(difference,[.025,.975]).tolist(),
                    "effort_reduction_pct": 100*(1-means[arm][1]/means[ref][1]),
                    "effort_reduction_95_pct": np.quantile(savings,[.025,.975]).tolist(),
                }
                if ref == KF:
                    bounds = {"tracking_upper_m":np.quantile(draws[arm][:,0],1-alpha),
                              "excess_upper_m":np.quantile(difference,1-alpha),
                              "effort_lower_pct":np.quantile(savings,alpha)}
                    passed = (bounds["tracking_upper_m"] <= CEILING and bounds["excess_upper_m"] <= MARGIN
                              and (r!="r_up" or bounds["effort_lower_pct"]>=MIN_GAIN)
                              and summary[arm]["failures"]==0 and summary[KF]["failures"]==0)
                    gate_ok[arm] += int(passed)
                    values["gate"] = {**bounds,"effort_required":r=="r_up","pass":passed}
                summary[arm]["paired"][ref] = values
        conditions[f"{r}_{d*20}ms"] = summary
    return {"conditions":conditions, "corrected_one_sided_alpha":alpha,
            "all_conditions_pass":{arm:gate_ok[arm]==len(CELLS) for arm in LEARNED}}


def main():
    OUT.mkdir(exist_ok=False)
    publish_status("preflight")
    np.seterr(over="raise")
    _, _, robots, _, _, _, _, _ = margin.load()
    old = read(OLD/"evaluation"/"protocol.json")
    dev, test = fresh_cases(robots, old["fast_path_cutoff_m_s"])
    write("protocol.json", {
        "scope":"prospective paired Reacher development; no formal S3 data or hardware",
        "frozen_at_utc":base.support.now(), "code_sha256":digest(Path(__file__)),
        "architecture":list(METHODS), "losses":list(VARIANTS), "optimizer_seeds":SEEDS,
        "previous_evaluation_protocol_sha256":digest(OLD/"evaluation"/"protocol.json"),
        "conditions":CELLS,"fast_development":dev,"fast_evaluation":test,
        "cutoff_m_per_s":old["fast_path_cutoff_m_s"],"velocity_filters":FILTERS,
        "secondary_common_filter":COMMON_ALPHA,
        "calibration":"Each arm selects one global retention. Minimize R-up squared torque "
                      "subject to ≤5 mm, ≤0.10 mm excess vs common raw adaptive KF and zero failures "
                      "in all Q/R delay cells. Highest alpha breaks exact ties. If no option is eligible, "
                      "retain 1.0, report the calibration failure and still score all arms.",
        "common_controller":"frozen PD and reference acceleration feedforward, 20 ms ideal actuator",
        "gate":"vs separately calibrated adaptive KF; all Q/R cells need both tracking limits "
               "and zero failures, and R-up needs ≥20% effort reduction in each delay cell",
        "tracking_m":CEILING,"relative_tracking_m":MARGIN,"minimum_r_up_effort_reduction_pct":MIN_GAIN,
        "bootstrap": {"draws":BOOTSTRAP,"seed":20261123093,"bonferroni_tests":TEST_COUNT,
                      "method":"matched crossed scenario and optimizer seed intervals, pilot, "
                               "based on the empirical variability of three fits"},
        "training_receipt_expected":"training/summary.json",
    })
    training = await_training()
    checkpoints = checkpoint_manifest(training,old)
    write("evaluation_sources.json", {
        "protocol_sha256":digest(OUT/"protocol.json"),
        "train_completion_sha256":digest(TRAIN/"summary.json"),
        "checkpoints": {f"{arm}/{seed}": {"file":str(path),"sha256":sha}
                        for (arm, seed),(path,sha,*_) in checkpoints.items()},
    })
    with ProcessPoolExecutor(WORKERS,initializer=initialize_worker,initargs=(checkpoints,)) as workers:
        calibration_rows = evaluate(workers,"calibrate_filters",dev,{arm:FILTERS for arm in ARMS})
        choices = calibrate(calibration_rows,dev)
        del calibration_rows
        write("frozen_filters.json", {
            "frozen_at_utc":base.support.now(), "calibration_sha256":digest(OUT/"calibrate_filters.jsonl"),
            "choices":choices,
        })
        evaluation_rows = evaluate(workers,"evaluate_frozen_filters",test,
                                   {arm:tuple(sorted({value["chosen"]["alpha"],COMMON_ALPHA}))
                                    for arm,value in choices.items()})
    publish_status("paired_analysis")
    report = summarize(evaluation_rows,test,choices)
    matched_filter = {arm:{"chosen":{"alpha":COMMON_ALPHA}} for arm in ARMS}
    report["common_070_filter_sensitivity"] = summarize(evaluation_rows,test,matched_filter)
    write("analysis.json",report)
    write("summary.json", {"status":"completed","protocol_sha256":digest(OUT/"protocol.json"),
                           "calibration_rollouts":len(dev)*len(CELLS)*PER_CELL*len(FILTERS),
                           "evaluation_rollouts":len(evaluation_rows),"fresh_evaluation_scenarios":len(test),
                           "all_conditions_pass":report["all_conditions_pass"],
                           "results_sha256":{file:digest(OUT/file) for file in
                             ("evaluation_sources.json","frozen_filters.json","evaluate_frozen_filters.jsonl","analysis.json")}})
    publish_status("complete",len(evaluation_rows),len(evaluation_rows),status="completed")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        if OUT.is_dir() and STATUS:
            publish_status(STATUS["phase"],STATUS["completed"],STATUS["expected"],
                           status="failed",error=str(error))
        raise SystemExit(1)
