"""Train causal Reacher baselines and replay a frozen paired development bank."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import re
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "adaptive_memory"
sys.path.insert(0, str(PREVIOUS))

import run as support
import run_reacher_retest as prior
import run_reacher_margin as margin
import run_reacher_ff as ff
from reacher_retest_residual import FixedGainResidual
from factorial_model import _Digest

np, torch = support.np, support.torch
from torch import nn

KINDS = ("gru_d", "ltc", "cfc")
KF_FILTERED = "adaptive_kf_velocity_filtered"
POOL = range(8_620_001, 8_620_385)
COUNT = 16
SEEDS = prior.OPTIMIZERS
TITLES = (prior.RESIDUAL, *KINDS)
METRICS = ("tracking_rmse", "control_energy", "saturation_fraction")
RETENTION = .70
TRAINING = HERE / "result"
OUT = TRAINING


class Baseline(nn.Module):
    gated = FixedGainResidual.gated
    forward = FixedGainResidual.forward

    def __init__(self, kind, width, info, cfg, scales, observer_class):
        super().__init__()
        self.cfg = cfg
        spec = {**info, "input_dim": 15}
        scale = np.concatenate((np.ones(8, np.float32), scales["x_scale"][8:11],
                                np.ones(4, np.float32)))
        self.core = observer_class(kind, spec, {
            "hidden_size": width,
            "tau_min_seconds": cfg.tau_min_seconds,
            "tau_max_seconds": cfg.tau_max_seconds,
            "tau_initial_seconds": cfg.tau_initial_seconds,
            "action_history_max_ticks": 0,
        }, scale, scales["residual_cap"])
        nn.init.zeros_(self.core.output.weight)
        nn.init.zeros_(self.core.output.bias)
        for name in ("k_mean", "k_scale", "residual_rms", "residual_cap"):
            self.register_buffer(name, torch.from_numpy(scales[name]).clone())

    def initial(self, count):
        return self.core.initial(count), self.k_mean.new_zeros(count, 4)

    def step(self, raw, kf, event, state):
        carry, previous_kf = state
        present, innovation, age = event.split(2, dim=-1)
        innovation = innovation.clamp(-self.cfg.innovation_clip, self.cfg.innovation_clip) * present
        features = torch.cat((innovation, present, present, age * present, raw[:, 8:11], previous_kf), dim=-1)
        correction, carry, _ = self.core.step(features, carry)
        return correction.tanh() * self.residual_cap, (carry, (kf - self.k_mean) / self.k_scale)


def build_baseline(kind, info, scales, observer_class, target, seed, width=None):
    def create(size):
        return Baseline(kind, size, info, prior.MODEL_CFG, scales, observer_class)

    def parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    with torch.random.fork_rng(devices=[]):
        if width is None:
            width = min(range(12, 41), key=lambda size: abs(parameters(create(size)) - target))
        torch.manual_seed(seed)
        model = create(width)
    return model, width, parameters(model)


def fit(model, arrays, seed, on_step):
    cfg = model.cfg
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x52454143]))
    sampler = _Digest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    steps = np.arange(cfg.sequence_length)
    for index in range(1, cfg.optimizer_steps + 1):
        episodes = rng.integers(len(arrays[0]), size=cfg.batch_size)
        offsets = rng.integers(arrays[0].shape[1]-cfg.sequence_length+1, size=cfg.batch_size)
        sampler.update(episodes, offsets)
        batch = (episodes[:, None], offsets[:, None] + steps)
        raw, kf, events, target = (torch.from_numpy(array[batch]) for array in arrays)
        residual = model(raw, kf, events, torch.from_numpy(offsets))
        loss = ((residual[:, cfg.burn_in:] - target[:, cfg.burn_in:]) / model.residual_rms).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        on_step(index)
    return {"training_batch_index_sha256": sampler.hexdigest(),
            "final_batch_normalized_mse": float(loss.detach())}


def progress(phase, done, total, *, force=False, **current):
    if phase != support.STATUS["phase"]:
        support.stage(phase, total)
    support.update(force=force, jobs_completed=done, jobs_expected=total, current=current)


def analyze(rows, cases):
    lookup = {}
    exogenous = {}
    for row in rows:
        cell = (row["regime"], row["delay"], row["case_seed"])
        if exogenous.setdefault(cell, row["exogenous_sha256"]) != row["exogenous_sha256"]:
            raise ValueError(f"Exogenous mismatch: {cell}")
        key = (*cell, row["arm"], row["optimizer_seed"])
        if key in lookup:
            raise ValueError(f"Duplicate rollout: {key}")
        lookup[key] = row
    arms = (*TITLES, prior.KALMAN, KF_FILTERED)
    rng = np.random.default_rng(20261123081)
    nboot = 4000
    # Cross resample fit IDs and scene IDs, retaining the same draws for all arms and conditions.
    fit_weight = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), nboot)
    scene_weight = rng.multinomial(len(cases), np.full(len(cases), 1 / len(cases)), nboot)
    weights = (fit_weight[:, :, None] * scene_weight[:, None, :]).reshape(nboot, -1) / (len(SEEDS)*len(cases))
    interval = lambda samples: np.percentile(samples, [2.5, 97.5], axis=0).tolist()
    results = {}
    for regime, delay in prior.CELLS:
        metrics, draws, selected = {}, {}, {}
        for arm in arms:
            bank = [lookup[regime, delay, case, arm, seed if arm in TITLES else None]
                    for seed in SEEDS for case in cases]
            selected[arm] = bank
            matrix = np.array([[row["metrics"][field] for field in METRICS] for row in bank])
            metrics[arm], draws[arm] = matrix.mean(0), weights @ matrix
        output = {}
        for arm in arms:
            unique = selected[arm] if arm in TITLES else selected[arm][:len(cases)]
            entry = {"mean": dict(zip(METRICS, metrics[arm], strict=True)), "count": len(unique),
                     "failures": sum(row["failed"] for row in unique),
                     "above_5mm": sum(row["metrics"]["tracking_rmse"] > .005 for row in unique),
                     "paired": {}}
            for ref in (prior.RESIDUAL, prior.KALMAN, KF_FILTERED):
                if arm == ref:
                    continue
                point = metrics[arm] - metrics[ref]
                diff = draws[arm] - draws[ref]
                with np.errstate(divide="ignore", invalid="ignore"):
                    saving = -100 * diff[:, 1] / draws[ref][:, 1]
                entry["paired"][ref] = {
                    "difference": dict(zip(METRICS, point, strict=True)),
                    "interval_95": dict(zip(METRICS, np.asarray(interval(diff)).T.tolist(), strict=True)),
                    "effort_reduction_pct": float(-100 * point[1] / metrics[ref][1]) if metrics[ref][1] else None,
                    "effort_reduction_interval_95": interval(saving) if np.isfinite(saving).all() else None,
                }
            output[arm] = entry
        results[f"{regime}_{delay*20}ms"] = output
    return {"by_condition": results, "complete_exogenous_pairs": len(exogenous),
            "rollout_count": len(lookup), "interval_scope": "development, descriptive pointwise intervals"}


def run(resume_trained):
    progress("preflight", 0, 1, force=True)
    old, checkpoint_hashes, robots, nominal, adaptive, fixed, _, _ = margin.load()
    _, threshold, _, retention = ff.load()
    if retention != RETENTION:
        raise ValueError("Velocity correction changed")
    _, _, modules, source, scales = prior.load()
    meta = robots.metadata(prior.reacher.TASK)
    manifest = json.loads(prior.reacher.raw(prior.reacher.SNAP / prior.reacher.MANIFEST,
                                            prior.reacher.EXECUTION))
    rel = "scripts/nc_stage2_models.py"
    model_code = prior.reacher.SNAP / rel
    prior.reacher.raw(model_code, manifest["files"][rel])
    sys.path.insert(0, str(model_code.parent))
    try:
        from nc_stage2_models import RobotObserver
    finally:
        sys.path.remove(str(model_code.parent))
    if Path(sys.modules[RobotObserver.__module__].__file__).resolve() != model_code:
        raise RuntimeError("Loaded the wrong baseline implementation")

    # Refuse any collision with a previous public pilot protocol or its screening tape.
    old_seeds = set()
    for name in ("protocol.json", "analysis.json"):
        for path in (PREVIOUS / "runs").glob(f"*/{name}"):
            if path.stat().st_size < 20_000_000:
                old_seeds.update(map(int, re.findall(r'(?<![\d.])8620\d{3}(?![\d.])',
                                                    path.read_text(encoding="utf-8-sig"))))
    old_registry = json.loads(prior.reacher.raw(prior.reacher.PRIOR_VALIDATION, prior.reacher.PRIOR_PLAN))
    old_seeds.update(n for seeds in old_registry["case_seeds_by_task"].values() for n in seeds)
    if set(POOL) & old_seeds:
        raise ValueError("New reference bank overlaps a previous public evaluation")
    target = sum(p.numel() for p in fixed[SEEDS[0]].parameters() if p.requires_grad)
    selection = {kind: build_baseline(kind, meta, scales, RobotObserver, target, SEEDS[0])[1:]
                 for kind in KINDS}
    local = robots.nominal_local_model(prior.reacher.TASK)
    # Same fast path cutoff from the preexisting controller diagnostic, without using rollout scores.
    with ExitStack() as cleanup:
        plant = robots._Simulator(prior.reacher.TASK)
        cleanup.callback(plant.close)
        nominal_plant = robots._Simulator(prior.reacher.TASK)
        cleanup.callback(nominal_plant.close)
        cases = []
        for seed in POOL:
            plant.reset(robots._episode_stream(seed)[0])
            value = ff._reference_features(plant)["tip_reference_speed_rms_m_s"]
            if value >= threshold:
                cases.append(seed)
                if len(cases) == COUNT:
                    break
        if len(cases) != COUNT:
            raise ValueError("Insufficient fast references in the deterministic public bank")
        plan = {
            "purpose": "Reacher development comparison of timing-aware recurrent baselines and fixed residual",
            "frozen_at_utc": support.now(), "code_sha256": support.digest(Path(__file__)),
            "training_protocol_sha256": margin.PRIOR_PROTOCOL, "baseline_code_sha256": manifest["files"][rel],
            "simulator_code_sha256": modules, "fixed_checkpoint_sha256": checkpoint_hashes,
            "trained_arms": selection, "fixed_residual_parameters": target, "optimizer_seeds": SEEDS,
            "training_steps_per_fit": prior.MODEL_CFG.optimizer_steps, "case_seeds": cases,
            "fast_path_cutoff_m_s": threshold, "conditions": prior.CELLS,
            "controller": "shared PD plus reference acceleration feedforward, ideal actuator",
            "velocity_filter_retention": RETENTION, "filter_scope": "all learned arms, plus a filtered KF control",
            "kalman_arms": [prior.KALMAN, KF_FILTERED], "formal_holdout_accessed": False,
            "baseline_inputs": "accepted whitened innovation, arrival mask and sample age, elapsed time, "
                               "last applied action, and prior nominal KF state. No regime or true state input.",
            "analysis": "4000 crossed fit and scenario resamples, shared draws, pointwise descriptive 95% intervals",
        }
        prior_plan = None
        if resume_trained:
            prior_plan = support.digest(TRAINING / "protocol.json")
            saved_plan = json.loads((TRAINING / "protocol.json").read_bytes())
            if any(saved_plan.get(key) != support.clean(value) for key, value in plan.items()
                   if key not in ("frozen_at_utc", "code_sha256")):
                raise ValueError("Continuation changed the frozen training or rollout specification")
            plan["continued_from_protocol_sha256"] = prior_plan
            plan["continuation_reason"] = "Initialize a separate nominal Reacher simulator for feedforward"
        support.new_json("protocol.json", plan)
        protocol = support.digest(OUT / "protocol.json")
        progress("prepare_inputs", 0, len(source[0]), force=True, protocol_sha256=protocol)
        arrays = None if resume_trained else prior.prepare_training(meta, nominal, source)
        old_training = json.loads((prior.OUT / "training_summary.json").read_bytes())
        old_hash = json.loads((prior.OUT / "summary.json").read_bytes())["result_sha256"]["training_summary.json"]
        prior.reacher.raw(prior.OUT / "training_summary.json", old_hash)
        models = {(prior.RESIDUAL, seed): fixed[seed] for seed in SEEDS}
        receipts = {}
        budget = len(KINDS)*len(SEEDS)*prior.MODEL_CFG.optimizer_steps
        saved_receipts = (json.loads((TRAINING / "training_summary.json").read_bytes())
                          if resume_trained else {})
        progress("verify_checkpoints" if resume_trained else "train", 0, budget, force=True)
        for number, (kind, seed) in enumerate((kind, seed) for kind in KINDS for seed in SEEDS):
            width, nparam = selection[kind]
            model, _, _ = build_baseline(kind, meta, scales, RobotObserver, target, seed, width)
            name = f"{kind}_seed{seed}.pt"
            if resume_trained:
                receipt = saved_receipts[name]
                prior.reacher.raw(TRAINING / name, receipt["sha256"])
                checkpoint = torch.load(TRAINING / name, weights_only=True, map_location="cpu")
                if (checkpoint["protocol_sha256"], checkpoint["kind"], checkpoint["seed"],
                    checkpoint["width"], receipt["parameters"]) != (prior_plan, kind, seed, width, nparam):
                    raise ValueError(f"Checkpoint identity mismatch: {name}")
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
                    raise ValueError(f"Nonfinite checkpoint: {name}")
            else:
                receipt = fit(model, arrays, seed, lambda step: progress(
                    "train", number*prior.MODEL_CFG.optimizer_steps+step, budget, arm=kind, optimizer_seed=seed))
                with (OUT / name).open("xb") as handle:
                    torch.save({"state_dict": model.state_dict(), "protocol_sha256": protocol,
                                "kind": kind, "seed": seed, "width": width}, handle)
                receipt = {**receipt, "sha256": support.digest(OUT / name), "parameters": nparam}
            if receipt["training_batch_index_sha256"] != old_training["optimizer_receipts"][str(seed)]["training_batch_index_sha256"]:
                raise ValueError("Training minibatches differ from fixed residual")
            models[kind, seed] = model.eval()
            receipts[name] = receipt
        support.new_json("training_summary.json", receipts)
        tables = ff.build_tables(robots, plant, nominal_plant, cases)
        total = len(cases)*len(prior.CELLS)*(len(models)+2)
        rows = []
        progress("paired_reacher", 0, total, force=True)
        arms = [(prior.KALMAN, None), (KF_FILTERED, None), *models]
        with (OUT / "feedback.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            for regime, delay in prior.CELLS:
                for case in cases:
                    for kind, seed in arms:
                        body = ff.FeedforwardPlant(plant, tables[case])
                        if kind != prior.KALMAN:
                            body = ff.speed.DiagnosticSimulator(body, local, retention=RETENTION)
                        row = prior.rollout(robots, body, adaptive if seed is None else nominal,
                                            models.get((kind, seed)), regime, delay, case)
                        row.update(arm=kind, optimizer_seed=seed)
                        support.append(stream, row)
                        rows.append(row)
                        progress("paired_reacher", len(rows), total, arm=kind, condition=[regime, delay*20])
        if len(rows) != total:
            raise ValueError("Rollout census incomplete")
    progress("analyze", 0, 1, force=True)
    publish(rows, cases, protocol, resume_trained, elapsed_before=0.)


def publish(rows, cases, protocol, resumed_training, elapsed_before):
    if len(rows) != len(cases)*len(prior.CELLS)*(len(TITLES)*len(SEEDS)+2):
        raise ValueError("Rollout census incomplete")
    analysis = analyze(rows, cases)
    training = json.loads((OUT / "training_summary.json").read_bytes())
    support.new_json("analysis.json", analysis)
    support.new_json("summary.json", {"status": "completed", "protocol_sha256": protocol,
                     "paired_scenarios_per_condition": COUNT, "rollouts": len(rows),
                     "trained_fits": len(training), "resumed_from_saved_fits": resumed_training,
                     "failures": dict(Counter(row["arm"] for row in rows if row["failed"])),
                     "elapsed_seconds": elapsed_before + time.perf_counter()-support.t0,
                     "result_sha256": {name: support.digest(OUT/name) for name in
                                      ("analysis.json", "feedback.jsonl", "training_summary.json")}})
    support.update(force=True, status="completed", phase="complete", jobs_completed=1, jobs_expected=1)


def finish_analysis():
    previous = json.loads((OUT / "progress.json").read_bytes())
    if previous["status"] != "failed" or previous["phase"] != "analyze":
        raise ValueError("Only continue an interrupted analysis with complete rollouts")
    protocol = support.digest(OUT / "protocol.json")
    plan = json.loads((OUT / "protocol.json").read_bytes())
    rows = [json.loads(line) for line in (OUT / "feedback.jsonl").read_bytes().splitlines()]
    support.new_json("analysis_continuation.json", {
        "recorded_at_utc": support.now(),
        "reason": "Orient percentile endpoints by metric for JSON serialization",
        "analysis_code_sha256": support.digest(Path(__file__)),
        "protocol_sha256": protocol, "rollouts_sha256": support.digest(OUT / "feedback.jsonl"),
        "previous_status": previous,
    })
    progress("analyze", 0, 1, force=True)
    publish(rows, plan["case_seeds"], protocol, True, previous["elapsed_seconds_total"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume-trained", action="store_true")
    modes.add_argument("--analyze-existing", action="store_true")
    args = parser.parse_args()
    if args.resume_trained or args.analyze_existing:
        OUT = HERE / "evaluation"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not args.analyze_existing:
        OUT.mkdir(exist_ok=False)
    support.OUT = OUT
    try:
        finish_analysis() if args.analyze_existing else run(args.resume_trained)
    except Exception as error:
        support.update(force=True, status="failed", error=str(error))
        traceback.print_exc()
        raise SystemExit(1)
