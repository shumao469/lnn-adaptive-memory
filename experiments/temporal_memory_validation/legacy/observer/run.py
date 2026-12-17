"""Prospective adaptive innovation-gain Reacher pilot."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "reacher_objectives"
sys.path.insert(0, str(PRIOR))
import evaluate_objectives as ev
import train_objectives as train
from adaptive_observer import AdaptiveObserver

np, torch, base, prior = ev.np, ev.torch, ev.base, ev.prior
OUT = ROOT / "outputs"
ev.OUT = OUT
ev.LEARNED = ("fixed_continued", "adaptive_gain", "gain_clamped", "gru_d_torque")
ev.ARMS = (*ev.LEARNED, ev.KF)
ev.TEST_COUNT = 60
DEV, TEST = range(8720001, 8720513), range(8721001, 8721513)
NDEV, NTEST = 12, 32
NWORK = 5


def configure():
    ev.OUT = OUT
    ev.LEARNED = ("fixed_continued", "adaptive_gain", "gain_clamped", "gru_d_torque")
    ev.ARMS = (*ev.LEARNED, ev.KF)
    ev.TEST_COUNT = 60


def cases(robots, cutoff):
    sim = robots._Simulator(prior.reacher.TASK)
    result = []
    try:
        for pool, count in ((DEV, NDEV), (TEST, NTEST)):
            selected = []
            for seed in pool:
                sim.reset(robots._episode_stream(seed)[0])
                if ev.ff._reference_features(sim)["tip_reference_speed_rms_m_s"] >= cutoff:
                    selected.append(seed)
                    if len(selected) == count:
                        break
            if len(selected) != count:
                raise RuntimeError("Not enough fast reference scenarios")
            result.append(selected)
    finally:
        sim.close()
    return result


def fit_pair(base_models, meta, nominal, archive, scales, plan_sha):
    old = prior.update
    prior.update = lambda *args, **kwargs: None
    try:
        arrays = prior.prepare_training(meta, nominal, archive)
    finally:
        prior.update = old
    cfg = prior.MODEL_CFG
    receipts = {}
    total = 2 * len(ev.SEEDS) * cfg.optimizer_steps
    n = 0
    for seed in ev.SEEDS:
        for kind, adapt in (("fixed_continued", False), ("adaptive_gain", True)):
            model = AdaptiveObserver(cfg, scales, adapt)
            missing, unexpected = model.load_state_dict(base_models[seed].state_dict(), strict=False)
            if missing != ["gain_context.weight"] or unexpected:
                raise RuntimeError("Prior checkpoint incompatibility")
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0x41474532]))
            sampler = base._Digest()
            for step in range(1, cfg.optimizer_steps + 1):
                episodes = rng.integers(len(arrays[0]), size=cfg.batch_size)
                offsets = rng.integers(arrays[0].shape[1]-cfg.sequence_length+1, size=cfg.batch_size)
                sampler.update(episodes, offsets)
                ix = episodes[:, None], offsets[:, None] + np.arange(cfg.sequence_length)
                raw, kf, events, target = (torch.from_numpy(array[ix]) for array in arrays)
                pred = model(raw, kf, events, torch.from_numpy(offsets))
                error = (pred[:, cfg.burn_in:] - target[:, cfg.burn_in:]) / model.residual_rms
                loss = error.square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                n += 1
                if step % 16 == 0:
                    ev.publish_status("train", n, total, model=kind, seed=seed, step=step)
            name = f"{kind}_{seed}.pt"
            with (OUT / name).open("xb") as f:
                torch.save({"kind": kind, "seed":seed, "protocol_sha256":plan_sha,
                            "state_dict":model.state_dict()}, f)
            receipts[name] = {"sha256":ev.digest(OUT/name), "batch_sha256":sampler.hexdigest(),
                              "loss":float(loss.detach()), "steps":cfg.optimizer_steps}
    for seed in ev.SEEDS:
        if receipts[f"fixed_continued_{seed}.pt"]["batch_sha256"] != receipts[f"adaptive_gain_{seed}.pt"]["batch_sha256"]:
            raise ValueError("Matched continuation batches differ")
    ev.write("training_summary.json", receipts)
    return receipts


def init_worker(old_checkpoints, training, plan_sha):
    configure()
    ev.initialize_worker(old_checkpoints)
    for seed in ev.SEEDS:
        del ev.models[prior.RESIDUAL, seed]
    _, _, _, _, scales = prior.load()
    for seed in ev.SEEDS:
        for kind in ("fixed_continued", "adaptive_gain", "gain_clamped"):
            src = "adaptive_gain" if kind == "gain_clamped" else kind
            name = f"{src}_{seed}.pt"
            payload = torch.load(io.BytesIO(prior.reacher.raw(OUT/name, training[name]["sha256"])),
                                 map_location="cpu", weights_only=True)
            if (payload["kind"], payload["seed"], payload["protocol_sha256"]) != (src, seed, plan_sha):
                raise ValueError("New checkpoint identity")
            model = AdaptiveObserver(prior.MODEL_CFG, scales, adapt=kind=="adaptive_gain")
            model.load_state_dict(payload["state_dict"], strict=True)
            if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
                raise ValueError("Non-finite checkpoint")
            ev.models[kind,seed] = model.eval()


def main():
    OUT.mkdir(exist_ok=False)
    configure()
    ev.publish_status("preflight")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source_plan, source_hashes, robots, nominal, adaptive, fixed, _, _ = ev.margin.load()
    _, _, _, archive, scales = prior.load()
    previous = ev.read(PRIOR / "paired/protocol.json")
    dev, test = cases(robots, previous["cutoff_m_per_s"])
    previous_fit = ev.checkpoint_manifest(ev.read(PRIOR/"training/summary.json"),
                                          ev.read(ev.OLD/"evaluation/protocol.json"))
    checkpoints = {("gru_d_torque",seed):previous_fit["gru_d__pv_torque",seed] for seed in ev.SEEDS}
    plan = {
        "scope":"Prospective development pilot. No protected S3 data or physical robot.",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "source_code_sha256":ev.digest(Path(__file__)),
        "observer_code_sha256":ev.digest(ROOT/"adaptive_observer.py"),
        "training_archive_sha256":prior.ARCHIVE_DIGEST,
        "base_checkpoint_sha256":source_hashes,
        "arms":ev.ARMS, "seed":ev.SEEDS, "dev_cases":dev, "test_cases":test,
        "conditions":ev.CELLS, "fast_reference_cutoff":previous["cutoff_m_per_s"],
        "training":"Matched fixed and adaptive initialization from identical existing checkpoint; 192 AdamW continuation steps each with identical batch indices and state MSE objective. Only adaptive has a learnable 6-input gain context.",
        "inference":"Capture-aligned innovations, current observed packet age and causal history plus known past action. No stress label, truth, future or oracle input.",
        "intervention":"gain_clamped uses the adaptive checkpoint while gain-context output is set to zero. Static base gain and all other weights remain intact.",
        "filter_grid":ev.FILTERS, "calibration":previous["calibration"],
        "analysis":"paired scenario and optimizer bootstrap, 20000 draws, 60-test one-sided Bonferroni endpoints; three seeds limit resolution",
        "gate":previous["gate"], "controller":previous["common_controller"],
    }
    ev.write("protocol.json",plan)
    plan_sha=ev.digest(OUT/"protocol.json")
    trained=fit_pair(fixed,robots.metadata(prior.reacher.TASK),nominal,archive,scales,plan_sha)
    with ProcessPoolExecutor(NWORK, initializer=init_worker, initargs=(checkpoints,trained,plan_sha)) as pool:
        cal=ev.evaluate(pool,"calibrate_filters",dev,{arm:ev.FILTERS for arm in ev.ARMS})
        choices=ev.calibrate(cal,dev)
        ev.write("frozen_filters.json",{"choices":choices,"sha256":ev.digest(OUT/"calibrate_filters.jsonl"),
                                       "frozen_at_utc":datetime.now(timezone.utc).isoformat()})
        rows=ev.evaluate(pool,"evaluate_frozen_filters",test,
                         {arm:tuple(sorted({value["chosen"]["alpha"],ev.COMMON_ALPHA})) for arm,value in choices.items()})
    ev.publish_status("analyze")
    report=ev.summarize(rows,test,choices)
    report["common_070_filter_sensitivity"]=ev.summarize(
        rows,test,{arm:{"chosen":{"alpha":ev.COMMON_ALPHA}} for arm in ev.ARMS})
    ev.write("analysis.json",report)
    ev.write("summary.json",{"status":"completed","protocol_sha256":plan_sha,
             "training_fits":len(trained),"calibration_rollouts":len(cal),"evaluation_rollouts":len(rows),
             "test_scenarios":len(test),"all_conditions_pass":report["all_conditions_pass"],
             "elapsed_seconds":round(time.perf_counter()-ev.START,2),
             "result_sha256":{p:ev.digest(OUT/p) for p in ("training_summary.json","frozen_filters.json",
             "calibrate_filters.jsonl","evaluate_frozen_filters.jsonl","analysis.json")}})
    ev.publish_status("complete",len(rows),len(rows),status="completed")


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        if OUT.exists():
            ev.publish_status("failed",status="failed",error=str(error))
        raise
