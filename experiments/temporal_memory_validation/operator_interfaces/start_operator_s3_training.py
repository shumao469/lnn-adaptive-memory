"""One-shot operator-authorized S3-design training, outside the formal project.

Only public training sources/configuration are read from the anchored S3 tree.
The isolated copy reuses its numerical training primitives; it does not call
the official release verifier, trainer entry point, monitor, or evaluator.
Outputs are explicitly operator-only and never constitute formal registration.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import sys
import time
import traceback
import uuid


SOURCE_ROOT = Path(os.environ['LNN_SOURCE_ROOT'])
OPERATOR_ROOT = Path(os.environ['LNN_OPERATOR_ROOT'])
CONTROL = Path("control/s3_20261110")
WORK = Path("runs/s3_20261110")
DRAFT = Path("configs/s3_execution_draft_20261111.json")
REGISTRY = CONTROL / "registry.json"
ENVIRONMENT = CONTROL / "public/training_environment.json"
MANIFEST = CONTROL / "execution_manifest.json"
PACKAGES = ("torch", "numpy", "mujoco", "gymnasium", "scipy", "ncps")
PUBLIC_TRAIN_FILES = (
    DRAFT, Path("configs/stage3_20261110.json"),
    Path("configs/s3_prospective_amendment_20261111.json"), REGISTRY, ENVIRONMENT,
    *(Path("scripts") / f"{module}.py" for module in (
        "nc_s3_train", "nc_s3_models", "nc_robots", "nc_s2b", "nc_s2b_data",
        "nc_s2b_models", "nc_stage2_models", "nc_stage2_classical",
    )),
)
FLAGS = {
    "operator_authorized": True,
    "formal_training_authorized": False,
    "formal_checkpoint_registration": False,
    "formal_test_authorized": False,
    "heldout_seed_material_accessed": False,
    "gpu_enabled": False,
    "automatic_submission_enabled": False,
}
MIN_AVAILABLE_MEMORY_MIB = 8192


def now():
    return datetime.now(timezone.utc).isoformat()


def hash_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def new_json(path, payload):
    with path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def fixed_roots(source, root):
    for requested, intended in ((source, SOURCE_ROOT), (root, OPERATOR_ROOT)):
        if requested.absolute() != intended.absolute() or requested.resolve() != intended.absolute():
            raise ValueError(f"Unexpected or aliased root: {requested}")
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("The operator workspace must be distinct from the formal workspace")
    return source.resolve(), root.resolve()


def read_exact_public(source, relative):
    target = source / relative
    if target.resolve(strict=True) != target or not target.is_file():
        raise ValueError(f"Aliased or unavailable public input: {relative}")
    return target.read_bytes()


def runtime_identity():
    actual = Path(sys._base_executable).resolve()
    return {
        "python_version": platform.python_version(), "platform": sys.platform,
        "machine": platform.machine(), "python_base_executable": str(actual),
        "python_base_sha256": sha(actual),
        "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
        "package_record_sha256": {
            p: hash_bytes(importlib.metadata.distribution(p).read_text("RECORD").encode("utf-8"))
            for p in PACKAGES
        },
    }


def verify_public_training(source, expected):
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("Expected lower-case SHA-256 public execution anchor")
    manifest_bytes = read_exact_public(source, MANIFEST)
    if hash_bytes(manifest_bytes) != expected:
        raise RuntimeError("Public execution manifest differs from explicit anchor")
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "nc_s3_execution_manifest":
        raise RuntimeError("Unexpected public execution manifest type")
    blobs = {}
    for relative in PUBLIC_TRAIN_FILES:
        body = read_exact_public(source, relative)
        if hash_bytes(body) != manifest["files"].get(relative.as_posix()):
            raise RuntimeError(f"Public training source drift: {relative}")
        blobs[relative] = body
    cfg, registry, environment = (json.loads(blobs[p]) for p in (DRAFT, REGISTRY, ENVIRONMENT))
    jobs = registry["training_jobs"]
    if (jobs != manifest["training_jobs"] or len(jobs) != 728 or
            len({job["job_id"] for job in jobs}) != 728 or cfg["optimizer_steps"] != 640 or
            cfg["device"] != "cpu" or cfg["threads"] != 1):
        raise RuntimeError("Public training jobs or numerical budget differ")
    if runtime_identity() != environment["scientific_runtime"]:
        raise RuntimeError("Scientific runtime drift; no operator training")
    return manifest_bytes, blobs, cfg, registry, environment


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                *[(name, ctypes.c_ulonglong) for name in (
                    "total", "available", "total_page", "available_page", "total_virtual",
                    "available_virtual", "available_extended",
                )]]


def resource_check(root, lower_priority=False):
    memory = _MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Cannot verify host memory")
    available = memory.available // (1024 ** 2)
    system_root = Path(os.environ.get("SystemDrive", "C:") + "/")
    system_free = shutil.disk_usage(system_root).free // (1024 ** 2)
    work_free = shutil.disk_usage(root.anchor).free // (1024 ** 2)
    if available <= MIN_AVAILABLE_MEMORY_MIB or system_free < 256 or work_free < 1024:
        raise RuntimeError(f"Resource admission failed: RAM={available} MiB, "
                           f"system free={system_free} MiB, work free={work_free} MiB")
    if lower_priority:
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if not kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000):
            raise OSError("Could not set below-normal process priority")
    return {"host_memory_available_mib": available, "system_volume_free_mib": system_free,
            "operator_volume_free_mib": work_free, "below_normal_priority_set": lower_priority}


def snapshot(work, manifest, blobs):
    mirror = work / "public_training_snapshot"
    mirror.mkdir(exist_ok=False)
    for relative, payload in {MANIFEST: manifest, **blobs}.items():
        dst = mirror / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as out:
            out.write(payload)
        if sha(dst) != hash_bytes(payload):
            raise RuntimeError(f"Public training snapshot write mismatch: {relative}")
    return mirror


class Journal:
    def __init__(self, work, state):
        self.db = sqlite3.connect(work / "training_progress.sqlite3", timeout=10)
        self.state = state
        if self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
            self.db.close()
            raise RuntimeError("WAL unavailable")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, payload_json TEXT NOT NULL)")
        self.db.commit()

    def emit(self, phase=None, **patch):
        if phase is not None:
            self.state["phase"] = phase
        self.state.update(patch, updated_at=now())
        with self.db:
            self.db.execute("INSERT INTO events(created_at,payload_json) VALUES (?,?)",
                            (self.state["updated_at"], json.dumps(self.state, allow_nan=False, ensure_ascii=False)))


def run_training(base, work, cfg, registry, journal, anchor, nonce):
    """Operator persistence layer over anchored source numerical primitives."""
    np, torch = base.np, base.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint_root = work / "operator_checkpoints"
    checkpoint_root.mkdir(exist_ok=False)
    artifacts, datasets, timings = [], {}, []
    for task in cfg["tasks"]:
        journal.emit("train_data", current_task=task)
        tc = base.config_for_task(cfg, task)
        seed = registry["design_lanes"][task]["training_data_seed"]
        eq = base.check_zero_equivalence(task, tc, seed + 1000)
        if not eq["passed"]:
            raise RuntimeError("KF zero-equivalence failed for " + task)
        x, k, y, receipt = base.build_data(task, {**tc, "training_data_seed": seed})
        norm = base.normalization(x, k, y, base.metadata(task), tc)
        counts = base.active_parameter_counts(task, tc, norm)
        p = counts["learned_static"]
        if any(abs(n - p) / p > .05 for n in counts.values()):
            raise RuntimeError("Capacity audit exceeds 5% of matched-static in " + task)
        data = work / f"operator_train_{task}.npz"
        with data.open("xb") as stream:
            np.savez_compressed(stream, raw=x, kf=k, target=y, **norm)
        data_sha = sha(data)
        new_json(work / f"operator_train_{task}_receipt.json",
                 {**receipt, **FLAGS, "kind": "nc_operator_training_data_receipt",
                  "dataset_sha256": data_sha, "zero_equivalence": eq,
                  "active_trainable_parameters": counts})
        datasets[task] = ((torch.from_numpy(x), torch.from_numpy(k), torch.from_numpy(y)),
                          norm, data_sha, receipt["training_only_kf_command_rms"])
        journal.state["data_tasks_completed"] += 1
        journal.emit()
        print(f"Training data verified: {task}", flush=True)
    jobs = registry["training_jobs"]
    for job in jobs:
        start = last = time.perf_counter()
        task, name, seed = (job[k] for k in ("task", "model", "optimizer_seed"))
        tc = base.config_for_task(cfg, task)
        data, norm, data_sha, rms = datasets[task]
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = base.make_model(name, task, tc, norm)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        rng = np.random.default_rng(seed + 1500000)
        journal.emit("training", current_task=task, current_job=job["job_id"], current_job_steps=0)
        for step in range(1, cfg["optimizer_steps"] + 1):
            loss = base.optimizer_step(model, optimizer, data, rng, tc)
            journal.state["optimizer_steps"] += 1
            if time.perf_counter() - last >= 10:
                journal.emit(current_job_steps=step, train_loss=loss)
                last = time.perf_counter()
        tape = None
        if name == "state_age" and seed in registry["design_lanes"][task]["efficacy_optimizer_seeds"]:
            frozen = base.frozen_tau_prescription(model, data[0], data[1], horizon=cfg["validation_ticks"],
                                                  permutation_seed=seed + 1800000, startup=cfg["warmup_ticks"])
            tape = {key: torch.as_tensor(frozen[key]).detach().cpu() for key in ("median_tau", "permuted_tau_tape")}
        checkpoint = {
            **FLAGS, "schema_version": 1, "kind": "nc_operator_only_checkpoint",
            "operator_run_nonce": nonce, "source_execution_manifest_sha256": anchor,
            "job_id": job["job_id"], "task": task, "model": name, "optimizer_seed": seed,
            "step": cfg["optimizer_steps"], "state_dict": model.state_dict(),
            "training_dataset_sha256": data_sha, "norm": {k: np.asarray(v).tolist() for k, v in norm.items()},
            "training_only_kf_command_rms": rms, "tau_prescription": tape,
        }
        path = checkpoint_root / f"{job['job_id']}.operator.pt"
        digest = base.save_checkpoint(path, checkpoint)
        artifacts.append({"job_id": job["job_id"], "file": path.relative_to(work).as_posix(), "sha256": digest})
        timings.append(time.perf_counter() - start)
        journal.state["jobs_completed"] += 1
        remaining = len(jobs) - journal.state["jobs_completed"]
        sec = remaining * float(np.median(timings))
        journal.emit(current_job_steps=cfg["optimizer_steps"], eta_remaining_seconds_range=[sec * .65, sec * 1.75],
                     eta_basis="actual completed operator training wall times; training only")
        print(f"Completed {journal.state['jobs_completed']}/{len(jobs)}: {job['job_id']}", flush=True)
    new_json(work / "operator_training_checkpoints.json",
             {**FLAGS, "schema_version": 1, "kind": "nc_operator_only_checkpoint_inventory",
              "run_nonce": nonce, "source_execution_manifest_sha256": anchor, "checkpoints": artifacts})
    new_json(work / "operator_training_summary.json",
             {**FLAGS, "schema_version": 1, "kind": "nc_operator_only_train_completion",
              "status": "completed", "run_nonce": nonce, "completed_at_utc": now(),
              "source_execution_manifest_sha256": anchor, "completed_training_jobs": len(artifacts),
              "optimizer_steps": journal.state["optimizer_steps"],
              "operator_checkpoint_inventory_sha256": sha(work / "operator_training_checkpoints.json")})
    journal.emit("train_complete", status="completed", current_job=None, eta_remaining_seconds_range=[0., 0.])


def launch(source, root, expected):
    os.environ.update({key: "1" for key in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    nonce = str(uuid.uuid4())
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", NC_RUN_NONCE=nonce)
    sys.dont_write_bytecode = True
    work = root / WORK
    # One attempt per named workspace; no destructive cleanup or silent retry.
    work.mkdir(parents=True, exist_ok=False)
    with (work / "operator_worker.log").open("x", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            journal = None
            try:
                shared = {**FLAGS, "schema_version": 1, "pid": os.getpid(), "run_nonce": nonce,
                          "source_execution_manifest_sha256": expected}
                new_json(work / "operator_train_claim.json",
                         {**shared, "kind": "nc_s3_operator_only_train_claim", "claimed_at_utc": now()})
                journal = Journal(work, {**shared, "status": "running", "started_at": now(),
                    "jobs_completed": 0, "jobs_expected": 728, "optimizer_steps": 0,
                    "total_optimizer_steps": 728 * 640, "current_job": None, "current_job_steps": 0,
                    "data_tasks_completed": 0, "data_tasks_expected": 2, "device": "cpu", "threads": 1})
                journal.emit("operator_preflight")
                resources = resource_check(root, lower_priority=True)
                manifest, blobs, cfg, registry, env = verify_public_training(source, expected)
                mirror = snapshot(work, manifest, blobs)
                sys.path.insert(0, str(mirror / "scripts"))
                import nc_s3_train as base
                if (Path(base.__file__).resolve() != mirror / "scripts/nc_s3_train.py" or
                        base.current_runtime() != env["scientific_runtime"] or base.build_registry(cfg) != registry):
                    raise RuntimeError("Mirrored training identity or registry mismatch")
                new_json(work / "operator_training_provenance.json",
                         {**shared, **resources, "kind": "nc_operator_only_public_training_provenance",
                          "launcher_sha256": sha(Path(__file__).resolve()), "verified_at_utc": now(),
                          "scope": "operator-authorized independent of official review; no formal results",
                          "public_training_snapshot": str(mirror), "scientific_runtime": base.current_runtime(),
                          "public_files_sha256": {p.as_posix(): hash_bytes(b) for p, b in blobs.items()}})
                print("Operator-only public snapshot and runtime verified; beginning CPU training.", flush=True)
                run_training(base, work, cfg, registry, journal, expected, nonce)
            except BaseException as error:
                traceback.print_exc()
                if journal is not None:
                    journal.emit(status="needs_attention", error=f"{type(error).__name__}: {error}")
                return 1
            finally:
                if journal is not None:
                    journal.db.close()
    return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", required=True, type=Path)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--expected-public-execution-sha256", required=True)
    cli.add_argument("--operator-authorized", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--start", action="store_true")
    args = cli.parse_args()
    source, root = fixed_roots(args.source_root, args.root)
    expected = args.expected_public_execution_sha256.lower()
    if args.verify_only:
        _, blobs, cfg, registry, _ = verify_public_training(source, expected)
        print(json.dumps({**FLAGS, "status": "public_training_verified_only", "training_started": False,
                          "jobs": len(registry["training_jobs"]), "optimizer_steps_per_job": cfg["optimizer_steps"],
                          "public_files": len(blobs), **resource_check(root)}, ensure_ascii=False))
        return 0
    if not args.operator_authorized:
        cli.error("--start requires explicit --operator-authorized")
    return launch(source, root, expected)


if __name__ == "__main__":
    raise SystemExit(main())
