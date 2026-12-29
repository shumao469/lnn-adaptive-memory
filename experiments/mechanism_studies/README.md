# Mechanism studies

This package contains the historical double-integrator training, paired feedback,
memory-kernel, timing and public-flight replay workflows. Directory names retain
the original study identifiers so that relative paths and source fingerprints
remain interpretable. The repository root also contains a small CPU demo and
separate Reacher, cart-pole and memory-write workflows.

## Environment

Use Python 3.10 or later in a virtual environment. Install the package set from
the repository root:

```bash
python -m pip install -r experiments/mechanism_studies/requirements.txt
python -B -m unittest -v test_linear test_memory test_factorial_model
```

The linear mechanism studies use CPU NumPy, SciPy and PyTorch. MuJoCo,
Gymnasium and ncps are for the broader robotics workflows. For CUDA, install
the PyTorch build appropriate for your system before installing requirements.
The historical linear drivers set CPU thread limits for reproducibility.
For the exact package versions recorded by a run, inspect its protocol and
receipts. Numerical differences may occur across platforms and library builds.

## Quick checks

Run from the repository root:

```bash
python -B demo.py --steps 3 --scenes 2
python -B experiments/mechanism_studies/nc_adaptive_memory_20261116/run_factorial.py --verify-only
python -B experiments/mechanism_studies/nc_dual_memory_20261123/run.py --verify-only
```

These checks exercise the simulator and model interfaces. The full studies
perform training and many paired rollouts and can take substantially longer.
Run them in order in a fresh clone or a separate worktree. Drivers protect
existing output directories or protocols from accidental overwrite. Keep an
existing run intact and use a fresh worktree for another run.

## Linear mechanism workflow

From the repository root, run each command after the preceding one succeeds.

```bash
python -B experiments/mechanism_studies/nc_adaptive_memory_20261116/run_factorial.py
python -B experiments/mechanism_studies/nc_dual_memory_20261123/run.py
python -B experiments/mechanism_studies/nc_nme_mechanism_20261124/run.py
python -B experiments/mechanism_studies/nc_nme_mechanism_20261124/audit_analysis.py
python -B experiments/mechanism_studies/nc_nme_mechanism_20261124/summarize_trace.py
python -B experiments/mechanism_studies/nc_nme_kernel_expanded_20261124/run.py
python -B experiments/mechanism_studies/nc_nme_kernel_expanded_20261124/contrasts.py
python -B experiments/mechanism_studies/nc_nme_matching_audit_20261124/run.py
python -B experiments/mechanism_studies/nc_nme_timing_20261124/run.py
```

The factorial driver trains the fixed/dynamic time-constant and fixed/adaptive
gain combinations. The dual-memory driver trains the single- and dual-scale
models. The mechanism driver loads both checkpoint families and records paired
feedback and fixed-history traces. The expanded kernel driver uses those traces
to estimate sensitivities by perturbing individual observations. The matching
and timing audits examine the first innovation and timestamp handling,
respectively. Read the corresponding summary, protocol and progress JSON files
under each study's `runs`, `results` or `outputs` directory. The scripts
record source and checkpoint fingerprints in their receipts.

The fixed pilot protocol in `nc_adaptive_memory_20261116/pinned_protocols`
is an input to the factorial preflight. Running the original pilot driver is
optional for this chain. Its Reacher branch uses the separate frozen operator
snapshot described below. The copied historical Reacher sweep scripts likewise
require the corresponding operator inputs.

## Public flight replay

```bash
python -B experiments/mechanism_studies/download_nanobench.py
python -B experiments/mechanism_studies/nc_flight_replay_20261123/run_replay.py
python -B experiments/mechanism_studies/nc_nme_20261124_flight/run.py
```

The downloader retrieves the selected NanoBench files from a pinned Git commit
and verifies their Git blob hashes. Allow roughly 48 MB for downloaded source
files and additional space for outputs. The upstream license and README are
downloaded with the data. The replay uses recorded motion with synthetic sensor
corruptions and timing. Its unit of independent comparison is the flight.
The filters run offline, and the flight data do not constitute a physical
closed-loop trial of the learned observer.

## Robotics and historical operator inputs

See [memory-write workflows](../memory_write/README.md),
[cart-pole comparison](../cartpole_kalman/README.md) and
[temporal memory validation](../temporal_memory_validation/README.md) for
robotics training and analysis. Restore released archives where instructed.
Some historical Reacher drivers require the original operator training snapshot
and matching package versions. Set `LNN_OPERATOR_RUN` to its local directory
before using those drivers. The directory must contain
`public_training_snapshot` and have the expected parent validation plan.
The drivers check the pinned manifests and checkpoint hashes before use.
Other environment variables for historical source trees are documented in the
temporal validation guide.

Generated trajectories, checkpoints and private operator material are kept
outside the source tree or ignored by Git. The post-development simulations
and offline flight replay have their own protocols and do not constitute the
protected formal S3 holdout evaluation.
