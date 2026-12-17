# Temporal memory validation

Source workflows for studying how observation timing, recurrent retention and innovation correction affect closed-loop control. The studies use simulated plants and paired disturbances. The code is organized around the following experiments.

| Directory | Study |
| --- | --- |
| `prediction` | Predicting the tracking and control consequences of a single memory write |
| `policy` | Repeated online write gating in the double integrator |
| `balance` | Balanced comparisons and sensitivity analysis |
| `transfer` | Reacher transfer and paired evaluation |
| `tau` | Within-checkpoint time-constant interventions |
| `gate` | Causal Reacher gate diagnostics |
| `cart` | Cart-pole observer training and closed-loop comparison |
| `legacy`, `operator_interfaces` | Supporting observer, simulator and training interfaces |

## Environment

Use a 64-bit Python environment with NumPy, SciPy and PyTorch. Reacher and cart-pole workflows also use MuJoCo. Install the common dependencies with

```bash
python -m pip install -r experiments/temporal_memory_validation/requirements.txt
```

The source snapshots include Windows-specific process management in some workflows. Run those workflows on Windows. Set thread limits before starting long runs if needed.

## Running the studies

Run commands from the repository root. Start with the prediction study, then run the policy and balanced analyses. Each script writes progress and study artifacts alongside its source. Inspect the scripts and their input checks before starting a long run.

```bash
python -B experiments/temporal_memory_validation/prediction/run.py
python -B experiments/temporal_memory_validation/policy/run.py
python -B experiments/temporal_memory_validation/balance/run.py
python -B experiments/temporal_memory_validation/transfer/validate.py
python -B experiments/temporal_memory_validation/tau/run.py
python -B experiments/temporal_memory_validation/tau/analyse.py
```

The workflows use frozen observer checkpoints and earlier study artifacts. Place these in the locations specified by each script, or configure the environment variables below to point to the corresponding local source trees. Retain the original folder structure and record the hashes of inputs before running. Source paths in this distribution are configurable and may differ from the original execution environment.

| Variable | Local input |
| --- | --- |
| `LNN_WORKSPACE` | Parent of the `legacy` source directories, with the expected subdirectory names |
| `LNN_OPERATOR_RUN` | Operator training run containing the frozen checkpoints and public training snapshot |
| `LNN_OPERATOR_TOOLS` | Operator verification tools directory |
| `LNN_OPERATOR_ROOT` | Operator project root |
| `LNN_SOURCE_ROOT` | Original source project root |
| `LNN_PREVIOUS_EVALUATION` | Earlier evaluation outputs directory |
| `LNN_CART_SOURCE` | Cart-pole source directory |

For example, in PowerShell set `$env:LNN_WORKSPACE = (Resolve-Path experiments/temporal_memory_validation/legacy).Path`. Set the other variables to your local paths as required by the selected workflow. The cart launcher waits for a `READY` file containing the SHA-256 of `cart/study.py` in its working directory. Review the study settings and dependencies before arming it.

The original studies use separate development and confirmation scenarios. Preserve those splits, frozen inputs and analysis settings when interpreting results. Generated checkpoints, raw trajectories and manuscript artwork are kept outside this source package. The historical protected S3 holdout is a separate evaluation from post-development simulation studies.

## Reading the outputs

Progress files record the current stage and counts. Study summaries report paired comparisons for tracking and control cost. Control cost is based on the time integral of squared control input, with units determined by the plant and control convention. Effective observation memory is measured by perturbing a past observation and replaying the estimator with the same action history.
