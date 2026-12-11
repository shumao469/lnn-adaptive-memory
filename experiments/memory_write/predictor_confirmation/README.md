# Scene-grouped memory-write predictor

This package trains and evaluates a causal predictor for the effect of retaining one neural observation update. It reuses the public double-integrator paired-rollout implementation and the frozen observer bundle already provided in this repository.

## Workflow

From the repository root, install the project dependencies with `python -m pip install -r requirements.txt`.

Run the small wiring check:

```bash
python experiments/memory_write/predictor_confirmation/develop.py --smoke
python experiments/memory_write/predictor_confirmation/expanded_development.py --smoke
```

For the full scene-grouped workflow, start with predictor fitting and its held-out development split, then run the expanded development check:

```bash
python experiments/memory_write/predictor_confirmation/develop.py
python experiments/memory_write/predictor_confirmation/expanded_development.py
```

The separate fresh-scene confirmation script proceeds only when the expanded development summary satisfies the frozen release rule:

```bash
python experiments/memory_write/predictor_confirmation/conditional_confirmation.py
```

The confirmation script uses a new scene bank and a frozen predictor. It exits without running confirmation when the expanded gate is not met. It does not access the protected S3 holdout.

## Design

The predictor uses causal packet age, standardized innovations, innovation-history summaries and recent action information. Training, validation and evaluation are partitioned by scene identifier. Paired retain–skip rollouts label the change in tracking error and control cost after a selected neural write. The fixed observer, controller and paired disturbance generation are provided by `experiments/memory_write/double_integrator/`.

Generated checkpoints, protocols, progress files and rollout rows are written beneath this directory and are ignored by Git. The repository contains source code and the already released shared observer bundle; it does not include newly generated private run outputs.
