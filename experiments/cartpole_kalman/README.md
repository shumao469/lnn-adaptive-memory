# Cart-pole neural observer and Kalman comparisons

This package contains the offline neural-gain fitting workflow and paired simulated cart-pole validation against adaptive-innovation and Huber-robust Kalman observers. The MuJoCo task interface and delayed-filter implementation are included beside the experiment scripts so the package does not depend on machine-specific source paths.

## Environment

Use Python 3.10 or later with PyTorch, NumPy, SciPy, Gymnasium and MuJoCo:

```bash
python -m pip install numpy scipy torch "gymnasium[mujoco]" mujoco
```

The simulation generates training and evaluation scenarios from fixed seed lists in the scripts. No external trajectory data are required.

## Run order

From the repository root, fit the neural residuals:

```bash
python experiments/cartpole_kalman/cartpole_neural_train.py
```

This creates the fixed-gain and adaptive-gain development checkpoints and their training summary in this directory. Freeze the paired evaluation manifest against those checkpoint hashes:

```bash
python experiments/cartpole_kalman/freeze_cartpole_kalman_validation.py
```

Run the two-scene smoke evaluation or the full 64-scene paired evaluation:

```bash
python experiments/cartpole_kalman/cartpole_kalman_validation.py --smoke
python experiments/cartpole_kalman/cartpole_kalman_validation.py
```

Summarize the completed full evaluation:

```bash
python experiments/cartpole_kalman/summarize_cartpole_kalman.py
```

The full evaluation crosses process or measurement noise, three observation delays and two actuator response settings, and compares each observer on paired random tapes. The report script preserves the scene as the independent comparison unit. `cartpole_neural_feedback.py` provides the additional feedback diagnostic path. The interface check is available as `python -m unittest experiments.cartpole_kalman.test_cartpole_neural_interface`.

Generated checkpoints, rollouts, protocols, summaries and progress files remain local and are ignored by Git. This package describes simulated experiments and does not represent physical-robot testing.
