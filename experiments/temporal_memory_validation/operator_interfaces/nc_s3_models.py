"""Formal-candidate model arms under the common bounded delayed-KF residual shell.

The primary arms are the unchanged qualified S2b models. External recurrent
cores use the same causal packet/action inputs and KF estimate, and predict the
same capped physical residual. Apply shared warm-up/stale fallback and actuator
limits in nc_s2b_data.evaluate_pair, not in individual model factories.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from nc_robots import metadata
from nc_s2b_models import ADAPTIVE, STATIC, ResidualObserver
from nc_stage2_models import RobotObserver, cols, elapsed_command


MECHANISM_MODELS = (
    "fixed_scalar", "learned_static", "state_only", "age_only", "state_age", "state_age_history",
)
EXTERNAL_MODELS = ("lstm_dt", "gru_d", "ode_rnn", "ltc", "cfc")
MODEL_NAMES = MECHANISM_MODELS + EXTERNAL_MODELS


def _check_stats(stats, info):
    for key, width in (
        ("x_scale", info["input_dim"]), ("k_mean", info["output_dim"]),
        ("k_scale", info["output_dim"]), ("residual_rms", info["output_dim"]),
        ("residual_cap", info["output_dim"]),
    ):
        value = torch.as_tensor(stats[key])
        if value.shape != (width,) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Malformed training-only normalization: {key}")
        if key != "k_mean" and not bool((value > 0).all()):
            raise ValueError(f"Training-only normalization must be positive: {key}")


class _BoundedResidual(nn.Module):
    def __init__(self, name, info, cfg, stats):
        super().__init__()
        self.name, self.info = name, info
        self.size = cfg["hidden_size"]
        self.tau_min, self.tau_max = cfg["tau_min_seconds"], cfg["tau_max_seconds"]
        self.tau_initial = cfg["tau_initial_seconds"]
        self.history_ticks = int(cfg.get("action_history_max_ticks", 32))
        for key in ("x_scale", "k_mean", "k_scale", "residual_rms", "residual_cap"):
            self.register_buffer(key, torch.as_tensor(stats[key], dtype=torch.float32))
        f, h, d = info["input_dim"], self.size, info["output_dim"]
        if name in EXTERNAL_MODELS:
            # RobotObserver consumes raw dt/age/flags at their usual coordinates;
            # appending normalized KF state leaves all packet metadata intact.
            core_info = {**info, "input_dim": f + d}
            core_scale = torch.cat((self.x_scale, torch.ones(d, dtype=torch.float32)))
            self.core = RobotObserver(name, core_info, {**cfg, "action_history_max_ticks": self.history_ticks},
                                      core_scale, torch.ones(d, dtype=torch.float32))
            nn.init.zeros_(self.core.output.weight)
            nn.init.zeros_(self.core.output.bias)
        else:
            self.drive = nn.Sequential(nn.Linear(f + d + h, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
            self.readout = nn.Linear(h, d)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
            if name != "fixed_scalar":
                p = (self.tau_initial - self.tau_min) / (self.tau_max - self.tau_min)
                self.rate = nn.Parameter(torch.full((h,), math.log(p / (1 - p))))
                self.rate_head = nn.Linear(2 if name == "state_age_history" else 1, h, bias=False)
                nn.init.zeros_(self.rate_head.weight)
            if name == "state_age_history":
                # Per-channel causal integration of actually applied previous
                # commands over the available age interval, not true dynamics.
                self.transport = nn.Parameter(torch.zeros(info["obs_dim"], info["action_dim"]))

    def initial(self, batch):
        if self.name in EXTERNAL_MODELS:
            return self.core.initial(batch)
        h = self.x_scale.new_zeros((batch, self.size))
        history = None
        if self.name == "state_age_history":
            history = self.x_scale.new_zeros((batch, self.history_ticks, self.info["action_dim"]))
        return h, history

    def step(self, raw, kf, carry):
        kn = (kf - self.k_mean) / self.k_scale
        if self.name in EXTERNAL_MODELS:
            output, carry, _ = self.core.step(torch.cat((raw, kn), dim=-1), carry)
            return torch.tanh(output) * self.residual_cap, carry, None

        h, history = carry
        dt = raw[:, self.info["dt_index"]:self.info["dt_index"] + 1]
        xn = raw / self.x_scale
        ages = raw[:, cols(self.info, "age")]
        present = raw[:, cols(self.info, "present")]
        if history is not None:
            past = raw[:, cols(self.info, "command")].unsqueeze(1)
            history = torch.cat((past, history[:, :-1]), dim=1)
            integral = elapsed_command(history, ages, dt, present)
            correction = torch.einsum("bca,ca->bc", integral, self.transport) * present
            pos = cols(self.info, "position")
            xn = torch.cat((xn[:, :pos.start], xn[:, pos] + correction, xn[:, pos.stop:]), dim=-1)

        if self.name == "fixed_scalar":
            tau = torch.full_like(h, self.tau_initial)
        else:
            state_context = torch.tanh((kn.square().mean(-1, keepdim=True) + 1e-8).sqrt())
            age_mean = (ages * present).sum(-1, keepdim=True) / present.sum(-1, keepdim=True).clamp_min(1.)
            age_context = torch.tanh(age_mean / .20)
            if self.name == "state_only":
                context = state_context
            elif self.name == "age_only":
                context = age_context
            else:
                context = torch.cat((state_context, age_context), dim=-1)
            rate = self.rate.unsqueeze(0).expand_as(h) + self.rate_head(context)
            tau = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(rate)
        decay = torch.exp(-dt / tau)
        drive = self.drive(torch.cat((xn, kn, h), dim=-1))
        h = decay * h + (1 - decay) * drive
        return torch.tanh(self.readout(h)) * self.residual_cap, (h, history), tau

    def forward(self, raw, kf):
        carry = self.initial(raw.shape[0])
        outputs = []
        for tick in range(raw.shape[1]):
            prediction, carry, _ = self.step(raw[:, tick], kf[:, tick], carry)
            outputs.append(prediction)
        return torch.stack(outputs, dim=1)


def make_model(name, task, cfg, norm):
    """Build one registered arm, without loading any historical checkpoint."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown S3 arm: {name}")
    info = metadata(task)
    _check_stats(norm, info)
    if (type(cfg["hidden_size"]) is not int or cfg["hidden_size"] < 1 or
            not 0 < cfg["tau_min_seconds"] < cfg["tau_initial_seconds"] < cfg["tau_max_seconds"] or
            not math.isfinite(cfg["tau_max_seconds"])):
        raise ValueError("Invalid hidden width or positive ordered tau bounds")
    if name in ("learned_static", "state_age"):
        return ResidualObserver(STATIC if name == "learned_static" else ADAPTIVE, info, cfg, norm)
    if name == "state_age_history" and int(cfg.get("action_history_max_ticks", 32)) < 1:
        raise ValueError("The action-history control needs a positive history length")
    # Optional prospective capacity matching of external core widths. The six
    # mechanism arms always preserve the common S2b width.
    if name in EXTERNAL_MODELS:
        width = cfg.get("external_hidden_sizes", {}).get(name, cfg["hidden_size"])
        if type(width) is not int or width < 1:
            raise ValueError(f"Invalid external hidden width: {name}")
        cfg = {**cfg, "hidden_size": width}
    return _BoundedResidual(name, info, cfg, norm)


def active_parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def active_parameter_counts(task, cfg, norm):
    """Report actual trainable parameters and require ≤5% primary mismatch."""
    with torch.random.fork_rng(devices=[]):
        counts = {name: active_parameter_count(make_model(name, task, cfg, norm))
                  for name in MODEL_NAMES}
    baseline, candidate = counts["learned_static"], counts["state_age"]
    if abs(candidate - baseline) / baseline > .05:
        raise ValueError(f"Primary S3 trainable capacity differs by >5%: {baseline}, {candidate}")
    return counts


def _adaptive_step_at_tau(model, raw, kf, h, tau):
    """Intervention path: replace only the decay rate; drive remains intact."""
    elapsed = raw[:, model.info["dt_index"]:model.info["dt_index"] + 1]
    xn = raw / model.x_scale
    kn = (kf - model.k_mean) / model.k_scale
    decay = torch.exp(-elapsed / tau)
    drive = model.drive(torch.cat([xn, kn, h], dim=-1))
    h = decay * h + (1 - decay) * drive
    return torch.tanh(model.readout(h)) * model.residual_cap, h


def factory(model, mode="normal", frozen_tau=None):
    """Adapt a model to the S2b rollout interface.

    A clamp takes a training-only per-unit median vector [H]. A permutation
    takes a pre-permuted training-only tape [T,H] fixed before evaluation, never
    a trajectory's live or future test taus. Each episode restarts the tape.
    The normal path calls the original S2b model.step unchanged.
    """
    if mode not in ("normal", "identity_sham", "median_tau_clamp", "tau_permute"):
        raise ValueError(f"Unknown S3 intervention: {mode}")
    if mode != "normal" and getattr(model, "arm", None) != ADAPTIVE:
        raise ValueError("Only the primary state+age arm supports tau interventions")
    if mode in ("median_tau_clamp", "tau_permute"):
        if frozen_tau is None:
            raise ValueError("Intervention requires a frozen training-only tau payload")
        tau = torch.as_tensor(frozen_tau, device=model.x_scale.device,
                              dtype=model.x_scale.dtype).detach().clone()
        expected_rank = 1 if mode == "median_tau_clamp" else 2
        if (tau.ndim != expected_rank or tau.shape[-1] != model.size or tau.numel() == 0 or
                not bool(torch.isfinite(tau).all()) or
                not bool(((tau >= model.tau_min) & (tau <= model.tau_max)).all())):
            raise ValueError("Invalid frozen training-only tau payload")
    else:
        if frozen_tau is not None:
            raise ValueError("Unexpected frozen tau payload")
        tau = None
    model.eval()

    def begin(info):
        if info["task"] != model.info["task"]:
            raise ValueError("Wrong task for S3 model rollout")
        carry = model.initial(1)
        tick = 0

        def predict(raw, kf):
            nonlocal carry, tick
            with torch.inference_mode():
                ref = model.x_scale
                x = torch.as_tensor(raw, device=ref.device, dtype=ref.dtype).reshape(1, -1)
                k = torch.as_tensor(kf, device=ref.device, dtype=ref.dtype).reshape(1, -1)
                if mode == "normal":
                    y, carry, _ = model.step(x, k, carry)
                else:
                    if mode == "identity_sham":
                        _, _, chosen = model.step(x, k, carry)
                    elif mode == "median_tau_clamp":
                        chosen = tau
                    else:
                        if tick >= len(tau):
                            raise ValueError("Frozen tau-permutation tape exhausted")
                        chosen = tau[tick]
                    y, carry = _adaptive_step_at_tau(model, x, k, carry, chosen)
                tick += 1
                return y[0].detach().cpu().numpy().astype(np.float64)

        return predict

    return begin


def frozen_tau_prescription(model, raw_train, kf_train, *, horizon, permutation_seed, startup=24):
    """Prepare median and a seeded subset of a train-only per-tick tau permutation."""
    if getattr(model, "arm", None) != ADAPTIVE:
        raise ValueError("Tau prescriptions are only defined for the state+age arm")
    if not 0 <= startup < raw_train.shape[1] or horizon < 1 or raw_train.shape[:2] != kf_train.shape[:2]:
        raise ValueError("Invalid training input or tau prescription length")
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            ref = model.x_scale
            x = torch.as_tensor(raw_train, device=ref.device, dtype=ref.dtype)
            k = torch.as_tensor(kf_train, device=ref.device, dtype=ref.dtype)
            h = model.initial(x.shape[0])
            taus = []
            for tick in range(x.shape[1]):
                _, h, tau = model.step(x[:, tick], k[:, tick], h)
                if tick >= startup:
                    taus.append(tau.detach().cpu())
            training_tape = torch.cat(taus, dim=0)
            if horizon > len(training_tape) or not bool(torch.isfinite(training_tape).all()):
                raise ValueError("Training-only tau tape is too short or nonfinite")
            rng = np.random.default_rng(permutation_seed)
            order = rng.permutation(len(training_tape))[:horizon]
            return {
                "median_tau": training_tape.median(dim=0).values.numpy().copy(),
                "permuted_tau_tape": training_tape[order].numpy().copy(),
                "permutation_seed": int(permutation_seed),
                "training_tau_rows": len(training_tape),
                "startup_ticks_excluded": int(startup),
            }
    finally:
        model.train(was_training)
