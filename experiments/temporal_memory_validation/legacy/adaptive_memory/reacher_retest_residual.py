"""Fixed-rate, fixed-innovation-gain residual for two-joint Reacher."""

import math

import numpy as np
import torch
from torch import nn

from factorial_model import _Digest, _logit_between


class FixedGainResidual(nn.Module):
    """Reacher dimensional extension of the fixed-tau, fixed-gain factorial arm."""

    def __init__(self, cfg, arrays):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.rate = nn.Parameter(torch.full((h,), _logit_between(
            cfg.tau_initial_seconds, cfg.tau_min_seconds, cfg.tau_max_seconds)))
        self.gain = nn.Parameter(torch.full((h,), _logit_between(
            cfg.gain_initial, cfg.gain_min, cfg.gain_max)))
        self.drive = nn.Sequential(nn.Linear(h + 4 + 2 + 5, h), nn.Tanh(),
                                   nn.Linear(h, h), nn.Tanh())
        self.innovation_direction = nn.Linear(2, h, bias=False)
        self.readout = nn.Linear(h, 4)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        for k, v in arrays.items():
            self.register_buffer(k, torch.from_numpy(v).clone())

    def initial(self, n):
        h = self.rate.new_zeros(n, self.cfg.hidden_size)
        kf, hist, flags = (h.new_zeros(n, d) for d in (4, 5, 2))
        hist[:, :2] = 1.
        return h, kf, hist, flags

    def step(self, raw, kf, event, carry):
        cfg = self.cfg
        h, previous_kf, hist, flags = carry
        elapsed = raw[:, 8:9] * flags[:, :1]
        fast, slow, corr, last, since = hist.split(1, dim=-1)
        gap = since + elapsed
        history_context = torch.cat((
            torch.tanh(torch.log(fast.clamp_min(.01))),
            torch.tanh(torch.log(slow.clamp_min(.01))),
            torch.tanh(corr / slow.clamp_min(.10)),
            torch.tanh(gap / cfg.transport_seconds),
            torch.tanh(previous_kf.norm(dim=-1, keepdim=True) / math.sqrt(4)),
        ), dim=-1)
        tau = cfg.tau_min_seconds + (cfg.tau_max_seconds - cfg.tau_min_seconds) * self.rate.sigmoid()
        retain = torch.exp(-elapsed / tau)
        known_action = raw[:, 9:11] / self.x_scale[9:11]
        drive = self.drive(torch.cat((h, previous_kf, known_action, history_context), dim=-1))
        h = retain * h + (1. - retain) * drive

        accepted_channels = event[:, :2] > .5
        accepted = accepted_channels.any(dim=-1, keepdim=True)
        count = accepted_channels.sum(dim=-1, keepdim=True).clamp_min(1)
        white = event[:, 2:4].clamp(-cfg.innovation_clip, cfg.innovation_clip)
        z = torch.where(accepted_channels, white, torch.zeros_like(white))
        age = event[:, 4:6]
        transported = z * torch.exp(-age / cfg.transport_seconds)
        gain = cfg.gain_min + (cfg.gain_max - cfg.gain_min) * self.gain.sigmoid()
        h = h + gain * torch.tanh(self.innovation_direction(transported))

        a_fast = torch.exp(-gap / cfg.fast_history_seconds)
        a_slow = torch.exp(-gap / cfg.slow_history_seconds)
        power = z.square().sum(dim=-1, keepdim=True) / count
        signed = z.sum(dim=-1, keepdim=True) / count
        hist = torch.cat((
            torch.where(accepted, a_fast * fast + (1. - a_fast) * power, fast),
            torch.where(accepted, a_slow * slow + (1. - a_slow) * power, slow),
            torch.where(accepted, a_slow * corr + (1. - a_slow) * signed * last * flags[:, 1:2], corr),
            torch.where(accepted, signed, last),
            torch.where(accepted, torch.zeros_like(gap), gap),
        ), dim=-1)
        flags = torch.cat((torch.ones_like(elapsed), torch.maximum(flags[:, 1:2], accepted.to(h.dtype))), dim=-1)
        carry = h, (kf - self.k_mean) / self.k_scale, hist, flags
        return torch.tanh(self.readout(h)) * self.residual_cap, carry

    def gated(self, delta, raw, tick):
        observed = (raw[:, 2:4] > .5).all(dim=-1, keepdim=True)
        recent = (raw[:, 6:8] <= self.cfg.max_observation_age_seconds).all(dim=-1, keepdim=True)
        active = observed & recent & (torch.as_tensor(tick).reshape(-1, 1) >= self.cfg.startup_ticks)
        return delta * active

    def forward(self, raw, kf, events, offsets):
        carry = self.initial(len(raw))
        corrections = []
        for i in range(raw.shape[1]):
            delta, carry = self.step(raw[:, i], kf[:, i], events[:, i], carry)
            corrections.append(self.gated(delta, raw[:, i], offsets+i))
        return torch.stack(corrections, dim=1)


def event_features(observer):
    return np.concatenate((observer.capture_mask, observer.capture_innovation,
                           observer.capture_age_seconds)).astype(np.float32)


def fit(cfg, inputs, scales, seed, tick):
    raw, kf, events, targets = inputs
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = FixedGainResidual(cfg, scales)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x52454143]))
    sampler = _Digest()
    steps = np.arange(cfg.sequence_length)
    begin = cfg.burn_in
    for iteration in range(1, cfg.optimizer_steps + 1):
        episodes = rng.integers(len(raw), size=cfg.batch_size)
        offsets = rng.integers(raw.shape[1]-cfg.sequence_length+1, size=cfg.batch_size)
        index = (episodes[:, None], offsets[:, None] + steps)
        sampler.update(episodes, offsets)
        x, k, ev, y = (torch.from_numpy(a[index]) for a in (raw, kf, events, targets))
        delta = model(x, k, ev, torch.from_numpy(offsets))
        loss = ((delta[:, begin:] - y[:, begin:]) / model.residual_rms).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Reacher residual training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        tick(iteration)
    return model.eval(), {"final_batch_normalized_mse": float(loss.detach()),
                          "training_batch_index_sha256": sampler.hexdigest()}


def predictor(model, observer):
    carry = model.initial(1)
    tick = 0

    def residual(raw, kf):
        nonlocal carry, tick
        with torch.inference_mode():
            x, k, e = (torch.as_tensor(a, dtype=torch.float32)[None]
                       for a in (raw, kf, event_features(observer)))
            delta, carry = model.step(x, k, e, carry)
            result = model.gated(delta, x, tick)[0].numpy()
            tick += 1
            return result
    return residual
