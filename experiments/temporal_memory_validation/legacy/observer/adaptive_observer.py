"""Adaptive event gain for the existing two-joint residual observer."""
import math
import torch
from torch import nn
from reacher_retest_residual import FixedGainResidual


class AdaptiveObserver(FixedGainResidual):
    def __init__(self, cfg, scales, adapt=True):
        super().__init__(cfg, scales)
        self.adapt = adapt
        self.gain_context = nn.Linear(6, cfg.hidden_size, bias=False)
        nn.init.zeros_(self.gain_context.weight)

    def step(self, raw, kf, event, carry):
        cfg = self.cfg
        h, previous_kf, hist, flags = carry
        elapsed = raw[:, 8:9] * flags[:, :1]
        fast, slow, corr, last, since = hist.split(1, dim=-1)
        gap = since + elapsed
        context = torch.cat((
            torch.tanh(torch.log(fast.clamp_min(.01))),
            torch.tanh(torch.log(slow.clamp_min(.01))),
            torch.tanh(corr / slow.clamp_min(.10)),
            torch.tanh(gap / cfg.transport_seconds),
            torch.tanh(previous_kf.norm(dim=-1, keepdim=True) / math.sqrt(4)),
        ), dim=-1)
        tau = cfg.tau_min_seconds + (cfg.tau_max_seconds - cfg.tau_min_seconds) * self.rate.sigmoid()
        retain = torch.exp(-elapsed / tau)
        known_action = raw[:, 9:11] / self.x_scale[9:11]
        drive = self.drive(torch.cat((h, previous_kf, known_action, context), dim=-1))
        h = retain * h + (1. - retain) * drive
        accepted_channels = event[:, :2] > .5
        accepted = accepted_channels.any(dim=-1, keepdim=True)
        count = accepted_channels.sum(dim=-1, keepdim=True).clamp_min(1)
        white = event[:, 2:4].clamp(-cfg.innovation_clip, cfg.innovation_clip)
        z = torch.where(accepted_channels, white, torch.zeros_like(white))
        age = event[:, 4:6]
        transported = z * torch.exp(-age / cfg.transport_seconds)
        current_age = torch.where(accepted_channels, age, torch.zeros_like(age)).sum(dim=-1, keepdim=True) / count
        gain_input = torch.cat((context, torch.tanh(current_age / cfg.transport_seconds)), dim=-1)
        gain_adjustment = self.gain_context(gain_input) if self.adapt else torch.zeros_like(h)
        gain = cfg.gain_min + (cfg.gain_max - cfg.gain_min) * (self.gain + gain_adjustment).sigmoid()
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
        return torch.tanh(self.readout(h)) * self.residual_cap, (
            h, (kf - self.k_mean) / self.k_scale, hist, flags)
