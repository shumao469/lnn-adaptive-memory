"""Same causal leaky residual backbone; dynamic arm adds a small active tau head."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

STATIC = 'kf_plus_matched_learned_static_tau'
ADAPTIVE = 'kf_plus_bounded_state_age_tau'


def normalization(raw, kf, residual, info, cfg):
    # All statistics use only the new training archive. Positive lower bounds
    # avoid dividing by zero but don't add any test-time truth or calibration.
    xs = np.ones(info['input_dim'], dtype=np.float32)
    q, age, cmd = [slice(*info[key]) for key in ('position_slice','age_slice','command_slice')]
    xs[q] = np.maximum(np.std(raw[...,q], axis=(0,1)), .05)
    xs[age] = .20
    xs[info['dt_index']] = .02
    xs[cmd] = np.maximum(np.sqrt(np.mean(raw[...,cmd]**2, axis=(0,1))), .05)
    kmean = kf.mean(axis=(0,1))
    state_sd = np.maximum(np.std(kf + residual, axis=(0,1)), 1e-4)
    rms = np.maximum(np.sqrt(np.mean(residual**2, axis=(0,1))), 1e-5)
    cap = np.minimum(cfg['residual_abs_cap_train_state_sd_fraction'] * state_sd,
                     cfg['residual_abs_cap_train_error_rms_multiple'] * rms)
    return dict(x_scale=xs, k_mean=kmean, k_scale=state_sd, residual_rms=rms, residual_cap=cap)


class ResidualObserver(nn.Module):
    def __init__(self, arm, info, cfg, stats):
        super().__init__()
        if arm not in {STATIC, ADAPTIVE}:
            raise ValueError(arm)
        self.arm, self.info, self.size = arm, info, cfg['hidden_size']
        self.tau_min, self.tau_max = cfg['tau_min_seconds'], cfg['tau_max_seconds']
        ratio = (cfg['tau_initial_seconds'] - self.tau_min) / (self.tau_max - self.tau_min)
        self.rate = nn.Parameter(torch.full((self.size,), math.log(ratio / (1-ratio))))
        for key, value in stats.items():
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float32))
        d = info['input_dim'] + info['output_dim'] + self.size
        self.drive = nn.Sequential(nn.Linear(d,self.size), nn.Tanh(), nn.Linear(self.size,self.size), nn.Tanh())
        self.readout = nn.Linear(self.size, info['output_dim'])
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.rate_head = nn.Linear(2, self.size, bias=False) if arm == ADAPTIVE else None
        if self.rate_head is not None:
            nn.init.zeros_(self.rate_head.weight)

    def initial(self, batch):
        return self.x_scale.new_zeros((batch,self.size))

    def step(self, raw, kf, h):
        elapsed = raw[:, self.info['dt_index']:self.info['dt_index']+1]
        xn = raw / self.x_scale
        kn = (kf - self.k_mean) / self.k_scale
        rate = self.rate.unsqueeze(0).expand_as(h)
        if self.rate_head is not None:
            age = raw[:, slice(*self.info['age_slice'])]
            present = raw[:, slice(*self.info['present_slice'])]
            age = (age * present).sum(-1, keepdim=True) / present.sum(-1, keepdim=True).clamp_min(1.)
            ctx = torch.cat([torch.tanh((kn.square().mean(-1, keepdim=True)+1e-8).sqrt()),
                             torch.tanh(age / .20)], dim=-1)
            rate = rate + self.rate_head(ctx)
        tau = self.tau_min + (self.tau_max-self.tau_min)*torch.sigmoid(rate)
        decay = torch.exp(-elapsed/tau)
        drive = self.drive(torch.cat([xn,kn,h], dim=-1))
        h = decay*h + (1-decay)*drive
        return torch.tanh(self.readout(h)) * self.residual_cap, h, tau

    def forward(self, raw, kf):
        h = self.initial(raw.shape[0])
        result = []
        for k in range(raw.shape[1]):
            delta, h, _ = self.step(raw[:,k],kf[:,k],h)
            result.append(delta)
        return torch.stack(result,dim=1)


def residual_factory(model):
    model.eval()
    def episode(_info):
        h = model.initial(1)
        def predict(raw, kf):
            nonlocal h
            with torch.inference_mode():
                raw_t = torch.as_tensor(np.asarray(raw,dtype=np.float32)).reshape(1,-1)
                kf_t = torch.as_tensor(np.asarray(kf,dtype=np.float32)).reshape(1,-1)
                output, h, _ = model.step(raw_t,kf_t,h)
                return output[0].numpy().astype(np.float64)
        return predict
    return episode
