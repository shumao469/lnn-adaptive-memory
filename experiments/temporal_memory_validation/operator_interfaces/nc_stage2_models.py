"""Model families for a new development dataset, no npj checkpoint or code loading."""
from __future__ import annotations

import math

import torch
from torch import nn


def cols(info, name):
    return slice(*info[name + "_slice"])


def elapsed_command(history, ages, dt, present):
    """Integrate delivered interval using only commands before the current tick.

    history[:, 0] is u[k-1]; ages and dt are seconds. Each bin contributes
    only its overlap with the observation's age. No buffer extrapolation.
    """
    j = torch.arange(history.shape[1], dtype=history.dtype, device=history.device)
    age = (ages * present).unsqueeze(-1)
    delta = dt.unsqueeze(-1)
    weights = (age - delta * j).clamp(min=0).minimum(delta)
    return torch.einsum('bct,bta->bca', weights, history)


class RobotObserver(nn.Module):
    """Normalized state regression; raw features carry timestamp and command units."""
    def __init__(self, name, info, cfg, x_scale, y_scale):
        super().__init__()
        self.name, self.info = name, info
        self.size = cfg['hidden_size']
        self.tau_min, self.tau_max = cfg['tau_min_seconds'], cfg['tau_max_seconds']
        self.tau_initial = cfg['tau_initial_seconds']
        self.history_ticks = cfg['action_history_max_ticks']
        self.register_buffer('x_scale', torch.as_tensor(x_scale, dtype=torch.float32))
        self.register_buffer('y_scale', torch.as_tensor(y_scale, dtype=torch.float32))
        f, h, a = info['input_dim'], self.size, info['action_dim']
        self.output = nn.Linear(h, info['output_dim'])
        self.leaky = name in {'fixed_scalar', 'learned_static', 'state_only', 'age_only', 'state_age', 'state_age_history'}
        if self.leaky:
            self.drive = nn.Sequential(nn.Linear(f + h, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
            p = (self.tau_initial - self.tau_min) / (self.tau_max - self.tau_min)
            if name != 'fixed_scalar':
                self.rate = nn.Parameter(torch.full((h,), math.log(p / (1 - p))))
            pos_width = info['position_slice'][1] - info['position_slice'][0]
            temporal_width = 1 + sum(info[k + '_slice'][1] - info[k + '_slice'][0] for k in ('present','fresh','age'))
            widths = {'state_only': h + pos_width + a, 'age_only': temporal_width,
                      'state_age': h + f, 'state_age_history': h + f}
            self.rate_head = nn.Linear(widths[name], h, bias=False) if name in widths else None
            if self.rate_head is not None:
                nn.init.normal_(self.rate_head.weight, std=.03)
            if name == 'state_age_history':
                self.transport = nn.Linear(a, pos_width, bias=False)
                nn.init.zeros_(self.transport.weight)
        elif name == 'lstm_dt':
            self.cell = nn.LSTMCell(f, h)
        elif name == 'gru_d':
            # Timestamp/mask informed input and hidden decay: a control-adapted GRU-D.
            self.cell = nn.GRUCell(f, h)
            self.input_rate = nn.Parameter(torch.zeros(info['position_slice'][1] - info['position_slice'][0]))
            self.hidden_rate = nn.Parameter(torch.zeros(h))
        elif name == 'ode_rnn':
            self.cell = nn.GRUCell(f, h)
            self.field = nn.Sequential(nn.Linear(h, h), nn.Tanh())
        elif name == 'ltc':
            from ncps.torch import LTC
            self.cell = LTC(f, h, ode_unfolds=6)
        elif name == 'cfc':
            from ncps.torch import CfC
            self.cell = CfC(f, h, backbone_units=h, backbone_layers=1, backbone_dropout=0.)
        else:
            raise ValueError(name)

    def initial(self, batch):
        h = self.x_scale.new_zeros(batch, self.size)
        aux = torch.zeros_like(h) if self.name == 'lstm_dt' else None
        history = self.x_scale.new_zeros(batch, self.history_ticks, self.info['action_dim']) if self.name == 'state_age_history' else None
        return h, aux, history

    def step(self, raw, carry, tau_override=None):
        h, aux, history = carry
        dt = raw[:, self.info['dt_index']:self.info['dt_index'] + 1]
        x = raw / self.x_scale
        age, present = raw[:, cols(self.info, 'age')], raw[:, cols(self.info, 'present')]
        position = cols(self.info, 'position')
        tau = None
        if self.leaky:
            if history is not None:
                history = torch.cat([raw[:, cols(self.info, 'command')].unsqueeze(1), history[:, :-1]], dim=1)
                integral = elapsed_command(history, age, dt, present)
                # The additive correction is trained, not oracle dynamics. It is zero if no observation exists.
                correction = torch.einsum('bca,ca->bc', integral, self.transport.weight) * present
                x = torch.cat([x[:, :position.start], x[:, position] + correction, x[:, position.stop:]], dim=-1)
            if self.name == 'fixed_scalar':
                tau = torch.full_like(h, self.tau_initial)
            else:
                rate = self.rate.unsqueeze(0).expand_as(h)
                if self.name == 'state_only':
                    rate = rate + self.rate_head(torch.cat([h, x[:, position], x[:, cols(self.info, 'command')]], dim=-1))
                elif self.name == 'age_only':
                    timing = [x[:, cols(self.info, part)] for part in ('present','fresh','age')]
                    rate = rate + self.rate_head(torch.cat(timing + [dt / self.x_scale[self.info['dt_index']]], dim=-1))
                elif self.rate_head is not None:
                    rate = rate + self.rate_head(torch.cat([h, x], dim=-1))
                tau = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(rate)
            if tau_override is not None:
                tau = torch.as_tensor(tau_override, device=h.device, dtype=h.dtype).broadcast_to(h.shape).clamp(self.tau_min, self.tau_max)
            decay = torch.exp(-dt / tau)
            h = decay * h + (1 - decay) * self.drive(torch.cat([h, x], dim=-1))
        elif self.name == 'lstm_dt':
            h, aux = self.cell(x, (h, aux))
        elif self.name == 'gru_d':
            channel_age = age if age.shape[-1] == x[:, position].shape[-1] else age.mean(dim=-1, keepdim=True)
            observed_position = x[:, position] * torch.exp(-torch.nn.functional.softplus(self.input_rate) * channel_age)
            x = torch.cat([x[:, :position.start], observed_position, x[:, position.stop:]], dim=-1)
            h = self.cell(x, h * torch.exp(-torch.nn.functional.softplus(self.hidden_rate) * age.mean(dim=-1, keepdim=True)))
        elif self.name == 'ode_rnn':
            # Two midpoint substeps followed by measurement update; solver steps are explicit.
            d = dt / 2
            for _ in range(2):
                h = h + d * self.field(h + .5 * d * self.field(h))
            h = self.cell(x, h)
        else:
            # The sequence wrapper squeezes timespans indiscriminately in ncps
            # 1.0.1. Preserve (batch,1) for correct per-sample broadcasting.
            out, h = self.cell.rnn_cell(x, h, dt)
            return self.output(out), (h, aux, history), tau
        return self.output(h), (h, aux, history), tau

    def forward(self, seq):
        carry = self.initial(seq.shape[0])
        outputs = []
        for k in range(seq.shape[1]):
            prediction, carry, _ = self.step(seq[:, k], carry)
            outputs.append(prediction)
        return torch.stack(outputs, dim=1)
