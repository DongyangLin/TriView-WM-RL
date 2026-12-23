# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# Adapted from SuperMimic networks.Critic; see SUPERMIMIC_LICENSE.
"""Normalized privileged value function for imagined state."""

import math

import torch
from torch import nn

from .execution import run_mlp
from .world_model import RunningNorm, mlp
from .state import invariant_features


def critic_features(state, geometry, context, memory):
    pose = torch.cat((state.position, state.rotation[..., :, :2].flatten(-2)), -1)
    return torch.cat((invariant_features(state), pose, geometry.flatten(-3), context, memory), -1)


def value_upper_bound(reward_manager, dt, gamma):
    """All active positive reward kernels in TriView are bounded by one."""
    if not 0 < gamma < 1 or not 0 < dt < math.inf:
        raise ValueError("A finite value bound requires positive dt and 0 < gamma < 1")
    weights = [reward_manager.get_term_cfg(name).weight for name in reward_manager.active_terms]
    if not all(math.isfinite(w) for w in weights):
        raise ValueError("Nonfinite reward weight")
    return dt * math.fsum(w for w in weights if w > 0) / (1 - gamma)


class ValueCritic(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 128), *, v_max=None):
        super().__init__()
        self.net = mlp(input_dim, list(hidden_dims), 1)
        self.norm = RunningNorm(input_dim)
        self.v_max = v_max

    def forward(self, value):
        return self.from_normalized(self.norm(value))

    def from_normalized(self, value):
        return run_mlp(self.net, value).squeeze(-1)

    def bootstrap(self, features):
        """Only bound continuation values. Regression must see the raw output."""
        raw = self(features)
        return raw if self.v_max is None else raw.clamp_max(self.v_max)


@torch.no_grad()
def migrate_statistics(online, target, rows, alpha=0.01, *, initialize=False):
    """Migrate the online critic and any EMA copy after freezing regression labels."""
    from .distributed import global_moments

    n, mean, var = global_moments(rows.float())
    if n == 0:
        return {}
    old = online.norm
    if initialize:
        mu, variance = mean, var
    else:
        delta = mean - old.mean
        mu = old.mean + alpha * delta
        variance = old.var.lerp(var, alpha) + alpha * (1 - alpha) * delta.square()
    std = (variance.clamp_min(0) + old.eps**2).sqrt()
    count = old.count + n
    stats = {"norm/count": count}
    for key, model in (("online", online), ("target", target)):
        if model is None:
            continue
        norm, layer = model.norm, model.net[0]
        if not initialize:
            scale = norm.std()
            ratio = std / scale
            shift = layer.weight @ ((mu - norm.mean) / scale)
            layer.bias.add_(shift)
            layer.weight.mul_(ratio)
            stats[f"norm/{key}_max_scale"] = ratio.amax()
            stats[f"norm/{key}_min_scale"] = ratio.amin()
            stats[f"norm/{key}_bias_shift"] = shift.norm()
        norm.mean.copy_(mu)
        norm.var.copy_(variance)
        norm.count.copy_(count)
    return stats


@torch.no_grad()
def feature_drift(norm, rows, group):
    """Slices follow TrackingTask.critic_features, before the compressed memory and goal."""
    if not len(rows):
        return {}
    z = norm(rows).abs()
    terrain = 71 + 14 * 3 + 29 + 3 + 6
    history = terrain + 256 + 33
    result = {}
    for key, data in (("velocity", z[:, 7:13]), ("terrain", z[:, terrain:terrain+256]),
                      ("action", z[:, history:history+29]), ("residual", z[:, history+29:history+58])):
        root = f"norm/{group}/{key}"
        result[root+"/p95"], result[root+"/p99"] = torch.quantile(data, data.new_tensor([.95, .99]))
        result[root+"/above5"] = (data > 5).float().mean()
    return result
