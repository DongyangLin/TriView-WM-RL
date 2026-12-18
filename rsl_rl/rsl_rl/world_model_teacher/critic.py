# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# Adapted from SuperMimic networks.Critic; see SUPERMIMIC_LICENSE.
"""Normalized privileged value function for imagined Teacher state."""

import torch
from torch import nn

from .execution import run_mlp
from .world_model import RunningNorm, mlp
from .state import invariant_features


def critic_features(state, geometry, context, memory):
    pose = torch.cat((state.position, state.rotation[..., :, :2].flatten(-2)), -1)
    return torch.cat((invariant_features(state), pose, geometry.flatten(-3), context, memory), -1)


class ValueCritic(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 128)):
        super().__init__()
        self.net = mlp(input_dim, list(hidden_dims), 1)
        self.norm = RunningNorm(input_dim)

    def forward(self, value):
        return run_mlp(self.net,self.norm(value)).squeeze(-1)
