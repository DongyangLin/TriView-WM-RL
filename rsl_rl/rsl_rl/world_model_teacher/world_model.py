# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# RunningNorm, mlp and local-delta dynamics adapted from supermimic_vibed
# a1508d42 networks.py. See SUPERMIMIC_LICENSE in this directory.
"""Joint dynamics with per-term learned interaction rewards and failure heads."""

from dataclasses import asdict, dataclass
from math import prod
from typing import NamedTuple

import torch
from torch import nn

from .state import INCREMENT_DIM, INVARIANT_DIM, NUM_JOINTS, PhysicalState, integrate_state, invariant_features
from .reward_partition import LEARNED_REWARD_TERMS


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Explicit real-data statistics; forward never updates them, even in train mode."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).to(self.mean)
        if self.count >= self.max_count:
            return
        from .distributed import global_moments
        n, m, v = global_moments(x)
        if n == 0:
            return
        tot = self.count + n
        delta = m - self.mean
        self.mean.add_(delta * n / tot)
        self.var.copy_((self.var * self.count + v * n + delta.square() * self.count * n / tot) / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var.clamp_min(0) + self.eps**2)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std() + self.mean


@dataclass(frozen=True)
class WorldModelConfig:
    # Explicitly resolved by runner: raw motion references, terrain metadata
    # and domain-randomization parameters. Endogenous histories use memory.
    # This is external conditioning, NOT an autoregressively predicted state.
    context_dim: int
    latent_shape: tuple[int, int, int] = (16, 4, 4)
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    memory_dim: int = 0
    control_dim: int = 0
    reward_term_names: tuple[str, ...] = LEARNED_REWARD_TERMS

    def __post_init__(self):
        if min(self.context_dim, self.memory_dim, self.control_dim) < 0:
            raise ValueError("Input dimensions must be nonnegative")
        if len(self.latent_shape) != 3 or min(self.latent_shape) < 1:
            raise ValueError("latent_shape must have three positive dimensions")
        if not self.hidden_dims or min(self.hidden_dims) < 1:
            raise ValueError("hidden_dims must be nonempty and positive")
        if not self.reward_term_names or len(set(self.reward_term_names)) != len(self.reward_term_names):
            raise ValueError("Learned reward terms must be nonempty and unique")
        if set(self.reward_term_names) - set(LEARNED_REWARD_TERMS):
            raise ValueError("Reward head may predict only the learned interaction partition")


class WorldModelPrediction(NamedTuple):
    state: PhysicalState
    geometry: torch.Tensor
    learned_reward_components: torch.Tensor  # weighted * dt; NOT total reward
    termination_logit: torch.Tensor
    memory: torch.Tensor
    reward_term_names: tuple[str, ...]

    @property
    def learned_reward(self) -> torch.Tensor:
        return self.learned_reward_components.sum(-1)

    @property
    def termination_probability(self) -> torch.Tensor:
        """Physical failure probability; time limits are handled by the runner."""
        return self.termination_logit.sigmoid()


class JointWorldModel(nn.Module):
    """Legacy v4 full-snapshot model, retained for historical diagnostics.

    Production TeacherFWorldModelRunner uses compact_model.CompactWorldModel.
    (physical state, spatial latent, executed joint action, context) -> transition.

    Geometry is predicted in the CURRENT encoder's latent space. Context follows
    the motion schedule; endogenous observations/history use predicted memory,
    never future real replay memory during imagination. Current residual uses
    control separately from the total executed joint action.
    No no_grad/detach occurs here: freezing parameters preserves input BPTT.
    Interaction heads predict weighted, dt-scaled components, without further dt.
    Total imagined reward MUST be composed with HybridReward's analytic branch.
    """

    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.config = config
        latent_dim = prod(config.latent_shape)
        # Tracking XY is global: invariant physical features ALONE discard it.
        self.input_dim = INVARIANT_DIM + 9 + latent_dim + NUM_JOINTS + config.context_dim + config.memory_dim + config.control_dim
        # Same SiLU / LayerNorm hidden blocks as SuperMimic; split output heads.
        self.trunk = mlp(self.input_dim, list(config.hidden_dims), 1, nn.SiLU, True)[:-1]
        width = config.hidden_dims[-1]
        self.state_head = nn.Linear(width, INCREMENT_DIM)
        self.geometry_head = nn.Linear(width, latent_dim)
        self.reward_head = nn.Linear(width, len(config.reward_term_names))
        self.termination_head = nn.Linear(width, 1)
        self.memory_head = nn.Linear(width, config.memory_dim) if config.memory_dim else None
        for head in (self.state_head, self.geometry_head, self.reward_head, self.termination_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if self.memory_head is not None:
            nn.init.zeros_(self.memory_head.weight)
            nn.init.zeros_(self.memory_head.bias)
        self.input_norm = RunningNorm(self.input_dim)
        self.increment_norm = RunningNorm(INCREMENT_DIM, eps=1e-4)
        self.geometry_norm = RunningNorm(latent_dim, eps=1e-4)
        self.reward_norm = RunningNorm(len(config.reward_term_names), eps=1e-4)
        self.memory_norm = RunningNorm(config.memory_dim, eps=1e-4) if config.memory_dim else None
        # SuperMimic's state-error floors, in dp/dtheta/dv/dw/dq/dqd order.
        self.register_buffer("state_error_floor", torch.cat((
            torch.full((3,), 3e-3), torch.full((3,), 5e-3),
            torch.full((3,), 2e-2), torch.full((3,), 5e-2),
            torch.full((29,), 3e-3), torch.full((29,), 5e-2))))

    def get_extra_state(self):
        return asdict(self.config)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("World-model checkpoint layout or reward component ordering differs")

    def inputs(self, state: PhysicalState, geometry: torch.Tensor,
               action: torch.Tensor, context: torch.Tensor, *,
               memory: torch.Tensor | None = None, control: torch.Tensor | None = None) -> torch.Tensor:
        batch_shape = state.position.shape[:-1]
        if geometry.shape != (*batch_shape, *self.config.latent_shape):
            raise ValueError("geometry shape does not match state batch / latent_shape")
        if action.shape != (*batch_shape, NUM_JOINTS):
            raise ValueError("action must be the executed 29-DOF joint command")
        if context.shape != (*batch_shape, self.config.context_dim):
            raise ValueError("context shape does not match state batch / context_dim")
        additional = []
        for name, value, width in (("memory", memory, self.config.memory_dim), ("control", control, self.config.control_dim)):
            if value is None:
                if width:
                    raise ValueError(f"Missing required {name} input ({width} dimensions)")
            elif value.shape != (*batch_shape, width):
                raise ValueError(f"Invalid {name} shape")
            else:
                additional.append(value)
        world_pose = torch.cat((state.position, state.rotation[..., :, :2].flatten(-2)), -1)
        return torch.cat((invariant_features(state), world_pose, geometry.flatten(-3), action, context, *additional), -1)

    def forward(self, state: PhysicalState, geometry: torch.Tensor,
                action: torch.Tensor, context: torch.Tensor, *,
                memory: torch.Tensor | None = None, control: torch.Tensor | None = None) -> WorldModelPrediction:
        hidden = self.trunk(self.input_norm(self.inputs(state, geometry, action, context, memory=memory, control=control)))
        increment = self.increment_norm.denormalize(self.state_head(hidden))
        next_geometry = self.geometry_norm.denormalize(self.geometry_head(hidden)).reshape_as(geometry)
        reward = self.reward_norm.denormalize(self.reward_head(hidden))
        next_memory = (self.memory_norm.denormalize(self.memory_head(hidden)) if self.memory_head is not None
                       else hidden.new_empty(*hidden.shape[:-1], 0))
        return WorldModelPrediction(integrate_state(state, increment), next_geometry, reward,
                                    self.termination_head(hidden).squeeze(-1), next_memory, self.config.reward_term_names)
