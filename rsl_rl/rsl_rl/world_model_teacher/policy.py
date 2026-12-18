# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Frozen official SONIC + deterministic residual Actor (no PPO distribution).

Uses existing SONIC BaseModule and the same FSQ implementation/version; weights
are frozen, while input gradients remain available throughout imagined rollout.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .world_model import mlp, RunningNorm
from .execution import run_mlp

PROPRIO_TERM_DIMS = (3, 29, 29, 29, 3)


def term_major_history(history):
    if history.shape[-2:] != (10, 93):
        raise ValueError("SONIC requires chronological (B,10,93) proprio history")
    return torch.cat([part.flatten(-2) for part in history.split(PROPRIO_TERM_DIMS, -1)], -1)


class FrozenSonicBase(nn.Module):
    def __init__(self, checkpoint: str | Path):
        super().__init__()
        from rsl_rl.modules.sonic.base_module import BaseModule
        from vector_quantize_pytorch import FSQ
        self.encoder = BaseModule(input_dim=64, output_dim=32, num_input_temporal_dims=10, num_output_temporal_dims=2,
                                  module_config_dict={"layer_config": {"type": "MLP", "hidden_dims": [2048, 1024, 512, 512], "activation": "SiLU"}})
        self.decoder = BaseModule(input_dim=994, output_dim=29,
                                  module_config_dict={"layer_config": {"type": "MLP", "hidden_dims": [2048, 2048, 1024, 1024, 512, 512], "activation": "SiLU"}})
        self.quantizer = FSQ(levels=[32]*32)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        consumed = set()
        for module, prefix in ((self.encoder, "encoders.g1."), (self.decoder, "decoders.g1_dyn.")):
            weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(weights, strict=True)
            consumed.update(k for k in state if k.startswith(prefix))
        if any(not k.startswith("tokenizer.") for k in set(state)-consumed):
            raise ValueError("Frozen base checkpoint contains unexpected modules")
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, history, motion_reference):
        action, _ = self.action_and_reference_latent(history, motion_reference)
        return action

    def action_and_reference_latent(self, history, motion_reference):
        if motion_reference.shape[-2:] != (10, 64):
            raise ValueError("SONIC G1 reference must be (B,10,64)")
        latent = run_mlp(self.encoder,motion_reference)
        tokens, _ = self.quantizer(latent)
        action = run_mlp(self.decoder,torch.cat((tokens.flatten(-2), term_major_history(history)), -1))
        return action, latent


@dataclass(frozen=True)
class ResidualActorConfig:
    geometry_dim: int = 256
    hidden_dims: tuple[int, ...] = (2048, 1024, 1024)
    residual_scale: float = 1.


class ResidualActor(nn.Module):
    def __init__(self, config: ResidualActorConfig):
        super().__init__()
        self.config = config
        self.norm = RunningNorm(93+29+config.geometry_dim)
        self.net = mlp(93+29+config.geometry_dim, list(config.hidden_dims), 29)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def inputs(self, proprio, base_action, geometry):
        return torch.cat((proprio, base_action, geometry.flatten(-3)), -1)

    def forward(self, proprio, base_action, geometry):
        return run_mlp(self.net,self.norm(self.inputs(proprio, base_action, geometry)))


class PolicyPrediction(NamedTuple):
    action: torch.Tensor
    residual: torch.Tensor
    base_action: torch.Tensor


class WorldModelTeacherPolicy(nn.Module):
    def __init__(self, base: nn.Module, actor: ResidualActor):
        super().__init__()
        self.base, self.actor = base, actor
        self.base.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, history, motion_reference, geometry, actor_proprio=None):
        base = self.base(history, motion_reference)
        residual = self.actor(history[..., -1, :] if actor_proprio is None else actor_proprio, base, geometry)
        return PolicyPrediction(base+self.actor.config.residual_scale*residual, residual, base)


class TeacherFFootQueryActor(nn.Module):
    """The original Paper_baseline1 spatial encoder and FootQ residual mean."""

    def __init__(self):
        super().__init__()
        from rsl_rl.modules.perceptive_sonic_teacher.adaptor import PerceptiveSonicTeacherIntentAdaptor
        from rsl_rl.modules.perceptive_sonic_teacher.encoder import PerceptiveSonicTeacherSpatialEncoder

        self.perceptive_encoder = PerceptiveSonicTeacherSpatialEncoder(
            height_map_shape=(16, 16), perceptive_dim=64, token_grid=(4, 4),
        )
        self.adaptor = PerceptiveSonicTeacherIntentAdaptor(
            joint_dim=29, latent_dim=64, proprio_seq_dim=93, sequence_length=10,
            token_dim=64, foot_xy_dim=70, hidden_dims=(2048, 1024, 1024),
            embed_dim=256, num_heads=4, out_dim=29, cross_attn_query="foot_xy_dual",
        )

    def forward(self, history, reference_latent, base_action, height, foot_history):
        terrain_tokens = self.perceptive_encoder(height)
        return self.adaptor(base_action, reference_latent, terrain_tokens, history,
                            foot_xy_scanner=foot_history)


class TeacherFFootQueryPolicy(nn.Module):
    """Paper_baseline1 mean policy with gradients to imagined observations."""

    residual_scale = 1.0

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.actor = TeacherFFootQueryActor()
        from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
            G1_29DOF_JOINT_ORDER, resolve_upper_waist_active_indices,
        )
        ids = resolve_upper_waist_active_indices(G1_29DOF_JOINT_ORDER)
        self.register_buffer("upper_waist_ids", torch.tensor(ids, dtype=torch.long), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, history, motion_reference, geometry, *, foot_history):
        base, reference_latent = self.base.action_and_reference_latent(history, motion_reference)
        residual = self.actor(history, reference_latent, base, geometry, foot_history)
        return PolicyPrediction(base + self.residual_scale * residual, residual, base)
