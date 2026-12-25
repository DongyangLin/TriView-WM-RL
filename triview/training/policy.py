# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Frozen G1 motion tracker and residual control.

Weights stay frozen while gradients flow through the input during imagination.
"""

from collections import OrderedDict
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
        from vector_quantize_pytorch import FSQ

        # Keep the release's "module.*" state keys for exact resume and export.
        self.encoder = nn.Sequential(
            OrderedDict(module=mlp(10 * 64, [2048, 1024, 512, 512], 2 * 32, act=nn.SiLU))
        )
        self.decoder = nn.Sequential(
            OrderedDict(module=mlp(2 * 32 + 10 * 93, [2048, 2048, 1024, 1024, 512, 512], 29, act=nn.SiLU))
        )
        self.quantizer = FSQ(levels=[32] * 32)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        consumed = set()
        for module, prefix in ((self.encoder, "encoders.g1."), (self.decoder, "decoders.g1_dyn.")):
            weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(weights, strict=True)
            consumed.update(k for k in state if k.startswith(prefix))
        if any(not k.startswith("tokenizer.") for k in set(state) - consumed):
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
        latent = run_mlp(self.encoder, motion_reference.flatten(-2)).unflatten(-1, (2, 32))
        tokens, _ = self.quantizer(latent)
        action = run_mlp(self.decoder, torch.cat((tokens.flatten(-2), term_major_history(history)), -1))
        return action, latent


@dataclass(frozen=True)
class ResidualActorConfig:
    geometry_dim: int = 256
    hidden_dims: tuple[int, ...] = (2048, 1024, 1024)
    residual_scale: float = 1.0


class ResidualActor(nn.Module):
    def __init__(self, config: ResidualActorConfig):
        super().__init__()
        self.config = config
        self.norm = RunningNorm(93 + 29 + config.geometry_dim)
        self.net = mlp(93 + 29 + config.geometry_dim, list(config.hidden_dims), 29)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def inputs(self, proprio, base_action, geometry):
        return torch.cat((proprio, base_action, geometry.flatten(-3)), -1)

    def forward(self, proprio, base_action, geometry):
        return run_mlp(self.net, self.norm(self.inputs(proprio, base_action, geometry)))


class PolicyPrediction(NamedTuple):
    action: torch.Tensor
    residual: torch.Tensor
    base_action: torch.Tensor


class ResidualPolicy(nn.Module):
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
        return PolicyPrediction(base + self.actor.config.residual_scale * residual, residual, base)


class SonicPreview:
    """SONIC-only state. Always shift from the window known at the real decision."""

    differentiable = True  # FSQ uses its straight-through rounding derivative.

    def __init__(self, base, history, command, frame_skip):
        self.base, self.history, self.command = base, history, command
        self.frame_skip = frame_skip
        self.rotation = None

    def fork(self):
        def fixed(x):
            return x.clone() if x.is_inference() else x.detach()

        return SonicPreview(self.base, fixed(self.history), fixed(self.command), self.frame_skip)

    def step(self, frame, k):
        from triview.rssm.command import shifted_command
        from triview.rssm.reconstruction import rotation_step

        change = rotation_step(self.history[:, -1, :3], frame[:, :3])
        self.rotation = change if self.rotation is None else self.rotation @ change
        self.history = torch.cat((self.history[:, 1:], frame[:, None]), 1)
        command = shifted_command(self.command, self.rotation, k, self.frame_skip)
        return self.base(self.history, command)
