# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
"""Receding-horizon residual chunks with one causal, counterfactual FiLM update."""
from typing import NamedTuple
import torch
from torch import nn

from triview.sonic.joint_residual import (
    G1_29DOF_JOINT_ORDER,
    resolve_upper_waist_active_indices,
)
from .model import Belief, FORCE_DIM


class ChunkPrediction(NamedTuple):
    action: torch.Tensor
    residual: torch.Tensor
    base_action: torch.Tensor
    residual_chunk: torch.Tensor


def chunk_consistency_loss(chunks, valid, bootstrap, *, nominal=None):
    """Anchor unused tail actions to subsequent closed-loop decisions in imagination.

    With nominal forecasts, match final actions while keeping the nominal
    head exclusively supervised by real base actions.
    Later decisions are detached targets only. A cut at t keeps action t,
    while no pair can cross that boundary or reach an invalid destination.
    Normalize like the other Actor costs, per active step.
    """
    if nominal is not None:
        chunks = nominal.detach() + chunks
    before_cut = torch.cat((torch.ones_like(valid[:1]), (~bootstrap[:-1] & valid[:-1]).cumprod(0).bool()))
    active = valid & before_cut
    steps = min(chunks.shape[2], len(chunks))
    loss = chunks.new_zeros(())
    for k in range(1, steps):
        error = chunks[:-k, :, k] - chunks[k:, :, 0].detach()
        loss = loss + torch.where(active[k:, :, None], error, 0.0).square().mean(-1).sum()
    return loss / (max(1, steps - 1) * active.sum().clamp_min(1))


class ResidualReadout(nn.Linear):
    """Shared smooth bound for proposed and FiLM-corrected commands.

    The limit is in SONIC action units. Zero reproduces archived unbounded
    checkpoints. Exploration noise is added separately by the collector.
    """

    def __init__(self, inputs, outputs, limit):
        super().__init__(inputs, outputs)
        if not 0.0 <= limit < float("inf"):
            raise ValueError("Invalid residual limit")
        self.limit = limit

    def forward(self, features):
        raw = super().forward(features)
        return self.limit * raw.tanh() if self.limit else raw


class FilmActor(nn.Module):
    def __init__(self, cfg, hidden=256, *, residual_limit=0.0):
        super().__init__()
        inputs = 93 + 29 + 64 + cfg.memory_dim + cfg.latent_dim
        self.trunk = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.chunk_size = cfg.forecast_steps if cfg.action_chunk else 1
        self.output = ResidualReadout(hidden, self.chunk_size * 29, residual_limit)
        self.film = nn.Sequential(
            nn.Linear(2 * FORCE_DIM * cfg.forecast_steps, 96), nn.SiLU(), nn.Linear(96, 2 * hidden)
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        nn.init.normal_(self.output.weight, std=0.001)
        nn.init.zeros_(self.output.bias)

    def forward(self, sensor, belief, proprio, reference_latent, base, feedback):
        x = torch.cat(
            (
                proprio / sensor.scale[:93],
                base / 3.0,
                reference_latent.flatten(1),
                belief.memory,
                belief.latent,
            ),
            -1,
        )
        features = self.trunk(x)
        proposal = self.output(features).unflatten(-1, (self.chunk_size, 29))
        if not feedback:
            return proposal
        # The two branches share a belief and the same current reference.
        # Do not detach the proposal or the frozen predictor's action Jacobian.
        # One SONIC call. Hold its current nominal action in both branches.
        # The five distinct residuals are relative to this common baseline.
        candidate = base[:, None] + proposal if self.chunk_size > 1 else base + proposal[:, 0]
        consequences = sensor.counterfactual(belief, base, candidate)
        gamma, beta = (0.25 * self.film(consequences).tanh()).chunk(2, -1)
        return self.output((1.0 + gamma) * features + beta).unflatten(-1, (self.chunk_size, 29))


class RSSMPolicy(nn.Module):
    """No copy of sensor parameters in the actor optimizer or its checkpoint."""

    residual_scale = 1.0

    def __init__(self, base, cfg, *, residual_limit=0.0, detach_sonic=False):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.actor = FilmActor(cfg, residual_limit=residual_limit)
        self.feedback = True
        self.detach_sonic = detach_sonic
        ids = resolve_upper_waist_active_indices(G1_29DOF_JOINT_ORDER)
        self.register_buffer("upper_waist_ids", torch.tensor(ids, dtype=torch.long), persistent=False)

    def set_feedback(self, enabled):
        # In distributed training unused gradients are otherwise filled with
        # zeroes, advancing Adam's FiLM step counter during the actor-only phase.
        self.feedback = bool(enabled)
        self.actor.film.requires_grad_(self.feedback)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, history, motion_reference, sensor, belief):
        # Keep the closed-loop commands, but optionally treat the frozen
        # controller as an external reference in the actor adjoint. The
        # residual still sees differentiable proprioception and belief.
        base, latent = self.base.action_and_reference_latent(
            history.detach() if self.detach_sonic else history,
            motion_reference.detach() if self.detach_sonic else motion_reference,
        )
        chunk = self.actor(sensor, belief, history[:, -1], latent, base, self.feedback)
        residual = chunk[:, 0]
        return ChunkPrediction(base + residual, residual, base, chunk)


class SensorController(nn.Module):
    """Stateless deployment boundary, with no access to the physics decoder.

    The input cache is the last *posterior*. Advance with the actual previous
    action before assimilating the new observation, skipping reset lanes. Each
    call returns a proposed actuator command and an uncommitted posterior.
    """

    def __init__(self, sensor, policy):
        super().__init__()
        self.sensor = sensor
        self.policy = policy

    def initial(self, batch_size):
        zeros = self.sensor.scale.new_zeros
        return (
            zeros((batch_size, self.sensor.memory_dim)),
            zeros((batch_size, self.sensor.latent_dim)),
            zeros((batch_size, 10, 93)),
        )

    def forward(self, memory, latent, history, executed, reset, observation, depth, motion_reference):
        # observation = gyro(3), joint offsets(29), rates(29), gravity(3).
        # Use exactly one source for the previous command in both implicit
        # memory and the SONIC history, even after actuator saturation.
        executed = torch.where(reset[:, None], 0.0, executed)
        frame = torch.cat((observation[:, :61], executed, observation[:, 61:]), -1)
        history = torch.where(
            reset[:, None, None], frame[:, None], torch.cat((history[:, 1:], frame[:, None]), 1)
        )
        prior_memory = self.sensor.commit(Belief(memory, latent), executed, reset)
        posterior = self.sensor.observe(prior_memory, frame, depth)
        decision = self.policy(history, motion_reference, self.sensor, posterior)
        return decision.action, posterior.memory, posterior.latent, history
