"""Quadratic residuals and a first-order, per-lane projected ascent step."""

from dataclasses import dataclass
from typing import NamedTuple
import math

import torch
from torch import nn


@dataclass(frozen=True)
class TrajectoryConfig:
    steps: int = 5
    limit: float | None = 0.2
    step_limit: float | None = 0.08
    learning_rate: float = 0.1
    max_update: float = 0.02
    frame_skip: int = 5
    gamma: float = 0.99
    residual_normalization_scale: float = 0.2
    step_normalization_scale: float = 0.08

    @classmethod
    def from_saved(cls, data):
        # Legacy actors normalized by their hard limits, including custom ones.
        return cls(**({"residual_normalization_scale": data["limit"],
                       "step_normalization_scale": data["step_limit"]} | data))

    def __post_init__(self):
        if (
            self.steps < 1
            or self.frame_skip < 1
            or self.steps > 1 + 9 * self.frame_skip
            or not 0 < self.gamma <= 1
            or any(x is not None and not 0 < x < math.inf for x in (self.limit, self.step_limit))
            or not all(0 < x < math.inf for x in (
                self.residual_normalization_scale, self.step_normalization_scale,
                self.learning_rate, self.max_update,
            ))
        ):
            raise ValueError("Invalid V1 trajectory scales or forecast outside visible command")


class Correction(NamedTuple):
    coefficients: torch.Tensor
    gradient: torch.Tensor
    fallback: torch.Tensor
    clipped: torch.Tensor


class Trajectory(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        u = torch.arange(1, config.steps + 1) / config.steps
        self.register_buffer("phi", torch.stack((u, u.square()), -1))

    def anchor(self, executed):
        limit = self.config.limit
        return executed if limit is None else executed.clamp(-limit, limit)

    def constrain_execution(self, residual, executed):
        anchor = self.anchor(executed)
        step = self.config.step_limit
        if step is None:
            return self.anchor(residual)
        return self.anchor(anchor + (residual - anchor).clamp(-step, step))

    def forward(self, coefficients, executed):
        return self.anchor(executed)[:, None] + self.phi @ coefficients

    def project(self, coefficients, executed):
        limit, step = self.config.limit, self.config.step_limit
        if limit is None and step is None:
            return coefficients
        x = self.phi @ coefficients
        scale = torch.ones_like(x[:, :1])
        if step is not None:
            dx = torch.cat((x[:, :1], x[:, 1:] - x[:, :-1]), 1).abs()
            scale = step / dx.amax(1, keepdim=True).clamp_min(step)
        if limit is not None:
            room = limit - x.sign() * self.anchor(executed)[:, None]
            amplitude = torch.where(x.abs() > room, room / x.abs().clamp_min(1e-12), 1.0)
            scale = torch.minimum(scale, amplitude.amin(1, keepdim=True))
        return coefficients * scale

    def binding(self, path, delta, tolerance=0.0):
        mask = torch.zeros_like(path, dtype=torch.bool)
        if self.config.limit is not None:
            mask = mask | (path.abs() >= self.config.limit - tolerance)
        if self.config.step_limit is not None:
            mask = mask | (delta.abs() >= self.config.step_limit - tolerance)
        return mask

    def correct(self, proposal, executed, objective):
        # Differentiate w.r.t. the feasible coefficients only. The outer
        # derivative sees the original proposal and the final projection.
        with torch.enable_grad():
            leaf = proposal.detach().requires_grad_()
            values = objective(self(leaf, executed.detach()))
            (gradient,) = torch.autograd.grad(values.sum(), leaf)
        update = gradient.detach() * self.config.learning_rate
        magnitude = (self.phi @ update).abs().amax(1, keepdim=True)
        valid = torch.isfinite(values) & torch.isfinite(magnitude).flatten(1).all(-1)
        clipped = magnitude > self.config.max_update
        scale = self.config.max_update / magnitude.clamp_min(self.config.max_update)
        delta = torch.where(valid[:, None, None], update * scale, 0.0)
        corrected = self.project(proposal + delta, executed)
        return Correction(
            torch.where(valid[:, None, None], corrected, proposal),
            torch.where(valid[:, None, None], gradient.detach(), 0.0),
            ~valid,
            clipped.float().mean((1, 2)),
        )


class TrajectoryExploration:
    """Per-environment AR(1) offset. Only Newton collection owns this state."""

    def __init__(self, like, sigma, rho):
        self.offset = torch.zeros_like(like)
        self.rho = rho
        self.innovation = sigma * math.sqrt(1 - rho**2)

    def reset(self, lanes):
        self.offset.masked_fill_(lanes[:, None], 0.0)

    def sample_offset(self):
        self.offset = self.rho * self.offset + self.innovation * torch.randn_like(self.offset)
        return self.offset

    def sample(self, curve, coefficients, anchor):
        previous = self.offset
        self.sample_offset()
        # At u=1/N this contributes exactly the offset difference before projection.
        velocity = coefficients[:, 0] + curve.config.steps * (self.offset - previous)
        noisy = torch.stack((velocity, coefficients[:, 1]), dim=1)
        return curve(curve.project(noisy, anchor), anchor)[:, 0]
