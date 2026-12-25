"""Residual policy and stateless deployment with feedback from the actuator."""

from typing import NamedTuple

import torch
from torch import nn

from triview.sonic.joint_residual import G1_29DOF_JOINT_ORDER, resolve_upper_waist_active_indices
from . import command, vision
from .model import Belief
from .reconstruction import DT
from .trajectory import Trajectory


class Decision(NamedTuple):
    action: torch.Tensor
    residual: torch.Tensor
    base_action: torch.Tensor
    residual_chunk: torch.Tensor
    nominal_chunk: torch.Tensor
    proposed: torch.Tensor
    raw_coefficients: torch.Tensor | None
    coefficients: torch.Tensor | None
    gradient: torch.Tensor | None
    fallback: torch.Tensor
    clipped: torch.Tensor


class TrajectoryActor(nn.Module):
    def __init__(self, cfg, trajectory, residual_head="absolute", *, legacy_absolute=False):
        super().__init__()
        if residual_head not in ("absolute", "quadratic"):
            raise ValueError("Unknown V1 residual head")
        self.config = trajectory
        self.chunk_size = trajectory.steps
        self.absolute = residual_head == "absolute"
        self.command = command.encoder()
        self.residual_history = not self.absolute or legacy_absolute
        width = 93 + 29 + 64 + cfg.memory_dim + cfg.latent_dim
        if cfg.student_depth:
            width += vision.FEATURES
        if self.residual_history:
            width += 58
        self.trunk = nn.Sequential(
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.nominal = nn.Linear(256, (self.chunk_size - 1) * 29) if self.chunk_size > 1 else None
        self.output = nn.Linear(256, 29 * (self.chunk_size if self.absolute else 2))
        self.trajectory = None if self.absolute else Trajectory(trajectory)
        for head in (self.output, self.nominal):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, sensor, belief, frame, reference, base, anchor=None, velocity=None):
        inputs = (frame / sensor.scale[:93], base / 3.0, self.command(reference), *belief)
        if self.residual_history:
            inputs += (anchor / self.config.residual_normalization_scale,
                       velocity * (DT / self.config.step_normalization_scale))
        features = self.trunk(torch.cat(inputs, -1))
        nominal = base[:, None]
        if self.nominal is not None:
            delta = self.nominal(features).reshape(-1, self.chunk_size - 1, 29)
            nominal = torch.cat((nominal, nominal + delta), 1)
        return nominal, self.output(features).reshape(len(base), -1, 29)


class ResidualActor(nn.Module):
    """Single-frame adapter. Base policy history and commands stay outside."""

    absolute = True
    residual_history = False
    chunk_size = 1
    nominal = trajectory = None

    def __init__(self, cfg, trajectory):
        super().__init__()
        self.config = trajectory
        widths = (458, *cfg.actor_hidden_dims)
        self.trunk = nn.Sequential(*(
            layer for a, b in zip(widths, widths[1:])
            for layer in (nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU())
        ))
        self.output = nn.Linear(widths[-1], 29)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def inputs(sensor, belief, frame, base):
        return torch.cat((frame / sensor.scale[:93], base / 3., *belief), -1)

    def predict(self, inputs):
        return self.output(self.trunk(inputs))

    def forward(self, sensor, belief, frame, base):
        return self.predict(self.inputs(sensor, belief, frame, base))


class HistoryActor(nn.Module):
    """Absolute residual on the same ten frames consumed by frozen SONIC."""

    absolute = True
    residual_history = False
    chunk_size = 1
    nominal = trajectory = None

    def __init__(self, cfg, trajectory):
        super().__init__()
        self.config = trajectory

        def branch(width, hidden=None):
            layers = [] if hidden is None else [nn.Linear(width, hidden), nn.SiLU()]
            return nn.Sequential(*layers, nn.Linear(hidden or width, 256), nn.LayerNorm(256), nn.SiLU())

        self.command = branch(640)
        self.perception = branch(cfg.memory_dim + cfg.latent_dim + vision.FEATURES, 384)
        self.base = branch(29)
        self.history = branch(930, 512)
        self.trunk = nn.Sequential(
            nn.Linear(1024, 2048), nn.SiLU(), nn.Linear(2048, 1024), nn.SiLU(), nn.Linear(1024, 1024), nn.SiLU()
        )
        self.output = nn.Linear(1024, 29)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, sensor, belief, history, reference, base):
        features = (
            self.command(reference.flatten(1)),
            self.perception(torch.cat(belief, -1)),
            self.base(base / 3.0),
            self.history((history / sensor.scale[:93]).flatten(1)),
        )
        return base[:, None], self.output(self.trunk(torch.cat(features, -1)))[:, None]


class TrajectoryPolicy(nn.Module):
    residual_scale = 1.0

    def __init__(self, base, cfg, trajectory, *, residual_head="absolute", consistency_target=None,
                 legacy_absolute=False):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.full_history = getattr(cfg, "actor_layout", None) == "four_branch_history10"
        self.command_free = getattr(cfg, "actor_layout", None) == "single_frame_no_command_458"
        if self.command_free:
            if residual_head != "absolute" or trajectory.steps != 1 or legacy_absolute:
                raise ValueError("The command-free Actor requires a single absolute residual")
            self.actor = ResidualActor(cfg, trajectory)
        elif self.full_history:
            if residual_head != "absolute" or trajectory.steps != 1 or legacy_absolute:
                raise ValueError("HistoryActor requires a single absolute residual")
            self.actor = HistoryActor(cfg, trajectory)
        else:
            self.actor = TrajectoryActor(cfg, trajectory, residual_head, legacy_absolute=legacy_absolute)
        self.rollout_regularization = self.actor.absolute and not legacy_absolute
        if consistency_target is None:
            consistency_target = "action" if self.actor.absolute else "residual"
        if consistency_target not in ("action", "residual"):
            raise ValueError("Unknown chunk consistency target")
        self.consistency_target = consistency_target
        self.feedback = False
        ids = resolve_upper_waist_active_indices(G1_29DOF_JOINT_ORDER)
        self.register_buffer("upper_waist_ids", torch.tensor(ids), persistent=False)

    def set_feedback(self, enabled):
        if enabled and self.actor.absolute:
            raise ValueError("Physical coefficient correction requires a quadratic policy")
        self.feedback = bool(enabled)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, history, reference, sensor, belief, anchor, velocity, score=None):
        base = self.base(history, reference)
        previous = (anchor, velocity) if self.actor.residual_history else ()
        proprio = history if self.full_history else history[:, -1]
        if self.command_free:
            nominal, raw = base[:, None], self.actor(sensor, belief, proprio, base)[:, None]
        else:
            nominal, raw = self.actor(sensor, belief, proprio, reference, base, *previous)
        clipped = base.new_zeros(len(base))
        fallback = clipped.bool()
        if self.actor.absolute:
            residual = raw[:, 0]
            return Decision(
                base + residual, residual, base, raw, nominal, residual,
                None, None, None, fallback, clipped,
            )
        curve = self.actor.trajectory
        coefficients = curve.project(raw, anchor)
        chunk = curve(coefficients, anchor)
        proposed = chunk[:, 0]
        gradient = torch.zeros_like(coefficients)
        if self.feedback:
            fixed = nominal.detach()
            coefficients, gradient, fallback, clipped = curve.correct(
                coefficients, anchor, lambda d: score(fixed + d, d)
            )
            chunk = curve(coefficients, anchor)
        residual = chunk[:, 0]
        return Decision(
            base + residual, residual, base, chunk, nominal, proposed, raw, coefficients, gradient, fallback, clipped
        )


class Controller(nn.Module):
    """Cache = posterior, SONIC history, previous base, last confirmed residual."""

    def __init__(self, sensor, policy):
        super().__init__()
        self.sensor, self.policy = sensor, policy
        policy.set_feedback(False)
        self.requires_grad_(False).eval()

    def initial(self, batch_size):
        zeros = self.sensor.scale.new_zeros
        return tuple(
            zeros((batch_size, *shape))
            for shape in ((self.sensor.memory_dim,), (self.sensor.latent_dim,), (10, 93), (29,), (29,))
        )

    def forward(self, h, z, history, base, last, executed, reset, observation, depth, reference):
        executed = torch.where(reset[:, None], 0.0, executed)
        anchor = torch.where(reset[:, None], 0.0, executed - base)
        velocity = torch.where(reset[:, None], 0.0, (anchor - last) / DT)
        frame = torch.cat((observation[:, :61], executed, observation[:, 61:]), -1)
        history = torch.where(
            reset[:, None, None], frame[:, None], torch.cat((history[:, 1:], frame[:, None]), 1)
        )
        memory = self.sensor.commit(Belief(h, z), executed, reset)
        belief = self.sensor.observe(memory, frame, depth)
        decision = self.policy(history, reference, self.sensor, belief, anchor, velocity)
        return decision.action, belief.memory, belief.latent, history, decision.base_action, anchor


class DepthController(Controller):
    """50 Hz input with an explicit fresh-image flag. Reset requires a first image."""

    def initial(self, batch_size):
        frames = self.sensor.scale.new_zeros(batch_size, vision.HISTORY, 18, 32)
        return (*super().initial(batch_size), frames)

    def forward(self, h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay):
        frames = vision.push(frames, vision.normalize(depth), fresh, reset)
        result = super().forward(h, z, history, base, last, executed, reset, observation,
                                 vision.visible(frames, delay), reference)
        return (*result, frames)
