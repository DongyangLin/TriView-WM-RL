"""TriView V1. Only the belief filter, proprioception and reward networks ship."""

from dataclasses import dataclass
from typing import NamedTuple
import torch
from torch import nn

from triview.training.compact_model import CompactEventPrediction, CompactPrediction
from triview.training.rotations import yaw_mat
from triview.training.state import PhysicalState, integrate_velocity, invariant_features, select_lanes, state_is_valid
from . import command, vision
from .mechanics import CONTACT_DIM, contact_features
from .model import BeliefFilter, _head, normal
from .reconstruction import reconstruct


@dataclass(frozen=True)
class V1Config:
    regions: tuple[str, ...]
    feet: tuple[int, int]
    undesired: tuple[int, ...]
    ankle_dim: int
    forecast_steps: int = 1
    chunk_consistency: float = 0.
    view_kl: float = 0.1
    frame_skip: int = 5
    continuity_coef: float = 1.0e-4
    acceleration_coef: float = 1.0e-7
    nominal_coef: float = 0.
    wm_recursive_coef: float = 0.
    memory_dim: int = 192
    latent_dim: int = 48
    substeps: int = 0  # absent on V4–V8 checkpoints
    physics_dt: float = 0.
    student_depth: bool = False
    stumble_coef: float | None = None  # None preserves pre-v1.11 contact semantics
    action_value: bool = False
    contact_pairs: tuple[bool, ...] = (True, True, True, False)
    event_touchdown = True
    switch_guard = False

    @property
    def action_chunk(self):
        return self.forecast_steps > 1


class RewardHead(nn.Module):
    def __init__(self, cfg, outputs=3):
        super().__init__()
        self.command = command.encoder()
        width = 2 * (cfg.memory_dim + cfg.latent_dim) + 29 + 64
        self.net = nn.Sequential(
            nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, outputs)
        )

    def forward(self, before, action, after, reference):
        return self.net(torch.cat((*before, action / 3.0, *after, self.command(reference)), -1))


class ActionValueHead(RewardHead):
    def __init__(self, cfg):
        super().__init__(cfg, 1)

    def forward(self, before, action, after, reference):
        return super().forward(before, action, after, reference).squeeze(-1)


class VisualBelief(NamedTuple):
    memory: torch.Tensor
    latent: torch.Tensor
    visual: torch.Tensor


class SensorModel(BeliefFilter):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.proprio_head = _head(cfg.memory_dim, 192, 67)
        self.register_buffer(
            "units", torch.tensor([2.0] * 3 + [3.0] * 3 + [1.0] * 29 + [8.0] * 29 + [1.0] * 3)
        )
        if cfg.action_value:
            self.value = ActionValueHead(cfg)
        else:
            self.reward = RewardHead(cfg)
        self.visual = vision.encoder() if cfg.student_depth else None
        if cfg.student_depth:
            self.posterior_head = _head(cfg.memory_dim + 93 + vision.FEATURES, cfg.memory_dim, 2 * cfg.latent_dim)
            self.scale = torch.cat((self.scale[:93], torch.ones(vision.FEATURES)))

    def encode(self, stacks):
        return self.visual(stacks.reshape(-1, 10, 18, 32)).reshape(*stacks.shape[:-3], vision.FEATURES)

    def observe(self, memory, proprio, depth):
        if self.visual is None:
            return super().observe(memory, proprio, depth)
        features = self.encode(depth) if depth.ndim == 4 else depth
        q = self.posterior(memory, torch.cat((proprio, features), -1))
        return VisualBelief(memory, q.mean, features)

    def burn_in(self, sensor_history, executed, steps, initial=None, frames=None, phase=None, delay=None):
        if frames is None:
            return super().burn_in(sensor_history, executed, steps, initial)
        # Prefix frames are oldest first and padded with this episode's first sample.
        # Encode once per camera frame, sharing the result between adjacent controls.
        n = frames.shape[1] - vision.HISTORY + 1
        offsets = torch.arange(n, device=phase.device)
        index = vision.indices(delay)[:, None] + offsets[None, :, None]
        stacks = frames[torch.arange(len(frames), device=phase.device)[:, None, None], index]
        split = max(0, n - 6)
        with torch.no_grad():
            early = self.encode(stacks[:, :split]) if split else None
        features = self.encode(stacks[:, split:])
        if split:
            features = torch.cat((early, features), 1)
        age = torch.arange(sensor_history.shape[1] - 1, -1, -1, device=phase.device)
        index = n - 1 - (age + 1 - phase[:, None]) // 2
        obs = torch.cat((sensor_history, features.gather(1, index[..., None].expand(-1, -1, vision.FEATURES))), -1)
        return super().burn_in(obs, executed, steps, initial)

    def proprio(self, memory):
        return self.proprio_head(memory) * self.units


class BodyContact(nn.Module):
    """Per collision body: logit, mean force/moment, last normal, peak, four clock logits."""

    def __init__(self, cfg):
        super().__init__()
        self.embedding = nn.Embedding(len(cfg.regions), 32)
        self.net = nn.Sequential(
            nn.Linear(cfg.memory_dim + 32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 15)
        )
        self.register_buffer(
            "units", torch.tensor([1.0] + [200.0] * 3 + [20.0] * 3 + [200.0] * 4 + [1.0] * 4)
        )

    def forward(self, memory):
        regions = self.embedding.weight
        x = memory.unsqueeze(-2).expand(*memory.shape[:-1], len(regions), -1)
        return self.net(torch.cat((x, regions.expand(*x.shape[:-1], -1)), -1)) * self.units


class DynamicsResult(NamedTuple):
    state: PhysicalState
    increment: torch.Tensor
    contact: torch.Tensor
    ankle: torch.Tensor
    valid: torch.Tensor


class ExplicitDynamics(nn.Module):
    """Privileged training-only transition. No recurrent or policy inputs."""

    def __init__(self, cfg):
        super().__init__()
        self.trunk = nn.Sequential(*(
            layer for width in (71 + 2 * 29 + 33 + 256 + CONTACT_DIM, 1024, 1024)
            for layer in (nn.Linear(width, 1024), nn.LayerNorm(1024), nn.SiLU())
        ))
        from .contact_decoder import ContactDecoder
        self.impulses = ContactDecoder(cfg) if cfg.action_value else None
        self.increment = nn.Linear(1024, 35)
        self.contact_projection = nn.Linear(1024, cfg.memory_dim)
        self.contact = BodyContact(cfg)
        self.ankle = _head(1024, 64, cfg.ankle_dim)

    def decode(self, x):
        return self.contact(self.contact_projection(x)), 100. * self.ankle(x)

    def forward(self, features):
        x = self.trunk(features)
        outputs = self.increment(x), *self.decode(x)
        return (*outputs, x) if self.impulses is not None else outputs


class KinematicRSSM(nn.Module):
    recurrent = v1 = True
    uses_contact_impulse = False

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.sensor = SensorModel(cfg)
        h = cfg.memory_dim
        self.privileged_head = _head(h + 71 + 33 + CONTACT_DIM + 29, 2 * h, 2 * cfg.latent_dim)
        self.register_buffer("state_scale", torch.tensor([1.0] * 7 + [3.0] * 6 + [1.0] * 29 + [8.0] * 29))
        self.depth = nn.Sequential(_head(h, 192, 576 if cfg.student_depth else 144), nn.Sigmoid())
        self.contact = BodyContact(cfg)
        self.ankle = _head(h, 64, cfg.ankle_dim)
        self.dynamics = ExplicitDynamics(cfg) if cfg.substeps else None
        self.register_buffer("feet", torch.tensor(cfg.feet))
        # Sensor rows with no collision geometry resolve to a constant zero.
        self.register_buffer("undesired", torch.tensor(cfg.undesired, dtype=torch.long))

    def privileged(self, memory, state, previous, normalized, geometry):
        x = (memory, invariant_features(state) / self.state_scale, normalized, geometry, previous / 3.0)
        return normal(self.privileged_head(torch.cat(x, -1)))

    def predict_increment(self, state, previous_action, action, xi, task, observation=None):
        if observation is None:
            observation = task.terrain_contact_observation(state, xi)
        _, height, valid, frame = observation
        features = torch.cat((invariant_features(state) / self.state_scale, previous_action / 3., action / 3.,
                              task.physics.normalize(xi), height.flatten(1), contact_features(frame)), -1)
        valid = valid & frame.valid & torch.isfinite(features).all(-1)
        hidden = self.dynamics.trunk(select_lanes(valid, features, 0.))
        delta = self.dynamics.increment(hidden)
        valid = valid & torch.isfinite(delta).all(-1)
        return hidden, select_lanes(valid, delta, 0.), valid

    def integrate(self, state, delta, valid):
        new = integrate_velocity(state, delta, self.config.substeps, self.config.physics_dt)
        valid = valid & state_is_valid(new)
        new = PhysicalState(*(select_lanes(valid, x, old.detach()) for x, old in zip(new, state)))
        return new, valid

    def decode_dynamics(self, task, state, new, xi, hidden, delta, valid):
        contact, ankle = self.dynamics.decode(hidden)
        valid = valid & torch.isfinite(contact).flatten(1).all(-1) & torch.isfinite(ankle).all(-1)
        if self.dynamics.impulses is not None:
            from .contact_decoder import replace_normal
            force, ok = self.dynamics.impulses(task, state, new, xi, hidden, delta, self.feet)
            valid = valid & ok
            contact = replace_normal(contact, self.feet, select_lanes(valid, force, 0.), new.rotation)
        return select_lanes(valid, contact, 0.), select_lanes(valid, ankle, 0.), valid

    def response_increment(self, state, previous, action, xi, task, observation):
        hidden, delta, valid = self.predict_increment(state, previous, action, xi, task, observation)
        # Response targets see only velocity. Preserve every rejection test, including
        # bad ankle/contact outputs and nonfinite last-substep impulse witnesses.
        with torch.no_grad():
            new, valid = self.integrate(state, delta, valid)
            _, _, valid = self.decode_dynamics(task, state, new, xi, hidden, delta, valid)
        return delta, valid

    def dynamics_step(self, state, previous_action, action, xi, task, *, observation=None):
        hidden, delta, valid = self.predict_increment(state, previous_action, action, xi, task, observation)
        new, valid = self.integrate(state, delta, valid)
        contact, ankle, valid = self.decode_dynamics(task, state, new, xi, hidden, delta, valid)
        new = PhysicalState(*(select_lanes(valid, x, old.detach()) for x, old in zip(new, state)))
        return DynamicsResult(new, delta, contact, ankle, valid)

    def forward(self, belief, state, action, xi, task):
        if self.dynamics is not None:
            raise ValueError("V9 requires dynamics_step with the previous executed action")
        h = self.sensor.advance(belief, action)
        new = reconstruct(state, self.sensor.proprio(h), task.physics.defaults(xi))
        return self.prediction(new, h, self.contact(h), 100. * self.ankle(h))

    def prediction(self, new, h, contact, ankle):
        feet = contact.index_select(1, self.feet)
        normal_w = (yaw_mat(new.rotation)[:, None] @ feet[..., 7:10, None]).squeeze(-1)
        peaks = torch.nn.functional.pad(contact[..., 10], (0, 1)).index_select(1, self.undesired)
        physical = torch.cat((peaks, ankle), -1)
        return CompactPrediction(
            new,
            physical,
            h,
            load_logits=feet[..., 0],
            normal_contact_force=normal_w,
            substep_contact=feet[..., 11:].sigmoid(),
        )

    @staticmethod
    def foot_forces(prediction):
        return prediction.normal_contact_force

    @staticmethod
    def events(prediction, previous_timers):
        logits = (prediction.normal_contact_force.norm(dim=-1) - 15.0) / 5.0
        floor = 0.04742587317756678
        confidence = ((logits.sigmoid() - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        # TrackingTask advances the clocks from the four substep events.
        return CompactEventPrediction(confidence, logits, previous_timers)
