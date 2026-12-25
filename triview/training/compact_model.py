# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Learn state transitions and physical sensors for terrain-aware motion tracking."""

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import nn

from .contact_impulse import CONTACT_PARAMETER_DIM, SIDE_FEATURE_DIM, SIDE_PARAMETER_DIM, solve_contact_impulse
from .execution import run_mlp
from .rotations import yaw_mat
from .state import PhysicalState, integrate_state, invariant_features
from .world_model import RunningNorm, mlp


# Threshold on the substep contact score for the Newton sensor clock only.
SENSOR_CONTACT_THRESHOLD = .2


@dataclass(frozen=True)
class CompactModelConfig:
    physics_dim: int
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    height_shape: tuple[int, int, int] = (1, 16, 16)
    physical_sensor_dim: int = 6
    contact_impulse: bool = False
    side_contact: bool = False
    force_calibration: float = 0.
    event_touchdown: bool = False
    foot_velocity_coef: float = 0.
    contact_phase_coef: float = 0.
    stumble_coef: float = 0.

    def __post_init__(self):
        weights = (self.foot_velocity_coef, self.contact_phase_coef, self.stumble_coef)
        if not all(0. <= w < float("inf") for w in weights):
            raise ValueError("Invalid contact supervision weight")
        if (self.event_touchdown or any(weights)) and not self.side_contact:
            raise ValueError("Contact supervision requires the support and side impulse model")


class CompactPrediction(NamedTuple):
    state: PhysicalState
    physical: torch.Tensor
    hidden: torch.Tensor
    total_contact_force: torch.Tensor | None = None
    load_logits: torch.Tensor | None = None
    normal_contact_force: torch.Tensor | None = None
    any_contact_logits: torch.Tensor | None = None
    substep_contact: torch.Tensor | None = None
    substep_wrench: torch.Tensor | None = None
    wrench_by_source: torch.Tensor | None = None
    support_norm: torch.Tensor | None = None


class CompactEventPrediction(NamedTuple):
    contact: torch.Tensor
    contact_logits: torch.Tensor
    timers: torch.Tensor


class CompactWorldModel(nn.Module):
    """Predict state increments, force measurements and timers.

    The terrain grid is looked up by the caller at each state. Reference
    trajectories and task rewards are computed outside the dynamics model.
    """

    def __init__(self, config, contact_joint_mask=None):
        super().__init__()
        self.config = config
        if config.height_shape != (1, 16, 16) or config.physical_sensor_dim < 6:
            raise ValueError("Expected the height grid and two three-axis foot forces")
        self.uses_contact_impulse = config.contact_impulse
        self.uses_side_contact = config.side_contact
        if self.uses_side_contact and not self.uses_contact_impulse:
            raise ValueError("Side contacts require the TGI impulse model")
        self.contact_terrain_dim = 2 * (1 + 5 * 3) + (SIDE_FEATURE_DIM if self.uses_side_contact else 0)
        self.contact_parameter_dim = CONTACT_PARAMETER_DIM + (SIDE_PARAMETER_DIM if self.uses_side_contact else 0)
        self.input_dim = 71 + 29 + config.physics_dim + 256
        if self.uses_contact_impulse:
            if contact_joint_mask is None or contact_joint_mask.shape != (2, 29):
                raise ValueError("The TGI impulse model needs a 2×29 sole Jacobian mask")
            self.input_dim += 29 + self.contact_terrain_dim
            self.register_buffer("contact_joint_mask", contact_joint_mask.clone(), persistent=False)
        width = config.hidden_dims[-1]
        self.trunk = mlp(self.input_dim, list(config.hidden_dims), 1, nn.SiLU, True)[:-1]
        self.state_head = nn.Linear(width, 70)
        # The measured foot normals supervise the shared contact model. Only the remaining
        # sensor channels are predicted by the auxiliary head.
        self.learned_sensor_start = 6 if self.uses_contact_impulse else 0
        auxiliary_dim = config.physical_sensor_dim - self.learned_sensor_start
        self.physical_head = nn.Linear(width, auxiliary_dim) if auxiliary_dim else None
        self.timer_head = nn.Linear(width + 10, 8)
        heads = [self.state_head, self.timer_head]
        if self.physical_head is not None:
            heads.append(self.physical_head)
        if self.uses_contact_impulse:
            self.contact_head = nn.Linear(width, 2 * self.contact_parameter_dim)
            self.response_head = nn.Linear(width, 70 * (6 + 29))
            heads.extend((self.contact_head, self.response_head))
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.input_norm = RunningNorm(self.input_dim)
        self.increment_norm = RunningNorm(70, eps=1e-4)
        self.physical_norm = RunningNorm(auxiliary_dim, eps=1e-4) if auxiliary_dim else None
        self.timer_norm = RunningNorm(8, eps=1e-4)
        self.register_buffer(
            "state_error_floor",
            torch.tensor([0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3 + [0.003] * 29 + [0.05] * 29),
        )

    def get_extra_state(self):
        return asdict(self.config)

    def set_extra_state(self, state):
        # Historical weights must retain the continuous v18 objective on replay.
        state = asdict(CompactModelConfig(**state))
        if state != self.get_extra_state():
            raise ValueError("Grounded dynamics configuration differs")

    def inputs(self, state, geometry, action, physics, previous_action=None, foot_terrain=None):
        batch = state.position.shape[:-1]
        if geometry.shape != (*batch, *self.config.height_shape):
            raise ValueError("Dynamics expects a single-channel raw height map")
        if physics.shape != (*batch, self.config.physics_dim) or action.shape != (*batch, 29):
            raise ValueError("Compact dynamics input mismatch")
        features = (invariant_features(state), action, physics, geometry.flatten(-3))
        if self.uses_contact_impulse:
            if previous_action is None or previous_action.shape != action.shape:
                raise ValueError("The TGI impulse model needs the previous joint target")
            if foot_terrain is None or foot_terrain.shape != (*batch, self.contact_terrain_dim):
                raise ValueError("The TGI impulse model needs the per-sole terrain features")
            features = (*features, previous_action, foot_terrain)
        return torch.cat(features, -1)

    def forward(self, state, geometry, action, physics, previous_action=None, contact_geometry=None, *, friction=None):
        foot_terrain = contact_geometry.terrain_features if self.uses_contact_impulse else None
        features = self.inputs(state, geometry, action, physics, previous_action, foot_terrain)
        hidden = run_mlp(self.trunk, self.input_norm(features))
        increment = run_mlp(self.state_head, hidden)
        physical = (self.physical_norm.denormalize(run_mlp(self.physical_head, hidden))
                    if self.physical_head is not None else hidden[..., :0])
        if self.uses_contact_impulse:
            parameters = run_mlp(self.contact_head, hidden).unflatten(-1, (2, self.contact_parameter_dim))
            side = parameters[..., CONTACT_PARAMETER_DIM:] if self.uses_side_contact else None
            contact = solve_contact_impulse(
                state,
                contact_geometry,
                increment,
                parameters[..., :CONTACT_PARAMETER_DIM],
                run_mlp(self.response_head, hidden).unflatten(-1, (70, 35)),
                self.contact_joint_mask,
                side_parameters=side,
                friction_coefficient=friction,
            )
            following = integrate_state(state, self.increment_norm.denormalize(contact.normalized_increment))
            return CompactPrediction(following, physical, hidden, contact.force, contact.contact_logits,
                                     contact.normal_force, contact.any_contact_logits,
                                     contact.substep_contact if self.config.event_touchdown or self.config.contact_phase_coef else None)
        following = integrate_state(state, self.increment_norm.denormalize(increment))
        return CompactPrediction(following, physical, hidden)

    @staticmethod
    def foot_forces(prediction):
        if prediction.normal_contact_force is not None:
            return prediction.normal_contact_force
        local = prediction.physical[..., :6].unflatten(-1, (2, 3))
        return (yaw_mat(prediction.state.rotation)[..., None, :, :] @ local.unsqueeze(-1)).squeeze(-1)

    def events(self, prediction, previous_timers):
        # Keep the force-to-confidence mapping for sidecar rewards.
        # Its source is the projected TGI force on the impulse path.
        normal_force = prediction.normal_contact_force
        if normal_force is None:
            normal_force = prediction.physical[..., :6].unflatten(-1, (2, 3))
        force = normal_force.norm(dim=-1)
        logits = (force - 15.0) / 5.0
        floor = torch.full((), -3., device=force.device, dtype=force.dtype).sigmoid()
        contact = ((logits.sigmoid() - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        prior = self.timer_norm(previous_timers)
        value = run_mlp(self.timer_head, torch.cat((prediction.hidden, prior, contact), -1))
        timers = self.timer_norm.denormalize(value).clamp(0.0, 20.0)
        return CompactEventPrediction(contact, logits, timers)


def height_features(height):
    """Add a channel axis without resampling the terrain grid."""
    if height.ndim < 3 or height.shape[-2:] != (16, 16):
        raise ValueError("Expected raw (...,16,16) height map")
    return height.unsqueeze(-3)
