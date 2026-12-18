# Copyright (c) 2026 ETH Zurich
# SPDX-License-Identifier: MIT
# Adapted from Terrain-Grounded Imagination (37720444), see TGI_LICENSE.
"""Terrain-gated sole wrenches in the Teacher's normalized state increment."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .rotations import yaw_mat
from .state import PhysicalState


CONTACT_PARAMETER_DIM = 7
SIDE_PARAMETER_DIM = 4
SIDE_FEATURE_DIM = 8
SIDE_GATE_EPS, SIDE_GATE_TAU, SIDE_GATE_RANGE = .003, .006, .015
GATE_EPS, GATE_TAU = 0.04, 0.01
FORCE_UNIT, FRICTION = 100.0, 1.0
MOMENT_ARMS = (0.04, 0.093, 0.02)  # sole half-width, half-length, torsional arm (m)
GENERALIZED_FORCE_UNITS = (350.0, 100.0, 50.0)  # N, Nm, Nm


class ContactPatch(NamedTuple):
    gap: torch.Tensor  # [..., foot, substep]
    normal: torch.Tensor  # [..., foot, substep, 3], outward world normal
    point: torch.Tensor  # [..., foot, substep, 3], application point
    valid: torch.Tensor  # [..., foot, substep]


class ContactGeometry(NamedTuple):
    gap: torch.Tensor  # [..., 2], sole site z minus highest terrain under the sole
    normal: torch.Tensor  # [..., 2, 3], world
    point: torch.Tensor  # [..., 2, 3], world sole site
    foot_rotation: torch.Tensor  # [..., 2, 3, 3], sole to world
    hinge_axis: torch.Tensor  # [..., 29, 3], world, canonical joint order
    hinge_origin: torch.Tensor  # [..., 29, 3], world, canonical joint order
    terrain_features: torch.Tensor | None = None  # two clearances and two 5x3 patches
    valid: torch.Tensor | None = None
    support: ContactPatch | None = None
    side: ContactPatch | None = None


class ContactImpulse(NamedTuple):
    normalized_increment: torch.Tensor  # [..., 70]
    contact_logits: torch.Tensor  # [..., 2], including the terrain gate
    force: torch.Tensor  # [..., 2, 3], world force on each sole
    load_probability: torch.Tensor  # [..., 2], support at the last substep
    normal_force: torch.Tensor  # [..., 2, 3], last substep normal resultant
    any_contact_logits: torch.Tensor  # [..., 2], support or side at the last substep
    substep_contact: torch.Tensor  # [..., 2, decimation], support or side, chronological


def _contact_force(patch, parameters, tangent, gate_offset, gate_scale, friction_coefficient, *, gate_range=None):
    gate = torch.sigmoid((gate_offset - patch.gap) / gate_scale)
    if gate_range is not None:
        tail = torch.full_like(gate, (gate_offset - gate_range) / gate_scale).sigmoid()
        gate = ((gate - tail) / (1. - tail)).clamp_min(0.)
    gate = gate * patch.valid
    load = gate * torch.sigmoid(parameters[..., 0, None])
    magnitude = load * F.softplus(parameters[..., 1, None]) * FORCE_UNIT
    normal_force = magnitude[..., None] * patch.normal
    tangent_norm = torch.sqrt(tangent.square().sum(-1, keepdim=True) + 1e-8)
    friction = friction_coefficient * magnitude[..., None] * torch.tanh(tangent_norm) * tangent / tangent_norm
    return normal_force + friction, normal_force, load, magnitude


def solve_contact_impulse(
    state: PhysicalState,
    geometry: ContactGeometry,
    free: torch.Tensor,
    contact_parameters: torch.Tensor,
    response: torch.Tensor,
    joint_mask: torch.Tensor,
    side_parameters: torch.Tensor | None = None,
    friction_coefficient: torch.Tensor | None = None,
) -> ContactImpulse:
    """Apply ``free + B @ J.T @ W`` in normalized state-increment space.

    The learned parameters per sole encode load, normal magnitude, two tangential
    components, and three moment components. The learned response maps normalized
    generalized force into 70 state increments. Its columns are base force,
    base moment, then the 29 joint torques in the state order.
    """
    gap, normal, point, foot_rotation, hinge_axis, hinge_origin = geometry[:6]
    support = geometry.support
    if support is None:
        support = ContactPatch(gap.unsqueeze(-1), normal.unsqueeze(-2), point.unsqueeze(-2),
                               torch.ones_like(gap.unsqueeze(-1), dtype=torch.bool))
    tangent_yaw = F.pad(contact_parameters[..., 2:4], (0, 1))
    tangent = (yaw_mat(state.rotation).unsqueeze(-3) @ tangent_yaw.unsqueeze(-1)).squeeze(-1).unsqueeze(-2)
    tangent = tangent - (tangent * support.normal).sum(-1, keepdim=True) * support.normal
    mu = FRICTION if friction_coefficient is None else friction_coefficient[..., None, None, None]
    force, normal_force, support_load, magnitude = _contact_force(
        support, contact_parameters, tangent, GATE_EPS, GATE_TAU, mu,
    )
    local_moment = magnitude[..., None] * torch.stack([torch.full_like(magnitude, arm) for arm in MOMENT_ARMS], -1) * torch.tanh(contact_parameters[..., None, 4:7])
    moment = (foot_rotation.unsqueeze(-3) @ local_moment.unsqueeze(-1)).squeeze(-1)
    moment = moment + torch.cross(support.point - point.unsqueeze(-2), force, dim=-1)
    any_load = support_load

    if side_parameters is not None:
        side = geometry.side
        # Side friction spans both the horizontal and vertical tangents to the wall.
        up = torch.zeros_like(side.normal)
        up[..., 2] = 1.
        lateral = F.normalize(torch.cross(up, side.normal, dim=-1), dim=-1)
        vertical = torch.cross(side.normal, lateral, dim=-1)
        tangent = side_parameters[..., 2, None, None] * lateral + side_parameters[..., 3, None, None] * vertical
        side_force, side_normal, side_load, _ = _contact_force(
            side, side_parameters, tangent, SIDE_GATE_EPS, SIDE_GATE_TAU, mu, gate_range=SIDE_GATE_RANGE,
        )
        moment = moment + torch.cross(side.point - point.unsqueeze(-2), side_force, dim=-1)
        force = force + side_force
        normal_force = normal_force + side_normal
        any_load = 1. - (1. - support_load) * (1. - side_load)

    # Combine the phase wrenches about the same sole point before applying its source Jacobian.
    # Averaging here produces a control-interval wrench, while the reward reads the last sample.
    force = force.mean(-2)
    moment = moment.mean(-2)
    base_force = force.sum(-2)
    base_moment = (torch.cross(point - state.position.unsqueeze(-2), force, dim=-1) + moment).sum(-2)
    lever = point.unsqueeze(-2) - hinge_origin.unsqueeze(-3)
    joint_moment = torch.cross(lever, force.unsqueeze(-2).expand_as(lever), dim=-1) + moment.unsqueeze(-2)
    torque = ((hinge_axis.unsqueeze(-3) * joint_moment).sum(-1) * joint_mask).sum(-2)
    world_to_base = state.rotation.transpose(-1, -2)
    force_unit, moment_unit, torque_unit = GENERALIZED_FORCE_UNITS
    generalized_wrench = torch.cat(
        (
            (world_to_base @ base_force.unsqueeze(-1)).squeeze(-1) / force_unit,
            (world_to_base @ base_moment.unsqueeze(-1)).squeeze(-1) / moment_unit,
            torque / torque_unit,
        ),
        dim=-1,
    )
    normalized_increment = free + (response @ generalized_wrench.unsqueeze(-1)).squeeze(-1)
    load = support_load[..., -1]
    return ContactImpulse(normalized_increment, torch.logit(load, eps=1e-5), force, load,
                          normal_force[..., -1, :], torch.logit(any_load[..., -1], eps=1e-5), any_load)
