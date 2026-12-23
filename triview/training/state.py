# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# Adapted from supermimic_vibed a1508d42 mdp.py / networks.py.
# See SUPERMIMIC_LICENSE in this directory.
"""G1 physical state and frame-local integration, independent of simulator APIs.

State = pelvis-link position, orientation, world linear/angular velocity,
joint positions and velocities. All joint/action tensors use the runner's
explicitly aligned 29-DOF order. Velocities are at the pelvis link origin,
not at the articulation COM. Units: m, rad, s. The runner converts as needed.
"""

from typing import NamedTuple

import torch

from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, so3_exp, so3_log, yaw_mat

NUM_JOINTS = 29
STATE_DIM = 71  # quaternion serialization
INVARIANT_DIM = 71
INCREMENT_DIM = 70


class PhysicalState(NamedTuple):
    position: torch.Tensor
    rotation: torch.Tensor
    linear_velocity: torch.Tensor
    angular_velocity: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor


def select_lanes(mask, value, fallback):
    return torch.where(mask.reshape(*mask.shape, *([1] * (value.ndim - mask.ndim))), value, fallback)


def state_is_valid(state):
    valid = torch.ones_like(state.position[..., 0], dtype=torch.bool)
    for value in state:
        valid = valid & (torch.isfinite(value) & (value.abs() <= 1.e4)).flatten(valid.ndim).all(-1)
    return valid


def flatten_state(state: PhysicalState) -> torch.Tensor:
    p, R, v, w, q, qd = state
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(value: torch.Tensor) -> PhysicalState:
    if value.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected {STATE_DIM}-D physical state, got {value.shape}")
    return PhysicalState(value[..., :3], quat_to_mat(value[..., 3:7]), value[..., 7:10],
                         value[..., 10:13], value[..., 13:42], value[..., 42:71])


def invariant_features(state: PhysicalState) -> torch.Tensor:
    """Remove global XY/heading; retain height, tilt, body velocities and joints."""
    p, R, v, w, q, qd = state
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat((p[..., 2:3], mat_to_6d(H.transpose(-1, -2) @ R),
                      (Rt @ v.unsqueeze(-1)).squeeze(-1),
                      (Rt @ w.unsqueeze(-1)).squeeze(-1), q, qd), -1)


def local_state_difference(reference: PhysicalState, target: PhysicalState) -> torch.Tensor:
    """Targets/errors in order dp, dtheta, dv, dw, dq, dqd (70 dimensions)."""
    p, R, v, w, q, qd = reference
    p1, R1, v1, w1, q1, qd1 = target
    Ht, Rt = yaw_mat(R).transpose(-1, -2), R.transpose(-1, -2)
    return torch.cat(((Ht @ (p1 - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ R1),
                      (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                      (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1), q1 - q, qd1 - qd), -1)


def integrate_state(state: PhysicalState, increment: torch.Tensor) -> PhysicalState:
    """Integrate per-control-step increments; do not multiply by dt again."""
    p, R, v, w, q, qd = state
    dp, dth, dv, dw, dq, dqd = increment.split((3, 3, 3, 3, 29, 29), -1)
    return PhysicalState(p + (yaw_mat(R) @ dp.unsqueeze(-1)).squeeze(-1),
                         R @ so3_exp(dth),
                         v + (R @ dv.unsqueeze(-1)).squeeze(-1),
                         w + (R @ dw.unsqueeze(-1)).squeeze(-1), q + dq, qd + dqd)


def velocity_increment(before: PhysicalState, after: PhysicalState, rotation: torch.Tensor) -> torch.Tensor:
    """Express a measured velocity change in the integrator's current base frame."""
    local = rotation.transpose(-1, -2)
    return torch.cat((
        (local @ (after.linear_velocity - before.linear_velocity).unsqueeze(-1)).squeeze(-1),
        (local @ (after.angular_velocity - before.angular_velocity).unsqueeze(-1)).squeeze(-1),
        after.joint_velocity - before.joint_velocity,
    ), -1)


def integrate_velocity(state: PhysicalState, increment: torch.Tensor, substeps: int, physics_dt: float,
                       *, trapezoid=False) -> PhysicalState:
    """Integrate one control interval assuming constant acceleration over semi-implicit substeps."""
    p, rotation, v, w, q, qd = state
    dv, dw, dqd = increment.split((3, 3, NUM_JOINTS), -1)
    dv = (rotation @ dv.unsqueeze(-1)).squeeze(-1)
    dw = (rotation @ dw.unsqueeze(-1)).squeeze(-1)
    dt = substeps * physics_dt
    c = .5 if trapezoid else (substeps + 1) / (2 * substeps)
    return PhysicalState(p + (v + c * dv) * dt, so3_exp((w + c * dw) * dt) @ rotation,
                         v + dv, w + dw, q + (qd + c * dqd) * dt, qd + dqd)
