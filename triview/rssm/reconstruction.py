"""50 Hz pelvis-link kinematics. Velocities are at the link origin, in SI units."""

import torch
from triview.training.rotations import so3_exp
from triview.training.state import PhysicalState

DT = 0.02


def rotate(rotation, vector):
    return (rotation @ vector.unsqueeze(-1)).squeeze(-1)


def proprio_truth(state, defaults):
    inv = state.rotation.transpose(-1, -2)
    return torch.cat(
        (
            rotate(inv, state.linear_velocity),
            rotate(inv, state.angular_velocity),
            state.joint_position - defaults[..., 0, :],
            state.joint_velocity - defaults[..., 1, :],
            -state.rotation[..., 2, :],
        ),
        -1,
    )


def rotation_step(previous, gyro):
    return so3_exp((previous + gyro) * (0.5 * DT))


def reconstruct(state, proprio, defaults):
    linear, gyro, offsets, rates, _ = proprio.split((3, 3, 29, 29, 3), -1)
    omega = rotate(state.rotation.transpose(-1, -2), state.angular_velocity)
    rotation = state.rotation @ rotation_step(omega, gyro)
    velocity = rotate(rotation, linear)
    return PhysicalState(
        state.position + (state.linear_velocity + velocity) * (0.5 * DT),
        rotation,
        velocity,
        rotate(rotation, gyro),
        defaults[..., 0, :] + offsets,
        defaults[..., 1, :] + rates,
    )


def horizontal_speed(linear, gravity):
    vertical = torch.nn.functional.normalize(gravity, dim=-1)
    return (linear - (linear * vertical).sum(-1, keepdim=True) * vertical).norm(dim=-1)
