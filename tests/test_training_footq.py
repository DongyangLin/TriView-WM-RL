"""Regression tests for the residual policy in imagined rollouts."""

from types import SimpleNamespace

import torch

from triview.training.compact_provider import CompactInputProvider
from triview.training.kinematics import BodyState
from triview.training.state import PhysicalState


def test_footq_queries_use_torso_yaw_and_pelvis_frame_velocity():
    rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    state = PhysicalState(torch.zeros(1, 3), rotation, torch.zeros(1, 3),
                          torch.tensor([[0.0, 0.0, 4.0]]), torch.zeros(1, 29), torch.zeros(1, 29))
    positions = torch.tensor([[[1.0, 2.0, 1.0], [2.0, 3.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.5]]],
                             requires_grad=True)
    velocities = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 3.0, 0.0]]])
    bodies = BodyState(positions, rotation[:, None].expand(-1, 4, -1, -1),
                       velocities, torch.zeros_like(velocities))
    defaults = SimpleNamespace(default_position=state.joint_position, default_velocity=state.joint_velocity)
    provider = CompactInputProvider(None, defaults, None, body_names=(
        "torso_link", "left_ankle_roll_link", "right_ankle_roll_link", "pelvis",
    ))
    query = provider.foot_query(state, bodies)
    torch.testing.assert_close(query, torch.tensor([[1.0, -1.0, 0.0, 1.0, 3.0, -2.0, 4.0]]))
    query.square().sum().backward()
    assert positions.grad.abs().sum() > 0
