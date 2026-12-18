# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Live variable-length reference and original Teacher reset contracts."""
import importlib
from types import SimpleNamespace as NS

import torch

from test_world_model_teacher_native_rewards import package


def test_live_reference_bounds_future_layout_and_completion():
    cls = importlib.import_module(package()+".world_model_native_reference").TeacherFReferenceState
    ref = cls.__new__(cls)
    ref.device, ref.num_envs, ref.num_bodies = "cpu", 2, 1
    ref.motion_bank = object()
    ref.motion_ids = torch.tensor([2, 5])
    ref.motion_num_steps = torch.tensor([7, 1200])
    ref.motion_start_time_steps = torch.tensor([0, 195])
    ref.time_steps = torch.tensor([6, 3])
    ref.num_future_frames, ref.frame_skips = 10, 5
    def body(ids, frames):
        return (ids*10000+frames).float()[:, None, None].expand(-1, 1, 3)
    def joints(ids, frames):
        return (ids*10000+frames).float()[:, None].expand(-1, 29)
    ref.motion_lib = NS(get_body_pos_w=body, get_dof_pos=joints, get_dof_vel=lambda ids, f: -joints(ids, f))
    assert ref.future_time_steps[0].eq(6).all()
    assert ref.future_time_steps[1].tolist() == list(range(198, 244, 5))
    result = ref._raw("position", ref.future_time_steps)
    assert result.shape == (2, 10, 1, 3)
    assert result[0].eq(20006).all()
    flattened = ref.future_joint_reference.reshape(2, -1)
    assert flattened[0, :290].eq(20006).all()
    assert flattened[0, 290:].eq(-20006).all()
    ref.motion_lib.get_body_quat_w = lambda ids, t: torch.tensor([1., 0., 0., 0.]).expand(len(ids), 1, 4)
    ref.robot = NS(data=NS(root_link_pose_w=NS(torch=torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).repeat(2, 1))))
    ops = importlib.import_module(package()+".teacher_legacy_math")
    ref._ops = NS(quat_mul=ops.quat_mul, quat_inv=ops.quat_inv, get_heading_q=lambda q: q)
    ref.body_quat_relative_w = torch.empty(2, 1, 4)
    ref.advance_reference()
    assert ref.body_quat_relative_w[..., 0].eq(1).all()
    assert ref.motion_completed.tolist() == [True, False]
    assert ref.time_steps.tolist() == [6, 4]


def test_teacher_reset_noise_and_rotation_contract():
    motion = importlib.import_module(package()+".world_model_motion")
    cfg = motion.teacher_f_reset_noise()
    assert cfg["pose_range"]["x"] == (-.05, .05)
    assert cfg["joint_position_range"] == (-.1, .1)
    assert cfg["joint_velocity_range"] == (0., 0.)
    math = importlib.import_module(package()+".teacher_legacy_math")
    q = math.quat_from_euler_xyz(torch.zeros(2), torch.zeros(2), torch.tensor([0., torch.pi]))
    torch.testing.assert_close(q[0], torch.tensor([1., 0., 0., 0.]))
    torch.testing.assert_close(q[1].abs(), torch.tensor([0., 0., 0., 1.]), atol=1e-6, rtol=0)
