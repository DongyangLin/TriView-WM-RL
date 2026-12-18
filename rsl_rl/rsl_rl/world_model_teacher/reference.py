# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Functional Teacher F proprio/history and G1 motion-reference assembly.

Only explicit tensor inputs. Future REAL endogenous observations are never
used to construct an imagined policy input; reference schedule is exogenous.
"""

import torch

from .reward_contract import CONTEXT_FIELDS, MEMORY_FIELDS
from .rotations import quat_to_mat


class TeacherFInputProvider:
    def __init__(self, layout, default_joint_position, default_joint_velocity=None, noise=None):
        self.layout, self.noise = layout, noise
        self.default_position = default_joint_position
        self.default_velocity = torch.zeros_like(default_joint_position) if default_joint_velocity is None else default_joint_velocity

    def proprio(self, state, previous_action, context=None, joint_defaults=None):
        default, velocity = self.default_position, self.default_velocity
        if joint_defaults is None and context is not None:
            joint_defaults = self.layout.unpack(context, CONTEXT_FIELDS)["joint_defaults"]
        if joint_defaults is not None:
            default, velocity = joint_defaults[...,0,:], joint_defaults[...,1,:]
        while default.ndim < state.joint_position.ndim:
            default, velocity = default.unsqueeze(-2), velocity.unsqueeze(-2)
        Rt = state.rotation.transpose(-1, -2)
        angular = (Rt @ state.angular_velocity.unsqueeze(-1)).squeeze(-1)
        down = torch.zeros_like(state.position)
        down[..., 2] = -1
        gravity = (Rt @ down.unsqueeze(-1)).squeeze(-1)
        value = torch.cat((angular, state.joint_position-default, state.joint_velocity-velocity, previous_action, gravity), -1)
        return self.noise.proprio(value) if self.noise is not None else value

    def motion_reference(self, state, context):
        fields = self.layout.unpack(context, CONTEXT_FIELDS)
        joint = fields["future_joint_reference"]
        reference_R = quat_to_mat(fields["future_reference"][..., 0, 3:7])
        relative_R = state.rotation.transpose(-1, -2).unsqueeze(-3) @ reference_R
        orientation = relative_R[..., :, :2].flatten(-2)
        if joint.shape[-2:] != (10, 58) or orientation.shape[-2:] != (10, 6):
            raise ValueError("Teacher F G1 encoder requires 10 reference frames")
        value = torch.cat((joint, orientation), -1)
        return self.noise.reference(value) if self.noise is not None else value

    def actor_proprio(self, state, memory, context):
        previous = self.layout.unpack(memory, MEMORY_FIELDS)["previous_action"]
        return self.proprio(state, previous, context)

    @staticmethod
    def append_history(history, frame):
        return torch.cat((history[..., 1:, :], frame.unsqueeze(-2)), -2)

    def advance_memory(self, memory, previous_memory):
        # Clock is known, not an output a policy may manipulate through WM error.
        fields = self.layout.unpack(memory, MEMORY_FIELDS)
        clock = self.layout.unpack(previous_memory, MEMORY_FIELDS)["episode_clock"]
        fields["episode_clock"] = torch.stack((clock[..., 0]+1, clock[..., 1], (clock[..., 2]-1).clamp_min(0)), -1)
        return torch.cat([fields[name].reshape(*memory.shape[:-1], -1) for name in MEMORY_FIELDS], -1)
