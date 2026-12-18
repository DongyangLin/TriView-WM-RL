# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Original SONIC input assembly with compact external references and xi."""
import torch
from .reference import TeacherFInputProvider
from .rotations import quat_to_mat, yaw_mat

class CompactInputProvider(TeacherFInputProvider):
    def __init__(self,layout,physics_codec,physics,noise=None,*,body_names=None):
        super().__init__(None,physics_codec.default_position,physics_codec.default_velocity,noise=noise)
        self.compact_layout=layout;self.codec=physics_codec;self.physics=physics
        self.foot_query_indices = None
        if body_names is not None:
            self.foot_query_indices = tuple(body_names.index(name) for name in (
                "left_ankle_roll_link", "right_ankle_roll_link", "torso_link", "pelvis",
            ))

    def foot_query(self, state, bodies):
        """Teacher F's seven uncorrupted FootQ inputs from real or predicted state."""
        if self.foot_query_indices is None:
            raise ValueError("FootQ requires the ordered G1 body names")
        left, right, torso, pelvis = self.foot_query_indices
        delta = bodies.position[..., [left, right], :] - bodies.position[..., torso:torso+1, :]
        heading = yaw_mat(bodies.rotation[..., torso, :, :]).transpose(-1, -2)
        foot_xy = (heading[..., None, :, :] @ delta.unsqueeze(-1)).squeeze(-1)[..., :2]
        root_inverse = state.rotation.transpose(-1, -2)
        linear = (root_inverse @ bodies.linear_velocity[..., pelvis, :, None]).squeeze(-1)
        angular = (root_inverse @ state.angular_velocity.unsqueeze(-1)).squeeze(-1)
        return torch.cat((foot_xy.flatten(-2), linear[..., :2], angular[..., 2:3]), -1)
    def proprio(self,state,previous_action,physics=None):
        xi=self.physics if physics is None else physics
        defaults=self.codec.defaults(xi)
        return super().proprio(state,previous_action,joint_defaults=defaults)
    def motion_reference(self,state,context,add_noise=True):
        c=self.compact_layout.context(context)
        relative=state.rotation.transpose(-1,-2)[...,None,:,:]@quat_to_mat(c['future_root_quaternion'])
        value=torch.cat((c['future_joint_reference'],relative[...,:,:2].flatten(-2)),-1)
        return self.noise.reference(value) if self.noise is not None and add_noise else value
    def actor_proprio(self,state,memory):
        previous=self.compact_layout.memory(memory)['previous_action']
        return self.proprio(state,previous)
