# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Native -> original Teacher tensor boundary (wxyz poses, COM velocities).

Scalar reward functions only see this view. No native ProxyArray/quaternion
convention is allowed to leak into their original Isaac2 tensor interface.
"""

import torch

from .teacher_legacy_math import quat_apply_inverse


TEACHER_CONTACT_HISTORY_LENGTH = 3


def tensor(value):
    return value if isinstance(value, torch.Tensor) else value.torch


def wxyz(value):
    return torch.cat((value[..., 3:], value[..., :3]), -1)


class TeacherDataView:
    __backend_name__ = None  # This view is explicitly converted to Teacher layout.

    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return tensor(getattr(self.native, name))

    @property
    def root_pos_w(self):
        return tensor(self.native.root_link_pose_w)[..., :3]

    @property
    def root_quat_w(self):
        return wxyz(tensor(self.native.root_link_pose_w)[..., 3:7])

    @property
    def root_lin_vel_w(self):
        return tensor(self.native.root_com_vel_w)[..., :3]

    @property
    def root_ang_vel_w(self):
        return tensor(self.native.root_com_vel_w)[..., 3:]

    @property
    def body_pos_w(self):
        return tensor(self.native.body_link_pose_w)[..., :3]

    @property
    def body_quat_w(self):
        return wxyz(tensor(self.native.body_link_pose_w)[..., 3:7])

    body_link_pos_w = body_pos_w
    body_link_quat_w = body_quat_w

    @property
    def body_lin_vel_w(self):
        return tensor(self.native.body_com_vel_w)[..., :3]

    @property
    def body_ang_vel_w(self):
        return tensor(self.native.body_com_vel_w)[..., 3:]

    @property
    def body_link_lin_vel_w(self):
        return tensor(self.native.body_link_vel_w)[..., :3]

    @property
    def body_link_ang_vel_w(self):
        return tensor(self.native.body_link_vel_w)[..., 3:]

    @property
    def GRAVITY_VEC_W(self):
        gravity = torch.zeros_like(self.root_pos_w)
        gravity[..., 2] = -1
        return gravity

    @property
    def projected_gravity_b(self):
        return quat_apply_inverse(self.root_quat_w, self.GRAVITY_VEC_W)


class TeacherEntityView:
    def __init__(self, native):
        self.native, self.data = native, TeacherDataView(native.data)

    def __getattr__(self, name):
        return getattr(self.native, name)


class TeacherSensorDataView:
    def __init__(self, native):
        self.native = native

    @property
    def net_forces_w(self):
        # Isaac Lab 2's PhysX sensor exposed normal contact force to Teacher F.
        return tensor(self.native.net_normal_forces_w)

    @property
    def net_forces_w_history(self):
        return tensor(self.native.net_normal_forces_w_history)[:, :TEACHER_CONTACT_HISTORY_LENGTH]

    @property
    def net_total_forces_w(self):
        return tensor(self.native.net_forces_w)

    @property
    def net_total_forces_w_history(self):
        return tensor(self.native.net_forces_w_history)

    def __getattr__(self, name):
        value = getattr(self.native, name)
        return value if value is None else tensor(value)


class TeacherSensorView:
    def __init__(self, native):
        self.native = native

    @property
    def data(self):
        # Native sensors lazily refresh at .data access. Caching that object
        # bypasses timestamp refresh after physics, reset and terrain moves.
        return TeacherSensorDataView(self.native.data)

    def __getattr__(self, name):
        return getattr(self.native, name)


class TeacherSceneView:
    def __init__(self, native):
        self.native = native
        self.robot = TeacherEntityView(native["robot"])
        self.sensors = {name: TeacherSensorView(sensor) for name, sensor in native.sensors.items()}

    def __getitem__(self, name):
        if name == "robot":
            return self.robot
        return self.sensors[name] if name in self.sensors else self.native[name]

    def __getattr__(self, name):
        return getattr(self.native, name)
