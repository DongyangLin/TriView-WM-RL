# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Additive Teacher sensor noise; actual physical state/WM labels stay clean."""
import torch
from .device_constants import values_like


class TeacherObservationNoise:
    def __init__(self, policy_bounds, reference_bounds):
        widths = (('base_ang_vel',3),('joint_pos',29),('joint_vel',29),('actions',29),('gravity_dir',3))
        self.bounds = tuple(tuple(bound) for name,width in widths for bound in [policy_bounds.get(name,(0.,0.))]*width)
        self.reference_bounds = tuple(reference_bounds)

    def proprio(self, value):
        bounds = values_like(value, self.bounds)
        return value+torch.rand_like(value)*(bounds[:,1]-bounds[:,0])+bounds[:,0]

    def reference(self, value):
        # Noise only the six orientation entries; future q/qd stay exact.
        lo,hi = self.reference_bounds
        orientation = value[...,58:]+torch.rand_like(value[...,58:])*(hi-lo)+lo
        return torch.cat((value[...,:58],orientation),-1)
