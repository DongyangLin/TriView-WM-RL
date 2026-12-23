# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Exogenous reference lookup by motion/frame, independent of real survival."""
from dataclasses import dataclass
import torch
from .compact_contract import CONTEXT_SHAPES


CONTEXT_SEED_SHAPES = tuple(
    (k, s) for k, s in CONTEXT_SHAPES if k in ("orientation_target", "terrain", "motion_completed")
)
CONTEXT_SEED_DIM = 65


def context_seed(layout, value):
    if value.shape[-1] == CONTEXT_SEED_DIM:
        return value
    fields = layout.context(value)
    return torch.cat([fields[k].flatten(-len(s)) for k, s in CONTEXT_SEED_SHAPES], -1)


def seed_fields(layout, value):
    return (
        layout.unpack(value, CONTEXT_SEED_SHAPES)
        if value.shape[-1] == CONTEXT_SEED_DIM
        else layout.context(value)
    )


@dataclass
class ReferenceFrames:
    offsets: torch.Tensor
    bodies: torch.Tensor | tuple[torch.Tensor, ...]  # (all frames,14,13), raw motion coordinates
    joints: torch.Tensor | tuple[torch.Tensor, torch.Tensor]  # (all frames,58), q|qd for each frame
    contact: torch.Tensor  # (all frames,2,2), mask|confidence

    def contexts(
        self,
        layout,
        motion_ids,
        frames,
        origin,
        initial_context,
        horizon,
        frame_skips,
        foot_ids,
        *,
        shift=None,
    ):
        c = seed_fields(layout, initial_context)
        times = frames[None] + torch.arange(horizon + 1, device=frames.device)[:, None]
        lengths = self.offsets[motion_ids + 1] - self.offsets[motion_ids]
        clamped = torch.minimum(times.clamp_min(0), lengths[None] - 1)
        base = self.offsets[motion_ids]
        if shift is not None:
            base = base - shift
        index = base[None] + clamped
        if isinstance(self.bodies, tuple):
            position, quaternion, *_ = self.bodies
            body = torch.cat([part[index] for part in self.bodies], -1)
        else:
            position, quaternion = self.bodies[..., :3], self.bodies[..., 3:7]
            body = self.bodies[index]
        body[..., :3] += origin[None, :, None, :]
        future = times[..., None] + torch.arange(10, device=times.device) * frame_skips
        future = torch.minimum(future.clamp_min(0), lengths[None, :, None] - 1) + base[None, :, None]
        # Original SONIC observation concatenates ALL q, then ALL qd, before
        # reshaping (10,58). Preserve that convention exactly.
        if isinstance(self.joints, tuple):
            q, qd = (part[future] for part in self.joints)
        else:
            q, qd = self.joints[future].split(29, -1)
        joint = torch.cat((q.flatten(-2), qd.flatten(-2)), -1).reshape(horizon + 1, len(frames), 10, 58)
        # Gather only the requested channels; materializing all 14 bodies
        # for each future sample is unnecessary for the root quaternion and foot XY.
        feet = torch.as_tensor(foot_ids, device=future.device, dtype=torch.long)
        foot = position[future[..., :4, None], feet, :2] + origin[None, :, None, None, :2]
        fields = {
            "reference_bodies": body,
            "orientation_target": c["orientation_target"][None].expand(horizon + 1, -1, -1, -1),
            "future_joint_reference": joint,
            "future_root_quaternion": quaternion[future, 0],
            "future_foot_xy": foot,
            "reference_contact": self.contact[index],
            "terrain": c["terrain"][None].expand(horizon + 1, -1, -1),
            "motion_completed": ((times >= lengths[None]) | c["motion_completed"][None, :, 0].bool())[
                ..., None
            ].float(),
        }
        # pack supports arbitrary leading dimensions via explicit field tails.
        return torch.cat([fields[k].flatten(-len(shape)) for k, shape in CONTEXT_SHAPES], -1)
