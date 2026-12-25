# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# Tree recursion adapted from supermimic_vibed a1508d42 kinematics.py.
# Uses the CURRENT asset URDF and arbitrary fixed links, not source MJCF assets.
# See SUPERMIMIC_LICENSE.
"""Differentiable URDF FK with explicit randomized COM offsets for reward velocity."""

import hashlib
from pathlib import Path
from typing import NamedTuple
import xml.etree.ElementTree as ET

import torch
from torch import nn

from .rotations import so3_exp
from .state import PhysicalState


class ContactRegion(NamedTuple):
    link: str
    opposite_shank: str
    paired_region: int | None  # Only the owner decodes the unordered pair.


# Legacy contact sites remain part of the v1.13 motion input and reward contract.
# The v1.14 group registry only uses the following defaults for the terrain task.
CONTACT_REGIONS = (
    ContactRegion("left_ankle_roll_link", "right_knee_link", 1),
    ContactRegion("right_ankle_roll_link", "left_knee_link", None),
)
CONTACT_FOOT_LINKS = tuple(region.link for region in CONTACT_REGIONS)
# The TGI G1 sites are fixed in the ankle-roll frames, which match the G1 URDF.
# See tgi/src/tgi/assets/g1_kinematics.xml at 37720444 and TGI_LICENSE.
CONTACT_SITE_OFFSET = (0.04, 0.0, -0.037)


class BodyPose(NamedTuple):
    position: torch.Tensor
    rotation: torch.Tensor


class BodyState(NamedTuple):
    position: torch.Tensor
    rotation: torch.Tensor
    linear_velocity: torch.Tensor  # COM, matching Isaac body_lin_vel_w
    angular_velocity: torch.Tensor


class ContactFrames(NamedTuple):
    position: torch.Tensor  # sole sites, left then right
    rotation: torch.Tensor  # sole to world
    hinge_axis: torch.Tensor  # world, canonical joint order
    hinge_origin: torch.Tensor  # world, canonical joint order
    linear_velocity: torch.Tensor  # world velocity of the sole site
    angular_velocity: torch.Tensor  # world


class DifferentiableKinematics(nn.Module):
    def __init__(self, urdf_path: str, joint_names: tuple[str, ...], body_names: tuple[str, ...], root="pelvis"):
        super().__init__()
        content = Path(urdf_path).read_bytes()
        self.asset_sha256 = hashlib.sha256(content).hexdigest()
        robot = ET.fromstring(content)
        links = {link.attrib["name"]: link for link in robot.findall("link")}
        if root not in links or len(joint_names) != 29 or len(set(joint_names)) != 29:
            raise ValueError("Expected pelvis-rooted URDF and 29 unique joint names")
        self.joint_names, self.body_names = tuple(joint_names), tuple(body_names)
        pending = list(robot.findall("joint"))
        names, parents, indices, origins, rotations, axes = [root], [-1], [-1], [[0., 0., 0.]], [torch.eye(3)], [[0., 0., 0.]]

        def vector(node, attr, default):
            return [float(v) for v in node.attrib.get(attr, default).split()] if node is not None else [float(v) for v in default.split()]

        used = set()
        while pending:
            ready = [j for j in pending if j.find("parent").attrib["link"] in names]
            if not ready:
                raise ValueError("URDF is not a connected tree rooted at pelvis")
            for joint in ready:
                pending.remove(joint)
                kind = joint.attrib["type"]
                if kind not in ("fixed", "revolute", "continuous"):
                    raise ValueError(f"Unsupported URDF joint type: {kind}")
                name = joint.attrib["name"]
                if kind != "fixed" and name not in joint_names:
                    raise ValueError(f"Unmapped moving URDF joint: {name}")
                parents.append(names.index(joint.find("parent").attrib["link"]))
                names.append(joint.find("child").attrib["link"])
                indices.append(-1 if kind == "fixed" else joint_names.index(name))
                if kind != "fixed":
                    used.add(name)
                origin = joint.find("origin")
                origins.append(vector(origin, "xyz", "0 0 0"))
                r, p, y = vector(origin, "rpy", "0 0 0")
                rotations.append(so3_exp(torch.tensor([0., 0., y])) @ so3_exp(torch.tensor([0., p, 0.])) @ so3_exp(torch.tensor([r, 0., 0.])))
                axis = torch.tensor(vector(joint.find("axis"), "xyz", "1 0 0"))
                if kind != "fixed" and axis.norm() < 1e-9:
                    raise ValueError("Moving joint has a zero axis")
                axes.append((axis / axis.norm().clamp_min(1e-9)).tolist())
        if used != set(joint_names):
            raise ValueError("Input joint order does not match all moving URDF joints")
        self.parents, self.indices = tuple(parents), tuple(indices)
        self.selected = tuple(names.index(name) for name in body_names)
        self.contact_links = tuple(names.index(name) if name in names else -1 for name in CONTACT_FOOT_LINKS)
        self.moving_links = tuple(self.indices.index(joint) for joint in range(len(joint_names)))
        contact_mask = torch.zeros(len(CONTACT_FOOT_LINKS), len(joint_names))
        for foot, link in enumerate(self.contact_links):
            while link > 0:
                joint = self.indices[link]
                if joint >= 0:
                    contact_mask[foot, joint] = 1
                link = self.parents[link]
        self.register_buffer("offset_position", torch.tensor(origins))
        self.register_buffer("offset_rotation", torch.stack(rotations))
        self.register_buffer("axes", torch.tensor(axes))
        self.register_buffer("contact_site_offset", torch.tensor(CONTACT_SITE_OFFSET), persistent=False)
        self.register_buffer("contact_joint_mask", contact_mask, persistent=False)

        # The parser visits the tree breadth-first. Gather all parents from
        # the preceding depth and evaluate all joint exponentials in one call.
        # Buffer indices follow module.to(device) without changing checkpoints.
        depths = [0]
        for parent in parents[1:]:
            depths.append(depths[parent] + 1)
        bounds = [depths.index(i) for i in range(max(depths) + 1)] + [len(names)]
        self.levels = tuple(zip(bounds[1:-1], bounds[2:]))
        local = [0] + [parents[i] - bounds[depths[i]-1] for i in range(1, len(names))]
        for key, values in (("parent_ids", local), ("joint_ids", indices[1:]),
                            ("body_ids", self.selected), ("ankle_ids", self.contact_links),
                            ("hinge_ids", self.moving_links)):
            self.register_buffer(key, torch.tensor(values, dtype=torch.long), persistent=False)
        # A fixed link selects an appended zero angle and zero velocity.
        self.joint_ids.masked_fill_(self.joint_ids < 0, len(joint_names))

    def get_extra_state(self):
        return (self.asset_sha256, self.joint_names, self.body_names)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Kinematics checkpoint asset or joint/body order mismatch")

    def _forward_tree(self, state: PhysicalState, *, pose_only=False):
        p, R, v, w, q, qd = state
        angle = torch.nn.functional.pad(q, (0, 1)).index_select(-1, self.joint_ids)
        if not pose_only:
            speed = torch.nn.functional.pad(qd, (0, 1)).index_select(-1, self.joint_ids)
        relative = so3_exp(self.axes[1:] * angle.unsqueeze(-1))
        positions, rotations = [p.unsqueeze(-2)], [R.unsqueeze(-3)]
        velocities, angular = [v.unsqueeze(-2)], [w.unsqueeze(-2)]
        hinge_axes = [] if pose_only else [torch.zeros_like(positions[0])]
        for lo, hi in self.levels:
            parent = self.parent_ids[lo:hi]
            Rp = rotations[-1].index_select(-3, parent)
            if not pose_only:
                wp = angular[-1].index_select(-2, parent)
            displacement = (Rp @ self.offset_position[lo:hi, :, None]).squeeze(-1)
            Ri = Rp @ self.offset_rotation[lo:hi]
            if not pose_only:
                axis = (Ri @ self.axes[lo:hi, :, None]).squeeze(-1)
            positions.append(positions[-1].index_select(-2, parent) + displacement)
            rotations.append(Ri @ relative[..., lo-1:hi-1, :, :])
            if pose_only:
                continue
            velocities.append(velocities[-1].index_select(-2, parent) + torch.cross(wp, displacement, dim=-1))
            angular.append(wp + axis * speed[..., lo-1:hi-1, None])
            hinge_axes.append(axis)
        if pose_only:
            return BodyPose(torch.cat(positions, -2).index_select(-2, self.body_ids),
                            torch.cat(rotations, -3).index_select(-3, self.body_ids))
        return (torch.cat(positions, -2), torch.cat(rotations, -3), torch.cat(velocities, -2),
                torch.cat(angular, -2), torch.cat(hinge_axes, -2).index_select(-2, self.hinge_ids))

    def body_pose(self, state: PhysicalState) -> BodyPose:
        return self._forward_tree(state, pose_only=True)

    def forward(self, state: PhysicalState, com_offsets: torch.Tensor) -> BodyState:
        return self._body_state(self._forward_tree(state), com_offsets)

    def bodies_and_contact(self, state: PhysicalState, com_offsets: torch.Tensor) -> tuple[BodyState, ContactFrames]:
        tree = self._forward_tree(state)
        return self._body_state(tree, com_offsets), self._contact_frames(tree)

    def _body_state(self, tree, com_offsets) -> BodyState:
        positions, rotations, velocities, angular, _ = tree
        if com_offsets.shape != (*positions.shape[:-2], len(self.body_names), 3):
            raise ValueError("Actual per-body COM offsets in link frames are required")
        P = positions.index_select(-2, self.body_ids)
        Rs = rotations.index_select(-3, self.body_ids)
        V = velocities.index_select(-2, self.body_ids)
        W = angular.index_select(-2, self.body_ids)
        offset_world = (Rs @ com_offsets.unsqueeze(-1)).squeeze(-1)
        return BodyState(P, Rs, V + torch.cross(W, offset_world, dim=-1), W)

    def contact_frames(self, state: PhysicalState) -> ContactFrames:
        """Return the G1 sole sites and the world-space contact Jacobian frames."""
        return self._contact_frames(self._forward_tree(state))

    def _contact_frames(self, tree) -> ContactFrames:
        if -1 in self.contact_links:
            raise ValueError("Contact kinematics require both G1 ankle-roll links")
        positions, rotations, velocities, angular, hinge_axes = tree
        ankle_position = positions.index_select(-2, self.ankle_ids)
        sole_rotation = rotations.index_select(-3, self.ankle_ids)
        displacement = (sole_rotation @ self.contact_site_offset[:, None]).squeeze(-1)
        sole_position = ankle_position + displacement
        angular_velocity = angular.index_select(-2, self.ankle_ids)
        linear_velocity = velocities.index_select(-2, self.ankle_ids)
        linear_velocity = linear_velocity + torch.cross(angular_velocity, displacement, dim=-1)
        hinge_origin = positions.index_select(-2, self.hinge_ids)
        return ContactFrames(sole_position, sole_rotation, hinge_axes, hinge_origin,
                             linear_velocity, angular_velocity)
