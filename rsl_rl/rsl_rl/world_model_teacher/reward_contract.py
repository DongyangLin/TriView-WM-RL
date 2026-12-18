# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Named, versioned input contract for the unchanged PaperBaseline1 objective.

Presence checks prevent omitted conditioning; they do not prove a compressed
representation is sufficient or that a learned dynamics/reward model is exact.
"""

from dataclasses import dataclass
from math import prod

import torch


CONTEXT_FIELDS = (
    "reference_anchor", "reference_bodies", "future_reference", "reference_contact",
    "terrain_metadata", "physics", "joint_limits", "body_com", "reference_body_orientation_target", "future_joint_reference", "joint_defaults",
)
MEMORY_FIELDS = (
    "robot_bodies", "joint_acceleration", "contact_forces", "contact_force_history",
    "contact_timers", "torso_scan", "foot_scans", "future_path_terrain", "sidecar_memory",
    "previous_action", "previous_residual", "path_progress", "episode_clock",
)

_TRACK = ("reference_anchor", "reference_bodies", "reference_body_orientation_target", "robot_bodies")
_SUPPORT = ("reference_contact", "foot_scans", "contact_forces", "robot_bodies")
_SIDECAR = ("reference_contact", "contact_forces", "sidecar_memory", "episode_clock", "path_progress")

# Exact active reward names in PaperBaselineRewardsCfg (inherited terms included).
# Unknown/new terms are rejected until their dependencies are explicitly audited.
PAPER_REWARD_DEPENDENCIES = {
    "foot_stance_support": _SUPPORT,
    "track_sonic_anchor_pos_xy": _TRACK,
    "track_sonic_anchor_rel_z": _TRACK,
    "track_sonic_anchor_lin_vel_xy": _TRACK,
    "track_sonic_anchor_ori": _TRACK,
    "track_sonic_upper_pos": _TRACK,
    "track_sonic_upper_ori": _TRACK,
    "track_sonic_upper_lin_vel": _TRACK,
    "track_sonic_upper_ang_vel": _TRACK,
    "track_sonic_lower_pos": (*_TRACK, "terrain_metadata"),
    "track_sonic_lower_ori": (*_TRACK, "terrain_metadata"),
    "track_sonic_lower_lin_vel": _TRACK,
    "track_sonic_lower_ang_vel": _TRACK,
    "action_rate_l2": ("previous_action",),
    # Current residual is a separate model control input, NOT derivable from
    # executed total action without knowing base action.
    "residual_rate_low_ref_vel_xy": ("reference_anchor", "previous_residual"),
    "joint_limit": ("joint_limits",),
    "undesired_contacts": ("contact_force_history",),
    "anti_shake_ang_vel": ("reference_bodies", "robot_bodies"),
    "feet_acc": ("joint_acceleration", "terrain_metadata"),
    "foot_stumble": ("contact_forces",),
    "unsupported_touchdown": ("foot_scans", "contact_forces", "contact_timers", "terrain_metadata"),
    "illegal_out_of_window": _SIDECAR,
    "contact_duration_shortfall": _SIDECAR,
    "extra_contact_rising_edge": _SIDECAR,
    "foot_slip": ("contact_forces", "robot_bodies"),
    "is_terminated": (*_TRACK, "path_progress", "episode_clock"),
    "foot_ref_stance_gate": ("reference_contact",),
    "foot_swept_clearance_gaussian": ("future_reference", "reference_anchor", "future_path_terrain",
                                       "contact_forces", "robot_bodies", "terrain_metadata"),
}

PAPER_REWARD_FUNCTION_NAMES = {
    "foot_stance_support": "foot_sidecar_stance_support_reward",
    "track_sonic_anchor_pos_xy": "track_sonic_anchor_pos_xy_gaussian",
    "track_sonic_anchor_rel_z": "track_sonic_anchor_rel_z_gaussian",
    "track_sonic_anchor_lin_vel_xy": "track_sonic_anchor_lin_vel_xy",
    "track_sonic_anchor_ori": "track_sonic_anchor_ori_gaussian",
    **{f"track_sonic_{part}_{quantity}": f"track_relative_body_{quantity}_gaussian"
       for part in ("upper", "lower") for quantity in ("pos", "ori", "lin_vel", "ang_vel")},
    "track_sonic_lower_pos": "track_relative_body_pos_gaussian_lower_level_deadzone",
    "track_sonic_lower_ori": "track_relative_body_ori_gaussian_lower_level_deadzone",
    "action_rate_l2": "action_rate_l2",
    "residual_rate_low_ref_vel_xy": "meta_action_rate_on_low_ref_lin_vel_xy_l2",
    "joint_limit": "joint_pos_limits", "undesired_contacts": "undesired_contacts",
    "anti_shake_ang_vel": "anti_shake_ang_vel_l2", "feet_acc": "joint_acc_l2_level_soft",
    "foot_stumble": "foot_stumble_penalty", "unsupported_touchdown": "foot_unsupported_touchdown_binary_penalty",
    "illegal_out_of_window": "illegal_out_of_window_penalty",
    "contact_duration_shortfall": "contact_duration_shortfall_penalty",
    "extra_contact_rising_edge": "extra_contact_rising_edge_penalty", "foot_slip": "foot_slip_penalty",
    "is_terminated": "is_terminated", "foot_ref_stance_gate": "foot_ref_stance_gate",
    "foot_swept_clearance_gaussian": "foot_swept_clearance_penalty",
}


@dataclass(frozen=True)
class RewardInputLayout:
    """Stable named dimensions, stored in replay/checkpoints, never implicit offsets."""

    shapes: tuple[tuple[str, tuple[int, ...]], ...]
    reward_names: tuple[str, ...]
    version: str = "paper_baseline1_wm_policy_v4"

    @classmethod
    def resolve(cls, fields: dict[str, torch.Tensor], reward_names: tuple[str, ...]):
        unknown = set(reward_names) - PAPER_REWARD_DEPENDENCIES.keys()
        if unknown:
            raise ValueError(f"Unaudited reward terms: {sorted(unknown)}")
        required = set(CONTEXT_FIELDS + MEMORY_FIELDS)
        if set(fields) != required:
            raise ValueError(f"Reward input fields mismatch: missing={sorted(required-set(fields))}, extra={sorted(set(fields)-required)}")
        if fields["future_reference"].ndim != 4 or fields["future_reference"].shape[1] < 4:
            raise ValueError("PaperBaseline1 swept reward requires >=4 future reference frames (including current)")
        if fields["reference_bodies"].shape[-1] != 13 or fields["future_reference"].shape[-1] != 13:
            raise ValueError("Reference body state must contain p, wxyz quaternion, linear and angular velocity")
        layout = cls(tuple((name, tuple(fields[name].shape[1:])) for name in CONTEXT_FIELDS + MEMORY_FIELDS), reward_names)
        layout.pack(fields)
        return layout

    def dimension(self, names: tuple[str, ...]) -> int:
        shapes = dict(self.shapes)
        return sum(prod(shapes[name]) for name in names)

    def unpack(self, value: torch.Tensor, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
        if value.shape[-1] != self.dimension(names):
            raise ValueError("Packed reward input width does not match layout")
        shapes = dict(self.shapes)
        parts = value.split([prod(shapes[name]) for name in names], -1)
        return {name: part.reshape(*value.shape[:-1], *shapes[name]) for name, part in zip(names, parts)}

    def pack(self, fields: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if set(fields) != dict(self.shapes).keys():
            raise ValueError("Reward input fields changed after layout resolution")
        batch = fields[CONTEXT_FIELDS[0]].shape[0]
        for name, shape in self.shapes:
            value = fields[name]
            if not shape or min(shape) < 1 or value.shape != (batch, *shape) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid/nonfinite reward input: {name}")
        return tuple(torch.cat([fields[name].flatten(1).float() for name in names], -1)
                     for names in (CONTEXT_FIELDS, MEMORY_FIELDS))
