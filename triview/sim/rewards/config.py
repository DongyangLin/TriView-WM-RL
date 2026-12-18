# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Reward weights and termination conditions used by Newton."""

from isaaclab.managers import RewardTermCfg, TerminationTermCfg as DoneTerm, SceneEntityCfg
from isaaclab.utils import configclass
from triview.sim.task.config import _SONIC_BODY_NAMES

from .tracking_tolerance import (
    track_relative_body_ori_gaussian_lower_level_deadzone,
    track_relative_body_pos_gaussian_lower_level_deadzone,
)
from .tracking import (
    track_relative_body_ang_vel_gaussian,
    track_relative_body_lin_vel_gaussian,
    track_relative_body_ori_gaussian,
    track_relative_body_pos_gaussian,
    track_sonic_anchor_lin_vel_xy,
    track_sonic_anchor_ori_gaussian,
    track_sonic_anchor_pos_xy_gaussian,
    track_sonic_anchor_rel_z_gaussian,
)
from .terrain import (
    foot_slip_penalty,
    foot_stumble_penalty,
    foot_swept_clearance_penalty,
    foot_unsupported_touchdown_binary_penalty,
    is_terminated,
    joint_acc_l2_level_soft,
    meta_action_rate_on_low_ref_lin_vel_xy_l2,
)
from .contact import (
    contact_duration_shortfall_penalty,
    extra_contact_rising_edge_penalty,
    foot_ref_stance_gate,
    foot_sidecar_stance_support_reward,
    illegal_out_of_window_penalty,
)
from .base import (
    action_rate_l2,
    bad_anchor_ori,
    bad_orientation,
    joint_pos_limits,
    motion_completed,
    time_out,
    undesired_contacts,
)
from .style import anti_shake_ang_vel_l2
from triview.sim.task.termination import PathProgressTermination

_FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]

_LEG_CHAIN_BODY_NAMES = [
    "left_hip_roll_link",
    "left_knee_link",
    "right_hip_roll_link",
    "right_knee_link",
]

_TRUE_UPPER_BODY_NAMES = [n for n in _SONIC_BODY_NAMES if n not in _FOOT_BODY_NAMES + _LEG_CHAIN_BODY_NAMES]

_LEG_VEL_BODY_NAMES = list(_LEG_CHAIN_BODY_NAMES) + list(_FOOT_BODY_NAMES)

_ADAPT_LEAD_FOOT_SCAN = {
    "sensor_cfg": SceneEntityCfg(
        "contact_forces",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        preserve_order=True,
    ),
    "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
    "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
    "asset_cfg": SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
    ),
    "force_threshold": 15.0,
    "sole_z_offset": -0.035,
}


@configclass
class RewardConfig:
    foot_stance_support = RewardTermCfg(
        func=foot_sidecar_stance_support_reward,
        weight=2.0,
        params={
            **_ADAPT_LEAD_FOOT_SCAN,
            "command_name": "motion",
            "support_eps": 0.02,
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
        },
    )
    track_sonic_anchor_pos_xy = RewardTermCfg(
        func=track_sonic_anchor_pos_xy_gaussian,
        weight=0.5,
        params={"command_name": "motion", "std_xy": 0.3, "maha_coef": 1.0},
    )
    track_sonic_anchor_rel_z = RewardTermCfg(
        func=track_sonic_anchor_rel_z_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "std_z": 0.5,
            "maha_coef": 1.0,
        },
    )
    track_sonic_anchor_lin_vel_xy = RewardTermCfg(
        func=track_sonic_anchor_lin_vel_xy,
        weight=1.0,
        params={"command_name": "motion", "std_v": 1.0, "maha_coef": 1.0},
    )
    track_sonic_anchor_ori = RewardTermCfg(
        func=track_sonic_anchor_ori_gaussian,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4, "maha_coef": 1.0},
    )
    track_sonic_upper_pos = RewardTermCfg(
        func=track_relative_body_pos_gaussian,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 0.3,
            "maha_coef": 1.0,
        },
    )
    track_sonic_upper_ori = RewardTermCfg(
        func=track_relative_body_ori_gaussian,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 0.4,
            "maha_coef": 1.0,
        },
    )
    track_sonic_upper_lin_vel = RewardTermCfg(
        func=track_relative_body_lin_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 1.0,
            "maha_coef": 1.0,
        },
    )
    track_sonic_upper_ang_vel = RewardTermCfg(
        func=track_relative_body_ang_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 3.14,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_pos = RewardTermCfg(
        func=track_relative_body_pos_gaussian_lower_level_deadzone,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 0.45,
            "dead_lo": 0.02,
            "dead_hi": 0.1,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_ori = RewardTermCfg(
        func=track_relative_body_ori_gaussian_lower_level_deadzone,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 0.5,
            "dead_lo": 0.1,
            "dead_hi": 0.3,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_lin_vel = RewardTermCfg(
        func=track_relative_body_lin_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 1.5,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_ang_vel = RewardTermCfg(
        func=track_relative_body_ang_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 3.925,
            "maha_coef": 1.0,
        },
    )
    action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.05)
    residual_rate_low_ref_vel_xy = RewardTermCfg(
        func=meta_action_rate_on_low_ref_lin_vel_xy_l2,
        weight=-3.0,
        params={"command_name": "motion", "max_ref_lin_vel_xy": 0.1},
    )
    joint_limit = RewardTermCfg(
        func=joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewardTermCfg(
        func=undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names="^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$).+$",
            ),
            "threshold": 20.0,
        },
    )
    anti_shake_ang_vel = RewardTermCfg(
        func=anti_shake_ang_vel_l2,
        weight=-0.005,
        params={
            "command_name": "motion",
            "threshold": 1.5,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link", "head_link"],
        },
    )
    feet_acc = RewardTermCfg(
        func=joint_acc_l2_level_soft,
        weight=-2.5e-06,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle.*"]),
            "cost_atten_alpha": 0.75,
        },
    )
    soft_landing = None  # Inactive slots retain the original declaration order.
    foot_stumble = RewardTermCfg(
        func=foot_stumble_penalty,
        weight=-15.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                joint_names=None,
                joint_ids=slice(None, None, None),
                fixed_tendon_names=None,
                fixed_tendon_ids=slice(None, None, None),
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                body_ids=slice(None, None, None),
                object_collection_names=None,
                object_collection_ids=slice(None, None, None),
                preserve_order=True,
            ),
            "ratio": 3.0,
            "min_xy_force": 1.0,
        },
    )
    unsupported_touchdown = RewardTermCfg(
        func=foot_unsupported_touchdown_binary_penalty,
        weight=-5.0,
        params={
            **_ADAPT_LEAD_FOOT_SCAN,
            "support_eps": 0.02,
            "min_support": 0.9,
            "min_air_time": 0.08,
            "disable_terrain_type_names": ["rough", "rough_pyramid_slope"],
        },
    )
    foot_edge_margin = None
    illegal_out_of_window = RewardTermCfg(
        func=illegal_out_of_window_penalty,
        weight=-3.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )
    contact_duration_shortfall = RewardTermCfg(
        func=contact_duration_shortfall_penalty,
        weight=-6.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )
    extra_contact_rising_edge = RewardTermCfg(
        func=extra_contact_rising_edge_penalty,
        weight=-12.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )
    foot_slip = RewardTermCfg(
        func=foot_slip_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "force_threshold": 15.0,
            "sigma_s": 0.25,
            "max_penalty": 1.0,
        },
    )
    is_terminated = RewardTermCfg(func=is_terminated, weight=-30.0)
    foot_ref_stance_gate = RewardTermCfg(
        func=foot_ref_stance_gate, weight=1e-06, params={"command_name": "motion"}
    )
    foot_swept_clearance_gaussian = RewardTermCfg(
        func=foot_swept_clearance_penalty,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                joint_names=None,
                joint_ids=slice(None, None, None),
                fixed_tendon_names=None,
                fixed_tendon_ids=slice(None, None, None),
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                body_ids=slice(None, None, None),
                object_collection_names=None,
                object_collection_ids=slice(None, None, None),
                preserve_order=True,
            ),
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=None,
                joint_ids=slice(None, None, None),
                fixed_tendon_names=None,
                fixed_tendon_ids=slice(None, None, None),
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                body_ids=slice(None, None, None),
                object_collection_names=None,
                object_collection_ids=slice(None, None, None),
                preserve_order=True,
            ),
            "command_name": "motion",
            "force_threshold": 15.0,
            "sole_z_offset": -0.035,
            "lookahead_frames": 4,
            "target_clearance": 0.02,
            "clearance_std": 0.06,
            "disable_terrain_type_names": [
                "flat",
                "rough",
                "rough_pyramid_slope",
                "long_slope_course",
            ],
        },
    )


@configclass
class TerminationConfig:
    time_out = DoneTerm(func=time_out, time_out=True)
    motion_time_out = DoneTerm(func=motion_completed, params={"command_name": "motion"}, time_out=True)
    anchor_pos_xy_persistent_drift = None
    anchor_ori = DoneTerm(
        func=bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.6},
    )
    bad_orientation = DoneTerm(func=bad_orientation, params={"limit_angle": 0.8})
    persistent_path_no_progress = DoneTerm(
        func=PathProgressTermination,
        params={
            "command_name": "motion",
            "window_seconds": 2.0,
            "window_progress_threshold": 0.5,
            "persistence_seconds": 0.75,
            "min_window_reference_displacement": 0.2,
        },
    )


def reward_and_termination_configs():
    return RewardConfig(), TerminationConfig()
