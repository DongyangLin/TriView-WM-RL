# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Reference convention and domain randomization. No simulator imports."""

from triview import compat
from triview.sim.backend.numerics import ACCELERATION_ABS_LIMIT, DATA_ABS_LIMIT, STATE_ABS_LIMIT

_NUM_FUTURE_FRAMES = 10

_DT_FUTURE_REF_FRAMES = 0.1

_SONIC_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


def reset_noise_config():
    return {
        'pose_range': {
            'x': (-0.05, 0.05),
            'y': (-0.05, 0.05),
            'z': (-0.01, 0.01),
            'roll': (-0.1, 0.1),
            'pitch': (-0.1, 0.1),
            'yaw': (-0.2, 0.2),
        },
        'velocity_range': {
            'x': (-0.5, 0.5),
            'y': (-0.5, 0.5),
            'z': (-0.2, 0.2),
            'roll': (-0.52, 0.52),
            'pitch': (-0.52, 0.52),
            'yaw': (-0.78, 0.78),
        },
        'joint_position_range': (-0.1, 0.1),
        'joint_velocity_range': (0.0, 0.0),
    }


def training_contract():
    # source_sha256 identifies the original task specification used by older
    # checkpoints. All effective values are also stored and compared on resume.
    return {
        'wm_randomization_profile': 'supermimic_xi33_v7',
        'wm_push_enabled': False,
        'numerical_data_abs_limit': DATA_ABS_LIMIT,
        'numerical_state_abs_limit': STATE_ABS_LIMIT,
        'numerical_acceleration_abs_limit': ACCELERATION_ABS_LIMIT,
        'events': {
            'physics_material': {
                'mode': 'startup',
                'params': {
                    'asset_cfg': {'name': 'robot', 'body_names': '.*'},
                    'static_friction_range': (0.3, 1.6),
                    'dynamic_friction_range': (0.3, 1.2),
                    'restitution_range': (0.0, 0.5),
                    'num_buckets': 64,
                },
            },
            'add_joint_default_pos': {
                'mode': 'startup',
                'params': {
                    'asset_cfg': {'name': 'robot', 'joint_names': ['.*']},
                    'pos_distribution_params': (-0.01, 0.01),
                    'operation': 'add',
                },
            },
            'base_com': {
                'mode': 'startup',
                'params': {
                    'asset_cfg': {'name': 'robot', 'body_names': 'torso_link'},
                    'com_range': {'x': (-0.025, 0.025), 'y': (-0.05, 0.05), 'z': (-0.05, 0.05)},
                },
            },
            'randomize_rigid_body_mass': {
                'mode': 'startup',
                'params': {
                    'asset_cfg': {'name': 'robot', 'body_names': '.*wrist_yaw.*|torso_link'},
                    'mass_distribution_params': (0.8, 2.5),
                    'operation': 'scale',
                },
            },
            'push_robot': {
                'mode': 'interval',
                'interval_range_s': (4.0, 6.0),
                'params': {
                    'velocity_range': {
                        'x': (-0.5, 0.5),
                        'y': (-0.5, 0.5),
                        'z': (-0.2, 0.2),
                        'roll': (-0.52, 0.52),
                        'pitch': (-0.52, 0.52),
                        'yaw': (-0.78, 0.78),
                    }
                },
            },
        },
        'noise': {
            'PolicyCfg': {
                'base_ang_vel': (-0.2, 0.2),
                'joint_pos': (-0.01, 0.01),
                'joint_vel': (-0.5, 0.5),
                'gravity_dir': (-0.05, 0.05),
            },
            'MotionRefG1Cfg': {'motion_anchor_ori_b_mf_nonflat': (-0.05, 0.05)},
        },
        'source_sha256': '2254c152cb1f22992fc9e7c6cb87bedeb948c50a589f893adb111740a6d369ec',
        'profile': compat.REFERENCE_PROFILE,
        'height_clip': (-1.0, 5.0),
        'height_offset': 0.5,
    }
