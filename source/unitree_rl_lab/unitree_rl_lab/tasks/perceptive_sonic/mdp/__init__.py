# Copyright (c) 2026 OPPO.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#  limitations under the License.
#
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/__init__.py
# Description:
#     MDP terms used by the Perceptive SONIC training environments.
#
# Version: 0.1.0
# Date: 2026-11-12
# Owner: OPPO Research Institute
#
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~ Revision History ~~~~~~~~~~~~~~~~~~~~~~~
# <author>                   <date>           <version>        <desc>
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# OPPO Research Institute    2026-11-12       0.1.0            initial release
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


"""Lazy MDP exports for the original Teacher and native backend.

Public names/targets are unchanged. Importing a scalar reward must not eagerly
load unrelated legacy depth cameras, locomotion tasks, or SONIC command cfgs.
"""
import importlib as _importlib

_EXPORTS = {'sonic': ('.sonic', None),
 'delayed_visualizable_image': ('instinctlab.envs.mdp.observations.exteroception', 'delayed_visualizable_image'),
 'JointPositionActionCfg': ('isaaclab.envs.mdp.actions.actions_cfg', 'JointPositionActionCfg'),
 'apply_external_force_torque': ('isaaclab.envs.mdp.events', 'apply_external_force_torque'),
 'push_by_setting_velocity': ('isaaclab.envs.mdp.events', 'push_by_setting_velocity'),
 'randomize_rigid_body_mass': ('isaaclab.envs.mdp.events', 'randomize_rigid_body_mass'),
 'randomize_rigid_body_material': ('isaaclab.envs.mdp.events', 'randomize_rigid_body_material'),
 'reset_joints_by_scale': ('isaaclab.envs.mdp.events', 'reset_joints_by_scale'),
 'reset_root_state_uniform': ('isaaclab.envs.mdp.events', 'reset_root_state_uniform'),
 'base_ang_vel': ('isaaclab.envs.mdp.observations', 'base_ang_vel'),
 'base_lin_vel': ('isaaclab.envs.mdp.observations', 'base_lin_vel'),
 'generated_commands': ('isaaclab.envs.mdp.observations', 'generated_commands'),
 'height_scan': ('isaaclab.envs.mdp.observations', 'height_scan'),
 'joint_pos_rel': ('isaaclab.envs.mdp.observations', 'joint_pos_rel'),
 'joint_vel_rel': ('isaaclab.envs.mdp.observations', 'joint_vel_rel'),
 'last_action': ('isaaclab.envs.mdp.observations', 'last_action'),
 'projected_gravity': ('isaaclab.envs.mdp.observations', 'projected_gravity'),
 'action_rate_l2': ('isaaclab.envs.mdp.rewards', 'action_rate_l2'),
 'ang_vel_xy_l2': ('isaaclab.envs.mdp.rewards', 'ang_vel_xy_l2'),
 'base_height_l2': ('isaaclab.envs.mdp.rewards', 'base_height_l2'),
 'flat_orientation_l2': ('isaaclab.envs.mdp.rewards', 'flat_orientation_l2'),
 'is_alive': ('isaaclab.envs.mdp.rewards', 'is_alive'),
 'joint_acc_l2': ('isaaclab.envs.mdp.rewards', 'joint_acc_l2'),
 'joint_deviation_l1': ('isaaclab.envs.mdp.rewards', 'joint_deviation_l1'),
 'joint_pos_limits': ('isaaclab.envs.mdp.rewards', 'joint_pos_limits'),
 'joint_vel_l2': ('isaaclab.envs.mdp.rewards', 'joint_vel_l2'),
 'lin_vel_z_l2': ('isaaclab.envs.mdp.rewards', 'lin_vel_z_l2'),
 'track_ang_vel_z_exp': ('isaaclab.envs.mdp.rewards', 'track_ang_vel_z_exp'),
 'undesired_contacts': ('isaaclab.envs.mdp.rewards', 'undesired_contacts'),
 'bad_orientation': ('isaaclab.envs.mdp.terminations', 'bad_orientation'),
 'root_height_below_minimum': ('isaaclab.envs.mdp.terminations', 'root_height_below_minimum'),
 'time_out': ('isaaclab.envs.mdp.terminations', 'time_out'),
 'terrain_levels_vel': ('isaaclab_tasks.manager_based.locomotion.velocity.mdp.curriculums', 'terrain_levels_vel'),
 'feet_slide': ('isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards', 'feet_slide'),
 'track_lin_vel_xy_yaw_frame_exp': ('isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards',
                                    'track_lin_vel_xy_yaw_frame_exp'),
 'UniformLevelVelocityCommandCfg': ('unitree_rl_lab.tasks.locomotion.mdp.commands.velocity_command',
                                    'UniformLevelVelocityCommandCfg'),
 'lin_vel_cmd_levels': ('unitree_rl_lab.tasks.locomotion.mdp.curriculums', 'lin_vel_cmd_levels'),
 'energy': ('unitree_rl_lab.tasks.locomotion.mdp.rewards', 'energy'),
 'feet_gait': ('unitree_rl_lab.tasks.locomotion.mdp.rewards', 'feet_gait'),
 'foot_clearance_reward': ('unitree_rl_lab.tasks.locomotion.mdp.rewards', 'foot_clearance_reward'),
 'randomize_joint_default_pos': ('unitree_rl_lab.tasks.mimic.mdp.events', 'randomize_joint_default_pos'),
 'randomize_rigid_body_com': ('unitree_rl_lab.tasks.mimic.mdp.events', 'randomize_rigid_body_com'),
 'bad_anchor_ori': ('unitree_rl_lab.tasks.mimic.mdp.terminations', 'bad_anchor_ori'),
 'track_relative_body_ori_gaussian_lower_level_deadzone': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.balanced_terrain_rewards',
                                                           'track_relative_body_ori_gaussian_lower_level_deadzone'),
 'track_relative_body_pos_gaussian_lower_level_deadzone': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.balanced_terrain_rewards',
                                                           'track_relative_body_pos_gaussian_lower_level_deadzone'),
 'r3a_curriculum_gate_log': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums', 'r3a_curriculum_gate_log'),
 'terrain_easy_replay_stats': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums',
                               'terrain_easy_replay_stats'),
 'terrain_levels_motion_horizon': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums',
                                   'terrain_levels_motion_horizon'),
 'foot_path_and_state_targets': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.future_path_height',
                                 'foot_path_and_state_targets'),
 'track_relative_body_ang_vel_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                          'track_relative_body_ang_vel_gaussian'),
 'track_relative_body_lin_vel_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                          'track_relative_body_lin_vel_gaussian'),
 'track_relative_body_ori_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                      'track_relative_body_ori_gaussian'),
 'track_relative_body_pos_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                      'track_relative_body_pos_gaussian'),
 'track_sonic_anchor_lin_vel_xy': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                   'track_sonic_anchor_lin_vel_xy'),
 'track_sonic_anchor_ori_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                     'track_sonic_anchor_ori_gaussian'),
 'track_sonic_anchor_pos_xy_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                        'track_sonic_anchor_pos_xy_gaussian'),
 'track_sonic_anchor_rel_z_gaussian': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards',
                                       'track_sonic_anchor_rel_z_gaussian'),
 'PersistentPathNoProgress': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.path_progress_terminations',
                              'PersistentPathNoProgress'),
 'base_lin_vel_xy_ang_vel_z': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations',
                               'base_lin_vel_xy_ang_vel_z'),
 'depth_image_student': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations',
                         'depth_image_student'),
 'encoder_index': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations', 'encoder_index'),
 'foot_contact_binary': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations',
                         'foot_contact_binary'),
 'foot_height_scans': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations', 'foot_height_scans'),
 'foot_xy_in_torso_yaw_frame': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations',
                                'foot_xy_in_torso_yaw_frame'),
 'foot_slip_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards', 'foot_slip_penalty'),
 'foot_stumble_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards', 'foot_stumble_penalty'),
 'foot_swept_clearance_gaussian_reward': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards',
                                          'foot_swept_clearance_penalty'),
 'foot_unsupported_touchdown_binary_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards',
                                               'foot_unsupported_touchdown_binary_penalty'),
 'is_terminated': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards', 'is_terminated'),
 'joint_acc_l2_level_soft': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards',
                             'joint_acc_l2_level_soft'),
 'meta_action_rate_on_low_ref_lin_vel_xy_l2': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards',
                                               'meta_action_rate_on_low_ref_lin_vel_xy_l2'),
 'contact_duration_shortfall_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards',
                                        'contact_duration_shortfall_penalty'),
 'extra_contact_rising_edge_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards',
                                       'extra_contact_rising_edge_penalty'),
 'foot_ref_stance_gate': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards',
                          'foot_ref_stance_gate'),
 'foot_sidecar_legal_support_deficit_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards',
                                                'foot_sidecar_legal_support_deficit_penalty'),
 'foot_sidecar_stance_support_reward': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards',
                                        'foot_sidecar_stance_support_reward'),
 'illegal_out_of_window_penalty': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards',
                                   'illegal_out_of_window_penalty'),
 'sidecar_undesired_contacts': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_illegal_contact',
                                'sidecar_undesired_contacts'),
 'soft_landing': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.soft_landing', 'soft_landing'),
 'tcrs_contact_mask': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_contact_mask'),
 'tcrs_kb_confidence': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_kb_confidence'),
 'tcrs_rel_frame': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_rel_frame'),
 'tcrs_root_pos_w': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_root_pos_w'),
 'tcrs_root_quat_w': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_root_quat_w'),
 'tcrs_sole_pos_w': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_sole_pos_w'),
 'tcrs_valid_flag': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tcrs_observations', 'tcrs_valid_flag'),
 'TerrainAdaptiveTrackingCommandCfg': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tracking_z',
                                       'TerrainAdaptiveTrackingCommandCfg'),
 'motion_completed': ('unitree_rl_lab.tasks.perceptive_sonic.mdp.tracking_z', 'motion_completed')}

__all__ = list(_EXPORTS)

# The public reward shares its name with its module. Bind it before metric
# imports so Python's submodule attribute cannot shadow the callable.
from .soft_landing import soft_landing

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    path, attribute = _EXPORTS[name]
    module = _importlib.import_module(path, __name__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value
