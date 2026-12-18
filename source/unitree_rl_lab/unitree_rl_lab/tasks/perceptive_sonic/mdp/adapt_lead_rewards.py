"""Adapt-led rewards: stance/clearance/path positives + style hinge constraints.

Target form::

    r_t = r_adapt(stance, clearance, path_*) - λ_style C_style - λ_reg C_reg

Path following lives in ``mdp/trajectory_track_rewards.py`` as positives.
Style tracking cost (dimensionless hinge)::

    v_i = ReLU((e_i - ε_i(t)) / s_i)
    C_i = min(v_i, v_max)²
    C_i^exp = v_max² [1 - exp(-v_i² / v_max²)]
    C_eff = C_i · (1 - α · u)   # optional soft attenuation

``ε`` = allowed band; ``s`` = how fast cost grows past the band; ``v_max`` caps
fall-time explosions. Soft difficulty ``u`` defaults to curriculum *terrain level*
(not height-scanner geometry, which saturates early on stairs/gaps). Optional
``cost_atten_alpha`` further softens the post-band cost on hard rows.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from ..teacher_legacy_math import quat_error_magnitude
from ..teacher_reference_state import tracked_body_indexes as _get_body_indexes, body_pos_relative_robot_anchored

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from gear_sonic.envs.manager_env.mdp.commands import TrackingCommand


def track_error_anchor_pos_xy(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: TrackingCommand = env.command_manager.get_term(command_name)
    diff_xy = command.anchor_pos_w[:, :2] - command.robot_anchor_pos_w[:, :2]
    return torch.linalg.norm(diff_xy, dim=-1)


def track_error_anchor_ori(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: TrackingCommand = env.command_manager.get_term(command_name)
    return quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)


def track_error_relative_body_pos(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str] | None = None
) -> torch.Tensor:
    """Mean L2 body-position error under robot-root anchoring (no motion world-Z)."""
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    ref_pos = body_pos_relative_robot_anchored(command)
    err = torch.linalg.norm(ref_pos[:, tracked] - command.robot_body_pos_w[:, tracked], dim=-1)
    return err.mean(dim=-1)


def track_error_relative_body_ori(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    ang = quat_error_magnitude(
        command.body_quat_relative_w[:, tracked], command.robot_body_quat_w[:, tracked]
    )
    return ang.mean(dim=-1)


def track_error_body_linvel(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    vel_diff = command.body_lin_vel_w[:, tracked] - command.robot_body_lin_vel_w[:, tracked]
    return torch.linalg.norm(vel_diff, dim=-1).mean(dim=-1)


def track_error_body_angvel(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    w_diff = command.body_ang_vel_w[:, tracked] - command.robot_body_ang_vel_w[:, tracked]
    return torch.linalg.norm(w_diff, dim=-1).mean(dim=-1)
