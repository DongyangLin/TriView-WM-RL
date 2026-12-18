"""Compatibility observations for unused repaired-reference diagnostics."""

from __future__ import annotations
import torch
from isaaclab.envs import ManagerBasedRLEnv


def _motion_cmd(env: ManagerBasedRLEnv, command_name: str = "motion"):
    return env.command_manager.get_term(command_name)


def tcrs_root_pos_w(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Current repaired root position ``(N, 3)``; zeros when ``tcrs_valid`` is false."""
    cmd = _motion_cmd(env, command_name)
    getter = getattr(cmd, "tcrs_root_pos_w", None)
    if callable(getter):
        return getter()
    return torch.zeros(env.num_envs, 3, device=env.device)


def tcrs_root_quat_w(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Current repaired root quat wxyz ``(N, 4)``."""
    cmd = _motion_cmd(env, command_name)
    getter = getattr(cmd, "tcrs_root_quat_w", None)
    if callable(getter):
        return getter()
    q = torch.zeros(env.num_envs, 4, device=env.device)
    q[:, 0] = 1.0
    return q


def tcrs_valid_flag(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """``(N, 1)`` float mask — 1 if repaired buffer is valid for this episode."""
    cmd = _motion_cmd(env, command_name)
    valid = getattr(cmd, "tcrs_valid", None)
    if torch.is_tensor(valid):
        return valid.float().unsqueeze(-1)
    return torch.zeros(env.num_envs, 1, device=env.device)


def tcrs_rel_frame(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Segment-local frame index ``(N, 1)`` = raw_abs - repair_segment_start."""
    cmd = _motion_cmd(env, command_name)
    getter = getattr(cmd, "tcrs_relative_frame", None)
    if callable(getter):
        return getter().float().unsqueeze(-1)
    return torch.zeros(env.num_envs, 1, device=env.device)


def tcrs_sole_pos_w(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Current Phase-A sole plan ``(N, 6)`` flattened L/R xyz; zeros if invalid."""
    cmd = _motion_cmd(env, command_name)
    getter = getattr(cmd, "tcrs_sole_pos_w", None)
    if callable(getter):
        sole = getter()
        return sole.reshape(env.num_envs, -1)
    return torch.zeros(env.num_envs, 6, device=env.device)


def tcrs_contact_mask(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Current Phase-A contact ``(N, 2)``."""
    cmd = _motion_cmd(env, command_name)
    getter = getattr(cmd, "tcrs_contact_mask", None)
    if callable(getter):
        return getter()
    return torch.zeros(env.num_envs, 2, device=env.device)


def tcrs_kb_confidence(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Phase-A key-body soft confidence ``(N, 1)`` in [0, 1]."""
    cmd = _motion_cmd(env, command_name)
    getter = getattr(cmd, "tcrs_kb_confidence", None)
    if callable(getter):
        return getter().float().unsqueeze(-1)
    conf = getattr(cmd, "tcrs_confidence", None)
    if torch.is_tensor(conf):
        return conf.float().unsqueeze(-1)
    return torch.zeros(env.num_envs, 1, device=env.device)
