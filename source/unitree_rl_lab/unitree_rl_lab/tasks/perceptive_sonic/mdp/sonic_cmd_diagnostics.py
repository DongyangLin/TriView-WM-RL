"""SONIC-relative command foot diagnostics (V5 step-1; no reward change).

Stashes Teacher/SONIC joint actions from the runner, maps them through the live
``JointPositionAction`` scale/offset, FK's sole centers in root-local frame, and
compares ``Δp_cmd = p_T - p_S`` to scheduled terrain correction under V4B ``m``.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
from .perceptive_rewards import _actual_sole_center

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def stash_teacher_sonic_joint_actions(
    env: ManagerBasedRLEnv, a_sonic: torch.Tensor, a_teacher: torch.Tensor
) -> None:
    """Called by the Teacher runner after residual→joint decode (pre ``env.step``)."""
    env._diag_a_sonic = a_sonic.detach()
    env._diag_a_teacher = a_teacher.detach()


def stash_action_authority_policy_stats(
    env: ManagerBasedRLEnv,
    mu_active: torch.Tensor,
    sigma_active: torch.Tensor,
    active_indices: torch.Tensor,
) -> None:
    """Stash PPO ``μ_Δa`` / ``σ`` on the active residual dims (pre ``env.step``)."""
    env._diag_mu_delta_a_active = mu_active.detach()
    env._diag_sigma_delta_a_active = sigma_active.detach()
    env._diag_delta_a_active_indices = active_indices.detach()


def _joint_targets_from_actions(
    env: ManagerBasedRLEnv, actions: torch.Tensor, *, action_term_name: str = "JointPositionAction"
) -> tuple[torch.Tensor, slice | list[int] | torch.Tensor]:
    """Mirror live ``JointAction.process_actions`` without mutating the term.

    Matches controller post-processing: ``q = clip(offset + scale ⊙ a)`` when
    ``cfg.clip`` is set; otherwise affine only. Joint order follows the term's
    ``_joint_ids`` / ``_joint_names`` (same as ``set_joint_position_target``).
    """
    term = env.action_manager.get_term(action_term_name)
    q = actions * term._scale + term._offset
    if getattr(term.cfg, "clip", None) is not None:
        q = torch.clamp(q, min=term._clip[:, :, 0], max=term._clip[:, :, 1])
    return (q, term._joint_ids)


def _write_joint_cmd(
    asset: Articulation,
    q_cmd: torch.Tensor,
    joint_ids: slice | list[int] | torch.Tensor,
    v_zero: torch.Tensor,
) -> None:
    if isinstance(joint_ids, slice):
        q_full = asset.data.joint_pos.clone()
        q_full[:, joint_ids] = q_cmd
        asset.write_joint_state_to_sim(q_full, v_zero)
    else:
        asset.write_joint_state_to_sim(q_cmd, v_zero[:, joint_ids], joint_ids=joint_ids)


def _sole_xyz_root_local_from_current(
    env: ManagerBasedRLEnv,
    *,
    asset_cfg: SceneEntityCfg,
    sole_center_offset_xy: tuple[float, float],
    sole_z_offset: float,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    sole_xy_w, sole_z = _actual_sole_center(
        asset, asset_cfg.body_ids, offset_xy=sole_center_offset_xy, offset_z=sole_z_offset
    )
    root_pos = asset.data.root_pos_w
    root_quat = asset.data.root_quat_w
    n_feet = sole_xy_w.shape[1]
    sole_w = torch.zeros(env.num_envs, n_feet, 3, device=sole_xy_w.device, dtype=sole_xy_w.dtype)
    sole_w[..., :2] = sole_xy_w
    sole_w[..., 2] = sole_z
    delta_w = sole_w - root_pos[:, None, :]
    quat = root_quat[:, None, :].expand(-1, n_feet, -1).reshape(-1, 4)
    return quat_apply_inverse(quat, delta_w.reshape(-1, 3)).reshape(env.num_envs, n_feet, 3)


def _fk_pair_sole_xyz_root_local(
    env: ManagerBasedRLEnv,
    q_sonic: torch.Tensor,
    q_teacher: torch.Tensor,
    joint_ids: slice | list[int] | torch.Tensor,
    *,
    asset_cfg: SceneEntityCfg,
    sole_center_offset_xy: tuple[float, float],
    sole_z_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Root-local sole XYZ for SONIC vs Teacher joint commands. Save/restore joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    q_saved = asset.data.joint_pos.clone()
    v_saved = asset.data.joint_vel.clone()
    v_zero = torch.zeros_like(v_saved)
    _write_joint_cmd(asset, q_sonic, joint_ids, v_zero)
    env.scene.write_data_to_sim()
    env.sim.forward()
    p_s = _sole_xyz_root_local_from_current(
        env,
        asset_cfg=asset_cfg,
        sole_center_offset_xy=sole_center_offset_xy,
        sole_z_offset=sole_z_offset,
    )
    _write_joint_cmd(asset, q_teacher, joint_ids, v_zero)
    env.scene.write_data_to_sim()
    env.sim.forward()
    p_t = _sole_xyz_root_local_from_current(
        env,
        asset_cfg=asset_cfg,
        sole_center_offset_xy=sole_center_offset_xy,
        sole_z_offset=sole_z_offset,
    )
    asset.write_joint_state_to_sim(q_saved, v_saved)
    env.scene.write_data_to_sim()
    env.sim.forward()
    return (p_s, p_t)
