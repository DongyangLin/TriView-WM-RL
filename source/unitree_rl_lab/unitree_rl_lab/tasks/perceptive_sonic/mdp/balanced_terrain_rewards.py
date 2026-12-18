"""Terrain-level tolerances for lower-body motion tracking."""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from .perceptive_rewards import _finite_reward, terrain_curriculum_level_gate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_tracking_deadzone(
    env: ManagerBasedRLEnv,
    dead_lo: float = 0.0,
    dead_hi: float = 0.05,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Smooth error dead-zone that grows with curriculum terrain level.

    ``δ = dead_lo + (dead_hi - dead_lo) · u``, ``u ∈ [0, 1]`` from terrain level.
    Used only for lower-limb / foot reference tracking so hard rows tolerate
    plant corrections without globally weakening upper-body style.
    """
    lo = float(dead_lo)
    hi = float(dead_hi)
    if lo < 0.0 or hi < lo:
        raise ValueError(f"dead_lo/hi must satisfy 0 <= lo <= hi, got {lo}, {hi}")
    u = terrain_curriculum_level_gate(env, terrain_name=terrain_name)
    return lo + (hi - lo) * u


def _pos_gauss_with_deadzone(
    err: torch.Tensor,
    *,
    std: float | torch.Tensor,
    maha_coef: float,
    deadzone: float | torch.Tensor,
) -> torch.Tensor:
    """``exp(-maha · (ReLU(e − δ)/σ)²)`` — free band inside ``δ`` (positive)."""
    if torch.is_tensor(deadzone):
        eff = torch.relu(err - deadzone.to(device=err.device, dtype=err.dtype))
    else:
        eff = torch.relu(err - float(deadzone))
    if torch.is_tensor(std):
        sigma = std.to(device=err.device, dtype=err.dtype).clamp(min=1e-06)
    else:
        sigma = max(float(std), 1e-06)
    coef = max(float(maha_coef), 0.0)
    return torch.exp(-coef * (eff / sigma).square())


def track_relative_body_pos_gaussian_lower_level_deadzone(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.45,
    maha_coef: float = 1.0,
    dead_lo: float = 0.02,
    dead_hi: float = 0.1,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Historical PosTrack lower-pos term: dead-zone grows with curriculum row.

    This deliberately remains separate from the current local-Δh function above
    so controlled R0 runs cannot silently inherit a post-09-20 semantic change.
    """
    from .adapt_lead_rewards import track_error_relative_body_pos

    err = track_error_relative_body_pos(env, command_name, body_names)
    dz = terrain_tracking_deadzone(env, dead_lo, dead_hi, terrain_name)
    return _finite_reward(_pos_gauss_with_deadzone(err, std=std, maha_coef=maha_coef, deadzone=dz))


def track_relative_body_ori_gaussian_lower_level_deadzone(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.5,
    maha_coef: float = 1.0,
    dead_lo: float = 0.1,
    dead_hi: float = 0.3,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Historical PosTrack lower-ori term: dead-zone grows with curriculum row."""
    from .adapt_lead_rewards import track_error_relative_body_ori

    err = track_error_relative_body_ori(env, command_name, body_names)
    dz = terrain_tracking_deadzone(env, dead_lo, dead_hi, terrain_name)
    return _finite_reward(_pos_gauss_with_deadzone(err, std=std, maha_coef=maha_coef, deadzone=dz))
