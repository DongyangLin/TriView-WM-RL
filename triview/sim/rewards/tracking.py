"""Robot-relative motion-tracking rewards."""

from __future__ import annotations
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from triview.sim.backend.rotations import quat_apply, quat_error_magnitude
from triview.sim.backend.sole_fk import SOLE_OFFSET_LOCAL

_FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def _gauss_from_unit_sq(err_over_sigma_sq: torch.Tensor, maha_coef: float = 0.5) -> torch.Tensor:
    """Gaussian kernel on already-normalized squared error.

    Default ``maha_coef=0.5`` keeps historical KeyBody ``exp(-0.5 (e/σ)^2)``.
    SONIC / AdaptLead-style tables use ``exp(-(e/σ)^2)`` → pass ``maha_coef=1.0``.
    """
    coef = max(float(maha_coef), 0.0)
    return torch.exp(-coef * err_over_sigma_sq)


def track_sonic_anchor_pos_xy_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std_xy: float = 0.3,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense anchor XY cost relative to the raw motion reference.

    Keeps global pelvis trajectory tied to frozen SONIC / motion-lib anchor while
    terrain KB supervises feet only. Pair with a negative env weight.
    """
    cmd = _motion_cmd(env, command_name)
    err = torch.linalg.norm(cmd.anchor_pos_w[:, :2] - cmd.robot_anchor_pos_w[:, :2], dim=-1)
    sigma = max(float(std_xy), 1e-06)
    return 1.0 - _gauss_from_unit_sq((err / sigma).square(), maha_coef)


def track_sonic_anchor_rel_z_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    asset_cfg: SceneEntityCfg | None = None,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
    std_z: float = 0.45,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Pelvis height above mean sole Z vs raw motion; looser than global XYZ.

    ``rel_z = anchor_z - mean(ref_sole_z)`` compared to the robot analogue.
    This avoids fighting planted feet when Phase-A root quality is weak.
    """
    cmd = _motion_cmd(env, command_name)
    ref_sole = ref_sole_pos_w(
        env, command_name, foot_body_names=_FOOT_BODY_NAMES, sole_offset_local=sole_offset_local
    )
    ref_rel_z = cmd.anchor_pos_w[:, 2] - ref_sole[..., 2].mean(dim=-1)
    robot_sole = robot_sole_pos_w(
        env,
        ensure_two_foot_entity(env, asset_cfg, name="robot"),
        sole_offset_local=sole_offset_local,
    )
    robot_rel_z = cmd.robot_anchor_pos_w[:, 2] - robot_sole[..., 2].mean(dim=-1)
    err = (robot_rel_z - ref_rel_z).abs()
    sigma = max(float(std_z), 1e-06)
    return 1.0 - _gauss_from_unit_sq((err / sigma).square(), maha_coef)


def _lin_vel_xy_sigma(
    ref_speed: torch.Tensor,
    *,
    std_v: float | None,
    std_v_lo: float,
    std_v_hi: float,
    ref_speed_lo: float,
    ref_speed_hi: float,
) -> torch.Tensor:
    """Per-env σ_v for planar velocity Gaussian (legacy scalar or speed gate)."""
    if std_v is not None:
        return torch.full(
            (ref_speed.shape[0],),
            max(float(std_v), 1e-06),
            device=ref_speed.device,
            dtype=ref_speed.dtype,
        )
    lo_s = float(ref_speed_lo)
    hi_s = float(ref_speed_hi)
    if hi_s <= lo_s:
        raise ValueError(f"ref_speed_lo/hi must satisfy lo < hi, got {lo_s}, {hi_s}")
    u = ((ref_speed - lo_s) / (hi_s - lo_s)).clamp(0.0, 1.0)
    sigma = float(std_v_lo) + (float(std_v_hi) - float(std_v_lo)) * u
    return sigma.clamp(min=1e-06)


def track_sonic_anchor_lin_vel_xy(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std_v: float | None = None,
    std_v_lo: float = 0.2,
    std_v_hi: float = 0.5,
    ref_speed_lo: float = 0.25,
    ref_speed_hi: float = 0.45,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian on raw-motion **anchor body** planar velocity (world).

    Body identity: ``cfg.anchor_body`` (TriView = ``"pelvis"``), which
    is G1's floating-base / root link — **not** ``torso_link``. Both sides use
    the same name via ``motion_anchor_body_index`` / ``robot_anchor_body_index``.

    Sources (world frame, current motion time)::

        v_raw   = motion_lib.get_body_lin_vel_w(...)[:, pelvis]
        v_robot = robot.data.body_lin_vel_w[:, pelvis]
        r = exp(-maha_coef * ||v_robot_xy - v_raw_xy||^2 / σ_v^2)

    Uses **raw motion-lib** velocities (``TrackingCommand.anchor_lin_vel_w``).
    TerrainAdaptive only rebases ``anchor_pos_w`` XY; it does **not** replace
    these with Phase-A ``tcrs_root_lin_vel``. Omit ``vz`` so stair elevation
    changes are not forced back to flat-clip vertical speed.

    ``σ_v`` is gated by reference planar speed ``‖(v_x, v_y)‖``:
    ``≤ ref_speed_lo → std_v_lo``, ``≥ ref_speed_hi → std_v_hi``, linear mid.
    Legacy scalar ``std_v`` (if set) overrides the speed gate.
    """
    cmd = _motion_cmd(env, command_name)
    v_ref = cmd.anchor_lin_vel_w[:, :2]
    err = cmd.robot_anchor_lin_vel_w[:, :2] - v_ref
    sigma = _lin_vel_xy_sigma(
        v_ref.norm(dim=-1),
        std_v=std_v,
        std_v_lo=std_v_lo,
        std_v_hi=std_v_hi,
        ref_speed_lo=ref_speed_lo,
        ref_speed_hi=ref_speed_hi,
    )
    reward = _gauss_from_unit_sq((err / sigma.unsqueeze(-1)).square().sum(dim=-1), maha_coef)
    if hasattr(env, "landing_history"):
        from triview.training.landing import progress_deficit
        term = env.termination_manager.get_term_cfg("persistent_path_no_progress").func
        older = term.reference_xy_history[(term.history_index - 11) % term.history_length]
        reward = reward - progress_deficit(cmd.anchor_pos_w[:, :2], cmd.robot_anchor_pos_w[:, :2],
                                            older, err, term.valid_steps >= 11)
    return reward


def track_anchor_ori_neg_gaussian(
    env: ManagerBasedRLEnv, command_name: str = "motion", std: float = 0.25, maha_coef: float = 0.5
) -> torch.Tensor:
    """Dense anchor-ori cost with no AdaptLead / terrain hinge dead-zone.

    ``e = quat_error_magnitude(q_ref, q_robot)`` (rad), then::

        C = 1 - exp(-maha_coef (e / σ)^2) ∈ [0, 1)

    Default ``maha_coef=0.5``. SONIC-table alignment uses ``maha_coef=1.0``.
    Small errors → small cost; large errors saturate toward 1. Pair with a
    negative env weight (V3.1 style bucket uses ``weight=-0.25`` on
    ``track_sonic_anchor_ori``).
    """
    cmd = _motion_cmd(env, command_name)
    err = quat_error_magnitude(cmd.anchor_quat_w, cmd.robot_anchor_quat_w)
    return 1.0 - _gauss_from_unit_sq((err / max(float(std), 1e-06)).square(), maha_coef)


def track_relative_body_pos_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.1,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense mean relative body-position cost: ``1 - exp(-maha_coef (e/σ)^2)``."""
    from .tracking_errors import track_error_relative_body_pos

    err = track_error_relative_body_pos(env, command_name, body_names)
    return 1.0 - _gauss_from_unit_sq((err / max(float(std), 1e-06)).square(), maha_coef)


def track_relative_body_ori_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.25,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense mean relative body-ori cost: ``1 - exp(-maha_coef (e/σ)^2)``."""
    from .tracking_errors import track_error_relative_body_ori

    err = track_error_relative_body_ori(env, command_name, body_names)
    return 1.0 - _gauss_from_unit_sq((err / max(float(std), 1e-06)).square(), maha_coef)


def track_sonic_anchor_pos_xy_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std_xy: float = 0.3,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_sonic_anchor_pos_xy_neg_gaussian``."""
    return 1.0 - track_sonic_anchor_pos_xy_neg_gaussian(
        env, command_name=command_name, std_xy=std_xy, maha_coef=maha_coef
    )


def track_sonic_anchor_rel_z_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    asset_cfg: SceneEntityCfg | None = None,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
    std_z: float = 0.5,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_sonic_anchor_rel_z_neg_gaussian``."""
    return 1.0 - track_sonic_anchor_rel_z_neg_gaussian(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        sole_offset_local=sole_offset_local,
        std_z=std_z,
        maha_coef=maha_coef,
    )


def track_sonic_anchor_ori_gaussian(
    env: ManagerBasedRLEnv, command_name: str = "motion", std: float = 0.4, maha_coef: float = 1.0
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_anchor_ori_neg_gaussian``."""
    return 1.0 - track_anchor_ori_neg_gaussian(
        env, command_name=command_name, std=std, maha_coef=maha_coef
    )


def track_relative_body_pos_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.3,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_relative_body_pos_neg_gaussian``."""
    return 1.0 - track_relative_body_pos_neg_gaussian(
        env, command_name=command_name, body_names=body_names, std=std, maha_coef=maha_coef
    )


def track_relative_body_ori_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.4,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_relative_body_ori_neg_gaussian``."""
    return 1.0 - track_relative_body_ori_neg_gaussian(
        env, command_name=command_name, body_names=body_names, std=std, maha_coef=maha_coef
    )


def track_relative_body_lin_vel_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 1.0,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian on mean body linear-velocity MSE (gear_sonic style).

    ``r = exp(-maha_coef · mean_j ‖v_j − v̂_j‖² / σ²)`` over selected bodies.
    """
    from triview.sim.motion.path import tracked_body_indexes as _get_body_indexes

    cmd = _motion_cmd(env, command_name)
    tracked = _get_body_indexes(cmd, body_names)
    vel_diff = cmd.body_lin_vel_w[:, tracked] - cmd.robot_body_lin_vel_w[:, tracked]
    mean_sq = (vel_diff * vel_diff).sum(dim=-1).mean(dim=-1)
    sigma = max(float(std), 1e-06)
    return _gauss_from_unit_sq(mean_sq / (sigma * sigma), maha_coef)


def track_relative_body_ang_vel_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 3.14,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian on mean body angular-velocity MSE (gear_sonic style)."""
    from triview.sim.motion.path import tracked_body_indexes as _get_body_indexes

    cmd = _motion_cmd(env, command_name)
    tracked = _get_body_indexes(cmd, body_names)
    vel_diff = cmd.body_ang_vel_w[:, tracked] - cmd.robot_body_ang_vel_w[:, tracked]
    mean_sq = (vel_diff * vel_diff).sum(dim=-1).mean(dim=-1)
    sigma = max(float(std), 1e-06)
    return _gauss_from_unit_sq(mean_sq / (sigma * sigma), maha_coef)


def _motion_cmd(env: ManagerBasedRLEnv, command_name: str = "motion"):
    return env.command_manager.get_term(command_name)


def ensure_two_foot_entity(
    env: ManagerBasedRLEnv,
    entity_cfg: SceneEntityCfg | None,
    *,
    name: str,
    body_names: tuple[str, ...] | list[str] = _FOOT_BODY_NAMES,
) -> SceneEntityCfg:
    """Resolve ``SceneEntityCfg`` to exactly two feet in L/R order.

    Isaac Lab defaults ``body_ids=slice(None)`` (all bodies). Checking
    ``body_ids is None`` therefore skips ``resolve`` and silently indexes ~30
    links — the KeyBody long-train crash mode.
    """
    if entity_cfg is None:
        entity_cfg = SceneEntityCfg(name, body_names=list(body_names), preserve_order=True)
    if entity_cfg.body_names is None:
        entity_cfg.body_names = list(body_names)
    entity_cfg.preserve_order = True
    body_ids = entity_cfg.body_ids
    needs_resolve = (
        isinstance(body_ids, slice)
        or isinstance(body_ids, int)
        or (not hasattr(body_ids, "__len__"))
        or (len(body_ids) != 2)
    )
    if needs_resolve:
        entity_cfg.resolve(env.scene)
    body_ids = entity_cfg.body_ids
    if isinstance(body_ids, (slice, int)) or len(body_ids) != 2:
        raise ValueError(
            f"{name} foot entity must resolve to 2 bodies (L/R); got body_ids={body_ids!r}, body_names={entity_cfg.body_names!r}"
        )
    return entity_cfg


def robot_sole_pos_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg | None = None,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
) -> torch.Tensor:
    """World sole centers ``(N, 2, 3)`` = ankle pose ⊕ rotated ``SOLE_OFFSET_LOCAL``."""
    asset_cfg = ensure_two_foot_entity(env, asset_cfg, name="robot")
    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    foot_pos = asset.data.body_pos_w[:, body_ids, :]
    foot_quat = asset.data.body_quat_w[:, body_ids, :]
    if foot_pos.shape[-2] != 2:
        raise RuntimeError(
            f"robot_sole_pos_w expected (N, 2, 3); got foot_pos.shape={tuple(foot_pos.shape)}"
        )
    off = torch.tensor(sole_offset_local, device=env.device, dtype=foot_pos.dtype).view(1, 1, 3)
    off = off.expand(foot_pos.shape[0], foot_pos.shape[1], 3)
    return foot_pos + quat_apply(foot_quat, off)


def ref_sole_pos_w(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    foot_body_names: tuple[str, ...] | list[str] = _FOOT_BODY_NAMES,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
) -> torch.Tensor:
    """Raw motion-lib sole centers ``(N, 2, 3)`` (ankle ⊕ ``SOLE_OFFSET_LOCAL``)."""
    from triview.sim.motion.path import tracked_body_indexes as _get_body_indexes

    cmd = _motion_cmd(env, command_name)
    foot_ids = _get_body_indexes(cmd, list(foot_body_names))
    ankle_pos = cmd.body_pos_w[:, foot_ids, :]
    ankle_quat = cmd.body_quat_w[:, foot_ids, :]
    if ankle_pos.shape[-2] != 2:
        raise RuntimeError(
            f"ref_sole_pos_w expected (N, 2, 3); got ankle_pos.shape={tuple(ankle_pos.shape)}"
        )
    off = torch.tensor(sole_offset_local, device=env.device, dtype=ankle_pos.dtype).view(1, 1, 3)
    off = off.expand(ankle_pos.shape[0], ankle_pos.shape[1], 3)
    return ankle_pos + quat_apply(ankle_quat, off)
