"""Perceptive SONIC Teacher foot / terrain rewards (doc §15).

Uses env-side foot height scanners + contact forces. Algorithm does not own sensors.
"""

from __future__ import annotations
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from ..teacher_legacy_math import quat_apply
from .foothold_intent_math import remove_zero_force_sigmoid_tail
from .reward_math import (
    feet_stumble_loss,
    footprint_support_fraction,
    gated_sum,
    footprint_guard_drop_fraction,
    sanitize_nonfinite,
    swing_clearance_gaussian_kernel,
    unsupported_touchdown_binary_loss,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _as_ray_caster(env: ManagerBasedRLEnv, cfg: SceneEntityCfg) -> RayCaster:
    return env.scene.sensors[cfg.name]


def _finite_reward(x: torch.Tensor) -> torch.Tensor:
    """Belt-and-suspenders: never return NaN/Inf rewards into the PPO buffer."""
    return sanitize_nonfinite(x, nan=0.0, posinf=0.0, neginf=0.0)


def _publish_r3a_reward_diagnostics(
    env: ManagerBasedRLEnv, metrics: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> None:
    """Expose masked per-foot diagnostics for the Teacher TensorBoard logger.

    Values stay on device and only the latest simulator step is retained.  The
    runner reduces them globally and by terrain column; this avoids a GPU→CPU
    synchronization in every reward call.
    """
    store = getattr(env, "_r3a_reward_diagnostics", None)
    if store is None:
        store = {}
        env._r3a_reward_diagnostics = store
    for name, (value, mask) in metrics.items():
        store[name] = (value.detach(), mask.detach())


def _terrain_type_names_by_column(env: ManagerBasedRLEnv) -> list[str]:
    """Return terrain-generator sub-terrain name for each terrain column."""
    terrain = getattr(env.scene, "terrain", None)
    origins = getattr(terrain, "terrain_origins", None)
    if terrain is None or origins is None:
        return []
    num_cols = int(origins.shape[1])
    cache_key = "_perceptive_sonic_terrain_type_names_by_column"
    cached = getattr(env, cache_key, None)
    if isinstance(cached, list) and len(cached) == num_cols:
        return cached
    cfg = getattr(terrain, "cfg", None)
    gen = getattr(cfg, "terrain_generator", None) if cfg is not None else None
    mixed_names = getattr(gen, "column_type_names", None)
    if callable(mixed_names):
        names = list(mixed_names())
        if len(names) == num_cols:
            setattr(env, cache_key, names)
            return names
    sub_terrains = getattr(gen, "sub_terrains", None)
    if not sub_terrains:
        names = ["unknown"] * num_cols
        setattr(env, cache_key, names)
        return names
    terrain_names = list(sub_terrains.keys())
    proportions = [float(getattr(sub_terrains[name], "proportion", 0.0)) for name in terrain_names]
    total = sum((max(p, 0.0) for p in proportions))
    if total <= 0.0:
        names = ["unknown"] * num_cols
        setattr(env, cache_key, names)
        return names
    cdf, running = ([], 0.0)
    for p in proportions:
        running += max(p, 0.0) / total
        cdf.append(running)
    out: list[str] = []
    for col in range(num_cols):
        q = col / max(num_cols, 1) + 0.001
        idx = 0
        while idx < len(cdf) - 1 and q >= cdf[idx]:
            idx += 1
        out.append(terrain_names[idx])
    setattr(env, cache_key, out)
    return out


def _env_on_terrain_types(env: ManagerBasedRLEnv, type_names: Sequence[str]) -> torch.Tensor:
    """Bool mask ``(N,)``: True when this env's PECP column name is in ``type_names``."""
    device = env.device
    n = int(env.num_envs)
    if not type_names:
        return torch.zeros(n, device=device, dtype=torch.bool)
    terrain = getattr(env.scene, "terrain", None)
    terrain_types = getattr(terrain, "terrain_types", None) if terrain is not None else None
    if terrain_types is None:
        return torch.zeros(n, device=device, dtype=torch.bool)
    col_names = _terrain_type_names_by_column(env)
    if not col_names:
        return torch.zeros(n, device=device, dtype=torch.bool)
    name_set = {str(name) for name in type_names}
    cols = [idx for idx, name in enumerate(col_names) if str(name) in name_set]
    if not cols:
        return torch.zeros(n, device=device, dtype=torch.bool)
    cols_t = torch.as_tensor(cols, device=device, dtype=terrain_types.dtype)
    return (terrain_types[:, None] == cols_t[None, :]).any(dim=1)


def _validate_paired_body_semantics(
    asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, *, caller: str
) -> None:
    """Reject a silent left/right permutation between asset and contact lanes."""
    asset_names = list(asset_cfg.body_names or [])
    sensor_names = list(sensor_cfg.body_names or [])
    if asset_names != sensor_names:
        raise ValueError(
            f"{caller}: asset/contact foot order differs: asset={asset_names}, contact={sensor_names}. Set preserve_order=True."
        )


def _foot_terrain_heights(scanner: RayCaster) -> torch.Tensor:
    """Terrain hit heights ``(N, N_f)``; non-finite hits → deep hole."""
    hits = scanner.data.ray_hits_w[..., 2]
    return torch.where(torch.isfinite(hits), hits, torch.full_like(hits, -1000.0))


def _foot_gaps(
    asset: Articulation, body_id: int, scanner: RayCaster, sole_z_offset: float
) -> torch.Tensor:
    """Per-sample sole–terrain gap ``g = z_sole - h`` with shape ``(N, N_f)``."""
    sole_z = asset.data.body_pos_w[:, body_id, 2] + sole_z_offset
    terrain_z = _foot_terrain_heights(scanner)
    return sole_z.unsqueeze(-1) - terrain_z


def _stance_contact(
    contact_sensor: ContactSensor, body_ids: Sequence[int] | torch.Tensor, force_threshold: float
) -> torch.Tensor:
    """Binary contact ``c_f`` with shape ``(N, B_f)``."""
    forces = contact_sensor.data.net_forces_w[:, body_ids, :]
    return torch.linalg.norm(forces, dim=-1) > force_threshold


def _stance_contact_confidence(
    contact_sensor: ContactSensor,
    body_ids: Sequence[int] | torch.Tensor,
    force_threshold: float,
    *,
    soft: bool = False,
    force_soft_scale: float | None = None,
) -> torch.Tensor:
    """Contact confidence in ``[0, 1]`` with shape ``(N, B_f)``.

    Hard mode matches :func:`_stance_contact`. Soft mode uses a sigmoid on
    force magnitude so swing↔stance does not square-wave at the threshold.
    """
    force_mag = torch.linalg.norm(contact_sensor.data.net_forces_w[:, body_ids, :], dim=-1)
    if not soft:
        return (force_mag > float(force_threshold)).to(force_mag.dtype)
    scale = (
        float(force_soft_scale)
        if force_soft_scale is not None
        else max(0.35 * float(force_threshold), 1.0)
    )
    return torch.sigmoid((force_mag - float(force_threshold)) / scale)


_DEFAULT_SWING_CLEARANCE_DISABLE_TERRAIN: tuple[str, ...] = ("flat", "rough", "rough_pyramid_slope")
_DEFAULT_SWEPT_CLEARANCE_DISABLE_TERRAIN: tuple[str, ...] = (
    "flat",
    "rough",
    "rough_pyramid_slope",
    "long_slope_course",
)


def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Extract yaw from Isaac Lab's scalar-first quaternion convention."""
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate arbitrary leading batches of XY vectors by broadcastable yaw."""
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    x, y = xy.unbind(dim=-1)
    return torch.stack((cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y), dim=-1)


def _actual_sole_center(
    asset: Articulation,
    body_ids: Sequence[int] | torch.Tensor,
    *,
    offset_xy: tuple[float, float],
    offset_z: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Live sole-center position matching the sidecar's FK contact point."""
    body_pos = asset.data.body_pos_w[:, body_ids]
    body_quat = asset.data.body_quat_w[:, body_ids]
    local = torch.as_tensor(
        (*offset_xy, float(offset_z)), device=body_pos.device, dtype=body_pos.dtype
    ).view(1, 1, 3)
    sole = body_pos + quat_apply(body_quat, local.expand_as(body_pos))
    return (sole[..., :2], sole[..., 2])


def _support_fraction(
    asset: Articulation,
    body_ids: Sequence[int] | torch.Tensor,
    scanners: Sequence[RayCaster],
    support_eps: float,
    sole_z_offset: float,
) -> torch.Tensor:
    """Per-foot sole support fraction with shape ``(N, 2)``."""
    supports = []
    for i, scanner in enumerate(scanners):
        gaps = _foot_gaps(asset, int(body_ids[i]), scanner, sole_z_offset)
        supports.append((gaps.abs() < support_eps).float().mean(dim=-1))
    return torch.stack(supports, dim=-1)


def _post_touchdown_gate(
    contact_sensor: ContactSensor,
    contact_ids: Sequence[int] | torch.Tensor,
    *,
    force_threshold: float,
    min_air_time: float,
    post_touchdown_s: float,
    soft: bool = False,
    force_soft_scale: float | None = None,
    air_soft_scale: float | None = None,
    contact_decay_tau: float | None = None,
) -> torch.Tensor:
    """Gate the short settling window following a real flight→contact touchdown.

    Hard mode is the legacy rectangular window. Soft mode uses continuous
    contact confidence, a soft min-air gate, and an exponential contact-time
    decay so the score rises and fades without 0↔1 edges.
    """
    if not soft:
        contact = _stance_contact(contact_sensor, contact_ids, force_threshold)
        contact_time = contact_sensor.data.current_contact_time[:, contact_ids]
        last_air_time = contact_sensor.data.last_air_time[:, contact_ids]
        return (
            contact
            & (contact_time > 0.0)
            & (contact_time <= post_touchdown_s)
            & (last_air_time >= min_air_time)
        )
    contact_f = _stance_contact_confidence(
        contact_sensor, contact_ids, force_threshold, soft=True, force_soft_scale=force_soft_scale
    )
    contact_time = contact_sensor.data.current_contact_time[:, contact_ids]
    last_air_time = contact_sensor.data.last_air_time[:, contact_ids]
    air_scale = (
        float(air_soft_scale)
        if air_soft_scale is not None
        else max(0.25 * float(min_air_time), 0.001)
    )
    g_air = torch.sigmoid((last_air_time - float(min_air_time)) / air_scale)
    tau = (
        float(contact_decay_tau)
        if contact_decay_tau is not None
        else max(float(post_touchdown_s), 0.001)
    )
    decay = torch.exp(-contact_time.clamp(min=0.0) / tau)
    decay = torch.where(contact_time > 0.0, decay, torch.zeros_like(decay))
    return contact_f * g_air * decay


def _actual_stance_support_terms(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    support_eps: float,
    force_threshold: float,
    sole_z_offset: float,
    max_support_height_error: float,
    force_soft_scale: float,
    support_soft_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return smooth actual ``(reward, contact_gate, per_foot_support)``.

    The support geometry is the real scanner footprint under each foot.  A
    zero-force correction removes the non-zero sigmoid tail in flight, so the
    normalized score cannot be farmed while both feet are airborne.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    scanners = (
        _as_ray_caster(env, left_height_scanner_cfg),
        _as_ray_caster(env, right_height_scanner_cfg),
    )
    if len(asset_cfg.body_ids) != 2 or len(sensor_cfg.body_ids) != 2:
        raise ValueError("actual stance support expects exactly two foot bodies")
    _validate_paired_body_semantics(asset_cfg, sensor_cfg, caller="actual stance support")
    support = torch.stack(
        tuple(
            (
                footprint_support_fraction(
                    scanner.data.ray_hits_w[..., 2],
                    support_eps=support_eps,
                    expected_sole_z=asset.data.body_pos_w[:, int(asset_cfg.body_ids[foot_index]), 2]
                    + float(sole_z_offset),
                    max_height_error=max_support_height_error,
                    soft=True,
                    soft_scale=support_soft_scale,
                )
                for foot_index, scanner in enumerate(scanners)
            )
        ),
        dim=-1,
    )
    raw_contact = _stance_contact_confidence(
        contact_sensor,
        sensor_cfg.body_ids,
        force_threshold,
        soft=True,
        force_soft_scale=force_soft_scale,
    )
    contact = remove_zero_force_sigmoid_tail(
        raw_contact, force_threshold=force_threshold, force_soft_scale=force_soft_scale
    )
    contact_mass = contact.sum(dim=-1)
    contact_gate = contact_mass.clamp(0.0, 1.0)
    quality = (contact * support).sum(dim=-1) / contact_mass.clamp(min=1e-06)
    reward = _finite_reward(contact_gate * quality)
    return (reward, contact_gate, support)


def foot_unsupported_touchdown_binary_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    support_eps: float = 0.02,
    force_threshold: float = 50.0,
    min_air_time: float = 0.08,
    sole_z_offset: float = -0.035,
    min_support: float = 1.0,
    disable_terrain_type_names: Sequence[str] | None = None,
) -> torch.Tensor:
    """Rising-edge touchdown: 1 if sole support < ``min_support`` (per foot).

    Hard footprint fraction + first contact sample after ``min_air_time`` flight.
    Sums over feet that touch down on this step.

    ``disable_terrain_type_names`` zeros the penalty on matching PECP columns
    (e.g. ``rough`` / ``rough_pyramid_slope``), where partial sole contact is
    expected from noise / incline rather than edge/hole touchdowns.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = asset_cfg.body_ids
    contact_ids = sensor_cfg.body_ids
    scanners = (
        _as_ray_caster(env, left_height_scanner_cfg),
        _as_ray_caster(env, right_height_scanner_cfg),
    )
    support = _support_fraction(asset, body_ids, scanners, support_eps, sole_z_offset)
    contact = _stance_contact(contact_sensor, contact_ids, force_threshold)
    contact_time = contact_sensor.data.current_contact_time[:, contact_ids]
    last_air_time = contact_sensor.data.last_air_time[:, contact_ids]
    step_dt = float(getattr(env, "step_dt", 0.02) or 0.02)
    gate = (
        contact
        & (contact_time > 0.0)
        & (contact_time <= step_dt * 1.01)
        & (last_air_time >= float(min_air_time))
    )
    loss = unsupported_touchdown_binary_loss(support, gate, min_support=min_support)
    if disable_terrain_type_names:
        disabled = _env_on_terrain_types(env, disable_terrain_type_names)
        loss = loss * (~disabled).to(dtype=loss.dtype)
    return _finite_reward(loss)


def foot_edge_margin_touchdown_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    left_guard_scanner_cfg: SceneEntityCfg,
    right_guard_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    support_eps: float = 0.02,
    min_support: float = 0.9,
    edge_drop: float = 0.02,
    outer_grid_shape: tuple[int, int] = (6, 11),
    force_threshold: float = 15.0,
    min_air_time: float = 0.08,
    post_touchdown_s: float = 0.1,
    disable_terrain_type_names: Sequence[str] | None = None,
) -> torch.Tensor:
    """Diagnostic penalty for a touchdown whose guard ring sees a sharp drop.

    The 20×10 cm scan tests only its perimeter, i.e. the 2 cm border outside
    the sole.  This is intentionally independent of inner-foot support:
    a low-margin touchdown with incomplete support must receive both this
    precursor penalty and ``unsupported_touchdown``.  It is restricted to a
    short post-touchdown window, so a stable stance is not charged once per
    simulation frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = asset_cfg.body_ids
    contact_ids = sensor_cfg.body_ids
    inner_scanners = (
        _as_ray_caster(env, left_height_scanner_cfg),
        _as_ray_caster(env, right_height_scanner_cfg),
    )
    guard_scanners = (
        _as_ray_caster(env, left_guard_scanner_cfg),
        _as_ray_caster(env, right_guard_scanner_cfg),
    )
    support, guard_fraction, guard_any = zip(
        *(
            footprint_guard_drop_fraction(
                inner.data.ray_hits_w[..., 2],
                outer.data.ray_hits_w[..., 2],
                support_eps=support_eps,
                edge_drop=edge_drop,
                outer_grid_shape=outer_grid_shape,
            )
            for inner, outer in zip(inner_scanners, guard_scanners, strict=True)
        )
    )
    support_t = torch.stack(support, dim=-1)
    guard_fraction_t = torch.stack(guard_fraction, dim=-1)
    guard_any_t = torch.stack(guard_any, dim=-1)
    gate = _post_touchdown_gate(
        contact_sensor,
        contact_ids,
        force_threshold=force_threshold,
        min_air_time=min_air_time,
        post_touchdown_s=post_touchdown_s,
        soft=False,
    )
    eligible = gate
    loss_per_foot = gate * guard_any_t
    if disable_terrain_type_names:
        disabled = _env_on_terrain_types(env, disable_terrain_type_names)
        loss_per_foot = loss_per_foot * (~disabled).to(dtype=loss_per_foot.dtype).unsqueeze(-1)
        eligible = eligible * (~disabled).to(dtype=eligible.dtype).unsqueeze(-1)
    _publish_r3a_reward_diagnostics(
        env,
        {
            "foot_edge_margin_event": (loss_per_foot, eligible),
            "foot_edge_margin_guard_drop_fraction": (guard_fraction_t, eligible),
            "foot_edge_margin_inner_support": (support_t, eligible),
        },
    )
    return _finite_reward(loss_per_foot.sum(dim=-1))


def _actual_swing_fz_gate(
    contact_sensor: ContactSensor, body_ids: Sequence[int] | torch.Tensor, force_threshold: float
) -> torch.Tensor:
    """Per-foot actual swing gate: ``|F_z| < force_threshold`` (shape ``(N, B_f)``)."""
    fz = contact_sensor.data.net_forces_w[:, body_ids, 2].abs()
    return (fz < float(force_threshold)).to(dtype=fz.dtype)


def _cached_height_query_for_env(env: ManagerBasedRLEnv):
    """Lazy ``IsaacMeshHeightQuery`` cached on the env for reward-time sampling."""
    from .terrain_height_query import make_height_query_for_env

    base = env.unwrapped if hasattr(env, "unwrapped") else env
    hq = getattr(base, "_pecp_reward_height_query", None)
    if hq is None:
        hq = make_height_query_for_env(base)
        setattr(base, "_pecp_reward_height_query", hq)
    return hq


def foot_swept_clearance_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    command_name: str = "motion",
    force_threshold: float = 15.0,
    sole_z_offset: float = -0.035,
    lookahead_frames: int = 2,
    target_clearance: float = 0.0,
    clearance_std: float = 0.06,
    disable_terrain_type_names: Sequence[str] | None = _DEFAULT_SWEPT_CLEARANCE_DISABLE_TERRAIN,
    height_scanner_cfg: SceneEntityCfg | None = None,
    frame_dt: float = 0.1,
    corridor_radius: float = 0.1,
    clearance_margin: float = 0.05,
    lift_speed: float = 0.35,
    sigma_c: float = 0.05,
    max_underclearance: float | None = 0.2,
    max_penalty: float | None = 2.0,
    smooth_signals: bool = False,
    aggregate: str | None = None,
    soft_beta: float = 30.0,
    membership_scale: float | None = None,
    huber_delta: float | None = None,
    soft_cap: bool = False,
    force_soft_scale: float | None = None,
    over_clearance_slack: float | None = None,
    over_weight: float = 0.35,
    max_overclearance: float | None = 0.25,
) -> torch.Tensor:
    """Positive gaussian clearance vs future-ref max terrain (simplified swept).

    Replaces the old corridor / ``lift_speed`` envelope penalty.  For each foot
    that is in **actual** swing (``|F_z| < force_threshold``):

    1. Take ``lookahead_frames`` reference foot XY poses, including the current
       reference frame.  With the default 0.1-s spacing and
       ``lookahead_frames=2``, this is ``[t, t+0.1]`` s.
    2. Re-anchor that future path from the motion anchor onto the **current
       robot anchor** (XY translate + yaw align).
    3. ``HeightQuery.sample_heights`` at those XY → per-foot max terrain Z.
    4. ``clearance = sole_z_actual - max_terrain_z``; score with
       ``exp(-(ReLU(h_target - clearance)/std)^2)`` (default ``h_target=0.0``).

    Stance feet (``|F_z| ≥ threshold``) contribute 0.  By default the term is
    also zeroed on flat / slope / rough PECP columns
    (``flat``, ``rough``, ``rough_pyramid_slope``, ``long_slope_course``).
    Env weight should be **positive**.

    Unused legacy keyword arguments are accepted for cfg compatibility only.
    """
    del (
        height_scanner_cfg,
        frame_dt,
        corridor_radius,
        clearance_margin,
        lift_speed,
        sigma_c,
        max_underclearance,
        max_penalty,
        smooth_signals,
        aggregate,
        soft_beta,
        membership_scale,
        huber_delta,
        soft_cap,
        force_soft_scale,
        over_clearance_slack,
        over_weight,
        max_overclearance,
    )
    if lookahead_frames <= 0:
        raise ValueError("lookahead_frames must be positive")
    if clearance_std <= 0.0:
        raise ValueError("clearance_std must be positive")
    if target_clearance < 0.0:
        raise ValueError("target_clearance must be non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    command = env.command_manager.get_term(command_name)
    body_ids = asset_cfg.body_ids
    contact_ids = sensor_cfg.body_ids
    if len(body_ids) != 2 or len(contact_ids) != 2:
        raise ValueError("foot_swept_clearance_penalty expects exactly two foot bodies.")
    command_body_names = list(command.cfg.body_names)
    try:
        command_foot_ids = [command_body_names.index(name) for name in asset_cfg.body_names]
    except ValueError as exc:
        raise ValueError(
            f"Reward feet {list(asset_cfg.body_names)} are not all present in motion body_names."
        ) from exc
    num_frames = min(int(lookahead_frames), int(command.num_future_frames))
    if num_frames <= 0:
        return torch.zeros(env.num_envs, device=asset.device, dtype=asset.data.body_pos_w.dtype)
    future_body_pos = command.body_pos_w_multi_future.view(
        env.num_envs, command.num_future_frames, command.num_bodies, 3
    )[:, :num_frames]
    ref_anchor_xy = command.anchor_pos_w[:, None, None, :2]
    relative_xy = future_body_pos[..., :2] - ref_anchor_xy
    yaw_delta = _yaw_from_quat_wxyz(command.robot_anchor_quat_w) - _yaw_from_quat_wxyz(
        command.anchor_quat_w
    )
    aligned_xy = _rotate_xy(relative_xy, yaw_delta[:, None, None])
    aligned_xy = aligned_xy + command.robot_anchor_pos_w[:, None, None, :2]
    swing = _actual_swing_fz_gate(contact_sensor, contact_ids, force_threshold)
    if disable_terrain_type_names:
        disabled = _env_on_terrain_types(env, disable_terrain_type_names)
        swing = swing * (~disabled).to(dtype=swing.dtype).unsqueeze(-1)
    hq = _cached_height_query_for_env(env)
    scores: list[torch.Tensor] = []
    clearances: list[torch.Tensor] = []
    terrain_maxes: list[torch.Tensor] = []
    for asset_body_id, command_body_id in zip(body_ids, command_foot_ids, strict=True):
        path_xy = aligned_xy[:, :, int(command_body_id), :]
        flat_xy = path_xy.reshape(env.num_envs * num_frames, 2)
        terrain_flat = hq.sample_heights(flat_xy)
        terrain = terrain_flat.reshape(env.num_envs, num_frames)
        terrain_max = terrain.amax(dim=-1)
        sole_z = asset.data.body_pos_w[:, int(asset_body_id), 2] + float(sole_z_offset)
        clearance = sole_z - terrain_max
        score = swing_clearance_gaussian_kernel(
            clearance, target_clearance=float(target_clearance), std=float(clearance_std)
        )
        scores.append(score)
        clearances.append(clearance)
        terrain_maxes.append(terrain_max)
    score_t = torch.stack(scores, dim=-1)
    reward = _finite_reward(0.5 * (swing * score_t).sum(dim=-1))
    _publish_r3a_reward_diagnostics(
        env,
        {
            "swept_clearance/height": (torch.stack(clearances, dim=-1), swing),
            "swept_clearance/kernel": (score_t, swing),
            "swept_clearance/terrain_max": (torch.stack(terrain_maxes, dim=-1), swing),
            "swept_clearance/gate": (swing, torch.ones_like(swing)),
        },
    )
    if getattr(env, "_record_r3a_reward_debug", False):
        env._r3a_swept_clearance_debug = {
            "swing_fz": swing.detach().clone(),
            "terrain_max": torch.stack(terrain_maxes, dim=1).detach().clone(),
            "clearance": torch.stack(clearances, dim=1).detach().clone(),
            "score": score_t.detach().clone(),
            "reward": reward.detach().clone(),
            "lookahead_frames": int(num_frames),
            "target_clearance": float(target_clearance),
        }
    return reward


foot_swept_clearance_gaussian_reward = foot_swept_clearance_penalty


def foot_stumble_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ratio: float = 3.0,
    min_xy_force: float = 1.0,
    terrain_ratio_overrides: dict[str, float] | None = None,
) -> torch.Tensor:
    """Illegal foot collision: ``Σ_i 1(‖F_xy,i‖_2 > ratio |F_z,i|)``.

    Same indicator as SSR Table 6 / Humanoid-Gym stumble (this repo's locomotion
    ``feet_stumble`` uses ``any`` and ratio 4). No swing-clearance geometry.
    Positive count; use a negative reward weight.
    Optional exact terrain-name routes replace only the force ratio. The force
    floor and per-foot counting are unchanged; omitted routes replay legacy behavior.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    penalty = feet_stumble_loss(forces, ratio=ratio, min_xy_force=min_xy_force)
    for terrain_name, terrain_ratio in (terrain_ratio_overrides or {}).items():
        if not math.isfinite(terrain_ratio) or terrain_ratio < 0:
            raise ValueError("stumble terrain ratio must be finite and non-negative")
        routed = feet_stumble_loss(forces, ratio=terrain_ratio, min_xy_force=min_xy_force)
        penalty = torch.where(_env_on_terrain_types(env, (terrain_name,)), routed, penalty)
    return penalty


def foot_slip_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    force_threshold: float = 15.0,
    sigma_s: float = 0.25,
    max_penalty: float = 1.0,
) -> torch.Tensor:
    """Stance foot slip loss ``L_slip`` (doc §15). Positive; use negative weight."""
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = _stance_contact(contact_sensor, sensor_cfg.body_ids, force_threshold).float()
    vel_xy = sanitize_nonfinite(
        asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], nan=0.0, posinf=1000.0, neginf=-1000.0
    )
    speed_sq = torch.sum(torch.square(vel_xy), dim=-1).clamp(max=1000000.0)
    per = 0.5 * (speed_sq / max(float(sigma_s) * float(sigma_s), 1e-12))
    return gated_sum(per, contact, max_penalty=max_penalty)


def foot_touchdown_impact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    force_threshold: float = 15.0,
    min_air_time: float = 0.08,
    vel_limit: float = 0.5,
    sigma_i: float = 0.5,
) -> torch.Tensor:
    """Touchdown impact loss ``L_impact`` (doc §15). Positive; use negative weight."""
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError(
            "Activate ContactSensor's track_air_time for foot_touchdown_impact_penalty."
        )
    body_ids = asset_cfg.body_ids
    contact_ids = sensor_cfg.body_ids
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, contact_ids]
    last_air_time = contact_sensor.data.last_air_time[:, contact_ids]
    in_contact = _stance_contact(contact_sensor, contact_ids, force_threshold)
    impact_event = first_contact & in_contact & (last_air_time > min_air_time)
    vz = sanitize_nonfinite(
        asset.data.body_lin_vel_w[:, body_ids, 2], nan=0.0, posinf=1000.0, neginf=-1000.0
    )
    excess = torch.relu(-vz - vel_limit).clamp(max=1000.0)
    per = 0.5 * (excess / max(float(sigma_i), 1e-06)).square()
    return gated_sum(per, impact_event.float())


def meta_action_rate_on_low_ref_lin_vel_xy_l2(
    env: ManagerBasedRLEnv, command_name: str = "motion", max_ref_lin_vel_xy: float = 0.18
) -> torch.Tensor:
    """``||Δa_t - Δa_{t-1}||_2^2`` only when reference anchor planar speed is low.

    Hard gate on raw motion-lib ``anchor_lin_vel_w`` (pelvis / root XY), not robot
    measured velocity — so a stuck robot on stairs is not extra-penalized, while
    true stop/stand phases of the clip suppress high-frequency residual chatter.

    Default ``max_ref_lin_vel_xy=0.18`` from v6 train census (~22% frames; below
    walk cruise, covers stop-tail / start-head standing).
    """
    last_meta = getattr(env, "_last_meta_action", None)
    prev_meta = getattr(env, "_prev_meta_action", None)
    if last_meta is None or prev_meta is None:
        return torch.zeros(env.num_envs, device=env.device)
    command = env.command_manager.get_term(command_name)
    ref_vxy = torch.linalg.vector_norm(command.anchor_lin_vel_w[:, :2], dim=-1)
    gate = (ref_vxy < float(max_ref_lin_vel_xy)).to(dtype=last_meta.dtype)
    diff = sanitize_nonfinite(last_meta - prev_meta, nan=0.0, posinf=1000.0, neginf=-1000.0)
    rate = torch.sum(torch.square(diff), dim=-1)
    return _finite_reward(rate * gate)


_LOW_XY_SPEED_EMA_ATTR = "_perceptive_sonic_low_xy_speed_ema"
_LOW_REF_XY_SPEED_EMA_ATTR = "_perceptive_sonic_low_ref_xy_speed_ema"


def update_low_xy_speed_ema(
    env: ManagerBasedRLEnv,
    *,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ema_tau_s: float = 0.2,
) -> torch.Tensor:
    """Update and return measured root-XY speed EMA (τ in seconds).

    Shared by the residual-rate reward and PPO ``flat_idle_identity`` gate.
    Cleared on episode reset by the Teacher / Student PPO runner.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    speed = torch.linalg.vector_norm(asset.data.root_lin_vel_w[:, :2], dim=-1)
    speed = sanitize_nonfinite(speed, nan=0.0, posinf=1000.0, neginf=0.0)
    ema = getattr(env, _LOW_XY_SPEED_EMA_ATTR, None)
    if ema is None or ema.shape != speed.shape or ema.device != speed.device:
        ema = speed.clone()
        setattr(env, _LOW_XY_SPEED_EMA_ATTR, ema)
    else:
        dt = max(float(env.step_dt), 0.0001)
        decay = math.exp(-dt / max(float(ema_tau_s), 0.0001))
        ema.mul_(decay).add_(speed, alpha=1.0 - decay)
    return ema


def is_terminated(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1.0 when a non-timeout termination fired this step (HOI ``is_terminated``)."""
    tm = env.termination_manager
    return (tm.terminated & ~tm.time_outs).float()


def terrain_curriculum_level_gate(
    env: ManagerBasedRLEnv, terrain_name: str = "terrain"
) -> torch.Tensor:
    """Soft curriculum difficulty ``u ∈ [0, 1]`` from terrain *row level*.

    ``u = clamp(terrain_levels / (max_terrain_level - 1), 0, 1)``.

    Prefer this over fine height-scanner geometry for style-penalty softening:
    scanner spread saturates to 1 early on stairs/gaps, so further curriculum
    climbs stop widening ε. Level tracks the intended task hardness.
    Returns zeros when curriculum levels are unavailable (e.g. plane scenes).
    """
    n = env.num_envs
    device = env.device
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None:
        try:
            terrain = env.scene[terrain_name]
        except Exception:
            return torch.zeros(n, device=device)
    levels = getattr(terrain, "terrain_levels", None)
    if levels is None:
        return torch.zeros(n, device=device)
    max_level = getattr(terrain, "max_terrain_level", None)
    if max_level is None:
        cfg = getattr(terrain, "cfg", None)
        gen = getattr(cfg, "terrain_generator", None) if cfg is not None else None
        max_level = getattr(gen, "num_rows", None) if gen is not None else None
    max_level_f = float(max_level) if max_level is not None else 1.0
    denom = max(max_level_f - 1.0, 1.0)
    return (levels.float() / denom).clamp(0.0, 1.0)


def joint_acc_l2_level_soft(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cost_atten_alpha: float = 0.75,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Joint acceleration L2 attenuated by curriculum level.

    ``C_eff = (Σ q̈²) · (1 - α u)``. Hard rows need larger corrective hip/knee/ankle
    acceleration for lift and clearance; without attenuation this term fights
    adaptation. Callers choose the joint mask (ankle-only vs full stance chain).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    base = torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)
    alpha = float(cost_atten_alpha)
    if alpha <= 0.0:
        return base
    u = terrain_curriculum_level_gate(env, terrain_name=terrain_name)
    scale = (1.0 - alpha * u).clamp(min=0.0)
    return base * scale
