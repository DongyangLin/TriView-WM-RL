"""Privileged future-reference path labels (not policy inputs).

Geometry matches swept clearance: reference anchor -> current robot anchor,
yaw/XY only; terrain Z minus *current* foot body Z + world-Z sole offset.
The default four samples include t=0. This is a path-height prediction task,
not a dynamics rollout or a next-touchdown prediction.
"""

from __future__ import annotations
import torch


def yaw_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c, s = (yaw.cos(), yaw.sin())
    return torch.stack((c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]), dim=-1)


def reanchor_foot_path(future_feet, ref_pos, ref_quat, robot_pos, robot_quat):
    """(N,K,2,3) reference feet -> (N,2,K,2) world XY; L/R never inferred."""
    if future_feet.ndim != 4 or future_feet.shape[-2:] != (2, 3):
        raise ValueError("future_feet must be (N,K,2,3) in explicit L/R order")
    relative = future_feet[..., :2] - ref_pos[:, None, None, :2]
    delta = yaw_wxyz(robot_quat) - yaw_wxyz(ref_quat)
    return (rotate_xy(relative, delta[:, None, None]) + robot_pos[:, None, None, :2]).permute(
        0, 2, 1, 3
    )


def pack_path_height_labels(terrain_z, sole_z, valid, *, height_scale=0.1, clip_height=0.5):
    """Pack [L heights, R heights, L valid, R valid], height in 10-cm units.

    Invalid/missing targets are zero placeholders, never fictitious flat ground.
    Bounds clip height labels only, not the validity bits.
    """
    if height_scale <= 0 or clip_height <= 0:
        raise ValueError("height_scale and clip_height must be positive")
    if terrain_z.ndim != 3 or terrain_z.shape[1] != 2:
        raise ValueError("terrain_z must be (N,2,K)")
    if sole_z.shape != terrain_z.shape[:2] or valid.shape != terrain_z.shape:
        raise ValueError("sole_z/valid shapes do not match path heights")
    valid = valid.bool() & torch.isfinite(terrain_z) & torch.isfinite(sole_z[..., None])
    relative = torch.where(valid, terrain_z - sole_z[..., None], 0.0)
    heights = relative.clamp(-clip_height, clip_height) / height_scale
    return torch.cat((heights.flatten(1), valid.to(heights.dtype).flatten(1)), dim=-1)


@torch.no_grad()
def foot_future_path_height_targets(
    env,
    asset_cfg,
    torso_cfg,
    command_name="motion",
    lookahead_frames=4,
    sole_z_offset=-0.035,
    height_scale=0.1,
    clip_height=0.5,
    scanner_center_xy=(0.25, 0.0),
    scanner_half_extent=(0.75, 0.75),
):
    """Aux-only labels with motion-tail, finite-hit and Teacher map-coverage masks.

    Coverage is the torso-yaw Teacher height-map rectangle, NOT camera visibility.
    A depth Student must supply its own camera/history visibility mask before
    using this target for supervised regression. No Fz/phase/terrain gating:
    predicting geometry is useful before liftoff and on flat terrain as well.
    """
    cmd = env.command_manager.get_term(command_name)
    asset = env.scene[asset_cfg.name]
    k = int(lookahead_frames)
    if k <= 0 or k > int(cmd.num_future_frames):
        raise ValueError("lookahead_frames must be within the configured reference window")
    if len(asset_cfg.body_ids) != 2 or len(torso_cfg.body_ids) != 1:
        raise ValueError("Expected two ordered feet and one torso")
    names = list(asset_cfg.body_names)
    if names != ["left_ankle_roll_link", "right_ankle_roll_link"]:
        raise ValueError("Path targets require explicit left/right ankle-roll body order")
    ref_ids = [list(cmd.cfg.body_names).index(name) for name in names]
    n = env.num_envs
    future = cmd.body_pos_w_multi_future.reshape(n, cmd.num_future_frames, cmd.num_bodies, 3)
    xy = reanchor_foot_path(
        future[:, :k, ref_ids],
        cmd.anchor_pos_w,
        cmd.anchor_quat_w,
        cmd.robot_anchor_pos_w,
        cmd.robot_anchor_quat_w,
    )
    times = cmd.future_time_steps_init.reshape(n, cmd.num_future_frames)[:, :k]
    times = times + cmd.time_steps[:, None] + cmd.motion_start_time_steps[:, None]
    time_valid = (times >= 0) & (times < cmd.motion_num_steps[:, None])
    torso_id = int(torso_cfg.body_ids[0])
    local = rotate_xy(
        xy - asset.data.body_pos_w[:, torso_id, None, None, :2],
        -yaw_wxyz(asset.data.body_quat_w[:, torso_id])[:, None, None],
    )
    center, half = (xy.new_tensor(scanner_center_xy), xy.new_tensor(scanner_half_extent))
    if (half <= 0).any():
        raise ValueError("scanner_half_extent must be positive")
    covered = ((local - center).abs() <= half).all(-1)
    valid = covered & time_valid[:, None, :] & torch.isfinite(xy).all(-1)
    query = getattr(env, "_future_path_height_query", None)
    if query is None:
        from .terrain_height_query import make_height_query_for_env

        query = make_height_query_for_env(env, preserve_misses=True)
        env._future_path_height_query = query
    safe_xy = torch.where(torch.isfinite(xy), xy, torch.zeros_like(xy))
    terrain_z = query.sample_heights(safe_xy.reshape(-1, 2)).reshape(n, 2, k)
    sole_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] + sole_z_offset
    return pack_path_height_labels(
        terrain_z, sole_z, valid, height_scale=height_scale, clip_height=clip_height
    )


@torch.no_grad()
def foot_path_and_state_targets(
    env,
    asset_cfg,
    torso_cfg,
    sensor_cfg,
    contact_cfg,
    command_name="motion",
    lookahead_frames=4,
    sole_z_offset=-0.035,
    height_scale=0.1,
    clip_height=0.5,
    scanner_center_xy=(0.25, 0.0),
    scanner_half_extent=(0.75, 0.75),
    include_physical_state=False,
):
    """539 privileged scalars, transported via the existing label-only foot_scans slot.

    Layout: path heights/validity (16), state values (260), state validity
    (260), motion identity [motion_id, time_step, start_time_step] (3).
    State = [L/R terrain-minus-sole heights in 10cm units, L/R contact,
    current yaw-aligned 16x16 height_scan in metres]. PPO pairs this state
    with the preceding observation; the geometry path stays a current label.
    """
    path = foot_future_path_height_targets(
        env,
        asset_cfg,
        torso_cfg,
        command_name=command_name,
        lookahead_frames=lookahead_frames,
        sole_z_offset=sole_z_offset,
        height_scale=height_scale,
        clip_height=clip_height,
        scanner_center_xy=scanner_center_xy,
        scanner_half_extent=scanner_half_extent,
    )
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_pos_w[:, asset_cfg.body_ids]
    query = env._future_path_height_query
    safe_xy = torch.where(torch.isfinite(feet[..., :2]), feet[..., :2], 0.0)
    z = query.sample_heights(safe_xy.reshape(-1, 2)).reshape(env.num_envs, 2)
    sole = feet[..., 2] + float(sole_z_offset)
    sole_valid = torch.isfinite(feet).all(-1) & torch.isfinite(z)
    relative = torch.where(sole_valid, z - sole, 0.0)
    sole_height = relative.clamp(-0.5, 0.5) / 0.1
    forces = env.scene.sensors[contact_cfg.name].data.net_forces_w[:, contact_cfg.body_ids]
    contact_valid = torch.isfinite(forces).all(-1)
    contact = (forces.norm(dim=-1) > 15.0).float()
    scanner = env.scene.sensors[sensor_cfg.name]
    hits = scanner.data.ray_hits_w[..., 2]
    if hits.shape != (env.num_envs, 256):
        raise ValueError("Path/state prediction requires a 16x16 height scanner")
    raw_scan = scanner.data.pos_w[:, 2, None] - hits - 0.5
    scan_valid = torch.isfinite(raw_scan) & torch.isfinite(hits)
    scan = torch.where(scan_valid, raw_scan, 0.0).clamp(-1.0, 5.0)
    state = torch.cat((sole_height, contact, scan), -1)
    valid = torch.cat((sole_valid, contact_valid, scan_valid), -1)
    cmd = env.command_manager.get_term(command_name)
    include = getattr(cmd, "tcrs_train_include", None)
    if torch.is_tensor(include):
        valid &= include[:, None].bool()
    state = torch.where(valid, state, 0.0)
    identity = torch.stack((cmd.motion_ids, cmd.time_steps, cmd.motion_start_time_steps), -1).to(
        state
    )
    if include_physical_state:
        pelvis = list(asset.body_names).index("pelvis")
        raw = torch.cat(
            (
                feet.flatten(1),
                asset.data.body_quat_w[:, pelvis],
                asset.data.body_lin_vel_w[:, pelvis],
                asset.data.body_ang_vel_w[:, pelvis],
            ),
            -1,
        )
        raw_valid = torch.isfinite(raw)
        if torch.is_tensor(include):
            raw_valid &= include[:, None].bool()
        raw = torch.where(raw_valid, raw, 0.0)
        return torch.cat(
            (path, state, valid.to(state), raw, raw_valid.to(state), identity), -1
        ).detach()
    return torch.cat((path, state, valid.to(state), identity), -1).detach()
