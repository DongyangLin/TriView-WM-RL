"""Terrain-aware motion commands, RSI placement and reference-path tracking."""

from __future__ import annotations
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
import torch
from gear_sonic.envs.manager_env.mdp.commands import (
    TrackingCommand,
    TrackingCommandCfg,
    _get_body_indexes,
)
from gear_sonic.trl.utils.torch_transform import get_heading_q
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
)
from .episode_horizon_start import sample_episode_horizon_start_frames
from ..world_model_spawn import rebase_rsi_xy, reference_root_z, standing_root_z
from ..teacher_reference_state import TeacherPathReferenceState, refresh_relative_body_buffers
from ..teacher_reset_state import reset_teacher_reward_caches
from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic.motion_family_sampling import (
    MotionFamilyBatchSampler,
    aggregate_motion_failure_scores,
    enforce_minimum_remaining_frames,
    uniform_tempered_failure_probabilities,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic.long_strip_compatibility import (
    DEFAULT_LONG_STRIP_SUBSET_DIR,
    LONG_STRIP_TERRAIN_NAMES,
    compatible_catalog_indices,
    compatible_key_aliases,
    key_is_long_strip_compatible,
    load_long_strip_compatible_keys,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic.reference_contact_events import (
    ReferenceContactEventCatalog,
    ReferenceContactEventTensorBatch,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def body_pos_relative_robot_anchored(command: TrackingCommand) -> torch.Tensor:
    """Reference body positions anchored at the **robot** root (xy+z).

    Differs from ``command.body_pos_relative_w``, which replaces only XY with the
    robot root and keeps the motion's absolute Z (floats when terrains mismatch).
    """
    n_bodies = len(command.cfg.body_names)
    robot_anchor = command.robot_anchor_pos_w[:, None, :].repeat(1, n_bodies, 1)
    ref_anchor = command.anchor_pos_w[:, None, :].repeat(1, n_bodies, 1)
    robot_quat = command.robot_anchor_quat_w[:, None, :].repeat(1, n_bodies, 1)
    ref_quat = command.anchor_quat_w[:, None, :].repeat(1, n_bodies, 1)
    delta_ori_w = get_heading_q(quat_mul(robot_quat, quat_inv(ref_quat)))
    return robot_anchor + quat_apply(delta_ori_w, command.body_pos_w - ref_anchor)


def bad_anchor_pos_xy(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """Terminate on large anchor XY drift (not absolute Z vs motion)."""
    command: TrackingCommand = env.command_manager.get_term(command_name)
    diff_xy = command.anchor_pos_w[:, :2] - command.robot_anchor_pos_w[:, :2]
    return torch.linalg.norm(diff_xy, dim=-1) > threshold


def bad_relative_body_pos_robot_anchored(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """Terminate on large local body error under robot-root anchoring."""
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    ref_pos = body_pos_relative_robot_anchored(command)
    error = torch.linalg.norm(ref_pos[:, tracked] - command.robot_body_pos_w[:, tracked], dim=-1)
    return torch.any(error > threshold, dim=-1)


def snap_command_root_z_to_terrain(
    command: TrackingCommand,
    env_ids: torch.Tensor | Sequence[int],
    foot_body_names: list[str] | None = None,
    clearance_offset: float = 0.02,
) -> None:
    """Place robot root Z on the env terrain patch using motion foot clearance.

    Keeps motion XY / joints / orientation. Sets::

        root_z = terrain_z + (motion_anchor_z - motion_lowest_foot_z) + clearance_offset

    ``terrain_z`` prefers a live mesh height at the robot's current XY; falls
    back to coarse ``env_origins.z`` when the mesh query is unavailable.
    """
    if not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=command.device, dtype=torch.long)
    if len(env_ids) == 0:
        return
    if foot_body_names is None:
        foot_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    foot_ids = _get_body_indexes(command, foot_body_names)
    if len(foot_ids) == 0:
        foot_ids = [0]
    ref_anchor_z = command.anchor_pos_w[env_ids, 2]
    ref_foot_z = command.body_pos_w[env_ids][:, foot_ids, 2]
    root_state = command.robot.data.root_state_w[env_ids].clone()
    origins_z = command._env.scene.env_origins[env_ids, 2]
    terrain_z = origins_z
    try:
        from .terrain_height_query import make_height_query_for_env

        hq = getattr(command, "_spawn_height_query", None)
        if hq is None:
            hq = make_height_query_for_env(command._env)
            command._spawn_height_query = hq
        mesh_z = hq.sample_heights(root_state[:, :2])
        if torch.is_tensor(mesh_z) and mesh_z.shape[0] == root_state.shape[0]:
            terrain_z = torch.where(torch.isfinite(mesh_z), mesh_z, origins_z)
    except Exception:
        terrain_z = origins_z
    root_state[:, 2] = reference_root_z(terrain_z, ref_anchor_z, ref_foot_z, clearance_offset)
    command.robot.write_root_state_to_sim(root_state, env_ids=env_ids)


def snap_robot_feet_clearance_to_terrain(
    command: TrackingCommand,
    env_ids: torch.Tensor | Sequence[int],
    foot_body_names: list[str] | None = None,
    clearance_offset: float = 0.06,
) -> None:
    """Lift/drop robot root so the lowest *robot* foot sits above the mesh.

    Use after joints change (e.g. ACCAD zero-DoF → default standing). Motion-ref
    clearance in :func:`snap_command_root_z_to_terrain` no longer matches the
    robot's foot–root geometry, which otherwise leaves ankles in the mesh.

    ``clearance_offset`` defaults higher than the motion-ref snap (0.02): ankle
    frames sit above the collision sole, so 2\u202fcm ankle clearance still penetrates.
    """
    if not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=command.device, dtype=torch.long)
    if len(env_ids) == 0:
        return
    if foot_body_names is None:
        foot_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    robot = command.robot
    try:
        foot_ids = [
            int(i) for i in robot.find_bodies(list(foot_body_names), preserve_order=True)[0]
        ]
    except Exception:
        foot_ids = _get_body_indexes(command, foot_body_names)
    if len(foot_ids) == 0:
        return
    root_state = robot.data.root_state_w[env_ids].clone()
    origins_z = command._env.scene.env_origins[env_ids, 2]
    foot_xy = robot.data.body_pos_w[env_ids][:, foot_ids, :2]
    terrain_z = origins_z
    try:
        from .terrain_height_query import make_height_query_for_env

        hq = getattr(command, "_spawn_height_query", None)
        if hq is None:
            hq = make_height_query_for_env(command._env)
            command._spawn_height_query = hq
        flat_xy = foot_xy.reshape(-1, 2)
        mesh_flat = hq.sample_heights(flat_xy)
        if torch.is_tensor(mesh_flat) and mesh_flat.numel() == flat_xy.shape[0]:
            mesh_feet = mesh_flat.reshape(env_ids.shape[0], len(foot_ids))
            mesh_z = torch.where(
                torch.isfinite(mesh_feet), mesh_feet, origins_z.unsqueeze(-1)
            ).amax(dim=-1)
            terrain_z = mesh_z
    except Exception:
        terrain_z = origins_z
    foot_z = robot.data.body_pos_w[env_ids][:, foot_ids, 2]
    root_state[:, 2] = standing_root_z(root_state[:, 2], terrain_z, foot_z, clearance_offset)
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    command._env.scene.write_data_to_sim()
    command._env.sim.forward()


_TRAJ_MAX_PATH_PTS = 512
_TRAJ_HIST_MAX = 32


def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate XY by yaw. ``xy`` [..., 2], ``yaw`` broadcastable to ``xy[..., 0]``."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    return torch.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1)


class TerrainAdaptiveTrackingCommand(TeacherPathReferenceState, TrackingCommand):
    """TrackingCommand that reseats root Z onto the env terrain after each resample.

    Isaac Lab applies ``mode=reset`` events *before* ``command_manager.reset``, so
    z-snap cannot live in EventTerm; it must run at the end of ``_resample_command``.

    Also keeps an episode-aligned reference XY polyline + robot XY history for
    trajectory-level rewards (short window + path projection).
    """

    def __init__(self, cfg: TrackingCommandCfg, env, max_num_load_motions: int | None = None):
        if max_num_load_motions is None:
            max_num_load_motions = getattr(cfg, "max_num_load_motions", None)
        super().__init__(cfg, env, max_num_load_motions=max_num_load_motions)
        self._reference_contact_catalog: ReferenceContactEventCatalog | None = None
        self._reference_contact_manifest: Path | None = None
        self._install_adaptive_min_remaining_sampler()
        self._suppress_adaptive_failure_attribution_once = False
        self._long_strip_compatible_keys: set[str] | None = None
        self._long_strip_compatible_aliases: set[str] = set()
        self._long_strip_active_motion_ids = torch.zeros(0, device=self.device, dtype=torch.long)
        self._long_strip_slow_active_motion_ids = torch.zeros(
            0, device=self.device, dtype=torch.long
        )
        self.rsi_xy_anchor = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)
        self._rsi_xy_rebase_active = False
        self.motion_family_sampler = MotionFamilyBatchSampler.from_motion_lib(
            self.motion_lib,
            getattr(cfg, "motion_family_sampling", None),
            rank=int(os.environ.get("RANK", "0")),
        )
        if self.motion_family_sampler is not None:
            self.resample_family_weighted_motion_batch(self.max_num_load_motions)
        self._refresh_long_strip_motion_subset()
        self._refresh_reference_contact_event_batch()
        self._spawn_height_query = None
        self._traj_buf_ready = False
        self._traj_sync_step = -1
        self._path_prog_commit_step = -1
        self.motion_completed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.tcrs_train_include = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)

    def _install_adaptive_min_remaining_sampler(self) -> None:
        """Wrap GEAR adaptive starts without changing its bin probabilities.

        GEAR first selects ``(motion, failure-bin frame)`` and applies its
        pre-failure lookback.  This final projection only moves starts earlier:
        long clips retain the configured minimum remaining reference, while
        shorter clips start at frame zero and play in full.
        """
        if not getattr(self, "use_adaptive_sampling", False):
            return
        adaptive_cfg = getattr(self.motion_lib, "adaptive_sampling_cfg", {})
        min_s = float(adaptive_cfg.get("min_remaining_duration_s", 0.0))
        if min_s <= 0.0:
            return
        target_fps = float(getattr(self.motion_lib, "target_fps", 50.0))
        min_frames = int(round(min_s * target_fps))
        if min_frames <= 0:
            return
        original = self.motion_lib.sample_motion_ids_and_time_steps
        self._adaptive_sample_motion_ids_and_time_steps_original = original

        def sample_with_minimum_remaining(n: int):
            motion_ids, sampled_steps = original(n)
            totals = self.motion_lib.get_time_step_total(motion_ids)
            sampled_steps = enforce_minimum_remaining_frames(
                sampled_steps, totals, min_remaining_frames=min_frames
            )
            return (motion_ids, sampled_steps)

        self.motion_lib.sample_motion_ids_and_time_steps = sample_with_minimum_remaining
        print(
            f"[INFO] Adaptive motion minimum remaining reference active: {min_s:g}s ({min_frames} frames @ {target_fps:g} Hz); shorter motions start at frame 0."
        )

    def _sample_start_time_steps_for_current_motions(self, env_ids: Sequence[int]) -> torch.Tensor:
        """Sample motion starts, optionally reserving one env episode of horizon.

        When ``sample_start_with_episode_horizon=True`` (train default)::

            H = min(T_clip, episode_length)   # usually 20 s @ control rate
            if T_clip > H:  t0 ~ U{0,...,T_clip-H}   → play [t0, t0+H]
            else:           t0 = 0                   → play [0, T_clip]

        Short clips still end via ``motion_time_out``; long clips hit the env
        ``time_out`` at ``episode_length_s`` then reset.  Takes precedence over
        ``start_from_first_frame`` (which alone always forced frame 0).
        """
        if not getattr(self.cfg, "sample_start_with_episode_horizon", False):
            return super()._sample_start_time_steps_for_current_motions(env_ids)
        env_ids_t = (
            env_ids
            if isinstance(env_ids, torch.Tensor)
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        env_ids_t = env_ids_t.to(device=self.device, dtype=torch.long)
        if env_ids_t.numel() == 0:
            return torch.zeros(0, device=self.device, dtype=torch.int32)
        if self.cfg.sample_from_n_initial_frames is not None or self.cfg.sample_before_contact:
            return super()._sample_start_time_steps_for_current_motions(env_ids_t)
        motion_ids = self.motion_ids[env_ids_t]
        totals = self.motion_lib.get_time_step_total(motion_ids).to(
            device=self.device, dtype=torch.long
        )
        horizon = int(max(getattr(self._env, "max_episode_length", 1), 1))
        starts = sample_episode_horizon_start_frames(totals, horizon)
        ref = getattr(self, "motion_start_time_steps", None)
        if torch.is_tensor(ref):
            return starts.to(dtype=ref.dtype)
        return starts.to(dtype=torch.int32)

    def _apply_episode_horizon_start_times(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        """Overwrite ``motion_start_time_steps`` and rewrite robot RSI to match.

        Only call from ``_resample_command`` (or forced resample inside it) while
        ``_rsi_xy_rebase_active`` is False. Parent usually wrote frame-0 RSI;
        after horizon sets long-clip ``t0``, robot root/joints must match that
        frame **before** ``_finalize_reset_geometry`` caches ``rsi_xy_anchor``
        and subtracts it — otherwise spawn drifts to
        ``origin + motion_xy(0) − motion_xy(t0)``.

        Family-batch reload must **not** call this: it only refreshes motion
        buffers; Teacher/Student runners always ``env.reset()`` afterward.
        """
        if not getattr(self.cfg, "sample_start_with_episode_horizon", False):
            return
        env_ids_t = self._env_ids_to_tensor(env_ids)
        if env_ids_t.numel() == 0:
            return
        self.motion_start_time_steps[env_ids_t] = self._sample_start_time_steps_for_current_motions(
            env_ids_t
        )
        if hasattr(self, "time_steps"):
            self.time_steps[env_ids_t] = 0
        self._reload_robot_rsi_state_from_starts(env_ids_t)

    def _reload_robot_rsi_state_from_starts(self, env_ids: torch.Tensor) -> None:
        """Write root+joints from current ``motion_start_time_steps`` (rebase off).

        Uses raw ``TrackingCommand`` getters so strip/RSI wrappers do not run
        while ``_rsi_xy_rebase_active`` is False during reset.
        """
        env_ids = self._env_ids_to_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        if self._rsi_xy_rebase_active:
            raise RuntimeError(
                "_reload_robot_rsi_state_from_starts requires rebase inactive (call before _finalize_reset_geometry enables rsi_xy_rebase)"
            )
        root_pos = TrackingCommand.body_pos_w.fget(self)[env_ids, 0].clone()
        root_ori = TrackingCommand.body_quat_w.fget(self)[env_ids, 0].clone()
        root_lin_vel = TrackingCommand.body_lin_vel_w.fget(self)[env_ids, 0].clone()
        root_ang_vel = TrackingCommand.body_ang_vel_w.fget(self)[env_ids, 0].clone()
        if not self.is_evaluating:
            range_list = [
                self.cfg.pose_range.get(key, (0.0, 0.0))
                for key in ["x", "y", "z", "roll", "pitch", "yaw"]
            ]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(
                ranges[:, 0], ranges[:, 1], (env_ids.numel(), 6), device=self.device
            )
            root_pos = root_pos + rand_samples[:, 0:3]
            init_z = float(getattr(self.cfg, "init_z_offset", 0.0) or 0.0)
            if init_z != 0.0:
                root_pos = root_pos.clone()
                root_pos[:, 2] = root_pos[:, 2] + init_z
            orientations_delta = quat_from_euler_xyz(
                rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
            )
            root_ori = quat_mul(orientations_delta, root_ori)
            range_list = [
                self.cfg.velocity_range.get(key, (0.0, 0.0))
                for key in ["x", "y", "z", "roll", "pitch", "yaw"]
            ]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(
                ranges[:, 0], ranges[:, 1], (env_ids.numel(), 6), device=self.device
            )
            root_lin_vel = root_lin_vel + rand_samples[:, :3]
            root_ang_vel = root_ang_vel + rand_samples[:, 3:]
        joint_pos = TrackingCommand.joint_pos.fget(self)[env_ids].clone()
        joint_vel = TrackingCommand.joint_vel.fget(self)[env_ids].clone()
        if getattr(self, "has_dof_mismatch", False):
            full_pos = torch.zeros(
                env_ids.numel(), int(self.robot_num_dof), dtype=torch.float32, device=self.device
            )
            full_vel = torch.zeros_like(full_pos)
            full_pos[:, self.body_joint_indices] = joint_pos
            full_vel[:, self.body_joint_indices] = joint_vel
            if hasattr(self, "extra_joint_indices") and len(self.extra_joint_indices) > 0:
                full_pos[:, self.extra_joint_indices] = self.extra_default_positions
                full_vel[:, self.extra_joint_indices] = self.extra_default_velocities
            joint_pos, joint_vel = (full_pos, full_vel)
        if not self.is_evaluating:
            body = joint_pos
            if getattr(self, "has_dof_mismatch", False):
                body = joint_pos[:, self.body_joint_indices]
                body = body + sample_uniform(
                    *self.cfg.joint_position_range, body.shape, body.device
                )
                joint_pos = joint_pos.clone()
                joint_pos[:, self.body_joint_indices] = body
                body_v = joint_vel[:, self.body_joint_indices]
                body_v = body_v + sample_uniform(
                    *self.cfg.joint_velocity_range, body_v.shape, body_v.device
                )
                joint_vel = joint_vel.clone()
                joint_vel[:, self.body_joint_indices] = body_v
            else:
                joint_pos = joint_pos + sample_uniform(
                    *self.cfg.joint_position_range, joint_pos.shape, joint_pos.device
                )
                joint_vel = joint_vel + sample_uniform(
                    *self.cfg.joint_velocity_range, joint_vel.shape, joint_vel.device
                )
        soft = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, soft[:, :, 0], soft[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids
        )
        self._env.scene.write_data_to_sim()
        self._env.sim.forward()
        if hasattr(self, "running_ref_root_height"):
            self.running_ref_root_height[env_ids] = TrackingCommand.anchor_pos_w.fget(self)[
                env_ids, 2
            ]

    def _update_running_height_and_height_map(self) -> None:
        """Mirror the non-resampling tail of GRAIL ``_update_command``."""
        ema_alpha = 0.1
        self.running_ref_root_height = (
            ema_alpha * self.anchor_pos_w[:, 2] + (1 - ema_alpha) * self.running_ref_root_height
        )
        if not self.cfg.use_height_map:
            return
        root_pos_w = self.robot.data.root_pos_w
        root_quat_w = self.robot.data.root_quat_w
        ray_starts_w = root_pos_w.unsqueeze(1).expand(-1, self.num_rays, -1)
        root_quat_expanded = get_heading_q(root_quat_w).unsqueeze(1).expand(-1, self.num_rays, -1)
        ray_dirs_w = quat_apply(root_quat_expanded, self.ray_dirs_local)
        scan_dot_pos_w, _ = self.height_map.raycast_fused(
            self.object_root_pos,
            self.object_root_quat,
            ray_starts_w,
            ray_dirs_w,
            n_mesh_per_cam=self.num_mesh_per_cam,
            mesh_ids_flattened=self.mesh_ids,
            cam_ids_flattened=self.cam_ids,
            min_dist=0.0,
            max_dist=self.cfg.height_map_max_dist,
        )
        denom = torch.clamp_min(ray_starts_w[:, :, 2] - scan_dot_pos_w[:, :, 2], 1e-08)
        scale = torch.clamp(ray_starts_w[:, :, 2] / denom, max=1.0)
        self.scan_dot_pos_w[:] = (
            ray_starts_w + (scan_dot_pos_w - ray_starts_w) * scale.unsqueeze(-1)
        ).view(self.num_envs, self.num_rays_x, self.num_rays_y, 3)

    def _update_command(self):
        if not getattr(self.cfg, "terminate_on_motion_complete", False):
            self.motion_completed.zero_()
            if self.use_adaptive_sampling:
                cur_time_steps = self.motion_start_time_steps + self.time_steps
                no_failure = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
                self.motion_lib.update_adaptive_sampling(
                    no_failure, self.motion_ids, cur_time_steps
                )
            self.time_steps += 1
            env_ids = torch.where(
                self.time_steps + self.motion_start_time_steps
                >= self.motion_lib.get_time_step_total(self.motion_ids)
            )[0]
            self._resample_command(env_ids)
            self._update_running_height_and_height_map()
            return
        total_steps = self.motion_lib.get_time_step_total(self.motion_ids)
        last_abs_time_steps = (total_steps - 1).clamp_min(0)
        if self.use_adaptive_sampling:
            cur_time_steps = torch.minimum(
                self.motion_start_time_steps + self.time_steps, last_abs_time_steps
            )
            no_failure = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            self.motion_lib.update_adaptive_sampling(no_failure, self.motion_ids, cur_time_steps)
        next_abs_time_steps = self.motion_start_time_steps + self.time_steps + 1
        self.motion_completed = next_abs_time_steps >= total_steps
        self.time_steps += 1
        max_relative_time_steps = (total_steps - 1 - self.motion_start_time_steps).clamp_min(0)
        self.time_steps = torch.minimum(self.time_steps, max_relative_time_steps)
        self._update_running_height_and_height_map()

    def resample_family_weighted_motion_batch(self, max_num_seqs: int | None = None) -> bool:
        """Reload exact family quotas; adaptive failure weights apply within families."""
        self._sync_adaptive_sampling_failure_rates()
        sampler = getattr(self, "motion_family_sampler", None)
        if sampler is None:
            ok = self.motion_lib.load_motions_for_training(max_num_seqs=max_num_seqs)
            self._refresh_long_strip_motion_subset()
            self._refresh_reference_contact_event_batch()
            self._reset_contact_event_reward_caches()
            return ok
        max_n = min(
            int(max_num_seqs or self.max_num_load_motions), int(self.motion_lib._num_unique_motions)
        )
        failure_scores = aggregate_motion_failure_scores(self.motion_lib)
        indices = sampler.sample_indices(max_n, failure_scores=failure_scores)
        if self._hard_pair_enabled() and (
            not bool(self._hard_pair_cfg().get("clear_buffer_on_motion_reload", True))
        ):
            buffer = getattr(self._env, "_hard_pair_buffer", None)
            pin_frac = float(self._hard_pair_cfg().get("batch_pin_frac", 0.0))
            pin_n = max(int(round(max_n * pin_frac)), 0)
            if buffer is not None and pin_n > 0 and (len(buffer) > 0):
                catalog_keys = [str(k) for k in getattr(self.motion_lib, "_motion_data_keys", [])]
                key_to_catalog = {k: i for i, k in enumerate(catalog_keys)}
                pin_keys = buffer.top_motion_keys(pin_n)
                pin_idxs = [key_to_catalog[k] for k in pin_keys if k in key_to_catalog]
                if pin_idxs:
                    indices_cpu = indices.detach().to(device="cpu", dtype=torch.long)
                    present = set(indices_cpu.tolist())
                    new_pins = [i for i in pin_idxs if i not in present]
                    if new_pins:
                        replace_n = min(len(new_pins), int(indices_cpu.numel()))
                        if replace_n > 0:
                            indices_cpu[-replace_n:] = torch.tensor(
                                new_pins[:replace_n], dtype=torch.long
                            )
                            seen: set[int] = set()
                            ordered: list[int] = []
                            for idx in indices_cpu.tolist():
                                if idx in seen:
                                    continue
                                seen.add(idx)
                                ordered.append(int(idx))
                            for idx in indices.detach().to(device="cpu").tolist():
                                if len(ordered) >= max_n:
                                    break
                                if int(idx) not in seen:
                                    seen.add(int(idx))
                                    ordered.append(int(idx))
                            indices = torch.tensor(
                                ordered[:max_n], device=indices.device, dtype=indices.dtype
                            )
        self.motion_lib.all_motions_loaded = max_n >= int(self.motion_lib._num_unique_motions)
        self.motion_lib.load_motions(
            random_sample=False, num_motions_to_load=max_n, _override_sample_idxes=indices
        )
        self._refresh_long_strip_motion_subset()
        self._install_family_active_sampling_probabilities()
        self._refresh_reference_contact_event_batch()
        print(f"[MotionFamilyBatch] {sampler.summary()}")
        if hasattr(self, "motion_ids") and hasattr(self, "motion_start_time_steps"):
            self.motion_ids = self.motion_lib.sample_motions(self.num_envs).to(
                device=self.device, dtype=self.motion_ids.dtype
            )
            self.motion_start_time_steps = self.motion_lib.sample_time_steps(
                self.motion_ids, truncate_time=None
            ).to(device=self.device, dtype=self.motion_start_time_steps.dtype)
            if getattr(self.cfg, "sample_from_n_initial_frames", None) is not None:
                n_frames = int(self.cfg.sample_from_n_initial_frames)
                self.motion_start_time_steps = torch.randint(
                    0,
                    max(n_frames, 1),
                    (self.num_envs,),
                    device=self.device,
                    dtype=self.motion_start_time_steps.dtype,
                )
                if hasattr(self, "time_steps"):
                    self.time_steps.zero_()
            elif getattr(self.cfg, "sample_start_with_episode_horizon", False):
                env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
                self.motion_start_time_steps[env_ids] = (
                    self._sample_start_time_steps_for_current_motions(env_ids)
                )
                if hasattr(self, "time_steps"):
                    self.time_steps[env_ids] = 0
            elif getattr(self.cfg, "start_from_first_frame", False):
                self.motion_start_time_steps.zero_()
                if hasattr(self, "time_steps"):
                    self.time_steps.zero_()
            elif hasattr(self, "time_steps"):
                self.time_steps.zero_()
            self.motion_num_steps = self.motion_lib.get_motion_num_steps(self.motion_ids)
            try:
                from .keybody_metrics import reset_kb_metric_buffers

                reset_kb_metric_buffers(self)
            except Exception:
                pass
            if hasattr(self, "num_future_frames"):
                self.future_motion_ids = self.motion_ids.repeat_interleave(self.num_future_frames)
            if hasattr(self, "smpl_num_future_frames"):
                self.smpl_future_motion_ids = self.motion_ids.repeat_interleave(
                    self.smpl_num_future_frames
                )
            self._reset_contact_event_reward_caches()
        return True

    def _resolve_reference_contact_manifest(self) -> Path | None:
        configured = getattr(self.cfg, "reference_contact_events_manifest", None)
        if configured is None:
            return None
        if str(configured) != "auto":
            return Path(str(configured)).expanduser().resolve()
        motion_file = getattr(getattr(self.motion_lib, "m_cfg", None), "motion_file", None)
        roots = motion_file if isinstance(motion_file, (list, tuple)) else [motion_file]
        candidates = [
            Path(str(root)).expanduser().resolve() / "reference_contact_events_manifest_v1.json"
            for root in roots
            if root is not None
        ]
        existing = [path for path in candidates if path.is_file()]
        if len(existing) != 1:
            raise FileNotFoundError(
                f"FootholdActual v4 requires exactly one motion root with reference_contact_events_manifest_v1.json; searched={candidates}"
            )
        return existing[0]

    def _refresh_reference_contact_event_batch(self) -> None:
        """Load sidecars for the active MotionLib subset after every batch reload.

        Next-phase hook (not wired yet): after this refresh, call
        ``_refresh_contact_keyframe_repair_batch`` using
        ``mdp.contact_keyframe_repair.repair_loaded_motion_batch`` with an
        ``IsaacMeshHeightQuery`` over the live training terrain. See
        ``docs/contact_keyframe_repair.md``.
        """
        manifest = self._resolve_reference_contact_manifest()
        if manifest is None:
            self.reference_contact_events = None
            return
        keys = [str(key) for key in self.motion_lib.curr_motion_keys]
        existing = getattr(self, "reference_contact_events", None)
        if (
            isinstance(existing, ReferenceContactEventTensorBatch)
            and existing.catalog_keys == tuple(keys)
            and (getattr(self, "_reference_contact_manifest_path", None) == manifest)
        ):
            return
        motion_ids = torch.arange(len(keys), device=self.device, dtype=torch.long)
        frames = (
            self.motion_lib.get_time_step_total(motion_ids)
            .detach()
            .to(device="cpu", dtype=torch.long)
            .tolist()
        )
        catalog = ReferenceContactEventCatalog(manifest)
        self.reference_contact_events = ReferenceContactEventTensorBatch(
            catalog, keys, expected_frames=frames, device=self.device
        )
        self._reference_contact_manifest_path = manifest
        self._reference_contact_catalog = catalog
        self._reference_contact_manifest = manifest
        print(
            f"[ReferenceContactEvents] loaded {len(keys)} motions, {self.reference_contact_events.event_foot.numel()} flight events from {manifest}"
        )

    def _sync_adaptive_sampling_failure_rates(self) -> None:
        """Refresh motion-bin failure rates before any sampler reads them."""
        if not getattr(self, "use_adaptive_sampling", False):
            return
        dist = getattr(torch, "distributed", None)
        if (
            dist is not None
            and dist.is_available()
            and dist.is_initialized()
            and (dist.get_world_size() > 1)
        ):
            world_size = dist.get_world_size()
            for name in ("adp_samp_num_episodes", "adp_samp_num_failures"):
                value = getattr(self.motion_lib, name)
                if value.is_inference():
                    value = value.clone()
                    setattr(self.motion_lib, name, value)
                dist.all_reduce(value, op=dist.ReduceOp.SUM)
                value.div_(world_size)
        sync = getattr(self.motion_lib, "sync_and_compute_adaptive_sampling", None)
        if callable(sync):
            sync(sync_across_gpus=False)

    def _install_family_active_sampling_probabilities(self) -> None:
        """Install family-local probabilities for actual env episode sampling.

        Batch membership and runtime episode starts now share the same contract:
        exact configured family mass, then uniform+tempered failure within family.
        Time bins inside each selected motion use that same safe mixture.
        """
        sampler = getattr(self, "motion_family_sampler", None)
        if sampler is None or not hasattr(self.motion_lib, "_curr_motion_ids"):
            return
        failure_scores = aggregate_motion_failure_scores(self.motion_lib)
        active_dataset_ids = self.motion_lib._curr_motion_ids.detach().to(
            device="cpu", dtype=torch.long
        )
        slow_draw_mask_fn = getattr(sampler, "active_batch_slow_draw_mask", None)
        slow_draw_mask = (
            slow_draw_mask_fn(active_dataset_ids) if callable(slow_draw_mask_fn) else None
        )
        catalog_uniform = getattr(sampler, "base_sampling", "family_quota") == "catalog_uniform"
        if catalog_uniform:
            active_families = [
                str(sampler.family_by_catalog_index[int(index)])
                for index in active_dataset_ids.tolist()
            ]
            family_names = sorted(set(active_families))
        else:
            family_names = list(sampler.proportions)
        if slow_draw_mask is not None:
            slow_draw_mask = slow_draw_mask.to(device="cpu", dtype=torch.bool)
            if bool(slow_draw_mask.any()):
                family_names.append("slow_walk_boost")
        family_ids = torch.full((active_dataset_ids.numel(),), -1, dtype=torch.long)
        if slow_draw_mask is not None and bool(slow_draw_mask.any()):
            family_ids[slow_draw_mask] = len(family_names) - 1
        for family_index, family in enumerate(family_names):
            if family == "slow_walk_boost":
                continue
            if catalog_uniform:
                in_family = torch.as_tensor(
                    [label == family for label in active_families], dtype=torch.bool
                )
            else:
                in_family = torch.isin(active_dataset_ids, sampler.pools[family])
            if slow_draw_mask is not None:
                in_family &= ~slow_draw_mask
            family_ids[in_family] = family_index
        if bool((family_ids < 0).any()):
            raise ValueError("active motion batch contains an unclassified family")
        self.active_motion_family_names = tuple(family_names)
        self.active_motion_family_ids = family_ids.to(self.device)
        motion_prob_cpu = sampler.active_batch_motion_probabilities(
            self.motion_lib._curr_motion_ids,
            failure_scores=failure_scores,
            slow_draw_mask=slow_draw_mask,
        )
        stats_device = self.motion_lib._sampling_prob.device
        motion_prob = motion_prob_cpu.to(device=stats_device, dtype=torch.float32)
        self.motion_lib._sampling_batch_prob = motion_prob
        if not getattr(self, "use_adaptive_sampling", False):
            return
        bin_parts = []
        for local_id, dataset_id in enumerate(self.motion_lib._curr_motion_ids.tolist()):
            bins = self.motion_lib.orig_motion_id_to_bins[int(dataset_id)]
            bin_failure = self.motion_lib.adp_samp_failure_rate[bins]
            conditional = uniform_tempered_failure_probabilities(
                bin_failure,
                uniform_mix=sampler.adaptive_uniform_mix,
                temperature=sampler.failure_temperature,
            ).to(device=stats_device, dtype=torch.float32)
            bin_parts.append(motion_prob[local_id] * conditional)
        active_prob = torch.cat(bin_parts)
        self.motion_lib.adp_sampling_active_prob = active_prob / active_prob.sum()

    def refresh_family_active_sampling_probabilities(self) -> None:
        """Refresh runtime probabilities after restoring adaptive statistics."""
        sync = getattr(self.motion_lib, "sync_and_compute_adaptive_sampling", None)
        if callable(sync):
            sync(sync_across_gpus=False)
        self._install_family_active_sampling_probabilities()

    def suppress_adaptive_failure_attribution_once(self) -> None:
        """Mark the next command reset as administrative, not an episode failure."""
        self._suppress_adaptive_failure_attribution_once = True

    def _env_ids_to_tensor(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)[env_ids]
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long).flatten()
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()

    def _record_adaptive_failures_before_resample(self, env_ids: torch.Tensor) -> None:
        """Attribute hard resets to the old motion before ``super()`` resamples it.

        Isaac computes termination flags before command reset, but command reset
        immediately samples a new motion.  Therefore failure counts must be
        recorded here, using the pre-resample ``motion_ids`` and clamped frame
        cursor.  Exposure is updated every step in ``_update_command``; this
        method adds only failure counts to avoid double-counting terminal
        exposure.
        """
        if getattr(self, "_suppress_adaptive_failure_attribution_once", False):
            self._suppress_adaptive_failure_attribution_once = False
            return
        if (
            env_ids.numel() == 0
            or not getattr(self, "use_adaptive_sampling", False)
            or (not hasattr(self, "motion_ids"))
            or (not hasattr(self, "motion_start_time_steps"))
            or (not hasattr(self, "time_steps"))
            or (not hasattr(self._env, "reset_terminated"))
        ):
            return
        reset_terminated = self._env.reset_terminated[env_ids].to(
            device=self.device, dtype=torch.bool
        )
        hard_failure = reset_terminated
        if not bool(hard_failure.any()):
            return
        stats_device = self.motion_lib.adp_samp_num_failures.device
        motion_ids = self.motion_ids[env_ids].to(device=stats_device, dtype=torch.long).clone()
        num_loaded = int(getattr(self.motion_lib, "_num_motions", 0))
        if num_loaded <= 0:
            raise RuntimeError("failure attribution has no loaded motions")
        invalid_local_id = (motion_ids < 0) | (motion_ids >= num_loaded)
        if bool(invalid_local_id.any()):
            bad = motion_ids[invalid_local_id][:8].detach().cpu().tolist()
            raise RuntimeError(
                f"failure attribution batch-local motion id is out of range: loaded={num_loaded}, bad={bad}"
            )
        total_steps = self.motion_lib.get_time_step_total(motion_ids).to(
            device=stats_device, dtype=torch.long
        )
        if bool((total_steps <= 0).any()):
            raise RuntimeError("failure attribution motion has no valid frames")
        local_time_steps = self.motion_start_time_steps[env_ids].to(
            device=stats_device, dtype=torch.long
        ) + self.time_steps[env_ids].to(device=stats_device, dtype=torch.long)
        invalid_local_frame = (local_time_steps < 0) | (local_time_steps >= total_steps)
        if bool(invalid_local_frame.any()):
            bad_motion = motion_ids[invalid_local_frame][:8].detach().cpu().tolist()
            bad_frame = local_time_steps[invalid_local_frame][:8].detach().cpu().tolist()
            bad_total = total_steps[invalid_local_frame][:8].detach().cpu().tolist()
            raise RuntimeError(
                f"failure attribution local frame is out of range: motion={bad_motion}, frame={bad_frame}, total={bad_total}"
            )
        dataset_motion_ids = self.motion_lib.get_motion_ids_in_dataset(motion_ids).to(
            device=stats_device, dtype=torch.long
        )
        length_starts = self.motion_lib.adp_samp_length_starts.to(
            device=stats_device, dtype=torch.long
        )
        frame_to_bin = self.motion_lib.adp_samp_frame_to_bin.to(
            device=stats_device, dtype=torch.long
        )
        max_dataset_id = int(length_starts.numel()) - 1
        max_frame = int(frame_to_bin.numel()) - 1
        if max_dataset_id < 0 or max_frame < 0:
            return
        if bool(((dataset_motion_ids < 0) | (dataset_motion_ids > max_dataset_id)).any()):
            raise RuntimeError("failure attribution dataset motion id is out of range")
        global_time_steps = length_starts[dataset_motion_ids] + local_time_steps
        if bool(((global_time_steps < 0) | (global_time_steps > max_frame)).any()):
            raise RuntimeError("failure attribution global frame is out of range")
        failed_global_steps = global_time_steps[hard_failure.to(device=stats_device)]
        if failed_global_steps.numel() == 0:
            return
        bin_ids = frame_to_bin[failed_global_steps]
        num_bins = int(self.motion_lib.adp_samp_num_bins)
        failure_counts = torch.bincount(bin_ids, minlength=num_bins)
        multiplier = self.motion_lib.adaptive_sampling_cfg.get("failure_counts_multiplier", 1)
        self.motion_lib.adp_samp_num_failures += failure_counts * multiplier

    def _reset_contact_event_reward_caches(self, env_ids: torch.Tensor | None = None) -> None:
        """Invalidate the original Teacher reward caches after motion reset."""
        ids = None if env_ids is None else self._env_ids_to_tensor(env_ids)
        reset_teacher_reward_caches(self._env, ids)


    def _reseed_default_pose_for_zero_dof_carriers(self, env_ids: torch.Tensor) -> None:
        """If motion ``dof≈0`` (ACCAD SMPL carrier), seed gear_sonic default standing.

        Absolute zero joints are *not* the SONIC standing pose (``a≈0`` means
        ``q = default``). Writing zeros twists frozen SONIC proprio / g1_dyn.

        After reseed, re-lift with *robot* foot clearance — motion-ref Z snap no
        longer matches default-standing foot–root geometry (feet otherwise sink).
        """
        if env_ids.numel() == 0:
            return
        ref = self.joint_pos[env_ids]
        carrier = ref.abs().amax(dim=-1) < 1e-05
        if not bool(carrier.any()):
            return
        ids = env_ids[carrier]
        default = self.robot.data.default_joint_pos[ids].clone()
        vel = torch.zeros_like(default)
        self.robot.write_joint_state_to_sim(default, vel, env_ids=ids)
        self._env.scene.write_data_to_sim()
        self._env.sim.forward()
        snap_robot_feet_clearance_to_terrain(self, ids)

    def _rsi_xy_rebase_enabled(self) -> bool:
        return bool(getattr(self.cfg, "rebase_rsi_xy_to_env_origin", True))

    def _apply_rsi_xy_rebase(self, pos: torch.Tensor) -> torch.Tensor:
        """Subtract per-env RSI motion-local XY from a world-frame position tensor.

        ``pos`` leading dim is ``num_envs``; trailing dim is XYZ.
        """
        if not self._rsi_xy_rebase_active or not self._rsi_xy_rebase_enabled():
            return pos
        out = pos.clone()
        anchor = self.rsi_xy_anchor
        while anchor.ndim < out.ndim:
            anchor = anchor.unsqueeze(1)
        out[..., 0] = out[..., 0] - anchor[..., 0]
        out[..., 1] = out[..., 1] - anchor[..., 1]
        return out

    def _strip_heading_offsets(self) -> torch.Tensor:
        """Per-env raw-reference → +X yaw offsets; zero on square tiles."""
        offset = getattr(self, "_strip_heading_yaw_offset", None)
        if offset is None:
            offset = torch.zeros(self.num_envs, device=self.device)
            self._strip_heading_yaw_offset = offset
        return offset

    def _apply_strip_heading_to_pos(self, pos: torch.Tensor) -> torch.Tensor:
        off = self._strip_heading_offsets()
        if not bool((off.abs() > 1e-07).any()):
            return pos
        out = pos.clone()
        flat = out.shape[-1] != 3
        if flat:
            if out.shape[-1] % 3 != 0:
                raise ValueError(f"Expected XYZ-packed strip position, got {tuple(out.shape)}")
            grouped = out.reshape(*out.shape[:-1], -1, 3)
        else:
            grouped = out
        anchor = self._env.scene.env_origins[:, :2]
        view = (self.num_envs,) + (1,) * (grouped.ndim - 2)
        rel = grouped[..., :2] - anchor.view(*view, 2)
        grouped[..., :2] = _rotate_xy(rel, off.view(*view)) + anchor.view(*view, 2)
        return grouped.reshape_as(out) if flat else grouped

    def _apply_strip_heading_to_vec(self, vec: torch.Tensor) -> torch.Tensor:
        off = self._strip_heading_offsets()
        if not bool((off.abs() > 1e-07).any()):
            return vec
        out = vec.clone()
        flat = out.shape[-1] != 3
        if flat:
            if out.shape[-1] % 3 != 0:
                raise ValueError(f"Expected XYZ-packed strip vector, got {tuple(out.shape)}")
            grouped = out.reshape(*out.shape[:-1], -1, 3)
        else:
            grouped = out
        view = (self.num_envs,) + (1,) * (grouped.ndim - 2)
        grouped[..., :2] = _rotate_xy(grouped[..., :2], off.view(*view))
        return grouped.reshape_as(out) if flat else grouped

    def _apply_strip_heading_to_quat(self, quat: torch.Tensor) -> torch.Tensor:
        off = self._strip_heading_offsets()
        if not bool((off.abs() > 1e-07).any()):
            return quat
        out = quat.clone()
        flat = out.shape[-1] != 4
        if flat:
            if out.shape[-1] % 4 != 0:
                raise ValueError(f"Expected WXYZ-packed strip quaternion, got {tuple(out.shape)}")
            grouped = out.reshape(*out.shape[:-1], -1, 4)
        else:
            grouped = out
        view = (self.num_envs,) + (1,) * (grouped.ndim - 2)
        half = 0.5 * off.view(*view)
        rot = torch.zeros_like(grouped)
        rot[..., 0] = torch.cos(half)
        rot[..., 3] = torch.sin(half)
        result = quat_mul(rot, grouped)
        return result.reshape_as(out) if flat else result

    def _update_rsi_xy_anchor(self, env_ids: torch.Tensor) -> None:
        """Cache motion-local root XY at the current RSI frame for ``env_ids``."""
        if env_ids.numel() == 0 or not self._rsi_xy_rebase_enabled():
            return
        steps = self.motion_start_time_steps[env_ids].to(dtype=torch.long)
        root_xy = self.motion_lib.get_body_pos_w(self.motion_ids[env_ids], steps)[:, 0, :2]
        self.rsi_xy_anchor[env_ids] = root_xy.to(dtype=self.rsi_xy_anchor.dtype)

    def _rebase_robot_root_xy_to_env_origin(self, env_ids: torch.Tensor) -> None:
        """Move robot root XY onto the subterrain origin, preserving pose noise.

        Contract: robot was written at ``env_origins + motion_xy(start) + noise``
        and ``rsi_xy_anchor = motion_xy(start)`` for the **same** ``start``.
        Then ``robot_xy − anchor → origins + noise``.  Mid-clip horizon starts
        must rewrite RSI via ``_reload_robot_rsi_state_from_starts`` before this
        runs; otherwise a frame-0 write minus mid-clip anchor drifts mid-tile.
        """
        if env_ids.numel() == 0 or not self._rsi_xy_rebase_enabled():
            return
        root_state = self.robot.data.root_state_w[env_ids].clone()
        root_state[:, :2] = rebase_rsi_xy(root_state[:, :2], self.rsi_xy_anchor[env_ids],
                                       self._env.scene.env_origins[env_ids, :2], evaluating=self.is_evaluating)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    def _refresh_body_relative_buffers(self, env_ids: torch.Tensor) -> None:
        refresh_relative_body_buffers(self, env_ids, quat_mul=quat_mul, quat_inv=quat_inv,
                                      get_heading_q=get_heading_q, quat_apply=quat_apply)

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_pos(
            self._apply_rsi_xy_rebase(TrackingCommand.body_pos_w.fget(self))
        )

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_quat(TrackingCommand.body_quat_w.fget(self))

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(TrackingCommand.body_lin_vel_w.fget(self))

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(TrackingCommand.body_ang_vel_w.fget(self))

    @property
    def body_quat_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_quat(
            TrackingCommand.body_quat_w_multi_future.fget(self)
        )

    @property
    def body_lin_vel_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(
            TrackingCommand.body_lin_vel_w_multi_future.fget(self)
        )

    @property
    def body_ang_vel_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(
            TrackingCommand.body_ang_vel_w_multi_future.fget(self)
        )

    @property
    def body_pos_w_multi_future(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, -1, 3)
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
        return self._apply_strip_heading_to_pos(self._apply_rsi_xy_rebase(body_pos_w_env)).reshape(
            self.num_envs, -1
        )

    @property
    def body_pos_dif_w(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, :]
        body_pos_w_env = self._apply_strip_heading_to_pos(self._apply_rsi_xy_rebase(body_pos_w_env))
        return body_pos_w_env - self.robot_body_pos_w

    @property
    def body_pos_dif_w_multi_future(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, -1, 3)
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
        body_pos_w_env = self._apply_strip_heading_to_pos(self._apply_rsi_xy_rebase(body_pos_w_env))
        return (body_pos_w_env - self.robot_body_pos_w[:, None, :, :]).reshape(self.num_envs, -1)

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_pos(
            self._apply_rsi_xy_rebase(TrackingCommand.anchor_pos_w.fget(self))
        )

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_quat(TrackingCommand.anchor_quat_w.fget(self))

    @property
    def anchor_quat_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_quat(
            TrackingCommand.anchor_quat_w_multi_future.fget(self)
        )

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(TrackingCommand.anchor_lin_vel_w.fget(self))

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(TrackingCommand.anchor_ang_vel_w.fget(self))

    @property
    def anchor_lin_vel_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(
            TrackingCommand.anchor_lin_vel_w_multi_future.fget(self)
        )

    @property
    def anchor_ang_vel_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_vec(
            TrackingCommand.anchor_ang_vel_w_multi_future.fget(self)
        )

    @property
    def anchor_pos_w_multi_future(self) -> torch.Tensor:
        anchor_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        )[:, self.motion_anchor_body_index].view(self.num_envs, self.num_future_frames, -1)
        anchor_pos_w_env = anchor_pos_w + self._env.scene.env_origins[:, None, :]
        return self._apply_strip_heading_to_pos(
            self._apply_rsi_xy_rebase(anchor_pos_w_env)
        ).reshape(self.num_envs, -1)

    @property
    def reward_point_body_pos_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_pos(
            self._apply_rsi_xy_rebase(TrackingCommand.reward_point_body_pos_w.fget(self))
        )

    @property
    def vr_3point_body_pos_w(self) -> torch.Tensor:
        return self._apply_strip_heading_to_pos(
            self._apply_rsi_xy_rebase(TrackingCommand.vr_3point_body_pos_w.fget(self))
        )

    @property
    def vr_3point_body_quat_w_multi_future(self) -> torch.Tensor:
        return self._apply_strip_heading_to_quat(
            TrackingCommand.vr_3point_body_quat_w_multi_future.fget(self)
        )

    @property
    def vr_3point_body_pos_w_multi_future(self) -> torch.Tensor:
        vr_3point_original = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        )[:, self.vr_3point_body_indices_motion].view(
            self.num_envs, self.num_future_frames, len(self.cfg.vr_3point_body), -1
        )
        vr_3point_offset_extend = self.vr_3point_body_offsets.unsqueeze(1).repeat(
            1, self.num_future_frames, 1, 1
        )
        vr_3point_pos_w = (
            vr_3point_original
            + quat_apply(self.vr_3point_body_quat_w_multi_future, vr_3point_offset_extend)
            + self._env.scene.env_origins[:, None, None, :]
        )
        return self._apply_strip_heading_to_pos(self._apply_rsi_xy_rebase(vr_3point_pos_w))

    def _canonical_future_root_quat_w(self) -> torch.Tensor:
        return self.anchor_quat_w_multi_future.view(self.num_envs, self.num_future_frames, 4)

    @property
    def root_quat_multi_future(self) -> torch.Tensor:
        return self._canonical_future_root_quat_w().reshape(self.num_envs, -1)

    @property
    def root_pos_multi_future(self) -> torch.Tensor:
        return self.anchor_pos_w_multi_future.view(
            self.num_envs, self.num_future_frames, 3
        ).reshape(self.num_envs, -1)

    @property
    def root_rot_dif_l(self) -> torch.Tensor:
        root_rot_dif = quat_mul(quat_inv(self.robot_anchor_quat_w), self.anchor_quat_w)
        return matrix_from_quat(root_rot_dif)[..., :2].reshape(self.num_envs, -1)

    @property
    def root_rot_dif_l_multi_future(self) -> torch.Tensor:
        ref = self._canonical_future_root_quat_w()
        robot = self.robot_anchor_quat_w[:, None, :].expand_as(ref)
        root_rot_dif = quat_mul(quat_inv(robot), ref)
        return matrix_from_quat(root_rot_dif)[..., :2].reshape(self.num_envs, -1)

    @property
    def root_rot_dif_heading_multi_future(self) -> torch.Tensor:
        ref = self._canonical_future_root_quat_w()
        heading_inv = quat_inv(get_heading_q(self.robot_anchor_quat_w))[:, None, :]
        root_rot_dif = quat_mul(heading_inv.expand_as(ref), ref)
        return matrix_from_quat(root_rot_dif)[..., :2].reshape(self.num_envs, -1)

    @property
    def heading_diff_robot_ref(self) -> torch.Tensor:
        ref_first_heading = get_heading_q(self._canonical_future_root_quat_w()[:, 0, :])
        heading_diff = quat_mul(
            quat_inv(get_heading_q(self.robot_anchor_quat_w)), ref_first_heading
        )
        return matrix_from_quat(heading_diff)[..., :2].reshape(self.num_envs, -1)

    @property
    def root_rot_w_multi_future(self) -> torch.Tensor:
        return matrix_from_quat(self._canonical_future_root_quat_w())[..., :2].reshape(
            self.num_envs, -1
        )

    def _hard_pair_cfg(self) -> dict:
        cfg = getattr(self.cfg, "hard_pair_sampling", None)
        return cfg if isinstance(cfg, dict) else {}

    def _long_strip_sampling_cfg(self) -> dict:
        """Configuration for the narrow-course motion compatibility contract."""
        cfg = getattr(self.cfg, "long_strip_motion_sampling", None)
        return cfg if isinstance(cfg, dict) else {}

    def _long_strip_sampling_enabled(self) -> bool:
        return bool(self._long_strip_sampling_cfg().get("enabled", False))

    def _refresh_long_strip_motion_subset(self) -> None:
        """Resolve the strip subset manifest and map it into the active GPU batch.

        Manifest resolution is once per MotionLib reload, not per reset.
        ``subset_dir="auto"`` (default) accepts both v8 ``…_0p5m`` and v7
        ``…_0p6m`` so historical motion libs remain reproducible.

        Also caches ``long_strip ∩ slow_walk`` active-local ids so strip resets
        can apply slow boost *inside* the hard lateral constraint (never from
        the global slow pool).
        """
        if not self._long_strip_sampling_enabled():
            self._long_strip_compatible_keys = None
            self._long_strip_compatible_aliases = set()
            self._long_strip_active_motion_ids = torch.zeros(
                0, device=self.device, dtype=torch.long
            )
            self._long_strip_slow_active_motion_ids = torch.zeros(
                0, device=self.device, dtype=torch.long
            )
            return
        subset_dir = str(
            self._long_strip_sampling_cfg().get("subset_dir", DEFAULT_LONG_STRIP_SUBSET_DIR)
        )
        motion_file = getattr(getattr(self.motion_lib, "m_cfg", None), "motion_file", None)
        roots = motion_file if isinstance(motion_file, (list, tuple)) else [motion_file]
        manifests: list[set[str]] = []
        missing: list[Path] = []
        for root in roots:
            if root is None:
                continue
            try:
                manifests.append(load_long_strip_compatible_keys(root, subset_dir=subset_dir))
            except FileNotFoundError:
                missing.append(Path(str(root)).expanduser().resolve())
        if len(manifests) != 1:
            raise FileNotFoundError(
                f"long_strip_motion_sampling requires exactly one motion root with a long-strip subset (subset_dir={subset_dir!r}; auto tries v8 …_0p5m then v7 …_0p6m); roots without it={missing}."
            )
        self._long_strip_compatible_keys = manifests[0]
        self._long_strip_compatible_aliases = compatible_key_aliases(manifests[0])
        active_keys = [str(k) for k in getattr(self.motion_lib, "curr_motion_keys", None) or []]
        active = compatible_catalog_indices(active_keys, manifests[0])
        self._long_strip_active_motion_ids = torch.tensor(
            active, device=self.device, dtype=torch.long
        )
        self._long_strip_slow_active_motion_ids = (
            self._intersect_long_strip_with_slow_walk_active_ids()
        )

    def _intersect_long_strip_with_slow_walk_active_ids(self) -> torch.Tensor:
        """Active-local ids in ``long_strip ∩ slow_walk_pool`` (may be empty)."""
        strip = self._long_strip_active_motion_ids
        if strip.numel() == 0:
            return torch.zeros(0, device=self.device, dtype=torch.long)
        sampler = getattr(self, "motion_family_sampler", None)
        if (
            sampler is None
            or not bool(getattr(sampler, "slow_walk_boost_enabled", False))
            or getattr(sampler, "slow_walk_pool", None) is None
            or (int(sampler.slow_walk_pool.numel()) == 0)
        ):
            return torch.zeros(0, device=self.device, dtype=torch.long)
        curr_ids = getattr(self.motion_lib, "_curr_motion_ids", None)
        if curr_ids is None:
            return torch.zeros(0, device=self.device, dtype=torch.long)
        catalog = curr_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        slow_catalog = sampler.slow_walk_pool.detach().to(device="cpu", dtype=torch.long)
        local_is_slow = torch.isin(catalog, slow_catalog)
        slow_local = torch.where(local_is_slow)[0]
        if slow_local.numel() == 0:
            return torch.zeros(0, device=self.device, dtype=torch.long)
        strip_cpu = strip.detach().to(device="cpu", dtype=torch.long)
        intersect = slow_local[torch.isin(slow_local, strip_cpu)]
        return intersect.to(device=self.device, dtype=torch.long)

    def _assert_long_strip_motion_constraint(self, env_ids: torch.Tensor) -> None:
        """Hard assert: every long-strip env's motion is in the strip manifest."""
        if env_ids.numel() == 0 or not self._long_strip_sampling_enabled():
            return
        if self._long_strip_compatible_aliases is None:
            raise RuntimeError("long-strip aliases not resolved")
        keys = [str(k) for k in getattr(self.motion_lib, "curr_motion_keys", None) or []]
        if not keys:
            raise RuntimeError("long-strip assert: empty active motion batch")
        allowed = set((int(x) for x in self._long_strip_active_motion_ids.tolist()))
        for env_id in env_ids.tolist():
            mid = int(self.motion_ids[env_id].item())
            if mid not in allowed:
                key = keys[mid] if 0 <= mid < len(keys) else f"<oob:{mid}>"
                raise AssertionError(
                    f"long-strip hard constraint violated: env {env_id} sampled motion_id={mid} key={key!r} is not in the long-strip-compatible active set (n_strip={len(allowed)}). slow_walk_boost must never resample strip envs from the global slow pool."
                )
            key = keys[mid]
            if not key_is_long_strip_compatible(key, self._long_strip_compatible_aliases):
                raise AssertionError(
                    f"long-strip hard constraint violated: env {env_id} motion {key!r} failed manifest membership"
                )

    def _long_strip_mask_from_types(self, terrain_types: torch.Tensor) -> torch.Tensor:
        """Whether each terrain-column id belongs to a narrow long course."""
        if terrain_types.numel() == 0:
            return torch.zeros_like(terrain_types, dtype=torch.bool)
        terrain = self._env.scene.terrain
        gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        names_fn = getattr(gen, "column_type_names", None)
        if not callable(names_fn):
            return torch.zeros_like(terrain_types, dtype=torch.bool)
        names = list(names_fn())
        strip_columns = [i for i, name in enumerate(names) if name in LONG_STRIP_TERRAIN_NAMES]
        if not strip_columns:
            return torch.zeros_like(terrain_types, dtype=torch.bool)
        columns = torch.tensor(
            strip_columns, device=terrain_types.device, dtype=terrain_types.dtype
        )
        return (terrain_types[..., None] == columns).any(dim=-1)

    def _resample_with_forced_motion_ids(
        self,
        env_ids: torch.Tensor,
        forced_ids: torch.Tensor,
        *,
        forced_times: torch.Tensor | None = None,
    ) -> None:
        """Run the parent reset with deterministic active-GPU MotionLib ids."""
        if env_ids.numel() == 0:
            return
        if int(forced_ids.numel()) != int(env_ids.numel()):
            raise ValueError("forced motion ids must have one entry per reset env")
        ml = self.motion_lib
        orig_sample_motions = ml.sample_motions
        orig_sample_times = ml.sample_time_steps
        orig_sample_ids_times = getattr(ml, "sample_motion_ids_and_time_steps", None)

        def _force_sample_motions(n, *args, **kwargs):
            del args, kwargs
            return forced_ids if int(n) == int(env_ids.numel()) else orig_sample_motions(n)

        def _force_sample_times(motion_ids, truncate_time=None, *args, **kwargs):
            del args, kwargs
            if int(motion_ids.shape[0]) != int(env_ids.numel()):
                return orig_sample_times(motion_ids, truncate_time=truncate_time)
            if forced_times is not None:
                return forced_times
            return orig_sample_times(forced_ids, truncate_time=truncate_time)

        def _force_sample_ids_and_times(n, *args, **kwargs):
            del args, kwargs
            if int(n) != int(env_ids.numel()):
                return orig_sample_ids_times(n)
            times = (
                forced_times
                if forced_times is not None
                else orig_sample_times(forced_ids, truncate_time=None)
            )
            return (forced_ids, times)

        ml.sample_motions = _force_sample_motions
        ml.sample_time_steps = _force_sample_times
        if callable(orig_sample_ids_times):
            ml.sample_motion_ids_and_time_steps = _force_sample_ids_and_times
        try:
            super()._resample_command(env_ids)
        finally:
            ml.sample_motions = orig_sample_motions
            ml.sample_time_steps = orig_sample_times
            if callable(orig_sample_ids_times):
                ml.sample_motion_ids_and_time_steps = orig_sample_ids_times
        if forced_times is not None:
            starts = forced_times.to(
                device=self.motion_start_time_steps.device, dtype=self.motion_start_time_steps.dtype
            )
            self.motion_start_time_steps[env_ids] = starts
            if hasattr(self, "time_steps"):
                self.time_steps[env_ids] = 0
            self._reload_robot_rsi_state_from_starts(env_ids)
        elif getattr(self.cfg, "sample_start_with_episode_horizon", False):
            self._apply_episode_horizon_start_times(env_ids)
        elif getattr(self.cfg, "start_from_first_frame", False):
            self.motion_start_time_steps[env_ids] = 0
            if hasattr(self, "time_steps"):
                self.time_steps[env_ids] = 0

    def _resample_long_strip_envs(self, env_ids: torch.Tensor) -> None:
        """Sample strip envs under a hard long-strip constraint.

        Contract (hard):
          ``picked ∈ long_strip_compatible`` always.

        Soft slow boost *inside* that set only:
          ``candidate = long_strip ∩ {slow_pool if boost slot; else all strip}``.

        Never samples from the global slow pool (that would let lateral-wide
        slow clips such as A443 arcs land on 1.2 m strips).
        """
        if env_ids.numel() == 0:
            return
        strip_all = self._long_strip_active_motion_ids
        if strip_all.numel() == 0:
            raise RuntimeError(
                "long-strip reset has no compatible motion in the active GPU batch. Use a catalog with long_strip_lateral_le_0p5m (v8) or long_strip_lateral_le_0p6m (v7), or increase/reload the batch."
            )
        n = int(env_ids.numel())
        picked = torch.empty(n, device=self.device, dtype=torch.long)
        strip_slow = self._long_strip_slow_active_motion_ids
        sampler = getattr(self, "motion_family_sampler", None)
        frac = 0.0
        if (
            sampler is not None
            and bool(getattr(sampler, "slow_walk_boost_enabled", False))
            and (strip_slow.numel() > 0)
        ):
            frac = float(getattr(sampler, "slow_walk_fraction", 0.0))
        if frac > 0.0:
            want_slow = torch.rand(n, device=self.device) < frac
        else:
            want_slow = torch.zeros(n, device=self.device, dtype=torch.bool)
        n_slow = int(want_slow.sum().item())
        n_rest = n - n_slow
        if n_slow > 0:
            pool = strip_slow
            picked[want_slow] = pool[torch.randint(pool.numel(), (n_slow,), device=self.device)]
        if n_rest > 0:
            pool = strip_all
            picked[~want_slow] = pool[torch.randint(pool.numel(), (n_rest,), device=self.device)]
        picked = picked.to(device=self.motion_ids.device, dtype=self.motion_ids.dtype)
        self._resample_with_forced_motion_ids(env_ids, picked)
        self._assert_long_strip_motion_constraint(env_ids)

    def _hard_pair_enabled(self) -> bool:
        return bool(self._hard_pair_cfg().get("enabled", False))

    def clear_hard_pair_buffer_on_motion_reload(self) -> int:
        """Wipe hard-pair priority buffer when the GPU motion subset reloads.

        With ``batch_pin_frac=0``, stale pairs from the previous 2048-subset cannot
        be replayed anyway. Clearing keeps the buffer scoped to the current
        reload window so hard hit-rate can rebuild over the next
        ``motion_resample_interval`` iters instead of accumulating unreachable
        catalog history.
        """
        if not self._hard_pair_enabled():
            return 0
        if not bool(self._hard_pair_cfg().get("clear_buffer_on_motion_reload", True)):
            return 0
        buffer = getattr(self._env, "_hard_pair_buffer", None)
        if buffer is None or not hasattr(buffer, "clear"):
            return 0
        dropped = int(buffer.clear())
        if dropped > 0:
            print(
                f"[HardPair] cleared buffer on motion reload ({dropped} pairs dropped; rebuild next interval)"
            )
        return dropped

    def _ensure_env_hard_pair_buffers(self) -> None:
        from .curriculums import _ensure_hard_pair_episode_buffers

        _ensure_hard_pair_episode_buffers(self._env)

    def _loaded_motion_key_to_local(self) -> dict[str, int]:
        keys = getattr(self.motion_lib, "curr_motion_keys", None) or []
        return {str(k): i for i, k in enumerate(keys)}

    def _bind_hard_pair_terrain(
        self, env_ids: torch.Tensor, terrain_types: torch.Tensor, terrain_levels: torch.Tensor
    ) -> None:
        terrain = self._env.scene.terrain
        if terrain.terrain_origins is None or env_ids.numel() == 0:
            return
        max_level = int(terrain.terrain_origins.shape[0]) - 1
        max_type = int(terrain.terrain_origins.shape[1]) - 1
        levels = terrain_levels.to(device=terrain.terrain_levels.device, dtype=torch.long)
        types = terrain_types.to(device=terrain.terrain_types.device, dtype=torch.long)
        levels = levels.clamp(0, max(max_level, 0))
        types = types.clamp(0, max(max_type, 0))
        terrain.terrain_levels[env_ids] = levels
        terrain.terrain_types[env_ids] = types
        terrain.env_origins[env_ids] = terrain.terrain_origins[levels, types]

    def _record_hard_pair_episode_identity(
        self,
        env_ids: torch.Tensor,
        *,
        is_base: torch.Tensor,
        motion_keys: list[str] | None = None,
        window_bins: torch.Tensor | None = None,
        terrain_types: torch.Tensor | None = None,
        terrain_levels: torch.Tensor | None = None,
    ) -> None:
        self._ensure_env_hard_pair_buffers()
        env = self._env
        env._hard_pair_episode_is_base[env_ids] = is_base.to(device=env.device, dtype=torch.bool)
        terrain = env.scene.terrain
        key_to_local = self._loaded_motion_key_to_local()
        from .hard_pair_sampling import window_bin_from_start_frame

        fps = float(getattr(self.motion_lib, "target_fps", 50.0))
        bin_s = float(self._hard_pair_cfg().get("window_bin_s", 5.0))
        ep_s = float(getattr(env, "max_episode_length_s", 20.0) or 20.0)
        totals = self.motion_lib.get_time_step_total(self.motion_ids[env_ids]).to(
            device=self.device, dtype=torch.long
        )
        starts = self.motion_start_time_steps[env_ids].to(device=self.device, dtype=torch.long)
        remain_s = (totals - starts).clamp(min=0).to(dtype=torch.float32) / max(fps, 1e-06)
        env._hard_pair_target_horizon_s[env_ids] = torch.minimum(
            remain_s, torch.full_like(remain_s, ep_s)
        ).clamp(min=0.001)
        for i, env_id in enumerate(env_ids.tolist()):
            if motion_keys is not None and motion_keys[i]:
                env._hard_pair_motion_key[env_id] = str(motion_keys[i])
            else:
                local_id = int(self.motion_ids[env_id].item())
                rev = {v: k for k, v in key_to_local.items()}
                env._hard_pair_motion_key[env_id] = str(rev.get(local_id, f"local_{local_id}"))
            if window_bins is not None:
                env._hard_pair_window_bin[env_id] = int(window_bins[i].item())
            else:
                t0 = int(self.motion_start_time_steps[env_id].item())
                env._hard_pair_window_bin[env_id] = window_bin_from_start_frame(
                    t0, fps=fps, bin_s=bin_s
                )
            if terrain_types is not None:
                env._hard_pair_terrain_type[env_id] = int(terrain_types[i].item())
            else:
                types = getattr(terrain, "terrain_types", None)
                env._hard_pair_terrain_type[env_id] = (
                    int(types[env_id].item()) if torch.is_tensor(types) else 0
                )
            if terrain_levels is not None:
                env._hard_pair_terrain_level[env_id] = int(terrain_levels[i].item())
            else:
                levels = getattr(terrain, "terrain_levels", None)
                env._hard_pair_terrain_level[env_id] = (
                    int(levels[env_id].item()) if torch.is_tensor(levels) else 0
                )

    def _partition_hard_pair_reset(
        self, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(base_ids, hard_ids, hard_keys, hard_bins, hard_types, hard_levels)``."""
        n = int(env_ids.numel())
        empty_t = torch.zeros(0, device=env_ids.device, dtype=torch.long)
        if n == 0 or not self._hard_pair_enabled():
            return (env_ids, empty_t, [], empty_t, empty_t, empty_t)
        self._ensure_env_hard_pair_buffers()
        env = self._env
        buffer = getattr(env, "_hard_pair_buffer", None)
        if buffer is None or len(buffer) == 0:
            return (env_ids, empty_t, [], empty_t, empty_t, empty_t)
        cfg = self._hard_pair_cfg()
        hard_prob = float(cfg.get("hard_prob", 0.5))
        want_hard = torch.rand(n, device=env_ids.device) < hard_prob
        env._hard_pair_reset_requested = float(
            getattr(env, "_hard_pair_reset_requested", 0.0)
        ) + float(want_hard.sum().item())
        if not bool(want_hard.any()):
            return (env_ids, empty_t, [], empty_t, empty_t, empty_t)
        caps = env._base_competence_level[env_ids].to(dtype=torch.long)
        loaded = self._loaded_motion_key_to_local()
        eligible_n = 0
        for i in torch.where(want_hard)[0].tolist():
            elig = buffer.eligible_indices(int(caps[i].item()), loaded)
            if elig.numel() > 0:
                eligible_n += 1
        env._hard_pair_reset_eligible = float(
            getattr(env, "_hard_pair_reset_eligible", 0.0)
        ) + float(eligible_n)
        keys, bins, types, levels, valid = buffer.sample(
            n, max_levels=caps, loaded_motion_keys=loaded
        )
        sampled_ok = valid.to(device=env_ids.device)
        valid = sampled_ok & want_hard
        if self._long_strip_sampling_enabled() and bool(valid.any()):
            strip = self._long_strip_mask_from_types(types.to(device=env_ids.device))
            incompatible = torch.tensor(
                [
                    not key_is_long_strip_compatible(str(key), self._long_strip_compatible_aliases)
                    for key in keys
                ],
                device=env_ids.device,
                dtype=torch.bool,
            )
            valid = valid & ~(strip & incompatible)
        fallback_n = int((want_hard & ~valid).sum().item())
        env._hard_pair_reset_fallback = float(
            getattr(env, "_hard_pair_reset_fallback", 0.0)
        ) + float(fallback_n)
        env._hard_pair_reset_sampled = float(getattr(env, "_hard_pair_reset_sampled", 0.0)) + float(
            valid.sum().item()
        )
        if not bool(valid.any()):
            return (env_ids, empty_t, [], empty_t, empty_t, empty_t)
        hard_local = torch.where(valid)[0]
        hard_ids = env_ids[hard_local]
        base_ids = env_ids[~valid]
        hard_keys = [keys[int(i)] for i in hard_local.tolist()]
        return (
            base_ids,
            hard_ids,
            hard_keys,
            bins[hard_local].to(device=env_ids.device),
            types[hard_local].to(device=env_ids.device),
            levels[hard_local].to(device=env_ids.device),
        )

    def _resample_hard_pair_envs(
        self,
        env_ids: torch.Tensor,
        motion_keys: list[str],
        window_bins: torch.Tensor,
        terrain_types: torch.Tensor,
        terrain_levels: torch.Tensor,
    ) -> None:
        """Force temporary (motion, window_bin, terrain) binding then place."""
        if env_ids.numel() == 0:
            return
        self._bind_hard_pair_terrain(env_ids, terrain_types, terrain_levels)
        key_to_local = self._loaded_motion_key_to_local()
        local_ids = []
        for key in motion_keys:
            if key not in key_to_local:
                raise RuntimeError(f"hard-pair motion key not loaded in GPU subset: {key}")
            local_ids.append(key_to_local[key])
        forced_ids = torch.tensor(
            local_ids, device=self.motion_ids.device, dtype=self.motion_ids.dtype
        )
        from .hard_pair_sampling import sample_start_frame_in_window_bin

        fps = float(getattr(self.motion_lib, "target_fps", 50.0))
        bin_s = float(self._hard_pair_cfg().get("window_bin_s", 5.0))
        horizon = int(max(getattr(self._env, "max_episode_length", 1), 1))
        totals = self.motion_lib.get_time_step_total(forced_ids).to(
            device=self.device, dtype=torch.long
        )
        starts: list[int] = []
        for i in range(int(env_ids.numel())):
            starts.append(
                sample_start_frame_in_window_bin(
                    int(totals[i].item()), horizon, int(window_bins[i].item()), fps=fps, bin_s=bin_s
                )
            )
        forced_times = torch.tensor(
            starts,
            device=self.motion_start_time_steps.device,
            dtype=self.motion_start_time_steps.dtype,
        )
        self._resample_with_forced_motion_ids(env_ids, forced_ids, forced_times=forced_times)
        if self._long_strip_sampling_enabled():
            strip = self._long_strip_mask_from_types(terrain_types.to(device=env_ids.device))
            if bool(strip.any()):
                self._assert_long_strip_motion_constraint(env_ids[strip])

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids_t = self._env_ids_to_tensor(env_ids)
        self._record_adaptive_failures_before_resample(env_ids_t)
        height = getattr(self, "running_ref_root_height", None)
        if torch.is_tensor(height) and height.is_inference():
            self.running_ref_root_height = height.clone()
        self._rsi_xy_rebase_active = False
        base_ids, hard_ids, hard_keys, hard_bins, hard_types, hard_levels = (
            self._partition_hard_pair_reset(env_ids_t)
        )
        if base_ids.numel() > 0:
            if self._hard_pair_enabled():
                from .curriculums import _apply_base_competence_to_terrain

                self._ensure_env_hard_pair_buffers()
                _apply_base_competence_to_terrain(self._env, base_ids)
            terrain_types = getattr(self._env.scene.terrain, "terrain_types", None)
            if torch.is_tensor(terrain_types):
                base_types = terrain_types[base_ids]
            else:
                base_types = torch.zeros_like(base_ids, dtype=torch.long)
            base_strip = (
                self._long_strip_mask_from_types(base_types)
                if self._long_strip_sampling_enabled()
                else torch.zeros_like(base_types, dtype=torch.bool)
            )
            super()._resample_command(base_ids)
            if bool(base_strip.any()):
                self._resample_long_strip_envs(base_ids[base_strip])
        if hard_ids.numel() > 0:
            self._resample_hard_pair_envs(hard_ids, hard_keys, hard_bins, hard_types, hard_levels)
        if base_ids.numel() > 0:
            self._apply_episode_horizon_start_times(base_ids)
        if self._hard_pair_enabled():
            env = self._env
            if base_ids.numel() > 0:
                self._record_hard_pair_episode_identity(
                    base_ids,
                    is_base=torch.ones(base_ids.numel(), device=base_ids.device, dtype=torch.bool),
                    terrain_types=env._base_competence_type[base_ids],
                    terrain_levels=env._base_competence_level[base_ids],
                )
            if hard_ids.numel() > 0:
                self._record_hard_pair_episode_identity(
                    hard_ids,
                    is_base=torch.zeros(hard_ids.numel(), device=hard_ids.device, dtype=torch.bool),
                    motion_keys=hard_keys,
                    window_bins=hard_bins,
                    terrain_types=hard_types,
                    terrain_levels=hard_levels,
                )
        elif base_ids.numel() > 0:
            self._record_hard_pair_episode_identity(
                base_ids,
                is_base=torch.ones(base_ids.numel(), device=base_ids.device, dtype=torch.bool),
            )
        if hasattr(self, "motion_completed"):
            self.motion_completed[env_ids_t] = False
        self._finalize_reset_geometry(env_ids_t)
        if env_ids_t.numel() == 0:
            return
        has_smpl = getattr(self.motion_lib, "motion_has_smpl", None)
        if torch.is_tensor(has_smpl):
            if not hasattr(self, "sonic_encoder_use_smpl"):
                self.sonic_encoder_use_smpl = torch.zeros(
                    self.num_envs, dtype=torch.bool, device=self.device
                )
            probability = float(getattr(self.cfg, "smpl_encoder_probability", 0.5))
            probability = max(0.0, min(1.0, probability))
            paired = has_smpl[self.motion_ids[env_ids_t].long()]
            draw = torch.rand(env_ids_t.numel(), device=self.device) < probability
            self.sonic_encoder_use_smpl[env_ids_t] = paired & draw

    def _finalize_reset_geometry(self, env_ids: torch.Tensor) -> None:
        """Snap Z / path / robot-hist baselines after raw motion resample.

        Must complete before TCRS repair; never call after repaired RSI.
        """
        if env_ids.numel() == 0:
            return
        self._update_rsi_xy_anchor(env_ids)
        self._rebase_robot_root_xy_to_env_origin(env_ids)
        if self._rsi_xy_rebase_enabled():
            self._rsi_xy_rebase_active = True
        strip_offset = self._strip_heading_offsets()
        strip_offset[env_ids] = 0.0
        if bool(getattr(self.cfg, "align_heading_to_world_x_on_strip_terrain", True)):
            terrain = self._env.scene.terrain
            gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
            names_fn = getattr(gen, "column_type_names", None)
            if callable(names_fn):
                names = list(names_fn())
                types = terrain.terrain_types[env_ids].long()
                strip = torch.zeros_like(types, dtype=torch.bool)
                valid = (types >= 0) & (types < len(names))
                if bool(valid.any()):
                    strip[valid] = torch.tensor(
                        [
                            names[int(t)] in {"long_stair_course", "long_slope_course"}
                            for t in types[valid].tolist()
                        ],
                        device=self.device,
                        dtype=torch.bool,
                    )
                if bool(strip.any()):
                    ids = env_ids[strip]
                    state = self.robot.data.root_state_w[ids].clone()
                    inv_heading = quat_inv(get_heading_q(state[:, 3:7]))
                    strip_offset[ids] = _yaw_from_quat_wxyz(inv_heading)
                    state[:, 3:7] = quat_mul(inv_heading, state[:, 3:7])
                    state[:, 7:10] = quat_apply(inv_heading, state[:, 7:10])
                    state[:, 10:13] = quat_apply(inv_heading, state[:, 10:13])
                    self.robot.write_root_state_to_sim(state, env_ids=ids)
                    self._env.scene.write_data_to_sim()
                    self._env.sim.forward()
        self._refresh_body_relative_buffers(env_ids)
        snap_command_root_z_to_terrain(self, env_ids)
        self._reseed_default_pose_for_zero_dof_carriers(env_ids)
        if not hasattr(self, "reference_anchor_z_offset"):
            self.reference_anchor_z_offset = torch.zeros(
                self.num_envs, device=self.device, dtype=self.robot_anchor_pos_w.dtype
            )
        elif self.reference_anchor_z_offset.is_inference():
            self.reference_anchor_z_offset = self.reference_anchor_z_offset.clone()
        self.reference_anchor_z_offset[env_ids] = (
            self.robot_anchor_pos_w[env_ids, 2] - self.anchor_pos_w[env_ids, 2]
        ).detach()
        self.ensure_traj_buffers()
        self._rebuild_aligned_ref_paths(env_ids)
        self._reset_robot_hist(env_ids)
        self.traj_robot_xy_hist[env_ids, 0] = self.robot_anchor_pos_w[env_ids, :2]
        self.traj_robot_hist_len[env_ids] = 1
        s0_all, _ = self.project_robot_onto_ref_path(self.robot_anchor_pos_w[:, :2])
        st_all = self.ref_path_target_arclength()
        self.traj_s_proj_prev[env_ids] = s0_all[env_ids]
        self.traj_s_target_prev[env_ids] = st_all[env_ids]
        self._reset_contact_event_reward_caches(env_ids)
        try:
            from .keybody_metrics import init_kb_path_segment, reset_kb_metric_buffers

            reset_kb_metric_buffers(self, env_ids)
            init_kb_path_segment(self, self._env, env_ids)
        except Exception:
            pass


@configclass
class TerrainAdaptiveTrackingCommandCfg(TrackingCommandCfg):
    """Same as GRAIL TrackingCommandCfg, but snaps root Z after motion reset."""

    class_type: type = TerrainAdaptiveTrackingCommand
    max_num_load_motions: int | None = None
    motion_family_sampling: dict | None = None
    smpl_encoder_probability: float = 0.5
    long_strip_motion_sampling: dict | None = None
    hard_pair_sampling: dict | None = None
    terminate_on_motion_complete: bool = False
    sample_start_with_episode_horizon: bool = True
    start_from_first_frame: bool = True
    rebase_rsi_xy_to_env_origin: bool = True
    align_heading_to_world_x_on_strip_terrain: bool = True
    reference_contact_events_manifest: str | None = None
    enable_tcrs_hotpath: bool = False
    tcrs_phase_a_only: bool = False
    tcrs_phase_a_pipeline: str = "legacy_swing_root"
    tcrs_invalid_resample_retries: int = 0
    tcrs_exclude_invalid_from_ppo: bool = True
    tcrs_catalog_root: str | None = None
    tcrs_chunk_size: int = 4096
    tcrs_max_horizon: int = 1000
    tcrs_hotpath_verbose: bool = False
    tcrs_motion_array_cache_size: int = 256


def motion_completed(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Terminate envs whose assigned motion clip has reached its last frame."""
    command = env.command_manager.get_term(command_name)
    done = getattr(command, "motion_completed", None)
    if torch.is_tensor(done):
        return done
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
