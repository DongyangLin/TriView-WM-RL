"""Record Teacher, Student, raw SONIC or blind/residual locomotion policies."""

from __future__ import annotations


def motion(argv=None):
    import argparse
    import os
    import pathlib
    import re
    import sys
    from collections import defaultdict
    from isaaclab.app import AppLauncher

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "rsl_rl"))
    import cli_args

    def _append_local_isaac_asset_root_kit_args(args_cli):
        local_asset_root = pathlib.Path(
            os.environ.get(
                "UNITREE_ISAAC_ASSET_ROOT",
                "/opt/ci/ws0001/ws_build_0001/isaac_assets_local/Assets/Isaac/5.1",
            )
        )
        if not local_asset_root.exists():
            return
        root = str(local_asset_root)
        local_asset_root_args = [
            f"--/persistent/isaac/asset_root/default={root}",
            f"--/persistent/isaac/asset_root/cloud={root}",
            f"--/persistent/isaac/asset_root/nvidia={root}",
        ]
        args_cli.kit_args = " ".join([args_cli.kit_args or "", *local_asset_root_args]).strip()

    parser = argparse.ArgumentParser(description="Record Teacher policy videos per motion.")
    parser.add_argument(
        "--task", type=str, default="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1"
    )
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument(
        "--teacher_run_dir",
        type=str,
        default=None,
        help="Explicit frozen-Teacher run directory for Student recording.",
    )
    parser.add_argument(
        "--teacher_checkpoint",
        type=str,
        default=None,
        help="Explicit frozen-Teacher checkpoint for Student recording.",
    )
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument(
        "--max_steps", type=int, default=None, help="Cap steps per clip (default: full motion)."
    )
    parser.add_argument(
        "--fps", type=float, default=50.0, help="Output video FPS (control is ~50 Hz)."
    )
    parser.add_argument(
        "--start_step",
        type=int,
        default=0,
        help="Pinned source-motion frame to start recording from (0-based).",
    )
    parser.add_argument(
        "--disable_anchor_xy_drift_termination",
        action="store_true",
        help="Disable only anchor_pos_xy_persistent_drift for diagnostic replay.",
    )
    parser.add_argument(
        "--disable_long_strip_motion_sampling",
        action="store_true",
        help="Disable the long-strip subset-manifest constraint for an explicitly pinned custom motion.",
    )
    parser.add_argument(
        "--video_subdir",
        type=str,
        default=None,
        help="Relative to the checkpoint run directory (default depends on task).",
    )
    parser.add_argument(
        "--motion_ids",
        type=str,
        default=None,
        help="Comma-separated motion indices into the *loaded* subset (unstable across runs).",
    )
    parser.add_argument(
        "--motion_keys",
        type=str,
        default=None,
        help="Comma-separated motion_lib keys (pkl stems). Forces reload of exactly these clips from the catalog so L3/L4/L5 recordings share the same motions.",
    )
    parser.add_argument(
        "--num_videos",
        type=int,
        default=None,
        help="If set (and --motion_ids unset), randomly sample this many loaded clips.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="RNG seed for motion / terrain sampling."
    )
    parser.add_argument(
        "--terrain_level_min",
        type=int,
        default=None,
        help="Min terrain row (inclusive). With max, enables per-clip random terrain.",
    )
    parser.add_argument(
        "--terrain_level_max",
        type=int,
        default=None,
        help="Max terrain row (inclusive). Formal PECP: 0–4 ≈ easy→mid curriculum rows.",
    )
    parser.add_argument(
        "--fixed_terrain_level",
        type=int,
        default=0,
        help="Fixed terrain row when random terrain is off (Gate-1 default 0).",
    )
    parser.add_argument(
        "--fixed_terrain_levels",
        type=str,
        default=None,
        help="Comma-separated terrain rows for --terrain_names product (overrides --fixed_terrain_level). Example: 4,5",
    )
    parser.add_argument(
        "--fixed_terrain_type",
        type=int,
        default=0,
        help="Fixed terrain column when random terrain is off (Gate-1 default 0).",
    )
    parser.add_argument(
        "--terrain_names",
        type=str,
        default=None,
        help="Comma-separated PECP sub-terrain names. Each sampled motion is recorded once per name at --fixed_terrain_level (Cartesian product). Example: pyramid_stairs,inverse_pyramid_stairs,random_grid",
    )
    parser.add_argument(
        "--failures_only",
        action="store_true",
        default=False,
        help="Only write terminated/ failure videos; discard successful rollouts.",
    )
    parser.add_argument(
        "--record_depth",
        action="store_true",
        default=False,
        help="Also write a depth-camera video (Student perception view) next to the RGB mp4. Auto-enabled for Depth-Student tasks unless --no_record_depth.",
    )
    parser.add_argument(
        "--no_record_depth",
        action="store_true",
        default=False,
        help="Disable depth video even on Student tasks.",
    )
    parser.add_argument(
        "--depth_upsample",
        type=int,
        default=16,
        help="Nearest-neighbor upsample factor for depth mp4 (default 16 → 18x32→288x512).",
    )
    parser.add_argument(
        "--depth_focus_lo",
        type=float,
        default=0.45,
        help="Depth viz mid-band low edge in metres (self-occlude below is muted).",
    )
    parser.add_argument(
        "--depth_focus_hi",
        type=float,
        default=1.8,
        help="Depth viz mid-band high edge in metres (far ground/sky above is muted).",
    )
    parser.add_argument(
        "--depth_range_m",
        type=float,
        default=2.5,
        help="Full sensor depth range in metres when obs are normalized to [0,1] (env default 2.5).",
    )
    parser.add_argument(
        "--camera_debug_vis",
        action="store_true",
        default=False,
        help="Force scene.camera.debug_vis=True after env create (Student ray overlay).",
    )
    parser.add_argument(
        "--max_num_load_motions",
        type=int,
        default=None,
        help="Override GPU motion subset size (default: record env cfg, currently 128).",
    )
    cli_args.add_rsl_rl_args(parser)
    required_actions = [a for a in parser._actions if a.required]
    for action in required_actions:
        action.required = False
    AppLauncher.add_app_launcher_args(parser)
    for action in required_actions:
        action.required = True
    parser.add_argument(
        "--sonic-only",
        action="store_true",
        help="Record the frozen SONIC base action without the residual; use a Teacher checkpoint",
    )
    args_cli = parser.parse_args(argv)
    args_cli.enable_cameras = True
    _append_local_isaac_asset_root_kit_args(args_cli)
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from rsl_rl.runners import PerceptiveSonicTeacherOnPolicyRunner
    from rsl_rl.runners.perceptive_sonic_student import PerceptiveSonicStudentDistillRunner
    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    import isaaclab_tasks
    from isaaclab.utils.assets import retrieve_file_path
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import get_checkpoint_path
    import unitree_rl_lab.tasks
    from unitree_rl_lab.tasks.perceptive_sonic.mdp.tracking_z import snap_command_root_z_to_terrain
    from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import PECP_SONIC_TERRAIN_CFG
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

    def _is_student_task(task: str) -> bool:
        t = str(task)
        return "Student" in t or "Depth-Student" in t

    def _column_type_names(num_cols: int, terrain_cfg=None) -> list[str]:
        """Match Isaac Lab curriculum column → sub-terrain name assignment."""
        terrain_cfg = PECP_SONIC_TERRAIN_CFG if terrain_cfg is None else terrain_cfg
        mixed_names = getattr(terrain_cfg, "column_type_names", None)
        if callable(mixed_names):
            names = list(mixed_names())
            if len(names) != int(num_cols):
                raise ValueError(f"Mixed terrain names={len(names)} but columns={num_cols}")
            return names
        names = list(terrain_cfg.sub_terrains.keys())
        proportions = np.array(
            [terrain_cfg.sub_terrains[n].proportion for n in names], dtype=np.float64
        )
        proportions /= proportions.sum()
        cdf = np.cumsum(proportions)
        out: list[str] = []
        for index in range(num_cols):
            sub_index = int(np.min(np.where(index / num_cols + 0.001 < cdf)[0]))
            out.append(names[sub_index])
        return out

    def _representative_columns(col_names: list[str]) -> dict[str, int]:
        """Pick the middle column index for each terrain type."""
        buckets: dict[str, list[int]] = defaultdict(list)
        for col, name in enumerate(col_names):
            buckets[name].append(col)
        return {name: cols[len(cols) // 2] for name, cols in buckets.items()}

    def _terrain_type_dirname(terrain_tag: str, ttype: int, col_names: list[str] | None) -> str:
        """Directory name for terrain type (prefer human-readable PECP names)."""
        tag = str(terrain_tag)
        if not re.fullmatch("T\\d+", tag):
            return _sanitize_name(tag, max_len=60)
        if col_names is not None and 0 <= int(ttype) < len(col_names):
            return _sanitize_name(col_names[int(ttype)], max_len=60)
        return f"T{int(ttype)}"

    def _clip_output_dir(
        outcome_root: str,
        motion_key: str,
        level: int,
        terrain_tag: str,
        ttype: int,
        col_names: list[str] | None,
    ) -> str:
        """``{outcome}/{motion}/L{level}/{terrain_type}/`` layout."""
        motion_dir = _sanitize_name(motion_key, max_len=120)
        terrain_dir = _terrain_type_dirname(terrain_tag, ttype, col_names)
        out = os.path.join(outcome_root, motion_dir, f"L{int(level)}", terrain_dir)
        os.makedirs(out, exist_ok=True)
        return out

    def _sanitize_name(text: str, max_len: int = 80) -> str:
        text = re.sub("[^\\w.\\-]+", "_", str(text))
        return text[:max_len].strip("_") or "motion"

    def _assign_motion(cmd, motion_id: int, start_step: int = 0) -> None:
        cmd.motion_ids[:] = int(motion_id)
        cmd.motion_start_time_steps[:] = 0
        cmd.time_steps[:] = int(start_step)
        cmd.motion_num_steps = cmd.motion_lib.get_motion_num_steps(cmd.motion_ids)
        if hasattr(cmd, "future_motion_ids") and hasattr(cmd, "num_future_frames"):
            cmd.future_motion_ids = cmd.motion_ids.repeat_interleave(cmd.num_future_frames)
        if hasattr(cmd, "smpl_future_motion_ids") and hasattr(cmd, "smpl_num_future_frames"):
            cmd.smpl_future_motion_ids = cmd.motion_ids.repeat_interleave(
                cmd.smpl_num_future_frames
            )

    def _map_joints_to_robot(cmd, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        if not getattr(cmd, "has_dof_mismatch", False):
            return (joint_pos, joint_vel)
        full_pos = torch.zeros(
            cmd.num_envs, cmd.robot.num_joints, device=cmd.device, dtype=joint_pos.dtype
        )
        full_vel = torch.zeros_like(full_pos)
        full_pos[:, cmd.body_joint_indices] = joint_pos
        full_vel[:, cmd.body_joint_indices] = joint_vel
        if hasattr(cmd, "extra_joint_indices") and hasattr(cmd, "extra_default_positions"):
            full_pos[:, cmd.extra_joint_indices] = cmd.extra_default_positions
            if hasattr(cmd, "extra_default_velocities"):
                full_vel[:, cmd.extra_joint_indices] = cmd.extra_default_velocities
        return (full_pos, full_vel)

    def _seed_robot_from_motion(env, cmd, *, apply_rsi_rebase: bool = True) -> None:
        """Teleport robot to the current motion frame (then snap Z to terrain).

        When ``apply_rsi_rebase`` is False, write the unrebased motion world pose
        (motion-local + env_origins). Use that before ``_finalize_reset_geometry``,
        which expects the parent resample layout then rebases XY onto the cell origin.
        """
        was_active = bool(getattr(cmd, "_rsi_xy_rebase_active", False))
        if not apply_rsi_rebase and hasattr(cmd, "_rsi_xy_rebase_active"):
            cmd._rsi_xy_rebase_active = False
        try:
            root_pos = cmd.body_pos_w[:, 0]
            root_quat = cmd.body_quat_w[:, 0]
            root_lin_vel = cmd.body_lin_vel_w[:, 0]
            root_ang_vel = cmd.body_ang_vel_w[:, 0]
            joint_pos, joint_vel = _map_joints_to_robot(cmd, cmd.joint_pos, cmd.joint_vel)
            cmd.robot.write_joint_state_to_sim(joint_pos, joint_vel)
            cmd.robot.write_root_state_to_sim(
                torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)
            )
            snap_command_root_z_to_terrain(cmd, torch.arange(cmd.num_envs, device=cmd.device))
            env.scene.write_data_to_sim()
            env.sim.forward()
        finally:
            if not apply_rsi_rebase and hasattr(cmd, "_rsi_xy_rebase_active"):
                cmd._rsi_xy_rebase_active = was_active

    def _resync_rsi_spawn_after_terrain_pin(env, cmd) -> None:
        """After ``_set_terrain_cell`` + ``_assign_motion``, rebase RSI onto pinned origin.

        Record path: ``env.reset()`` finalizes geometry on a warm-reset cell, then we
        move ``env_origins`` and swap the motion id. Without this, the robot keeps the
        previous motion's world XY (stair edge / mesh penetration).
        """
        env_ids = torch.arange(cmd.num_envs, device=cmd.device, dtype=torch.long)
        _seed_robot_from_motion(env, cmd, apply_rsi_rebase=False)
        finalize = getattr(cmd, "_finalize_reset_geometry", None)
        if callable(finalize):
            if hasattr(cmd, "_tcrs_geometry_finalized"):
                cmd._tcrs_geometry_finalized[env_ids] = False
            finalize(env_ids)
        else:
            update = getattr(cmd, "_update_rsi_xy_anchor", None)
            rebase = getattr(cmd, "_rebase_robot_root_xy_to_env_origin", None)
            if callable(update):
                update(env_ids)
            if hasattr(cmd, "_rsi_xy_rebase_active"):
                cmd._rsi_xy_rebase_active = True
            if callable(rebase):
                rebase(env_ids)
            snap_command_root_z_to_terrain(cmd, env_ids)
            env.scene.write_data_to_sim()
            env.sim.forward()
        try:
            from unitree_rl_lab.tasks.perceptive_sonic.mdp.tracking_z import (
                snap_robot_feet_clearance_to_terrain,
            )

            snap_robot_feet_clearance_to_terrain(cmd, env_ids, clearance_offset=0.06)
        except Exception as exc:
            print(f"[record] WARN robot-foot Z resnap failed: {exc}", flush=True)

    def _motion_finished(cmd) -> bool:
        absolute = cmd.motion_start_time_steps + cmd.time_steps
        totals = cmd.motion_lib.get_time_step_total(cmd.motion_ids)
        return bool((absolute >= totals).all().item())

    def _extract_timeouts(infos, dones: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Return (timeouts_bool, found). found=False → caller should fall back."""
        if not isinstance(infos, dict):
            return (torch.zeros_like(dones, dtype=torch.bool), False)
        for key in ("time_outs", "timeouts"):
            if key in infos and torch.is_tensor(infos[key]):
                return (infos[key].bool().view(-1), True)
        for nest in ("observations", "log"):
            sub = infos.get(nest)
            if isinstance(sub, dict):
                for key in ("time_outs", "timeouts"):
                    if key in sub and torch.is_tensor(sub[key]):
                        return (sub[key].bool().view(-1), True)
        return (torch.zeros_like(dones, dtype=torch.bool), False)

    def _classify_stop(
        dones: torch.Tensor | None, infos: dict | None, *, motion_end: bool, reached_max_steps: bool
    ) -> str:
        """Return ``success`` or ``terminated``.

        - Hard non-timeout ``done`` (e.g. ``anchor_ori``) → ``terminated``
        - Motion finished / max_steps / timeout → ``success``
        """
        if dones is not None and bool((dones > 0).any().item()):
            dones_b = dones.view(-1).bool()
            timeouts, found = _extract_timeouts(infos or {}, dones_b)
            if found:
                if bool((dones_b & ~timeouts).any().item()):
                    return "terminated"
                return "success"
            if not motion_end and (not reached_max_steps):
                return "terminated"
            return "success"
        return "success"

    def _materialize_command_buffers(cmd) -> None:
        """Clone metric/counter buffers so env.reset() can inplace-write after inference_mode."""
        metrics = getattr(cmd, "metrics", None)
        if isinstance(metrics, dict):
            for key, val in list(metrics.items()):
                if torch.is_tensor(val):
                    metrics[key] = val.clone()
        counter = getattr(cmd, "command_counter", None)
        if torch.is_tensor(counter):
            cmd.command_counter = counter.clone()

    def _grab_frame(env) -> np.ndarray | None:
        base = env.unwrapped
        try:
            frame = base.render()
        except Exception as exc:
            print(f"[record] render warning: {exc}")
            return None
        if frame is None:
            return None
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[-1] >= 3:
            return frame[..., :3].astype(np.uint8)
        return None

    def _extract_depth_hw(depth: torch.Tensor | np.ndarray) -> np.ndarray:
        """Pick the newest depth frame as ``(H, W)`` float array."""
        if isinstance(depth, torch.Tensor):
            depth = depth.detach().float().cpu().numpy()
        arr = np.asarray(depth, dtype=np.float32)
        while arr.ndim > 2 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim == 4:
            arr = arr[0, -1]
        elif arr.ndim == 3:
            if arr.shape[0] <= 16 and arr.shape[1] >= 8 and (arr.shape[2] >= 8):
                arr = arr[-1] if arr.shape[0] > 1 else arr[0]
            else:
                arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Cannot squeeze depth to HxW from shape {arr.shape}")
        return arr

    def _depth_to_rgb(
        depth_hw: np.ndarray,
        upsample: int = 16,
        *,
        focus_lo_m: float = 0.45,
        focus_hi_m: float = 1.8,
        depth_range_m: float = 2.5,
    ) -> np.ndarray:
        """Mid-range obstacle emphasis depth → RGB.

        Near (self-occlusion) and far (ground/sky at clip) are muted toward a dark
        slate; the focus band is high-contrast so stairs/edges pop.
        """
        d = depth_hw.astype(np.float32)
        finite = np.isfinite(d)
        h, w = d.shape
        if not finite.any():
            vis = np.zeros((h, w, 3), dtype=np.uint8)
            if upsample > 1:
                vis = np.repeat(np.repeat(vis, upsample, axis=0), upsample, axis=1)
            return vis
        vals = d[finite]
        vmax = float(np.percentile(vals, 99))
        if vmax <= 1.5:
            d_m = d * float(depth_range_m)
            focus_lo = float(focus_lo_m)
            focus_hi = float(focus_hi_m)
        else:
            d_m = d
            focus_lo = float(focus_lo_m)
            focus_hi = float(focus_hi_m)
        if focus_hi <= focus_lo + 0.001:
            focus_hi = focus_lo + 1.0
        span = focus_hi - focus_lo
        center = 0.5 * (focus_lo + focus_hi)
        sigma = 0.42 * span
        saliency = np.exp(-0.5 * ((d_m - center) / max(sigma, 0.001)) ** 2)
        weight = 0.18 + 0.82 * saliency
        x = np.clip((d_m - focus_lo) / span, 0.0, 1.0)
        x = np.where(finite, x, 0.0)
        r = np.clip(0.15 + 1.35 * x - 0.55 * (1.0 - x) * x, 0.0, 1.0)
        g = np.clip(0.75 + 0.35 * np.sin(np.pi * x) - 0.55 * x * x, 0.0, 1.0)
        b = np.clip(0.55 * (1.0 - x) + 0.35 * np.sin(np.pi * x), 0.0, 1.0)
        punch = 0.55 + 0.45 * np.sin(np.pi * np.clip(x, 0.0, 1.0))
        rgb = np.stack([r, g, b], axis=-1) * (weight * punch)[..., None]
        slate = np.array([0.08, 0.09, 0.11], dtype=np.float32)
        mix = np.clip(weight[..., None], 0.0, 1.0)
        rgb = slate * (1.0 - mix) + rgb * mix
        vis = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        vis[~finite] = 0
        if upsample > 1:
            vis = np.repeat(np.repeat(vis, upsample, axis=0), upsample, axis=1)
        return vis

    def _grab_depth_frame(
        env,
        infos=None,
        upsample: int = 16,
        *,
        focus_lo_m: float = 0.45,
        focus_hi_m: float = 1.8,
        depth_range_m: float = 2.5,
    ) -> np.ndarray | None:
        """Student depth view: prefer grouped perception obs, else camera sensor."""
        base = env.unwrapped
        depth_raw = None
        groups = None
        if isinstance(infos, dict):
            groups = infos.get("observations")
        if isinstance(groups, dict) and "perception" in groups:
            perc = groups["perception"]
            if isinstance(perc, dict):
                depth_raw = perc.get("depth_image")
                if depth_raw is None and len(perc) == 1:
                    depth_raw = next(iter(perc.values()))
            elif torch.is_tensor(perc) or isinstance(perc, np.ndarray):
                depth_raw = perc
            else:
                try:
                    depth_raw = perc["depth_image"]
                except Exception:
                    depth_raw = None
        if depth_raw is None:
            cam = None
            try:
                cam = base.scene["camera"]
            except Exception:
                cam = None
            if cam is not None:
                data = getattr(cam, "data", None)
                out = getattr(data, "output", None)
                if out is not None:
                    for key in (
                        "distance_to_image_plane_noised",
                        "distance_to_image_plane",
                        "distance_to_camera",
                    ):
                        try:
                            if key in out:
                                depth_raw = out[key]
                                break
                        except Exception:
                            continue
                        try:
                            depth_raw = out[key]
                            if depth_raw is not None:
                                break
                        except Exception:
                            continue
                if depth_raw is None and data is not None:
                    for attr in (
                        "distance_to_image_plane_noised_history",
                        "distance_to_image_plane_history",
                    ):
                        hist = getattr(data, attr, None)
                        if hist is not None:
                            depth_raw = hist
                            break
        if depth_raw is None:
            return None
        try:
            hw = _extract_depth_hw(depth_raw)
            return _depth_to_rgb(
                hw,
                upsample=upsample,
                focus_lo_m=focus_lo_m,
                focus_hi_m=focus_hi_m,
                depth_range_m=depth_range_m,
            )
        except Exception as exc:
            print(f"[record] depth grab warning: {type(exc).__name__}: {exc}")
            return None

    def _set_terrain_cell(base, level: int, ttype: int) -> None:
        terrain = base.scene.terrain
        if getattr(terrain, "terrain_levels", None) is None:
            return
        origins = terrain.terrain_origins
        n_rows, n_cols = (int(origins.shape[0]), int(origins.shape[1]))
        level = int(np.clip(level, 0, max(0, n_rows - 1)))
        ttype = int(np.clip(ttype, 0, max(0, n_cols - 1)))
        terrain.terrain_levels[:] = level
        terrain.terrain_types[:] = ttype
        terrain.env_origins[:] = origins[terrain.terrain_levels, terrain.terrain_types]
        base.scene.env_origins[:] = terrain.env_origins

    def main():
        student_mode = _is_student_task(args_cli.task)
        record_depth = bool(args_cli.record_depth) or (
            student_mode and (not args_cli.no_record_depth)
        )
        env_cfg = parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=args_cli.num_envs,
            use_fabric=not args_cli.disable_fabric,
            entry_point_key="record_env_cfg_entry_point",
        )
        from unitree_rl_lab.tasks.perceptive_sonic.eval.run_eval import (
            disable_reference_contact_sidecar_for_eval,
        )

        disable_reference_contact_sidecar_for_eval(env_cfg)
        if args_cli.max_num_load_motions is not None:
            env_cfg.commands.motion.max_num_load_motions = int(args_cli.max_num_load_motions)
        if args_cli.disable_anchor_xy_drift_termination:
            env_cfg.terminations.anchor_pos_xy_persistent_drift = None
            print("[record] anchor_pos_xy_persistent_drift termination disabled")
        if args_cli.disable_long_strip_motion_sampling:
            env_cfg.commands.motion.long_strip_motion_sampling = {"enabled": False}
            print("[record] long-strip motion subset sampling disabled")
        if student_mode:
            env_cfg.enable_depth_camera = True
        if args_cli.camera_debug_vis and getattr(env_cfg.scene, "camera", None) is not None:
            env_cfg.scene.camera.debug_vis = True
        agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
        if args_cli.teacher_run_dir is not None:
            agent_cfg.teacher_run_dir = str(args_cli.teacher_run_dir)
        if args_cli.teacher_checkpoint is not None:
            agent_cfg.teacher_checkpoint = str(args_cli.teacher_checkpoint)
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        if args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(
                log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
            )
        run_dir = os.path.dirname(resume_path)
        agent_yaml = os.path.join(run_dir, "params", "agent.yaml")
        if os.path.isfile(agent_yaml) and (not student_mode):
            from unitree_rl_lab.tasks.perceptive_sonic.agents.teacher_checkpoint import (
                overlay_algorithm_cfg_from_run,
                overlay_policy_cfg_from_run,
            )

            applied_pol = overlay_policy_cfg_from_run(agent_cfg, run_dir, role="Teacher")
            applied_alg = overlay_algorithm_cfg_from_run(agent_cfg, run_dir, role="Teacher")
            print(
                f"[record] Overlaid Teacher agent.yaml ({len(applied_pol)} policy / {len(applied_alg)} algorithm fields)"
            )
        if str(os.environ.get("PERCEPTIVE_SONIC_MOTION_ENCODER", "")).strip().lower() == "smpl":
            agent_cfg.policy.motion_ref_names = [
                "smpl_joints_multi_future_local_nonflat",
                "smpl_root_ori_b_multi_future",
                "joint_pos_multi_future_wrist_for_smpl",
            ]
            smcfg = getattr(agent_cfg.policy, "sonic_module_cfg", None)
            if isinstance(smcfg, dict):
                smcfg = dict(smcfg)
                smcfg["encoder_sample_probs"] = {"smpl": 1.0, "g1": 0.0}
                agent_cfg.policy.sonic_module_cfg = smcfg
            print("[record] ACCAD/SMPL: motion_ref_names + encoder_sample_probs → smpl")
        if args_cli.video_subdir:
            video_subdir = args_cli.video_subdir
        elif student_mode:
            video_subdir = "videos/student_tok5" if "Tok5" in args_cli.task else "videos/student"
        elif "Gate1" in args_cli.task:
            video_subdir = "videos/gate1_stairs"
        elif args_cli.terrain_names:
            video_subdir = "videos/pecp_named_grid"
        else:
            video_subdir = "videos/pecp_random"
        video_dir = os.path.join(run_dir, video_subdir)
        success_dir = os.path.join(video_dir, "success")
        terminated_dir = os.path.join(video_dir, "terminated")
        failures_only = bool(args_cli.failures_only)
        if not failures_only:
            os.makedirs(success_dir, exist_ok=True)
        os.makedirs(terminated_dir, exist_ok=True)
        print(f"[record] checkpoint={resume_path}")
        print(
            f"[record] mode={('Student' if student_mode else 'Teacher')} record_depth={record_depth}"
        )
        if failures_only:
            print(
                f"[record] videos → {video_dir}/terminated/{{motion}}/L{{level}}/{{terrain_type}}/ (failures_only)"
            )
        else:
            print(
                f"[record] videos → {video_dir}/{{success,terminated}}/{{motion}}/L{{level}}/{{terrain_type}}/"
            )
        rng = np.random.default_rng(int(args_cli.seed))
        random_terrain = (
            args_cli.terrain_level_min is not None and args_cli.terrain_level_max is not None
        )
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        base = env.unwrapped
        if args_cli.camera_debug_vis:
            cam = getattr(base.scene, "camera", None)
            if cam is None:
                try:
                    cam = base.scene["camera"]
                except Exception:
                    cam = None
            if cam is not None and hasattr(cam, "cfg"):
                cam.cfg.debug_vis = True
                if hasattr(cam, "set_debug_vis"):
                    cam.set_debug_vis(True)
                print("[record] camera.debug_vis=True")
        if student_mode:
            runner = PerceptiveSonicStudentDistillRunner(
                env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
            )
            runner.load(resume_path, load_optimizer=False)
            runner.eval_mode()
            policy = runner.get_inference_policy(device=base.device)
            split_obs = OnPolicyRunner._split_observation_groups
            prepare_obs = runner._prepare_rollout_obs
            get_obs = PerceptiveSonicStudentDistillRunner._get_observations
        else:
            runner = PerceptiveSonicTeacherOnPolicyRunner(
                env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
            )
            runner.load(resume_path)
            runner.eval_mode()
            policy = runner.get_inference_policy(device=base.device)
            split_obs = PerceptiveSonicTeacherOnPolicyRunner._split_observation_groups
            prepare_obs = runner._prepare_rollout_obs
            get_obs = PerceptiveSonicTeacherOnPolicyRunner._get_observations
        cmd = base.command_manager.get_term("motion")
        cmd.set_is_evaluating(True)
        env.reset()
        keys = list(getattr(cmd.motion_lib, "curr_motion_keys", []))
        n_unique = int(getattr(cmd.motion_lib, "_num_unique_motions", len(keys)))
        n_loaded = int(getattr(cmd.motion_lib, "_num_motions", len(keys)))
        if not keys:
            raise RuntimeError("No motions loaded. Set PERCEPTIVE_SONIC_MOTION_LIBS.")
        print(f"[record] motion_lib loaded={n_loaded} / catalog={n_unique} (keys={len(keys)})")
        if n_loaded < n_unique:
            print(
                "[record] WARN: fewer clips loaded than catalog. Raise commands.motion.max_num_load_motions on the record env cfg."
            )
        terrain = base.scene.terrain
        n_rows = n_cols = 1
        if getattr(terrain, "terrain_origins", None) is not None:
            n_rows = int(terrain.terrain_origins.shape[0])
            n_cols = int(terrain.terrain_origins.shape[1])
        print(f"[record] terrain grid rows={n_rows} cols={n_cols}")
        col_names: list[str] | None = None
        if n_cols == int(getattr(PECP_SONIC_TERRAIN_CFG, "num_cols", -1)):
            col_names = _column_type_names(n_cols, env_cfg.scene.terrain.terrain_generator)
        if args_cli.motion_keys:
            wanted_keys = [x.strip() for x in args_cli.motion_keys.split(",") if x.strip()]
            catalog = list(getattr(cmd.motion_lib, "_motion_data_keys", []))
            catalog_list = [str(k) for k in catalog]
            cat_index = {k: i for i, k in enumerate(catalog_list)}
            sample_idxes = []
            resolved = []
            for wk in wanted_keys:
                if wk in cat_index:
                    sample_idxes.append(cat_index[wk])
                    resolved.append(wk)
                    continue
                matches = [i for i, k in enumerate(catalog_list) if k.endswith(wk) or wk in k]
                if not matches:
                    raise ValueError(f"motion key not in catalog: {wk!r}")
                if len(matches) > 1:
                    exact = [i for i in matches if catalog_list[i].split("/")[-1] == wk]
                    if len(exact) == 1:
                        matches = exact
                    else:
                        raise ValueError(
                            f"ambiguous motion key {wk!r}: {[catalog_list[i] for i in matches[:5]]}"
                        )
                sample_idxes.append(matches[0])
                resolved.append(catalog_list[matches[0]])
            idx_t = torch.tensor(sample_idxes, dtype=torch.long, device=cmd.motion_lib._device)
            print(f"[record] forcing load of {len(resolved)} motion_keys:")
            for i, k in enumerate(resolved):
                print(f"  [{i}] catalog={sample_idxes[i]} {k}")
            cmd.motion_lib.load_motions(
                random_sample=False,
                num_motions_to_load=len(sample_idxes),
                _override_sample_idxes=idx_t,
            )
            keys = list(getattr(cmd.motion_lib, "curr_motion_keys", []))
            n_loaded = int(getattr(cmd.motion_lib, "_num_motions", len(keys)))
            print(f"[record] reloaded motion_lib loaded={n_loaded} keys={keys}")
            motion_ids = list(range(len(resolved)))
            for i, (want, got) in enumerate(zip(resolved, keys)):
                if str(got) != str(want) and (not str(got).endswith(str(want))):
                    print(f"[record] WARN key order mismatch i={i} want={want!r} got={got!r}")
        elif args_cli.motion_ids:
            motion_ids = [int(x) for x in args_cli.motion_ids.split(",") if x.strip() != ""]
        elif args_cli.num_videos is not None:
            k = min(int(args_cli.num_videos), len(keys))
            motion_ids = rng.choice(len(keys), size=k, replace=False).tolist()
        else:
            motion_ids = list(range(len(keys)))
        named_terrains: list[tuple[str, int]] | None = None
        if args_cli.terrain_names:
            wanted = [x.strip() for x in args_cli.terrain_names.split(",") if x.strip()]
            col_names = _column_type_names(n_cols, env_cfg.scene.terrain.terrain_generator)
            name_to_col = _representative_columns(col_names)
            missing = [n for n in wanted if n not in name_to_col]
            if missing:
                raise ValueError(
                    f"Unknown terrain_names={missing}. Available: {sorted(name_to_col)}"
                )
            named_terrains = [(n, int(name_to_col[n])) for n in wanted]
            print(f"[record] terrain name→col: {dict(named_terrains)}")
        if named_terrains is not None and random_terrain:
            raise ValueError("Use either --terrain_names or --terrain_level_min/max, not both.")
        clips: list[tuple[int, int, int, str]] = []
        if named_terrains is not None:
            if args_cli.fixed_terrain_levels:
                levels = [
                    int(x) for x in args_cli.fixed_terrain_levels.split(",") if x.strip() != ""
                ]
                if not levels:
                    raise ValueError("--fixed_terrain_levels is empty")
            else:
                levels = [int(args_cli.fixed_terrain_level)]
            for mid in motion_ids:
                for level in levels:
                    for tname, ttype in named_terrains:
                        clips.append((mid, int(level), ttype, tname))
            print(
                f"[record] {len(motion_ids)} motions × {len(levels)} levels × {len(named_terrains)} terrains = {len(clips)} clips | levels={levels} seed={args_cli.seed}"
            )
        elif random_terrain:
            lo = max(0, int(args_cli.terrain_level_min))
            hi = min(n_rows - 1, int(args_cli.terrain_level_max))
            if lo > hi:
                raise ValueError(f"Invalid terrain level range [{lo}, {hi}] with n_rows={n_rows}")
            for mid in motion_ids:
                level = int(rng.integers(lo, hi + 1))
                ttype = int(rng.integers(0, n_cols))
                tag = col_names[ttype] if col_names is not None else f"T{ttype}"
                clips.append((mid, level, ttype, tag))
            print(
                f"[record] {len(clips)} clips | random terrain level∈[{lo},{hi}] type∈[0,{n_cols - 1}] seed={args_cli.seed}"
            )
        else:
            level = int(args_cli.fixed_terrain_level)
            ttype = int(args_cli.fixed_terrain_type)
            tag = col_names[ttype] if col_names is not None else f"T{ttype}"
            for mid in motion_ids:
                clips.append((mid, level, ttype, tag))
            print(f"[record] {len(clips)} clips | fixed terrain level={level} type={ttype}({tag})")
        fps = float(args_cli.fps)
        n_success = 0
        n_terminated = 0
        for i, (mid, level, ttype, terrain_tag) in enumerate(clips):
            if mid < 0 or mid >= len(keys):
                print(f"[record] skip invalid motion_id={mid}")
                continue
            key = keys[mid]
            safe = _sanitize_name(key)
            tag = _sanitize_name(terrain_tag, max_len=40)
            clip_name = f"{i:02d}_m{mid:04d}_L{level}_{tag}_T{ttype}_{safe}.mp4"
            for term in base.command_manager._terms.values():
                _materialize_command_buffers(term)
            with torch.inference_mode(False):
                env.reset()
            _set_terrain_cell(base, level, ttype)
            requested_ids = torch.full_like(cmd.motion_ids, int(mid))
            source_total_steps = int(cmd.motion_lib.get_time_step_total(requested_ids)[0].item())
            start_step = int(args_cli.start_step)
            if start_step < 0 or start_step >= source_total_steps:
                raise ValueError(
                    f"--start_step={start_step} is outside motion {key!r} with {source_total_steps} source steps"
                )
            _assign_motion(cmd, mid, start_step=start_step)
            _resync_rsi_spawn_after_terrain_pin(base, cmd)
            robot = cmd.robot.data.root_pos_w[0].detach().cpu().numpy()
            origin = base.scene.env_origins[0].detach().cpu().numpy()
            xy_err = float(np.linalg.norm(robot[:2] - origin[:2]))
            foot_note = ""
            try:
                ids = [
                    int(i)
                    for i in cmd.robot.find_bodies(
                        ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
                    )[0]
                ]
                foot_z = float(cmd.robot.data.body_pos_w[0, ids, 2].amin().item())
                mesh_z = float(origin[2])
                hq = getattr(cmd, "_spawn_height_query", None)
                if hq is not None:
                    mz = hq.sample_heights(cmd.robot.data.body_pos_w[0:1, ids[0], :2])
                    if torch.is_tensor(mz) and bool(torch.isfinite(mz[0])):
                        mesh_z = float(mz[0].item())
                foot_note = f" lowest_foot_z={foot_z:.3f} mesh_z={mesh_z:.3f} foot_clear={foot_z - mesh_z:.3f}"
            except Exception:
                pass
            print(
                f"[record] RSI spawn check: origin_xy={origin[:2]} robot_xy={robot[:2]} |Δxy|={xy_err:.4f}m robot_z={robot[2]:.3f}{foot_note}",
                flush=True,
            )
            if xy_err > 0.25:
                print(
                    f"[record] WARN spawn XY far from env_origin (|Δxy|={xy_err:.3f}m)", flush=True
                )
            if "foot_clear=" in foot_note:
                try:
                    clear = float(foot_note.rsplit("foot_clear=", 1)[1])
                    if clear < 0.02:
                        print(f"[record] WARN low foot clearance (clear={clear:.3f}m)", flush=True)
                except Exception:
                    pass
            n_frames = int(cmd.motion_num_steps[0].item()) - start_step
            max_steps = int(args_cli.max_steps) if args_cli.max_steps is not None else n_frames
            max_steps = max(1, min(max_steps, n_frames))
            print(
                f"[record] [{i + 1}/{len(clips)}] mid={mid} L={level} T={ttype}({terrain_tag}) {key!r} frames={n_frames} record_steps={max_steps}"
            )
            obs, extras = get_obs(env)
            obs, extras = split_obs(obs, extras)
            obs = prepare_obs(obs, extras)
            frames: list[np.ndarray] = []
            depth_frames: list[np.ndarray] = []
            for _ in range(3):
                _grab_frame(env)
                if record_depth:
                    d = _grab_depth_frame(
                        env,
                        extras,
                        upsample=int(args_cli.depth_upsample),
                        focus_lo_m=float(args_cli.depth_focus_lo),
                        focus_hi_m=float(args_cli.depth_focus_hi),
                        depth_range_m=float(args_cli.depth_range_m),
                    )
                    if d is not None:
                        pass
            last_dones = None
            last_infos: dict | None = None
            stop_step = 0
            motion_end = False
            with torch.no_grad():
                for step in range(max_steps):
                    actions = policy(obs)
                    if args_cli.sonic_only:
                        if student_mode:
                            raise ValueError("--sonic-only requires a Teacher carrier checkpoint")
                        actions = runner.alg.policy.actor_module.get_last_forward_output()[
                            "a_sonic"
                        ]
                    next_obs, _, dones, infos = env.step(actions)
                    next_obs, infos = split_obs(next_obs, infos)
                    obs = prepare_obs(next_obs.to(base.device), infos)
                    frame = _grab_frame(env)
                    if frame is not None and frame.size > 0:
                        frames.append(frame)
                    if record_depth:
                        dframe = _grab_depth_frame(
                            env,
                            infos if isinstance(infos, dict) else None,
                            upsample=int(args_cli.depth_upsample),
                            focus_lo_m=float(args_cli.depth_focus_lo),
                            focus_hi_m=float(args_cli.depth_focus_hi),
                            depth_range_m=float(args_cli.depth_range_m),
                        )
                        if dframe is not None and dframe.size > 0:
                            depth_frames.append(dframe)
                    stop_step = step + 1
                    last_dones = dones
                    last_infos = infos if isinstance(infos, dict) else None
                    motion_end = _motion_finished(cmd)
                    if bool((dones > 0).any().item()) or motion_end:
                        break
            if not frames:
                print(f"[record] [{mid}] no frames captured; skip write")
                continue
            reached_max = stop_step >= max_steps and (not motion_end)
            outcome = _classify_stop(
                last_dones, last_infos, motion_end=motion_end, reached_max_steps=reached_max
            )
            if outcome == "success":
                n_success += 1
                if failures_only:
                    print(
                        f"[record] [{mid}] skip success stop={stop_step}/{max_steps} L={level} {terrain_tag} ({len(frames)} frames)"
                    )
                    continue
            else:
                n_terminated += 1
            outcome_root = success_dir if outcome == "success" else terminated_dir
            out_dir = _clip_output_dir(outcome_root, key, level, terrain_tag, ttype, col_names)
            out_path = os.path.join(out_dir, clip_name)
            imageio.mimsave(out_path, frames, fps=fps)
            print(
                f"[record] [{mid}] {outcome} stop={stop_step}/{max_steps} wrote {len(frames)} frames -> {out_path}"
            )
            if record_depth:
                if depth_frames:
                    depth_name = clip_name.replace(".mp4", "_depth.mp4")
                    depth_path = os.path.join(out_dir, depth_name)
                    imageio.mimsave(depth_path, depth_frames, fps=fps)
                    print(
                        f"[record] [{mid}] depth wrote {len(depth_frames)} frames -> {depth_path}"
                    )
                else:
                    print(f"[record] [{mid}] WARN: --record_depth set but no depth frames captured")
        env.close()
        print(
            f"[record] done. success={n_success} terminated={n_terminated} failures_only={failures_only} -> {video_dir}/"
        )

    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.close()


def locomotion(argv=None):
    import argparse
    import json
    import os
    import shutil
    from copy import deepcopy
    from pathlib import Path
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--terrain", type=str, required=True)
    parser.add_argument("--terrain-level", type=int, default=5)
    parser.add_argument("--forward-speed-min", type=float, default=0.25)
    parser.add_argument("--forward-speed-max", type=float, default=0.75)
    parser.add_argument("--spawn-yaw", type=float, default=0.0)
    parser.add_argument("--focus-env", type=int, default=0)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--video", action="store_true")
    required_actions = [a for a in parser._actions if a.required]
    for action in required_actions:
        action.required = False
    AppLauncher.add_app_launcher_args(parser)
    for action in required_actions:
        action.required = True
    args = parser.parse_args(argv)
    if args.video:
        args.enable_cameras = True
    asset_root = Path(
        os.environ.get(
            "UNITREE_ISAAC_ASSET_ROOT",
            "/opt/ci/ws0001/ws_build_0001/isaac_assets_local/Assets/Isaac/5.1",
        )
    )
    if asset_root.is_dir():
        args.kit_args = " ".join(
            [args.kit_args or ""]
            + [
                f"--/persistent/isaac/asset_root/{key}={asset_root}"
                for key in ("default", "cloud", "nvidia")
            ]
        ).strip()
    app = AppLauncher(args).app
    import gymnasium as gym
    import torch
    import yaml
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs import mdp as isaac_mdp
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
    from isaaclab.sensors import RayCasterCfg, patterns
    from isaaclab.terrains import TerrainGeneratorCfg
    from isaaclab.utils import configclass
    import unitree_rl_lab.tasks
    from rsl_rl.modules.actor_critic import ActorCritic
    from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
    from rsl_rl.modules.perceptive_sonic_teacher.utils import reshape_proprio_sequence
    from unitree_rl_lab.tasks.locomotion.env_cfg.sonic_compatible_velocity_env_cfg import (
        SonicCompatibleObservationsCfg,
        SonicCompatibleVelocityPlayEnvCfg,
    )
    from unitree_rl_lab.tasks.locomotion.sonic_compat import physical_target_to_sonic_action
    from unitree_rl_lab.tasks.perceptive_sonic.mdp.terrain_height_query import (
        make_height_query_for_env,
    )
    from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import (
        PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG,
    )

    TERRAINS = (
        "flat",
        "pyramid_stairs",
        "inverse_pyramid_stairs",
        "random_pyramid_stairs",
        "random_inverse_pyramid_stairs",
        "discrete_obstacles",
        "random_grid",
        "rough",
        "rough_pyramid_slope",
        "long_stair_course",
        "long_slope_course",
    )

    @configclass
    class TerrainScanObservationsCfg(ObservationGroupCfg):
        height_scan = ObservationTermCfg(
            func=isaac_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.history_length = 1
            self.flatten_history_dim = False
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class BlindResidualObservationsCfg(SonicCompatibleObservationsCfg):
        teacher_perception: TerrainScanObservationsCfg = TerrainScanObservationsCfg()

    def load_snapshots(blind: Path, residual: Path) -> dict:

        def snapshot(path: Path, name: str):
            with (path.parent / "params" / name).open() as handle:
                return yaml.load(handle, Loader=yaml.UnsafeLoader)

        blind_env, residual_env = (snapshot(blind, "env.yaml"), snapshot(residual, "env.yaml"))
        blind_agent, residual_agent = (
            snapshot(blind, "agent.yaml"),
            snapshot(residual, "agent.yaml"),
        )
        for label, lhs, rhs in (
            (
                "robot asset, PD and effort limits",
                blind_env["scene"]["robot"],
                residual_env["scene"]["robot"],
            ),
            (
                "joint action transform",
                blind_env["actions"]["JointPositionAction"],
                residual_env["actions"]["JointPositionAction"],
            ),
            ("control decimation", blind_env["decimation"], residual_env["decimation"]),
            ("physics step", blind_env["sim"]["dt"], residual_env["sim"]["dt"]),
            ("runner action clip", blind_agent["clip_actions"], residual_agent["clip_actions"]),
        ):
            if lhs != rhs:
                raise RuntimeError(f"Blind and residual training differ in {label}")
        if (
            blind_agent["clip_actions"] is not None
            or blind_env["actions"]["JointPositionAction"]["clip"] is not None
        ):
            raise RuntimeError("Action clipping would change the base-policy interchange contract")
        policy = residual_agent["policy"]
        if policy["trunk_input"] != "ctx_a_proprio" or policy["cross_attn_query"] not in ("foot_xy_dual", "proprio_only"):
            raise RuntimeError("Checkpoint is not a reference-free residual")
        print(
            "[contract] same 29-joint robot, PD, scale/offset, no clip, and 50 Hz control",
            flush=True,
        )
        return policy

    def make_blind_policy(path: Path, device: torch.device) -> ActorCritic:
        weights = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        model = ActorCritic(
            960,
            int(weights["critic.0.weight"].shape[1]),
            29,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        )
        model.load_state_dict(weights, strict=True)
        if tuple(model.actor[0].weight.shape) != (512, 960):
            raise RuntimeError(
                "Blind policy input differs from the trained 960-dimensional observation"
            )
        return model.to(device).eval()

    def make_residual(path: Path, policy: dict, device: torch.device):
        from locomotion_residual import load_residual as load_external_residual
        encoder, adaptor, latent_dim, scale = load_external_residual(path, policy, device)
        return encoder, adaptor, scale, latent_dim

    def terrain_safe_lift(
        base: ManagerBasedRLEnv, ids: torch.Tensor, clearance_m: float = 0.06
    ) -> None:
        robot = base.scene["robot"]
        foot_ids = robot.find_bodies(
            ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )[0]
        foot = robot.data.body_pos_w[ids][:, foot_ids]
        ground = (
            make_height_query_for_env(base)
            .sample_heights(foot[..., :2].reshape(-1, 2))
            .reshape(len(ids), len(foot_ids))
        )
        if not torch.isfinite(ground).all():
            raise RuntimeError("Missing terrain height under a reset foot")
        lift = (float(clearance_m) - (foot[..., 2] - ground)).clamp_min(0).amax(dim=1)
        root = robot.data.root_state_w[ids].clone()
        root[:, 2] += lift
        robot.write_root_state_to_sim(root, env_ids=ids)
        base.scene.write_data_to_sim()
        base.sim.forward()

    def root_height_below_terrain(base: ManagerBasedRLEnv, minimum_height: float) -> torch.Tensor:
        root = base.scene["robot"].data.root_pos_w
        query = getattr(base, "_blind_root_height_query", None)
        if query is None:
            query = make_height_query_for_env(base)
            base._blind_root_height_query = query
        ground = query.sample_heights(root[:, :2])
        return ~torch.isfinite(ground) | (root[:, 2] - ground < float(minimum_height))

    def main() -> None:
        blind_ckpt = args.blind_checkpoint.expanduser().resolve()
        residual_ckpt = args.residual_checkpoint.expanduser().resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.num_envs != 1 or args.terrain not in TERRAINS:
            raise ValueError("Select one v8n8 evaluation terrain and exactly one environment")
        if not 0 <= args.terrain_level < 12:
            raise ValueError("terrain-level must be a row index in [0, 11]")
        if not 0.0 < args.forward_speed_min <= args.forward_speed_max <= 1.0:
            raise ValueError(
                "Forward speed must be positive and within the trained [-0.5, 1.0] range"
            )
        policy_cfg = load_snapshots(blind_ckpt, residual_ckpt)
        cfg = SonicCompatibleVelocityPlayEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.seed = 42
        cfg.sim.device = args.device or "cuda:0"
        cfg.scene.robot.spawn.usd_dir = str((args.output.parent / ".robot_usd" / args.output.stem).resolve())
        native_obs = cfg.observations
        cfg.observations = BlindResidualObservationsCfg()
        cfg.observations.policy = native_obs.policy
        cfg.observations.critic = native_obs.critic
        cfg.observations.foot_query = native_obs.foot_query
        cfg.observations.policy.enable_corruption = False
        from locomotion_residual import configure_matched_depth
        configure_matched_depth(cfg)
        cfg.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.25, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.5, 1.5]),
            mesh_prim_paths=["/World/ground"],
            debug_vis=False,
        )
        eval_pack = PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG
        square = eval_pack.normal_sub_terrains
        strip = eval_pack.strip_sub_terrains
        bank = square if args.terrain in square else strip
        size = tuple(eval_pack.normal_size if bank is square else eval_pack.strip_size)
        selected = {args.terrain: deepcopy(bank[args.terrain])}
        selected[args.terrain].proportion = 1.0
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=42,
            size=size,
            border_width=20.0,
            num_rows=12,
            num_cols=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            difficulty_range=(0.0, 1.0),
            curriculum=True,
            use_cache=False,
            sub_terrains=selected,
        )
        cfg.scene.terrain.max_init_terrain_level = args.terrain_level
        cfg.curriculum.terrain_levels = None
        cfg.terminations.base_height.func = root_height_below_terrain
        cfg.commands.base_velocity.ranges = cfg.commands.base_velocity.limit_ranges
        cfg.commands.base_velocity.ranges.lin_vel_x = (
            args.forward_speed_min,
            args.forward_speed_max,
        )
        cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.debug_vis = True
        cfg.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "yaw": (args.spawn_yaw, args.spawn_yaw),
        }
        for name in (
            "physics_material",
            "add_joint_default_pos",
            "base_com",
            "randomize_rigid_body_mass",
            "push_robot",
        ):
            if hasattr(cfg.events, name):
                setattr(cfg.events, name, None)
        if args.focus_env >= 0:
            if args.focus_env >= args.num_envs:
                raise ValueError("focus-env is out of range")
            cfg.viewer.origin_type = "asset_root"
            cfg.viewer.env_index = args.focus_env
            cfg.viewer.asset_name = "robot"
            cfg.viewer.eye = (3.6, 4.2, 2.6)
            cfg.viewer.lookat = (0.0, 0.0, 0.8)
        else:
            cfg.viewer.origin_type = "world"
            cfg.viewer.eye = (37.0, 48.0, 44.0)
            cfg.viewer.lookat = (0.0, 0.0, 0.0)
        gym.register(
            id="BlindBaseNoHRefResidualEval-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )
        env = gym.make(
            "BlindBaseNoHRefResidualEval-v0",
            cfg=cfg,
            render_mode="rgb_array" if args.video else None,
        )
        render_folder = args.output.parent / f".render_{args.output.stem}_{os.getpid()}"
        if args.video:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=str(render_folder),
                step_trigger=lambda step: step == 0,
                video_length=args.steps,
                disable_logger=True,
            )
        base = env.unwrapped
        if base.command_manager.active_terms != ["base_velocity"]:
            raise RuntimeError(
                f"Blind evaluation unexpectedly has motion commands: {base.command_manager.active_terms}"
            )
        ground = base.scene.terrain
        levels = torch.full(
            (args.num_envs,), args.terrain_level, device=base.device, dtype=torch.long
        )
        types = torch.zeros(args.num_envs, device=base.device, dtype=torch.long)
        ground.terrain_levels[:] = levels
        ground.terrain_types[:] = types
        ground.env_origins[:] = ground.terrain_origins[levels, types]
        base.scene.env_origins[:] = ground.env_origins
        if base.cfg.curriculum.terrain_levels is not None:
            raise RuntimeError("Terrain level updates must be disabled")
        original_reset = base._reset_idx

        def reset_with_mesh_clearance(env_ids):
            original_reset(env_ids)
            ids = (
                torch.arange(args.num_envs, device=base.device)[env_ids]
                if isinstance(env_ids, slice)
                else torch.as_tensor(env_ids, device=base.device, dtype=torch.long)
            )
            base.scene.write_data_to_sim()
            base.sim.forward()
            terrain_safe_lift(base, ids)

        base._reset_idx = reset_with_mesh_clearance
        action_term = base.action_manager.get_term("JointPositionAction")
        robot = base.scene["robot"]
        if (
            tuple(action_term._joint_names) != G1_29DOF_JOINT_ORDER
            or tuple(robot.data.joint_names) != G1_29DOF_JOINT_ORDER
        ):
            raise RuntimeError("Action joint order differs from the trained residual")
        if action_term.cfg.clip is not None or abs(float(base.step_dt) - 0.02) > 1e-09:
            raise RuntimeError("Action clip or control period differs from training")
        blind = make_blind_policy(blind_ckpt, base.device)
        encoder, adaptor, residual_scale, latent_dim = make_residual(
            residual_ckpt, policy_cfg, base.device
        )
        observations, _ = env.reset()
        if set(observations) != {"policy", "critic", "foot_query", "teacher_perception", "student_depth"}:
            print(f"[contract] observation groups={sorted(observations)}", flush=True)
        foot_ids = robot.find_bodies(
            ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )[0]
        foot = robot.data.body_pos_w[:, foot_ids]
        foot_ground = (
            make_height_query_for_env(base)
            .sample_heights(foot[..., :2].reshape(-1, 2))
            .reshape(args.num_envs, len(foot_ids))
        )
        clearance = foot[..., 2] - foot_ground
        if not torch.isfinite(clearance).all() or clearance.min().item() < 0.05:
            raise RuntimeError("Native locomotion reset placed a foot inside terrain")
        print(
            f"[spawn] native blind reset, ankle clearance min={clearance.min().item():.4f} m",
            flush=True,
        )
        reset_counts = torch.zeros(args.num_envs, dtype=torch.long, device=base.device)
        causes = {name: 0 for name in base.termination_manager.active_terms}
        max_inverse_error = 0.0
        observed_vx_min = float("inf")
        observed_vx_max = float("-inf")
        base_norm = residual_norm = 0.0
        first_step_max_force = 0.0
        try:
            for step in range(args.steps):
                policy_obs = observations["policy"]
                height = observations["teacher_perception"]
                foot_query = observations["foot_query"]
                if (
                    policy_obs.shape != (args.num_envs, 960)
                    or height.shape != (args.num_envs, 1, 256)
                    or foot_query.shape != (args.num_envs, 10, 7)
                ):
                    raise RuntimeError(
                        f"Observation shape mismatch: {policy_obs.shape}, {height.shape}, {foot_query.shape}"
                    )
                proprio_flat = torch.cat(
                    (
                        policy_obs[:, :30],
                        policy_obs[:, 90:380],
                        policy_obs[:, 380:670],
                        policy_obs[:, 670:960],
                        policy_obs[:, 30:60],
                    ),
                    dim=-1,
                )
                proprio_seq = reshape_proprio_sequence(
                    proprio_flat, sequence_length=10, proprio_dim=93, term_dims=(3, 29, 29, 29, 3)
                )
                with torch.no_grad():
                    command_vx = base.command_manager.get_command("base_velocity")[:, 0]
                    observed_vx_min = min(observed_vx_min, float(command_vx.min().item()))
                    observed_vx_max = max(observed_vx_max, float(command_vx.max().item()))
                    if observed_vx_min <= 0.0:
                        raise RuntimeError(
                            "The blind locomotion command must remain strictly forward"
                        )
                    blind_action = blind.act_inference(policy_obs)
                    physical = blind_action * action_term._scale + action_term._offset
                    canonical = physical_target_to_sonic_action(
                        physical, action_term._joint_names, action_term._offset, action_term._scale
                    )
                    max_inverse_error = max(
                        max_inverse_error, float((canonical - blind_action).abs().max().item())
                    )
                    if max_inverse_error > 1e-05:
                        raise RuntimeError("Blind and residual action coordinates disagree")
                    if args.base_only:
                        delta = torch.zeros_like(canonical)
                    else:
                        terrain_tokens = encoder(observations[encoder.external_perception_group])
                        delta = adaptor(
                            canonical,
                            canonical.new_zeros(args.num_envs, 1, latent_dim),
                            terrain_tokens,
                            proprio_seq,
                            foot_xy_scanner=foot_query,
                        )
                    actions = canonical + residual_scale * delta
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Policy action is non-finite")
                    base_norm += float(canonical.norm(dim=-1).mean().item())
                    residual_norm += float(delta.norm(dim=-1).mean().item())
                    if args.video and args.focus_env >= 0:
                        base.viewport_camera_controller.update_view_to_asset_root("robot")
                    observations, _, terminated, truncated, _ = env.step(actions)
                    if step == 0:
                        force = base.scene["contact_forces"].data.net_forces_w
                        first_step_max_force = float(
                            torch.linalg.vector_norm(force, dim=-1).amax().item()
                        )
                    done = (terminated | truncated).bool().reshape(-1)
                    reset_counts += done.long()
                    if bool(done.any()):
                        terms = base.termination_manager._last_episode_dones[done]
                        for i, name in enumerate(causes):
                            causes[name] += int(terms[:, i].sum().item())
                    alive = ~done
                    if bool(alive.any()):
                        observed = observations["policy"][alive, 670:960].reshape(-1, 10, 29)[:, -1]
                        torch.testing.assert_close(observed, actions[alive], atol=1e-05, rtol=1e-05)
                if step == 0 or (step + 1) % 100 == 0:
                    print(
                        f"[swap] step={step + 1}/{args.steps} resets={int(reset_counts.sum())} base_norm={base_norm / (step + 1):.3f} residual_norm={residual_norm / (step + 1):.3f}",
                        flush=True,
                    )
        except BaseException:
            import traceback

            traceback.print_exc()
            raise
        finally:
            import sys

            sys.stdout.flush()
            sys.stderr.flush()
            env.close()
        report = {
            "blind_checkpoint": str(blind_ckpt),
            "residual_checkpoint": str(residual_ckpt),
            "environment": "native blind locomotion with fixed-difficulty evaluation terrains",
            "motion_reference_input": False,
            "base_only": args.base_only,
            "num_envs": args.num_envs,
            "steps": args.steps,
            "terrain": args.terrain,
            "terrain_level": args.terrain_level,
            "terrain_generation": "v8n8 subterrain, curriculum row L5, no level updates",
            "terrain_curriculum_updates": False,
            "focus_env": args.focus_env,
            "forward_command_range_m_s": [args.forward_speed_min, args.forward_speed_max],
            "spawn_yaw_rad": args.spawn_yaw,
            "observed_forward_command_min_m_s": observed_vx_min,
            "observed_forward_command_max_m_s": observed_vx_max,
            "initial_ankle_clearance_min_m": float(clearance.min().item()),
            "first_step_max_net_contact_force_n": first_step_max_force,
            "max_action_inverse_error": max_inverse_error,
            "residual_input": encoder.external_perception_group,
            "depth_protocol": "stacked10_lazy25Hz_skip3_delay0to1",
            "mean_blind_action_l2": base_norm / args.steps,
            "mean_residual_l2": residual_norm / args.steps,
            "episode_resets": int(reset_counts.sum().item()),
            "episode_resets_by_terrain": {args.terrain: int(reset_counts.sum().item())},
            "termination_counts": causes,
        }
        if args.video:
            videos = sorted(
                render_folder.glob("rl-video-step-*.mp4"), key=lambda p: p.stat().st_mtime
            )
            if not videos:
                raise RuntimeError("Video wrapper did not produce an MP4")
            videos[-1].replace(args.output)
            shutil.rmtree(render_folder)
            report["video"] = str(args.output.resolve())
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[swap] complete {args.output}", flush=True)

    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        app.close()


import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Record motion-reference policies or a blind velocity policy", add_help=False
    )
    parser.add_argument("controller", choices=("motion", "locomotion"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    if argv[0].startswith("-"):
        argv.insert(0, "motion")
    args, remaining = parser.parse_known_args(argv)
    return {"motion": motion, "locomotion": locomotion}[args.controller](remaining)


if __name__ == "__main__":
    main()
