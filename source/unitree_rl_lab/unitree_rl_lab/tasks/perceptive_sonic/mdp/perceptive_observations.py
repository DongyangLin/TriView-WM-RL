"""Perceptive observation terms migrated from InstinctLab and Teacher sensors."""

from __future__ import annotations
from typing import TYPE_CHECKING, Literal
from importlib.metadata import version as _distribution_version
import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from unitree_rl_lab.tasks.perceptive_sonic.mdp.depth_camera_clock import (
    HISTORY_STATE_KEY,
    get_depth_camera_clock,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def foot_height_scans(
    env: ManagerBasedRLEnv,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    sole_z_offset: float = -0.035,
    height_scale: float = 0.1,
    min_normalized_height: float = -1.0,
    max_normalized_height: float = 5.0,
    terrain_minus_sole: bool = False,
) -> torch.Tensor:
    """Return left/right terrain heights relative to each sole in grid order.

    This intentionally performs no foothold selection, phase inference or
    support scoring.  The only processing is expressing each world-space ray
    hit relative to the measured sole plane and normalizing metric units.
    By default, positive values mean terrain below the sole (a clearance gap),
    preserving the legacy FootScan convention.  With ``terrain_minus_sole``,
    the sign is reversed: positive values mean terrain above the nominal sole
    plane.  The latter is useful for reconstructing a terrain-height patch.
    Missing rays map to the safe-side extreme of the chosen convention.
    """
    if height_scale <= 0.0:
        raise ValueError("height_scale must be positive")
    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    if len(body_ids) != 2:
        raise ValueError("foot_height_scans expects exactly two foot bodies")
    scanners: tuple[RayCaster, RayCaster] = (
        env.scene.sensors[left_sensor_cfg.name],
        env.scene.sensors[right_sensor_cfg.name],
    )
    if scanners[0].num_rays != scanners[1].num_rays:
        raise ValueError("Left and right foot scanners must have the same ray count")
    normalized = []
    for body_id, scanner in zip(body_ids, scanners, strict=True):
        sole_z = asset.data.body_pos_w[:, int(body_id), 2] + float(sole_z_offset)
        terrain_relative_sole = (scanner.data.ray_hits_w[..., 2] - sole_z.unsqueeze(-1)) / float(
            height_scale
        )
        value = terrain_relative_sole if terrain_minus_sole else -terrain_relative_sole
        missing_value = (
            float(min_normalized_height) if terrain_minus_sole else float(max_normalized_height)
        )
        opposite_inf_value = (
            float(max_normalized_height) if terrain_minus_sole else float(min_normalized_height)
        )
        normalized.append(
            torch.nan_to_num(
                value, nan=missing_value, posinf=missing_value, neginf=opposite_inf_value
            ).clamp(float(min_normalized_height), float(max_normalized_height))
        )
    return torch.cat(normalized, dim=-1)


def foot_xy_in_torso_yaw_frame(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
    ),
    torso_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["torso_link"], preserve_order=True
    ),
) -> torch.Tensor:
    """Left/right foot XY in the **robot / torso yaw** frame.

    - origin = torso link XY
    - axes = yaw-aligned forward / lateral (same yaw as height RayCaster)
    - With the default 1.5×1.5 m @ 0.1 m torso height map (scanner offset
      ``(+0.25, 0)``), the map covers approximately
      ``x ∈ [-0.50, 1.0]``, ``y ∈ [-0.75, 0.75]`` in this frame.

    Returns ``(num_envs, 4)`` as ``[L_x, L_y, R_x, R_y]`` in metres.
    """
    try:
        from isaaclab.utils.math import quat_apply_inverse, yaw_quat
    except ImportError:
        from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
        from isaaclab.utils.math import yaw_quat
    asset: Articulation = env.scene[asset_cfg.name]
    if asset_cfg.body_ids == slice(None):
        names = asset_cfg.body_names or ["left_ankle_roll_link", "right_ankle_roll_link"]
        foot_ids, _ = asset.find_bodies(list(names), preserve_order=True)
    else:
        foot_ids = asset_cfg.body_ids
    if torso_cfg.body_ids == slice(None):
        names = torso_cfg.body_names or ["torso_link"]
        torso_ids, _ = asset.find_bodies(list(names), preserve_order=True)
    else:
        torso_ids = torso_cfg.body_ids
    if len(foot_ids) != 2:
        raise ValueError("foot_xy_in_torso_yaw_frame expects exactly two foot bodies")
    if len(torso_ids) != 1:
        raise ValueError("foot_xy_in_torso_yaw_frame expects exactly one torso body")
    torso_pos_xy = asset.data.body_pos_w[:, int(torso_ids[0]), :2]
    heading = yaw_quat(asset.data.body_quat_w[:, int(torso_ids[0])])
    foot_pos_xy = asset.data.body_pos_w[:, foot_ids, :2]
    delta_w = foot_pos_xy - torso_pos_xy.unsqueeze(1)
    delta_w3 = foot_pos_xy.new_zeros(delta_w.shape[0], 2, 3)
    delta_w3[..., :2] = delta_w
    heading_exp = heading[:, None, :].expand(-1, 2, -1)
    delta_robot = quat_apply_inverse(heading_exp.reshape(-1, 4), delta_w3.reshape(-1, 3))
    xy = delta_robot.view(delta_w.shape[0], 2, 3)[..., :2]
    return xy.reshape(xy.shape[0], 4)


foot_xy_in_height_scanner_frame = foot_xy_in_torso_yaw_frame


def base_lin_vel_xy_ang_vel_z(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Privileged base motion for FootQ: ``(v_x, v_y, ω_z)`` in root body frame.

    Returns ``(num_envs, 3)``. Shared by L/R foot queries (same robot motion
    context concatenated onto each foot's XY history).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.cat((asset.data.root_lin_vel_b[:, :2], asset.data.root_ang_vel_b[:, 2:3]), dim=-1)


def foot_contact_binary(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float = 15.0
) -> torch.Tensor:
    """Left/right foot contact as ``{0, 1}`` from net contact force magnitude.

    Returns ``(num_envs, 2)`` with foot order matching ``sensor_cfg.body_ids``.
    Used as the BCE classification target for the shared-FSQ prediction head.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = sensor_cfg.body_ids
    if len(body_ids) != 2:
        raise ValueError("foot_contact_binary expects exactly two foot bodies")
    forces = sensor.data.net_forces_w[:, body_ids, :]
    mag = torch.linalg.norm(forces, dim=-1)
    return (mag > float(force_threshold)).to(dtype=torch.float32)


def encoder_index(
    env: ManagerBasedRLEnv, command_name: str = "motion", num_future_frames: int = 10
) -> torch.Tensor:
    """One-hot episode selector for the frozen G1/SMPL SONIC encoders.

    ``TerrainAdaptiveTrackingCommand`` samples this once after each motion
    reset.  All rewards and tracking references remain the command's G1 data;
    this term only selects which frozen encoder reads the paired reference.
    """
    command = env.command_manager.get_term(command_name)
    use_smpl = getattr(command, "sonic_encoder_use_smpl", None)
    if not torch.is_tensor(use_smpl):
        use_smpl = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    one_hot = torch.stack((~use_smpl, use_smpl), dim=-1).to(dtype=torch.float32)
    return one_hot[:, None, :].expand(-1, int(num_future_frames), -1)


class depth_image_student(ManagerTermBase):
    """Deploy-aligned Tok-N depth: **read-only** on the physics-clock history ring.

    With ``PerceptiveSonicRLEnv`` + ``_student_depth_independent_sense``, a
    ``DepthCameraClock`` appends frames on the physics substep clock (~30 Hz).
    This term never triggers a camera update on the 50 Hz control grid; it only
    samples the ring with ``history_skip_frames`` and optional reset-stable
    delay (same contract as InstinctLab ``delayed_visualizable_image``).

    Fallback (no independent clock): control-grid phase append — keep for
    unit tests / non-Student envs; prefer the physics clock for train/deploy.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("camera"))
        self.data_type = cfg.params.get("data_type", "distance_to_image_plane_noised")
        if self.data_type.endswith("_history"):
            self.data_type = self.data_type[: -len("_history")]
        self.history_skip_frames = max(int(cfg.params.get("history_skip_frames", 1)), 1)
        self.num_output_frames = max(int(cfg.params.get("num_output_frames", 1)), 1)
        self.update_hz = max(float(cfg.params.get("update_hz", 30.0)), 1e-06)
        self.delayed_frame_ranges = cfg.params.get("delayed_frame_ranges", (0, 0))
        self.delayed_frame_distribution: Literal["uniform", "log_uniform"] = cfg.params.get(
            "delayed_frame_distribution", "uniform"
        )
        self._num_delayed_frames = torch.zeros(env.num_envs, device=env.device)
        self.frame_offset = torch.flip(
            torch.arange(
                0,
                self.num_output_frames * self.history_skip_frames,
                self.history_skip_frames,
                device=env.device,
            ),
            dims=(0,),
        )
        self.history_len = (
            1
            + (self.num_output_frames - 1) * self.history_skip_frames
            + int(self.delayed_frame_ranges[1])
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._num_delayed_frames[env_ids] = _randomize_prop_by_op(
            self._num_delayed_frames[env_ids].unsqueeze(-1),
            self.delayed_frame_ranges,
            None,
            slice(None),
            operation="abs",
            distribution=self.delayed_frame_distribution,
        ).squeeze(-1)

    def _sample_tok_stack(self, frames: torch.Tensor) -> torch.Tensor:
        """``(N, history, H, W)`` → ``(N, num_output_frames, H, W)`` with delay+skip."""
        history_len = int(frames.shape[1])
        frame_indices = (
            history_len - self.frame_offset.unsqueeze(0) - self._num_delayed_frames.unsqueeze(1) - 1
        ).to(torch.long)
        frame_indices = frame_indices.clamp(min=0, max=history_len - 1)
        batch = (
            torch.arange(frames.shape[0], device=frames.device)
            .unsqueeze(1)
            .expand(-1, frame_indices.shape[1])
        )
        return frames[batch, frame_indices]

    def __call__(
        self,
        env: ManagerBasedEnv,
        data_type: str = "distance_to_image_plane_noised",
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
        history_skip_frames: int = 3,
        num_output_frames: int = 5,
        delayed_frame_ranges: tuple[int, int] = (0, 1),
        delayed_frame_distribution: Literal["uniform", "log_uniform"] = "uniform",
        update_hz: float = 30.0,
        debug_vis: bool = False,
        scale_up_vis: int = 5,
    ) -> torch.Tensor:
        del (
            data_type,
            sensor_cfg,
            history_skip_frames,
            num_output_frames,
            delayed_frame_ranges,
            delayed_frame_distribution,
            update_hz,
            debug_vis,
            scale_up_vis,
        )
        key = HISTORY_STATE_KEY
        state = getattr(env, key, None)
        clock = get_depth_camera_clock(env)
        n = self.num_output_frames
        skip = self.history_skip_frames
        hz = self.update_hz
        history_len = self.history_len
        if clock is not None or (
            isinstance(state, dict) and bool(state.get("independent_clock", False))
        ):
            ok = (
                isinstance(state, dict)
                and state.get("frames") is not None
                and (int(state["frames"].shape[1]) == history_len)
                and (int(state.get("skip", -1)) == skip)
                and (abs(float(state.get("hz", -1.0)) - hz) < 1e-06)
                and bool(state.get("independent_clock", False))
            )
            if not ok and clock is not None:
                clock.capture_into_history(env, fill=True)
                state = getattr(env, key, None)
            if not isinstance(state, dict) or state.get("frames") is None:
                raise RuntimeError(
                    "Student depth independent clock has no history ring; enable _student_depth_independent_sense on the env cfg."
                )
            return self._sample_tok_stack(state["frames"])
        step_dt = float(getattr(env, "step_dt", 0.02))
        control_step = int(getattr(env, "common_step_counter", 0))
        now_t = float(control_step) * step_dt
        period = 1.0 / hz

        def _meta_ok(st: object) -> bool:
            return (
                isinstance(st, dict)
                and st.get("frames") is not None
                and (int(st["frames"].shape[1]) == history_len)
                and (int(st.get("skip", -1)) == skip)
                and (abs(float(st.get("hz", -1.0)) - hz) < 1e-06)
                and ("next_sample_t" in st)
                and (not bool(st.get("independent_clock", False)))
            )

        if _meta_ok(state):
            assert isinstance(state, dict)
            next_due = float(state["next_sample_t"])
            last_t = float(state.get("last_t", now_t))
            if now_t + 1e-09 < last_t:
                state = None
            elif now_t + 1e-09 < next_due:
                return self._sample_tok_stack(state["frames"])
        cam = env.scene.sensors[self.sensor_cfg.name]
        images = cam.data.output[self.data_type]
        if images.ndim == 4 and images.shape[-1] == 1:
            current = images.squeeze(-1)
        elif images.ndim == 3:
            current = images
        else:
            raise RuntimeError(f"Unexpected depth shape {tuple(images.shape)}")
        if (
            _meta_ok(state)
            and int(state["frames"].shape[0]) == int(current.shape[0])
            and (state["frames"].device == current.device)
        ):
            assert isinstance(state, dict)
            state["frames"] = torch.cat((state["frames"][:, 1:], current.unsqueeze(1)), dim=1)
            next_t = float(state["next_sample_t"])
            while next_t <= now_t + 1e-09:
                next_t += period
            state["next_sample_t"] = next_t
            state["last_t"] = now_t
            state["sample_count"] = int(state.get("sample_count", 0)) + 1
        else:
            frames = current.unsqueeze(1).expand(-1, history_len, -1, -1).clone()
            state = {
                "frames": frames,
                "next_sample_t": now_t + period,
                "last_t": now_t,
                "skip": skip,
                "hz": hz,
                "sample_count": 1,
                "independent_clock": False,
                "num_frames": n,
            }
        setattr(env, key, state)
        return self._sample_tok_stack(state["frames"])


if _distribution_version("isaaclab").split(".")[0] == "3":
    delayed_visualizable_image = depth_image_student
else:
    from instinctlab.envs.mdp.observations.exteroception import delayed_visualizable_image
__all__ = [
    "delayed_visualizable_image",
    "depth_image_student",
    "foot_height_scans",
    "foot_xy_in_torso_yaw_frame",
    "foot_xy_in_height_scanner_frame",
    "base_lin_vel_xy_ang_vel_z",
    "foot_contact_binary",
    "encoder_index",
]
