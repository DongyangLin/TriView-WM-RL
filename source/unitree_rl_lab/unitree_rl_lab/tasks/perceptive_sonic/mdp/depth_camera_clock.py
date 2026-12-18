"""Independent ~30 Hz depth capture clock (deploy / RealSense aligned).

Driven from the **physics** loop (``physics_dt``, typically 5 ms), not the
50 Hz control grid.  A phase-preserving period ``T=1/update_hz`` triggers:

  force camera update → read noised frame → append history ring

so history spacing is 30/35 ms on a 5 ms grid (mean 33.3 ms ≈ true 30 Hz),
instead of the 40 ms (25 Hz) quantization from Isaac ``SensorBase`` +
``lazy_sensor_update`` when observations only read at 20 ms control ticks.

``depth_image_student`` only **reads** the ring (Actor 50 Hz may reuse it).
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Sequence
import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
HISTORY_STATE_KEY = "_student_depth_camera_history"
CLOCK_ATTR = "_student_depth_camera_clock"


class DepthCameraClock:
    """Phase-preserving camera sampler attached to a Student env."""

    def __init__(
        self,
        *,
        update_hz: float = 30.0,
        sensor_name: str = "camera",
        data_type: str = "distance_to_image_plane_noised",
        history_num_frames: int = 5,
        history_skip_frames: int = 3,
        max_delay_frames: int = 1,
    ) -> None:
        self.update_hz = max(float(update_hz), 1e-06)
        self.period = 1.0 / self.update_hz
        self.sensor_name = str(sensor_name)
        self.data_type = str(data_type)
        self.history_num_frames = max(1, int(history_num_frames))
        self.history_skip_frames = max(1, int(history_skip_frames))
        self.max_delay_frames = max(0, int(max_delay_frames))
        self.history_len = (
            1 + (self.history_num_frames - 1) * self.history_skip_frames + self.max_delay_frames
        )
        self.phase = 0.0
        self.sample_count = 0
        self.sim_time = 0.0

    def reset_phase(self) -> None:
        self.phase = 0.0
        self.sample_count = 0
        self.sim_time = 0.0

    def history_len_frames(self) -> int:
        return self.history_len

    def _read_current_frame(self, env: Any) -> torch.Tensor:
        """Force-update the InstinctLab camera and return ``(N, H, W)`` depth."""
        cam = env.scene.sensors[self.sensor_name]
        if isinstance(cam._is_outdated, torch.Tensor):
            cam._is_outdated[:] = True
            cam._update_outdated_buffers()
        else:
            import warp as wp

            wp.to_torch(cam._is_outdated).fill_(True)
            cam._update_outdated_buffers(force_recompute=True)
        images = cam.data.output[self.data_type]
        if images is None:
            raise RuntimeError(f"Camera '{self.sensor_name}' has no output '{self.data_type}'.")
        if images.ndim == 4 and images.shape[-1] == 1:
            return images.squeeze(-1)
        if images.ndim == 3:
            return images
        raise RuntimeError(f"Unexpected depth shape {tuple(images.shape)} for '{self.data_type}'.")

    def capture_into_history(
        self, env: Any, *, fill: bool = False, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Render current depth, append (or fill) the Tok ring.

        ``fill=True`` seeds the ring from the current frame.  When ``env_ids``
        is set, only those batch rows are overwritten (partial env reset).
        """
        current = self._read_current_frame(env)
        mask = getattr(env, "_depth_occlusion_mask", None)
        if mask is not None:
            fill_val = current.new_ones(current.shape)
            current = torch.where(mask.view(-1, 1, 1), fill_val, current)
        state = getattr(env, HISTORY_STATE_KEY, None)
        ok = (
            isinstance(state, dict)
            and state.get("frames") is not None
            and (int(state["frames"].shape[0]) == int(current.shape[0]))
            and (int(state["frames"].shape[1]) == self.history_len)
            and (state["frames"].device == current.device)
            and (int(state.get("skip", -1)) == self.history_skip_frames)
            and (abs(float(state.get("hz", -1.0)) - self.update_hz) < 1e-06)
            and bool(state.get("independent_clock", False))
        )
        if not ok:
            frames = current.unsqueeze(1).expand(-1, self.history_len, -1, -1).clone()
            state = {
                "frames": frames,
                "skip": self.history_skip_frames,
                "hz": self.update_hz,
                "independent_clock": True,
                "sample_count": 1,
                "last_sim_t": self.sim_time,
                "num_frames": self.history_num_frames,
                "max_delay": self.max_delay_frames,
            }
        elif fill:
            assert isinstance(state, dict)
            frames = state["frames"]
            filled = current.unsqueeze(1).expand(-1, self.history_len, -1, -1)
            if env_ids is None:
                state["frames"] = filled.clone()
            else:
                frames = frames.clone()
                frames[env_ids] = filled[env_ids]
                state["frames"] = frames
            state["last_sim_t"] = self.sim_time
        else:
            assert isinstance(state, dict)
            state["frames"] = torch.cat((state["frames"][:, 1:], current.unsqueeze(1)), dim=1)
            state["sample_count"] = int(state.get("sample_count", 0)) + 1
            state["last_sim_t"] = self.sim_time
        setattr(env, HISTORY_STATE_KEY, state)
        self.sample_count = int(state["sample_count"])
        return current

    def tick_physics(self, env: Any, physics_dt: float) -> int:
        """Advance camera phase by one physics substep; capture when due.

        Returns the number of camera frames captured this call (0 or 1).
        """
        dt = float(physics_dt)
        self.sim_time += dt
        self.phase += dt
        due = self.phase + 1e-12 >= self.period
        if not due:
            return 0
        while self.phase + 1e-12 >= self.period:
            self.phase -= self.period
        self.capture_into_history(env, fill=False)
        return 1

    def bootstrap(self, env: Any) -> None:
        """Fill the ring from the current pose (reset / first obs without ticks)."""
        self.reset_phase()
        self.capture_into_history(env, fill=True)


def attach_depth_camera_clock(env: "ManagerBasedRLEnv") -> DepthCameraClock | None:
    """Create and attach a clock from Student env cfg stash fields."""
    cfg = getattr(env, "cfg", None)
    if cfg is None or not getattr(cfg, "_student_depth_independent_sense", False):
        return None
    delayed = getattr(cfg, "_student_depth_delay_ranges", (0, 1))
    max_delay = int(delayed[1]) if isinstance(delayed, (tuple, list)) else int(delayed)
    clock = DepthCameraClock(
        update_hz=float(getattr(cfg, "_student_depth_camera_hz", 30.0)),
        sensor_name=str(getattr(cfg, "_student_depth_sensor_name", "camera")),
        data_type=str(getattr(cfg, "_student_depth_data_type", "distance_to_image_plane_noised")),
        history_num_frames=int(getattr(cfg, "_student_depth_num_frames", 5)),
        history_skip_frames=int(getattr(cfg, "_student_depth_history_skip", 3)),
        max_delay_frames=max_delay,
    )
    setattr(env, CLOCK_ATTR, clock)
    return clock


def get_depth_camera_clock(env: Any) -> DepthCameraClock | None:
    clock = getattr(env, CLOCK_ATTR, None)
    return clock if isinstance(clock, DepthCameraClock) else None
