"""ManagerBasedRLEnv with post-reset TCRS segment repair hook.

Student depth path: optional physics-driven ~30 Hz ``DepthCameraClock`` so Tok
history matches deploy RealSense (not SensorBase 25 Hz quantization).
"""

from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn
from unitree_rl_lab.tasks.perceptive_sonic.mdp.depth_camera_clock import (
    attach_depth_camera_clock,
    get_depth_camera_clock,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.episode_reward_logging import (
    lived_episode_reward_rates,
)

if TYPE_CHECKING:
    from isaaclab.managers import RewardManager


def _sim_flag(sim, name: str, native_name: str | None = None) -> bool:
    """Isaac2 methods / Isaac3 properties for the same renderer capability."""
    value = getattr(sim, name, None)
    if value is None and native_name is not None:
        value = getattr(sim, native_name, False)
    return bool(value() if callable(value) else value)


def install_lived_episode_reward_logging(reward_manager: RewardManager) -> None:
    """Replace ``RewardManager.reset`` with lived-second ``Episode_Reward`` logging."""

    def reset(env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        env = reward_manager._env
        lived_steps = env.episode_length_buf[env_ids]
        extras: dict[str, torch.Tensor] = {}
        mean_lived_s = None
        for key in reward_manager._episode_sums.keys():
            sums = reward_manager._episode_sums[key][env_ids]
            lived_rate, max_norm_rate, mean_lived_s = lived_episode_reward_rates(
                sums,
                lived_steps,
                step_dt=float(env.step_dt),
                max_episode_length_s=float(env.max_episode_length_s),
            )
            extras["Episode_Reward/" + key] = lived_rate
            extras["Episode_Reward_MaxNorm/" + key] = max_norm_rate
            reward_manager._episode_sums[key][env_ids] = 0.0
        if mean_lived_s is not None:
            extras["Diagnostics/mean_lived_episode_length_s"] = mean_lived_s
            extras["Diagnostics/lived_over_max_episode_s"] = mean_lived_s / float(
                env.max_episode_length_s
            )
        for term_cfg in reward_manager._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras

    reward_manager.reset = reset


class PerceptiveSonicRLEnv(ManagerBasedRLEnv):
    """Runs TCRS hot-path repair after ``super()._reset_idx`` when enabled.

    Order (IsaacLab): events → command resample (raw + ``repair_dirty``) →
    this post-hook → ``command_manager.compute(dt)`` → observations.

    Also rewrites TB ``Episode_Reward/*`` to per-lived-second rates so early
    ``motion_time_out`` does not dilute term density by ``max_episode_length_s``.

    When Student cfg sets ``_student_depth_independent_sense``, each physics
    substep ticks a phase-preserving 30 Hz depth clock (deploy-aligned); the
    ``depth_image_student`` term only reads that ring.
    """

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._depth_camera_clock = attach_depth_camera_clock(self)
        if self._depth_camera_clock is not None:
            print(
                f"[INFO] Student depth: independent {self._depth_camera_clock.update_hz:g} Hz physics clock (period={self._depth_camera_clock.period:.4f}s, ring={self._depth_camera_clock.history_len} frames)"
            )

    def load_managers(self) -> None:
        super().load_managers()
        install_lived_episode_reward_logging(self.reward_manager)
        print(
            "[INFO] Episode_Reward logging: lived-second rate (legacy Isaac max-horizon densities under Episode_Reward_MaxNorm/*)"
        )

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        cmd = None
        try:
            cmd = self.command_manager.get_term("motion")
        except Exception:
            cmd = None
        if cmd is not None and hasattr(cmd, "_tcrs_in_env_reset"):
            cmd._tcrs_in_env_reset = True
        try:
            super()._reset_idx(env_ids)
            repair = getattr(cmd, "post_reset_motion_repair", None) if cmd else None
            if callable(repair):
                repair(env_ids)
        finally:
            if cmd is not None and hasattr(cmd, "_tcrs_in_env_reset"):
                cmd._tcrs_in_env_reset = False

    def reset(
        self,
        seed: int | None = None,
        env_ids: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ):
        if self._depth_camera_clock is None:
            return super().reset(seed=seed, env_ids=env_ids, options=options)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self.recorder_manager.record_pre_reset(env_ids)
        if seed is not None:
            self.seed(seed)
        self._reset_idx(env_ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        if (
            _sim_flag(self.sim, "has_rtx_sensors", "has_offscreen_render")
            and getattr(self.cfg, "num_rerenders_on_reset", 0) > 0
        ):
            for _ in range(self.cfg.num_rerenders_on_reset):
                self.sim.render()
        self.recorder_manager.record_post_reset(env_ids)
        clock = get_depth_camera_clock(self)
        if clock is not None:
            if len(env_ids) == self.num_envs:
                clock.reset_phase()
            clock.capture_into_history(self, fill=True, env_ids=env_ids)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        if getattr(self.cfg, "wait_for_textures", False) and _sim_flag(
            self.sim, "has_rtx_sensors", "has_offscreen_render"
        ):
            from isaacsim.core.simulation_manager import SimulationManager

            while SimulationManager.assets_loading():
                self.sim.render()
        return (self.obs_buf, self.extras)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        if self._depth_camera_clock is None:
            return super().step(action)
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        is_rendering = _sim_flag(self.sim, "has_gui") or _sim_flag(
            self.sim, "has_rtx_sensors", "has_offscreen_render"
        )
        clock = get_depth_camera_clock(self)
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            if clock is not None:
                clock.tick_physics(self, self.physics_dt)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        if len(self.recorder_manager.active_terms) > 0:
            self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            if (
                _sim_flag(self.sim, "has_rtx_sensors", "has_offscreen_render")
                and getattr(self.cfg, "num_rerenders_on_reset", 0) > 0
            ):
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()
            self.recorder_manager.record_post_reset(reset_env_ids)
            if clock is not None:
                self.scene.write_data_to_sim()
                self.sim.forward()
                clock.capture_into_history(self, fill=True, env_ids=reset_env_ids)
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )
