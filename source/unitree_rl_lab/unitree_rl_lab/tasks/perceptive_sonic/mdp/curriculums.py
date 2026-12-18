"""Curriculum terms for Perceptive SONIC Teacher (success-driven terrain levels)."""

from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
_DEFAULT_STYLE_REWARD_TERMS = (
    "tracking_anchor_ori",
    "tracking_relative_body_ori",
    "tracking_vr_upper_local",
    "tracking_relative_body_pos_upper",
)


def terrain_levels_motion_horizon(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    easy_replay_probability: float = 0.0,
    easy_replay_max_level: int = 2,
) -> torch.Tensor:
    """One-shot terrain curriculum: finish horizon → +1, hard fail → −1.

    Called on episode reset **before** scene / command reset.

    * **Success** — ``termination_manager.time_outs`` (motion / episode horizon
      completed without a hard kill).
    * **Failure** — hard termination ``terminated ∧ ¬time_outs`` (fall /
      ``bad_orientation`` / other non-timeout dones).

    Optional easy replay samples a temporary row uniformly from L0..L2 at
    reset, keeping the terrain column unchanged. Replay outcomes NEVER
    promote/demote the saved competence level; ordinary low-level episodes
    still do. Labels/rewards/PPO data from replay remain normal training data.
    The shared training cfg enables p=0.25; the function default stays zero
    so historical cfg dumps without the new params retain their contract.

    No streaks, path-ratio gates, reward-term scores, or illegal-contact
    metrics. Level clamps/recycling follow ``TerrainImporter.update_env_origins``.
    """
    del asset_cfg
    probability = float(easy_replay_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("easy_replay_probability must be in [0, 1]")
    if int(easy_replay_max_level) != easy_replay_max_level or easy_replay_max_level < 0:
        raise ValueError("easy_replay_max_level must be a non-negative integer")
    terrain: TerrainImporter = env.scene.terrain
    env_ids_t = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if env_ids_t.numel() == 0:
        return torch.mean(terrain.terrain_levels.float())
    if terrain.terrain_origins is None:
        return torch.mean(terrain.terrain_levels.float())
    tm = env.termination_manager
    timed_out = tm.time_outs[env_ids_t].to(dtype=torch.bool)
    hard_fail = tm.terminated[env_ids_t].to(dtype=torch.bool) & ~timed_out
    move_up = timed_out
    move_down = hard_fail & ~move_up
    replay = getattr(env, "_terrain_easy_replay_episode", None)
    if probability > 0.0 or replay is not None:
        if replay is None:
            env._terrain_easy_replay_episode = torch.zeros_like(
                terrain.terrain_levels, dtype=torch.bool
            )
            env._terrain_competence_levels = terrain.terrain_levels.clone()
            replay = env._terrain_easy_replay_episode
        competence = env._terrain_competence_levels
        was_replay = replay[env_ids_t]
        terrain.terrain_levels[env_ids_t] = torch.where(
            was_replay, competence[env_ids_t], terrain.terrain_levels[env_ids_t]
        )
        eligible = ~was_replay
        eligible &= env.episode_length_buf[env_ids_t] > 0
        move_up = move_up & eligible
        move_down = move_down & eligible
        terrain.update_env_origins(env_ids_t, move_up, move_down)
        competence[env_ids_t] = terrain.terrain_levels[env_ids_t]
        next_replay = torch.rand(env_ids_t.numel(), device=env.device) < probability
        replay[env_ids_t] = next_replay
        replay_ids = env_ids_t[next_replay]
        max_easy = min(int(easy_replay_max_level), int(terrain.terrain_origins.shape[0]) - 1)
        terrain.terrain_levels[replay_ids] = torch.randint(
            max_easy + 1,
            (replay_ids.numel(),),
            device=env.device,
            dtype=terrain.terrain_levels.dtype,
        )
        terrain.env_origins[env_ids_t] = terrain.terrain_origins[
            terrain.terrain_levels[env_ids_t], terrain.terrain_types[env_ids_t]
        ]
        return torch.mean(terrain.terrain_levels.float())
    terrain.update_env_origins(env_ids_t, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def terrain_easy_replay_stats(
    env: ManagerBasedRLEnv, env_ids: Sequence[int]
) -> dict[str, torch.Tensor]:
    """Passive metrics: separate physical rollout difficulty from competence."""
    del env_ids
    levels = env.scene.terrain.terrain_levels
    competence = getattr(env, "_terrain_competence_levels", levels)
    replay = getattr(
        env, "_terrain_easy_replay_episode", torch.zeros_like(levels, dtype=torch.bool)
    )
    return {
        "competence_level": competence.float().mean(),
        "rollout_level": levels.float().mean(),
        "active_replay_fraction": replay.float().mean(),
    }


_DEFAULT_TRACK_HINGE_TERMS = (
    "track_hinge_anchor_ori",
    "track_hinge_upper_ori",
    "track_hinge_vr_upper",
    "track_hinge_upper_pos",
)
_DEFAULT_PATH_REWARD_TERMS = ("track_path_short", "track_path_progress")


def _refresh_origins(terrain: TerrainImporter, env_ids: torch.Tensor) -> None:
    """Apply terrain level/type assignments to env origins."""
    terrain.env_origins[env_ids] = terrain.terrain_origins[
        terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
    ]


def r3a_curriculum_gate_log(
    env: ManagerBasedRLEnv, env_ids: Sequence[int]
) -> dict[str, torch.Tensor] | None:
    """TB companion for R3A TightCurr contact + predicate diagnostics.

    Register **after** ``terrain_levels`` so the debug dict is fresh.
    Logs as ``Curriculum/r3a_gates/<metric>``.
    """
    del env_ids
    dbg = getattr(env, "_perceptive_sonic_r3a_curriculum_debug", None)
    if not isinstance(dbg, dict) or not dbg:
        return None
    out: dict[str, torch.Tensor] = {}
    for key, value in dbg.items():
        if torch.is_tensor(value):
            if value.numel() != 1:
                value = value.float().mean()
            out[key] = value.detach().reshape(())
        else:
            out[key] = torch.as_tensor(value, device=env.device, dtype=torch.float32)
    return out


_DEFAULT_EVENTCURR_COMPETENCE_FAMILIES = (
    "normal_walk_jog_run",
    "turning_curved",
    "sideways_backward",
    "speed_stride_variation",
)
_ROLLOUT_MODE_BASE = 0
_ROLLOUT_MODE_REHEARSE = 1
_ROLLOUT_MODE_FRONTIER = 2
_ROLLOUT_MODE_CHALLENGE = 3
_DEFAULT_R3ALIKE_PATH_REWARD_TERMS = ("track_path_progress",)
_DEFAULT_R3ALIKE_SUPPORT_COST_TERMS = (
    "foot_expected_stance_support_deficit",
    "expected_stance_sole_vxy",
    "expected_stance_sole_vz",
)
_DEFAULT_R3ALIKE_CONTACT_COST_TERMS = ("undesired_contacts", "foot_stumble", "foot_slip")
_DEFAULT_PHYSICS_COST_TERMS = (
    "foot_expected_stance_support_deficit",
    "expected_stance_sole_vxy",
    "expected_stance_sole_vz",
    "foot_stumble",
)
_DEFAULT_PHYSICS_DIAGNOSTIC_COST_TERMS = ("foot_slip", "relative_upright")


def _ensure_hard_pair_episode_buffers(env: ManagerBasedRLEnv) -> None:
    """Allocate hard-pair identity + independent base competence state."""
    n = env.num_envs
    device = env.device
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    need = (
        not hasattr(env, "_hard_pair_episode_is_base")
        or not torch.is_tensor(env._hard_pair_episode_is_base)
        or env._hard_pair_episode_is_base.numel() != n
        or (not hasattr(env, "_base_competence_level"))
        or (not torch.is_tensor(env._base_competence_level))
        or (env._base_competence_level.numel() != n)
    )
    if not need:
        if (
            not hasattr(env, "_hard_pair_window_bin")
            or not torch.is_tensor(env._hard_pair_window_bin)
            or env._hard_pair_window_bin.numel() != n
        ):
            env._hard_pair_window_bin = torch.zeros(n, device=device, dtype=torch.long)
        if (
            not hasattr(env, "_hard_pair_target_horizon_s")
            or not torch.is_tensor(env._hard_pair_target_horizon_s)
            or env._hard_pair_target_horizon_s.numel() != n
        ):
            fallback = float(getattr(env, "max_episode_length_s", 20.0) or 20.0)
            env._hard_pair_target_horizon_s = torch.full(
                (n,), fallback, device=device, dtype=torch.float32
            )
        return
    env._hard_pair_episode_is_base = torch.ones(n, device=device, dtype=torch.bool)
    env._hard_pair_motion_key = [""] * n
    env._hard_pair_window_bin = torch.zeros(n, device=device, dtype=torch.long)
    env._hard_pair_terrain_type = torch.zeros(n, device=device, dtype=torch.long)
    env._hard_pair_terrain_level = torch.zeros(n, device=device, dtype=torch.long)
    fallback = float(getattr(env, "max_episode_length_s", 20.0) or 20.0)
    env._hard_pair_target_horizon_s = torch.full((n,), fallback, device=device, dtype=torch.float32)
    env._curriculum_win_streak = torch.zeros(n, device=device, dtype=torch.long)
    env._curriculum_loss_streak = torch.zeros(n, device=device, dtype=torch.long)
    if (
        terrain is not None
        and torch.is_tensor(getattr(terrain, "terrain_levels", None))
        and torch.is_tensor(getattr(terrain, "terrain_types", None))
    ):
        env._base_competence_level = (
            terrain.terrain_levels.detach().clone().to(device=device, dtype=torch.long)
        )
        env._base_competence_type = (
            terrain.terrain_types.detach().clone().to(device=device, dtype=torch.long)
        )
    else:
        env._base_competence_level = torch.zeros(n, device=device, dtype=torch.long)
        env._base_competence_type = torch.zeros(n, device=device, dtype=torch.long)
    env._hard_pair_reset_requested = 0.0
    env._hard_pair_reset_eligible = 0.0
    env._hard_pair_reset_sampled = 0.0
    env._hard_pair_reset_fallback = 0.0


def _apply_base_competence_to_terrain(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Write physical terrain from independent base competence state."""
    terrain: TerrainImporter = env.scene.terrain
    if terrain.terrain_origins is None or env_ids.numel() == 0:
        return
    _ensure_hard_pair_episode_buffers(env)
    max_level = int(terrain.terrain_origins.shape[0]) - 1
    max_type = int(terrain.terrain_origins.shape[1]) - 1
    levels = env._base_competence_level[env_ids].clamp(0, max(max_level, 0))
    types = env._base_competence_type[env_ids].clamp(0, max(max_type, 0))
    env._base_competence_level[env_ids] = levels
    env._base_competence_type[env_ids] = types
    terrain.terrain_levels[env_ids] = levels
    terrain.terrain_types[env_ids] = types
    _refresh_origins(terrain, env_ids)


_DEFAULT_HARD_PAIR_ANCHOR_XY_TERMS = ("track_sonic_anchor_pos_xy",)


def clear_hard_pair_episode_identity(env: ManagerBasedRLEnv) -> None:
    """Drop active-episode hard/base identity (resume must re-latch via reset)."""
    _ensure_hard_pair_episode_buffers(env)
    n = env.num_envs
    env._hard_pair_episode_is_base.fill_(True)
    env._hard_pair_motion_key = [""] * n
    env._hard_pair_window_bin.zero_()
    fallback = float(getattr(env, "max_episode_length_s", 20.0) or 20.0)
    env._hard_pair_target_horizon_s.fill_(fallback)
    env._hard_pair_terrain_type.zero_()
    env._hard_pair_terrain_level.zero_()


def hard_pair_curriculum_state_dict(env: ManagerBasedRLEnv) -> dict:
    """Checkpoint payload: long-term buffer + base competence + streaks only.

    Active-episode identity (``is_base`` / motion key / rollout terrain) is
    intentionally omitted — resume must re-sample a fresh episode after restore.
    """
    _ensure_hard_pair_episode_buffers(env)
    from .hard_pair_sampling import HardPairBuffer

    buffer = getattr(env, "_hard_pair_buffer", None)
    out: dict = {
        "base_competence_level": env._base_competence_level.detach().cpu().clone(),
        "base_competence_type": env._base_competence_type.detach().cpu().clone(),
        "curriculum_win_streak": env._curriculum_win_streak.detach().cpu().clone(),
        "curriculum_loss_streak": env._curriculum_loss_streak.detach().cpu().clone(),
    }
    if isinstance(buffer, HardPairBuffer):
        out["hard_pair_buffer"] = buffer.state_dict()
    return out


def restore_hard_pair_curriculum_state(
    env: ManagerBasedRLEnv, state: dict | None, *, apply_competence_to_terrain: bool = True
) -> None:
    """Restore long-term hard-pair curriculum from checkpoint onto ``env``.

    Never restores active-episode identity fields, even if an older checkpoint
    still contains them. After restore, the runner must ``env.reset()`` so robot
    / command / identity are re-latched under the restored buffer+competence.
    """
    if not state:
        return
    _ensure_hard_pair_episode_buffers(env)
    from .hard_pair_sampling import HardPairBuffer

    n = env.num_envs
    device = env.device

    def _load_long(name: str, dst: torch.Tensor) -> None:
        val = state.get(name)
        if not torch.is_tensor(val) or val.numel() != n:
            return
        dst.copy_(val.to(device=device, dtype=dst.dtype).reshape(n))

    _load_long("base_competence_level", env._base_competence_level)
    _load_long("base_competence_type", env._base_competence_type)
    _load_long("curriculum_win_streak", env._curriculum_win_streak)
    _load_long("curriculum_loss_streak", env._curriculum_loss_streak)
    buf_state = state.get("hard_pair_buffer")
    buffer = getattr(env, "_hard_pair_buffer", None)
    if not isinstance(buffer, HardPairBuffer):
        capacity = int((buf_state or {}).get("capacity", 20000))
        buffer = HardPairBuffer(capacity=capacity, device="cpu")
        env._hard_pair_buffer = buffer
    if isinstance(buf_state, dict):
        buffer.load_state_dict(buf_state)
    if apply_competence_to_terrain:
        _apply_base_competence_to_terrain(env, torch.arange(n, device=device, dtype=torch.long))
