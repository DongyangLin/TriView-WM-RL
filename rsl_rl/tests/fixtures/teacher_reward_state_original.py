# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

# Frozen original Teacher reward-state reset code for regression (pre-extraction).
from __future__ import annotations
import torch

_SIDECAR_PREV_EXPECTED = "_sidecar_contact_prev_expected"


_SIDECAR_ACCUM_ACTUAL = "_sidecar_contact_accum_actual_s"


_SIDECAR_ACCUM_REF = "_sidecar_contact_accum_ref_s"


_SIDECAR_DEBOUNCED_ACTUAL = "_sidecar_contact_debounced_actual"


_SIDECAR_DEBOUNCE_ON_CNT = "_sidecar_contact_debounce_on_cnt"


_SIDECAR_DEBOUNCE_OFF_CNT = "_sidecar_contact_debounce_off_cnt"


_SIDECAR_ISLAND_RISE_COUNT = "_sidecar_contact_island_rise_count"


_SIDECAR_Z_FRAG = "_sidecar_contact_z_frag"


_SIDECAR_Z_DUR = "_sidecar_contact_z_dur"


_SIDECAR_STATE_NAMES = (
    _SIDECAR_PREV_EXPECTED,
    _SIDECAR_ACCUM_ACTUAL,
    _SIDECAR_ACCUM_REF,
    _SIDECAR_DEBOUNCED_ACTUAL,
    _SIDECAR_DEBOUNCE_ON_CNT,
    _SIDECAR_DEBOUNCE_OFF_CNT,
    _SIDECAR_ISLAND_RISE_COUNT,
    _SIDECAR_Z_FRAG,
    _SIDECAR_Z_DUR,
)


_SIDECAR_EP_EXPECTED_MASS = "_sidecar_ep_expected_mass"


_SIDECAR_EP_LEGAL_MASS = "_sidecar_ep_legal_mass"


_SIDECAR_EP_ACTUAL_MASS = "_sidecar_ep_actual_mass"


_SIDECAR_EP_OUT_MASS = "_sidecar_ep_out_mass"


_SIDECAR_EP_ISLANDS = "_sidecar_ep_islands"


_SIDECAR_EP_SHORTFALL_EVENTS = "_sidecar_ep_shortfall_events"


_SIDECAR_EP_EXTRA_RISING = "_sidecar_ep_extra_rising"


_SIDECAR_EP_STATE_NAMES = (
    _SIDECAR_EP_EXPECTED_MASS,
    _SIDECAR_EP_LEGAL_MASS,
    _SIDECAR_EP_ACTUAL_MASS,
    _SIDECAR_EP_OUT_MASS,
    _SIDECAR_EP_ISLANDS,
    _SIDECAR_EP_SHORTFALL_EVENTS,
    _SIDECAR_EP_EXTRA_RISING,
)


_SIDECAR_ILLEGAL_CACHE_STEP = "_sidecar_illegal_cache_step"


_SIDECAR_ILLEGAL_CACHE_OUT = "_sidecar_illegal_cache_out"


_SIDECAR_ILLEGAL_CACHE_DUR = "_sidecar_illegal_cache_dur"


_SIDECAR_ILLEGAL_CACHE_FRAG = "_sidecar_illegal_cache_frag"


def reset_sidecar_contact_reward_state(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None = None
) -> None:
    """Clear duration / fragmentation buffers after motion / episode reset."""
    n = env.num_envs
    device = env.device
    if hasattr(env, _SIDECAR_ILLEGAL_CACHE_STEP):
        setattr(env, _SIDECAR_ILLEGAL_CACHE_STEP, None)
    if env_ids is None:
        for name in _SIDECAR_STATE_NAMES:
            setattr(env, name, torch.zeros(n, 2, device=device))
        for name in _SIDECAR_EP_STATE_NAMES:
            setattr(env, name, torch.zeros(n, device=device))
        return
    if env_ids.numel() == 0:
        return
    for name in _SIDECAR_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None:
            setattr(env, name, torch.zeros(n, 2, device=device))
            buf = getattr(env, name)
        buf[env_ids] = 0.0
    for name in _SIDECAR_EP_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None:
            setattr(env, name, torch.zeros(n, device=device))
            buf = getattr(env, name)
        buf[env_ids] = 0.0


def _ensure_sidecar_contact_state(env: ManagerBasedRLEnv) -> None:
    n = env.num_envs
    device = env.device
    for name in _SIDECAR_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None or buf.shape != (n, 2):
            setattr(env, name, torch.zeros(n, 2, device=device))
    for name in _SIDECAR_EP_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None or buf.shape != (n,):
            setattr(env, name, torch.zeros(n, device=device))


_ANCHOR_XY_RECOVERY_PREV_ERROR = "_r4_anchor_xy_recovery_prev_error"


_ANCHOR_XY_RECOVERY_VALID = "_r4_anchor_xy_recovery_valid"


def reset_anchor_xy_recovery_reward_state(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None = None
) -> None:
    """Invalidate R4 anchor-XY recovery history after an episode/motion reset.

    The R4 term is a finite difference.  In particular, a newly rebased RSI
    episode must not compare its first error to the terminal error of the
    preceding motion/terrain pair.
    """
    n = env.num_envs
    device = env.device
    prev = getattr(env, _ANCHOR_XY_RECOVERY_PREV_ERROR, None)
    valid = getattr(env, _ANCHOR_XY_RECOVERY_VALID, None)
    if prev is None or prev.shape != (n,):
        prev = torch.zeros(n, device=device)
        setattr(env, _ANCHOR_XY_RECOVERY_PREV_ERROR, prev)
    if valid is None or valid.shape != (n,):
        valid = torch.zeros(n, device=device, dtype=torch.bool)
        setattr(env, _ANCHOR_XY_RECOVERY_VALID, valid)
    if env_ids is None:
        prev.zero_()
        valid.zero_()
        return
    ids = torch.as_tensor(env_ids, device=device, dtype=torch.long).flatten()
    if ids.numel() > 0:
        prev[ids] = 0.0
        valid[ids] = False


class OriginalReset:
    def _reset_contact_event_reward_caches(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear env-side reward state that is tied to the current motion episode.

        Contact-event foothold rewards latch world-space targets from the active
        motion/terrain pair.  Those targets are invalid after any normal motion
        reset or GPU motion-subset reload, so the command reset path owns the
        explicit cache invalidation.  Keep this generic to avoid importing
        reward classes into the command module.
        """
        if env_ids is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            env_ids_t = self._env_ids_to_tensor(env_ids)
            if env_ids_t.numel() == 0:
                return
            mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            mask[env_ids_t] = True
        for name in ("_foothold_actual_target_state", "_foothold_actual_v4_target_state"):
            state = getattr(self._env, name, None)
            reset = getattr(state, "reset", None)
            if callable(reset):
                reset(mask)
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.sidecar_contact_rewards import (
            reset_sidecar_contact_reward_state,
        )
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.keybody_rewards import (
            reset_anchor_xy_recovery_reward_state,
        )

        if env_ids is None:
            reset_sidecar_contact_reward_state(self._env, None)
        else:
            reset_sidecar_contact_reward_state(self._env, env_ids_t)
        if env_ids is None:
            reset_anchor_xy_recovery_reward_state(self._env, None)
        else:
            reset_anchor_xy_recovery_reward_state(self._env, env_ids_t)
        if hasattr(self._env, "_foothold_actual_clearance_cache"):
            delattr(self._env, "_foothold_actual_clearance_cache")
        if hasattr(self._env, "_foothold_actual_v4_clearance_cache"):
            delattr(self._env, "_foothold_actual_v4_clearance_cache")
