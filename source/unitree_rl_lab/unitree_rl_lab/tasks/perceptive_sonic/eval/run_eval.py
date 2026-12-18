"""Isaac-side rollout driver for general Teacher eval."""

from __future__ import annotations

import csv
import faulthandler
import json
import os
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

from unitree_rl_lab.tasks.perceptive_sonic.eval.metrics_core import (
    EpisodeMetricAccumulator,
    finalize_episode_row,
)
from unitree_rl_lab.tasks.perceptive_sonic.eval.results import aggregate
from unitree_rl_lab.tasks.perceptive_sonic.eval.contact_event_metrics import enable_eval_sidecar_if_available
from unitree_rl_lab.tasks.perceptive_sonic.eval.schedule import load_schedule
from unitree_rl_lab.tasks.perceptive_sonic.mdp.tracking_z import (
    snap_command_root_z_to_terrain,
    snap_robot_feet_clearance_to_terrain,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic.long_strip_compatibility import (
    DEFAULT_LONG_STRIP_SUBSET_DIR,
    LONG_STRIP_TERRAIN_NAMES,
    compatible_key_aliases,
    key_is_long_strip_compatible,
    load_long_strip_compatible_keys,
)
from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import (
    PECP_SONIC_TERRAIN_CFG,
    PECP_SONIC_UNSEEN_TERRAIN_CFG,
    PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG,
)


class ControlIntentAuditAccumulator:
    """Per-episode, non-invasive audit of KB control-intent usage.

    The policy exposes its last direct residual through
    ``get_last_forward_output``.  We intentionally only correlate scalar
    magnitudes here: intent is task-space 9-D while residual is joint-space
    12-D, so a vector cosine would have no physical meaning.
    """

    def __init__(self, num_envs: int, device: torch.device):
        self.n = torch.zeros(num_envs, device=device)
        self.sum_intent = torch.zeros(num_envs, device=device)
        self.sum_residual = torch.zeros(num_envs, device=device)
        self.sum_intent2 = torch.zeros(num_envs, device=device)
        self.sum_residual2 = torch.zeros(num_envs, device=device)
        self.sum_cross = torch.zeros(num_envs, device=device)
        self.sum_intent_vec = torch.zeros(num_envs, 9, device=device)
        self.flight_n = torch.zeros(num_envs, device=device)
        self.stance_n = torch.zeros(num_envs, device=device)
        self.flight_intent_norm = torch.zeros(num_envs, device=device)
        self.stance_intent_norm = torch.zeros(num_envs, device=device)

    @torch.no_grad()
    def observe(
        self,
        *,
        control_intent: torch.Tensor,
        residual: torch.Tensor,
        active: torch.Tensor,
        tcrs_contact: torch.Tensor | None = None,
    ) -> None:
        if control_intent.ndim != 2 or residual.ndim != 2:
            return
        x = torch.linalg.vector_norm(control_intent, dim=-1)
        y = torch.linalg.vector_norm(residual, dim=-1)
        mask = active.to(dtype=torch.bool)
        self.n += mask
        self.sum_intent += torch.where(mask, x, torch.zeros_like(x))
        self.sum_residual += torch.where(mask, y, torch.zeros_like(y))
        self.sum_intent2 += torch.where(mask, x.square(), torch.zeros_like(x))
        self.sum_residual2 += torch.where(mask, y.square(), torch.zeros_like(y))
        self.sum_cross += torch.where(mask, x * y, torch.zeros_like(x))
        if control_intent.shape[-1] == 9:
            self.sum_intent_vec += torch.where(mask[:, None], control_intent, torch.zeros_like(control_intent))
        if torch.is_tensor(tcrs_contact) and tcrs_contact.shape == (mask.shape[0], 2):
            flight = mask & (~tcrs_contact.bool()).any(dim=-1)
            stance = mask & tcrs_contact.bool().all(dim=-1)
            self.flight_n += flight
            self.stance_n += stance
            self.flight_intent_norm += torch.where(flight, x, torch.zeros_like(x))
            self.stance_intent_norm += torch.where(stance, x, torch.zeros_like(x))

    def episode_fields(self, env_id: int) -> dict[str, float]:
        n = self.n[env_id].clamp_min(1.0)
        mx = self.sum_intent[env_id] / n
        my = self.sum_residual[env_id] / n
        vx = (self.sum_intent2[env_id] / n - mx.square()).clamp_min(0.0)
        vy = (self.sum_residual2[env_id] / n - my.square()).clamp_min(0.0)
        cov = self.sum_cross[env_id] / n - mx * my
        denom = (vx * vy).sqrt()
        corr = torch.where(denom > 1.0e-8, cov / denom, torch.zeros_like(denom))
        # Residual magnitude lives in ``ResidualSonicDiagAccumulator`` so it
        # still populates when ``control_intent`` is absent from actor obs
        # (PosTrack Teacher dumps). This accumulator only owns intent fields.
        fields = {
            "mean_control_intent_norm": float(mx.item()),
            "control_intent_delta_a_norm_corr": float(corr.clamp(-1.0, 1.0).item()),
            "mean_control_intent_norm_flight": float(
                (self.flight_intent_norm[env_id] / self.flight_n[env_id].clamp_min(1.0)).item()
            ),
            "mean_control_intent_norm_double_stance": float(
                (self.stance_intent_norm[env_id] / self.stance_n[env_id].clamp_min(1.0)).item()
            ),
        }
        if self.sum_intent_vec.shape[-1] == 9:
            names = (
                "pelvis_dx", "pelvis_dy", "pelvis_dz",
                "sole_l_dx", "sole_l_dy", "sole_l_dz",
                "sole_r_dx", "sole_r_dy", "sole_r_dz",
            )
            mean_vec = self.sum_intent_vec[env_id] / n
            fields.update({f"mean_control_intent_{name}": float(value.item()) for name, value in zip(names, mean_vec)})
        return fields


def intervene_control_intent(
    flat_obs: torch.Tensor,
    perceptive_obs_cfg: dict,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply a deterministic actor-input intervention to flattened teacher obs.

    This is deliberately after runner observation assembly and before policy
    normalization, so it changes precisely the policy's control-intent input.
    Critic/reward targets and the simulator state are untouched.
    """
    if mode == "normal":
        from rsl_rl.modules.perceptive_sonic_teacher.utils import unflatten_perceptive_obs

        return flat_obs, unflatten_perceptive_obs(flat_obs, perceptive_obs_cfg).get("control_intent")

    from rsl_rl.modules.perceptive_sonic_teacher.utils import (
        flatten_perceptive_obs,
        unflatten_perceptive_obs,
    )

    obs_dict = unflatten_perceptive_obs(flat_obs, perceptive_obs_cfg)
    intent = obs_dict.get("control_intent")
    if intent is None:
        raise RuntimeError(
            "--control_intent_mode requires a teacher policy with a control_intent observation group"
        )
    original_intent = intent
    if mode == "zero":
        obs_dict["control_intent"] = torch.zeros_like(intent)
    elif mode == "permuted":
        # Cyclic roll is deterministic across calls and keeps the batch intent
        # marginal unchanged. It is preferable to a fresh random permutation,
        # which would make recurrent-policy comparisons needlessly noisy.
        obs_dict["control_intent"] = torch.roll(intent, shifts=1, dims=0)
    else:
        raise ValueError(f"Unknown control intent intervention mode: {mode}")
    return flatten_perceptive_obs(obs_dict, perceptive_obs_cfg), original_intent


def column_type_names(num_cols: int, terrain_generator_cfg=None) -> list[str]:
    cfg = terrain_generator_cfg or PECP_SONIC_TERRAIN_CFG
    mixed_names = getattr(cfg, "column_type_names", None)
    if callable(mixed_names):
        names = list(mixed_names())
        if len(names) != int(num_cols):
            raise ValueError(
                "Mixed terrain column-name contract disagrees with origin table: "
                f"names={len(names)}, origins={num_cols}"
            )
        return names
    names = list(cfg.sub_terrains.keys())
    proportions = np.array(
        [cfg.sub_terrains[n].proportion for n in names], dtype=np.float64
    )
    proportions /= proportions.sum()
    cdf = np.cumsum(proportions)
    out: list[str] = []
    for index in range(num_cols):
        sub_index = int(np.min(np.where(index / num_cols + 0.001 < cdf)[0]))
        out.append(names[sub_index])
    return out


def columns_by_name(col_names: list[str]) -> dict[str, list[int]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for col, name in enumerate(col_names):
        buckets[name].append(col)
    return dict(buckets)


def assign_episode_terrains(
    base,
    specs: list,
    name_to_cols: dict[str, list[int]],
    num_envs: int,
) -> None:
    """Pin each env to its own (level, terrain-type) — training-style large-batch eval.

    Specs may mix terrain names/levels in one batch.  The concrete terrain column
    and spawn offset come from the schedule, so assignment is independent of
    batch size and ordering.
    """
    terrain = base.scene.terrain
    if getattr(terrain, "terrain_levels", None) is None:
        return
    origins = terrain.terrain_origins
    n_rows, n_cols = int(origins.shape[0]), int(origins.shape[1])
    device = terrain.env_origins.device
    n_real = len(specs)

    levels = torch.zeros(num_envs, device=device, dtype=torch.long)
    types = torch.zeros(num_envs, device=device, dtype=torch.long)
    ox = torch.zeros(num_envs, device=device, dtype=terrain.env_origins.dtype)
    oy = torch.zeros_like(ox)

    for i, spec in enumerate(specs):
        cols = name_to_cols[spec.terrain_name]
        ttype = int(cols[int(spec.terrain_variant) % len(cols)])
        level = int(np.clip(int(spec.terrain_level), 0, max(0, n_rows - 1)))
        levels[i] = level
        types[i] = int(np.clip(ttype, 0, max(0, n_cols - 1)))
        offset = tuple(getattr(spec, "spawn_offset_xy", (0.0, 0.0)))
        ox[i], oy[i] = float(offset[0]), float(offset[1])

    if n_real > 0 and n_real < num_envs:
        levels[n_real:] = levels[n_real - 1]
        types[n_real:] = types[n_real - 1]

    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = types
    terrain.env_origins[:] = origins[levels, types]
    terrain.env_origins[:, 0] += ox
    terrain.env_origins[:, 1] += oy
    base.scene.env_origins[:] = terrain.env_origins


def assign_motions(cmd, motion_ids: torch.Tensor, start_steps: torch.Tensor) -> None:
    cmd.motion_ids[:] = motion_ids.to(dtype=torch.long, device=cmd.motion_ids.device)
    totals = cmd.motion_lib.get_motion_num_steps(cmd.motion_ids)
    starts = start_steps.to(dtype=torch.long, device=cmd.motion_start_time_steps.device)
    invalid = (starts < 0) | (starts >= (totals - 1).clamp(min=1))
    if bool(invalid.any()):
        bad = torch.where(invalid)[0][:8].tolist()
        details = [(i, int(starts[i].item()), int(totals[i].item())) for i in bad]
        raise ValueError(f"Invalid motion start steps (env, start, total): {details}")
    cmd.motion_start_time_steps[:] = starts
    cmd.time_steps.zero_()
    cmd.motion_num_steps = totals
    if hasattr(cmd, "future_motion_ids") and hasattr(cmd, "num_future_frames"):
        cmd.future_motion_ids = cmd.motion_ids.repeat_interleave(cmd.num_future_frames)
    if hasattr(cmd, "smpl_future_motion_ids") and hasattr(cmd, "smpl_num_future_frames"):
        cmd.smpl_future_motion_ids = cmd.motion_ids.repeat_interleave(cmd.smpl_num_future_frames)


def map_joints(cmd, joint_pos, joint_vel):
    if not getattr(cmd, "has_dof_mismatch", False):
        return joint_pos, joint_vel
    full_pos = torch.zeros(cmd.num_envs, cmd.robot.num_joints, device=cmd.device, dtype=joint_pos.dtype)
    full_vel = torch.zeros_like(full_pos)
    full_pos[:, cmd.body_joint_indices] = joint_pos
    full_vel[:, cmd.body_joint_indices] = joint_vel
    if hasattr(cmd, "extra_joint_indices") and hasattr(cmd, "extra_default_positions"):
        full_pos[:, cmd.extra_joint_indices] = cmd.extra_default_positions
        if hasattr(cmd, "extra_default_velocities"):
            full_vel[:, cmd.extra_joint_indices] = cmd.extra_default_velocities
    return full_pos, full_vel


def park_inactive_envs(cmd, n_active: int) -> None:
    """Lift padded / unused envs far above the mesh so PhysX won't hang on leftovers."""
    n = int(cmd.num_envs)
    if n_active >= n:
        return
    pad = torch.arange(n_active, n, device=cmd.device, dtype=torch.long)
    # Keep padding in a compact 2-D grid.  A previous 1-D layout put the last
    # env several kilometres away for 4k-env eval and made PhysX rebuild an
    # enormous broadphase during the partially filled final batch.
    local = pad - n_active
    grid_cols = 64
    root = cmd.robot.data.root_state_w.clone()
    root[pad, 0] = 400.0 + (local % grid_cols).float() * 2.0
    root[pad, 1] = 200.0 + torch.div(local, grid_cols, rounding_mode="floor").float() * 2.0
    root[pad, 2] = 30.0
    root[pad, 7:13] = 0.0
    # Isaac Lab expects root_state shaped (len(env_ids), 13), not (num_envs, 13).
    cmd.robot.write_root_state_to_sim(root[pad], env_ids=pad)


def seed_robots(env, cmd, n_active: int | None = None) -> None:
    """Place robots at scheduled motion + pinned terrain (record-path spawn contract).

    Batched eval does ``env.reset()`` then rewrites ``env_origins`` / motion ids.
    Writing ``body_pos_w`` under a *stale* RSI XY anchor (or skipping finalize)
    leaves ACCAD zero-DoF carriers with feet in the mesh. Match the Gate-1
    record fix: unrebased write → ``_finalize_reset_geometry`` → robot-foot lift.
    """
    env_ids = torch.arange(cmd.num_envs, device=cmd.device, dtype=torch.long)
    # Parent resample layout: motion_local + env_origins (no RSI subtract yet).
    was_active = bool(getattr(cmd, "_rsi_xy_rebase_active", False))
    if hasattr(cmd, "_rsi_xy_rebase_active"):
        cmd._rsi_xy_rebase_active = False
    try:
        jp, jv = map_joints(cmd, cmd.joint_pos, cmd.joint_vel)
        cmd.robot.write_joint_state_to_sim(jp, jv)
        cmd.robot.write_root_state_to_sim(
            torch.cat(
                [
                    cmd.body_pos_w[:, 0],
                    cmd.body_quat_w[:, 0],
                    cmd.body_lin_vel_w[:, 0],
                    cmd.body_ang_vel_w[:, 0],
                ],
                dim=-1,
            )
        )
        env.scene.write_data_to_sim()
        env.sim.forward()
    finally:
        if hasattr(cmd, "_rsi_xy_rebase_active"):
            cmd._rsi_xy_rebase_active = was_active

    finalize = getattr(cmd, "_finalize_reset_geometry", None)
    if callable(finalize):
        if hasattr(cmd, "_tcrs_geometry_finalized"):
            cmd._tcrs_geometry_finalized[env_ids] = False
        finalize(env_ids)
    else:
        snap_command_root_z_to_terrain(cmd, env_ids)

    # ACCAD / zero-DoF: ankle frames sit above the collision sole; force robot FK lift.
    try:
        snap_robot_feet_clearance_to_terrain(cmd, env_ids, clearance_offset=0.06)
    except Exception as exc:
        print(f"[eval] WARN robot-foot Z resnap failed: {exc}", flush=True)

    if n_active is not None:
        park_inactive_envs(cmd, int(n_active))
    env.scene.write_data_to_sim()
    env.sim.forward()
    # Refresh lazy articulation/sensor buffers before path alignment and the
    # first policy observation are computed.
    env.scene.update(dt=0.0)


def reset_observation_history(env) -> dict:
    """Clear reset-time observations and seed every history with scheduled state."""
    env.observation_manager.reset()
    return env.observation_manager.compute(update_history=True)


def rollout_quotas(
    cmd, specs: list, max_steps: int | None, *, full_motion_clip: bool = False,
) -> torch.Tensor:
    """Resolve horizons without allowing TrackingCommand to auto-resample.

    GEAR-SONIC resamples as soon as ``start + time >= total``.  Therefore the
    largest safe number of environment steps is ``total - start - 1``.
    """
    totals = cmd.motion_lib.get_motion_num_steps(cmd.motion_ids).to(dtype=torch.long)
    n_specs = len(specs)
    if n_specs == 0:
        raise ValueError("Cannot resolve rollout quotas for an empty batch")
    starts = torch.as_tensor(
        [int(spec.motion_start_step) for spec in specs],
        device=totals.device,
        dtype=torch.long,
    )
    requested = (
        totals[:n_specs] - starts
        if full_motion_clip
        else torch.as_tensor(
            [500 if spec.episode_steps is None else int(spec.episode_steps) for spec in specs],
            device=totals.device,
            dtype=torch.long,
        )
    )
    if bool((requested <= 0).any()):
        raise ValueError("episode_steps must be positive")
    real_totals = totals[:n_specs]
    invalid = (real_totals < 2) | (starts < 0) | (starts >= real_totals - 1)
    if bool(invalid.any()):
        bad = torch.where(invalid)[0][:8].tolist()
        details = [
            (i, int(starts[i].item()), int(real_totals[i].item())) for i in bad
        ]
        raise ValueError(f"Invalid motion horizons (env, start, total): {details}")
    if full_motion_clip and max_steps is not None:
        raise ValueError("full_motion_clip cannot be combined with max_steps")
    if max_steps is not None:
        if int(max_steps) <= 0:
            raise ValueError(f"runtime cap must be positive, got {max_steps}")
        requested.clamp_(max=int(max_steps))
    quotas = torch.minimum(requested, real_totals - starts - 1)
    if n_specs == int(totals.numel()):
        return quotas
    out = torch.empty_like(totals)
    out[:n_specs] = quotas
    out[n_specs:] = quotas[-1]
    return out


def extract_timeouts(infos, dones: torch.Tensor) -> torch.Tensor:
    if isinstance(infos, dict):
        for key in ("time_outs", "timeouts"):
            if key in infos and torch.is_tensor(infos[key]):
                return infos[key].bool().view(-1)
        for nest in ("observations", "log"):
            sub = infos.get(nest)
            if isinstance(sub, dict):
                for key in ("time_outs", "timeouts"):
                    if key in sub and torch.is_tensor(sub[key]):
                        return sub[key].bool().view(-1)
    return torch.zeros_like(dones, dtype=torch.bool)


def resolve_motion_local_ids(cmd, keys_wanted: list[str]) -> dict[str, int]:
    catalog = [str(k) for k in getattr(cmd.motion_lib, "_motion_data_keys", [])]
    cat_index = {k: i for i, k in enumerate(catalog)}
    sample_idxes, resolved = [], []
    for wk in keys_wanted:
        if wk in cat_index:
            sample_idxes.append(cat_index[wk])
            resolved.append(wk)
            continue
        # Prefer basename / suffix exact before loose substring (avoids A001 vs A001_M).
        exact = [i for i, k in enumerate(catalog) if k == wk or k.endswith("/" + wk) or k.split("/")[-1] == wk]
        if len(exact) == 1:
            sample_idxes.append(exact[0])
            resolved.append(catalog[exact[0]])
            continue
        matches = [i for i, k in enumerate(catalog) if k.endswith(wk) or wk in k]
        if not matches:
            raise ValueError(f"motion key not in catalog: {wk!r}")
        if len(matches) > 1:
            exact = [i for i in matches if catalog[i].split("/")[-1] == wk]
            if len(exact) == 1:
                matches = exact
            else:
                raise ValueError(f"ambiguous motion key {wk!r} matches={[catalog[i] for i in matches[:8]]}")
        sample_idxes.append(matches[0])
        resolved.append(catalog[matches[0]])
    uniq_idx, seen = [], set()
    for i, k in zip(sample_idxes, resolved):
        if k in seen:
            continue
        seen.add(k)
        uniq_idx.append(i)
    idx_t = torch.tensor(uniq_idx, dtype=torch.long, device=cmd.motion_lib._device)
    cmd.motion_lib.load_motions(
        random_sample=False,
        num_motions_to_load=len(uniq_idx),
        _override_sample_idxes=idx_t,
    )
    # ``load_motions`` is deliberately called directly here so a schedule can
    # pin an exact catalog subset.  Unlike the normal training reload path it
    # does not pass through ``resample_family_weighted_motion_batch``; refresh
    # every auxiliary buffer indexed by *batch-local* motion id before an eval
    # episode is assigned.  In particular, a 256-motion initial load followed
    # by a 406-motion schedule subset otherwise leaves
    # ``reference_contact_events.frame_offsets`` at length 257 while
    # ``cmd.motion_ids`` legitimately reaches 405.  The first sidecar reward
    # then faults asynchronously on CUDA with an unrelated RayCaster frame in
    # the traceback.
    refresh_strip = getattr(cmd, "_refresh_long_strip_motion_subset", None)
    if callable(refresh_strip):
        refresh_strip()
    refresh_sidecar = getattr(cmd, "_refresh_reference_contact_event_batch", None)
    if callable(refresh_sidecar):
        refresh_sidecar()
    reset_contact_caches = getattr(cmd, "_reset_contact_event_reward_caches", None)
    if callable(reset_contact_caches):
        reset_contact_caches()

    curr = [str(k) for k in getattr(cmd.motion_lib, "curr_motion_keys", [])]
    # Fail synchronously, before physics starts, if a future direct-reload path
    # forgets to refresh the sidecar cache again.
    sidecar = getattr(cmd, "reference_contact_events", None)
    frame_offsets = getattr(sidecar, "frame_offsets", None)
    if frame_offsets is not None:
        sidecar_n = int(frame_offsets.numel()) - 1
        if sidecar_n != len(curr):
            raise RuntimeError(
                "reference-contact sidecar batch does not match direct eval "
                f"motion reload: sidecar={sidecar_n}, loaded={len(curr)}"
            )
        print(
            f"[eval] refreshed motion-indexed sidecars: loaded={len(curr)}",
            flush=True,
        )
    key_to_local = {k: i for i, k in enumerate(curr)}
    out: dict[str, int] = {}
    for want, res in zip(keys_wanted, resolved):
        if res in key_to_local:
            out[want] = key_to_local[res]
            continue
        for ck, li in key_to_local.items():
            if ck.endswith(res) or res in ck:
                out[want] = li
                break
        else:
            raise RuntimeError(f"failed to map {want} after reload")
    return out


def disable_dr(env_cfg) -> None:
    if not hasattr(env_cfg, "events"):
        return
    for name in ("physics_material", "add_joint_default_pos", "base_com", "randomize_rigid_body_mass"):
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None


# Sidecar contact rewards need reference_contact_events_manifest; ACCAD libs lack it.
# PosTrack Teacher policy does not consume contact_event obs — safe to drop for ACCAD eval.
_SIDECAR_CONTACT_REWARD_TERMS = (
    "foot_stance_support",
    # Zero-weight diagnostic gate still calls ``reference_contact_mask``.
    # It must be removed with the other sidecar terms for SMPL-only motion
    # libraries, which do not ship a contact-event manifest.
    "foot_ref_stance_gate",
    "illegal_out_of_window",
    "contact_duration_shortfall",
    "extra_contact_rising_edge",
    "unsupported_touchdown",
)


def _should_disable_reference_contact_for_eval() -> bool:
    """ACCAD / SMPL OOD eval, or explicit override."""
    flag = str(os.environ.get("PERCEPTIVE_SONIC_DISABLE_REFERENCE_CONTACT", "")).strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    encoder = str(os.environ.get("PERCEPTIVE_SONIC_MOTION_ENCODER", "")).strip().lower()
    return encoder == "smpl"


def disable_reference_contact_sidecar_for_eval(env_cfg) -> None:
    """Drop contact-event sidecar hard deps for eval (ACCAD lacks manifests).

    Does not change Teacher network inputs. Only clears reward/command terms that
    load ``reference_contact_events_manifest_v1.json`` at env construction.
    """
    if not _should_disable_reference_contact_for_eval():
        return
    motion = getattr(getattr(env_cfg, "commands", None), "motion", None)
    if motion is not None and hasattr(motion, "reference_contact_events_manifest"):
        motion.reference_contact_events_manifest = None
    rewards = getattr(env_cfg, "rewards", None)
    cleared: list[str] = []
    if rewards is not None:
        for name in _SIDECAR_CONTACT_REWARD_TERMS:
            if hasattr(rewards, name) and getattr(rewards, name) is not None:
                setattr(rewards, name, None)
                cleared.append(name)
    print(
        "[eval] disabled reference-contact sidecar "
        f"(encoder={os.environ.get('PERCEPTIVE_SONIC_MOTION_ENCODER', '<unset>')}; "
        f"cleared_rewards={cleared or ['<none>']})",
        flush=True,
    )


_EVAL_OBS_GROUPS = (
    "policy",
    "proprio_seq",
    "motion_ref",
    "perception",
    "teacher_perception",
    "foot_scans",
    "contact_predictor_proprio",
    "contact_predictor_aux",
    "contact_event",
    "critic",
)


def apply_terrain_pack(
    env_cfg, pack: str, *, schedule_terrain_names: set[str] | None = None
) -> None:
    """Swap the eval mesh. ``unseen`` adds random-rise stairs (OOD vs train PECP)."""
    pack = str(pack or "pecp").strip().lower()
    if pack in ("", "pecp", "train"):
        return
    if pack not in ("unseen", "unseen_terrain"):
        raise ValueError(f"Unknown terrain_pack {pack!r}; expected 'pecp' or 'unseen'")
    terrain = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    if terrain is None:
        raise RuntimeError("env_cfg.scene.terrain is missing; cannot apply unseen terrain pack")
    # v8n8 is a frozen historical schedule whose obstacle cell is named
    # ``discrete_obstacles``.  New/default PECP uses ``scattered_boxes``;
    # select the exact legacy eval-only pack rather than aliasing one geometry
    # to the other and corrupting historical comparisons.
    if schedule_terrain_names is not None and "discrete_obstacles" in schedule_terrain_names:
        terrain.terrain_generator = PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG
        print("[eval] terrain pack=unseen with legacy discrete_obstacles geometry", flush=True)
    else:
        terrain.terrain_generator = PECP_SONIC_UNSEEN_TERRAIN_CFG
    if terrain.terrain_generator is not None:
        terrain.terrain_generator.curriculum = True


# Formal cross-eval hard-fail contract: only fall-like kills (anchor_ori /
# bad_orientation). Soft XY drift and path-progress stalls must not veto success
# just because a train cfg opted into them — otherwise pathprog-trained and
# pathprog=null runs are not comparable on the same schedule.
_EVAL_FORCE_DISABLED_TERMINATIONS = (
    "anchor_pos_xy_persistent_drift",
    "persistent_path_no_progress",
)


def prepare_eval_env_cfg(env_cfg) -> None:
    """Shared clean-eval cfg: no DR, no obs corruption, no scanner debug vis.

    Also forces soft tracking kills off for formal schedules:

    * ``terminations.anchor_pos_xy_persistent_drift = None``
    * ``terminations.persistent_path_no_progress = None`` (eval-side pathprog)

    even if the train cfg re-enabled them.
    """
    disable_dr(env_cfg)
    if enable_eval_sidecar_if_available(env_cfg, disabled=_should_disable_reference_contact_for_eval()):
        print("[eval] enabled available reference-contact sidecar for contact_events diagnostics", flush=True)
    disable_reference_contact_sidecar_for_eval(env_cfg)
    terminations = getattr(env_cfg, "terminations", None)
    cleared_terms: list[str] = []
    if terminations is not None:
        for name in _EVAL_FORCE_DISABLED_TERMINATIONS:
            if hasattr(terminations, name) and getattr(terminations, name) is not None:
                setattr(terminations, name, None)
                cleared_terms.append(name)
            elif hasattr(terminations, name):
                # Keep explicit None even when already unset (idempotent).
                setattr(terminations, name, None)
    if cleared_terms:
        print(
            "[eval] disabled train-opt-in terminations for formal contract: "
            f"{cleared_terms}",
            flush=True,
        )
    observations = getattr(env_cfg, "observations", None)
    if observations is not None:
        for grp in _EVAL_OBS_GROUPS:
            g = getattr(observations, grp, None)
            if g is not None and hasattr(g, "enable_corruption"):
                g.enable_corruption = False
    scene = getattr(env_cfg, "scene", None)
    if scene is None:
        return
    for name in ("height_scanner", "left_height_scanner", "right_height_scanner"):
        sens = getattr(scene, name, None)
        if sens is not None and hasattr(sens, "debug_vis"):
            sens.debug_vis = False


def _is_student_task(task: str) -> bool:
    t = str(task)
    return "Student" in t or "Depth-Student" in t


def _peek_student_ppo_onpolicy(checkpoint: str | None, task: str) -> bool:
    """True when Student ckpt/task is pure-PPO (TeacherOnPolicy + ActorCritic).

    DAgger DistillRunner hard-codes ``PerceptiveSonicStudentPolicy`` and cannot
    load PPO ``PerceptiveSonicStudentActorCritic`` dumps.
    """
    task_s = str(task)
    if "PPO" in task_s:
        return True
    if not checkpoint:
        return False
    agent_yaml = os.path.join(os.path.dirname(os.path.abspath(str(checkpoint))), "params", "agent.yaml")
    if not os.path.isfile(agent_yaml):
        return False
    try:
        import yaml

        with open(agent_yaml, "r", encoding="utf-8") as f:
            dump = yaml.safe_load(f) or {}
    except Exception:
        return False
    class_name = str(dump.get("class_name") or "")
    policy = dump.get("policy") if isinstance(dump.get("policy"), dict) else {}
    policy_class = str(policy.get("class_name") or "")
    return (
        class_name == "PerceptiveSonicTeacherOnPolicyRunner"
        or policy_class == "PerceptiveSonicStudentActorCritic"
    )


def run_eval(args_cli, *, parse_env_cfg, parse_rsl_rl_cfg, retrieve_file_path, get_checkpoint_path) -> str:
    """Execute eval; returns out_dir. Caller owns AppLauncher lifecycle."""
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import (
        PerceptiveSonicStudentDistillRunner,
        PerceptiveSonicTeacherOnPolicyRunner,
    )
    from rsl_rl.runners.on_policy_runner import OnPolicyRunner

    import isaaclab_tasks  # noqa: F401
    import unitree_rl_lab.tasks  # noqa: F401

    from unitree_rl_lab.tasks.perceptive_sonic.eval import metrics_core as mc

    if not args_cli.schedule:
        raise SystemExit("--schedule is required for --mode eval")
    full_motion_clip = bool(getattr(args_cli, "full_motion_clip", False))
    if full_motion_clip and args_cli.max_steps is not None:
        raise ValueError("--full_motion_clip cannot be combined with --max_steps")
    specs = load_schedule(args_cli.schedule)
    if not specs:
        raise ValueError("Evaluation schedule contains no episodes.")
    schedule_seeds = {int(s.seed) for s in specs}
    if len(schedule_seeds) != 1:
        raise ValueError(
            "Vectorized deterministic eval currently requires one shared schedule seed; "
            f"got {sorted(schedule_seeds)}. Split the schedule by seed."
        )
    schedule_seed = next(iter(schedule_seeds))
    legacy_horizons = sum(s.episode_steps is None for s in specs)
    if legacy_horizons:
        print(
            f"[eval] WARN {legacy_horizons} legacy episodes lack episode_steps; "
            "using a 500-step safe cap. Regenerate the schedule for immutable horizons."
        )
    if full_motion_clip:
        print("[eval] horizon=full_motion_clip; schedule episode_steps caps ignored", flush=True)
    if args_cli.max_steps is not None:
        print("[eval] WARN --max_steps caps schedule horizons and changes episode identity.")
    print(f"[eval] schedule={args_cli.schedule} episodes={len(specs)}")

    student_mode = _is_student_task(args_cli.task)
    # Resolve checkpoint early so PPO Student dumps route to OnPolicy runner.
    if args_cli.checkpoint:
        early_resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        early_resume_path = None
    ppo_student = student_mode and _peek_student_ppo_onpolicy(early_resume_path, args_cli.task)
    use_distill = student_mode and not ppo_student
    PolicyRunner = (
        PerceptiveSonicStudentDistillRunner if use_distill else PerceptiveSonicTeacherOnPolicyRunner
    )
    print(
        f"[eval] policy_runner="
        f"{'StudentDistill' if use_distill else 'TeacherOnPolicy'}"
        f"{' (PPO Student)' if ppo_student else ''}"
    )

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="eval_env_cfg_entry_point",
    )
    env_cfg.seed = schedule_seed
    terrain_gen = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    terrain_gen = getattr(terrain_gen, "terrain_generator", None)
    if terrain_gen is not None:
        terrain_gen.seed = schedule_seed
    np.random.seed(schedule_seed)
    torch.manual_seed(schedule_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(schedule_seed)
    prepare_eval_env_cfg(env_cfg)
    apply_terrain_pack(
        env_cfg,
        getattr(args_cli, "terrain_pack", "pecp"),
        schedule_terrain_names={spec.terrain_name for spec in specs},
    )
    from .obstacle_probe import apply_obstacle_probe
    obstacle_probe_meta = apply_obstacle_probe(
        env_cfg, str(getattr(args_cli, "obstacle_probe", "") or ""),
        {spec.terrain_name for spec in specs}, schedule_seed,
    )
    if obstacle_probe_meta:
        print(f"[eval] DIAGNOSTIC obstacle pack: {obstacle_probe_meta}", flush=True)
    # Long 1.2 m courses require a lateral-compatible subset (v8 …_0p5m or
    # v7 …_0p6m; ``subset_dir=auto`` picks whichever the motion root ships).
    # Validate the immutable schedule before allocating Isaac, then enable the
    # same reset-time guard used by training.
    long_specs = [spec for spec in specs if spec.terrain_name in LONG_STRIP_TERRAIN_NAMES]
    if long_specs:
        motion_root = os.environ.get("PERCEPTIVE_SONIC_MOTION_LIBS", "").strip()
        if not motion_root:
            motion_cfg = getattr(getattr(env_cfg, "commands", None), "motion", None)
            motion_lib_cfg = getattr(motion_cfg, "motion_lib_cfg", {}) if motion_cfg is not None else {}
            configured = motion_lib_cfg.get("motion_file") if isinstance(motion_lib_cfg, dict) else None
            if isinstance(configured, (list, tuple)):
                if len(configured) != 1:
                    raise ValueError("long-strip eval requires one explicit motion library root")
                configured = configured[0]
            motion_root = str(configured or "")
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic.long_strip_compatibility import (
            resolve_long_strip_subset_dir,
        )

        subset_dir = DEFAULT_LONG_STRIP_SUBSET_DIR
        resolved_subset = resolve_long_strip_subset_dir(motion_root, subset_dir)
        compatible = load_long_strip_compatible_keys(
            motion_root, subset_dir=subset_dir
        )
        compatible_aliases = compatible_key_aliases(compatible)
        invalid = [
            spec.motion_key for spec in long_specs
            if not key_is_long_strip_compatible(spec.motion_key, compatible_aliases)
        ]
        if invalid:
            raise ValueError(
                "long-strip schedule contains motions outside the catalog's "
                f"long-strip subset (subset_dir={subset_dir!r}→{resolved_subset!r}): "
                f"{invalid[:5]} ({len(invalid)}/{len(long_specs)} episodes)"
            )
        # Eval later pins the schedule's exact motion ids after this mandatory
        # warm-up ``env.reset()``.  Do not resample the warm-up state through
        # the training-only long-strip selector: it has no schedule terrain
        # binding yet, while the validation above is already the strict
        # compatibility contract for every recorded long-strip episode.
        env_cfg.commands.motion.long_strip_motion_sampling = {"enabled": False}
        print(
            f"[eval] long-strip compatibility: {len(long_specs)} episodes, "
            f"subset={resolved_subset}",
            flush=True,
        )
    if student_mode:
        if (getattr(env_cfg.scene, "camera", None) is None
                and getattr(env_cfg, "_paper_depth_input_condition", "normal") not in
                ("blind_constant_trained", "depth_zero_failure")):
            raise RuntimeError(
                f"Student task {args_cli.task!r} eval cfg has no depth camera "
                "(scene.camera is None)."
            )
        if getattr(env_cfg.observations, "perception", None) is None:
            raise RuntimeError(
                f"Student task {args_cli.task!r} eval cfg missing observations.perception."
            )
    n_unique = len({s.motion_key for s in specs})
    if args_cli.max_num_load_motions is not None:
        env_cfg.commands.motion.max_num_load_motions = int(args_cli.max_num_load_motions)
    else:
        env_cfg.commands.motion.max_num_load_motions = max(int(args_cli.num_envs), n_unique, 128)

    agent_cfg = parse_rsl_rl_cfg(args_cli.task, args_cli)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if early_resume_path is not None:
        resume_path = early_resume_path
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    run_dir = os.path.dirname(resume_path)
    agent_yaml = os.path.join(run_dir, "params", "agent.yaml")
    if student_mode:
        from unitree_rl_lab.tasks.perceptive_sonic.agents.teacher_checkpoint import (
            load_agent_dict_from_run,
            overlay_algorithm_cfg_from_run,
            overlay_policy_cfg_from_run,
        )
        from unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg import (
            PerceptiveSonicObservationsCfg,
        )

        # PPO Student dumps use TeacherOnPolicyRunner + ActorCritic; overlay both
        # policy and algorithm (TripleGAE terms) like Teacher eval. DAgger dumps
        # only need policy + frozen Teacher oracle pins.
        overlay_role = "Teacher" if ppo_student else "Student"
        applied = overlay_policy_cfg_from_run(agent_cfg, run_dir, role=overlay_role)
        # Historical Tok10 runs recorded temporal=True, but the old distill
        # runner dropped that option and trained a channel-stacked CNN. Infer
        # this unambiguous legacy layout from weights, without editing its dump.
        if bool(getattr(agent_cfg.policy, "depth_temporal_attention", False)):
            payload = torch.load(resume_path, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", {})
            first_conv = state.get("student_module.depth_encoder.cnn.0.weight")
            has_temporal = any(
                "depth_encoder.temporal_attn." in key or "depth_encoder.time_pos_embed" in key
                for key in state
            )
            if first_conv is not None and first_conv.ndim == 4 and first_conv.shape[1] > 1 and not has_temporal:
                agent_cfg.policy.depth_temporal_attention = False
                agent_cfg.policy.depth_in_channels = int(first_conv.shape[1])
                print(f"[eval] Legacy checkpoint: stacked depth CNN T={first_conv.shape[1]}; temporal_attention=False")
            del payload, state, first_conv
        applied_alg: list[str] = []
        if ppo_student:
            applied_alg = overlay_algorithm_cfg_from_run(agent_cfg, run_dir, role="Teacher")
        print(
            f"[eval] Overlaid Student {'PPO ' if ppo_student else ''}policy from "
            f"{run_dir}/params/agent.yaml "
            f"({len(applied)} policy / {len(applied_alg)} algorithm fields: "
            f"{', '.join(applied[:8])}{'…' if len(applied) > 8 else ''})"
        )
        if use_distill:
            # DistillRunner still constructs the frozen Teacher oracle at init.
            # Prefer the Teacher pin recorded in this Student run dump over gym
            # defaults (which may point at purged historical ckpts).
            try:
                student_agent = load_agent_dict_from_run(run_dir)
            except FileNotFoundError:
                student_agent = {}
            dump_teacher_ckpt = student_agent.get("teacher_checkpoint")
            dump_teacher_run = student_agent.get("teacher_run_dir")
            if isinstance(dump_teacher_ckpt, str) and dump_teacher_ckpt.strip():
                agent_cfg.teacher_checkpoint = dump_teacher_ckpt.strip()
                print(f"[eval] Student dump teacher_checkpoint → {agent_cfg.teacher_checkpoint}")
            if isinstance(dump_teacher_run, str) and dump_teacher_run.strip():
                agent_cfg.teacher_run_dir = dump_teacher_run.strip()
                print(f"[eval] Student dump teacher_run_dir → {agent_cfg.teacher_run_dir}")
        # Keep deployable env motion_ref group aligned with dumped tokenizer layout.
        # (Process-level MOTION_ENCODER may differ from what this Student was trained with.)
        mr_names = list(getattr(agent_cfg.policy, "motion_ref_names", []) or [])
        mr_set = set(mr_names)
        if "command_multi_future_nonflat" in mr_set and "smpl_joints_multi_future_local_nonflat" not in mr_set:
            env_cfg.observations.motion_ref = PerceptiveSonicObservationsCfg.MotionRefG1Cfg()
            env_cfg.observations.motion_ref.enable_corruption = False
            print("[eval] Forced env observations.motion_ref → MotionRefG1Cfg (matches Student dump)")
        elif "smpl_joints_multi_future_local_nonflat" in mr_set:
            env_cfg.observations.motion_ref = PerceptiveSonicObservationsCfg.MotionRefSmplCfg()
            env_cfg.observations.motion_ref.enable_corruption = False
            print("[eval] Forced env observations.motion_ref → MotionRefSmplCfg (matches Student dump)")
    elif os.path.isfile(agent_yaml):
        # Ablations (e.g. trunk_input / a_sonic_history_length) live only in the
        # run dump; gym defaults would build the wrong adaptor and fail load.
        from unitree_rl_lab.tasks.perceptive_sonic.agents.teacher_checkpoint import (
            overlay_algorithm_cfg_from_run,
            overlay_policy_cfg_from_run,
        )

        applied_pol = overlay_policy_cfg_from_run(agent_cfg, run_dir, role="Teacher")
        applied_alg = overlay_algorithm_cfg_from_run(agent_cfg, run_dir, role="Teacher")
        print(
            f"[eval] Overlaid Teacher agent.yaml ({len(applied_pol)} policy / "
            f"{len(applied_alg)} algorithm fields: "
            f"{', '.join(applied_pol[:8])}{'…' if len(applied_pol) > 8 else ''})"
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
            print("[eval] ACCAD/SMPL: motion_ref_names + encoder_sample_probs → smpl")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args_cli.out_dir or os.path.join(run_dir, "evals", f"general_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[eval] checkpoint={resume_path}")
    print(f"[eval] out_dir={out_dir}")
    print(f"[eval] num_envs={args_cli.num_envs} max_load_motions={env_cfg.commands.motion.max_num_load_motions}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    clip_actions = getattr(agent_cfg, "clip_actions", None)
    env = RslRlVecEnvWrapper(env, clip_actions=clip_actions)
    base = env.unwrapped
    runner_cfg = agent_cfg.to_dict()
    if use_distill:
        # ``parse_rsl_rl_cfg`` can inject a process-default observation layout
        # into the *serialized* runner dictionary.  This happens before the
        # checkpoint overlay, so ACCAD's SMPL carrier can leave a stale 84-D
        # motion_ref layout behind even after the env was correctly forced to
        # the dumped G1 64-D group.  StudentDistillRunner must infer this cfg
        # from the live, overlaid grouped observations instead.
        stale_obs_cfg = runner_cfg.get("policy", {}).pop("perceptive_obs_cfg", None)
        if stale_obs_cfg is not None:
            print("[eval] Dropped stale serialized Student perceptive_obs_cfg after checkpoint overlay")
    runner = PolicyRunner(env, runner_cfg, log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    runner.eval_mode()
    stochastic = bool(getattr(args_cli, "stochastic", False))
    control_intent_mode = str(getattr(args_cli, "control_intent_mode", "normal"))
    attn_ablation_mode = str(getattr(args_cli, "attn_ablation_mode", "normal") or "normal")
    cross_attn_diag = bool(getattr(args_cli, "cross_attn_diag", False))
    cross_attn_query = "unknown"
    if cross_attn_diag or attn_ablation_mode != "normal":
        from unitree_rl_lab.tasks.perceptive_sonic.eval.cross_attn_hooks import (
            configure_cross_attn_eval,
        )

        cross_attn_query = configure_cross_attn_eval(
            runner.alg.policy,
            ablation_mode=attn_ablation_mode,
            topk=int(getattr(args_cli, "attn_topk", 4)),
            seed=int(getattr(args_cli, "seed", 0)),
            record_weights=True,
        )
        print(
            f"[eval] cross_attn query={cross_attn_query} "
            f"ablation={attn_ablation_mode} topk={getattr(args_cli, 'attn_topk', 4)} "
            f"diag={cross_attn_diag}",
            flush=True,
        )
    zero_residual_joints = tuple(
        name.strip() for name in str(getattr(args_cli, "zero_residual_joints", "") or "").split(",")
        if name.strip()
    )
    if zero_residual_joints:
        from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
        from unitree_rl_lab.tasks.perceptive_sonic.eval.joint_residual_probe import zero_joint_residuals

        actor = getattr(runner.alg.policy, "actor_module", None)
        if stochastic or getattr(actor, "residual_mode", "delta_a") != "delta_a":
            raise ValueError("Joint residual probe requires deterministic delta_a inference")
        if set(zero_residual_joints) - set(G1_29DOF_JOINT_ORDER):
            raise ValueError(f"Unknown policy joints for residual probe: {zero_residual_joints}")
        print(f"[eval] DIAGNOSTIC zero residual joints={zero_residual_joints}", flush=True)
    if stochastic:
        if base.device is not None:
            runner.alg.policy.to(base.device)
            if runner.cfg.get("empirical_normalization", False):
                runner.obs_normalizer.to(base.device)

        def policy(obs):
            x = runner.obs_normalizer(obs) if runner.cfg.get("empirical_normalization", False) else obs
            return runner.alg.policy.act_env(x)

        print("[eval] policy_action=stochastic N(μ,σ) residual→joint", flush=True)
    else:
        policy = runner.get_inference_policy(device=base.device)
        print("[eval] policy_action=deterministic mean residual→joint", flush=True)
    if control_intent_mode != "normal":
        print(
            f"[eval] control_intent_mode={control_intent_mode} "
            "(actor input only; rewards/critic/terrain remain normal)",
            flush=True,
        )

    cmd = base.command_manager.get_term("motion")
    cmd.set_is_evaluating(True)
    env.reset()

    terrain = base.scene.terrain
    n_cols = int(terrain.terrain_origins.shape[1]) if getattr(terrain, "terrain_origins", None) is not None else 1
    name_to_cols = columns_by_name(
        column_type_names(n_cols, env_cfg.scene.terrain.terrain_generator)
    )
    missing = sorted({s.terrain_name for s in specs} - set(name_to_cols))
    if missing:
        raise ValueError(f"Unknown terrain names {missing}. Available={sorted(name_to_cols)}")
    full_metrics = bool(getattr(args_cli, "full_metrics", False))
    seq_on = bool(getattr(args_cli, "delta_a_consistency", False)) and (not student_mode)
    seq_ctx = None
    if seq_on:
        from isaaclab.managers import SceneEntityCfg
        from unitree_rl_lab.tasks.perceptive_sonic.eval.delta_a_seq_tracker import (
            DeltaASeqTracker,
        )
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.predictor_action_sensitivity import (
            ipsilateral_indices,
        )
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic_cmd_diagnostics import (
            _fk_pair_sole_xyz_root_local,
            _joint_targets_from_actions,
            _sole_xyz_root_local_from_current,
        )

        try:
            term = base.action_manager.get_term("JointPositionAction")
            joint_names = [str(n) for n in (getattr(term, "_joint_names", ()) or ())]
        except (AttributeError, KeyError):
            joint_names = []
        if len(joint_names) < 12:
            raise SystemExit("delta_a_consistency needs JointPositionAction joint names")
        sensor = base.scene.sensors["contact_forces"]
        sensor_names = [str(n) for n in sensor.body_names]
        foot_bodies = ("left_ankle_roll_link", "right_ankle_roll_link")
        sensor_ids = torch.tensor(
            [sensor_names.index(name) for name in foot_bodies],
            device=base.device,
            dtype=torch.long,
        )
        asset_cfg = SceneEntityCfg("robot", body_names=list(foot_bodies))
        asset_cfg.resolve(base.scene)
        seq_ctx = {
            "tracker_cls": DeltaASeqTracker,
            "ipsi_left": ipsilateral_indices(joint_names, 0),
            "ipsi_right": ipsilateral_indices(joint_names, 1),
            "sensor_ids": sensor_ids,
            "asset_cfg": asset_cfg,
            "fk_pair": _fk_pair_sole_xyz_root_local,
            "joint_targets": _joint_targets_from_actions,
            "sole_xyz": _sole_xyz_root_local_from_current,
            "module": runner.alg.policy.actor_module,
            "policy_obj": runner.alg.policy,
        }
        print("[eval] delta_a_consistency=on (per-episode flight means, no full_metrics)", flush=True)

    sonic_offset_diag = bool(getattr(args_cli, "sonic_offset_diag", False))
    residual_diag_ctx: dict | None = None
    from isaaclab.managers import SceneEntityCfg
    from unitree_rl_lab.tasks.perceptive_sonic.eval.residual_sonic_diag import (
        ResidualSonicDiagAccumulator,
    )
    from unitree_rl_lab.tasks.perceptive_sonic.mdp.sonic_cmd_diagnostics import (
        _fk_pair_sole_xyz_root_local,
        _joint_targets_from_actions,
    )

    try:
        term = base.action_manager.get_term("JointPositionAction")
        joint_names = [str(n) for n in (getattr(term, "_joint_names", ()) or ())]
    except (AttributeError, KeyError):
        joint_names = []
    foot_bodies = ("left_ankle_roll_link", "right_ankle_roll_link")
    asset_cfg = SceneEntityCfg("robot", body_names=list(foot_bodies))
    asset_cfg.resolve(base.scene)
    residual_diag_ctx = {
        "accumulator_cls": ResidualSonicDiagAccumulator,
        "joint_names": joint_names,
        "joint_targets": _joint_targets_from_actions,
        "fk_pair": _fk_pair_sole_xyz_root_local if sonic_offset_diag else None,
        "asset_cfg": asset_cfg,
    }
    print(
        "[eval] residual/sonic diag=on "
        f"(role={'Student' if student_mode else 'Teacher'}; "
        f"sole_fk={'on' if sonic_offset_diag else 'off'}; "
        "mean_delta_a_norm from last_forward delta_a)",
        flush=True,
    )

    all_keys = sorted({s.motion_key for s in specs})
    print(f"[eval] loading {len(all_keys)} unique motions…")
    key_to_local = resolve_motion_local_ids(cmd, all_keys)

    dt = float(getattr(base, "step_dt", getattr(base, "dt", 0.02)))
    rows: list[dict] = []
    num_envs = int(args_cli.num_envs)
    n_batches = (len(specs) + num_envs - 1) // num_envs
    pbar = tqdm(total=len(specs), desc="episodes")
    print(
        f"[eval] parallel batches={n_batches} num_envs={num_envs} unique_motions={len(all_keys)}",
        flush=True,
    )
    prediction_metrics = None
    if bool(getattr(args_cli, "prediction_metrics", False)):
        from unitree_rl_lab.tasks.perceptive_sonic.eval.prediction_metrics import PredictionMetrics
        if student_mode:
            raise ValueError("Prediction diagnostics currently require an ActionDynamics Teacher")
        predictor = getattr(runner.alg.policy.actor_module.adaptor, "action_conditioned_predictor", None)
        if predictor is None:
            raise ValueError("Checkpoint has no action-conditioned predictor")
        prediction_metrics = PredictionMetrics(**runner.alg.physical_delta_scales)
        prediction_metrics.protocol.update(checkpoint=resume_path, step_dt=float(base.step_dt),
            task=args_cli.task, reference_lookahead_frame_offsets=cmd.future_time_steps_init.reshape(num_envs,-1)[0,:4].tolist())
    cross_attn_global = None
    if cross_attn_diag:
        from rsl_rl.modules.perceptive_sonic_teacher.losses import height_token_robot_xy
        from unitree_rl_lab.tasks.perceptive_sonic.eval.cross_attn_hooks import (
            resolve_foot_contact_body_ids,
        )
        from unitree_rl_lab.tasks.perceptive_sonic.eval.cross_attn_metrics import (
            CrossAttnStepAccumulator,
        )
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations import (
            foot_xy_in_torso_yaw_frame,
        )

        cross_attn_global = {
            "acc": CrossAttnStepAccumulator(
                token_xy=height_token_robot_xy(token_grid=(4, 4), device="cpu"),
                half_x=float(getattr(args_cli, "attn_roi_half_x", 0.3)),
                half_y=float(getattr(args_cli, "attn_roi_half_y", 0.2)),
                forward=float(getattr(args_cli, "attn_roi_forward", 0.4)),
            ),
            "foot_xy_fn": foot_xy_in_torso_yaw_frame,
            # Physical contact (not tcrs_contact_mask) for gait-phase ROI buckets.
            "contact_body_ids": resolve_foot_contact_body_ids(base),
            "contact_force_threshold": float(
                getattr(args_cli, "attn_contact_force_threshold", 15.0)
            ),
            "_contact_logged": False,
        }

    for bi, start in enumerate(range(0, len(specs), num_envs)):
        batch = specs[start : start + num_envs]
        n = len(batch)
        batch_pad = list(batch) + [batch[-1]] * (num_envs - n)
        # Reset global RNG state before each batch so checkpoint-dependent early
        # terminations in an earlier batch cannot perturb later initialization.
        batch_seed = schedule_seed + start
        np.random.seed(batch_seed)
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)

        print(f"[eval] batch {bi + 1}/{n_batches} size={n}/{num_envs} …", flush=True)
        for term in base.command_manager._terms.values():
            metrics = getattr(term, "metrics", None)
            if isinstance(metrics, dict):
                for key, val in list(metrics.items()):
                    if torch.is_tensor(val):
                        metrics[key] = val.clone()
        with torch.inference_mode(False):
            env.reset()
        assign_episode_terrains(base, batch, name_to_cols, num_envs)

        local_ids = torch.tensor(
            [key_to_local[s.motion_key] for s in batch_pad], device=cmd.device, dtype=torch.long
        )
        starts = torch.tensor(
            [int(s.motion_start_step) for s in batch_pad], device=cmd.device, dtype=torch.long
        )
        assign_motions(cmd, local_ids, starts)
        seed_robots(base, cmd, n_active=n)
        if bi == 0:
            # One-shot spawn sanity (matches Gate-1 record RSI check).
            try:
                from unitree_rl_lab.tasks.perceptive_sonic.mdp.terrain_height_query import (
                    make_height_query_for_env,
                )

                foot_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
                foot_ids = [
                    int(i)
                    for i in cmd.robot.find_bodies(foot_names, preserve_order=True)[0]
                ]
                root_xy = cmd.robot.data.root_state_w[0, :2]
                origin_xy = base.scene.env_origins[0, :2]
                foot_z = cmd.robot.data.body_pos_w[0, foot_ids, 2].amin().item()
                hq = make_height_query_for_env(base)
                mesh_z = float(hq.sample_heights(cmd.robot.data.body_pos_w[0, foot_ids, :2]).amin().item())
                print(
                    "[eval] RSI spawn check (env0): "
                    f"origin_xy={origin_xy.detach().cpu().numpy()} "
                    f"robot_xy={root_xy.detach().cpu().numpy()} "
                    f"|Δxy|={(root_xy - origin_xy).norm().item():.4f}m "
                    f"robot_z={cmd.robot.data.root_state_w[0, 2].item():.3f} "
                    f"lowest_foot_z={foot_z:.3f} mesh_z={mesh_z:.3f} "
                    f"foot_clear={foot_z - mesh_z:.3f}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[eval] WARN spawn check failed: {exc}", flush=True)
        # Paths must be aligned after the robot has been placed at its scheduled
        # state.  Building them before seed_robots anchors them to reset-time XY.
        if hasattr(cmd, "_rebuild_aligned_ref_paths"):
            env_ids = torch.arange(cmd.num_envs, device=cmd.device)
            cmd.ensure_traj_buffers()
            cmd._rebuild_aligned_ref_paths(env_ids)
            if hasattr(cmd, "_reset_robot_hist"):
                cmd._reset_robot_hist(env_ids)
            cmd.traj_robot_xy_hist[:, 0] = cmd.robot_anchor_pos_w[:, :2]
            cmd.traj_robot_hist_len[:] = 1

        seeded_obs = reset_observation_history(base)

        profile_steps = max(0, int(getattr(args_cli, "profile_steps", 0)))
        profile_cuda = torch.device(cmd.device).type == "cuda"
        if profile_steps:
            diagnostic_tensors = {
                "root_state": cmd.robot.data.root_state_w,
                "joint_pos": cmd.robot.data.joint_pos,
                "joint_vel": cmd.robot.data.joint_vel,
            }
            for group_name, group_obs in seeded_obs.items():
                if torch.is_tensor(group_obs):
                    diagnostic_tensors[f"obs.{group_name}"] = group_obs
            for name, value in diagnostic_tensors.items():
                finite = torch.isfinite(value)
                if not bool(finite.all()):
                    bad = int((~finite).sum().item())
                    raise RuntimeError(f"Non-finite seeded tensor {name}: {bad}/{value.numel()}")
                print(
                    f"[eval-profile] seed {name} shape={tuple(value.shape)} "
                    f"abs_max={float(value.abs().max().item()):.6g}",
                    flush=True,
                )

        init_t0 = time.perf_counter()
        if profile_steps:
            print("[eval-profile] init accumulator begin", flush=True)
            faulthandler.dump_traceback_later(20.0, repeat=True)
        acc = EpisodeMetricAccumulator(
            num_envs=num_envs,
            device=cmd.device,
            dt=dt,
            progress_success=float(args_cli.progress_success),
            stall_max_s=float(args_cli.stall_max_s),
        )
        if profile_steps:
            print("[eval-profile] init accumulator end", flush=True)
        if full_metrics:
            if profile_steps:
                print("[eval-profile] sensor resolve begin", flush=True)
            try:
                for cfg in (mc._CONTACT, mc._FOOT_ASSET, mc._LEFT_SCAN, mc._RIGHT_SCAN):
                    if hasattr(cfg, "resolve"):
                        cfg.resolve(base.scene)
            except Exception as exc:
                raise RuntimeError("Unable to resolve full-metric sensors") from exc
            if profile_steps:
                print("[eval-profile] sensor resolve end", flush=True)
        init_t1 = time.perf_counter()

        if profile_steps:
            print("[eval-profile] quotas begin", flush=True)
        quotas = rollout_quotas(
            cmd, batch_pad, args_cli.max_steps, full_motion_clip=full_motion_clip,
        )
        if profile_steps:
            print("[eval-profile] quotas end", flush=True)
        init_t2 = time.perf_counter()
        if profile_steps:
            print("[eval-profile] path state begin", flush=True)
        active = torch.zeros(num_envs, device=cmd.device, dtype=torch.bool)
        active[:n] = True
        acc.initialize_path_state(cmd, active=active, quotas=quotas)
        behavior = None
        if bool(getattr(args_cli, "behavior_metrics", True)):
            from .behavior_observer import BehaviorObserver
            behavior = BehaviorObserver(base, cmd, quotas, dt)
            behavior.observe(active & (quotas > 0), torch.zeros_like(acc.steps), seed=True)
        intent_audit = ControlIntentAuditAccumulator(num_envs=num_envs, device=cmd.device)
        cross_attn_acc = None
        if cross_attn_global is not None:
            cross_attn_acc = {
                **cross_attn_global,
                "terrain_names": [s.terrain_name for s in batch[:n]]
                + ([batch[n - 1].terrain_name] * max(0, num_envs - n) if n else ["unknown"] * num_envs),
            }
        residual_diag = None
        if residual_diag_ctx is not None:
            residual_diag = residual_diag_ctx["accumulator_cls"](
                num_envs=num_envs,
                device=cmd.device,
                joint_names=residual_diag_ctx["joint_names"] or None,
            )
        seq_tracker = None
        if seq_ctx is not None:
            seq_tracker = seq_ctx["tracker_cls"](
                num_envs=num_envs,
                device=cmd.device,
                ipsi_left=seq_ctx["ipsi_left"],
                ipsi_right=seq_ctx["ipsi_right"],
            )
        if profile_steps:
            if profile_cuda:
                torch.cuda.synchronize(cmd.device)
            init_t3 = time.perf_counter()
            print(
                f"[eval-profile] init accumulator={init_t1 - init_t0:.3f}s "
                f"quotas={init_t2 - init_t1:.3f}s path_state={init_t3 - init_t2:.3f}s",
                flush=True,
            )
            faulthandler.cancel_dump_traceback_later()
        step_i = 0
        max_q = int(quotas[:n].max().item()) if n else 0
        print(f"[eval]   rolling max_steps={max_q}", flush=True)

        obs, extras = OnPolicyRunner._split_observation_groups(seeded_obs, {})
        obs = runner._prepare_rollout_obs(obs, extras)

        stability_trace = None
        # Seed physical contact at t=0: initial stance must not count as touchdown.
        acc.contact_events.observe_environment(base, cmd, active & (quotas > 0))
        if os.environ.get("PERCEPTIVE_STABILITY_TRACE_DIR"):
            import importlib.util
            from pathlib import Path
            trace_file = Path(__file__).resolve().parents[6] / "scripts/perceptive_sonic/analysis/stability_trace.py"
            trace_spec = importlib.util.spec_from_file_location("stability_trace", trace_file)
            trace_module = importlib.util.module_from_spec(trace_spec)
            trace_spec.loader.exec_module(trace_module)
            stability_trace = trace_module.StabilityTrace(
                base, "isaac", Path(os.environ["PERCEPTIVE_STABILITY_TRACE_DIR"]) / batch[0].episode_id,
                batch[:n], resume_path,
            )

        with torch.no_grad():
            while bool(active[:n].any()) and step_i < max_q:
                if n < num_envs:
                    park_inactive_envs(cmd, n)
                profiling = step_i < profile_steps
                if profiling and profile_cuda:
                    torch.cuda.synchronize(cmd.device)
                t0 = time.perf_counter()
                obs_cfg = getattr(runner, "_perceptive_obs_cfg", None)
                if obs_cfg is None:
                    # Depth Student DistillRunner stores the assembled cfg here.
                    obs_cfg = getattr(runner, "_student_obs_cfg", None)
                if obs_cfg is None:
                    raise AttributeError(
                        "eval runner missing _perceptive_obs_cfg / _student_obs_cfg "
                        f"(type={type(runner).__name__})"
                    )
                policy_obs, source_intent = intervene_control_intent(
                    obs, obs_cfg, control_intent_mode
                )
                actions = policy(policy_obs)
                last_forward = runner.alg.policy.get_last_forward_output() or {}
                residual_now = last_forward.get("delta_a")
                a_sonic_now = last_forward.get("a_sonic")
                if zero_residual_joints:
                    actions, residual_now = zero_joint_residuals(
                        actions, a_sonic_now, residual_now,
                        G1_29DOF_JOINT_ORDER, zero_residual_joints,
                    )
                if cross_attn_acc is not None:
                    from unitree_rl_lab.tasks.perceptive_sonic.eval.cross_attn_hooks import (
                        foot_contact_lr_from_forces,
                        read_attn_weights,
                    )

                    alpha = read_attn_weights(runner.alg.policy)
                    if alpha is None:
                        alpha = last_forward.get("attn_weights")
                    if torch.is_tensor(alpha):
                        still_attn = active & (acc.steps < quotas.float())
                        foot_xy = cross_attn_acc["foot_xy_fn"](base)
                        contact_lr = foot_contact_lr_from_forces(
                            base,
                            cross_attn_acc["contact_body_ids"],
                            force_threshold=float(
                                cross_attn_acc["contact_force_threshold"]
                            ),
                        )
                        if not cross_attn_acc.get("_contact_logged"):
                            frac = contact_lr.float().mean(dim=0)
                            print(
                                "[eval] cross_attn contact source=contact_forces "
                                f"frac_L={float(frac[0]):.3f} frac_R={float(frac[1]):.3f} "
                                f"thr={cross_attn_acc['contact_force_threshold']}",
                                flush=True,
                            )
                            cross_attn_acc["_contact_logged"] = True
                        da_n = None
                        if torch.is_tensor(residual_now):
                            da_n = torch.linalg.vector_norm(
                                residual_now.reshape(residual_now.shape[0], -1), dim=-1
                            )
                        cross_attn_acc["acc"].observe(
                            alpha=alpha[:num_envs],
                            foot_xy=foot_xy[:num_envs],
                            contact_lr=contact_lr[:num_envs],
                            terrain_names=cross_attn_acc["terrain_names"],
                            active=still_attn[:num_envs],
                            delta_a_norm=da_n[:num_envs] if da_n is not None else None,
                        )
                if torch.is_tensor(source_intent) and torch.is_tensor(residual_now):
                    contact_fn = getattr(cmd, "tcrs_contact_mask", None)
                    tcrs_contact = contact_fn() if callable(contact_fn) else None
                    intent_audit.observe(
                        control_intent=source_intent,
                        residual=residual_now,
                        active=active & (acc.steps < quotas.float()),
                        tcrs_contact=tcrs_contact,
                    )
                if residual_diag is not None:
                    still_cmd = active & (acc.steps < quotas.float())
                    sole_s = sole_t = None
                    a_teacher_j = actions
                    if (
                        residual_diag_ctx["fk_pair"] is not None
                        and torch.is_tensor(a_sonic_now)
                        and torch.is_tensor(actions)
                    ):
                        # ``actions`` from act_inference_env are already joint targets.
                        # Rebuild SONIC joints through the same scale/offset path.
                        q_s, joint_ids = residual_diag_ctx["joint_targets"](base, a_sonic_now)
                        q_t, _ = residual_diag_ctx["joint_targets"](base, actions)
                        sole_s, sole_t = residual_diag_ctx["fk_pair"](
                            base,
                            q_s,
                            q_t,
                            joint_ids,
                            asset_cfg=residual_diag_ctx["asset_cfg"],
                            sole_center_offset_xy=(0.035, 0.0),
                            sole_z_offset=-0.035,
                        )
                        a_teacher_j = q_t
                        a_sonic_now = q_s
                    residual_diag.observe(
                        residual=residual_now if torch.is_tensor(residual_now) else None,
                        a_sonic=a_sonic_now if torch.is_tensor(a_sonic_now) else None,
                        a_teacher=a_teacher_j if torch.is_tensor(a_teacher_j) else None,
                        active=still_cmd,
                        sole_sonic=sole_s,
                        sole_teacher=sole_t,
                    )
                if seq_tracker is not None:
                    sensor = base.scene.sensors["contact_forces"]
                    force = torch.linalg.norm(
                        sensor.data.net_forces_w[:, seq_ctx["sensor_ids"], :], dim=-1
                    )
                    contact_now = force > 15.0
                    still_cmd = active & (acc.steps < quotas.float())
                    last = last_forward
                    a_sonic = last.get("a_sonic")
                    residual = last.get("delta_a")
                    if torch.is_tensor(a_sonic) and torch.is_tensor(residual):
                        da29 = seq_ctx["module"].expand_delta_a(residual)
                        q_s, joint_ids = seq_ctx["joint_targets"](base, a_sonic)
                        q_t, _ = seq_ctx["joint_targets"](base, actions)
                        if bool((~contact_now).any()):
                            p_s, p_t = seq_ctx["fk_pair"](
                                base,
                                q_s,
                                q_t,
                                joint_ids,
                                asset_cfg=seq_ctx["asset_cfg"],
                                sole_center_offset_xy=(0.035, 0.0),
                                sole_z_offset=-0.035,
                            )
                            dp_cmd = p_t - p_s
                        else:
                            p_s = torch.zeros(
                                num_envs, 2, 3, device=base.device, dtype=actions.dtype
                            )
                            dp_cmd = torch.zeros_like(p_s)
                        seq_tracker.observe_command(
                            da29=da29,
                            dp_cmd=dp_cmd,
                            p_sonic=p_s,
                            contact=contact_now,
                            active=still_cmd,
                        )
                if profiling and profile_cuda:
                    torch.cuda.synchronize(cmd.device)
                prediction_pending = None
                if prediction_metrics is not None:
                    current_labels = last_forward.get("input_data", {}).get("foot_scans")
                    if current_labels is None or current_labels.shape[-1] != 571:
                        raise RuntimeError("Prediction eval requires the original ActionDynamics label group")
                    prediction_active = active & (acc.steps < quotas.float())
                    raw_command = actions.detach().clone()
                    adaptor = runner.alg.policy.actor_module.adaptor
                    predicted = adaptor.action_conditioned_predictor(adaptor.last_pre_trunk, raw_command)
                    ids = prediction_active.nonzero().reshape(-1)
                    shuffled_command = raw_command.clone()
                    shuffle_valid = torch.zeros_like(prediction_active)
                    if len(ids) > 1:
                        shuffled_command[ids] = raw_command[ids.roll(1)]
                        shuffle_valid[ids] = True
                    shuffled_pred = adaptor.action_conditioned_predictor(adaptor.last_pre_trunk, shuffled_command)
                    prediction_pending = (predicted, shuffled_pred, current_labels.detach().clone(),
                                          prediction_active, shuffle_valid)
                t1 = time.perf_counter()
                if stability_trace is not None:
                    stability_trace.before(actions, last_forward, active)
                next_obs, _, dones, infos = env.step(actions)
                if stability_trace is not None:
                    stability_trace.after(dones)
                if profiling and profile_cuda:
                    torch.cuda.synchronize(cmd.device)
                t2 = time.perf_counter()
                next_obs, infos = OnPolicyRunner._split_observation_groups(next_obs, infos)
                obs = runner._prepare_rollout_obs(next_obs.to(base.device), infos)
                if prediction_pending is not None:
                    label_group = runner.alg.policy.perceptive_obs_cfg.obs_groups.get("foot_scans", "foot_future_path_height")
                    following_labels = infos["observations"][label_group]
                    predicted, shuffled_pred, previous_labels, prediction_active, shuffle_valid = prediction_pending
                    prediction_metrics.observe(predicted, shuffled_pred, previous_labels, following_labels,
                        dones, prediction_active, [s.terrain_name for s in batch_pad], shuffle_valid)
                if profiling and profile_cuda:
                    torch.cuda.synchronize(cmd.device)
                t3 = time.perf_counter()

                timeouts = extract_timeouts(infos, dones)
                still = active & (acc.steps < quotas.float())
                acc.update(
                    base,
                    cmd,
                    dones=dones,
                    timeouts=timeouts,
                    active=still,
                    full_metrics=full_metrics,
                )
                if behavior is not None:
                    # The simulator has already auto-reset done environments;
                    # never interpret their reset poses as contact/lift events.
                    behavior.observe(still & acc.alive & ~dones.bool().view(-1), acc.steps * dt)
                if seq_tracker is not None:
                    sensor = base.scene.sensors["contact_forces"]
                    force = torch.linalg.norm(
                        sensor.data.net_forces_w[:, seq_ctx["sensor_ids"], :], dim=-1
                    )
                    contact_next = force > 15.0
                    last_air = sensor.data.last_air_time[:, seq_ctx["sensor_ids"]]
                    z_u = getattr(base, "_contact_pred_z_unsafe", None)
                    rho_h = getattr(base, "_contact_pred_rho_head", None)
                    if not torch.is_tensor(z_u) or tuple(z_u.shape[:2]) != (num_envs, 2):
                        z_u = torch.zeros(num_envs, 2, device=base.device)
                    if not torch.is_tensor(rho_h) or tuple(rho_h.shape[:2]) != (num_envs, 2):
                        rho_h = torch.zeros(num_envs, 2, device=base.device)
                    p_act = seq_ctx["sole_xyz"](
                        base,
                        asset_cfg=seq_ctx["asset_cfg"],
                        sole_center_offset_xy=(0.035, 0.0),
                        sole_z_offset=-0.035,
                    )
                    seq_tracker.after_step(
                        contact=contact_next,
                        last_air=last_air,
                        rho=rho_h,
                        z_unsafe=z_u,
                        p_actual=p_act,
                        active=still,
                    )
                if profiling and profile_cuda:
                    torch.cuda.synchronize(cmd.device)
                t4 = time.perf_counter()
                if profiling:
                    print(
                        f"[eval-profile] step={step_i + 1} "
                        f"policy={t1 - t0:.3f}s env_step={t2 - t1:.3f}s "
                        f"obs={t3 - t2:.3f}s metrics={t4 - t3:.3f}s",
                        flush=True,
                    )
                finished = dones.bool().view(-1) | (acc.steps >= quotas.float())
                active = active & (~finished)
                step_i += 1
                if step_i == 1 or step_i % 100 == 0 or not bool(active[:n].any()):
                    print(
                        f"[eval]   step={step_i}/{max_q} active={int(active[:n].sum().item())}/{n}",
                        flush=True,
                    )

        if stability_trace is not None:
            stability_trace.finish()
        if behavior is not None:
            behavior.acc.finish()
        for ei, spec in enumerate(batch[:n]):
            meta = {
                "episode_id": spec.episode_id,
                "split": spec.split,
                "motion_key": spec.motion_key,
                "motion_start_step": spec.motion_start_step,
                "terrain_name": spec.terrain_name,
                "terrain_level": spec.terrain_level,
                "terrain_variant": spec.terrain_variant,
                "motion_family": str(spec.tags.get("motion_family", "unknown")),
                "motion_category": str(spec.tags.get("motion_category", "unknown")),
                "spawn_offset_xy": json.dumps(list(spec.spawn_offset_xy)),
                "seed": spec.seed,
                "scheduled_episode_steps": spec.episode_steps,
                "executed_step_quota": int(quotas[ei].item()),
                "evaluation_horizon_mode": "full_motion_clip" if full_motion_clip else "scheduled_window",
                "checkpoint": resume_path,
                "task": args_cli.task,
                "policy_action": "stochastic" if stochastic else "deterministic_mean",
                "control_intent_mode": control_intent_mode,
                "attn_ablation_mode": attn_ablation_mode,
                "cross_attn_query": cross_attn_query,
                "depth_input_condition": getattr(env_cfg, "_paper_depth_input_condition", "normal"),
            }
            row = finalize_episode_row(acc, ei, meta=meta)
            row.update(obstacle_probe_meta)
            if zero_residual_joints:
                row["policy_action"] = "deterministic_mean_residual_ablation"
                row["zero_residual_joints"] = json.dumps(list(zero_residual_joints))
                row["residual_probe_protocol"] = "zero_joint_residual_v1"
            if behavior is not None:
                row.update(behavior.acc.row(
                    ei, terrain_success=bool(row["success"]),
                    term_names=json.loads(row["termination_reasons"]),
                    episode_steps=int(acc.steps[ei]),
                ))
            row.update(intent_audit.episode_fields(ei))
            if residual_diag is not None:
                row.update(residual_diag.episode_fields(ei))
            if seq_tracker is not None:
                row.update(seq_tracker.episode_fields(ei))
            rows.append(row)
            pbar.update(1)

    pbar.close()
    # Isaac/Kit teardown or external log cleanup must not make a successfully
    # collected batch lose all rows at serialization time.  ``out_dir`` is
    # created before simulation too, but assert it again at the ownership
    # boundary where the evaluator commits its artifacts.
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "episodes.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    summary = aggregate(rows)
    summary["evaluation_horizon_mode"] = "full_motion_clip" if full_motion_clip else "scheduled_window"
    summary["attn_ablation_mode"] = attn_ablation_mode
    summary["cross_attn_query"] = cross_attn_query
    if prediction_metrics is not None:
        diagnostics = prediction_metrics.summary()
        diagnostics["episodes"] = len(rows)
        with open(os.path.join(out_dir, "prediction_summary.json"), "w") as stream:
            json.dump(diagnostics, stream, indent=2, allow_nan=False)
        summary["prediction_metrics_file"] = "prediction_summary.json"
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    if cross_attn_global is not None:
        attn_summary = cross_attn_global["acc"].summarize()
        attn_summary["attn_ablation_mode"] = attn_ablation_mode
        attn_summary["cross_attn_query"] = cross_attn_query
        attn_path = os.path.join(out_dir, "cross_attn_summary.json")
        with open(attn_path, "w") as f:
            json.dump(attn_summary, f, indent=2)
        print(f"[eval] wrote CrossAttn stats → {attn_path}", flush=True)
    with open(os.path.join(out_dir, "NOTES.md"), "w") as f:
        role = "Student" if student_mode else "Teacher"
        f.write(
            f"# {role} general eval notes\n\n"
            f"- Task: `{args_cli.task}`\n"
            f"- Policy runner: `{'StudentDistill' if use_distill else 'TeacherOnPolicy'}`"
            f"{' (PPO Student)' if ppo_student else ''}\n"
            "- Success = no hard termination ∧ progress_ratio>threshold "
            "∧ max_stall<threshold; timeout is recorded but does not veto success.\n"
            "- Clean eval disables DR and unscheduled random pushes.\n"
            "- Formal eval forces "
            "`anchor_pos_xy_persistent_drift=null` and "
            "`persistent_path_no_progress=null` (no eval-side pathprog kill).\n"
            "- Schedule v2 pins seed, terrain variant, spawn offset, phase, and step horizon.\n"
            "- Rollouts stop one step before motion end so TrackingCommand cannot auto-resample.\n"
            f"- Horizon mode: `{'full_motion_clip' if full_motion_clip else 'scheduled_window'}`; "
            f"schedule episode_steps {'ignored' if full_motion_clip else 'used as cap'}.\n"
            "- Metric progress deltas use evaluator-owned state, independent of reward buffers.\n"
            "- `stability` records wrapped reference-relative roll/pitch, within-episode "
            "centered RMS, and reference-yaw angular-velocity errors. Spectral power uses "
            "complete contiguous 2s windows, demeaned per axis, bands [0.5,3) and [5,20) Hz. "
            "Check frame/window coverage; partial windows are discarded, not zero-filled. "
            "These are diagnostics, not an independent success/safety criterion.\n"
            "- `landing` records unweighted first-observed-contact force cost and event forces; "
            "not physics-substep impact peaks. Check landing_protocol and coverage.\n"
            "- `contact_events` audits L/R body legality against current raw-motion sidecars, "
            "same-foot touchdown timing, repeated plants and contact duration. Force norm >15N, "
            "two-sample on/off confirmation with timestamps dated to the first qualifying sample. "
            "No spatial landing offset is measured. Complete islands determine miss/full-duration "
            "statistics; censored islands still contribute observed fragmentation lower bounds. "
            "No-sidecar runs report zero measurement coverage, not perfect contact.\n"
            "- `unseen_terrain` = harder PECP rows of the configured geometry family.\n"
            "- Termination reasons are read dynamically from the active termination manager.\n"
            + (
                "- Actions = **stochastic** residual～N(μ,σ)→joint (`act_env`).\n"
                if stochastic
                else "- Actions = deterministic mean residual→joint (`get_inference_policy`).\n"
            )
            + f"- Actor `control_intent` intervention: `{control_intent_mode}`.\n"
            + f"- CrossAttn ablation: `{attn_ablation_mode}` (query=`{cross_attn_query}`).\n"
            + (
                "- `--cross_attn_diag`: per-step H_attn / centroid / foot ROI mass "
                "→ `cross_attn_summary.json`.\n"
                if cross_attn_diag
                else ""
            )
            + "- Large-batch parallel: each env gets its own motion×terrain×level (like training).\n"
            "- Concrete terrain columns are stable schedule variants; no batch-dependent lattice.\n"
            "- Terrain adaptation scanners are recorded only with `--full_metrics`.\n"
            + f"- Behavior diagnostics: `{bool(getattr(args_cli, 'behavior_metrics', True))}` "
            "(default on, independent of full_metrics); episodes.csv contains behavior_* "
            "fields and behavior_events_json, summaries contain behavior in every bucket. "
            "Encounter IDs are spatial approach proxies, not mesh object IDs. "
            "Kick events use debounced lateral forces. Lift/contact pairing may be missing; "
            "check coverage, censoring and exposure. Terminal auto-reset states are excluded. "
            "Long-horizon rate requires quota >=20s, includes early failures, and does not "
            "extend the evaluation schedule. No historical metrics are backfilled.\n"
            +
            "- SONIC Table 4 tracking diagnostics are always recorded (Teacher and Student): "
            "14-link pelvis-translation-only MPJPE-L [mm], world-position finite-difference "
            "velocity [mm/frame] and acceleration [mm/frame^2], plus upper/legs splits "
            "and supplementary root-relative dynamics. Reference = raw motion with fixed "
            "episode placement, not terrain-repaired or per-step robot-anchored.\n"
            "- Success uses only the existing terrain success criterion; no SONIC SR proxy.\n"
            "- SONIC metrics include frame 0, exclude auto-reset terminal states, and "
            "use only consecutive valid frames for differences. Summary `sonic_tracking` "
            "uses SONIC's sums/position-frame-count convention; *_valid_difference_mean "
            "instead uses valid difference counts. Includes all observed prefixes and a separate "
            "terrain-success-only view. Always check coverage and success alongside errors.\n"
            + (
                "- `--delta_a_consistency`: per-episode means of complete "
                "contact→flight→TD Δa / Δp_cmd coherence (C1, R_coherence).\n"
                if seq_on
                else ""
            )
            + (
                "- Student observations: deployable depth (`perception`), not privileged height.\n"
                if student_mode
                else ""
            )
        )
    print(f"[eval] wrote {csv_path}")
    print(f"[eval] wrote {summary_path}")
    print("[eval] overall:", json.dumps(summary["overall"], indent=2))
    env.close()
    return out_dir
