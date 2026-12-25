"""Sidecar contact timing and geometric support rewards."""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from .state import (
    _SIDECAR_PREV_EXPECTED,
    _SIDECAR_ACCUM_ACTUAL,
    _SIDECAR_ACCUM_REF,
    _SIDECAR_DEBOUNCED_ACTUAL,
    _SIDECAR_DEBOUNCE_ON_CNT,
    _SIDECAR_DEBOUNCE_OFF_CNT,
    _SIDECAR_ISLAND_RISE_COUNT,
    _SIDECAR_Z_FRAG,
    _SIDECAR_Z_DUR,
    _SIDECAR_EP_EXPECTED_MASS,
    _SIDECAR_EP_LEGAL_MASS,
    _SIDECAR_EP_ACTUAL_MASS,
    _SIDECAR_EP_OUT_MASS,
    _SIDECAR_EP_ISLANDS,
    _SIDECAR_EP_SHORTFALL_EVENTS,
    _SIDECAR_EP_EXTRA_RISING,
    _SIDECAR_ILLEGAL_CACHE_STEP,
    _SIDECAR_ILLEGAL_CACHE_OUT,
    _SIDECAR_ILLEGAL_CACHE_DUR,
    _SIDECAR_ILLEGAL_CACHE_FRAG,
    _ensure_sidecar_contact_state,
)
from isaaclab.managers import SceneEntityCfg
from .foothold import remove_zero_force_sigmoid_tail

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
_DEFAULT_FOOT_SENSOR = SceneEntityCfg(
    "contact_forces",
    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
    preserve_order=True,
)


def _finite_reward(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _clear_island_fragmentation_state(
    mask: torch.Tensor,
    debounced: torch.Tensor,
    on_cnt: torch.Tensor,
    off_cnt: torch.Tensor,
    rise_count: torch.Tensor,
) -> None:
    if not bool(mask.any()):
        return
    debounced[mask] = 0.0
    on_cnt[mask] = 0.0
    off_cnt[mask] = 0.0
    rise_count[mask] = 0.0


def _update_debounced_contact(
    want_on: torch.Tensor,
    debounced: torch.Tensor,
    on_cnt: torch.Tensor,
    off_cnt: torch.Tensor,
    *,
    debounce_on_steps: int,
    debounce_off_steps: int,
    active: torch.Tensor,
) -> torch.Tensor:
    """Hysteresis latch for soft contact → hard plant rising edges.

    Only feet with ``active`` True advance counters / latch. Returns a boolean
    ``(N, 2)`` rising-edge mask (False where inactive).
    """
    on_steps = max(int(debounce_on_steps), 1)
    off_steps = max(int(debounce_off_steps), 1)
    prev = debounced > 0.5
    on_cnt[:] = torch.where(
        active, torch.where(want_on, on_cnt + 1.0, torch.zeros_like(on_cnt)), on_cnt
    )
    off_cnt[:] = torch.where(
        active, torch.where(want_on, torch.zeros_like(off_cnt), off_cnt + 1.0), off_cnt
    )
    new_on = prev.clone()
    new_on = new_on | active & (on_cnt >= float(on_steps))
    new_on = new_on & ~(active & (off_cnt >= float(off_steps)))
    rising = new_on & ~prev & active
    debounced[:] = new_on.to(dtype=debounced.dtype)
    return rising


def _reference_expected_contact(
    env: ManagerBasedRLEnv, command_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    command = env.command_manager.get_term(command_name)
    target_fn = getattr(command, "reference_contact_mask", None)
    confidence_fn = getattr(command, "reference_contact_confidence", None)
    if not callable(target_fn) or not callable(confidence_fn):
        raise RuntimeError(
            "sidecar contact rewards require raw motion sidecars; set reference_contact_events_manifest='auto'"
        )
    expected = target_fn().clamp(0.0, 1.0)
    confidence = confidence_fn().clamp(0.0, 1.0)
    if expected.ndim != 2 or expected.shape[-1] != 2:
        raise RuntimeError(f"reference_contact_mask expected (N, 2); got {tuple(expected.shape)}")
    return (expected, confidence)


def _soft_actual_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg | None,
    *,
    force_threshold: float,
    force_soft_scale: float,
) -> torch.Tensor:
    from .tracking import ensure_two_foot_entity
    from .terrain import _stance_contact_confidence

    if sensor_cfg is None:
        sensor_cfg = _DEFAULT_FOOT_SENSOR
    sensor_cfg = ensure_two_foot_entity(env, sensor_cfg, name="contact_forces")
    sensor = env.scene.sensors[sensor_cfg.name]
    raw = _stance_contact_confidence(
        sensor, sensor_cfg.body_ids, force_threshold, soft=True, force_soft_scale=force_soft_scale
    )
    return remove_zero_force_sigmoid_tail(
        raw, force_threshold=force_threshold, force_soft_scale=force_soft_scale
    )


def foot_sidecar_stance_support_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    command_name: str = "motion",
    support_eps: float = 0.02,
    force_threshold: float = 15.0,
    sole_z_offset: float = -0.035,
    max_support_height_error: float = 0.04,
    force_soft_scale: float = 5.0,
    support_soft_scale: float | None = None,
    normalize_over_legal_actual_contact: bool = False,
) -> torch.Tensor:
    """Footprint support rate restricted to sidecar-legal contacts.

    Per foot, support only contributes when the raw sidecar expects contact
    **and** the robot is actually in contact.  The env scalar is the
    confidence-weighted mean of per-foot support over expected contact mass;
    frames with no expected contact return 0 (no free support farming in flight).
    The isolated OneSidedContact variant may instead normalize over legal
    actual contacts (current force norm > threshold). Missing support then
    does not dilute the other foot's quality; an empty set still scores zero.
    """
    from .tracking import ensure_two_foot_entity
    from .terrain import _actual_stance_support_terms

    asset_cfg = ensure_two_foot_entity(env, asset_cfg, name="robot")
    sensor_cfg = ensure_two_foot_entity(env, sensor_cfg, name="contact_forces")
    expected, confidence = _reference_expected_contact(env, command_name)
    _, _, support = _actual_stance_support_terms(
        env,
        sensor_cfg,
        left_height_scanner_cfg,
        right_height_scanner_cfg,
        asset_cfg,
        support_eps,
        force_threshold,
        sole_z_offset,
        max_support_height_error,
        force_soft_scale,
        support_soft_scale,
    )
    if normalize_over_legal_actual_contact:
        from .contact_legality import legal_contact_support_mean

        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
        actual = forces.norm(dim=-1) > force_threshold
        return _finite_reward(
            legal_contact_support_mean(support, expected > 0.5, actual, confidence)
        )
    if hasattr(env, "landing_history"):
        from triview.training.landing import support_gate
        forces = env.scene.sensors[sensor_cfg.name].data.support_forces_w[:, sensor_cfg.body_ids]
        actual = support_gate(forces.norm(dim=-1), force_threshold, force_soft_scale)
    else:
        actual = _soft_actual_contact(
            env, sensor_cfg, force_threshold=force_threshold, force_soft_scale=force_soft_scale
        )
    legal = expected * actual
    weight = confidence * expected
    numer = (support * legal * confidence).sum(dim=-1)
    denom = weight.sum(dim=-1)
    return _finite_reward(
        torch.where(denom > 1e-06, numer / denom.clamp(min=1e-06), torch.zeros_like(denom))
    )


def foot_sidecar_legal_support_deficit_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    command_name: str = "motion",
    support_eps: float = 0.02,
    force_threshold: float = 15.0,
    sole_z_offset: float = -0.035,
) -> torch.Tensor:
    """Dense geometric support deficit on legal actual foot contacts.

    ``rho`` is the hard fraction of sole scanner rays within ``support_eps``
    of the current physical sole plane. This deliberately does not reuse the
    soft/Gaussian stance quality. Per foot the non-negative cost is
    ``c_ref * c_actual * (1-rho)^2``; flight, missing reference support, and
    legal full support all cost zero. Illegal contacts are handled separately.
    """
    from .tracking import ensure_two_foot_entity
    from .terrain import _as_ray_caster, _stance_contact, _support_fraction
    from .contact_legality import legal_contact_support_deficit

    asset_cfg = ensure_two_foot_entity(env, asset_cfg, name="robot")
    sensor_cfg = ensure_two_foot_entity(env, sensor_cfg, name="contact_forces")
    expected, _ = _reference_expected_contact(env, command_name)
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    support = _support_fraction(
        asset,
        asset_cfg.body_ids,
        (
            _as_ray_caster(env, left_height_scanner_cfg),
            _as_ray_caster(env, right_height_scanner_cfg),
        ),
        support_eps,
        sole_z_offset,
    )
    actual = _stance_contact(sensor, sensor_cfg.body_ids, force_threshold)
    return _finite_reward(legal_contact_support_deficit(support, expected > 0.5, actual))


def foot_ref_stance_gate(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Zero-weight curriculum gate: 1 when either foot has sidecar expected contact.

    Used with ``_conditioned_reward_score`` so support quality is measured only
    on reference-stance frames (flight frames do not dilute the score).
    """
    expected, _ = _reference_expected_contact(env, command_name)
    return _finite_reward((expected > 0.5).any(dim=-1).to(dtype=torch.float32))


def _illegal_foot_contact_components(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-env costs ``(out_of_window, duration_shortfall, extra_rising)``.

    Updates island / debounce state once per env step and caches the three
    scalars so split RewTerms do not triple-advance the buffers.  Caching is
    keyed on ``env.common_step_counter``; if that attribute is absent (unit
    tests / bare calls), every invocation recomputes.
    """
    import math

    step_id = getattr(env, "common_step_counter", None)
    if step_id is not None:
        cached_step = getattr(env, _SIDECAR_ILLEGAL_CACHE_STEP, None)
        if cached_step is not None and int(cached_step) == int(step_id):
            return (
                getattr(env, _SIDECAR_ILLEGAL_CACHE_OUT),
                getattr(env, _SIDECAR_ILLEGAL_CACHE_DUR),
                getattr(env, _SIDECAR_ILLEGAL_CACHE_FRAG),
            )
    dt = float(env.step_dt)
    use_trace = bool(use_event_trace)
    if use_trace:
        tau = max(float(event_trace_tau_s), 0.001)
        rho = float(math.exp(-dt / tau))
    else:
        rho = 0.0
    expected, confidence = _reference_expected_contact(env, command_name)
    actual = _soft_actual_contact(
        env, sensor_cfg, force_threshold=force_threshold, force_soft_scale=force_soft_scale
    )
    _ensure_sidecar_contact_state(env)
    prev_expected: torch.Tensor = getattr(env, _SIDECAR_PREV_EXPECTED)
    accum_actual: torch.Tensor = getattr(env, _SIDECAR_ACCUM_ACTUAL)
    accum_ref: torch.Tensor = getattr(env, _SIDECAR_ACCUM_REF)
    debounced: torch.Tensor = getattr(env, _SIDECAR_DEBOUNCED_ACTUAL)
    on_cnt: torch.Tensor = getattr(env, _SIDECAR_DEBOUNCE_ON_CNT)
    off_cnt: torch.Tensor = getattr(env, _SIDECAR_DEBOUNCE_OFF_CNT)
    rise_count: torch.Tensor = getattr(env, _SIDECAR_ISLAND_RISE_COUNT)
    z_frag: torch.Tensor = getattr(env, _SIDECAR_Z_FRAG)
    z_dur: torch.Tensor = getattr(env, _SIDECAR_Z_DUR)
    out_window = actual * (1.0 - expected) * confidence
    out_cost = out_window.mean(dim=-1)
    expected_on = expected > 0.5
    prev_on = prev_expected > 0.5
    rising = expected_on & ~prev_on
    falling = ~expected_on & prev_on
    tm = getattr(env, "termination_manager", None)
    if tm is not None:
        ended = (tm.terminated | tm.time_outs).to(dtype=torch.bool).view(-1, 1)
        falling = falling | expected_on & ended
    if bool(rising.any()):
        accum_actual[rising] = 0.0
        accum_ref[rising] = 0.0
        _clear_island_fragmentation_state(rising, debounced, on_cnt, off_cnt, rise_count)
    in_island = expected_on
    if bool(in_island.any()):
        accum_actual[in_island] = accum_actual[in_island] + actual[in_island] * dt
        accum_ref[in_island] = accum_ref[in_island] + dt
    want_on = actual > 0.5
    actual_rising = _update_debounced_contact(
        want_on,
        debounced,
        on_cnt,
        off_cnt,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        active=in_island,
    )
    extra_rising = actual_rising & (rise_count >= 1.0 - 1e-06)
    if bool(actual_rising.any()):
        rise_count[actual_rising] = rise_count[actual_rising] + 1.0
    frag_impulse = torch.where(extra_rising, confidence, torch.zeros_like(confidence))
    duration_impulse = torch.zeros_like(expected)
    valid_island = torch.zeros_like(expected_on)
    shortfall_event = torch.zeros_like(expected_on)
    if bool(falling.any()):
        valid_island = falling & (accum_ref > 1e-06)
        frac = (accum_actual / accum_ref.clamp(min=0.0001)).clamp(0.0, 2.0)
        shortfall = (float(min_duration_frac) - frac).clamp(min=0.0)
        duration_impulse = torch.where(valid_island, shortfall * confidence, duration_impulse)
        shortfall_event = valid_island & (shortfall > 1e-06)
        accum_actual[falling] = 0.0
        accum_ref[falling] = 0.0
        _clear_island_fragmentation_state(falling, debounced, on_cnt, off_cnt, rise_count)
    z_frag.mul_(rho).add_(frag_impulse)
    z_dur.mul_(rho).add_(duration_impulse)
    ep_expected = getattr(env, _SIDECAR_EP_EXPECTED_MASS)
    ep_legal = getattr(env, _SIDECAR_EP_LEGAL_MASS)
    ep_actual = getattr(env, _SIDECAR_EP_ACTUAL_MASS)
    ep_out = getattr(env, _SIDECAR_EP_OUT_MASS)
    ep_islands = getattr(env, _SIDECAR_EP_ISLANDS)
    ep_shortfall = getattr(env, _SIDECAR_EP_SHORTFALL_EVENTS)
    ep_extra = getattr(env, _SIDECAR_EP_EXTRA_RISING)
    ep_expected += expected.sum(dim=-1)
    ep_legal += (actual * expected).sum(dim=-1)
    ep_actual += actual.sum(dim=-1)
    ep_out += (actual * (1.0 - expected)).sum(dim=-1)
    ep_islands += valid_island.float().sum(dim=-1)
    ep_shortfall += shortfall_event.float().sum(dim=-1)
    ep_extra += extra_rising.float().sum(dim=-1)
    prev_expected[:] = expected_on.to(dtype=prev_expected.dtype)
    dur_cost = _finite_reward(z_dur.mean(dim=-1).clamp(min=0.0))
    frag_cost = _finite_reward(z_frag.mean(dim=-1).clamp(min=0.0))
    out_cost = _finite_reward(out_cost.clamp(min=0.0))
    if step_id is not None:
        setattr(env, _SIDECAR_ILLEGAL_CACHE_STEP, int(step_id))
        setattr(env, _SIDECAR_ILLEGAL_CACHE_OUT, out_cost)
        setattr(env, _SIDECAR_ILLEGAL_CACHE_DUR, dur_cost)
        setattr(env, _SIDECAR_ILLEGAL_CACHE_FRAG, frag_cost)
    return (out_cost, dur_cost, frag_cost)


def illegal_out_of_window_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> torch.Tensor:
    """Sidecar-flight × robot-contact cost (mean over feet), non-negative."""
    out_cost, _, _ = _illegal_foot_contact_components(
        env,
        command_name=command_name,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
        min_duration_frac=min_duration_frac,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        event_trace_tau_s=event_trace_tau_s,
        use_event_trace=use_event_trace,
    )
    return out_cost


def contact_duration_shortfall_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> torch.Tensor:
    """Stance-island duration shortfall cost (mean over feet), non-negative."""
    _, dur_cost, _ = _illegal_foot_contact_components(
        env,
        command_name=command_name,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
        min_duration_frac=min_duration_frac,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        event_trace_tau_s=event_trace_tau_s,
        use_event_trace=use_event_trace,
    )
    return dur_cost


def extra_contact_rising_edge_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> torch.Tensor:
    """Extra rising-edge / fragmentation cost (mean over feet), non-negative."""
    _, _, frag_cost = _illegal_foot_contact_components(
        env,
        command_name=command_name,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
        min_duration_frac=min_duration_frac,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        event_trace_tau_s=event_trace_tau_s,
        use_event_trace=use_event_trace,
    )
    return frag_cost
