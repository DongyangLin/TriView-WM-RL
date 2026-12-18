"""Body-name aligned sidecar contact legality, without duration costs."""

from __future__ import annotations
import math
import torch


def legal_contact_support_mean(support, expected, actual, confidence):
    """Legacy quality conditional on legal actual contact."""
    legal = expected.bool() & actual.bool()
    weight = torch.where(legal, confidence, torch.zeros_like(confidence))
    numer = (torch.where(legal, support, torch.zeros_like(support)) * weight).sum(-1)
    denom = weight.sum(-1)
    return torch.where(denom > 1e-06, numer / denom.clamp_min(1e-06), torch.zeros_like(denom))


def legal_contact_support_deficit(support, expected, actual):
    """Sum ``(1-rho)^2`` over sidecar-legal, actually contacting feet."""
    if support.shape != expected.shape or support.shape != actual.shape:
        raise ValueError("Support and contact masks must have matching shapes")
    if support.ndim != 2:
        raise ValueError("Support and contact masks must be [B,N]")
    clean = torch.nan_to_num(support, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    legal_actual = expected.bool() & actual.bool()
    deficit = torch.relu(1.0 - clean).square()
    return torch.where(legal_actual, deficit, torch.zeros_like(deficit)).sum(-1)


def one_sided_contact_cost(expected, actual):
    """Binary [B,N] truth table, summed over bodies (not averaged)."""
    if expected.shape != actual.shape or expected.ndim != 2:
        raise ValueError("Expected matching [B,N] contact masks")
    return (~expected.bool() & actual.bool()).float().sum(-1)


def expand_sidecar_contact_mask(reference, sidecar_body_names, sensor_body_names):
    """Unlisted bodies have no allowed contact; align by identity, never position."""
    names = list(sidecar_body_names)
    if reference.ndim != 2 or reference.shape[1] != len(names):
        raise ValueError("Sidecar mask columns must match sidecar_body_names")
    if len(set(names)) != len(names) or len(set(sensor_body_names)) != len(sensor_body_names):
        raise ValueError("Duplicate contact body names")
    if any((name not in sensor_body_names for name in names)):
        raise ValueError("Sidecar contact body missing from sensor")
    expected = torch.zeros(
        (reference.shape[0], len(sensor_body_names)), dtype=torch.bool, device=reference.device
    )
    ids = [sensor_body_names.index(name) for name in names]
    expected[:, ids] = reference > 0.5
    return expected


def _require_finite_cpu(t: torch.Tensor, what: str) -> None:
    """Unit-test / CPU fail-loud. CUDA training must not sync here every step."""
    if t.device.type != "cpu":
        return
    if not bool(torch.isfinite(t).all().item()):
        raise RuntimeError(f"Nonfinite {what}")


def _resolve_undesired_body_cache(env, sensor, sensor_cfg, threshold, overrides):
    """Cache body index list + per-body force thresholds on the env."""
    overrides = overrides or {}
    key = (
        sensor_cfg.name,
        id(sensor),
        float(threshold),
        tuple(sorted(((str(k), float(v)) for k, v in overrides.items()))),
    )
    cache = getattr(env, "_sidecar_undesired_body_cache", None)
    if cache is not None and cache.get("key") == key:
        return cache
    ids = sensor_cfg.body_ids
    selected = list(range(len(sensor.body_names)))[ids] if isinstance(ids, slice) else list(ids)
    body_names = [sensor.body_names[i] for i in selected]
    if any((name not in body_names for name in overrides)):
        raise ValueError("Threshold override body missing from sensor")
    threshold_values = [float(overrides.get(name, threshold)) for name in body_names]
    if any((not math.isfinite(value) or value < 0.0 for value in threshold_values)):
        raise ValueError("Contact force thresholds must be finite and nonnegative")
    thresholds = sensor.data.net_forces_w.new_tensor(threshold_values)
    cache = {"key": key, "selected": selected, "body_names": body_names, "thresholds": thresholds}
    env._sidecar_undesired_body_cache = cache
    return cache


def sidecar_undesired_contacts(
    env,
    sensor_cfg,
    sidecar_body_names,
    command_name="motion",
    threshold=20.0,
    force_threshold_overrides=None,
):
    """All-body sum((1-c_ref)*c_actual); absent sidecar bodies have c_ref=0.

    No confidence weighting, duration minimum, debounce, or event trace.
    Missing/nonfinite reference data fails loudly on CPU (unit tests). On CUDA
    training we deliberately avoid per-step ``torch._assert_async`` / ``.item()``
    — those can stall collection for minutes when the device is in a bad state
    (observed ~170s/iter vs ~5s on the ActionDynamics baseline). Nonfinite CUDA
    values are treated as no-contact / no-permission (fail-safe, not fail-loud).
    All bodies use current net forces, not the legacy non-foot history peak.
    To extend allowed hands, provide matching sidecar columns AND body names.
    """
    command = env.command_manager.get_term(command_name)
    expected_fn = getattr(command, "reference_contact_mask", None)
    if not callable(expected_fn):
        raise RuntimeError("Sidecar contact mask is required")
    expected = expected_fn()
    _require_finite_cpu(expected, "sidecar contact mask")
    sensor = env.scene.sensors[sensor_cfg.name]
    cache = _resolve_undesired_body_cache(
        env, sensor, sensor_cfg, threshold, force_threshold_overrides
    )
    thresholds = cache["thresholds"]
    if thresholds.device != sensor.data.net_forces_w.device:
        thresholds = thresholds.to(device=sensor.data.net_forces_w.device)
        cache["thresholds"] = thresholds
    forces = sensor.data.net_forces_w[:, cache["selected"]]
    _require_finite_cpu(forces, "contact forces")
    if forces.device.type == "cuda":
        forces = torch.nan_to_num(forces, nan=0.0, posinf=0.0, neginf=0.0)
        expected = torch.nan_to_num(expected, nan=0.0, posinf=0.0, neginf=0.0)
    expected = expand_sidecar_contact_mask(expected, sidecar_body_names, cache["body_names"])
    actual = forces.norm(dim=-1) > thresholds
    return one_sided_contact_cost(expected, actual)
