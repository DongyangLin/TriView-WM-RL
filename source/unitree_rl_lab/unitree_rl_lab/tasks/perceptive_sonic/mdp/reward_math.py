"""Tensor kernels for support and terrain contact rewards."""

from __future__ import annotations
import torch


def swing_clearance_gaussian_kernel(
    clearance_height: torch.Tensor, *, target_clearance: float | torch.Tensor, std: float
) -> torch.Tensor:
    """One-sided positive kernel for actual swing-foot clearance.

    The requested clearance is a lower bound, rather than a height-tracking
    target: once the sole is at least ``target_clearance`` above the highest
    local terrain sample, the kernel is one. Below that bound it follows
    ``exp(-(ReLU(target-clearance)/std)^2)``. Actual-swing and ray-validity
    gates are intentionally left to the environment-facing reward.
    """
    # A static configuration scalar must not force a device sync per imagined step.
    if isinstance(target_clearance, (float, int)):
        target = target_clearance
        invalid = target < 0.
    else:
        target = torch.as_tensor(target_clearance, dtype=clearance_height.dtype, device=clearance_height.device)
        invalid = bool((target < 0.).any())
    if invalid:
        raise ValueError("target_clearance must be non-negative")
    if std <= 0.0:
        raise ValueError("std must be positive")
    clearance = torch.nan_to_num(clearance_height, nan=-1000.0, posinf=1000.0, neginf=-1000.0)
    error = torch.relu(target - clearance)
    return torch.exp(-torch.square(error / float(std)))


def sanitize_nonfinite(
    x: torch.Tensor, *, nan: float = 0.0, posinf: float = 1000000.0, neginf: float = -1000000.0
) -> torch.Tensor:
    """Replace NaN/±Inf so downstream products cannot resurrect NaNs."""
    return torch.nan_to_num(x, nan=float(nan), posinf=float(posinf), neginf=float(neginf))


def gated_sum(
    per_item: torch.Tensor, gate: torch.Tensor, *, max_penalty: float | None = None
) -> torch.Tensor:
    """Sum ``gate * per_item`` without ``0 * inf → NaN``.

    Inactive lanes are zeroed with ``where`` *before* scaling so PhysX force
    blow-ups cannot poison the batch through a zero gate.
    """
    per = sanitize_nonfinite(per_item, nan=0.0, posinf=1000000.0, neginf=0.0)
    g = sanitize_nonfinite(gate.to(dtype=per.dtype), nan=0.0, posinf=1.0, neginf=0.0)
    contrib = torch.where(g > 0.0, g * per, torch.zeros_like(per))
    loss = contrib.sum(dim=-1) if contrib.ndim > 1 else contrib
    if max_penalty is not None:
        loss = loss.clamp(max=float(max_penalty))
        return sanitize_nonfinite(loss, nan=0.0, posinf=float(max_penalty), neginf=0.0)
    return sanitize_nonfinite(loss, nan=0.0, posinf=0.0, neginf=0.0)


def footprint_support_fraction(
    terrain_z: torch.Tensor,
    *,
    support_eps: float,
    expected_sole_z: torch.Tensor | None = None,
    max_height_error: float | None = None,
    soft: bool = False,
    soft_scale: float | None = None,
) -> torch.Tensor:
    """Fraction of footprint rays supported near the first-contact plane.

    The highest finite terrain sample defines the horizontal sole plane that
    would make first contact. Missing rays and samples farther than
    ``support_eps`` below that plane are unsupported.

    With ``soft=True``, ray membership and the optional height gate become
    sigmoid soft-counts so small terrain noise does not flip the fraction.
    """
    if terrain_z.ndim < 2:
        raise ValueError("terrain_z must have a footprint-ray dimension")
    finite = torch.isfinite(terrain_z)
    top = (
        torch.where(finite, terrain_z, torch.full_like(terrain_z, -torch.inf))
        .max(dim=-1, keepdim=True)
        .values
    )
    if not soft:
        supported = finite & ((top - terrain_z).abs() < float(support_eps))
        fraction = supported.float().mean(dim=-1)
        if expected_sole_z is not None:
            if max_height_error is None:
                raise ValueError("max_height_error is required with expected_sole_z")
            if expected_sole_z.shape != terrain_z.shape[:-1]:
                raise ValueError(
                    f"Expected sole Z shape {terrain_z.shape[:-1]}, got {expected_sole_z.shape}"
                )
            height_ok = torch.isfinite(top.squeeze(-1)) & (
                (top.squeeze(-1) - expected_sole_z).abs() <= float(max_height_error)
            )
            fraction = fraction * height_ok.float()
        return fraction
    scale = max(
        float(soft_scale) if soft_scale is not None else max(0.25 * float(support_eps), 0.0001),
        0.0001,
    )
    safe_z = torch.where(finite, terrain_z, top.expand_as(terrain_z))
    depth = top - safe_z
    s_ray = torch.sigmoid((float(support_eps) - depth) / scale)
    s_ray = torch.where(finite, s_ray, torch.zeros_like(s_ray))
    has_top = torch.isfinite(top.squeeze(-1))
    fraction = s_ray.mean(dim=-1) * has_top.float()
    if expected_sole_z is not None:
        if max_height_error is None:
            raise ValueError("max_height_error is required with expected_sole_z")
        if expected_sole_z.shape != terrain_z.shape[:-1]:
            raise ValueError(
                f"Expected sole Z shape {terrain_z.shape[:-1]}, got {expected_sole_z.shape}"
            )
        expected_ok = torch.isfinite(expected_sole_z)
        err = (top.squeeze(-1) - expected_sole_z).abs()
        err_ok = torch.isfinite(err)
        h_scale = max(4.0 * scale, 0.02)
        safe_err = torch.where(err_ok, err, torch.zeros_like(err)).clamp(max=1000.0)
        g_h = torch.sigmoid((float(max_height_error) - safe_err) / h_scale)
        g_h = torch.where(has_top & expected_ok & err_ok, g_h, torch.zeros_like(g_h))
        fraction = fraction * g_h
    return sanitize_nonfinite(fraction, nan=0.0, posinf=1.0, neginf=0.0)


def footprint_guard_drop_fraction(
    inner_terrain_z: torch.Tensor,
    outer_terrain_z: torch.Tensor,
    *,
    support_eps: float,
    edge_drop: float,
    outer_grid_shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure terrain that drops just outside an otherwise supported sole.

    ``inner_terrain_z`` is the normal sole footprint and establishes the
    first-contact plane.  ``outer_terrain_z`` is the same grid expanded by a
    fixed margin.  Only its one-cell perimeter is the guard ring; the
    overlapping interior deliberately does not contribute.  This makes the
    signal an *edge margin* diagnostic rather than a second foothold-support
    penalty.

    Returns ``(inner_support, guard_drop_fraction, guard_drop_any)``.  The
    caller owns contact / touchdown gating so this tensor-only helper can be
    used identically by rewards and formal evaluation.
    """
    if inner_terrain_z.ndim != 2 or outer_terrain_z.ndim != 2:
        raise ValueError("inner_terrain_z and outer_terrain_z must be (N, R)")
    if inner_terrain_z.shape[0] != outer_terrain_z.shape[0]:
        raise ValueError("inner and outer footprints must have the same batch size")
    ny, nx = (int(outer_grid_shape[0]), int(outer_grid_shape[1]))
    if ny < 3 or nx < 3 or outer_terrain_z.shape[1] != ny * nx:
        raise ValueError(
            f"outer terrain rays {outer_terrain_z.shape[1]} do not match grid {outer_grid_shape}"
        )
    inner_support = footprint_support_fraction(inner_terrain_z, support_eps=support_eps)
    finite_inner = torch.isfinite(inner_terrain_z)
    top = (
        torch.where(finite_inner, inner_terrain_z, torch.full_like(inner_terrain_z, -torch.inf))
        .max(dim=-1)
        .values
    )
    finite_outer = torch.isfinite(outer_terrain_z)
    drop = top.unsqueeze(-1) - outer_terrain_z
    guard = torch.ones((ny, nx), dtype=torch.bool, device=outer_terrain_z.device)
    guard[1:-1, 1:-1] = False
    guard = guard.flatten().unsqueeze(0)
    dropped = guard & finite_outer & torch.isfinite(top).unsqueeze(-1) & (drop > float(edge_drop))
    count = guard.sum(dim=-1).clamp_min(1)
    fraction = dropped.float().sum(dim=-1) / count.float()
    return (inner_support, fraction, dropped.any(dim=-1).float())


def unsupported_touchdown_binary_loss(
    support: torch.Tensor, gate: torch.Tensor, *, min_support: float = 1.0
) -> torch.Tensor:
    """Binary touchdown pulse for a gated foot below ``min_support``."""
    if not 0.0 < float(min_support) <= 1.0:
        raise ValueError(f"min_support must lie in (0, 1]; got {min_support}")
    support = sanitize_nonfinite(support, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    incomplete = (support < float(min_support)).to(dtype=torch.float32)
    return gated_sum(incomplete, gate)


def feet_stumble_loss(
    forces_w: torch.Tensor, *, ratio: float = 3.0, min_xy_force: float = 1.0
) -> torch.Tensor:
    """SSR / Humanoid-Gym stumble: ``Σ_i 1(‖F_xy,i‖ > ratio |F_z,i|)``.

    ``forces_w`` is ``(N, N_f, 3)``. Output is ``(N,)`` in ``{0, …, N_f}``.
    ``min_xy_force`` ignores PhysX jitter (``0 > 0`` is already false; a 1 N
    floor drops sub-Newton swing residuals without changing real riser hits).
    """
    forces = sanitize_nonfinite(forces_w, nan=0.0, posinf=1000000.0, neginf=-1000000.0)
    force_xy = torch.linalg.norm(forces[..., :2], dim=-1)
    force_z = forces[..., 2].abs()
    hit = (force_xy > float(ratio) * force_z) & (force_xy > float(min_xy_force))
    return hit.float().sum(dim=-1)
