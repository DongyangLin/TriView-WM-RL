"""Height-field core for pyramid stairs with per-ring random rise.

Official Isaac Lab ``pyramid_stairs_terrain`` uses a single rise for every ring:

    step_height = lerp(step_height_range, difficulty)

This variant keeps the same concentric-ring topology (flat → rings → platform)
but samples each ring's rise independently in ``[step_height_min, h_max]``,
where ``h_max`` is that official difficulty-mapped height.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def difficulty_step_height_max(difficulty: float, step_height_range: tuple[float, float]) -> float:
    """Official Isaac Lab interpolation: one scalar height at this difficulty."""
    lo, hi = step_height_range
    return float(lo + float(difficulty) * (hi - lo))


def _rand_int_inclusive(rng: Any, lo: int, hi: int) -> int:
    if hi <= lo:
        return int(lo)
    if hasattr(rng, "integers"):
        return int(rng.integers(lo, hi + 1))
    return int(rng.randint(lo, hi + 1))


def random_pyramid_stairs_height_field(
    difficulty: float,
    cfg: Any,
    rng: Any | None = None,
) -> np.ndarray:
    """Generate a discretized height field (int16 vertical units).

    ``cfg`` is duck-typed (Isaac Lab cfg or ``SimpleNamespace``) and must expose
    ``size``, ``horizontal_scale``, ``vertical_scale``, ``step_width``,
    ``step_height_range``, ``platform_width``. Optional: ``inverted``,
    ``step_height_min`` (default 0).

    ``rng`` defaults to the global ``np.random`` module so Isaac Lab's terrain
    cache / seed behaviour matches other stochastic HF terrains.
    """
    if rng is None:
        rng = np.random

    h_max = difficulty_step_height_max(difficulty, cfg.step_height_range)
    h_min = float(getattr(cfg, "step_height_min", 0.0))
    if h_min > h_max:
        h_min = h_max
    sign = -1 if bool(getattr(cfg, "inverted", False)) else 1

    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    step_width = int(cfg.step_width / cfg.horizontal_scale)
    platform_width = int(cfg.platform_width / cfg.horizontal_scale)
    lo_u = int(round(h_min / cfg.vertical_scale))
    hi_u = int(round(h_max / cfg.vertical_scale))

    hf_raw = np.zeros((width_pixels, length_pixels))
    current_step_height = 0
    start_x, start_y = 0, 0
    stop_x, stop_y = width_pixels, length_pixels
    while (stop_x - start_x) > platform_width and (stop_y - start_y) > platform_width:
        start_x += step_width
        stop_x -= step_width
        start_y += step_width
        stop_y -= step_width
        current_step_height += sign * _rand_int_inclusive(rng, lo_u, hi_u)
        hf_raw[start_x:stop_x, start_y:stop_y] = current_step_height

    return np.rint(hf_raw).astype(np.int16)
