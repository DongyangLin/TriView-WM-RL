"""Isaac Lab wrappers for long stair / slope corridor courses."""

from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import trimesh

from isaaclab.terrains.height_field.hf_terrains_cfg import (
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
)
from isaaclab.utils import configclass

from .long_course_hf import long_slope_course_height_field, long_stair_course_height_field


def _convert_strip_height_field_to_mesh(
    height_field: np.ndarray,
    horizontal_scale: float,
    vertical_scale: float,
    slope_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """HF→mesh for extruded 1-D courses with solid side walls.

    Stock Isaac Lab applies ``move_x``, ``move_y`` *and* ``move_corners``.
    Corner shifts fire only on ascending risers at the outer y-edge, so the
    up-flight looks sawtoothed while the down-flight stays flush.

    We keep ``move_x`` (vertical risers) and ``move_y`` (solid lateral walls
    against the zero rim) but skip ``move_corners``.
    """
    num_rows, num_cols = height_field.shape
    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    yy, xx = np.meshgrid(y, x)
    hf = height_field.copy()

    if slope_threshold is not None:
        st = float(slope_threshold) * horizontal_scale / vertical_scale
        move_x = np.zeros((num_rows, num_cols), dtype=np.float64)
        move_y = np.zeros((num_rows, num_cols), dtype=np.float64)
        # Along-track risers / drops → vertical faces.
        move_x[: num_rows - 1, :] += (hf[1:num_rows, :] - hf[: num_rows - 1, :] > st)
        move_x[1:num_rows, :] -= (hf[: num_rows - 1, :] - hf[1:num_rows, :] > st)
        # Lateral walls against the zero rim → solid strip sides (no hollow stairs).
        move_y[:, : num_cols - 1] += (hf[:, 1:num_cols] - hf[:, : num_cols - 1] > st)
        move_y[:, 1:num_cols] -= (hf[:, : num_cols - 1] - hf[:, 1:num_cols] > st)
        # Intentionally omit move_corners — that is the ascending sawtooth.
        xx = xx + move_x * horizontal_scale
        yy = yy + move_y * horizontal_scale

    vertices = np.zeros((num_rows * num_cols, 3), dtype=np.float32)
    vertices[:, 0] = xx.flatten()
    vertices[:, 1] = yy.flatten()
    vertices[:, 2] = hf.flatten() * vertical_scale

    triangles = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        triangles[start:stop:2, 0] = ind0
        triangles[start:stop:2, 1] = ind3
        triangles[start:stop:2, 2] = ind1
        triangles[start + 1 : stop : 2, 0] = ind0
        triangles[start + 1 : stop : 2, 1] = ind2
        triangles[start + 1 : stop : 2, 2] = ind3
    return vertices, triangles


def _long_course_to_mesh(
    difficulty: float,
    cfg,
    hf_fn: Callable[[float, object], np.ndarray],
):
    """Convert a long-course HF with a zero rim (for solid side walls).

    Mirrors Isaac Lab's ``height_field_to_mesh`` border layout so ``move_y`` can
    erect lateral walls, but uses the strip-safe converter that skips
    ``move_corners``.
    """
    h_scale = float(cfg.horizontal_scale)
    v_scale = float(cfg.vertical_scale)
    width_pixels = int(cfg.size[0] / h_scale) + 1
    length_pixels = int(cfg.size[1] / h_scale) + 1
    # Same as stock decorator: even border_width=0 still reserves 1 px of zero.
    border_pixels = int(float(cfg.border_width) / h_scale) + 1

    terrain_size = copy.deepcopy(cfg.size)
    inner_w = max(width_pixels - 2 * border_pixels, 1)
    inner_l = max(length_pixels - 2 * border_pixels, 1)
    cfg.size = (inner_w * h_scale, inner_l * h_scale)
    try:
        z_gen = np.asarray(hf_fn(difficulty, cfg), dtype=np.int16)
    finally:
        cfg.size = terrain_size

    heights = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    wx = min(int(z_gen.shape[0]), inner_w)
    ly = min(int(z_gen.shape[1]), inner_l)
    x0 = border_pixels
    y0 = border_pixels
    heights[x0 : x0 + wx, y0 : y0 + ly] = z_gen[:wx, :ly]

    vertices, triangles = _convert_strip_height_field_to_mesh(
        heights, h_scale, v_scale, cfg.slope_threshold
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles)
    x1 = int((terrain_size[0] * 0.5 - 1) / h_scale)
    x2 = int((terrain_size[0] * 0.5 + 1) / h_scale)
    y1 = int((terrain_size[1] * 0.5 - 1) / h_scale)
    y2 = int((terrain_size[1] * 0.5 + 1) / h_scale)
    origin_z = float(np.max(heights[x1:x2, y1:y2]) * v_scale)
    origin = np.array([0.5 * terrain_size[0], 0.5 * terrain_size[1], origin_z])
    return [mesh], origin


def long_stair_course_terrain(difficulty: float, cfg: "HfLongStairCourseTerrainCfg"):
    return _long_course_to_mesh(difficulty, cfg, long_stair_course_height_field)


def long_slope_course_terrain(difficulty: float, cfg: "HfLongSlopeCourseTerrainCfg"):
    return _long_course_to_mesh(difficulty, cfg, long_slope_course_height_field)


@configclass
class HfLongStairCourseTerrainCfg(HfPyramidStairsTerrainCfg):
    """Fixed-rise/tread long stair course with a central spawn pad."""

    function = long_stair_course_terrain

    steps_per_flight: int = 6
    landing_width: float = 0.8
    spawn_platform_width: float = 2.0
    min_step_height_ratio: float = 0.65
    step_width_range: tuple[float, float] = (0.30, 0.30)


@configclass
class HfLongSlopeCourseTerrainCfg(HfPyramidSlopedTerrainCfg):
    """Long forward slope course; slope_range matches PECP rough pyramid slope."""

    function = long_slope_course_terrain

    slope_run: float = 2.5
    landing_width: float = 0.8
    spawn_platform_width: float = 2.0
