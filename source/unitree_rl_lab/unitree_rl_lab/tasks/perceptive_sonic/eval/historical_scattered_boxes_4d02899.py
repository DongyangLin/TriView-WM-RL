"""Mesh sub-terrain: randomly scattered boxes with optional 2-high stacks.

Port of mjlab ``ScatteredBoxesTerrainCfg`` to Isaac Lab's mesh SubTerrain API.
The mjlab fixture was specified on a fixed 20 m × 20 m patch with
``density_range=(50, 500)``.  PECP square tiles here are 10 m × 10 m, so the
default density is area-scaled by ``(10/20)^2 = 0.25`` → ``(12, 125)``.  Box
footprint / height ranges are absolute metres and stay unchanged.
"""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


def _lerp(a: float, b: float, t: float) -> float:
    return float(a) + (float(b) - float(a)) * float(t)


def _sample_biased_range(
    lo: float,
    hi: float,
    *,
    mean_frac: float,
    concentration: float = 5.0,
) -> float:
    """Sample in ``[lo, hi]`` with a Beta bias toward ``mean_frac`` of the span."""
    mu = float(np.clip(mean_frac, 0.05, 0.95))
    alpha = mu * concentration
    beta = (1.0 - mu) * concentration
    u = float(np.random.beta(alpha, beta))
    return float(lo) + u * (float(hi) - float(lo))


def _make_plane(size: tuple[float, float], height: float = 0.0) -> trimesh.Trimesh:
    """Axis-aligned ground plane spanning ``[0, size]`` at constant ``height``."""
    vertices = np.array(
        [
            [size[0], size[1], height],
            [size[0], 0.0, height],
            [0.0, size[1], height],
            [0.0, 0.0, height],
        ],
        dtype=np.float64,
    )
    faces = np.array([[1, 0, 2], [2, 3, 1]], dtype=np.int64)
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def _make_yawed_box(
    *,
    length: float,
    width: float,
    height: float,
    x: float,
    y: float,
    z: float,
    yaw: float,
) -> trimesh.Trimesh:
    """Box centred at ``(x, y, z)`` with a pure yaw about +Z."""
    transform = np.eye(4, dtype=np.float64)
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    transform[0, 0] = c
    transform[0, 1] = -s
    transform[1, 0] = s
    transform[1, 1] = c
    transform[0:3, 3] = (float(x), float(y), float(z))
    return trimesh.creation.box(
        (max(1e-6, float(length)), max(1e-6, float(width)), max(1e-6, float(height))),
        transform=transform,
    )


def scattered_boxes_terrain(
    difficulty: float, cfg: "MeshScatteredBoxesTerrainCfg"
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a flat pad with randomly placed (optionally stacked) boxes.

    Difficulty in ``[0, 1]`` raises density / height and shrinks typical
    length/width means, matching the mjlab curriculum ladder.
    """
    d = float(np.clip(difficulty, 0.0, 1.0))
    size_x = float(cfg.size[0])
    size_y = float(cfg.size[1])
    cx = 0.5 * size_x
    cy = 0.5 * size_y
    origin = np.asarray((cx, cy, 0.0), dtype=np.float64)

    meshes: list[trimesh.Trimesh] = [_make_plane(cfg.size, height=0.0)]

    num_boxes = int(
        round(_lerp(float(cfg.density_range[0]), float(cfg.density_range[1]), d))
    )
    num_boxes = max(int(cfg.density_range[0]), min(int(cfg.density_range[1]), num_boxes))
    stack_frac = _lerp(cfg.stack_fraction_range[0], cfg.stack_fraction_range[1], d)
    num_stacked = int(round(num_boxes * stack_frac))
    num_ground = max(1, num_boxes - num_stacked)

    length_mean = _lerp(cfg.length_mean_frac_range[0], cfg.length_mean_frac_range[1], d)
    width_mean = _lerp(cfg.width_mean_frac_range[0], cfg.width_mean_frac_range[1], d)
    height_mean = _lerp(cfg.height_mean_frac_range[0], cfg.height_mean_frac_range[1], d)

    def sample_size() -> tuple[float, float, float]:
        length = _sample_biased_range(
            cfg.box_length_range[0],
            cfg.box_length_range[1],
            mean_frac=length_mean,
            concentration=cfg.size_concentration,
        )
        width = _sample_biased_range(
            cfg.box_width_range[0],
            cfg.box_width_range[1],
            mean_frac=width_mean,
            concentration=cfg.size_concentration,
        )
        height = _sample_biased_range(
            cfg.box_height_range[0],
            cfg.box_height_range[1],
            mean_frac=height_mean,
            concentration=cfg.size_concentration,
        )
        return length, width, height

    pad_half = 0.5 * float(cfg.platform_width)
    border = float(cfg.border_width)
    # (x, y, length, width, height, yaw, radius)
    ground: list[tuple[float, float, float, float, float, float, float]] = []

    for _ in range(num_ground):
        placed = False
        for _attempt in range(int(cfg.max_place_attempts)):
            length, width, height = sample_size()
            yaw = float(np.random.uniform(0.0, 2.0 * np.pi))
            radius = 0.5 * float(np.hypot(length, width))
            lo_x = border + radius
            hi_x = size_x - border - radius
            lo_y = border + radius
            hi_y = size_y - border - radius
            if hi_x <= lo_x or hi_y <= lo_y:
                break
            x = float(np.random.uniform(lo_x, hi_x))
            y = float(np.random.uniform(lo_y, hi_y))
            if abs(x - cx) <= pad_half + radius and abs(y - cy) <= pad_half + radius:
                continue
            overlap = False
            for ox, oy, _ol, _ow, _oh, _oyaw, orad in ground:
                if (x - ox) ** 2 + (y - oy) ** 2 < (radius + orad) ** 2:
                    overlap = True
                    break
            if overlap:
                continue
            ground.append((x, y, length, width, height, yaw, radius))
            placed = True
            break
        if not placed:
            length, width, height = sample_size()
            yaw = float(np.random.uniform(0.0, 2.0 * np.pi))
            radius = 0.5 * float(np.hypot(length, width))
            lo_x = border + radius
            hi_x = size_x - border - radius
            lo_y = border + radius
            hi_y = size_y - border - radius
            if hi_x <= lo_x or hi_y <= lo_y:
                continue
            x = float(np.random.uniform(lo_x, hi_x))
            y = float(np.random.uniform(lo_y, hi_y))
            if abs(x - cx) <= pad_half + radius and abs(y - cy) <= pad_half + radius:
                dx, dy = x - cx, y - cy
                norm = max(1e-6, float(np.hypot(dx, dy)))
                scale = (pad_half + radius + 0.05) / norm
                x = cx + dx * scale
                y = cy + dy * scale
            ground.append((x, y, length, width, height, yaw, radius))

    for x, y, length, width, height, yaw, _radius in ground:
        meshes.append(
            _make_yawed_box(
                length=length,
                width=width,
                height=height,
                x=x,
                y=y,
                z=height / 2.0,
                yaw=yaw,
            )
        )

    if ground and num_stacked > 0:
        n_stack = min(num_stacked, len(ground))
        stack_indices = np.random.choice(len(ground), size=n_stack, replace=False)
        for idx in np.atleast_1d(stack_indices):
            bx, by, bl, bw, bh, byaw, _br = ground[int(idx)]
            length, width, height = sample_size()
            length = min(length, bl * 0.90)
            width = min(width, bw * 0.90)
            length = max(length, cfg.box_length_range[0] * 0.5)
            width = max(width, cfg.box_width_range[0] * 0.5)
            jitter_x = float(np.random.uniform(-0.05, 0.05) * (bl - length))
            jitter_y = float(np.random.uniform(-0.05, 0.05) * (bw - width))
            c, s = np.cos(byaw), np.sin(byaw)
            wx = bx + c * jitter_x - s * jitter_y
            wy = by + s * jitter_x + c * jitter_y
            meshes.append(
                _make_yawed_box(
                    length=length,
                    width=width,
                    height=height,
                    x=wx,
                    y=wy,
                    z=bh + height / 2.0,
                    yaw=byaw + float(np.random.uniform(-0.15, 0.15)),
                )
            )

    return meshes, origin


@configclass
class MeshScatteredBoxesTerrainCfg(SubTerrainBaseCfg):
    """10 m × 10 m field of randomly scattered boxes with optional 2-high stacks.

    Area-scaled from the mjlab 20 m × 20 m fixture ``density_range=(50, 500)``:
    default ``density_range=(12, 125)`` keeps the same boxes-per-m² ladder.
    """

    function = scattered_boxes_terrain

    box_length_range: tuple[float, float] = (0.50, 2.00)
    """Box length (along local x) range in metres."""

    box_width_range: tuple[float, float] = (0.30, 1.00)
    """Box width (along local y) range in metres."""

    box_height_range: tuple[float, float] = (0.05, 0.20)
    """Box height range in metres."""

    density_range: tuple[int, int] = (12, 125)
    """Absolute box count on the tile.  Defaults are 0.25× the mjlab 20×20 counts."""

    stack_fraction_range: tuple[float, float] = (0.08, 0.22)
    """Fraction of total boxes that sit on top of another (max stack height = 2)."""

    platform_width: float = 2.0
    """Clear spawn pad at the tile centre (no boxes)."""

    border_width: float = 0.5
    """Keep-out margin from the tile edge when placing box centres."""

    max_place_attempts: int = 80
    """Rejection-sampling attempts per ground box before a relaxed fallback."""

    length_mean_frac_range: tuple[float, float] = (0.72, 0.28)
    """Mean fraction of ``box_length_range`` at difficulty 0 / 1 (large → small)."""

    width_mean_frac_range: tuple[float, float] = (0.72, 0.28)
    """Mean fraction of ``box_width_range`` at difficulty 0 / 1 (large → small)."""

    height_mean_frac_range: tuple[float, float] = (0.25, 0.75)
    """Mean fraction of ``box_height_range`` at difficulty 0 / 1 (low → high)."""

    size_concentration: float = 5.0
    """Beta concentration for size sampling (higher → tighter around the mean)."""
