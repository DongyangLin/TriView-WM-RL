"""Isaac Lab sub-terrain wrapper: pyramid stairs with per-ring random rise.

Official Isaac Lab only ships uniform-rise ``HfPyramidStairsTerrainCfg``.
This subclasses that cfg and swaps the generator.
"""

from __future__ import annotations

from isaaclab.terrains.height_field.hf_terrains import _terrain_origin
from isaaclab.terrains.height_field.hf_terrains_cfg import HfPyramidStairsTerrainCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass

from .random_pyramid_stairs_hf import random_pyramid_stairs_height_field


@height_field_to_mesh
def random_pyramid_stairs_terrain(difficulty: float, cfg: HfRandomPyramidStairsTerrainCfg):
    heights = random_pyramid_stairs_height_field(difficulty, cfg)
    return heights, _terrain_origin(heights, cfg)


@configclass
class HfRandomPyramidStairsTerrainCfg(HfPyramidStairsTerrainCfg):
    """Pyramid stairs whose rings have independently sampled rises.

    ``step_height_range`` is interpolated with ``difficulty`` exactly as in
    Isaac Lab, and that scalar is the **per-ring rise upper bound**. Each
    concentric ring samples ``Uniform(step_height_min, h_max)`` (quantized to
    ``vertical_scale``), then accumulates toward the center platform:

        flat → h1 → h2 → h3 → platform
    """

    function = random_pyramid_stairs_terrain

    step_height_min: float = 0.0
    """Lower bound of each ring's rise (in m). Defaults to 0 (a ring may be flat)."""


@configclass
class HfRandomInvertedPyramidStairsTerrainCfg(HfRandomPyramidStairsTerrainCfg):
    """Inverted pyramid: center platform is lowest; each ring drops by a random rise."""

    inverted: bool = True
