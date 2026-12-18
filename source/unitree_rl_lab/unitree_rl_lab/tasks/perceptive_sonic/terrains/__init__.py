"""Custom height-field / mesh terrains for Perceptive SONIC (Isaac Lab wrappers)."""

from .long_course import HfLongSlopeCourseTerrainCfg, HfLongStairCourseTerrainCfg
from .mixed_aspect_terrain import MixedAspectTerrainGenerator, MixedAspectTerrainGeneratorCfg
from .random_pyramid_stairs import (
    HfRandomInvertedPyramidStairsTerrainCfg,
    HfRandomPyramidStairsTerrainCfg,
)
from .scattered_boxes import MeshScatteredBoxesTerrainCfg

__all__ = [
    "HfLongSlopeCourseTerrainCfg",
    "HfLongStairCourseTerrainCfg",
    "MeshScatteredBoxesTerrainCfg",
    "MixedAspectTerrainGenerator",
    "MixedAspectTerrainGeneratorCfg",
    "HfRandomInvertedPyramidStairsTerrainCfg",
    "HfRandomPyramidStairsTerrainCfg",
]
