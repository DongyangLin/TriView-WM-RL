"""Fixed test mesh. Keep the gap columns even though the schedule skips them."""

from isaaclab.terrains import HfSteppingStonesTerrainCfg

from triview.sim.terrain.config import TRIVIEW_TERRAIN_CFG
from .long_course import HfLongSlopeCourseTerrainCfg, HfLongStairCourseTerrainCfg
from .mixed_aspect_terrain import MixedAspectTerrainGenerator, MixedAspectTerrainGeneratorCfg
from .random_pyramid_stairs import HfRandomInvertedPyramidStairsTerrainCfg, HfRandomPyramidStairsTerrainCfg


def evaluation_terrain():
    square = TRIVIEW_TERRAIN_CFG.copy().sub_terrains
    stairs = dict(step_height_range=(0.05, 0.2), step_width=0.4, platform_width=3.0, border_width=1.0)
    square.update(
        gaps=HfSteppingStonesTerrainCfg(
            stone_height_max=0.15,
            stone_width_range=(1.5, 2.0),
            stone_distance_range=(0.05, 0.3),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),
        random_pyramid_stairs=HfRandomPyramidStairsTerrainCfg(**stairs),
        random_inverse_pyramid_stairs=HfRandomInvertedPyramidStairsTerrainCfg(**stairs),
    )
    flat = 0.1 / (23 / 33)
    for name, cfg in square.items():
        cfg.convert_to_heightfield = False  # Keep strip walls and gap faces in the collision mesh.
        weight = 0.15 if name.endswith("stairs") else 0.125 if name == "gaps" else 0.1
        cfg.proportion = flat if name == "flat" else weight * (1 - flat) / 1.125
    strip = dict(
        long_stair_course=HfLongStairCourseTerrainCfg(
            proportion=0.7,
            step_height_range=(0.05, 0.2),
            step_width=0.3,
            platform_width=2.0,
            border_width=0.0,
        ),
        long_slope_course=HfLongSlopeCourseTerrainCfg(
            proportion=0.3, slope_range=(0.0, 0.5), platform_width=2.0, border_width=0.0
        ),
    )
    return MixedAspectTerrainGeneratorCfg(
        class_type=MixedAspectTerrainGenerator,
        seed=42,
        size=(10.0, 10.0),
        border_width=20.0,
        num_rows=12,
        num_cols=33,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        sub_terrains=square,
        normal_sub_terrains=square,
        strip_sub_terrains=strip,
    )
