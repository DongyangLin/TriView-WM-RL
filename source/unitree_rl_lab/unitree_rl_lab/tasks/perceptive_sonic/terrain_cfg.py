"""Terrain generator for Perceptive SONIC Teacher.

Based on locomotion ``HIM_TERRAINS_CFG``, with fewer / shorter pyramid stairs
(roughly half the stair rings, lower max step height).

``PECP_SONIC_TERRAIN_CFG`` is the train / default-eval mesh.  It joins two
native terrain banks: the historical 10 x 10 m square PECP suite and narrow
18 x 1.2 m bidirectional stair/slope strips.  The banks share one origin table
for curriculum/reset, but neither aspect ratio alters the other's geometry.

``PECP_SONIC_UNSEEN_TERRAIN_CFG`` is an OOD eval pack: same PECP mix plus
random-rise stairs (``random_pyramid_stairs`` / ``random_inverse_pyramid_stairs``)
and ``gaps`` (kept for formal ``v*_test_unseen`` schedules; train mesh stays nogaps).
Use it for test schedules, not for training.

Formal PECP uses ``difficulty_range=(0.0, 1.0)`` and ``num_rows=12`` so curriculum
starts near-flat and climbs in finer steps (paired with strict promotion thresholds
and ``max_init_terrain_level=0`` in the env scene cfg).
"""

from __future__ import annotations
import numpy as np
from isaaclab.terrains import (
    HfDiscreteObstaclesTerrainCfg,
    HfInvertedPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfSteppingStonesTerrainCfg,
    MeshPlaneTerrainCfg,
    TerrainGeneratorCfg,
)
from unitree_rl_lab.tasks.perceptive_sonic.terrains import (
    HfLongSlopeCourseTerrainCfg,
    HfLongStairCourseTerrainCfg,
    HfRandomInvertedPyramidStairsTerrainCfg,
    HfRandomPyramidStairsTerrainCfg,
    MeshScatteredBoxesTerrainCfg,
    MixedAspectTerrainGenerator,
    MixedAspectTerrainGeneratorCfg,
)
from .eval import historical_scattered_boxes_4d02899 as historical_boxes

_EXTRA_DISCRETE_COLS = 2
_SQUARE_NUM_COLS = 23
_STRIP_NUM_COLS = 10
_TOTAL_NUM_COLS = _SQUARE_NUM_COLS + _STRIP_NUM_COLS
_SQUARE_BANK_SHARE = _SQUARE_NUM_COLS / _TOTAL_NUM_COLS
_D2B_SQUARE_NUM_COLS = 45
_D2B_STRIP_NUM_COLS = 5
_D2B_TOTAL_NUM_COLS = _D2B_SQUARE_NUM_COLS + _D2B_STRIP_NUM_COLS
_D2B_SQUARE_BANK_SHARE = _D2B_SQUARE_NUM_COLS / _D2B_TOTAL_NUM_COLS
_D2B_LONG_STAIR_SHARE = 0.6
_D2B_LONG_SLOPE_SHARE = 0.4
_FLAT_PROPORTION = 0.1 / _SQUARE_BANK_SHARE
_D2B_FLAT_PROPORTION = 0.1 / _D2B_SQUARE_BANK_SHARE
_LONG_STAIR_SHARE = 0.7
_LONG_SLOPE_SHARE = 0.3
_HARD_BUDGET = 1.0 - _FLAT_PROPORTION
_SQUARE_TILE_SIZE = (10.0, 10.0)
_STRIP_TILE_SIZE = (18.0, 1.2)
_STAIR_STEP_WIDTH = 0.4
_STAIR_STEP_HEIGHT_RANGE = (0.05, 0.2)
_STAIR_STEP_HEIGHT_MIN = 0.0
_STAIR_PLATFORM_WIDTH = 3.0
_SLOPE_RANGE = (0.0, 0.5)
_STAIR_PROPORTION_RAW = 0.15
_GAPS_PROPORTION_RAW = 0.125
_STAIR_KW = dict(
    proportion=_STAIR_PROPORTION_RAW,
    step_height_range=_STAIR_STEP_HEIGHT_RANGE,
    step_width=_STAIR_STEP_WIDTH,
    platform_width=_STAIR_PLATFORM_WIDTH,
    border_width=1.0,
)
_RANDOM_STAIR_KW = dict(_STAIR_KW, step_height_min=_STAIR_STEP_HEIGHT_MIN)
_LONG_STAIR_KW = dict(
    step_height_range=_STAIR_STEP_HEIGHT_RANGE,
    step_width=0.3,
    platform_width=2.0,
    border_width=0.0,
    steps_per_flight=6,
    landing_width=0.8,
    spawn_platform_width=2.0,
)
_LONG_SLOPE_KW = dict(
    slope_range=_SLOPE_RANGE,
    platform_width=2.0,
    border_width=0.0,
    slope_run=2.5,
    landing_width=0.8,
    spawn_platform_width=2.0,
)
_GAPS_KW = dict(
    proportion=_GAPS_PROPORTION_RAW,
    stone_height_max=0.15,
    stone_width_range=(1.5, 2.0),
    stone_distance_range=(0.05, 0.3),
    holes_depth=-5.0,
    platform_width=2.5,
    border_width=1.0,
)


def _scale_hard_proportion(raw: float, *, hard_raw_total: float) -> float:
    return float(raw) * (_HARD_BUDGET / max(float(hard_raw_total), 1e-06))


def _square_sub_terrains(
    *,
    include_random_stairs: bool,
    include_gaps: bool = False,
    flat_proportion: float = _FLAT_PROPORTION,
    obstacle_terrain_name: str = "scattered_boxes",
) -> dict:
    if obstacle_terrain_name not in ("discrete_obstacles", "scattered_boxes"):
        raise ValueError(
            f"obstacle_terrain_name must be 'discrete_obstacles' or 'scattered_boxes', got {obstacle_terrain_name!r}"
        )
    hard_raw = {
        "pyramid_stairs": _STAIR_PROPORTION_RAW,
        "inverse_pyramid_stairs": _STAIR_PROPORTION_RAW,
        "rough_pyramid_slope": 0.1,
        "rough": 0.1,
        "random_grid": 0.1,
        obstacle_terrain_name: 0.1,
    }
    if include_gaps:
        hard_raw["gaps"] = _GAPS_PROPORTION_RAW
    if include_random_stairs:
        hard_raw["random_pyramid_stairs"] = _STAIR_PROPORTION_RAW
        hard_raw["random_inverse_pyramid_stairs"] = _STAIR_PROPORTION_RAW
    hard_raw_total = sum(hard_raw.values())
    hard_budget = 1.0 - float(flat_proportion)

    def hp(name: str) -> float:
        return float(hard_raw[name]) * hard_budget / max(hard_raw_total, 1e-06)

    sub = {
        "flat": MeshPlaneTerrainCfg(proportion=float(flat_proportion)),
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            **dict(_STAIR_KW, proportion=hp("pyramid_stairs"))
        ),
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            **dict(_STAIR_KW, proportion=hp("inverse_pyramid_stairs"))
        ),
        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=hp("rough_pyramid_slope"),
            slope_range=_SLOPE_RANGE,
            platform_width=_STAIR_PLATFORM_WIDTH,
            border_width=1.0,
        ),
    }
    if obstacle_terrain_name == "discrete_obstacles":
        sub["discrete_obstacles"] = HfDiscreteObstaclesTerrainCfg(
            proportion=hp("discrete_obstacles"),
            obstacle_height_mode="choice",
            obstacle_height_range=(0.04, 0.1),
            obstacle_width_range=(0.4, 0.6),
            platform_width=_STAIR_PLATFORM_WIDTH,
            border_width=1.0,
            num_obstacles=120,
        )
    sub["rough"] = HfRandomUniformTerrainCfg(
        proportion=hp("rough"), noise_range=(0.05, 0.12), noise_step=0.01, border_width=1.0
    )
    sub["random_grid"] = HfDiscreteObstaclesTerrainCfg(
        proportion=hp("random_grid"),
        obstacle_height_mode="fixed",
        obstacle_width_range=(0.4, 1.2),
        obstacle_height_range=(0.02, 0.2),
        num_obstacles=150,
        platform_width=1.5,
        border_width=0.5,
    )
    if obstacle_terrain_name == "scattered_boxes":
        sub["scattered_boxes"] = MeshScatteredBoxesTerrainCfg(
            proportion=hp("scattered_boxes"), platform_width=_STAIR_PLATFORM_WIDTH, border_width=0.5
        )
    if include_gaps:
        sub["gaps"] = HfSteppingStonesTerrainCfg(**dict(_GAPS_KW, proportion=hp("gaps")))
    if include_random_stairs:
        sub["random_pyramid_stairs"] = HfRandomPyramidStairsTerrainCfg(
            **dict(_RANDOM_STAIR_KW, proportion=hp("random_pyramid_stairs"))
        )
        sub["random_inverse_pyramid_stairs"] = HfRandomInvertedPyramidStairsTerrainCfg(
            **dict(_RANDOM_STAIR_KW, proportion=hp("random_inverse_pyramid_stairs"))
        )
    return sub


def _with_discrete_columns(sub_terrains: dict, original_num_cols: int, extra_cols: int = 2) -> dict:
    """Preserve every original curriculum column type, then append discrete.

    Reweighting the raw mixture would redistribute existing columns. Freeze its
    realised integer counts using Isaac's exact curriculum assignment instead.
    This preserves type counts/order, not the old random mesh or world origins.
    """
    if "discrete_obstacles" in sub_terrains or "scattered_boxes" not in sub_terrains:
        raise ValueError("Column extension expects the original scattered-box bank")
    if original_num_cols <= 0 or extra_cols <= 0:
        raise ValueError("Column counts must be positive")
    names = list(sub_terrains)
    proportions = np.asarray([cfg.proportion for cfg in sub_terrains.values()], dtype=np.float64)
    cdf = np.cumsum(proportions / proportions.sum())
    counts = np.zeros(len(names), dtype=int)
    for col in range(original_num_cols):
        counts[np.flatnonzero(col / original_num_cols + 0.001 < cdf)[0]] += 1
    total = original_num_cols + extra_cols
    result = dict(sub_terrains)
    for name, count in zip(names, counts):
        result[name].proportion = float(count) / total
    result["discrete_obstacles"] = _square_sub_terrains(
        include_random_stairs=False, obstacle_terrain_name="discrete_obstacles"
    )["discrete_obstacles"]
    result["discrete_obstacles"].proportion = float(extra_cols) / total
    return result


def _strip_sub_terrains(
    *, stair_share: float = _LONG_STAIR_SHARE, slope_share: float = _LONG_SLOPE_SHARE
) -> dict:
    """Longitudinal courses only; their 18 x 1.2 m geometry stays native."""
    return {
        "long_stair_course": HfLongStairCourseTerrainCfg(
            **dict(_LONG_STAIR_KW, proportion=float(stair_share))
        ),
        "long_slope_course": HfLongSlopeCourseTerrainCfg(
            **dict(_LONG_SLOPE_KW, proportion=float(slope_share))
        ),
    }


_PECP_GENERATOR_KW = dict(
    seed=42,
    size=_SQUARE_TILE_SIZE,
    border_width=20.0,
    num_rows=12,
    num_cols=_TOTAL_NUM_COLS,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
)


def _make_mixed_pecp_cfg(
    *,
    include_random_stairs: bool,
    include_gaps: bool = False,
    square_num_cols: int = _SQUARE_NUM_COLS,
    strip_num_cols: int = _STRIP_NUM_COLS,
    flat_proportion: float | None = None,
    strip_stair_share: float = _LONG_STAIR_SHARE,
    strip_slope_share: float = _LONG_SLOPE_SHARE,
    square_obstacle_terrain_name: str = "scattered_boxes",
    extra_discrete_columns: int = 0,
):
    n_sq = int(square_num_cols)
    n_st = int(strip_num_cols)
    total = n_sq + n_st
    if flat_proportion is None:
        flat_prop = 0.1 / (n_sq / float(total))
    else:
        flat_prop = float(flat_proportion)
    square = _square_sub_terrains(
        include_random_stairs=include_random_stairs,
        include_gaps=include_gaps,
        flat_proportion=flat_prop,
        obstacle_terrain_name=square_obstacle_terrain_name,
    )
    if extra_discrete_columns:
        square = _with_discrete_columns(square, n_sq, extra_discrete_columns)
        n_sq += extra_discrete_columns
        total = n_sq + n_st
    strip = _strip_sub_terrains(stair_share=strip_stair_share, slope_share=strip_slope_share)
    gen_kw = dict(_PECP_GENERATOR_KW, num_cols=total)
    return MixedAspectTerrainGeneratorCfg(
        **gen_kw,
        class_type=MixedAspectTerrainGenerator,
        sub_terrains=square,
        normal_size=_SQUARE_TILE_SIZE,
        strip_size=_STRIP_TILE_SIZE,
        normal_num_cols=n_sq,
        strip_num_cols=n_st,
        strip_bank_gap=10.0,
        strip_column_gap=2.0,
        strip_gap_platform_depth=1.0,
        normal_sub_terrains=square,
        strip_sub_terrains=strip,
    )


PECP_SONIC_TERRAIN_CFG = _make_mixed_pecp_cfg(
    include_random_stairs=False, extra_discrete_columns=_EXTRA_DISCRETE_COLS
)
PECP_SONIC_D2B_TERRAIN_CFG = _make_mixed_pecp_cfg(
    include_random_stairs=False,
    square_num_cols=_D2B_SQUARE_NUM_COLS,
    strip_num_cols=_D2B_STRIP_NUM_COLS,
    flat_proportion=_D2B_FLAT_PROPORTION,
    strip_stair_share=_D2B_LONG_STAIR_SHARE,
    strip_slope_share=_D2B_LONG_SLOPE_SHARE,
    extra_discrete_columns=_EXTRA_DISCRETE_COLS,
)
_SQUARE_GENERATOR_KW = dict(_PECP_GENERATOR_KW, size=_SQUARE_TILE_SIZE)
PECP_SONIC_SQUARE_TERRAIN_CFG = TerrainGeneratorCfg(
    **dict(_SQUARE_GENERATOR_KW, num_cols=33 + _EXTRA_DISCRETE_COLS, curriculum=True),
    sub_terrains=_with_discrete_columns(
        _square_sub_terrains(include_random_stairs=False, include_gaps=False, flat_proportion=0.1),
        original_num_cols=33,
        extra_cols=_EXTRA_DISCRETE_COLS,
    ),
)
PECP_SONIC_BASELINE_E_TERRAIN_CFG = TerrainGeneratorCfg(
    **dict(_SQUARE_GENERATOR_KW, num_cols=33, curriculum=True),
    sub_terrains=_square_sub_terrains(
        include_random_stairs=False,
        include_gaps=False,
        flat_proportion=0.1,
        obstacle_terrain_name="discrete_obstacles",
    ),
)
PECP_FIXED_INVERSE_PYRAMID_STAIRS_L5_CFG = TerrainGeneratorCfg(
    **dict(_SQUARE_GENERATOR_KW, num_cols=1, curriculum=True),
    sub_terrains={
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            **dict(_STAIR_KW, proportion=1.0)
        )
    },
)


def make_pecp_parity_inverse_stairs_cfg(num_cols: int = 16) -> TerrainGeneratorCfg:
    """Build a fixed-L* inverse-stairs pack with ``num_cols`` real tile columns."""
    n = max(1, int(num_cols))
    return TerrainGeneratorCfg(
        **dict(_SQUARE_GENERATOR_KW, num_cols=n, curriculum=True),
        sub_terrains={
            "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
                **dict(_STAIR_KW, proportion=1.0)
            )
        },
    )


PECP_PARITY_INVERSE_STAIRS_CFG = make_pecp_parity_inverse_stairs_cfg(16)
PECP_SONIC_UNSEEN_TERRAIN_CFG = _make_mixed_pecp_cfg(include_random_stairs=True, include_gaps=True)
PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG = _make_mixed_pecp_cfg(
    include_random_stairs=True, include_gaps=True, square_obstacle_terrain_name="discrete_obstacles"
)
PECP_SCATTERED_BOXES_TERRAIN_CFG = TerrainGeneratorCfg(
    **dict(_SQUARE_GENERATOR_KW, num_cols=8, curriculum=True),
    sub_terrains={"scattered_boxes": MeshScatteredBoxesTerrainCfg(proportion=1.0)},
)
GATE1_STAIRS_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=4,
    num_cols=2,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    curriculum=False,
    difficulty_range=(0.0, 0.25),
    sub_terrains={
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=_STAIR_STEP_HEIGHT_RANGE,
            step_width=_STAIR_STEP_WIDTH,
            platform_width=_STAIR_PLATFORM_WIDTH,
            border_width=1.0,
        ),
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=_STAIR_STEP_HEIGHT_RANGE,
            step_width=_STAIR_STEP_WIDTH,
            platform_width=_STAIR_PLATFORM_WIDTH,
            border_width=1.0,
        ),
    },
)
PAPER_BASELINE_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=[10.0, 10.0],
    border_width=20.0,
    border_height=1.0,
    num_rows=12,
    num_cols=33,
    color_scheme="none",
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=[0.0, 1.0],
    use_cache=False,
    cache_dir="/tmp/isaaclab/terrains",
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.1, size=[10.0, 10.0], flat_patch_sampling=None),
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.1928571428571429,
            size=[10.0, 10.0],
            flat_patch_sampling=None,
            border_width=1.0,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            step_height_range=[0.05, 0.2],
            step_width=0.4,
            platform_width=3.0,
            inverted=False,
        ),
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.1928571428571429,
            size=[10.0, 10.0],
            flat_patch_sampling=None,
            border_width=1.0,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            step_height_range=[0.05, 0.2],
            step_width=0.4,
            platform_width=3.0,
            inverted=True,
        ),
        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.1285714285714286,
            size=[10.0, 10.0],
            flat_patch_sampling=None,
            border_width=1.0,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            slope_range=[0.0, 0.5],
            platform_width=3.0,
            inverted=False,
        ),
        "discrete_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.1285714285714286,
            size=[10.0, 10.0],
            flat_patch_sampling=None,
            border_width=1.0,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            obstacle_height_mode="choice",
            obstacle_width_range=[0.4, 0.6],
            obstacle_height_range=[0.04, 0.1],
            num_obstacles=120,
            platform_width=3.0,
        ),
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.1285714285714286,
            size=[10.0, 10.0],
            flat_patch_sampling=None,
            border_width=1.0,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            noise_range=[0.05, 0.12],
            noise_step=0.01,
            downsampled_scale=None,
        ),
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=0.1285714285714286,
            size=[10.0, 10.0],
            flat_patch_sampling=None,
            border_width=0.5,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            obstacle_height_mode="fixed",
            obstacle_width_range=[0.4, 1.2],
            obstacle_height_range=[0.02, 0.2],
            num_obstacles=150,
            platform_width=1.5,
        ),
    },
)
STUDENT_F_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=[10, 10],
    border_width=20,
    border_height=1,
    num_rows=12,
    num_cols=33,
    color_scheme="none",
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=[0, 1],
    use_cache=False,
    cache_dir="/tmp/isaaclab/terrains",
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.1, size=[10, 10], flat_patch_sampling=None),
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.1928571428571429,
            size=[10, 10],
            flat_patch_sampling=None,
            border_width=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            step_height_range=[0.05, 0.2],
            step_width=0.4,
            platform_width=3,
            inverted=False,
        ),
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.1928571428571429,
            size=[10, 10],
            flat_patch_sampling=None,
            border_width=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            step_height_range=[0.05, 0.2],
            step_width=0.4,
            platform_width=3,
            inverted=True,
        ),
        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.1285714285714286,
            size=[10, 10],
            flat_patch_sampling=None,
            border_width=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            slope_range=[0, 0.5],
            platform_width=3,
            inverted=False,
        ),
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.1285714285714286,
            size=[10, 10],
            flat_patch_sampling=None,
            border_width=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            noise_range=[0.05, 0.12],
            noise_step=0.01,
            downsampled_scale=None,
        ),
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=0.1285714285714286,
            size=[10, 10],
            flat_patch_sampling=None,
            border_width=0.5,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            obstacle_height_mode="fixed",
            obstacle_width_range=[0.4, 1.2],
            obstacle_height_range=[0.02, 0.2],
            num_obstacles=150,
            platform_width=1.5,
        ),
        "scattered_boxes": historical_boxes.MeshScatteredBoxesTerrainCfg(
            function=historical_boxes.scattered_boxes_terrain,
            proportion=0.1285714285714286,
            size=[10, 10],
            flat_patch_sampling=None,
            box_length_range=[0.5, 2],
            box_width_range=[0.3, 1],
            box_height_range=[0.05, 0.2],
            density_range=[12, 125],
            stack_fraction_range=[0.08, 0.22],
            platform_width=2,
            border_width=0.5,
            max_place_attempts=80,
            length_mean_frac_range=[0.72, 0.28],
            width_mean_frac_range=[0.72, 0.28],
            height_mean_frac_range=[0.25, 0.75],
            size_concentration=5,
        ),
    },
)
