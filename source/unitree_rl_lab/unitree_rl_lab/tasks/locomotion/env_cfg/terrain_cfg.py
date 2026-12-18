from isaaclab.terrains import (
    HfDiscreteObstaclesTerrainCfg,
    HfInvertedPyramidSlopedTerrainCfg,
    HfInvertedPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfSteppingStonesTerrainCfg,
    HfWaveTerrainCfg,
    MeshPlaneTerrainCfg,
    TerrainGeneratorCfg,
)

#############################
# Rough Terrain Configuration
#############################

BLIND_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=16,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.25),
        "waves": HfWaveTerrainCfg(proportion=0.25, amplitude_range=(0.01, 0.06), num_waves=10, border_width=0.25),
        "boxes": HfDiscreteObstaclesTerrainCfg(
            proportion=0.25,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.15, 0.15),
            obstacle_height_range=(0.01, 0.04),
            num_obstacles=80,
            platform_width=2.0,
            border_width=0.25,
        ),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.25, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
    },
    curriculum=True,
    difficulty_range=(0.0, 1.0),
)

BLIND_ROUGH_TERRAINS_PLAY_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=4,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    sub_terrains={
        "waves": HfWaveTerrainCfg(proportion=0.33, amplitude_range=(0.01, 0.06), num_waves=10, border_width=0.25),
        "boxes": HfDiscreteObstaclesTerrainCfg(
            proportion=0.2,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.33, 0.33),
            obstacle_height_range=(0.01, 0.04),
            num_obstacles=50,
            platform_width=2.0,
            border_width=0.25,
        ),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.34, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
    },
    curriculum=False,
    difficulty_range=(1.0, 1.0),
)


##################################
# Hard Rough Terrain Configuration
##################################

BLIND_HARD_ROUGH_TERRAINS_CFG = BLIND_ROUGH_TERRAINS_CFG.copy()
BLIND_HARD_ROUGH_TERRAINS_CFG.sub_terrains["waves"].num_waves = 8
BLIND_HARD_ROUGH_TERRAINS_CFG.sub_terrains["waves"].amplitude_range = (0.02, 0.10)
BLIND_HARD_ROUGH_TERRAINS_CFG.sub_terrains["boxes"].obstacle_height_range = (0.02, 0.08)
BLIND_HARD_ROUGH_TERRAINS_CFG.sub_terrains["random_rough"].noise_range = (0.02, 0.10)
BLIND_HARD_ROUGH_TERRAINS_CFG.sub_terrains["random_rough"].noise_step = 0.02

BLIND_HARD_ROUGH_TERRAINS_PLAY_CFG = BLIND_ROUGH_TERRAINS_PLAY_CFG.copy()
BLIND_HARD_ROUGH_TERRAINS_PLAY_CFG.sub_terrains["waves"].num_waves = 8
BLIND_HARD_ROUGH_TERRAINS_PLAY_CFG.sub_terrains["waves"].amplitude_range = (0.02, 0.10)
BLIND_HARD_ROUGH_TERRAINS_PLAY_CFG.sub_terrains["boxes"].obstacle_height_range = (0.02, 0.08)
BLIND_HARD_ROUGH_TERRAINS_PLAY_CFG.sub_terrains["random_rough"].noise_range = (0.02, 0.10)
BLIND_HARD_ROUGH_TERRAINS_PLAY_CFG.sub_terrains["random_rough"].noise_step = 0.02


##############################
# Stairs Terrain Configuration
##############################

STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(16.0, 16.0),
    border_width=20.0,
    num_rows=8,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    sub_terrains={
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.4,
            step_height_range=(0.05, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "pyramid_stairs_inv": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.4,
            step_height_range=(0.05, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
    curriculum=True,
    difficulty_range=(0.5, 1.0),
)

STAIRS_TERRAINS_PLAY_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(16.0, 16.0),
    border_width=20.0,
    num_rows=4,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    sub_terrains={
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.4,
            step_height_range=(0.05, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "pyramid_stairs_inv": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.4,
            step_height_range=(0.05, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
    },
    curriculum=True,
    difficulty_range=(1.0, 1.0),
)

# ===== Stage 1 训练用 (含课程学习) =====
BASE_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(12.0, 12.0),
    border_width=50.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    sub_terrains={
        # 1) stairs：金字塔台阶（放大平台 & 台阶）
        "stairs": HfPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.05, 0.20),
            step_width=0.30,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 2) pyramid_stairs_inv：倒金字塔台阶（放大平台 & 台阶）
        "pyramid_stairs_inv": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.05, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),

        # 3) rough：随机地面噪声（更稀疏更明显）
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.10,
            noise_range=(0.05, 0.12),
            noise_step=0.010,
            border_width=1.0,
        ),

        # 4) pallets：托盘（原 MeshRails，HF 用离散障碍近似）
        "pallets": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.25, 0.45),
            obstacle_height_range=(0.00, 0.10),
            num_obstacles=40,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 5) grid stones：踏石
        "grid_stones": HfSteppingStonesTerrainCfg(
            proportion=0.10,
            stone_height_max=0.10,
            stone_width_range=(0.50, 1.0),
            stone_distance_range=(0.10, 0.15),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),

        "gaps": HfSteppingStonesTerrainCfg(
            proportion=0.10,
            stone_height_max=0.0,
            stone_width_range=(2.0, 2.0),
            stone_distance_range=(0.10, 0.15),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 6) random grid：块状格栅（原 MeshRandomGrid，HF 用离散障碍近似）
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.35, 0.35),
            obstacle_height_range=(0.00, 0.10),
            num_obstacles=80,
            platform_width=2.5,
            border_width=1.0,
        ),
    },
    curriculum=True,
    difficulty_range=(0.3, 1.0),
)

BASE_TERRAINS_PLAY_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(12.0, 12.0),
    border_width=50.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    sub_terrains={
        # 1) stairs：金字塔台阶（放大平台 & 台阶）
        "stairs": HfPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.05, 0.20),
            step_width=0.30,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 2) pyramid_stairs_inv：倒金字塔台阶（放大平台 & 台阶）
        "pyramid_stairs_inv": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.05, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),

        # 3) rough：随机地面噪声（更稀疏更明显）
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.10,
            noise_range=(0.05, 0.12),
            noise_step=0.010,
            border_width=1.0,
        ),

        # 4) pallets：托盘（原 MeshRails，HF 用离散障碍近似）
        "pallets": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.25, 0.45),
            obstacle_height_range=(0.00, 0.10),
            num_obstacles=40,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 5) grid stones：踏石
        "grid_stones": HfSteppingStonesTerrainCfg(
            proportion=0.10,
            stone_height_max=0.10,
            stone_width_range=(0.50, 0.50),
            stone_distance_range=(0.10, 0.10),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),

        "gaps": HfSteppingStonesTerrainCfg(
            proportion=0.10,
            stone_height_max=0.15,
            stone_width_range=(1.5, 2.0),
            stone_distance_range=(0.10, 0.50),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 6) random grid：块状格栅（原 MeshRandomGrid，HF 用离散障碍近似）
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.35, 0.35),
            obstacle_height_range=(0.00, 0.10),
            num_obstacles=80,
            platform_width=2.5,
            border_width=1.0,
        ),
    },
    curriculum=False,
    difficulty_range=(0.3, 1.0),
)

HIM_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=10,  # 难度等级（行）
    num_cols=33,  # 列分配: stairs×2=6+6, gaps=5, 其余各4
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    curriculum=True,
    difficulty_range=(0.2, 1.0),
    sub_terrains={
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.02, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),

        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.02, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),

        # 2. 粗糙斜坡 (Rough Slopes)
        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.5),
            platform_width=3.0,
            border_width=1.0,
        ),

        # 4. 离散障碍 (Discrete Obstacles)
        "discrete_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            obstacle_height_mode="choice",
            obstacle_height_range=(0.04, 0.10),
            obstacle_width_range=(0.4, 0.6),
            platform_width=3.0,
            border_width=1.0,
            num_obstacles=120,
        ),

        "gaps": HfSteppingStonesTerrainCfg(
            proportion=0.125,  # → 5 列
            stone_height_max=0.15,
            stone_width_range=(1.5, 2.0),
            stone_distance_range=(0.05, 0.30),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),

        # 来自 BASE_TERRAINS_CFG：随机地面噪声
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.10,
            noise_range=(0.05, 0.12),
            noise_step=0.010,
            border_width=1.0,
        ),

        # 块状格栅（已验证可用的 HF discrete obstacles 参数）
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            obstacle_height_mode="fixed",
            obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=(0.02, 0.20),
            num_obstacles=150,
            platform_width=1.5,
            border_width=0.5,
        ),
    },
)

# 纯 random_grid：方便单独可视化调参
RANDOM_GRID_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # 注意：HF 内部用 np.arange(w_min, w_max, 4)，宽度上下界必须拉开，否则障碍尺寸采样为空
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=1.0,
            obstacle_height_mode="fixed",
            obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=(0.02, 0.20),
            num_obstacles=150,
            platform_width=1.5,
            border_width=0.5,
        ),
    },
)


HIM_PLAY_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=5.0,
    num_rows=5,
    num_cols=8,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.00, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),

        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.00, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),

        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.2,
            slope_range=(0.0, 0.5),
            platform_width=3.0,
            border_width=1.0,
        ),

        "discrete_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.1,
            obstacle_height_mode="choice",
            obstacle_height_range=(0.04, 0.10),
            obstacle_width_range=(0.4, 0.6),
            platform_width=3.0,
            border_width=1.0,
            num_obstacles=120,
        ),

        "gaps": HfSteppingStonesTerrainCfg(
            proportion=0.20,
            stone_height_max=0.15,
            stone_width_range=(1.5, 2.0),
            stone_distance_range=(0.05, 0.30),
            holes_depth=-5.0,
            platform_width=2.5,
            border_width=1.0,
        ),
    },
)


# =====================================================================
# 纯地形配置（用于VAE离线数据采集，每次只包含一种地形）
# label=1: 楼梯, label=2: 斜坡, label=3: 离散障碍
# =====================================================================

HIM_PLAY_STAIRS_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=5.0,
    num_rows=5,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.00, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.00, 0.20),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
    },
)

HIM_PLAY_SLOPE_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=5.0,
    num_rows=5,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=1.0,
            slope_range=(0.0, 0.5),
            platform_width=3.0,
            border_width=1.0,
        ),
    },
)

HIM_PLAY_DISCRETE_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=5.0,
    num_rows=5,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "discrete_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=1.0,
            obstacle_height_mode="choice",
            obstacle_height_range=(0.04, 0.10),
            obstacle_width_range=(0.4, 0.6),
            platform_width=3.0,
            border_width=1.0,
            num_obstacles=120,
        ),
    },
)
