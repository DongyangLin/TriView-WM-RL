"""Configuration for the retained Perceptive SONIC experiments."""

from __future__ import annotations
import math
import os
import time
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from instinctlab.sensors import NoisyGroupedRayCasterCameraCfg
from instinctlab.utils.noise import (
    CropAndResizeCfg,
    DepthArtifactNoiseCfg,
    DepthNormalizationCfg,
    DepthSteroNoiseCfg,
    GaussianBlurNoiseCfg,
)
from unitree_rl_lab.assets.robots.unitree import (
    G1_29DOF_CAMERA_OCCLUSION_LINKS,
    UNITREE_G1_29DOF_CFG,
    UnitreeArticulationCfg,
    get_g1_link_prim_targets,
)
import unitree_rl_lab.tasks.perceptive_sonic.mdp as mdp
from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import (
    PECP_SONIC_BASELINE_E_TERRAIN_CFG,
    PECP_SONIC_SQUARE_TERRAIN_CFG,
    PECP_SONIC_TERRAIN_CFG,
)
from unitree_rl_lab.tasks.perceptive_sonic.agents.sonic_ckpt_presets import (
    resolve_sonic_ckpt_version,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_rewards import (
    foot_stumble_penalty,
    foot_swept_clearance_penalty,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums import (
    r3a_curriculum_gate_log,
    terrain_levels_motion_horizon,
)
from isaaclab.managers import RewardTermCfg, CurriculumTermCfg
from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import PAPER_BASELINE_TERRAIN_CFG

try:
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
except ImportError:
    from isaaclab.utils.noise import UniformNoiseCfg as Unoise
_SONIC_ROBOT = mdp.sonic.G1_CYLINDER_MODEL_12_CFG
_ROBOT_SPAWN = _SONIC_ROBOT.spawn
_URDF_CACHE_DIR = os.environ.get("PERCEPTIVE_SONIC_URDF_CACHE_DIR")
if _URDF_CACHE_DIR:
    usd_dir = os.path.join(_URDF_CACHE_DIR, f"g1-{os.getpid()}-{time.time_ns()}")
    _ROBOT_SPAWN = _ROBOT_SPAWN.replace(usd_dir=usd_dir)
ROBOT_CFG = UnitreeArticulationCfg(
    spawn=_ROBOT_SPAWN,
    init_state=_SONIC_ROBOT.init_state,
    actuators=_SONIC_ROBOT.actuators,
    soft_joint_pos_limit_factor=_SONIC_ROBOT.soft_joint_pos_limit_factor,
    joint_sdk_names=list(UNITREE_G1_29DOF_CFG.joint_sdk_names),
)
_SONIC_ACTION_SCALE = mdp.sonic.G1_MODEL_12_ACTION_SCALE
_BASELINE_E_V9_TRAIN_MOTION_LIB = (
    "/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train"
)
_DEFAULT_MOTION_LIB = mdp.sonic.resolve_motion_lib_roots(
    None
    if os.environ.get("PERCEPTIVE_SONIC_MOTION_LIBS", "").strip()
    else [_BASELINE_E_V9_TRAIN_MOTION_LIB]
)
_DEFAULT_SMPL_MOTION_LIB = mdp.sonic.resolve_smpl_motion_lib_roots()
_MOTION_ENCODER_MODE = mdp.sonic.resolve_motion_encoder_mode()
if _MOTION_ENCODER_MODE in ("smpl", "mixed") and _DEFAULT_SMPL_MOTION_LIB is None:
    raise FileNotFoundError(
        "Motion encoder mode is smpl but PERCEPTIVE_SONIC_SMPL_MOTION_LIBS is unset/missing."
    )
_SONIC_CKPT_VERSION = resolve_sonic_ckpt_version()
_SONIC_USE_HEADING_ORI = _SONIC_CKPT_VERSION == "sonic_v1_1"
_ACTOR_PROP_HISTORY = 10
_CRITIC_PROP_HISTORY = 1
_NUM_FUTURE_FRAMES = 10
_DT_FUTURE_REF_FRAMES = 0.1
_VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}
_SONIC_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]
_FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
_LEG_CHAIN_BODY_NAMES = [
    "left_hip_roll_link",
    "left_knee_link",
    "right_hip_roll_link",
    "right_knee_link",
]
_TRUE_UPPER_BODY_NAMES = [
    n for n in _SONIC_BODY_NAMES if n not in _FOOT_BODY_NAMES + _LEG_CHAIN_BODY_NAMES
]
_LEG_VEL_BODY_NAMES = list(_LEG_CHAIN_BODY_NAMES) + list(_FOOT_BODY_NAMES)
_ADAPT_LEAD_FOOT_SCAN = {
    "sensor_cfg": SceneEntityCfg(
        "contact_forces",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        preserve_order=True,
    ),
    "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
    "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
    "asset_cfg": SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
    ),
    "force_threshold": 15.0,
    "sole_z_offset": -0.035,
}
_ADAPT_LEAD_FOOT_EDGE_GUARD_SCAN = {
    **_ADAPT_LEAD_FOOT_SCAN,
    "left_guard_scanner_cfg": SceneEntityCfg("left_edge_guard_scanner"),
    "right_guard_scanner_cfg": SceneEntityCfg("right_edge_guard_scanner"),
}
_ADAPT_LEAD_FOOT_EDGE_GUARD_SCAN.pop("sole_z_offset")


def _apply_pathheight_base_ang_vel_rewards(cfg):
    """Isolated two-reward variant; never mutate the existing PathHeight task."""
    cfg.rewards.action_rate_l2.weight = -0.1
    cfg.rewards.track_sonic_anchor_ang_vel = RewTerm(
        func=mdp.track_relative_body_ang_vel_gaussian,
        weight=cfg.rewards.track_sonic_anchor_lin_vel_xy.weight,
        params={"command_name": "motion", "body_names": ["pelvis"], "std": 1.0, "maha_coef": 1.0},
    )


@configclass
class PerceptiveSonicSceneCfg(InteractiveSceneCfg):
    """Perceptive SONIC terrains + depth camera + torso/ankle height scanners."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=PECP_SONIC_TERRAIN_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.25, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.5, 1.5]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    left_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.16, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    right_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.16, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    left_edge_guard_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.2, 0.1]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    right_edge_guard_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.2, 0.1]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )
    camera = NoisyGroupedRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
        pattern_cfg=PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(89.51) / 2),
            vertical_aperture=2 * math.tan(math.radians(58.29) / 2),
            width=64,
            height=36,
        ),
        debug_vis=False,
        data_types=["distance_to_image_plane"],
        update_period=0.02,
        depth_clipping_behavior="max",
        offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
            pos=(0.0487988662332928, 0.01, 0.4378029937970051),
            rot=(0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0),
            convention="world",
        ),
        min_distance=0.1,
        noise_pipeline={
            "stereo_noise": DepthSteroNoiseCfg(),
            "depth_artifact_noise": DepthArtifactNoiseCfg(),
            "reflection_artifact_noise": DepthArtifactNoiseCfg(noise_value=30.0),
            "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
            "crop_and_resize": CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
            "depth_normalization": DepthNormalizationCfg(
                depth_range=(0.0, 2.5), normalize=True, output_range=(0.0, 1.0)
            ),
        },
        data_histories={"distance_to_image_plane_noised": 47},
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class PerceptiveSonicCommandsCfg:
    """SONIC ``TrackingCommand`` + SONIC/GRAIL robot ``motion_lib`` (G1 29DoF)."""

    motion = mdp.TerrainAdaptiveTrackingCommandCfg(
        asset_name="robot",
        resampling_time_range=(1000000000.0, 1000000000.0),
        sample_start_with_episode_horizon=True,
        start_from_first_frame=True,
        rebase_rsi_xy_to_env_origin=True,
        max_num_load_motions=2048,
        motion_family_sampling=None,
        debug_vis=False,
        debug_vis_body=False,
        num_future_frames=_NUM_FUTURE_FRAMES,
        dt_future_ref_frames=_DT_FUTURE_REF_FRAMES,
        smpl_num_future_frames=_NUM_FUTURE_FRAMES,
        smpl_dt_future_ref_frames=0.02,
        cat_upper_body_poses=False,
        freeze_frame_aug=True,
        use_height_map=False,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=_VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        joint_velocity_range=(0.0, 0.0),
        anchor_body="pelvis",
        vr_3point_body=["left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"],
        vr_3point_body_offset=[[0.18, -0.025, 0.0], [0.18, 0.025, 0.0], [0.0, 0.0, 0.35]],
        reward_point_body=[
            "torso_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ],
        reward_point_body_offset=[
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        body_names=list(_SONIC_BODY_NAMES),
        motion_lib_cfg={
            "motion_file": _DEFAULT_MOTION_LIB,
            "smpl_motion_file": _DEFAULT_SMPL_MOTION_LIB,
            "asset": {
                "assetRoot": str(mdp.sonic.GEAR_SONIC_MJCF_DIR) + "/",
                "assetFileName": "g1_29dof_rev_1_0.xml",
                "urdfFileName": "",
            },
            "extend_config": [],
            "target_fps": 50,
            "multi_thread": True,
            "filter_motion_keys": None,
            "adaptive_sampling": {
                "enable": False,
                "bin_size": 50,
                "sequence_length_agnostic": True,
                "init_num_failures": 1,
                "uniform_sampling_rate": 0.1,
                "pre_failure_sample_window": 200,
                "use_failure_rate_decay": False,
                "decay_gamma": 0.8,
                "adp_samp_failure_rate_max_over_mean": 200.0,
            },
        },
    )


@configclass
class PerceptiveSonicActionsCfg:
    """Isaac Lab joint-position action space (29 DoF).

    PPO still learns ``Δh``; the Teacher runner decodes residuals to these joint
    targets before ``env.step``. ``last_action`` in proprio obs is joint-space.
    """

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=_SONIC_ACTION_SCALE, use_default_offset=True
    )


@configclass
class PerceptiveSonicEventCfg:
    """Domain randomization aligned with SONIC tracking/level0_4."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    randomize_rigid_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*wrist_yaw.*|torso_link"),
            "mass_distribution_params": (0.8, 2.5),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 6.0),
        params={"velocity_range": _VELOCITY_RANGE},
    )


@configclass
class PerceptiveSonicObservationsCfg:
    """Observation groups for frozen SONIC + Teacher / Student perception."""

    @configclass
    class PolicyCfg(ObsGroup):
        """SONIC ``local_dir_hist`` proprioception (shared by ``policy`` / ``proprio_seq``).

        Term order must follow official ``PolicyCfg`` field order used by sonic_release
        (NOT yaml defaults list order):
        ``base_ang_vel``, ``joint_pos``, ``joint_vel``, ``actions``, ``gravity_dir``.

        Isaac Lab history + ``concatenate_terms=True`` yields **term-major** flat
        ``[ang_hist | jp_hist | jv_hist | act_hist | grav_hist]`` (each hist = T·d).
        """

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)
        gravity_dir = ObsTerm(
            func=mdp.sonic.gravity_dir,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        def __post_init__(self):
            self.history_length = _ACTOR_PROP_HISTORY
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class TeacherPerceptionCfg(ObsGroup):
        """Privileged height scan for Teacher (``I_t^h``)."""

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.history_length = 1
            self.flatten_history_dim = False
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PerceptionCfg(ObsGroup):
        """Depth image history for deployable Perception / Student."""

        depth_image = ObsTerm(
            func=mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 10,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class MotionRefG1Cfg(ObsGroup):
        """G1 tokenizer motion reference for frozen SONIC encoder (body-frame ori)."""

        command_multi_future_nonflat = ObsTerm(
            func=mdp.sonic.command_multi_future,
            params={"command_name": "motion", "non_flatten": True},
        )
        motion_anchor_ori_b_mf_nonflat = ObsTerm(
            func=mdp.sonic.motion_anchor_ori_b_mf,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class MotionRefG1HeadingCfg(ObsGroup):
        """G1 tokenizer motion reference for sonic_v1_1 (heading-normalized ori)."""

        command_multi_future_nonflat = ObsTerm(
            func=mdp.sonic.command_multi_future,
            params={"command_name": "motion", "non_flatten": True},
        )
        motion_anchor_ori_heading_mf_nonflat = ObsTerm(
            func=mdp.sonic.motion_anchor_ori_heading_mf,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class MotionRefSmplCfg(ObsGroup):
        """SMPL tokenizer motion reference (sonic_release human-encoder branch)."""

        smpl_joints_multi_future_local_nonflat = ObsTerm(
            func=mdp.sonic.smpl_joints_multi_future_local,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        smpl_root_ori_b_multi_future = ObsTerm(
            func=mdp.sonic.smpl_root_ori_b_mf,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_pos_multi_future_wrist_for_smpl = ObsTerm(
            func=mdp.sonic.joint_pos_multi_future_select_joints_for_smpl,
            params={"command_name": "motion", "joints_idx": [23, 24, 25, 26, 27, 28]},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class MotionRefSmplHeadingCfg(ObsGroup):
        """SMPL tokenizer motion reference for sonic_v1_1 (heading root ori)."""

        smpl_joints_multi_future_local_nonflat = ObsTerm(
            func=mdp.sonic.smpl_joints_multi_future_local,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        smpl_root_ori_heading_multi_future = ObsTerm(
            func=mdp.sonic.smpl_root_ori_heading_mf,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_pos_multi_future_wrist_for_smpl = ObsTerm(
            func=mdp.sonic.joint_pos_multi_future_select_joints_for_smpl,
            params={"command_name": "motion", "joints_idx": [23, 24, 25, 26, 27, 28]},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class MotionRefMixedCfg(ObsGroup):
        """Dual tokenizer input; ``encoder_index`` selects G1 or SMPL per env."""

        command_multi_future_nonflat = ObsTerm(
            func=mdp.sonic.command_multi_future,
            params={"command_name": "motion", "non_flatten": True},
        )
        motion_anchor_ori_b_mf_nonflat = ObsTerm(
            func=mdp.sonic.motion_anchor_ori_b_mf,
            params={"command_name": "motion", "non_flatten": True},
        )
        smpl_joints_multi_future_local_nonflat = ObsTerm(
            func=mdp.sonic.smpl_joints_multi_future_local,
            params={"command_name": "motion", "non_flatten": True},
        )
        smpl_root_ori_b_multi_future = ObsTerm(
            func=mdp.sonic.smpl_root_ori_b_mf,
            params={"command_name": "motion", "non_flatten": True},
        )
        joint_pos_multi_future_wrist_for_smpl = ObsTerm(
            func=mdp.sonic.joint_pos_multi_future_select_joints_for_smpl,
            params={"command_name": "motion", "joints_idx": [23, 24, 25, 26, 27, 28]},
        )
        encoder_index = ObsTerm(
            func=mdp.encoder_index,
            params={"command_name": "motion", "num_future_frames": _NUM_FUTURE_FRAMES},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class MotionRefMixedHeadingCfg(ObsGroup):
        """Mixed layout matching the heading-normalized SONIC v1.1 checkpoint."""

        command_multi_future_nonflat = ObsTerm(
            func=mdp.sonic.command_multi_future,
            params={"command_name": "motion", "non_flatten": True},
        )
        motion_anchor_ori_heading_mf_nonflat = ObsTerm(
            func=mdp.sonic.motion_anchor_ori_heading_mf,
            params={"command_name": "motion", "non_flatten": True},
        )
        smpl_joints_multi_future_local_nonflat = ObsTerm(
            func=mdp.sonic.smpl_joints_multi_future_local,
            params={"command_name": "motion", "non_flatten": True},
        )
        smpl_root_ori_heading_multi_future = ObsTerm(
            func=mdp.sonic.smpl_root_ori_heading_mf,
            params={"command_name": "motion", "non_flatten": True},
        )
        joint_pos_multi_future_wrist_for_smpl = ObsTerm(
            func=mdp.sonic.joint_pos_multi_future_select_joints_for_smpl,
            params={"command_name": "motion", "joints_idx": [23, 24, 25, 26, 27, 28]},
        )
        encoder_index = ObsTerm(
            func=mdp.encoder_index,
            params={"command_name": "motion", "num_future_frames": _NUM_FUTURE_FRAMES},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged critic observations (SONIC privileged_mf_hist + height map)."""

        command_multi_future = ObsTerm(
            func=mdp.sonic.command_multi_future, params={"command_name": "motion"}
        )
        motion_anchor_pos_b = ObsTerm(
            func=mdp.sonic.motion_anchor_pos_b,
            params={"command_name": "motion", "mask_out_z": True},
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.sonic.motion_anchor_ori_b, params={"command_name": "motion"}
        )
        body_pos = ObsTerm(func=mdp.sonic.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.sonic.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        gravity_dir = ObsTerm(func=mdp.sonic.gravity_dir, params={"command_name": "motion"})
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.history_length = _CRITIC_PROP_HISTORY
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class TcrsRefCfg(ObsGroup):
        """Privileged repaired / key-body reference (frame-invariant indexing).

        Reads side buffers via ``raw_abs - repair_segment_start``. Does not
        replace ``motion_ref`` (raw SONIC). No-op when hotpath off / invalid.
        """

        tcrs_root_pos_w = ObsTerm(func=mdp.tcrs_root_pos_w, params={"command_name": "motion"})
        tcrs_root_quat_w = ObsTerm(func=mdp.tcrs_root_quat_w, params={"command_name": "motion"})
        tcrs_sole_pos_w = ObsTerm(func=mdp.tcrs_sole_pos_w, params={"command_name": "motion"})
        tcrs_contact = ObsTerm(func=mdp.tcrs_contact_mask, params={"command_name": "motion"})
        tcrs_valid = ObsTerm(func=mdp.tcrs_valid_flag, params={"command_name": "motion"})
        tcrs_kb_confidence = ObsTerm(func=mdp.tcrs_kb_confidence, params={"command_name": "motion"})
        tcrs_rel_frame = ObsTerm(func=mdp.tcrs_rel_frame, params={"command_name": "motion"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class FootScansCfg(ObsGroup):
        """Privileged sole scanner patches (L∥R); prediction-decoder targets only."""

        foot_scans = ObsTerm(
            func=mdp.foot_height_scans,
            params={
                "left_sensor_cfg": SceneEntityCfg("left_height_scanner"),
                "right_sensor_cfg": SceneEntityCfg("right_height_scanner"),
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "sole_z_offset": -0.035,
                "height_scale": 0.1,
                "min_normalized_height": -1.0,
                "max_normalized_height": 5.0,
            },
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class FootPatchReconCfg(ObsGroup):
        """Widened low-resolution L∥R patch labels for the PatchRecon task.

        Unlike :class:`FootScansCfg`, values are terrain-minus-sole: positive
        means a terrain surface intrudes above the nominal sole plane.  It is
        mapped to the rollout's ``foot_scans`` slot by the PatchRecon agent
        cfg, so it remains a privileged auxiliary target rather than an actor
        input.
        """

        foot_patch_recon = ObsTerm(
            func=mdp.foot_height_scans,
            params={
                "left_sensor_cfg": SceneEntityCfg("left_patch_recon_scanner"),
                "right_sensor_cfg": SceneEntityCfg("right_patch_recon_scanner"),
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "sole_z_offset": -0.035,
                "height_scale": 0.1,
                "min_normalized_height": -5.0,
                "max_normalized_height": 5.0,
                "terrain_minus_sole": True,
            },
            clip=(-5.0, 5.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class FootContactCfg(ObsGroup):
        """Privileged binary L/R foot contact; BCE targets for FSQ prediction head."""

        foot_contact = ObsTerm(
            func=mdp.foot_contact_binary,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "force_threshold": 15.0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class FootXyScannerCfg(ObsGroup):
        """FootQ query hist: L/R foot XY + shared base ``(v_x,v_y,ω_z)``.

        Per-frame concat ``(7,)`` = ``[Lx,Ly,Rx,Ry,vx,vy,wz]``; adaptor builds
        dual queries ``[x_f,y_f,vx,vy,wz]_{t-T:t}`` (T·5 each) with shared
        robot motion context. Foot XY in torso-yaw metres; base motion in
        root body frame.
        """

        foot_xy_scanner = ObsTerm(
            func=mdp.foot_xy_in_torso_yaw_frame,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "torso_cfg": SceneEntityCfg(
                    "robot", body_names=["torso_link"], preserve_order=True
                ),
            },
        )
        base_lin_vel_xy_ang_vel_z = ObsTerm(func=mdp.base_lin_vel_xy_ang_vel_z)

        def __post_init__(self):
            self.history_length = _ACTOR_PROP_HISTORY
            self.flatten_history_dim = False
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    proprio_seq: PolicyCfg = PolicyCfg()
    teacher_perception: TeacherPerceptionCfg = TeacherPerceptionCfg()
    perception: PerceptionCfg = PerceptionCfg()
    foot_scans: FootScansCfg = FootScansCfg()
    foot_contact: FootContactCfg = FootContactCfg()
    foot_xy_scanner: FootXyScannerCfg = FootXyScannerCfg()
    motion_ref: ObsGroup = (
        MotionRefMixedHeadingCfg()
        if _MOTION_ENCODER_MODE == "mixed" and _SONIC_USE_HEADING_ORI
        else MotionRefMixedCfg()
        if _MOTION_ENCODER_MODE == "mixed"
        else MotionRefSmplHeadingCfg()
        if _MOTION_ENCODER_MODE == "smpl" and _SONIC_USE_HEADING_ORI
        else MotionRefSmplCfg()
        if _MOTION_ENCODER_MODE == "smpl"
        else MotionRefG1HeadingCfg()
        if _SONIC_USE_HEADING_ORI
        else MotionRefG1Cfg()
    )
    tcrs_ref: TcrsRefCfg = TcrsRefCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class FuturePathHeightLabelsCfg(ObsGroup):
    """539-D path/state labels + validity + transition identity; never actor inputs."""

    targets = ObsTerm(
        func=mdp.foot_path_and_state_targets,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
            ),
            "torso_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "contact_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
            ),
            "command_name": "motion",
            "lookahead_frames": 4,
            "sole_z_offset": -0.035,
            "height_scale": 0.1,
            "clip_height": 0.5,
            "scanner_center_xy": (0.25, 0.0),
            "scanner_half_extent": (0.75, 0.75),
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ProprioVelocityLabelsCfg(ObsGroup):
    """Privileged root linear velocity in the robot body frame (m/s)."""

    velocity = ObsTerm(func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class PerceptiveSonicPathHeightObservationsCfg(PerceptiveSonicObservationsCfg):
    foot_future_path_height: FuturePathHeightLabelsCfg = FuturePathHeightLabelsCfg()
    proprio_velocity_target: ProprioVelocityLabelsCfg = ProprioVelocityLabelsCfg()


@configclass
class ActionDynamicsLabelsCfg(FuturePathHeightLabelsCfg):
    """571-D label-only payload, adding actual feet/base physical state."""

    def __post_init__(self):
        super().__post_init__()
        self.targets.params["include_physical_state"] = True


@configclass
class PerceptiveSonicActionDynamicsObservationsCfg(PerceptiveSonicPathHeightObservationsCfg):
    foot_future_path_height: ActionDynamicsLabelsCfg = ActionDynamicsLabelsCfg()


@configclass
class PerceptiveSonicTerminationsCfg:
    """Default Teacher terminations: episode timeout + motion clip done + falls.

    ``motion_time_out`` is **required** on every PECP Teacher train/eval path
    (clip completion is a normal success/timeout, not a soft optional).  Do not
    set it back to ``None`` on subclasses unless the task truly has no motion
    command.

    Official ``sonic_release`` uses height/ori/foot tracking kills on *matched*
    motion–terrain. Here flat/mixed motions ride generative PECP, so XY (and
    absolute-Z) anchor tracking must stay soft via reward only — otherwise
    ~80% of episodes die on ``anchor_pos`` before residual can learn recovery.

    Student V0 Teacher-rollouts reuse this same set (no extra illegal_contact).
    """

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    motion_time_out = DoneTerm(
        func=mdp.motion_completed, params={"command_name": "motion"}, time_out=True
    )
    anchor_pos_xy_persistent_drift = None
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.6},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    persistent_path_no_progress = DoneTerm(
        func=mdp.PersistentPathNoProgress,
        params={
            "command_name": "motion",
            "window_seconds": 2.0,
            "window_progress_threshold": 0.5,
            "persistence_seconds": 0.75,
            "min_window_reference_displacement": 0.2,
        },
    )


@configclass
class PerceptiveSonicRewardsCfg:
    foot_stance_support = RewTerm(
        func=mdp.foot_sidecar_stance_support_reward,
        weight=2.0,
        params={
            **_ADAPT_LEAD_FOOT_SCAN,
            "command_name": "motion",
            "support_eps": 0.02,
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
        },
    )
    track_sonic_anchor_pos_xy = RewTerm(
        func=mdp.track_sonic_anchor_pos_xy_gaussian,
        weight=0.5,
        params={"command_name": "motion", "std_xy": 0.3, "maha_coef": 1.0},
    )
    track_sonic_anchor_rel_z = RewTerm(
        func=mdp.track_sonic_anchor_rel_z_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "std_z": 0.5,
            "maha_coef": 1.0,
        },
    )
    track_sonic_anchor_lin_vel_xy = RewTerm(
        func=mdp.track_sonic_anchor_lin_vel_xy,
        weight=1.0,
        params={"command_name": "motion", "std_v": 1.0, "maha_coef": 1.0},
    )
    track_sonic_anchor_ori = RewTerm(
        func=mdp.track_sonic_anchor_ori_gaussian,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4, "maha_coef": 1.0},
    )
    track_sonic_upper_pos = RewTerm(
        func=mdp.track_relative_body_pos_gaussian,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 0.3,
            "maha_coef": 1.0,
        },
    )
    track_sonic_upper_ori = RewTerm(
        func=mdp.track_relative_body_ori_gaussian,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 0.4,
            "maha_coef": 1.0,
        },
    )
    track_sonic_upper_lin_vel = RewTerm(
        func=mdp.track_relative_body_lin_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 1.0,
            "maha_coef": 1.0,
        },
    )
    track_sonic_upper_ang_vel = RewTerm(
        func=mdp.track_relative_body_ang_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_TRUE_UPPER_BODY_NAMES),
            "std": 3.14,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_pos = RewTerm(
        func=mdp.track_relative_body_pos_gaussian_lower_level_deadzone,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 0.45,
            "dead_lo": 0.02,
            "dead_hi": 0.1,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_ori = RewTerm(
        func=mdp.track_relative_body_ori_gaussian_lower_level_deadzone,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 0.5,
            "dead_lo": 0.1,
            "dead_hi": 0.3,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_lin_vel = RewTerm(
        func=mdp.track_relative_body_lin_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 1.5,
            "maha_coef": 1.0,
        },
    )
    track_sonic_lower_ang_vel = RewTerm(
        func=mdp.track_relative_body_ang_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": list(_LEG_VEL_BODY_NAMES),
            "std": 3.925,
            "maha_coef": 1.0,
        },
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    residual_rate_low_ref_vel_xy = RewTerm(
        func=mdp.meta_action_rate_on_low_ref_lin_vel_xy_l2,
        weight=-3.0,
        params={"command_name": "motion", "max_ref_lin_vel_xy": 0.1},
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names="^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$).+$",
            ),
            "threshold": 20.0,
        },
    )
    anti_shake_ang_vel = RewTerm(
        func=mdp.sonic.anti_shake_ang_vel_l2,
        weight=-0.005,
        params={
            "command_name": "motion",
            "threshold": 1.5,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link", "head_link"],
        },
    )
    feet_acc = RewTerm(
        func=mdp.joint_acc_l2_level_soft,
        weight=-2.5e-06,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle.*"]),
            "cost_atten_alpha": 0.75,
        },
    )
    soft_landing = RewTerm(
        func=mdp.soft_landing,
        weight=-0.003,
        params={
            "sensor_name": "contact_forces",
            "body_names": _FOOT_BODY_NAMES,
            "command_name": None,
        },
    )
    foot_stumble = RewTerm(
        func=mdp.foot_stumble_penalty,
        weight=-15.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True
            ),
            "ratio": 3.0,
            "min_xy_force": 1.0,
            "terrain_ratio_overrides": {"pyramid_stairs": 0.5},
        },
    )
    unsupported_touchdown = RewTerm(
        func=mdp.foot_unsupported_touchdown_binary_penalty,
        weight=-5.0,
        params={
            **_ADAPT_LEAD_FOOT_SCAN,
            "support_eps": 0.02,
            "min_support": 0.9,
            "min_air_time": 0.08,
            "disable_terrain_type_names": ["rough", "rough_pyramid_slope"],
        },
    )
    foot_edge_margin = None
    illegal_out_of_window = RewTerm(
        func=mdp.illegal_out_of_window_penalty,
        weight=-3.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True
            ),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )
    contact_duration_shortfall = RewTerm(
        func=mdp.contact_duration_shortfall_penalty,
        weight=-6.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True
            ),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )
    extra_contact_rising_edge = RewTerm(
        func=mdp.extra_contact_rising_edge_penalty,
        weight=-12.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True
            ),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True
            ),
            "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "force_threshold": 15.0,
            "sigma_s": 0.25,
            "max_penalty": 1.0,
        },
    )
    is_terminated = RewTerm(func=mdp.is_terminated, weight=-30.0)
    foot_ref_stance_gate = RewTerm(
        func=mdp.foot_ref_stance_gate, weight=1e-06, params={"command_name": "motion"}
    )


@configclass
class PerceptiveSonicCurriculumCfg:
    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_motion_horizon,
        params={"easy_replay_probability": 0.25, "easy_replay_max_level": 2},
    )
    terrain_easy_replay = CurrTerm(func=mdp.terrain_easy_replay_stats)
    r3a_gates = CurrTerm(func=mdp.r3a_curriculum_gate_log)


@configclass
class PerceptiveSonicTeacherEnvCfg(ManagerBasedRLEnvCfg):
    enable_depth_camera: bool = False
    scene: PerceptiveSonicSceneCfg = PerceptiveSonicSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: PerceptiveSonicObservationsCfg = PerceptiveSonicObservationsCfg()
    actions: PerceptiveSonicActionsCfg = PerceptiveSonicActionsCfg()
    commands: PerceptiveSonicCommandsCfg = PerceptiveSonicCommandsCfg()
    rewards: PerceptiveSonicRewardsCfg = PerceptiveSonicRewardsCfg()
    terminations: PerceptiveSonicTerminationsCfg = PerceptiveSonicTerminationsCfg()
    events: PerceptiveSonicEventCfg = PerceptiveSonicEventCfg()
    curriculum: PerceptiveSonicCurriculumCfg = PerceptiveSonicCurriculumCfg()
    isaaclab_to_mujoco_mapping: dict = mdp.sonic.G1_ISAACLAB_TO_MUJOCO_MAPPING

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        if hasattr(self.sim, "physx"):
            self.sim.physx.gpu_collision_stack_size = 2**28
            self.sim.physx.gpu_max_rigid_patch_count = 2**19
            self.sim.physx.gpu_found_lost_pairs_capacity = 2**24
            self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**25
        self.viewer = ViewerCfg(
            eye=(3.5, 3.5, 2.5),
            lookat=(0.0, 0.0, 0.8),
            origin_type="asset_root",
            env_index=0,
            asset_name="robot",
        )
        if not getattr(self, "isaaclab_to_mujoco_mapping", None):
            self.isaaclab_to_mujoco_mapping = mdp.sonic.G1_ISAACLAB_TO_MUJOCO_MAPPING
        if not getattr(self, "enable_depth_camera", False):
            self.scene.camera = None
            self.observations.perception = None
        else:
            self.scene.camera.mesh_prim_paths.extend(
                get_g1_link_prim_targets(G1_29DOF_CAMERA_OCCLUSION_LINKS)
            )
            self.scene.camera.update_period = self.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.left_height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.right_height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.left_edge_guard_scanner.update_period = self.decimation * self.sim.dt
        self.scene.right_edge_guard_scanner.update_period = self.decimation * self.sim.dt
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        elif self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = False
        self.commands.motion.terminate_on_motion_complete = True
        self.commands.motion.sample_start_with_episode_horizon = True
        self.commands.motion.reference_contact_events_manifest = "auto"
        self.commands.motion.motion_family_sampling = None
        self.commands.motion.hard_pair_sampling = {"enabled": False}
        self.scene.terrain.terrain_generator = PECP_SONIC_SQUARE_TERRAIN_CFG
        self.commands.motion.long_strip_motion_sampling = {"enabled": False}
        self.commands.motion.motion_family_sampling = None
        motion_lib_cfg = dict(self.commands.motion.motion_lib_cfg)
        adaptive_sampling = dict(motion_lib_cfg.get("adaptive_sampling", {}))
        adaptive_sampling["enable"] = False
        motion_lib_cfg["adaptive_sampling"] = adaptive_sampling
        self.commands.motion.motion_lib_cfg = motion_lib_cfg
        self.terminations.anchor_pos_xy_persistent_drift = None


@configclass
class PerceptiveSonicBaselineETerrainEnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Baseline-E R0-D2c: square ``TerrainGenerator`` + historical discrete obstacles.

    Pins ``PECP_SONIC_BASELINE_E_TERRAIN_CFG`` (33 square columns, no MixedAspect
    strip bank) so hot-resume of ``model_22249`` sees the same mesh contract as
    the original 2026-10-07 train run.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = PECP_SONIC_BASELINE_E_TERRAIN_CFG
        self.scene.left_edge_guard_scanner = None
        self.scene.right_edge_guard_scanner = None


@configclass
class PerceptiveSonicBaselineESweptEnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Strict Baseline-E terrain contract plus only the swept-clearance reward."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = PECP_SONIC_BASELINE_E_TERRAIN_CFG
        self.scene.left_edge_guard_scanner = None
        self.scene.right_edge_guard_scanner = None
        self.rewards.foot_swept_clearance_gaussian = RewTerm(
            func=mdp.foot_swept_clearance_gaussian_reward,
            weight=2.0,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "command_name": "motion",
                "force_threshold": 15.0,
                "sole_z_offset": -0.035,
                "lookahead_frames": 2,
                "target_clearance": 0.0,
                "clearance_std": 0.06,
                "disable_terrain_type_names": (
                    "flat",
                    "rough",
                    "rough_pyramid_slope",
                    "long_slope_course",
                ),
            },
        )


@configclass
class PerceptiveSonicTeacherEvalEnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Schedule-pinned evaluation twin of :class:`PosTrackR0D2cEnvCfg`."""

    rewards: PerceptiveSonicRewardsCfg = PerceptiveSonicRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2048
        self.episode_length_s = 1000000000.0
        self.observations.policy.enable_corruption = False
        self.observations.proprio_seq.enable_corruption = False
        self.observations.motion_ref.enable_corruption = False
        self.curriculum.terrain_levels = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        self.scene.height_scanner.debug_vis = False
        self.enable_depth_camera = False
        self.commands.motion.motion_family_sampling = None
        self.commands.motion.hard_pair_sampling = {"enabled": False}
        self.commands.motion.max_num_load_motions = 2048
        self.commands.motion.sample_start_with_episode_horizon = False
        self.commands.motion.freeze_frame_aug = False
        self.commands.motion.pose_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.commands.motion.velocity_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.commands.motion.joint_position_range = (0.0, 0.0)
        self.commands.motion.joint_velocity_range = (0.0, 0.0)
        self.scene.terrain.terrain_generator = PECP_SONIC_SQUARE_TERRAIN_CFG
        self.commands.motion.long_strip_motion_sampling = {"enabled": False}
        self.terminations.anchor_pos_xy_persistent_drift = None
        self.terminations.persistent_path_no_progress = None


@configclass
class PerceptiveSonicTeacherRecordEnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Record twin of :class:`PosTrackR0D2cEnvCfg`."""

    rewards: PerceptiveSonicRewardsCfg = PerceptiveSonicRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1000000000.0
        self.observations.policy.enable_corruption = False
        self.observations.proprio_seq.enable_corruption = False
        self.observations.motion_ref.enable_corruption = False
        self.curriculum.terrain_levels = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        self.viewer.origin_type = "asset_root"
        self.viewer.env_index = 0
        self.viewer.asset_name = "robot"
        self.viewer.eye = (4.0, 4.0, 3.0)
        self.viewer.lookat = (0.0, 0.0, 0.8)
        self.commands.motion.max_num_load_motions = 128
        self.commands.motion.motion_family_sampling = None
        self.commands.motion.hard_pair_sampling = {"enabled": False}
        self.commands.motion.sample_start_with_episode_horizon = False
        self.scene.height_scanner.debug_vis = True
        self.scene.terrain.terrain_generator = PECP_SONIC_SQUARE_TERRAIN_CFG
        self.commands.motion.long_strip_motion_sampling = {"enabled": False}
        self.terminations.anchor_pos_xy_persistent_drift = None
        self.terminations.persistent_path_no_progress = None


@configclass
class PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg(PerceptiveSonicRewardsCfg):
    """Isolated one-sided legality and dense legal-contact support deficit."""

    illegal_out_of_window = None
    contact_duration_shortfall = None
    foot_stance_support = None
    unsupported_touchdown = None
    undesired_contacts = RewTerm(
        func=mdp.sidecar_undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*", preserve_order=True),
            "sidecar_body_names": list(_FOOT_BODY_NAMES),
            "command_name": "motion",
            "threshold": 20.0,
            "force_threshold_overrides": {name: 15.0 for name in _FOOT_BODY_NAMES},
        },
    )
    legal_contact_support_deficit = RewTerm(
        func=mdp.foot_sidecar_legal_support_deficit_penalty,
        weight=-1.0,
        params={**_ADAPT_LEAD_FOOT_SCAN, "command_name": "motion", "support_eps": 0.02},
    )


@configclass
class PerceptiveSonicActionDynamicsOneSidedContactEnvCfg(PerceptiveSonicTeacherEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )
    rewards: PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg = (
        PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.rewards.foot_swept_clearance_gaussian = RewTerm(
            func=mdp.foot_swept_clearance_gaussian_reward,
            weight=2.0,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "command_name": "motion",
                "force_threshold": 15.0,
                "sole_z_offset": -0.035,
                "lookahead_frames": 2,
                "target_clearance": 0.0,
                "clearance_std": 0.06,
                "disable_terrain_type_names": (
                    "flat",
                    "rough",
                    "rough_pyramid_slope",
                    "long_slope_course",
                ),
            },
        )
        _apply_pathheight_base_ang_vel_rewards(self)


@configclass
class PerceptiveSonicActionDynamicsOneSidedContactEvalEnvCfg(PerceptiveSonicTeacherEvalEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )
    rewards: PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg = (
        PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_pathheight_base_ang_vel_rewards(self)


@configclass
class PerceptiveSonicActionDynamicsOneSidedContactRecordEnvCfg(PerceptiveSonicTeacherRecordEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )
    rewards: PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg = (
        PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_pathheight_base_ang_vel_rewards(self)


@configclass
class PerceptiveSonicPlayEnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Interactive play twin (PosTrack rewards/curriculum)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.episode_length_s = 1000000000.0
        self.commands.motion.sample_start_with_episode_horizon = False
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        self.viewer.asset_name = None
        self.viewer.eye = (8.0, 8.0, 5.5)
        self.viewer.lookat = (0.0, 0.0, 1.0)
        self.terminations.persistent_path_no_progress = None


@configclass
class PerceptiveSonicFrozenSonicPlayEnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Flat-ground play to validate frozen official SONIC (no Teacher residual)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.episode_length_s = 10.0
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        self.observations.policy.enable_corruption = False
        self.observations.proprio_seq.enable_corruption = False
        self.observations.motion_ref.enable_corruption = False
        self.commands.motion.freeze_frame_aug = False
        self.commands.motion.joint_position_range = (0.0, 0.0)
        self.commands.motion.joint_velocity_range = (0.0, 0.0)
        self.commands.motion.pose_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.commands.motion.velocity_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events = PerceptiveSonicEventCfg()
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.randomize_rigid_body_mass = None
        self.events.push_robot = None
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        self.viewer.asset_name = None
        self.viewer.eye = (8.0, 8.0, 5.5)
        self.viewer.lookat = (0.0, 0.0, 1.0)
        self.terminations.persistent_path_no_progress = None


@configclass
class PaperBaselineRewardsCfg(PerceptiveSonicRewardsCfg):
    foot_stumble = RewardTermCfg(
        func=foot_stumble_penalty,
        weight=-15.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                joint_names=None,
                joint_ids=slice(None, None, None),
                fixed_tendon_names=None,
                fixed_tendon_ids=slice(None, None, None),
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                body_ids=slice(None, None, None),
                object_collection_names=None,
                object_collection_ids=slice(None, None, None),
                preserve_order=True,
            ),
            "ratio": 3.0,
            "min_xy_force": 1.0,
        },
    )
    foot_swept_clearance_gaussian = RewardTermCfg(
        func=foot_swept_clearance_penalty,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                joint_names=None,
                joint_ids=slice(None, None, None),
                fixed_tendon_names=None,
                fixed_tendon_ids=slice(None, None, None),
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                body_ids=slice(None, None, None),
                object_collection_names=None,
                object_collection_ids=slice(None, None, None),
                preserve_order=True,
            ),
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=None,
                joint_ids=slice(None, None, None),
                fixed_tendon_names=None,
                fixed_tendon_ids=slice(None, None, None),
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                body_ids=slice(None, None, None),
                object_collection_names=None,
                object_collection_ids=slice(None, None, None),
                preserve_order=True,
            ),
            "command_name": "motion",
            "force_threshold": 15.0,
            "sole_z_offset": -0.035,
            "lookahead_frames": 4,
            "target_clearance": 0.02,
            "clearance_std": 0.06,
            "disable_terrain_type_names": [
                "flat",
                "rough",
                "rough_pyramid_slope",
                "long_slope_course",
            ],
        },
    )
    soft_landing = None


@configclass
class PaperBaselineCurriculumCfg:
    terrain_easy_replay = None
    terrain_levels = CurriculumTermCfg(func=terrain_levels_motion_horizon, params={})
    r3a_gates = CurriculumTermCfg(func=r3a_curriculum_gate_log, params={})


def _apply_environment(cfg, *, evaluation=False):
    cfg.rewards = PaperBaselineRewardsCfg()
    cfg.curriculum = PaperBaselineCurriculumCfg()
    if not evaluation:
        cfg.scene.terrain.terrain_generator = PAPER_BASELINE_TERRAIN_CFG.copy()
    else:
        cfg.curriculum.terrain_levels = None
        cfg.curriculum.r3a_gates = None
    cfg.scene.left_edge_guard_scanner = None
    cfg.scene.right_edge_guard_scanner = None
    cfg.commands.motion.max_num_load_motions = 4096
    cfg.commands.motion.motion_family_sampling = None
    cfg.commands.motion.hard_pair_sampling = {"enabled": False}
    cfg.commands.motion.rebase_rsi_xy_to_env_origin = True
    cfg.commands.motion.sample_start_with_episode_horizon = True
    cfg.commands.motion.start_from_first_frame = True
    cfg.commands.motion.tcrs_max_horizon = 1000
    cfg.commands.motion.motion_lib_cfg["adaptive_sampling"]["enable"] = False
    cfg.commands.motion.sample_start_with_episode_horizon = not evaluation
    cfg.episode_length_s = 1000000000.0 if evaluation else 20.0
    cfg.scene.num_envs = 1 if evaluation else 8192
    cfg.enable_depth_camera = False


_SIDECAR_COST_ABLATION = (
    "illegal_out_of_window",
    "contact_duration_shortfall",
    "extra_contact_rising_edge",
)


def _remove_three_sidecar_costs(cfg):
    for name in _SIDECAR_COST_ABLATION:
        setattr(cfg.rewards, name, None)


@configclass
class Paper_baseline1EnvCfg(PerceptiveSonicTeacherEnvCfg):
    """Teacher F training objective: old terrain, four-point swept, no easy replay."""

    def __post_init__(self):
        super().__post_init__()
        _apply_environment(self)


@configclass
class Paper_baseline1EvalEnvCfg(PerceptiveSonicTeacherEvalEnvCfg):
    """Schedule-pinned eval; evaluator supplies the formal test terrain pack."""

    def __post_init__(self):
        super().__post_init__()
        _apply_environment(self, evaluation=True)


@configclass
class Paper_baseline1RecordEnvCfg(PerceptiveSonicTeacherRecordEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_environment(self, evaluation=True)


@configclass
class Paper_baseline1NoSweptEnvCfg(Paper_baseline1EnvCfg):
    """Matched-budget E continuation: same historical F contract except swept."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.foot_swept_clearance_gaussian = None


@configclass
class Paper_baseline1NoSweptEvalEnvCfg(Paper_baseline1EvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.foot_swept_clearance_gaussian = None


@configclass
class Paper_baseline1NoSweptRecordEnvCfg(Paper_baseline1RecordEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.foot_swept_clearance_gaussian = None


@configclass
class Paper_baseline1NoSidecarCostsEnvCfg(Paper_baseline1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _remove_three_sidecar_costs(self)


@configclass
class Paper_baseline1NoSidecarCostsEvalEnvCfg(Paper_baseline1EvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _remove_three_sidecar_costs(self)


@configclass
class Paper_baseline1NoSidecarCostsRecordEnvCfg(Paper_baseline1RecordEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _remove_three_sidecar_costs(self)


def _apply_f_terrain_curriculum(cfg):
    cfg.scene.terrain.terrain_generator = PAPER_BASELINE_TERRAIN_CFG.copy()
    cfg.scene.left_edge_guard_scanner = None
    cfg.scene.right_edge_guard_scanner = None
    cfg.curriculum = PaperBaselineCurriculumCfg()


@configclass
class PaperActionDynamicsFTerrainEnvCfg(PerceptiveSonicActionDynamicsOneSidedContactEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_f_terrain_curriculum(self)


def _add_anchor_ang_vel(cfg):
    cfg.rewards.track_sonic_anchor_ang_vel = RewTerm(
        func=mdp.track_relative_body_ang_vel_gaussian,
        weight=cfg.rewards.track_sonic_anchor_lin_vel_xy.weight,
        params={"command_name": "motion", "body_names": ["pelvis"], "std": 1.0, "maha_coef": 1.0},
    )


@configclass
class PaperBaseline1ActionDynamicsAngVelEnvCfg(Paper_baseline1EnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _add_anchor_ang_vel(self)


@configclass
class PaperBaseline1ActionDynamicsAngVelEvalEnvCfg(Paper_baseline1EvalEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _add_anchor_ang_vel(self)


@configclass
class PaperBaseline1ActionDynamicsAngVelRecordEnvCfg(Paper_baseline1RecordEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _add_anchor_ang_vel(self)


@configclass
class PaperBaseline1NoHRefActionDynamicsEnvCfg(Paper_baseline1EnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )


@configclass
class PaperBaseline1NoHRefActionDynamicsEvalEnvCfg(Paper_baseline1EvalEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )


@configclass
class PaperBaseline1NoHRefActionDynamicsRecordEnvCfg(Paper_baseline1RecordEnvCfg):
    observations: PerceptiveSonicActionDynamicsObservationsCfg = (
        PerceptiveSonicActionDynamicsObservationsCfg()
    )
