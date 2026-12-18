"""Depth DAgger training and schedule-pinned evaluation environments."""

from __future__ import annotations
from isaaclab.utils import configclass
from unitree_rl_lab.tasks.perceptive_sonic import mdp
from unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg import (
    PerceptiveSonicTeacherEnvCfg,
)
from instinctlab.envs.mdp.observations.exteroception import delayed_visualizable_image
from unitree_rl_lab.tasks.perceptive_sonic.mdp.constant_depth_ablation import constant_zero_depth
from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import STUDENT_F_TERRAIN_CFG

_STUDENT_DEPTH_UPDATE_PERIOD_S = 1.0 / 30.0
_STUDENT_DEPTH_CAMERA_HZ = 30.0
_STUDENT_DEPTH_HISTORY_SKIP = 3
_STUDENT_DEPTH_DELAY_RANGES = (0, 1)


def _clear_all_reward_terms(rewards_cfg) -> int:
    """Null every RewTerm on a rewards configclass (Isaac skips ``None``)."""
    if rewards_cfg is None:
        return 0
    fields = getattr(rewards_cfg, "__dataclass_fields__", None)
    names = (
        list(fields.keys())
        if fields is not None
        else [k for k in vars(rewards_cfg) if not str(k).startswith("_")]
    )
    cleared = 0
    for name in names:
        if getattr(rewards_cfg, name, None) is not None:
            setattr(rewards_cfg, name, None)
            cleared += 1
    return cleared


def _strip_dagger_nonessential_env_cost(env_cfg) -> None:
    """Drop PPO-only env cost for pure DAgger (BC does not use rewards/critic).

    Keeps terminations + terrain_levels (success/path from termination+command).
    Clears reward terms, reward-gated curriculum logs, critic obs, and the
    reference-contact sidecar that only fed contact rewards.
    """
    n_rew = _clear_all_reward_terms(getattr(env_cfg, "rewards", None))
    curriculum = getattr(env_cfg, "curriculum", None)
    if curriculum is not None and getattr(curriculum, "r3a_gates", None) is not None:
        curriculum.r3a_gates = None
    observations = getattr(env_cfg, "observations", None)
    if observations is not None and getattr(observations, "critic", None) is not None:
        observations.critic = None
    motion = getattr(getattr(env_cfg, "commands", None), "motion", None)
    if motion is not None and hasattr(motion, "reference_contact_events_manifest"):
        motion.reference_contact_events_manifest = None
    print(
        f"[INFO] DAgger env strip: cleared_reward_terms={n_rew}, r3a_gates=off, critic_obs=off, reference_contact_events=off",
        flush=True,
    )


def _apply_student_depth_image_term(depth_term, *, num_output_frames: int) -> None:
    """Point perception/depth_image at the read-only student ring term."""
    frames = max(1, int(num_output_frames))
    depth_term.func = mdp.depth_image_student
    params = dict(depth_term.params)
    params["data_type"] = "distance_to_image_plane_noised"
    params["history_skip_frames"] = _STUDENT_DEPTH_HISTORY_SKIP
    params["num_output_frames"] = frames
    params["delayed_frame_ranges"] = _STUDENT_DEPTH_DELAY_RANGES
    params["update_hz"] = _STUDENT_DEPTH_CAMERA_HZ
    depth_term.params = params


def _stash_student_depth_clock_cfg(env_cfg, *, num_output_frames: int) -> None:
    """Cfg fields consumed by ``attach_depth_camera_clock`` (not Isaac schema)."""
    env_cfg._student_depth_independent_sense = True
    env_cfg._student_depth_camera_hz = _STUDENT_DEPTH_CAMERA_HZ
    env_cfg._student_depth_sensor_name = "camera"
    env_cfg._student_depth_data_type = "distance_to_image_plane_noised"
    env_cfg._student_depth_num_frames = int(num_output_frames)
    env_cfg._student_depth_history_skip = _STUDENT_DEPTH_HISTORY_SKIP
    env_cfg._student_depth_delay_ranges = _STUDENT_DEPTH_DELAY_RANGES


def _configure_student_depth_camera(env_cfg, *, num_output_frames: int) -> None:
    """Pin deployable 30 Hz depth history on a Teacher-derived env.

    Tok cadence is owned by the physics ``DepthCameraClock`` ring; InstinctLab
    ``data_histories`` stay empty.  Tok10 keeps skip=3 (same deploy contract).
    """
    frames = int(num_output_frames)
    if frames <= 0:
        raise ValueError("num_output_frames must be positive")
    env_cfg.scene.camera.update_period = _STUDENT_DEPTH_UPDATE_PERIOD_S
    env_cfg.scene.camera.data_histories = {}
    depth_term = env_cfg.observations.perception.depth_image
    _apply_student_depth_image_term(depth_term, num_output_frames=frames)
    _stash_student_depth_clock_cfg(env_cfg, num_output_frames=frames)


def _force_student_adaptive_sampling_off(env_cfg) -> None:
    """Defense-in-depth: Student must not inherit GEAR failure-bin adaptive sampling."""
    motion_lib_cfg = dict(env_cfg.commands.motion.motion_lib_cfg)
    adaptive_sampling = dict(motion_lib_cfg.get("adaptive_sampling", {}))
    adaptive_sampling["enable"] = False
    motion_lib_cfg["adaptive_sampling"] = adaptive_sampling
    env_cfg.commands.motion.motion_lib_cfg = motion_lib_cfg


@configclass
class PerceptiveSonicStudentEnvCfg(PerceptiveSonicTeacherEnvCfg):
    enable_depth_camera: bool = True

    def __post_init__(self):
        super().__post_init__()
        _force_student_adaptive_sampling_off(self)
        _strip_dagger_nonessential_env_cost(self)
        _configure_student_depth_camera(self, num_output_frames=10)


@configclass
class PerceptiveSonicStudentEvalEnvCfg(PerceptiveSonicTeacherEnvCfg):
    enable_depth_camera: bool = True

    def __post_init__(self):
        super().__post_init__()
        _force_student_adaptive_sampling_off(self)
        _strip_dagger_nonessential_env_cost(self)
        self.scene.num_envs = 2048
        self.episode_length_s = 1000000000.0
        self.observations.policy.enable_corruption = False
        self.observations.proprio_seq.enable_corruption = False
        self.observations.motion_ref.enable_corruption = False
        self.curriculum.terrain_levels = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        self.scene.height_scanner.debug_vis = False
        self.commands.motion.max_num_load_motions = 2048
        self.commands.motion.sample_start_with_episode_horizon = False
        self.commands.motion.start_from_first_frame = True
        self.commands.motion.freeze_frame_aug = False
        self.commands.motion.motion_family_sampling = None
        self.commands.motion.hard_pair_sampling = {"enabled": False}
        self.terminations.persistent_path_no_progress = None
        self.terminations.anchor_pos_xy_persistent_drift = None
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
        _configure_student_depth_camera(self, num_output_frames=10)


@configclass
class PerceptiveSonicStudentRecordEnvCfg(PerceptiveSonicTeacherEnvCfg):
    enable_depth_camera: bool = True

    def __post_init__(self):
        super().__post_init__()
        _force_student_adaptive_sampling_off(self)
        _strip_dagger_nonessential_env_cost(self)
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
        self.commands.motion.sample_start_with_episode_horizon = False
        self.terminations.persistent_path_no_progress = None
        _configure_student_depth_camera(self, num_output_frames=10)


@configclass
class StudentFTok10Camera30HzDAggerEnvCfg(PerceptiveSonicStudentEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STUDENT_F_TERRAIN_CFG.copy()
        self.curriculum.terrain_levels.params = {}
        self.curriculum.terrain_easy_replay = None


@configclass
class PaperStudentFLegacyDepthEvalEnvCfg(PerceptiveSonicStudentEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_legacy_depth_history(self)


def apply_constant_depth(cfg, condition):
    cfg.observations.perception.depth_image.func = constant_zero_depth
    cfg.observations.perception.depth_image.params = {"num_frames": 10, "height": 18, "width": 32}
    cfg.scene.camera = None
    cfg.enable_depth_camera = False
    cfg._student_depth_independent_sense = False
    cfg._paper_depth_input_condition = condition
    print(f"[paper perception ablation] {condition}; zero [B,10,18,32]; camera disabled")


@configclass
class PaperBlindStudentEnvCfg(StudentFTok10Camera30HzDAggerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_constant_depth(self, "blind_constant_trained")


@configclass
class PaperBlindStudentEvalEnvCfg(PerceptiveSonicStudentEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_constant_depth(self, "blind_constant_trained")


@configclass
class PaperDepthZeroEvalEnvCfg(PerceptiveSonicStudentEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_constant_depth(self, "depth_zero_failure")


def _configure_legacy_depth_history(env_cfg):
    """Replay the original Student camera clock and history layout."""
    env_cfg._student_depth_independent_sense = False
    env_cfg.scene.lazy_sensor_update = True
    env_cfg.scene.camera.update_period = 1.0 / 30.0
    env_cfg.scene.camera.data_histories = {"distance_to_image_plane_noised": 32}
    term = env_cfg.observations.perception.depth_image
    term.func = delayed_visualizable_image
    term.params = {
        "data_type": "distance_to_image_plane_noised_history",
        "sensor_cfg": term.params["sensor_cfg"],
        "history_skip_frames": 3,
        "num_output_frames": 10,
        "delayed_frame_ranges": (0, 1),
        "debug_vis": False,
    }


@configclass
class DiffusionStudentEnvCfg(StudentFTok10Camera30HzDAggerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_legacy_depth_history(self)


@configclass
class PaperStudentFLegacyDepthTrainEnvCfg(StudentFTok10Camera30HzDAggerEnvCfg):
    """Student training with the historical stacked-depth camera timing."""

    def __post_init__(self):
        super().__post_init__()
        _configure_legacy_depth_history(self)
