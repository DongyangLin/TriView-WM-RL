"""Configuration for the retained Perceptive SONIC experiments."""

from __future__ import annotations
import os
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
from unitree_rl_lab.tasks.perceptive_sonic.agents.sonic_ckpt_presets import (
    build_sonic_module_cfg,
    get_sonic_ckpt_preset,
    resolve_sonic_ckpt_version,
)

_SONIC_CKPT_VERSION = resolve_sonic_ckpt_version()
_SONIC_PRESET = get_sonic_ckpt_preset(_SONIC_CKPT_VERSION)
_DEFAULT_SONIC_CHECKPOINT = _SONIC_PRESET.checkpoint
_G1_MOTION_REF_NAMES = list(_SONIC_PRESET.g1_motion_ref_names)
_SMPL_MOTION_REF_NAMES = list(_SONIC_PRESET.smpl_motion_ref_names)
_ALL_MOTION_REF_DIMS = dict(_SONIC_PRESET.motion_ref_dims)
_ALL_MOTION_REF_DIMS.setdefault("encoder_index", (10, 2))
_MOTION_ENCODER_MODE = os.environ.get("PERCEPTIVE_SONIC_MOTION_ENCODER", "auto").strip().lower()
if _MOTION_ENCODER_MODE in ("auto", "", "default"):
    _MOTION_ENCODER_MODE = "smpl" if os.environ.get("PERCEPTIVE_SONIC_SMPL_MOTION_LIBS") else "g1"
elif _MOTION_ENCODER_MODE in ("robot",):
    _MOTION_ENCODER_MODE = "g1"
if _MOTION_ENCODER_MODE == "smpl":
    _ACTIVE_MOTION_REF_NAMES = _SMPL_MOTION_REF_NAMES
elif _MOTION_ENCODER_MODE == "mixed":
    _ACTIVE_MOTION_REF_NAMES = _G1_MOTION_REF_NAMES + _SMPL_MOTION_REF_NAMES + ["encoder_index"]
else:
    _ACTIVE_MOTION_REF_NAMES = _G1_MOTION_REF_NAMES
_DEFAULT_SONIC_MODULE_CFG = build_sonic_module_cfg(
    _SONIC_CKPT_VERSION, motion_encoder_mode=_MOTION_ENCODER_MODE
)
_G1_29DOF_JOINT_ORDER = list(G1_29DOF_JOINT_ORDER)
_STYLE_REWARD_TERMS = [
    "track_sonic_anchor_pos_xy",
    "track_sonic_anchor_rel_z",
    "track_sonic_anchor_lin_vel_xy",
    "track_sonic_anchor_ori",
    "track_sonic_upper_pos",
    "track_sonic_upper_ori",
    "track_sonic_upper_lin_vel",
    "track_sonic_upper_ang_vel",
    "track_sonic_lower_pos",
    "track_sonic_lower_ori",
    "track_sonic_lower_lin_vel",
    "track_sonic_lower_ang_vel",
    "action_rate_l2",
    "residual_rate_low_ref_vel_xy",
    "anti_shake_ang_vel",
    "feet_acc",
]
_PHYSICS_REWARD_TERMS = [
    "illegal_out_of_window",
    "contact_duration_shortfall",
    "extra_contact_rising_edge",
    "foot_slip",
    "foot_stumble",
    "unsupported_touchdown",
    "undesired_contacts",
    "joint_limit",
    "is_terminated",
]
_SWEPT_PHYSICS_REWARD_TERMS = [*_PHYSICS_REWARD_TERMS, "foot_swept_clearance_gaussian"]


@configclass
class PerceptiveSonicTeacherPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "PerceptiveSonicTeacherActorCritic"
    noise_std_type: str = "scalar"
    actor_hidden_dims: list[int] = [256, 256]
    critic_hidden_dims: list[int] = [256, 256, 256]
    activation: str = "elu"
    train_action_std: bool = True
    residual_mode: str = "delta_a"
    residual_scale: float = 1.0
    delta_a_joint_group: str = "all"
    delta_a_active_joint_names: list[str] = list(_G1_29DOF_JOINT_ORDER)
    init_noise_std: list[float] = [0.05] * len(_G1_29DOF_JOINT_ORDER)
    min_noise_std: list[float] = [0.001] * len(_G1_29DOF_JOINT_ORDER)
    max_noise_std: list[float] = [0.5] * len(_G1_29DOF_JOINT_ORDER)
    architecture: str = "intent"
    token_grid: list[int] = [4, 4]
    attn_heads: int = 4
    intent_use_terrain_tokens: bool = True
    resume_std_reset: bool = False
    resume_std_reset_threshold: float = 0.14
    resume_noise_std: float = 0.08
    freeze_sonic: bool = True
    perceptive_dim: int = 64
    encoder_hidden_dims: list[int] = [256, 256]
    adaptor_hidden_dims: list[int] = [2048, 1024, 1024]
    adaptor_embed_dim: int = 256
    enable_foot_patch_recon: bool = False
    foot_recon_target: str = "patch"
    enable_proprio_velocity_prediction: bool = False
    foot_patch_recon_hidden_dim: int = 128
    foot_patch_dim: int = 72
    intent_hidden_dims: list[int] | None = None
    control_hidden_dims: list[int] | None = None
    query_fusion_mode: str = "branch_mlp"
    query_hidden_dims: list[int] | None = None
    cross_attn_query: str = "foot_xy_dual"
    foot_terrain_fusion: str = "cross_attention"
    foot_terrain_mlp_hidden_dim: int = 128
    trunk_input: str = "h_ctx_a_proprio"
    a_sonic_history_length: int = 1
    enable_foothold_critic: bool = True
    enable_safety_critic: bool = True
    sequence_center_index: int = -1
    proprio_term_dims: list[int] = [3, 29, 29, 29, 3]
    num_joint_actions: int = 29
    perceptive_obs_groups: dict = {
        "actor_obs": "policy",
        "height_map": "teacher_perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
        "foot_xy_scanner": "foot_xy_scanner",
    }
    motion_ref_names: list[str] = list(_ACTIVE_MOTION_REF_NAMES)
    motion_ref_dims: dict = dict(_ALL_MOTION_REF_DIMS)
    sonic_module_cfg: dict = dict(_DEFAULT_SONIC_MODULE_CFG)
    sonic_ckpt_version: str = _SONIC_CKPT_VERSION
    sonic_checkpoint: str = _DEFAULT_SONIC_CHECKPOINT


@configclass
class PerceptiveSonicTeacherPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "PerceptiveSonicTeacherGroupedGAEPPO"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.0015
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 0.0001
    critic_learning_rate: float = 0.001
    sonic_decoder_lr_scale: float = 1.0
    terrain_film_lr_scale: float = 1.0
    schedule: str = "adaptive"
    adaptive_lr_min: float = 1e-05
    adaptive_lr_max: float = 0.0002
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    residual_magnitude_coef: float = 0.0
    residual_velocity_coef: float = 0.0
    residual_acceleration_coef: float = 0.0
    foot_patch_recon_coef: float = 0.0
    foot_path_height_coef: float = 0.0
    proprio_velocity_coef: float = 0.0
    flat_identity_coef: float = 0.03
    upper_waist_residual_magnitude_coef: float = 0.01
    gradient_diag_interval: int = 50
    flat_local_flat_dh: float = 0.05
    flat_local_hard_dh: float = 0.2
    flat_local_crop_x_back: float = 0.15
    flat_local_crop_x_front: float = 0.45
    flat_local_crop_y_half_width: float = 0.25
    flat_height_var_threshold: float = 0.0001
    flat_identity_gate_mode: str = "variance"
    foothold_reward_terms: list[str] = list(_STYLE_REWARD_TERMS)
    safety_reward_terms: list[str] = list(_PHYSICS_REWARD_TERMS)
    group_names: list[str] = ["task", "style", "physics"]
    balance_group_advantages: bool = False


@configclass
class PerceptiveSonicTeacherRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "PerceptiveSonicTeacherOnPolicyRunner"
    num_steps_per_env: int = 24
    max_iterations: int = 30000
    save_interval: int = 500
    experiment_name: str = "g1_perceptive_sonic_teacher_delta_a_intent"
    empirical_normalization: bool = False
    motion_resample_interval: int = 250
    resume_load_optimizer: bool = True
    policy: PerceptiveSonicTeacherPolicyCfg = PerceptiveSonicTeacherPolicyCfg()
    algorithm: PerceptiveSonicTeacherPPOCfg = PerceptiveSonicTeacherPPOCfg()


@configclass
class PerceptiveSonicTeacherSweptPPOCfg(PerceptiveSonicTeacherPPOCfg):
    safety_reward_terms: list[str] = list(_SWEPT_PHYSICS_REWARD_TERMS)


@configclass
class PerceptiveSonicTeacherSweptRunnerCfg(PerceptiveSonicTeacherRunnerCfg):
    algorithm: PerceptiveSonicTeacherSweptPPOCfg = PerceptiveSonicTeacherSweptPPOCfg()


@configclass
class PerceptiveSonicTeacherActionDynamicsPolicyCfg(PerceptiveSonicTeacherPolicyCfg):
    enable_foot_patch_recon: bool = True
    foot_recon_target: str = "future_path_height"
    enable_proprio_velocity_prediction: bool = True
    foot_patch_dim: int = 8
    perceptive_obs_groups: dict = {
        "actor_obs": "policy",
        "height_map": "teacher_perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
        "foot_xy_scanner": "foot_xy_scanner",
        "foot_scans": "foot_future_path_height",
        "proprio_velocity_target": "proprio_velocity_target",
    }
    enable_action_conditioned_prediction: bool = True


@configclass
class PerceptiveSonicActionDynamicsPPOCfg(PerceptiveSonicTeacherPPOCfg):
    foot_path_height_coef: float = 0.5
    proprio_velocity_coef: float = 1.0
    safety_reward_terms: list[str] = list(_SWEPT_PHYSICS_REWARD_TERMS)
    next_sole_height_coef: float = 1.0
    next_contact_coef: float = 1.0
    next_contact_transition_weight: float = 1.0
    next_height_scan_coef: float = 0.2
    mean_smoothing_command_coef: float = 0.0
    mean_smoothing_residual_coef: float = 0.0
    mean_smoothing_max_ref_speed: float = 0.1
    next_foot_displacement_coef: float = 1.0
    next_base_velocity_change_coef: float = 1.0
    foot_displacement_scale: float = 0.02
    base_linear_velocity_change_scale: float = 0.1
    base_angular_velocity_change_scale: float = 0.5


@configclass
class PerceptiveSonicActionDynamicsOneSidedContactPPOCfg(PerceptiveSonicTeacherPPOCfg):
    foot_path_height_coef: float = 0.5
    proprio_velocity_coef: float = 1.0
    foothold_reward_terms: list[str] = list(
        [
            "track_sonic_anchor_pos_xy",
            "track_sonic_anchor_rel_z",
            "track_sonic_anchor_lin_vel_xy",
            "track_sonic_anchor_ori",
            "track_sonic_upper_pos",
            "track_sonic_upper_ori",
            "track_sonic_upper_lin_vel",
            "track_sonic_upper_ang_vel",
            "track_sonic_lower_pos",
            "track_sonic_lower_ori",
            "track_sonic_lower_lin_vel",
            "track_sonic_lower_ang_vel",
            "action_rate_l2",
            "residual_rate_low_ref_vel_xy",
            "anti_shake_ang_vel",
            "feet_acc",
            "track_sonic_anchor_ang_vel",
        ]
    )
    safety_reward_terms: list[str] = [
        term
        for term in [
            "illegal_out_of_window",
            "contact_duration_shortfall",
            "extra_contact_rising_edge",
            "foot_slip",
            "foot_stumble",
            "unsupported_touchdown",
            "undesired_contacts",
            "joint_limit",
            "is_terminated",
            "foot_swept_clearance_gaussian",
        ]
        if term
        not in ("illegal_out_of_window", "contact_duration_shortfall", "unsupported_touchdown")
    ] + ["legal_contact_support_deficit", "soft_landing"]
    next_sole_height_coef: float = 1.0
    next_contact_coef: float = 1.0
    next_contact_transition_weight: float = 5.0
    next_height_scan_coef: float = 0.2
    mean_smoothing_command_coef: float = 0.0
    mean_smoothing_residual_coef: float = 0.0
    mean_smoothing_max_ref_speed: float = 0.1
    next_foot_displacement_coef: float = 1.0
    next_base_velocity_change_coef: float = 1.0
    foot_displacement_scale: float = 0.02
    base_linear_velocity_change_scale: float = 0.1
    base_angular_velocity_change_scale: float = 0.5


@configclass
class PerceptiveSonicTeacherActionDynamicsOneSidedContactRunnerCfg(PerceptiveSonicTeacherRunnerCfg):
    policy: PerceptiveSonicTeacherActionDynamicsPolicyCfg = (
        PerceptiveSonicTeacherActionDynamicsPolicyCfg()
    )
    algorithm: PerceptiveSonicActionDynamicsOneSidedContactPPOCfg = (
        PerceptiveSonicActionDynamicsOneSidedContactPPOCfg()
    )


_SIDECAR_COST_ABLATION = (
    "illegal_out_of_window",
    "contact_duration_shortfall",
    "extra_contact_rising_edge",
)


@configclass
class Paper_baseline1RunnerCfg(PerceptiveSonicTeacherRunnerCfg):
    algorithm: PerceptiveSonicTeacherSweptPPOCfg = PerceptiveSonicTeacherSweptPPOCfg()
    "F Actor-L / FootQ / frozen SONIC, with no prediction auxiliaries."

    def __post_init__(self):
        self.experiment_name = "paper_baseline1"
        self.run_name = "paper_baseline1_teacher_f"
        self.resume = False
        self.max_iterations = 30000


@configclass
class Paper_baseline1NoSweptRunnerCfg(Paper_baseline1RunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"
        self.algorithm.safety_reward_terms = [
            name
            for name in self.algorithm.safety_reward_terms
            if name != "foot_swept_clearance_gaussian"
        ]
        self.run_name = "paper_baseline1_teacher_no_swept"


@configclass
class Paper_baseline1NoSidecarCostsRunnerCfg(Paper_baseline1RunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.safety_reward_terms = [
            name
            for name in self.algorithm.safety_reward_terms
            if name not in _SIDECAR_COST_ABLATION
        ]
        self.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"
        self.run_name = "paper_baseline1_no_three_sidecar_costs"
        self.max_iterations = 28500


@configclass
class PaperActionDynamicsFTerrainRunnerCfg(
    PerceptiveSonicTeacherActionDynamicsOneSidedContactRunnerCfg
):
    def __post_init__(self):
        parent_init = getattr(super(), "__post_init__", None)
        if parent_init is not None:
            parent_init()
        self.resume = False
        self.max_iterations = 28500
        self.algorithm.learning_rate = 0.0001
        self.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"


@configclass
class PaperBaseline1ActionDynamicsAngVelRunnerCfg(Paper_baseline1RunnerCfg):
    policy: PerceptiveSonicTeacherActionDynamicsPolicyCfg = (
        PerceptiveSonicTeacherActionDynamicsPolicyCfg()
    )
    algorithm: PerceptiveSonicActionDynamicsPPOCfg = PerceptiveSonicActionDynamicsPPOCfg()

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.foothold_reward_terms = list(self.algorithm.foothold_reward_terms) + [
            "track_sonic_anchor_ang_vel"
        ]
        self.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"
        self.run_name = "paper_baseline1_actiondyn_anchorangvel"
        self.max_iterations = 28500


@configclass
class PaperBaseline1ActionDynamicsAngVelNoHRefRunnerCfg(
    PaperBaseline1ActionDynamicsAngVelRunnerCfg
):
    """Matched scratch ablation: [terrain ctx; a_SONIC; proprio], 3 x 256.

    Frozen SONIC still supplies a_SONIC. Only the direct h_ref branch into
    the shared pre-trunk feature is removed from Actor and prediction heads.
    """

    def __post_init__(self):
        super().__post_init__()
        self.policy.trunk_input = "ctx_a_proprio"
        self.run_name = "paper_baseline1_actiondyn_anchorangvel_no_h_ref"


@configclass
class PaperBaseline1NoHRefRunnerCfg(Paper_baseline1RunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        if self.policy.architecture != "intent" or self.policy.cross_attn_query != "foot_xy_dual":
            raise RuntimeError("NoHRef requires the frozen Teacher F FootQ actor")
        self.policy.trunk_input = "ctx_a_proprio"
        self.resume = False
        self.max_iterations = 28500
        self.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"
        self.run_name = "paper_baseline1_nohref_fscratch"


@configclass
class PaperBaseline1NoHRefActionDynamicsRunnerCfg(Paper_baseline1RunnerCfg):
    policy: PerceptiveSonicTeacherActionDynamicsPolicyCfg = (
        PerceptiveSonicTeacherActionDynamicsPolicyCfg()
    )
    algorithm: PerceptiveSonicActionDynamicsPPOCfg = PerceptiveSonicActionDynamicsPPOCfg()

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "paper_baseline1_nohref_actiondyn_fscratch"
        self.policy.trunk_input = "ctx_a_proprio"
        self.resume = False
        self.max_iterations = 28500
        self.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"


def _configure_decoder_policy(cfg) -> None:
    cfg.policy.architecture = "intent_decoder_footq"
    cfg.policy.residual_mode = "absolute_a"
    cfg.policy.freeze_sonic = False
    cfg.policy.cross_attn_query = "foot_xy_dual"
    cfg.policy.trunk_input = "h_ctx_a_proprio"
    cfg.policy.a_sonic_history_length = 10
    cfg.policy.residual_scale = 1.0
    cfg.algorithm.sonic_decoder_lr_scale = 0.01
    cfg.experiment_name = "g1_perceptive_sonic_teacher_delta_a_intent"
    cfg.resume = False


@configclass
class PaperBaseline1DecoderFineTuneFRunnerCfg(Paper_baseline1RunnerCfg):
    """F objective from scratch: zero-init FootQ FiLM into pretrained g1_dyn."""

    def __post_init__(self):
        super().__post_init__()
        _configure_decoder_policy(self)
        self.policy.architecture = "intent_decoder_footq_film"
        self.algorithm.learning_rate = 2e-05
        self.algorithm.adaptive_lr_min = 1e-05
        self.algorithm.adaptive_lr_max = 5e-05
        self.algorithm.sonic_decoder_lr_scale = 0.05
        self.algorithm.terrain_film_lr_scale = 0.1
        self.run_name = "paper_decoder_film_f_scratch_seed42"
        self.max_iterations = 28500


@configclass
class PaperFlattenMLPRunnerCfg(Paper_baseline1RunnerCfg):
    """Restore the scratch Flatten-MLP policy's network layout for evaluation."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.cross_attn_query = "foot_xy_dual"
        self.policy.foot_terrain_fusion = "flatten_mlp"
        self.policy.foot_terrain_mlp_hidden_dim = 128
        self.experiment_name = "paper_cross_attention_ablation"
        self.run_name = "footq_flatten_mlp_v8_restored_scratch_seed42_env8192_g0g1"
