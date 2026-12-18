"""Depth DAgger policy, supervised objective and runner configuration."""

from __future__ import annotations
import os
from unitree_rl_lab.tasks.perceptive_sonic.agents.teacher_checkpoint import DEFAULT_TEACHER_RUN_DIR
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg import (
    _ALL_MOTION_REF_DIMS,
    _ACTIVE_MOTION_REF_NAMES,
    _DEFAULT_SONIC_CHECKPOINT,
    _DEFAULT_SONIC_MODULE_CFG,
    _SONIC_CKPT_VERSION,
)

_TEACHER_RUN_DIR = DEFAULT_TEACHER_RUN_DIR
_TEACHER_CHECKPOINT = os.path.join(DEFAULT_TEACHER_RUN_DIR, "model_28500.pt")
_DEFAULT_DEPTH_SHAPE = [18, 32]


@configclass
class PerceptiveSonicStudentPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "PerceptiveSonicStudentPolicy"
    init_noise_std: float = 0.0
    noise_std_type: str = "scalar"
    actor_hidden_dims: list[int] = [256, 256]
    critic_hidden_dims: list[int] = [256, 256, 256]
    activation: str = "elu"
    freeze_sonic: bool = True
    residual_scale: float = 1.0
    residual_mode: str = "delta_a"
    architecture: str = "intent"
    token_grid: list[int] = [4, 4]
    cnn_strides: list[int] = [2, 2]
    attn_heads: int = 4
    perceptive_dim: int = 64
    adaptor_hidden_dims: list[int] = [2048, 1024, 1024]
    query_fusion_mode: str = "branch_mlp"
    query_hidden_dims: list[int] | None = None
    sequence_center_index: int = -1
    proprio_term_dims: list[int] = [3, 29, 29, 29, 3]
    num_joint_actions: int = 29
    intent_use_motion_ref: bool = True
    depth_shape: list[int] = list(_DEFAULT_DEPTH_SHAPE)
    depth_in_channels: int = 10
    depth_use_full_sequence: bool = True
    depth_temporal_attention: bool = True
    depth_temporal_attn_heads: int = 4
    depth_temporal_ffn_dim: int = 128
    perceptive_obs_groups: dict = {
        "actor_obs": "policy",
        "depth": "perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
    }
    motion_ref_names: list[str] = list(_ACTIVE_MOTION_REF_NAMES)
    motion_ref_dims: dict = dict(_ALL_MOTION_REF_DIMS)
    sonic_module_cfg: dict = dict(_DEFAULT_SONIC_MODULE_CFG)
    sonic_ckpt_version: str = _SONIC_CKPT_VERSION
    sonic_checkpoint: str = _DEFAULT_SONIC_CHECKPOINT
    teacher_checkpoint: str = ""
    adaptor_embed_dim: int = 256
    cross_attn_query: str = "proprio_only"
    trunk_input: str = "h_ctx_a_proprio"


@configclass
class PerceptiveSonicStudentBCCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "PerceptiveSonicStudentBC"
    learning_rate: float = 0.0005
    num_learning_epochs: int = 1
    num_mini_batches: int = 4
    max_grad_norm: float = 1.0
    loss_type: str = "huber"
    huber_delta: float = 1.0
    token_loss_coef: float = 0.5
    token_loss_type: str = "huber"
    ctx_loss_coef: float = 0.0
    ctx_loss_type: str = "huber"
    ctx_target_field: str = "ctx"
    query_loss_coef: float = 0.0
    query_loss_type: str = "huber"
    value_loss_coef: float = 0.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    schedule: str = "fixed"


@configclass
class PerceptiveSonicStudentRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "PerceptiveSonicStudentDistillRunner"
    num_steps_per_env: int = 24
    max_iterations: int = 30000
    save_interval: int = 500
    experiment_name: str = "student/dagger"
    empirical_normalization: bool = False
    motion_resample_interval: int = 250
    collection_mode: str = "student"
    teacher_run_dir: str = _TEACHER_RUN_DIR
    teacher_checkpoint: str = _TEACHER_CHECKPOINT
    teacher_policy: dict | None = None
    rollout_filter: dict = {
        "enabled": True,
        "stall_max_s": 1.0,
        "stall_speed_eps": 0.05,
        "stall_ref_speed_min": 0.15,
        "max_lag_m": 1.5,
        "max_lat_m": 0.6,
        "drop_hard_terminate": False,
        "drop_stall_tail": False,
        "drop_lag_tail": False,
        "drop_lat_tail": False,
        "hard_lookback_s": 0.0,
        "moderate_lag_m": 0.75,
        "moderate_lat_m": 0.3,
    }
    policy: PerceptiveSonicStudentPolicyCfg = PerceptiveSonicStudentPolicyCfg()
    algorithm: PerceptiveSonicStudentBCCfg = PerceptiveSonicStudentBCCfg()
    enforce_teacher_rollout: bool = False
    ratio_teacher_rollout: float = 0.0
    dagger_beta_start: float = 0.0
    dagger_beta_end: float = 0.0
    dagger_beta_decay_iters: int = 1
    dagger_schedule_start_iter: int = -1
    dagger_replay: dict = {"enabled": False}


@configclass
class StudentFTok10Camera30HzDAggerRunnerCfg(PerceptiveSonicStudentRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.depth_temporal_attention = False
        self.experiment_name = "student/dagger"


@configclass
class PaperBlindStudentRunnerCfg(StudentFTok10Camera30HzDAggerRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "student/dagger"
        self.run_name = "paper_baseline1_blind_student"
        self.resume = False
        self.max_iterations = 30000
        self.algorithm.token_loss_coef = 0.5


@configclass
class DiffusionStudentPolicyCfg(PerceptiveSonicStudentPolicyCfg):
    depth_temporal_attention: bool = False
    diffusion_enabled: bool = True
    diffusion_train_steps: int = 100
    diffusion_inference_steps: int = 8
    diffusion_hidden_dims: list[int] = [1536, 1024, 1024]


@configclass
class DiffusionStudentAlgorithmCfg(PerceptiveSonicStudentBCCfg):
    learning_rate: float = 1e-4
    diffusion_warmup_steps: int = 1000
    diffusion_total_steps: int = 120000
    diffusion_weight_decay: float = 0.001


@configclass
class DiffusionStudentRunnerCfg(StudentFTok10Camera30HzDAggerRunnerCfg):
    policy: DiffusionStudentPolicyCfg = DiffusionStudentPolicyCfg()
    algorithm: DiffusionStudentAlgorithmCfg = DiffusionStudentAlgorithmCfg()
    experiment_name: str = "student/dagger"


@configclass
class DiffusionFTStudentAlgorithmCfg(DiffusionStudentAlgorithmCfg):
    zero_flat_residual_target: bool = True
    flat_height_var_threshold: float = 1e-4


@configclass
class DiffusionFTStudentRunnerCfg(DiffusionStudentRunnerCfg):
    teacher_run_dir: str = "logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-11-02_19-29-29_paper_baseline1_decoderfilm_F_upperwaist001_s42_28500_scratch_env8192_motion4096_g23"
    teacher_checkpoint: str = "logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-11-02_19-29-29_paper_baseline1_decoderfilm_F_upperwaist001_s42_28500_scratch_env8192_motion4096_g23/model_28499.pt"
    algorithm: DiffusionFTStudentAlgorithmCfg = DiffusionFTStudentAlgorithmCfg()


@configclass
class MLPFTStudentAlgorithmCfg(PerceptiveSonicStudentBCCfg):
    zero_flat_residual_target: bool = True
    flat_height_var_threshold: float = 1e-4


@configclass
class MLPFTStudentRunnerCfg(DiffusionFTStudentRunnerCfg):
    policy: PerceptiveSonicStudentPolicyCfg = PerceptiveSonicStudentPolicyCfg()
    algorithm: MLPFTStudentAlgorithmCfg = MLPFTStudentAlgorithmCfg()


@configclass
class NoHRefMLPStudentPolicyCfg(PerceptiveSonicStudentPolicyCfg):
    depth_temporal_attention: bool = False
    trunk_input: str = "ctx_a_proprio"


@configclass
class NoHRefDiffusionStudentPolicyCfg(DiffusionStudentPolicyCfg):
    trunk_input: str = "ctx_a_proprio"


@configclass
class NoHRefMLPFTStudentRunnerCfg(MLPFTStudentRunnerCfg):
    policy: NoHRefMLPStudentPolicyCfg = NoHRefMLPStudentPolicyCfg()


@configclass
class NoHRefDiffusionFTStudentRunnerCfg(DiffusionFTStudentRunnerCfg):
    policy: NoHRefDiffusionStudentPolicyCfg = NoHRefDiffusionStudentPolicyCfg()


@configclass
class PaperNoSpatialTokenStudentRunnerCfg(StudentFTok10Camera30HzDAggerRunnerCfg):
    """Teacher F DAgger with action supervision only."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.token_loss_coef = 0.0
        self.run_name = "paper_baseline1_student_no_spatial_token"
        self.resume = False
        self.max_iterations = 30000
