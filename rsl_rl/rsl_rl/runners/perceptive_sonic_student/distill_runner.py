"""Student distillation runner: env extras → obs dict → BC, residual→joint.

Architectural rule: Isaac Lab only supplies grouped observations / sim extras.
This runner is the exclusive bridge that assembles network inputs and converts
``Δa`` residuals into joint targets for ``env.step``. Student modules never
read sensors from the env directly.
"""

from __future__ import annotations
import inspect
import os
import statistics
import time
from collections import deque
from typing import Any
import torch
from torch.utils.tensorboard import SummaryWriter
from rsl_rl.algorithms.perceptive_sonic_student import PerceptiveSonicStudentBC
from rsl_rl.env import VecEnv
from rsl_rl.modules.perceptive_sonic_student import (
    PerceptiveSonicStudentPolicy,
    assemble_student_obs_dict,
    resolve_student_obs_cfg,
)
from rsl_rl.modules.perceptive_sonic_student.utils import flatten_perceptive_obs
from rsl_rl.modules.perceptive_sonic_teacher import PerceptiveSonicTeacherActorCritic
from rsl_rl.modules.perceptive_sonic_teacher.utils import (
    assemble_perceptive_obs_dict,
    flatten_perceptive_obs as flatten_teacher_obs,
    resolve_perceptive_obs_cfg,
)
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from rsl_rl.runners.perceptive_sonic_teacher.on_policy_runner import _DeltaHToJointEnv


def _filter_init_kwargs(
    class_type: type, kwargs: dict, cfg_name: str, *, also_keep: set[str] | None = None
) -> dict:
    """Keep kwargs accepted by ``class_type`` / bases, plus optional extras.

    Note: bare ``**kwargs`` parameters are ignored by the signature walk, so
    Teacher/Student module knobs (``token_grid``, ``architecture``, …) must be
    listed in ``also_keep``.
    """
    accepted: set[str] = set(also_keep or ())
    for cls in class_type.__mro__:
        if cls is object or "__init__" not in cls.__dict__:
            continue
        for name, param in inspect.signature(cls.__init__).parameters.items():
            if name == "self":
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            accepted.add(name)
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    dropped = sorted(set(kwargs) - set(filtered))
    if dropped:
        print(f"[INFO] Dropped unused {cfg_name} kwargs: {dropped}")
    return filtered


_STUDENT_MODULE_KEYS = {
    "diffusion_enabled", "diffusion_train_steps", "diffusion_inference_steps", "diffusion_hidden_dims",
    "flow_enabled",
    "flow_hidden_dims",
    "flow_time_dim",
    "flow_steps",
    "flow_residual_clip",
    "perceptive_dim",
    "adaptor_hidden_dims",
    "adaptor_embed_dim",
    "query_fusion_mode",
    "query_hidden_dims",
    "cross_attn_query",
    "trunk_input",
    "token_grid",
    "cnn_strides",
    "attn_heads",
    "delta_a_joint_group",
    "delta_a_active_joint_names",
    "depth_in_channels",
    "depth_use_full_sequence",
    "depth_temporal_attention",
    "depth_temporal_attn_heads",
    "depth_temporal_ffn_dim",
    "sonic_module_cfg",
    "perceptive_obs_cfg",
    "perceptive_obs_groups",
    "freeze_sonic",
    "residual_scale",
    "num_joint_actions",
}
_TEACHER_MODULE_KEYS = {
    "a_sonic_history_length",
    "perceptive_dim",
    "adaptor_hidden_dims",
    "adaptor_embed_dim",
    "query_fusion_mode",
    "query_hidden_dims",
    "encoder_hidden_dims",
    "token_grid",
    "cnn_strides",
    "attn_heads",
    "intent_use_terrain_tokens",
    "cross_attn_query",
    "trunk_input",
    "delta_a_joint_group",
    "delta_a_active_joint_names",
    "architecture",
    "residual_mode",
    "residual_scale",
    "freeze_sonic",
    "train_action_std",
    "max_noise_std",
    "min_noise_std",
    "init_noise_std",
    "noise_std_type",
    "activation",
    "critic_hidden_dims",
    "sonic_module_cfg",
    "perceptive_obs_cfg",
    "num_joint_actions",
}


class PerceptiveSonicStudentDistillRunner:
    """Online Teacher→Student BC on a live Isaac Lab env (V0)."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = dict(train_cfg)
        self.device = device
        self.env = env
        self.log_dir = log_dir
        self.writer: SummaryWriter | None = None
        self.current_learning_iteration = 0
        self.git_status_repos: list[str] = []
        self._configure_multi_gpu()
        self.disable_logs = bool(self.is_distributed and self.gpu_global_rank != 0)
        policy_cfg = dict(self.cfg["policy"])
        alg_cfg = dict(self.cfg["algorithm"])
        self._collection_mode = str(self.cfg.get("collection_mode", "teacher")).strip().lower()
        if self._collection_mode in ("dagger", "mix", "mixture"):
            self._collection_mode = "student"
        self._num_steps_per_env = int(self.cfg.get("num_steps_per_env", 24))
        self._save_interval = int(self.cfg.get("save_interval", 100))
        self._motion_resample_interval = int(self.cfg.get("motion_resample_interval", 0))
        enforce = bool(self.cfg.get("enforce_teacher_rollout", True))
        ratio = float(self.cfg.get("ratio_teacher_rollout", 0.0))
        if self._collection_mode != "student" or not enforce:
            ratio = 0.0
        self._ratio_teacher_rollout = max(0.0, min(1.0, ratio))
        self._ctrl_is_teacher = None
        from unitree_rl_lab.tasks.perceptive_sonic.agents.sonic_ckpt_presets import (
            apply_sonic_ckpt_preset_to_policy_cfg,
        )

        sonic_version = apply_sonic_ckpt_preset_to_policy_cfg(policy_cfg)
        sonic_checkpoint = policy_cfg.pop("sonic_checkpoint", None)
        policy_cfg.pop("sonic_ckpt_version", None)
        print(f"[INFO] SONIC ckpt version={sonic_version} path={sonic_checkpoint}")
        self._sonic_ckpt_version = sonic_version
        teacher_run_dir = self.cfg.get("teacher_run_dir") or policy_cfg.pop("teacher_run_dir", None)
        teacher_checkpoint_cfg = (
            self.cfg.get("teacher_checkpoint")
            or policy_cfg.pop("teacher_checkpoint", None)
            or alg_cfg.pop("teacher_checkpoint", None)
        )
        from unitree_rl_lab.tasks.perceptive_sonic.agents.teacher_checkpoint import (
            DEFAULT_TEACHER_RUN_DIR,
            load_teacher_policy_cfg_from_run,
            resolve_teacher_checkpoint,
        )

        teacher_run_dir = os.path.expanduser(teacher_run_dir or DEFAULT_TEACHER_RUN_DIR)
        teacher_checkpoint = resolve_teacher_checkpoint(teacher_checkpoint_cfg, teacher_run_dir)
        self._teacher_run_dir = teacher_run_dir
        self._teacher_checkpoint = teacher_checkpoint
        self._teacher_policy_cfg = dict(self.cfg.get("teacher_policy") or {})
        if not self._teacher_policy_cfg:
            self._teacher_policy_cfg = load_teacher_policy_cfg_from_run(teacher_run_dir)
            print(
                f"[INFO] Loaded Teacher policy cfg from {os.path.join(teacher_run_dir, 'params', 'agent.yaml')}"
            )
        print(f"[INFO] Frozen Teacher checkpoint: {teacher_checkpoint}")
        obs, extras = self._get_observations(env)
        extras.setdefault("observations", {})
        extras["observations"].setdefault("policy", obs)
        student_obs_groups = dict(policy_cfg.get("perceptive_obs_groups") or {})
        self._student_obs_cfg = resolve_student_obs_cfg(policy_cfg, extras)
        policy_cfg["perceptive_obs_cfg"] = dict(self._student_obs_cfg)
        policy_cfg.setdefault("residual_scale", float(self._student_obs_cfg.residual_scale))
        for key in (
            "perceptive_obs_groups",
            "motion_ref_names",
            "motion_ref_dims",
            "sequence_center_index",
            "proprio_term_dims",
            "intent_use_motion_ref",
            "depth_shape",
            "teacher_checkpoint",
            "teacher_run_dir",
            "class_name",
            "init_noise_std",
            "noise_std_type",
            "actor_hidden_dims",
            "critic_hidden_dims",
            "activation",
            "residual_mode",
            "architecture",
            "train_action_std",
            "max_noise_std",
            "min_noise_std",
            "state_dependent_std",
            "actor_obs_normalization",
            "critic_obs_normalization",
            "resume_std_reset",
            "resume_std_reset_threshold",
            "resume_noise_std",
        ):
            policy_cfg.pop(key, None)
        self._joint_action_dim = int(env.num_actions)
        policy_cfg["num_joint_actions"] = self._joint_action_dim
        policy_cfg["perceptive_obs_groups"] = student_obs_groups
        student_kwargs = _filter_init_kwargs(
            PerceptiveSonicStudentPolicy,
            policy_cfg,
            "StudentPolicy",
            also_keep=_STUDENT_MODULE_KEYS | set(),
        )
        student = PerceptiveSonicStudentPolicy(
            num_actor_obs=int(obs.shape[-1]),
            num_actions=None,
            **{k: v for k, v in student_kwargs.items() if k != "num_actions"},
        )
        requested_temporal = bool(policy_cfg.get("depth_temporal_attention", False))
        actual_temporal = bool(student.student_module.depth_temporal_attention)
        if actual_temporal != requested_temporal:
            raise RuntimeError("Student temporal-depth configuration was not forwarded correctly.")
        print(
            f"[INFO] Student depth encoder={type(student.student_module.depth_encoder).__name__}; temporal_attention={actual_temporal}",
            flush=True,
        )
        if int(student.num_actions) != int(student.student_module.policy_action_dim):
            raise RuntimeError("Student action dim mismatch after construction.")
        self._policy_action_dim = int(student.num_actions)
        self.student = student.to(self.device)
        self._student_obs_groups = student_obs_groups
        teacher_policy_cfg = self._build_teacher_policy_cfg(extras)
        teacher_num_actions = int(teacher_policy_cfg.pop("num_actions", 29))
        teacher_policy_cfg["enable_foothold_critic"] = False
        teacher_policy_cfg["enable_safety_critic"] = False
        critic_obs = extras["observations"].get("critic")
        if critic_obs is None:
            num_critic_obs = 1
        else:
            num_critic_obs = int(critic_obs.shape[-1])
        teacher = PerceptiveSonicTeacherActorCritic(
            num_actor_obs=int(obs.shape[-1]),
            num_critic_obs=num_critic_obs,
            num_actions=teacher_num_actions,
            **teacher_policy_cfg,
        ).to(self.device)
        self.teacher = teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        if sonic_checkpoint:
            self._load_frozen_sonic_student(sonic_checkpoint)
        self._load_teacher_checkpoint(teacher_checkpoint)
        self._drop_teacher_critics()
        self._sync_student_sonic_from_teacher()
        self.student.loaded_teacher = True
        alg_keep = {
            "diffusion_warmup_steps", "diffusion_total_steps", "diffusion_weight_decay",
            "zero_flat_residual_target", "flat_height_var_threshold",
            "learning_rate",
            "num_learning_epochs",
            "num_mini_batches",
            "loss_type",
            "huber_delta",
            "max_grad_norm",
            "token_loss_coef",
            "token_loss_type",
            "ctx_loss_coef",
            "ctx_loss_type",
            "ctx_target_field",
            "query_loss_coef",
            "query_loss_type",
        }
        alg_kwargs = {k: alg_cfg[k] for k in alg_keep if k in alg_cfg}
        self.alg = PerceptiveSonicStudentBC(
            self.student,
            self.teacher,
            device=self.device,
            multi_gpu_cfg=self.multi_gpu_cfg,
            **alg_kwargs,
        )
        self._real_env = env
        self.env = _DeltaHToJointEnv(env, self._residual_to_joints)
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.student_rollout_filter import (
            OnlineStudentRolloutFilter,
            OnlineStudentRolloutFilterCfg,
        )

        filter_raw = dict(self.cfg.get("rollout_filter") or {})
        filter_fields = set(OnlineStudentRolloutFilterCfg.__dataclass_fields__)
        filter_cfg = OnlineStudentRolloutFilterCfg(
            **{k: v for k, v in filter_raw.items() if k in filter_fields}
        )
        isaac = self._isaac_env()
        step_dt = float(getattr(isaac, "step_dt", 0.02) or 0.02)
        if float(filter_cfg.hard_lookback_s) > 0.0:
            print(
                f"[INFO] Ignoring rollout_filter.hard_lookback_s={filter_cfg.hard_lookback_s} (StudentBC V1 has no ring purge)"
            )
        self.alg.init_storage(
            env.num_envs, self._num_steps_per_env, self._policy_action_dim, lookback_steps=0
        )
        self._rollout_filter = OnlineStudentRolloutFilter(
            int(env.num_envs), dt=step_dt, device=self.device, cfg=filter_cfg
        )
        try:
            cmd = isaac.command_manager.get_term("motion")
            self._rollout_filter.seed_from_command(cmd)
        except Exception as exc:
            print(f"[WARN] Rollout filter seed deferred: {exc}")
        print(
            f"[INFO] Student distill: Δa dim={self._policy_action_dim}, joint dim={self._joint_action_dim}, collection_mode={self._collection_mode}, depth_shape={tuple(self._student_obs_cfg.height_map_shape)}, depth_T={int(self._student_obs_cfg.height_map_sequence_length)}, lr={self.alg.learning_rate:g}"
        )
        if self._collection_mode == "student":
            print(
                f"[INFO] VIRAL-style DAgger: scratch Student + same-state Teacher μ; ratio_teacher_rollout={self._ratio_teacher_rollout:.2f} (random per collection chunk, sticky within chunk); Teacher/Student each use own residual→joint (matched a_SONIC); BC on all envs; no lookback/replay"
            )
        else:
            print("[INFO] Teacher-rollout BC bootstrap: env steps Teacher μ")
        if filter_cfg.enabled:
            print(
                f"[INFO] Per-step filter: drop_hard={filter_cfg.drop_hard_terminate}, drop_stall={filter_cfg.drop_stall_tail}, drop_lag={filter_cfg.drop_lag_tail}, drop_lat={filter_cfg.drop_lat_tail}; moderate_dev≥({filter_cfg.moderate_lag_m}m,{filter_cfg.moderate_lat_m}m) → Teacher-quality monitor"
            )
        if self._motion_resample_interval > 0:
            print(
                f"[INFO] Motion batch resample every {self._motion_resample_interval} learning iterations (full catalog → GPU subset)."
            )
        self.tot_timesteps = 0
        self.tot_time = 0.0

    @staticmethod
    def _get_observations(env: VecEnv):
        """Match Teacher/OnPolicyRunner: TensorDict groups → policy + extras['observations']."""
        observations = env.get_observations()
        if isinstance(observations, tuple):
            return OnPolicyRunner._split_observation_groups(*observations)
        return OnPolicyRunner._split_observation_groups(observations)

    def _isaac_env(self):
        env = self._real_env
        for _ in range(8):
            if hasattr(env, "unwrapped") and env.unwrapped is not env:
                env = env.unwrapped
            elif hasattr(env, "_env"):
                env = env._env
            else:
                break
        return env

    @staticmethod
    def _materialize_inference_attrs(obj: Any) -> None:
        if obj is None or not hasattr(obj, "__dict__"):
            return
        for name, val in list(vars(obj).items()):
            if torch.is_tensor(val) and val.is_inference():
                setattr(obj, name, val.clone())

    def _materialize_env_for_reset(self, env: Any) -> None:
        self._materialize_inference_attrs(env)
        scene = getattr(env, "scene", None)
        if scene is None:
            return
        articulations = getattr(scene, "articulations", None) or {}
        for asset in articulations.values():
            self._materialize_inference_attrs(asset)
            self._materialize_inference_attrs(getattr(asset, "data", None))
            self._materialize_inference_attrs(getattr(asset, "_data", None))
        sensors = getattr(scene, "sensors", None) or {}
        for sensor in sensors.values():
            self._materialize_inference_attrs(sensor)
            self._materialize_inference_attrs(getattr(sensor, "data", None))
            self._materialize_inference_attrs(getattr(sensor, "_data", None))

    def _resample_motion_batch(self) -> bool:
        """Reload a new GPU motion subset (same path as Teacher runner)."""
        base = self._isaac_env()
        if not hasattr(base, "command_manager"):
            return False
        try:
            cmd = base.command_manager.get_term("motion")
        except Exception:
            return False
        motion_lib = getattr(cmd, "motion_lib", None)
        if motion_lib is None:
            return False
        max_n = int(getattr(cmd, "max_num_load_motions", min(base.num_envs, 1024)))
        family_reload = getattr(cmd, "resample_family_weighted_motion_batch", None)
        reloaded = (
            family_reload(max_num_seqs=max_n)
            if callable(family_reload)
            else motion_lib.load_motions_for_training(max_num_seqs=max_n)
        )
        if not reloaded:
            return False
        sampler = getattr(cmd, "motion_family_sampler", None)
        if sampler is not None and self.writer is not None:
            step = int(self.current_learning_iteration)
            for family, count in sampler.last_histogram.items():
                self.writer.add_scalar(f"MotionFamilyBatch/{family}", count / max_n, step)
        n_loaded = int(getattr(motion_lib, "_num_motions", 0))
        if n_loaded <= 0:
            return False
        device = cmd.motion_ids.device
        num_envs = int(cmd.motion_ids.shape[0])
        cmd.motion_ids = torch.randint(0, n_loaded, (num_envs,), device=device, dtype=torch.long)
        cmd.time_steps.zero_()
        cmd.motion_start_time_steps.zero_()
        cmd.motion_num_steps = motion_lib.get_motion_num_steps(cmd.motion_ids)
        for term in base.command_manager._terms.values():
            self._materialize_inference_attrs(term)
            metrics = getattr(term, "metrics", None)
            if isinstance(metrics, dict):
                for key, val in list(metrics.items()):
                    if torch.is_tensor(val):
                        metrics[key] = val.clone()
        self._materialize_env_for_reset(base)
        suppress_failure = getattr(cmd, "suppress_adaptive_failure_attribution_once", None)
        if callable(suppress_failure):
            suppress_failure()
        with torch.no_grad():
            self._real_env.reset()
        clear_hp = getattr(cmd, "clear_hard_pair_buffer_on_motion_reload", None)
        if callable(clear_hp):
            clear_hp()
        n_unique = int(getattr(motion_lib, "_num_unique_motions", -1))
        n_loaded = int(getattr(motion_lib, "_num_motions", -1))
        print(
            f"[INFO] Resampled motion batch: loaded={n_loaded} / catalog={n_unique} (max_num_load_motions={max_n})"
        )
        return True

    def _build_teacher_policy_cfg(self, extras: dict) -> dict:
        """Resolve Teacher (height) obs cfg from the Teacher run's policy knobs."""
        tcfg = dict(self._teacher_policy_cfg)
        stud = self.cfg["policy"]
        tcfg.setdefault("motion_ref_names", stud.get("motion_ref_names"))
        tcfg.setdefault("motion_ref_dims", stud.get("motion_ref_dims"))
        tcfg.setdefault("sonic_module_cfg", stud.get("sonic_module_cfg"))
        tcfg.setdefault(
            "perceptive_obs_groups",
            {
                "actor_obs": "policy",
                "height_map": "teacher_perception",
                "proprio_seq": "proprio_seq",
                "motion_ref": "motion_ref",
            },
        )
        tcfg.setdefault("residual_mode", "delta_a")
        tcfg.setdefault("architecture", "intent")
        tcfg.setdefault("freeze_sonic", True)
        if "motion_ref_dims" in tcfg and isinstance(tcfg["motion_ref_dims"], dict):
            tcfg["motion_ref_dims"] = {
                k: list(v) if isinstance(v, (list, tuple)) else v
                for k, v in tcfg["motion_ref_dims"].items()
            }
        obs_cfg = resolve_perceptive_obs_cfg(tcfg, extras)
        tcfg["perceptive_obs_cfg"] = dict(obs_cfg)
        tcfg["num_joint_actions"] = self._joint_action_dim
        tcfg["num_actions"] = int(
            getattr(self, "_policy_action_dim", None) or tcfg.get("num_joint_actions", 29)
        )
        if str(tcfg.get("residual_mode", "delta_a")).lower() == "delta_a":
            tcfg["num_actions"] = 29
        for key in (
            "class_name",
            "sonic_checkpoint",
            "teacher_checkpoint",
            "perceptive_obs_groups",
            "motion_ref_names",
            "motion_ref_dims",
            "sequence_center_index",
            "proprio_term_dims",
            "intent_use_motion_ref",
            "state_dependent_std",
            "actor_obs_normalization",
            "critic_obs_normalization",
            "resume_std_reset",
            "resume_std_reset_threshold",
            "resume_noise_std",
        ):
            tcfg.pop(key, None)
        return _filter_init_kwargs(
            PerceptiveSonicTeacherActorCritic,
            tcfg,
            "TeacherActorCritic",
            also_keep=_TEACHER_MODULE_KEYS,
        )

    def _load_frozen_sonic_student(self, path: str) -> None:
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SONIC checkpoint not found: {path}")
        print(f"[INFO] Loading frozen SONIC into Student from {path}")
        os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
        try:
            import sys
            import trl.trainer.utils
            from trl.experimental.ppo.ppo_trainer import OnlineTrainerState, exact_div

            trl.trainer.utils.OnlineTrainerState = OnlineTrainerState
            trl.trainer.utils.exact_div = exact_div
            sys.modules["trl.trainer.utils"].OnlineTrainerState = OnlineTrainerState
            sys.modules["trl.trainer.utils"].exact_div = exact_div
        except ImportError:
            pass
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "policy_state_dict" in ckpt:
            ckpt = ckpt["policy_state_dict"]
        self.student.load_state_dict(ckpt, strict=False)

    def _load_teacher_checkpoint(self, path: str) -> None:
        path = os.path.expanduser(path)
        print(f"[INFO] Loading frozen Teacher policy from {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        if isinstance(state, dict):
            state = {
                k: v
                for k, v in state.items()
                if not (
                    str(k).startswith("critic.")
                    or str(k).startswith("foothold_critic.")
                    or str(k).startswith("safety_critic.")
                )
            }
        ok = self.teacher.load_state_dict(state, strict=False)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        print(f"[INFO] Teacher load_state_dict done (strict=False); returned={ok}")

    def _drop_teacher_critics(self) -> None:
        """Free frozen Teacher value heads — DAgger never calls ``evaluate``."""
        dropped: list[str] = []
        for name in ("critic", "foothold_critic", "safety_critic"):
            mod = getattr(self.teacher, name, None)
            if mod is None:
                continue
            setattr(self.teacher, name, None)
            dropped.append(name)
            del mod
        if dropped:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[INFO] Dropped unused Teacher critics for DAgger: {dropped}", flush=True)

    def _sync_student_sonic_from_teacher(self) -> None:
        """Copy Teacher SONIC weights → Student so a_SONIC baselines match."""
        teacher_module = self.teacher.actor_module
        t_sonic = (teacher_module.reference_sonic
                   if teacher_module.residual_mode == "absolute_a" else teacher_module.sonic)
        if t_sonic is None:
            raise ValueError("Absolute-action Teacher requires an immutable reference SONIC")
        s_sonic = self.student.student_module.sonic
        missing, unexpected = s_sonic.load_state_dict(t_sonic.state_dict(), strict=False)
        for p in s_sonic.parameters():
            p.requires_grad_(False)
        s_scale = float(getattr(self.student.student_module, "residual_scale", 1.0))
        t_scale = float(getattr(self.teacher.actor_module, "residual_scale", 1.0))
        print(
            f"[INFO] Synced Student SONIC ← Teacher SONIC (missing={len(missing)}, unexpected={len(unexpected)}); residual_scale Student={s_scale} Teacher={t_scale}"
        )
        if abs(s_scale - t_scale) > 1e-08:
            raise ValueError(f"residual_scale mismatch: Student={s_scale} vs Teacher={t_scale}")

    def _assemble_student(self, obs, extras) -> tuple[torch.Tensor, dict]:
        extras = extras or {}
        extras.setdefault("observations", {})
        extras["observations"].setdefault("policy", obs)
        obs_dict = assemble_student_obs_dict(
            obs, extras, self._student_obs_cfg, obs_groups=self._student_obs_groups
        )
        flat = flatten_perceptive_obs(obs_dict, self._student_obs_cfg)
        return (flat.to(self.device), extras)

    def _prepare_rollout_obs(self, obs, infos) -> torch.Tensor:
        """Assemble depth Student flats (same bridge as training loop)."""
        flat, _ = self._assemble_student(obs, infos)
        return flat

    def _assemble_teacher(self, obs, extras) -> tuple[torch.Tensor, dict]:
        extras = extras or {}
        extras.setdefault("observations", {})
        extras["observations"].setdefault("policy", obs)
        t_obs_cfg = self.teacher.perceptive_obs_cfg
        obs_dict = assemble_perceptive_obs_dict(obs, extras, t_obs_cfg)
        flat = flatten_teacher_obs(obs_dict, t_obs_cfg)
        return (flat.to(self.device), extras)

    def _residual_to_joints(self, residual: torch.Tensor) -> torch.Tensor:
        """Bootstrap / wrapper helper; DAgger stepping uses ``alg.get_joint_actions``."""
        if self._collection_mode == "teacher":
            return self.teacher.residual_to_joint_actions(residual)
        return self.student.residual_to_joint_actions(residual)

    def _step_rollout(self, residual: torch.Tensor, mode: str):
        """Step sim with controller-matched residual→joint (Teacher or Student)."""
        del residual
        if mode == "teacher":
            joints = self.alg.get_joint_actions()
            return self._real_env.step(joints.to(self._real_env.device))
        joints = self.alg.get_joint_actions()
        return self._real_env.step(joints.to(self._real_env.device))

    @staticmethod
    def _sample_teacher_controller_mask(num_envs: int, ratio: float, device) -> torch.Tensor:
        """Random Teacher-act env set for one collection chunk (sticky within chunk)."""
        ratio = float(max(0.0, min(1.0, ratio)))
        n_teacher = int(round(num_envs * ratio))
        mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if n_teacher <= 0:
            return mask
        if n_teacher >= num_envs:
            return torch.ones(num_envs, dtype=torch.bool, device=device)
        idx = torch.randperm(num_envs, device=device)[:n_teacher]
        mask[idx] = True
        return mask

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        if self.log_dir is not None and self.writer is None and (not self.disable_logs):
            os.makedirs(self.log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if self.is_distributed:
            print(f"Synchronizing Student parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
        obs, extras = self._get_observations(self._real_env)
        obs = obs.to(self.device)
        student_flat, extras = self._assemble_student(obs, extras)
        teacher_flat, extras = self._assemble_teacher(obs, extras)
        if init_at_random_ep_len and hasattr(self._real_env, "episode_length_buf"):
            high = int(getattr(self._real_env, "max_episode_length", 1))
            if high > 1:
                self._real_env.episode_length_buf = torch.randint_like(
                    self._real_env.episode_length_buf, high=high
                )
        ep_infos: list = []
        rewbuffer: deque = deque(maxlen=100)
        lenbuffer: deque = deque(maxlen=100)
        lenbuffer_teacher_act: deque = deque(maxlen=200)
        lenbuffer_student_act: deque = deque(maxlen=200)
        cur_reward_sum = torch.zeros(self._real_env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(
            self._real_env.num_envs, dtype=torch.float, device=self.device
        )
        start_iter = int(self.current_learning_iteration)
        tot_iter = start_iter + int(num_learning_iterations)
        interval = int(self._motion_resample_interval)
        mode = self._collection_mode
        teacher_ratio = float(self._ratio_teacher_rollout) if mode == "student" else 0.0
        for it in range(start_iter, tot_iter):
            if interval > 0 and it > start_iter and ((it - start_iter) % interval == 0):
                if self._resample_motion_batch():
                    obs, extras = self._get_observations(self._real_env)
                    obs = obs.to(self.device)
                    student_flat, extras = self._assemble_student(obs, extras)
                    teacher_flat, extras = self._assemble_teacher(obs, extras)
                    cur_reward_sum.zero_()
                    cur_episode_length.zero_()
                    self._rollout_filter.reset()
                    try:
                        cmd = self._isaac_env().command_manager.get_term("motion")
                        self._rollout_filter.seed_from_command(cmd)
                    except Exception as exc:
                        print(f"[WARN] Rollout filter reseed after motion resample failed: {exc}")
            start = time.time()
            teacher_ctrl = None
            if mode == "student" and teacher_ratio > 0.0:
                teacher_ctrl = self._sample_teacher_controller_mask(
                    int(self._real_env.num_envs), teacher_ratio, self.device
                )
            with torch.no_grad():
                for _ in range(self._num_steps_per_env):
                    residual = self.alg.act(
                        student_flat,
                        teacher_flat,
                        collection_mode=mode,
                        controller_is_teacher=teacher_ctrl,
                    )
                    obs, rewards, dones, infos = self._step_rollout(residual, mode)
                    obs, infos = OnPolicyRunner._split_observation_groups(obs, infos)
                    obs = obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    keep_mask, _, filter_feats = self._rollout_filter.compute_keep_mask(
                        self._real_env, dones, infos
                    )
                    sample_meta = {"moderate_dev": filter_feats.get("moderate_dev")}
                    self.alg.process_env_step(
                        rewards, dones, infos, keep_mask=keep_mask, sample_meta=sample_meta
                    )
                    student_flat, extras = self._assemble_student(obs, infos)
                    teacher_flat, _ = self._assemble_teacher(obs, infos)
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        cur_reward_sum += rewards.view(-1)
                        cur_episode_length += 1
                        new_ids = (dones.view(-1) > 0).nonzero(as_tuple=False)
                        if new_ids.numel() > 0:
                            finished_len = cur_episode_length[new_ids][:, 0].detach()
                            rewbuffer.extend(cur_reward_sum[new_ids][:, 0].detach().cpu().tolist())
                            lenbuffer.extend(finished_len.cpu().tolist())
                            if teacher_ctrl is not None:
                                died_teacher = teacher_ctrl[new_ids[:, 0]]
                                if bool(died_teacher.any()):
                                    lenbuffer_teacher_act.extend(
                                        finished_len[died_teacher].cpu().tolist()
                                    )
                                if bool((~died_teacher).any()):
                                    lenbuffer_student_act.extend(
                                        finished_len[~died_teacher].cpu().tolist()
                                    )
                            cur_reward_sum[new_ids] = 0
                            cur_episode_length[new_ids] = 0
            collection_time = time.time() - start
            start = time.time()
            loss_dict = self.alg.update()
            loss_dict.update(self._rollout_filter.pop_iter_stats())
            if mode == "student":
                loss_dict["ratio_teacher_rollout"] = teacher_ratio
                if len(lenbuffer_teacher_act) > 0:
                    loss_dict["ep_len_teacher_act"] = statistics.mean(lenbuffer_teacher_act)
                if len(lenbuffer_student_act) > 0:
                    loss_dict["ep_len_student_act"] = statistics.mean(lenbuffer_student_act)
            learn_time = time.time() - start
            self.current_learning_iteration = it
            self._log(
                it=it,
                tot_iter=tot_iter,
                start_iter=start_iter,
                collection_time=collection_time,
                learn_time=learn_time,
                loss_dict=loss_dict,
                rewbuffer=rewbuffer,
                lenbuffer=lenbuffer,
                ep_infos=ep_infos,
            )
            ep_infos.clear()
            if (
                it > start_iter
                and self._save_interval > 0
                and (it % self._save_interval == 0)
                and (not self.disable_logs)
            ):
                if self.log_dir is not None:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
        if self.log_dir is not None and (not self.disable_logs):
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _configure_multi_gpu(self) -> None:
        """Match ``OnPolicyRunner`` dist2 contract for Student DAgger."""
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,
            "local_rank": self.gpu_local_rank,
            "world_size": self.gpu_world_size,
        }
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size
            )
        torch.cuda.set_device(self.gpu_local_rank)

    def _log(
        self,
        *,
        it,
        tot_iter,
        start_iter,
        collection_time,
        learn_time,
        loss_dict,
        rewbuffer,
        lenbuffer,
        ep_infos,
    ):
        """Teacher/RSL-RL style block progress dump (+ TensorBoard when available)."""
        width, pad = (80, 35)
        collection_size = self._num_steps_per_env * self._real_env.num_envs
        self.tot_timesteps += collection_size
        iteration_time = collection_time + learn_time
        self.tot_time += iteration_time
        fps = int(collection_size / max(iteration_time, 1e-06))
        if self.disable_logs:
            return
        ep_string = ""
        if ep_infos:
            keys = {k for ep in ep_infos for k in ep}
            for key in sorted(keys):
                vals = []
                for ep in ep_infos:
                    if key not in ep:
                        continue
                    v = ep[key]
                    if torch.is_tensor(v):
                        vals.append(float(v.detach().float().mean().item()))
                    else:
                        vals.append(float(v))
                if not vals:
                    continue
                mean = sum(vals) / len(vals)
                if self.writer is not None:
                    tb_key = key if "/" in key else f"Episode/{key}"
                    self.writer.add_scalar(tb_key, mean, it)
                label = key if "/" in key else f"Mean episode {key}"
                ep_string += f"{label + ':':>{pad}} {mean:.4f}\n"
        if self.writer is not None:
            for key, value in loss_dict.items():
                if key in (
                    "valid_transitions",
                    "collected_transitions",
                    "valid_rollout_frac",
                    "hard_terminate_frac",
                    "timeout_frac",
                    "hard_lookback_dropped",
                    "hard_lookback_drop_frac",
                    "filter_drop_stall_frac",
                    "filter_drop_lag_frac",
                    "filter_drop_lat_frac",
                    "filter_moderate_dev_frac",
                    "teacher_near_fall_count",
                    "teacher_near_fall_mu_abs",
                    "teacher_near_fall_e_st",
                    "teacher_hard_term_count",
                    "teacher_hard_term_mu_abs",
                    "teacher_hard_term_e_st",
                    "teacher_act_frac",
                    "ratio_teacher_rollout",
                    "ep_len_teacher_act",
                    "ep_len_student_act",
                ):
                    self.writer.add_scalar(f"Rollout/{key}", value, it)
                else:
                    self.writer.add_scalar(f"Loss/{key}", value, it)
            learning_rate = (self.alg.optimizer.param_groups[0]["lr"] if self.alg.diffusion_enabled
                             else self.alg.learning_rate)
            self.writer.add_scalar("Loss/learning_rate", learning_rate, it)
            self.writer.add_scalar("Perf/total_fps", fps, it)
            self.writer.add_scalar("Perf/collection_time", collection_time, it)
            self.writer.add_scalar("Perf/learning_time", learn_time, it)
            if len(rewbuffer) > 0:
                self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), it)
                self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), it)
            if "ep_len_teacher_act" in loss_dict:
                self.writer.add_scalar(
                    "Train/mean_episode_length_teacher_act", loss_dict["ep_len_teacher_act"], it
                )
            if "ep_len_student_act" in loss_dict:
                self.writer.add_scalar(
                    "Train/mean_episode_length_student_act", loss_dict["ep_len_student_act"], it
                )
        title_mode = "DAgger" if self._collection_mode == "student" else "BC"
        title = f" \x1b[1m Student {title_mode} iteration {it}/{tot_iter - 1} \x1b[0m "
        log_string = f"{'#' * width}\n{title.center(width, ' ')}\n\n"
        log_string += f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collection_time:.3f}s, learning {learn_time:.3f}s)\n"
        log_string += f"{'Collection mode:':>{pad}} {self._collection_mode}\n"
        if self._collection_mode == "student":
            log_string += f"{'ratio_teacher_rollout:':>{pad}} {self._ratio_teacher_rollout:.2f}\n"
            if "teacher_act_frac" in loss_dict:
                log_string += f"{'teacher_act_frac:':>{pad}} {100.0 * float(loss_dict['teacher_act_frac']):.2f}%\n"
            if "ep_len_teacher_act" in loss_dict:
                log_string += f"{'Mean ep_len (Teacher-act):':>{pad}} {float(loss_dict['ep_len_teacher_act']):.2f}\n"
            if "ep_len_student_act" in loss_dict:
                log_string += f"{'Mean ep_len (Student-act):':>{pad}} {float(loss_dict['ep_len_student_act']):.2f}\n"
        if self._motion_resample_interval > 0:
            since = (it - start_iter) % self._motion_resample_interval
            until = 0 if it > start_iter and since == 0 else self._motion_resample_interval - since
            log_string += f"{'Motion resample interval:':>{pad}} {self._motion_resample_interval} (next in {until} it)\n"
        for key, value in loss_dict.items():
            if key in (
                "valid_rollout_frac",
                "hard_terminate_frac",
                "timeout_frac",
                "hard_lookback_drop_frac",
                "filter_drop_stall_frac",
                "filter_drop_lag_frac",
                "filter_drop_lat_frac",
                "filter_moderate_dev_frac",
            ):
                log_string += f"{f'{key}:':>{pad}} {100.0 * float(value):.2f}%\n"
            elif key in (
                "valid_transitions",
                "collected_transitions",
                "hard_lookback_dropped",
                "teacher_near_fall_count",
                "teacher_hard_term_count",
            ):
                log_string += f"{f'{key}:':>{pad}} {int(value)}\n"
            elif key in (
                "teacher_near_fall_mu_abs",
                "teacher_near_fall_e_st",
                "teacher_hard_term_mu_abs",
                "teacher_hard_term_e_st",
            ):
                log_string += f"{f'{key}:':>{pad}} {float(value):.5f}\n"
            else:
                log_string += f"{f'Mean {key}:':>{pad}} {float(value):.5f}\n"
        learning_rate = (self.alg.optimizer.param_groups[0]["lr"] if self.alg.diffusion_enabled
                         else self.alg.learning_rate)
        log_string += f"{'Learning rate:':>{pad}} {float(learning_rate):.2e}\n"
        if len(rewbuffer) > 0:
            log_string += f"{'Mean reward:':>{pad}} {statistics.mean(rewbuffer):.2f}\n"
            log_string += f"{'Mean episode length:':>{pad}} {statistics.mean(lenbuffer):.2f}\n"
        log_string += ep_string
        done_iters = it - start_iter + 1
        remaining_iters = max(tot_iter - 1 - it, 0)
        eta_s = self.tot_time / max(done_iters, 1) * remaining_iters
        log_string += f"{'-' * width}\n{'Total timesteps:':>{pad}} {self.tot_timesteps}\n{'Iteration time:':>{pad}} {iteration_time:.2f}s\n{'Time elapsed:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(self.tot_time))}\n{'ETA:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(eta_s))}\n"
        print(log_string, flush=True)

    def save(self, path: str, infos=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        motion_state = self._motion_adaptive_sampling_state()
        torch.save(
            {
                "model_state_dict": self.alg.inference_state_dict(),
                "training_model_state_dict": self.student.state_dict() if self.alg.diffusion_enabled else None,
                "diffusion_training_state": self.alg.diffusion_training_state(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "query_align_proj_state_dict": self.alg.query_align_state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
                "teacher_checkpoint": self._teacher_checkpoint,
                "teacher_run_dir": self._teacher_run_dir,
                "collection_mode": self._collection_mode,
                "motion_adaptive_sampling_state": motion_state,
            },
            path,
        )
        print(f"[INFO] Saved Student checkpoint: {path}")

    def load(self, path: str, load_optimizer: bool = True):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if self.alg.diffusion_enabled and load_optimizer:
            if ckpt.get("training_model_state_dict") is None or "optimizer_state_dict" not in ckpt:
                raise ValueError("Diffusion resume requires live weights and optimizer state")
        self.student.load_state_dict(
            (ckpt.get("training_model_state_dict") or ckpt["model_state_dict"])
            if load_optimizer else ckpt["model_state_dict"], strict=False
        )
        if load_optimizer:
            self.alg.load_diffusion_training_state(ckpt.get("diffusion_training_state"))
        self.alg.load_query_align_state_dict(ckpt.get("query_align_proj_state_dict"))
        if load_optimizer and "optimizer_state_dict" in ckpt:
            try:
                self.alg.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as exc:
                if self.alg.diffusion_enabled:
                    raise RuntimeError("Diffusion optimizer resume failed") from exc
                print(f"[WARN] Optimizer load failed ({exc}); continuing without optimizer state.")
        self.current_learning_iteration = int(ckpt.get("iter", 0))
        self._restore_motion_adaptive_sampling_state(ckpt.get("motion_adaptive_sampling_state"))
        return ckpt.get("infos")

    def _motion_adaptive_sampling_state(self):
        base = self._isaac_env()
        if not hasattr(base, "command_manager"):
            return None
        try:
            cmd = base.command_manager.get_term("motion")
        except Exception:
            return None
        motion_lib = getattr(cmd, "motion_lib", None)
        get_state = getattr(motion_lib, "get_state_dict", None)
        if not callable(get_state):
            return None
        state = get_state()
        return {
            key: value.detach().cpu().clone() if torch.is_tensor(value) else value
            for key, value in state.items()
        }

    def _restore_motion_adaptive_sampling_state(self, state) -> None:
        if not state:
            return
        base = self._isaac_env()
        if not hasattr(base, "command_manager"):
            return
        try:
            cmd = base.command_manager.get_term("motion")
        except Exception:
            return
        motion_lib = getattr(cmd, "motion_lib", None)
        load_state = getattr(motion_lib, "load_state_dict", None)
        if callable(load_state):
            load_state(state)
        refresh = getattr(cmd, "refresh_family_active_sampling_probabilities", None)
        if callable(refresh):
            refresh()

    def get_inference_policy(self, device=None):
        self.student.eval()
        if device is not None:
            self.student.to(device)

        def _policy(obs):
            return self.student.act_inference_env(obs)

        return _policy

    def eval_mode(self):
        self.student.eval()
        self.teacher.eval()

    def train_mode(self):
        self.student.train()
        self.teacher.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)
