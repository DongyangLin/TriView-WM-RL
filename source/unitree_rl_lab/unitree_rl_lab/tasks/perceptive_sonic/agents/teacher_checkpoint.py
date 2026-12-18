"""Resolve frozen Teacher artifacts / run agent.yaml overlays for Student / eval."""

from __future__ import annotations
from pathlib import Path
import glob
import os
import re
from typing import Any

DEFAULT_TEACHER_RUN_DIR = str(
    Path(__file__).resolve().parents[6]
    / "logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent"
    / "2026-10-14_17-35-53_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_actorscale2048_1024_1024_env8192_motion4096_dist2_g0g1"
)


def latest_teacher_checkpoint(run_dir: str | None = None) -> str:
    """Return the highest-iteration ``model_XXXX.pt`` under ``run_dir``."""
    run_dir = os.path.expanduser(run_dir or DEFAULT_TEACHER_RUN_DIR)
    pattern = os.path.join(run_dir, "model_*.pt")
    paths = glob.glob(pattern)
    if not paths:
        raise FileNotFoundError(f"No model_*.pt under teacher run dir: {run_dir}")

    def _iter_num(path: str) -> int:
        m = re.search("model_(\\d+)\\.pt$", os.path.basename(path))
        return int(m.group(1)) if m else -1

    paths.sort(key=_iter_num)
    return os.path.abspath(paths[-1])


def load_agent_dict_from_run(run_dir: str) -> dict[str, Any]:
    """Load a full Isaac Lab ``params/agent.yaml`` dump from a training run."""
    run_dir = os.path.expanduser(run_dir)
    agent_yaml = os.path.join(run_dir, "params", "agent.yaml")
    if not os.path.isfile(agent_yaml):
        raise FileNotFoundError(f"Missing agent.yaml: {agent_yaml}")
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load agent.yaml") from exc
    with open(agent_yaml, "r", encoding="utf-8") as f:
        agent = yaml.load(f, Loader=getattr(yaml, "UnsafeLoader", yaml.Loader))
    if not isinstance(agent, dict):
        raise ValueError(f"agent.yaml root must be a mapping: {agent_yaml}")
    return dict(agent)


def load_teacher_policy_cfg_from_run(run_dir: str | None = None) -> dict[str, Any]:
    """Load ``params/agent.yaml`` → ``policy`` dict for the frozen Teacher."""
    run_dir = os.path.expanduser(run_dir or DEFAULT_TEACHER_RUN_DIR)
    agent = load_agent_dict_from_run(run_dir)
    policy = agent.get("policy")
    if not isinstance(policy, dict):
        raise ValueError(f"Teacher agent.yaml missing policy dict: {run_dir}/params/agent.yaml")
    return dict(policy)


def overlay_policy_cfg_from_run(agent_cfg: Any, run_dir: str, *, role: str = "run") -> list[str]:
    """Copy dumped ``policy`` fields onto ``agent_cfg.policy`` (in-place).

    Used by Student eval so SONIC / motion_ref layout matches the trained ckpt,
    not whatever the current process env defaults to (G1 vs SMPL).
    """
    agent = load_agent_dict_from_run(run_dir)
    policy = agent.get("policy")
    if not isinstance(policy, dict):
        raise ValueError(f"{role} agent.yaml missing policy dict under {run_dir}")
    dst = getattr(agent_cfg, "policy", None)
    if dst is None:
        raise ValueError("agent_cfg has no policy attribute to overlay")
    keys = (
        "flow_enabled",
        "flow_hidden_dims",
        "flow_time_dim",
        "flow_steps",
        "flow_residual_clip",
        "sonic_module_cfg",
        "motion_ref_names",
        "motion_ref_dims",
        "sonic_checkpoint",
        "depth_shape",
        "token_grid",
        "cnn_strides",
        "attn_heads",
        "perceptive_dim",
        "adaptor_hidden_dims",
        "adaptor_embed_dim",
        "query_fusion_mode",
        "query_hidden_dims",
        "intent_use_motion_ref",
        "perceptive_obs_groups",
        "proprio_term_dims",
        "residual_scale",
        "freeze_sonic",
        "architecture",
        "residual_mode",
        "class_name",
        "enable_event_gru",
        "contact_event_dim",
        "gru_hidden",
        "delta_a_joint_group",
        "delta_a_active_joint_names",
        "init_noise_std",
        "min_noise_std",
        "max_noise_std",
        "num_joint_actions",
        "cross_attn_query",
        "foot_terrain_fusion",
        "foot_terrain_mlp_hidden_dim",
        "trunk_input",
        "a_sonic_history_length",
        "enable_foothold_critic",
        "enable_safety_critic",
    )
    if policy.get("flow_enabled", False):
        keys += (
            "depth_in_channels",
            "depth_use_full_sequence",
            "depth_temporal_attention",
            "depth_temporal_attn_heads",
            "depth_temporal_ffn_dim",
        )
    applied: list[str] = []
    for key in keys:
        if key not in policy:
            continue
        val = policy[key]
        if val is None:
            if key == "delta_a_active_joint_names" and hasattr(dst, key):
                setattr(dst, key, None)
                applied.append(f"{key}(null)")
            continue
        if isinstance(val, dict):
            val = {k: list(v) if isinstance(v, tuple) else v for k, v in val.items()}
        elif isinstance(val, tuple):
            val = list(val)
        setattr(dst, key, val)
        applied.append(key)
    if "foot_terrain_fusion" not in policy:
        setattr(dst, "foot_terrain_fusion", "cross_attention")
        applied.append("foot_terrain_fusion(default)")
    if "cross_attn_query" not in applied and hasattr(dst, "cross_attn_query"):
        setattr(dst, "cross_attn_query", "default")
        applied.append("cross_attn_query(default)")
    if "trunk_input" not in applied and hasattr(dst, "trunk_input"):
        setattr(dst, "trunk_input", "query_ctx")
        applied.append("trunk_input(default)")
    if "enable_foothold_critic" not in applied and hasattr(dst, "enable_foothold_critic"):
        setattr(dst, "enable_foothold_critic", False)
        applied.append("enable_foothold_critic(default)")
    if "enable_safety_critic" not in applied and hasattr(dst, "enable_safety_critic"):
        setattr(dst, "enable_safety_critic", False)
        applied.append("enable_safety_critic(default)")
    if "a_sonic_history_length" not in applied and hasattr(dst, "a_sonic_history_length"):
        setattr(dst, "a_sonic_history_length", 1)
        applied.append("a_sonic_history_length(default)")
    return applied


def overlay_algorithm_cfg_from_run(agent_cfg: Any, run_dir: str, *, role: str = "run") -> list[str]:
    """Copy dumped ``algorithm.class_name`` (and light PPO knobs) onto ``agent_cfg``."""
    agent = load_agent_dict_from_run(run_dir)
    algo = agent.get("algorithm")
    if not isinstance(algo, dict):
        raise ValueError(f"{role} agent.yaml missing algorithm dict under {run_dir}")
    dst = getattr(agent_cfg, "algorithm", None)
    if dst is None:
        raise ValueError("agent_cfg has no algorithm attribute to overlay")
    keys = (
        "class_name",
        "foothold_reward_terms",
        "safety_reward_terms",
        "group_names",
        "balance_group_advantages",
    )
    applied: list[str] = []
    for key in keys:
        if key not in algo:
            continue
        val = algo[key]
        if isinstance(val, tuple):
            val = list(val)
        setattr(dst, key, val)
        applied.append(key)
    return applied


def resolve_teacher_checkpoint(checkpoint: str | None = None, run_dir: str | None = None) -> str:
    """Resolve an explicit ckpt path, ``latest``, or blank → latest in run_dir."""
    run_dir = os.path.expanduser(run_dir or DEFAULT_TEACHER_RUN_DIR)
    if (
        checkpoint is None
        or str(checkpoint).strip() == ""
        or str(checkpoint).strip().lower() == "latest"
    ):
        return latest_teacher_checkpoint(run_dir)
    path = os.path.expanduser(str(checkpoint))
    if os.path.isdir(path):
        return latest_teacher_checkpoint(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Teacher checkpoint not found: {path}")
    return os.path.abspath(path)
