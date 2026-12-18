"""Reference-free residual loading and matched depth observations for locomotion."""
from pathlib import Path

import torch

from rsl_rl.modules.perceptive_sonic_teacher.adaptor import PerceptiveSonicTeacherIntentAdaptor
from rsl_rl.modules.perceptive_sonic_teacher.encoder import PerceptiveSonicTeacherSpatialEncoder


def load_residual(path: Path, policy: dict, device):
    """Load only the perception and residual networks, without a SONIC backbone."""
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    student = any(k.startswith("student_module.depth_encoder.") for k in state)
    if tuple(policy["proprio_term_dims"]) != (3, 29, 29, 29, 3):
        raise ValueError("Residual proprioception layout differs from the blind bridge")
    if policy.get("residual_mode", "delta_a") != "delta_a":
        raise ValueError("External bases require joint-action residuals")
    if policy["trunk_input"] != "ctx_a_proprio":
        raise ValueError("External bases require a reference-free residual trunk")
    query = "proprio_only" if student else "foot_xy_dual"
    if policy["cross_attn_query"] != query:
        raise ValueError(f"Expected {query} attention queries")
    if student and (policy.get("depth_temporal_attention") or policy.get("a_sonic_history_length", 1) != 1):
        raise ValueError("This bridge supports stacked-depth, current-base-action Students")
    latent_dim = 64  # Unused by the reference-free trunk; no encoder is instantiated.
    encoder = PerceptiveSonicTeacherSpatialEncoder(
        height_map_shape=tuple(policy["depth_shape"]) if student else (16, 16),
        perceptive_dim=int(policy["perceptive_dim"]),
        token_grid=tuple(policy["token_grid"]),
        cnn_strides=tuple(policy.get("cnn_strides", (2, 2))),
        sequence_center_index=-1,
        in_channels=int(policy.get("depth_in_channels", 1)) if student else 1,
        use_full_sequence=student,
    )
    adaptor = PerceptiveSonicTeacherIntentAdaptor(
        joint_dim=29, latent_dim=latent_dim, proprio_seq_dim=93, sequence_length=10,
        token_dim=int(policy["perceptive_dim"]), foot_xy_dim=70,
        hidden_dims=tuple(policy["adaptor_hidden_dims"]),
        embed_dim=int(policy["adaptor_embed_dim"]), num_heads=int(policy["attn_heads"]),
        out_dim=29, cross_attn_query=query, trunk_input="ctx_a_proprio",
        foot_recon_target=policy.get("foot_recon_target", "patch"),
        foot_patch_dim=int(policy.get("foot_patch_dim", 72)),
        enable_foot_patch_recon=bool(policy.get("enable_foot_patch_recon", False)),
        enable_proprio_velocity_prediction=bool(policy.get("enable_proprio_velocity_prediction", False)),
        enable_action_conditioned_prediction=bool(policy.get("enable_action_conditioned_prediction", False)),
        proprio_frame_dim=93, proprio_term_dims=tuple(policy["proprio_term_dims"]),
    )
    prefixes = ("student_module.depth_encoder.", "student_module.adaptor.") if student else (
        "actor_module.perceptive_encoder.", "actor_module.adaptor.")
    for module, prefix in zip((encoder, adaptor), prefixes):
        module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    if any(getattr(adaptor, name) is not None for name in ("h_proj", "motion_ref_proj", "control_intent_proj")):
        raise ValueError("Residual still consumes motion-reference features")
    if adaptor.a_input_dim != 29:
        raise ValueError("Residual must consume one canonical 29-joint base action")
    encoder.external_perception_group = "student_depth" if student else "teacher_perception"
    print(f"[contract] strict residual load: {encoder.external_perception_group}; no SONIC or motion reference", flush=True)
    return encoder.to(device).eval(), adaptor.to(device).eval(), latent_dim, float(policy["residual_scale"])


def configure_matched_depth(cfg):
    """Use the training Student's lazy 50 Hz read / effective 25 Hz depth history."""
    from copy import deepcopy
    from instinctlab.envs.mdp.observations.exteroception import delayed_visualizable_image
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
    from isaaclab.utils import configclass
    from unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg import PerceptiveSonicSceneCfg

    @configclass
    class DepthObservationsCfg(ObservationGroupCfg):
        image = ObservationTermCfg(func=delayed_visualizable_image, params={
            "data_type": "distance_to_image_plane_noised_history",
            "sensor_cfg": SceneEntityCfg("camera"), "history_skip_frames": 3,
            "num_output_frames": 10, "delayed_frame_ranges": (0, 1), "debug_vis": False,
        })

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

    cfg.scene.camera = deepcopy(PerceptiveSonicSceneCfg().camera)
    cfg.scene.camera.update_period = 1.0 / 30.0
    cfg.scene.camera.data_histories = {"distance_to_image_plane_noised": 32}
    cfg.scene.lazy_sensor_update = True
    cfg.observations.student_depth = DepthObservationsCfg()
