"""Stochastic depth Student actor-critic for PPO fine-tuning.

The deployable actor is the existing ``PerceptiveSonicStudentModule``.  This
wrapper only adds PPO's Gaussian residual distribution and privileged critic;
the actor never receives a height scan.
"""

from __future__ import annotations

import torch

from rsl_rl.modules.perceptive_sonic_student.student_module import PerceptiveSonicStudentModule
from rsl_rl.modules.perceptive_sonic_student.utils import assemble_student_obs_dict
from rsl_rl.modules.perceptive_sonic_teacher.actor_critic import PerceptiveSonicTeacherActorCritic


class PerceptiveSonicStudentActorCritic(PerceptiveSonicTeacherActorCritic):
    """PPO wrapper around the depth Student actor with fresh value heads/std."""

    def __init__(self, *args, depth_in_channels: int = 5, depth_use_full_sequence: bool = True, **kwargs):
        # Reuse the tested Gaussian/critic implementation, then replace only
        # the privileged-height actor with the deployable depth actor.
        super().__init__(*args, **kwargs)
        module_kwargs = {
            key: kwargs[key]
            for key in (
                "perceptive_dim", "adaptor_hidden_dims", "adaptor_embed_dim",
                "query_fusion_mode", "query_hidden_dims", "cross_attn_query",
                "trunk_input", "token_grid", "cnn_strides", "attn_heads",
                "depth_temporal_attention", "depth_temporal_attn_heads",
                "depth_temporal_ffn_dim",
                "delta_a_joint_group", "delta_a_active_joint_names",
                "enable_foot_patch_recon", "foot_recon_target", "foot_patch_dim",
                "enable_proprio_velocity_prediction",
                "enable_action_conditioned_prediction",
                "wm_feedback_dim",
            )
            if key in kwargs
        }
        self.actor_module = PerceptiveSonicStudentModule(
            perceptive_obs_cfg=self.perceptive_obs_cfg,
            num_joint_actions=self.num_joint_actions,
            sonic_module_cfg=kwargs.get("sonic_module_cfg"),
            env_config=kwargs.get("env_config"),
            algo_config=kwargs.get("algo_config"),
            obs_dim_dict=kwargs.get("obs_dim_dict"),
            freeze_sonic=bool(kwargs.get("freeze_sonic", True)),
            residual_scale=float(kwargs.get("residual_scale", 1.0)),
            depth_in_channels=int(depth_in_channels),
            depth_use_full_sequence=bool(depth_use_full_sequence),
            **module_kwargs,
        )
        self.delta_a_active_joint_names = tuple(self.actor_module.delta_a_active_joint_names)
        expected = int(self.actor_module.policy_action_dim)
        if self.num_actions != expected:
            raise ValueError(f"Student PPO action dim {self.num_actions} != actor dim {expected}.")

    def _parse_observations(self, observations, extras=None):
        # PPO storage uses the common flattened representation.  The Student
        # assembler restores its depth tensor under the shared ``height_map`` key.
        from rsl_rl.modules.perceptive_sonic_teacher.utils import unflatten_perceptive_obs

        if isinstance(observations, torch.Tensor):
            observations = unflatten_perceptive_obs(observations, self.perceptive_obs_cfg)
        return assemble_student_obs_dict(observations, extras, self.perceptive_obs_cfg)

    def load_state_dict(self, state_dict, strict=True):
        """Accept both Student-BC and PPO checkpoint actor prefixes.

        A BC checkpoint has no critic/std/optimizer state by construction; those
        PPO-only quantities remain freshly initialized.
        """
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        if isinstance(state_dict, dict) and "policy_state_dict" in state_dict:
            state_dict = state_dict["policy_state_dict"]
        mapped = {}
        from_bc = any(key.startswith("student_module.") for key in state_dict)
        for key, value in state_dict.items():
            if key.startswith("student_module."):
                mapped["actor_module." + key[len("student_module."):]] = value
            else:
                mapped[key] = value
        if from_bc and (self.actor_module.adaptor.path_state_trunk is not None
                        or self.actor_module.adaptor.action_conditioned_predictor is not None):
            # A new auxiliary head may be absent, but never silently leave any
            # existing DAgger actor/encoder parameter randomly initialized.
            auxiliary = (
                "actor_module.adaptor.path_state_trunk.",
                "actor_module.adaptor.path_height_head.",
                "actor_module.adaptor.next_state_heads.",
                "actor_module.adaptor.action_conditioned_predictor.",
                "actor_module.adaptor.proprio_velocity_decoder.",
            )
            expected = self.state_dict()
            missing_actor = [key for key in expected if key.startswith("actor_module.")
                             and not key.startswith(auxiliary) and key not in mapped]
            unexpected = [key for key in mapped if key not in expected]
            if missing_actor or unexpected:
                raise RuntimeError(f"Incomplete DAgger warm-start: missing={missing_actor}, unexpected={unexpected}")
            torch.nn.Module.load_state_dict(self, mapped, strict=False)
            print("[Student PPO] Complete DAgger actor warm-start; auxiliary heads/critic/std are fresh.")
            return True
        return super().load_state_dict(mapped, strict=False)
