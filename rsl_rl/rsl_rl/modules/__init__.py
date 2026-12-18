# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Definitions for neural-network components for RL-agents."""

from .actor_critic import ActorCritic
from .actor_critic_recurrent import ActorCriticRecurrent
from .normalizer import EmpiricalNormalization
from .perceptive_sonic_student import (
    PerceptiveSonicStudentModule,
    PerceptiveSonicStudentPolicy,
    PerceptiveSonicStudentActorCritic,
    assemble_student_obs_dict,
    resolve_student_obs_cfg,
)
from .perceptive_sonic_teacher import (
    FrozenSonicBackbone,
    PerceptiveSonicTeacherSpatialEncoder,
    PerceptiveSonicTeacherActorCritic,
    PerceptiveSonicTeacherLossRegistry,
    PerceptiveSonicTeacherModule,
    PerceptiveSonicTeacherIntentAdaptor,
    PerceptiveSonicTeacherCritic,
    apply_latent_residual,
    build_perceptive_env_config,
    build_perceptive_obs_cfg,
    flatten_perceptive_obs,
    resolve_perceptive_obs_cfg,
    unflatten_perceptive_obs,
)
from .rnd import RandomNetworkDistillation
from .sonic import (
    SonicActorCritic,
    SonicBaseModule,
    SonicDecoderModule,
    SonicEncoderModule,
    SonicUniversalTokenizer,
    UniversalTokenModule,
    build_sonic_env_config,
)
from .student_teacher import StudentTeacher
from .student_teacher_recurrent import StudentTeacherRecurrent

__all__ = [
    "ActorCritic",
    "ActorCriticRecurrent",
    "EmpiricalNormalization",
    "FrozenSonicBackbone",
    "PerceptiveSonicStudentModule",
    "PerceptiveSonicStudentPolicy",
    "PerceptiveSonicStudentActorCritic",
    "PerceptiveSonicTeacherSpatialEncoder",
    "PerceptiveSonicTeacherActorCritic",
    "PerceptiveSonicTeacherLossRegistry",
    "PerceptiveSonicTeacherModule",
    "RandomNetworkDistillation",
    "SonicActorCritic",
    "SonicBaseModule",
    "SonicDecoderModule",
    "SonicEncoderModule",
    "SonicUniversalTokenizer",
    "StudentTeacher",
    "StudentTeacherRecurrent",
    "PerceptiveSonicTeacherIntentAdaptor",
    "PerceptiveSonicTeacherCritic",
    "UniversalTokenModule",
    "apply_latent_residual",
    "assemble_student_obs_dict",
    "build_perceptive_env_config",
    "build_perceptive_obs_cfg",
    "build_sonic_env_config",
    "flatten_perceptive_obs",
    "resolve_perceptive_obs_cfg",
    "resolve_student_obs_cfg",
    "unflatten_perceptive_obs",
]
