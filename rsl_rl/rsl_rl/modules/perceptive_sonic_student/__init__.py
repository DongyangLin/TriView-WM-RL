"""Perceptive SONIC Student (deployable depth → Δa) modules."""

from .policy import PerceptiveSonicStudentPolicy
from .actor_critic import PerceptiveSonicStudentActorCritic
from .student_module import PerceptiveSonicStudentModule
from .utils import (
    assemble_student_obs_dict,
    extract_depth_tensor,
    normalize_depth_for_encoder,
    resolve_student_obs_cfg,
)

__all__ = [
    "PerceptiveSonicStudentModule",
    "PerceptiveSonicStudentPolicy",
    "PerceptiveSonicStudentActorCritic",
    "assemble_student_obs_dict",
    "extract_depth_tensor",
    "normalize_depth_for_encoder",
    "resolve_student_obs_cfg",
]
