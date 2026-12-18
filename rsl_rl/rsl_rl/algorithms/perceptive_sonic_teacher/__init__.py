"""Perceptive SONIC privileged Teacher algorithms."""

from .grouped_gae_ppo import PerceptiveSonicTeacherGroupedGAEPPO
from .ppo import PerceptiveSonicTeacherPPO

__all__ = ["PerceptiveSonicTeacherPPO", "PerceptiveSonicTeacherGroupedGAEPPO"]
