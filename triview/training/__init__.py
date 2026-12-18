# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Shared replay, physical state, rewards and actor-critic updates."""

from .compact_contract import CompactLayout, CompactPhysics, ReferencePhysics
from .compact_model import CompactWorldModel, CompactModelConfig
from .compact_task import TrackingTask
from .compact_provider import CompactInputProvider
from .compact_replay import CompactReplay, CompactReplayConfig

from .geometry import GeometryAutoencoder, GeometryConfig, geometry_reconstruction_loss
from .collector import WorldModelCollector
from .replay import ReplayConfig, WorldModelReplay
from .reward_contract import RewardInputLayout
from .hybrid_reward import AnalyticTermSpec, HybridReward, HybridRewardOutput
from .kinematics import BodyState, DifferentiableKinematics
from .reward_partition import ANALYTIC_REWARD_TERMS, LEARNED_REWARD_TERMS
from .policy import FrozenSonicBase, ResidualActor, ResidualActorConfig, ResidualPolicy
from .critic import ValueCritic, critic_features
from .reference import MotionInputProvider
from .trainer import ImaginedStart, ImaginedUpdateConfig, imagined_actor_critic_update, td_lambda_targets
from .state import PhysicalState, flatten_state, unflatten_state
from .world_model import JointWorldModel, WorldModelConfig, WorldModelPrediction
from .world_model_loss import (
    WorldModelBatch,
    WorldModelLossConfig,
    update_world_model_normalizers,
    world_model_multistep_loss,
)

__all__ = [
    "CompactLayout", "CompactPhysics", "ReferencePhysics", "CompactWorldModel", "CompactModelConfig",
    "TrackingTask", "CompactInputProvider", "CompactReplay", "CompactReplayConfig",
    "GeometryAutoencoder", "GeometryConfig", "geometry_reconstruction_loss",
    "PhysicalState", "flatten_state", "unflatten_state", "JointWorldModel",
    "WorldModelConfig", "WorldModelPrediction", "WorldModelBatch", "WorldModelLossConfig",
    "update_world_model_normalizers", "world_model_multistep_loss",
    "WorldModelCollector", "ReplayConfig", "WorldModelReplay", "RewardInputLayout",
    "AnalyticTermSpec", "HybridReward", "HybridRewardOutput", "BodyState", "DifferentiableKinematics",
    "ANALYTIC_REWARD_TERMS", "LEARNED_REWARD_TERMS",
    "FrozenSonicBase", "ResidualActor", "ResidualActorConfig", "ResidualPolicy",
    "ValueCritic", "critic_features", "MotionInputProvider", "ImaginedStart", "ImaginedUpdateConfig",
    "imagined_actor_critic_update", "td_lambda_targets",
]
