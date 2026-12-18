# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Real-transition multistep fitting; reset boundaries never enter the rollout.

Uses SuperMimic's recursive real-action rollout and normalized local state error.
Geometry/interaction-reward MSE and physical-termination BCE extend the original objective.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .state import PhysicalState, local_state_difference
from .world_model import JointWorldModel
from .reward_partition import component_indices


@dataclass
class WorldModelBatch:
    """Windows in (B,K,...) layout, with separate PRE-RESET next observations.

    Geometry at both ends must come from the same latest encoder, detached.
    state/next_state: each contains p(3), R(3,3), v(3), w(3), q(29), qd(29).
    action: executed base + scaled residual, in simulator action units/order.
    context: runner-defined conditioning at each real transition.
    reward: unchanged total env.step reward; terminated: physical failure only.
    reward_components/reward_term_names: weighted*dt original term labels;
    only the learned interaction partition is used for reward-head fitting.
    episode_end: terminated OR timeout/motion end; valid: collector validity.
    A terminal transition is supervised; all subsequent steps are excluded.
    This batch does not define replay capacity, sampling, or storage policy.
    """

    state: PhysicalState
    next_state: PhysicalState
    geometry: torch.Tensor
    next_geometry: torch.Tensor
    action: torch.Tensor
    context: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    episode_end: torch.Tensor
    valid: torch.Tensor
    memory: torch.Tensor | None = None
    next_memory: torch.Tensor | None = None
    control: torch.Tensor | None = None
    reward_components: torch.Tensor | None = None
    reward_term_names: tuple[str, ...] = ()

    def mask(self) -> torch.Tensor:
        if self.reward.ndim != 2 or min(self.reward.shape) < 1:
            raise ValueError("Expected nonempty (B,K) reward windows")
        for name in ("terminated", "episode_end", "valid"):
            value = getattr(self, name)
            if value.shape != self.reward.shape or value.dtype != torch.bool:
                raise ValueError(f"{name} must be bool with shape (B,K)")
        if (self.valid & self.terminated & ~self.episode_end).any():
            raise ValueError("Physical termination must also end the episode")
        # No recovery after an invalid transition/gap, even if later flags say valid.
        previous_ok = self.valid[:, :-1] & ~self.episode_end[:, :-1]
        prefix = torch.cat((torch.ones_like(self.valid[:, :1]), previous_ok), dim=1)
        return self.valid & prefix.to(torch.int64).cumprod(dim=1).bool()

    def validate(self, model: JointWorldModel) -> torch.Tensor:
        mask = self.mask()
        shape = tuple(mask.shape)
        for state in (self.state, self.next_state):
            for value, tail in zip(state, ((3,), (3, 3), (3,), (3,), (29,), (29,))):
                if value.shape != (*shape, *tail):
                    raise ValueError("Physical state must have matching (B,K,...) shape")
        if self.geometry.shape != (*shape, *model.config.latent_shape) or self.next_geometry.shape != self.geometry.shape:
            raise ValueError("Geometry windows must match (B,K,*latent_shape)")
        if self.action.shape != (*shape, 29) or self.context.shape != (*shape, model.config.context_dim):
            raise ValueError("Action/context windows do not match model dimensions")
        if not mask.any():
            raise ValueError("World-model window batch contains no valid transitions")
        for name, width in (("memory", model.config.memory_dim), ("next_memory", model.config.memory_dim),
                            ("control", model.config.control_dim)):
            value = getattr(self, name)
            if (width and value is None) or (value is not None and value.shape != (*shape, width)):
                raise ValueError(f"Missing or invalid {name} window")
        if self.reward_components is None or self.reward_components.shape != (*shape, len(self.reward_term_names)):
            raise ValueError("Named per-term reward targets are required; total reward is not a learned target")
        component_indices(self.reward_term_names, model.config.reward_term_names)
        return mask

    def learned_reward_targets(self, model: JointWorldModel):
        indices = component_indices(self.reward_term_names, model.config.reward_term_names)
        return self.reward_components[..., indices]


@dataclass(frozen=True)
class WorldModelLossConfig:
    state_weight: float = 1.0
    geometry_weight: float = 1.0
    reward_weight: float = 1.0
    termination_weight: float = 1.0
    geometry_std_floor: float = 1e-3
    reward_std_floor: float = 1e-3
    memory_weight: float = 1.0
    memory_std_floor: float = 1e-3

    def __post_init__(self):
        weights = (self.state_weight, self.geometry_weight, self.reward_weight, self.termination_weight, self.memory_weight)
        if min(weights) < 0 or max(weights) == 0:
            raise ValueError("Loss weights must be nonnegative with at least one positive")
        if min(self.geometry_std_floor, self.reward_std_floor, self.memory_std_floor) <= 0:
            raise ValueError("Error-normalization floors must be positive")


@torch.no_grad()
def update_world_model_normalizers(model: JointWorldModel, batch: WorldModelBatch) -> None:
    """Call explicitly on real data, after the AE update/re-encoding.

    Forward/imagined rollout never updates statistics. Invalid/padded/reset
    rows are selected out before any arithmetic, so padded NaNs cannot leak.
    """
    mask = batch.validate(model)
    state = PhysicalState(*(value[mask] for value in batch.state))
    following = PhysicalState(*(value[mask] for value in batch.next_state))
    model.input_norm.update(model.inputs(state, batch.geometry[mask], batch.action[mask], batch.context[mask],
                                        memory=batch.memory[mask] if batch.memory is not None else None,
                                        control=batch.control[mask] if batch.control is not None else None))
    model.increment_norm.update(local_state_difference(state, following))
    model.geometry_norm.update(batch.next_geometry[mask].flatten(-3))
    model.reward_norm.update(batch.learned_reward_targets(model)[mask])
    if model.memory_norm is not None:
        model.memory_norm.update(batch.next_memory[mask])


def world_model_multistep_loss(
    model: JointWorldModel, batch: WorldModelBatch,
    config: WorldModelLossConfig = WorldModelLossConfig(),
) -> dict[str, torch.Tensor]:
    """Recursively predict with REAL actions; gradients span all valid steps.

    Normalized state/geometry/learned-component MSE + unnormalized termination BCE;
    average over valid transitions (not padded windows). Raw reward_mse is
    separately returned for interaction diagnostics. Total/analytic rewards never
    supervise reward heads. No labels or AE latents receive grads.
    """
    mask = batch.validate(model)
    state = PhysicalState(*(value[:, 0].detach() for value in batch.state))
    geometry = batch.geometry[:, 0].detach()
    memory = batch.memory[:, 0].detach() if batch.memory is not None else None
    totals = {key: batch.reward.new_zeros(()) for key in
              ("state_mse", "geometry_mse", "reward_mse_normalized", "reward_mse", "termination_bce", "memory_mse")}
    state_scale = torch.maximum(model.increment_norm.std(), model.state_error_floor)
    geometry_scale = model.geometry_norm.std().clamp_min(config.geometry_std_floor)
    reward_scale = model.reward_norm.std().clamp_min(config.reward_std_floor)
    learned_targets = batch.learned_reward_targets(model).detach()
    component_errors = batch.reward.new_zeros(len(model.config.reward_term_names))
    for t in range(mask.shape[1]):
        rows = mask[:, t].nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            break
        current = PhysicalState(*(value[rows] for value in state))
        prediction = model(current, geometry[rows], batch.action[rows, t].detach(), batch.context[rows, t].detach(),
                           memory=memory[rows] if memory is not None else None,
                           control=batch.control[rows, t].detach() if batch.control is not None else None)
        target = PhysicalState(*(value[rows, t].detach() for value in batch.next_state))
        state_error = local_state_difference(target, prediction.state) / state_scale
        geometry_error = (prediction.geometry - batch.next_geometry[rows, t].detach()).flatten(-3) / geometry_scale
        reward_error = prediction.learned_reward_components - learned_targets[rows, t]
        component_errors = component_errors + reward_error.square().sum(0)
        totals["state_mse"] = totals["state_mse"] + state_error.square().mean(-1).sum()
        totals["geometry_mse"] = totals["geometry_mse"] + geometry_error.square().mean(-1).sum()
        totals["reward_mse_normalized"] = totals["reward_mse_normalized"] + (reward_error / reward_scale).square().mean(-1).sum()
        totals["reward_mse"] = totals["reward_mse"] + reward_error.square().mean(-1).sum()
        totals["termination_bce"] = totals["termination_bce"] + F.binary_cross_entropy_with_logits(
            prediction.termination_logit, batch.terminated[rows, t].to(prediction.learned_reward), reduction="sum")
        state = PhysicalState(*(old.index_copy(0, rows, new) for old, new in zip(state, prediction.state)))
        geometry = geometry.index_copy(0, rows, prediction.geometry)
        if model.memory_norm is not None:
            scale = model.memory_norm.std().clamp_min(config.memory_std_floor)
            error = (prediction.memory - batch.next_memory[rows, t].detach()) / scale
            totals["memory_mse"] = totals["memory_mse"] + error.square().mean(-1).sum()
            memory = memory.index_copy(0, rows, prediction.memory)
    count = mask.sum()
    means = {key: value / count for key, value in totals.items()}
    means["loss"] = (config.state_weight * means["state_mse"] + config.geometry_weight * means["geometry_mse"]
                     + config.reward_weight * means["reward_mse_normalized"]
                     + config.termination_weight * means["termination_bce"] + config.memory_weight * means["memory_mse"])
    means["valid_transitions"] = count
    for name, value in zip(model.config.reward_term_names, component_errors / count):
        means[f"reward_mse/{name}"] = value
    return means
