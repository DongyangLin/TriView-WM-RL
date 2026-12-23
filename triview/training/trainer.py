# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# BPTT objective and TD(lambda) fitting adapted from SuperMimic train.py
# a1508d42 policy_update; see SUPERMIMIC_LICENSE.
"""Imagined Actor/Critic update; only assembled tensors, no simulator access."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .distributed import average_gradients
from .critic import critic_features
from .state import PhysicalState


@contextmanager
def frozen_parameters(*modules):
    flags = [(parameter, parameter.requires_grad) for module in modules for parameter in module.parameters()]
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)


def td_lambda_targets(rewards, terminations, values, gamma=.99, lam=.95):
    if rewards.shape != terminations.shape or values.shape != (rewards.shape[0]+1, *rewards.shape[1:]):
        raise ValueError("Expected H rewards/failures and H+1 value estimates")
    R = values[-1]
    targets = []
    for t in range(rewards.shape[0]-1, -1, -1):
        R = rewards[t]+gamma*(1-terminations[t])*((1-lam)*values[t+1]+lam*R)
        targets.append(R)
    return torch.stack(targets[::-1])


@dataclass
class ImaginedStart:
    state: PhysicalState
    geometry: torch.Tensor
    memory: torch.Tensor
    history: torch.Tensor  # B,10,93; real history at start, oldest -> newest


@dataclass(frozen=True)
class ImaginedUpdateConfig:
    gamma: float = .99
    lam: float = .95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    max_grad_norm: float = 1.
    real_residual_coef: float = 0.
    control_cost_coef: float = 0.
    segment_steps: int = 0
    action_clip: object | None = None
    imagination_guard: bool = False
    real_value_coef: float = 0.
    adaptive_value: bool = False
    value_state_rms: float = 0.
    preimpact_coef: float = 0.
    critic_huber_delta: float = 0.

    def __post_init__(self):
        if not all(0. <= c < float("inf") for c in (self.real_value_coef, self.preimpact_coef, self.value_state_rms)):
            raise ValueError("Invalid TriView refinement weights")
        if self.value_state_rms and not self.adaptive_value:
            raise ValueError("State confidence requires adaptive value gradients")
        if not 0. <= self.critic_huber_delta < float("inf"):
            raise ValueError("Invalid Critic Huber threshold")
        if not 0. <= self.control_cost_coef < float("inf") or (self.control_cost_coef and self.real_residual_coef):
            raise ValueError("Use either per-step control cost or separate residual energy")
        if not 0. <= self.real_residual_coef < float("inf"):
            raise ValueError("Invalid real-start residual coefficient")
        if not 0 < self.gamma <= 1 or not 0 <= self.lam <= 1:
            raise ValueError("Invalid gamma/lambda")
        if min(self.critic_epochs, self.critic_minibatches) < 1 or self.max_grad_norm <= 0:
            raise ValueError("Invalid optimizer settings")


def imagined_actor_critic_update(model, reward, policy, critic, provider, start: ImaginedStart, context_schedule,
                                 actor_optimizer, critic_optimizer, config=ImaginedUpdateConfig()):
    """SuperMimic policy_update with Base+Residual, geometry and hybrid rewards.

    context_schedule is H+1 EXOGENOUS reference/physics contexts. Initial state,
    memory, latent and history are detached real starts. Future real endogenous
    observations are never consumed. Parameters freeze without no_grad so
    gradients pass through WM, frozen SONIC, analytic FK and terminal value.
    """
    H = context_schedule.shape[0]-1
    if H < 1 or context_schedule.shape[1] != start.history.shape[0]:
        raise ValueError("Expected H+1 contexts for nonempty imagined rollout")
    state = PhysicalState(*(value.detach() for value in start.state))
    geometry, memory, history = start.geometry.detach(), start.memory.detach(), start.history.detach()
    context_schedule = context_schedule.detach()
    rewards, terminations, features, actions = [], [], [], []
    model.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    with frozen_parameters(model, critic):
        for t in range(H):
            context = context_schedule[t]
            features.append(critic_features(state, geometry, context, memory))
            reference = provider.motion_reference(state, context)
            actor_proprio = provider.actor_proprio(state, memory, context) if provider.noise is not None else None
            decision = policy(history, reference, geometry, actor_proprio=actor_proprio)
            decision.action.retain_grad()
            actions.append(decision.action)
            prediction = model(state, geometry, decision.action, context, memory=memory, control=decision.residual)
            mixed = reward(prediction, context, memory, decision.action, decision.residual)
            memory = provider.advance_memory(mixed.next_memory, memory)
            state, geometry = prediction.state, prediction.geometry
            history = provider.append_history(history, provider.proprio(state, decision.action, context_schedule[t+1]))
            rewards.append(mixed.total)
            terminations.append(prediction.termination_probability)
        features.append(critic_features(state, geometry, context_schedule[-1], memory))
        R, D = torch.stack(rewards), torch.stack(terminations)
        alive = torch.cumprod(1-D, 0)
        c_t = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
        discount = config.gamma**torch.arange(H, dtype=R.dtype, device=R.device)[:, None]
        J = (discount*c_t*R).sum(0)+(config.gamma**H)*alive[-1]*critic(features[-1])
        actor_loss = -J.mean()
        if not torch.isfinite(actor_loss):
            raise FloatingPointError("Nonfinite imagined Actor objective")
        actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        parameters = [p for p in policy.parameters() if p.requires_grad]
        average_gradients(parameters)
        norm = torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
        torch.nn.utils.clip_grad_value_(parameters, .1)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite Actor gradient; update skipped")
        first_action_gradient = actions[0].grad.detach().norm()
        actor_optimizer.step()
    # Match the reference: update critic normalization from detached imagined X,
    # then form TD(lambda) targets, then minibatch-fit the value function.
    X = torch.stack([value.detach() for value in features])
    critic.norm.update(X)
    with torch.no_grad():
        targets = td_lambda_targets(R.detach(), D.detach(), critic(X), config.gamma, config.lam)
    inputs, labels = X[:-1].flatten(0, 1), targets.flatten()
    value_losses = []
    for _ in range(config.critic_epochs):
        order = torch.randperm(inputs.shape[0], device=inputs.device)
        for indices in torch.tensor_split(order, min(config.critic_minibatches, inputs.shape[0])):
            value_loss = (critic(inputs[indices])-labels[indices]).square().mean()
            critic_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            average_gradients(critic.parameters())
            value_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), config.max_grad_norm)
            if not torch.isfinite(value_norm):
                raise FloatingPointError("Nonfinite Critic gradient; update skipped")
            critic_optimizer.step()
            value_losses.append(value_loss.detach())
    return {"actor_loss": actor_loss.detach(), "critic_loss": torch.stack(value_losses).mean(),
            "actor_grad_norm": norm.detach(), "first_action_grad_norm": first_action_gradient,
            "mean_survival": alive[-1].detach().mean(), "mean_imagined_reward": R.detach().mean(),
            "critic_samples": inputs.shape[0]}
