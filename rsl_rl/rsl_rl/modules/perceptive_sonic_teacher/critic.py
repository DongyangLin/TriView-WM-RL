"""Asymmetric critic for Perceptive SONIC Teacher."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class PerceptiveSonicTeacherCritic(nn.Module):
    """Privileged value network ``V_ψ(o_critic)``.

    Architecture is a placeholder MLP; privileged feature engineering is left to
    the environment observation groups.
    """

    def __init__(
        self,
        num_critic_obs: int,
        hidden_dims: tuple[int, ...] = (256, 256, 256),
        activation: str = "elu",
        **kwargs,
    ):
        super().__init__()
        # TODO: replace placeholder MLP if a richer critic encoder is needed.
        act = resolve_nn_activation(activation)
        layers: list[nn.Module] = [nn.Linear(num_critic_obs, hidden_dims[0]), act]
        for index, hidden_dim in enumerate(hidden_dims):
            if index == len(hidden_dims) - 1:
                layers.append(nn.Linear(hidden_dim, 1))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dims[index + 1]))
                layers.append(resolve_nn_activation(activation))
        self.net = nn.Sequential(*layers)

    def forward(self, critic_observations: torch.Tensor) -> torch.Tensor:
        return self.net(critic_observations)
