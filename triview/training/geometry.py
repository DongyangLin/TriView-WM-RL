# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Privileged height-map representation for the world model.

The runner supplies scanner grids; this module never reads simulation sensors.
The encoder/decoder are trained only by reconstruction. World-model targets must
be re-encoded after that update, rather than taken from collection-time latents.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GeometryConfig:
    # Required: runner must resolve scanner point ordering before reshaping.
    height_shape: tuple[int, int]
    latent_channels: int = 16
    latent_shape: tuple[int, int] = (4, 4)
    edge_weight: float = 1.0

    def __post_init__(self):
        if len(self.height_shape) != 2 or min(self.height_shape) < 2:
            raise ValueError("height_shape must contain two dimensions >= 2")
        if len(self.latent_shape) != 2 or min(self.latent_shape) < 1:
            raise ValueError("latent_shape must contain two positive dimensions")
        if self.latent_channels < 1 or self.edge_weight < 0:
            raise ValueError("latent_channels must be positive and edge_weight nonnegative")


def geometry_reconstruction_loss(
    prediction: torch.Tensor, target: torch.Tensor, edge_weight: float = 1.0
) -> dict[str, torch.Tensor]:
    """Height MSE plus weighted adjacent-height-difference MSE on both axes.

    Targets are detached; only encoder/decoder parameters receive AE gradients.
    """
    if prediction.shape != target.shape or target.ndim < 3 or min(target.shape[-2:]) < 2:
        raise ValueError("Expected matching (..., H, W) grids with H,W >= 2")
    if edge_weight < 0:
        raise ValueError("edge_weight must be nonnegative")
    target = target.detach()
    height = F.mse_loss(prediction, target)
    edge = sum(
        F.mse_loss(torch.diff(prediction, dim=axis), torch.diff(target, dim=axis))
        for axis in (-2, -1)
    )
    return {"loss": height + edge_weight * edge, "height_mse": height, "edge_mse": edge}


class GeometryAutoencoder(nn.Module):
    """Two trainable networks; spatial latent defaults to (..., 16, 4, 4).

    Height input/output: (..., H, W), allowing both batched and temporal data.
    No running normalization or dropout: freshly encoded targets are stable
    while encoder parameters remain fixed during WM and actor updates.
    """

    def __init__(self, config: GeometryConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(config.latent_shape),
            nn.Conv2d(64, config.latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(config.latent_channels, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        return (self.config.latent_channels, *self.config.latent_shape)

    def encode(self, height: torch.Tensor) -> torch.Tensor:
        if height.ndim < 3 or tuple(height.shape[-2:]) != self.config.height_shape:
            raise ValueError(f"Expected (..., {self.config.height_shape}) height grid")
        latent = self.encoder(height.reshape(-1, 1, *self.config.height_shape))
        return latent.reshape(*height.shape[:-2], *self.latent_shape)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim < 4 or tuple(latent.shape[-3:]) != self.latent_shape:
            raise ValueError(f"Expected (..., {self.latent_shape}) geometry latent")
        features = self.decoder(latent.reshape(-1, *self.latent_shape))
        height = F.interpolate(features, size=self.config.height_shape, mode="bilinear", align_corners=False)
        return height.reshape(*latent.shape[:-3], *self.config.height_shape)

    def forward(self, height: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(height))

    def reconstruction_loss(self, height: torch.Tensor) -> dict[str, torch.Tensor]:
        return geometry_reconstruction_loss(self(height.detach()), height, self.config.edge_weight)

    @torch.no_grad()
    def reencode_transitions(
        self, height: torch.Tensor, next_height: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Call AFTER the AE optimizer step, for both ends of real transitions.

        Terminal next_height must be captured before auto-reset by the runner.
        Neither returned target retains an encoder graph. No latent cache or
        replay representation survives an encoder update.
        """
        if height.shape != next_height.shape:
            raise ValueError("Transition height grids must have matching shapes")
        return self.encode(height), self.encode(next_height)
