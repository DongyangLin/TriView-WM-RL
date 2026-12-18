"""Zero-initialized terrain FiLM for a pretrained SONIC decoder hidden layer."""

from __future__ import annotations

import torch
import torch.nn as nn


class ZeroInitTerrainFiLM(nn.Module):
    """Apply ``(1 + gamma(c)) * h + beta(c)`` without changing the initial h."""

    def __init__(self, context_dim: int, hidden_dim: int):
        super().__init__()
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        if self.context_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("FiLM context and hidden dimensions must be positive")
        self.affine = nn.Linear(self.context_dim, 2 * self.hidden_dim)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, hidden: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if hidden.shape[-1] != self.hidden_dim:
            raise ValueError(f"FiLM hidden dim {hidden.shape[-1]} != {self.hidden_dim}")
        if context.ndim != 2 or context.shape != (hidden.shape[0], self.context_dim):
            raise ValueError(
                f"FiLM context must be (B,{self.context_dim}), got {tuple(context.shape)}"
            )
        gamma, beta = self.affine(context).chunk(2, dim=-1)
        while gamma.ndim < hidden.ndim:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return (1.0 + gamma) * hidden + beta
