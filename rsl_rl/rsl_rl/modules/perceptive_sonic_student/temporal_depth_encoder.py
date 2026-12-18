"""Causal-history depth encoder for the Tok10 Student ablation.

The encoder deliberately preserves the established Student adaptor interface:
it returns one current-time spatial grid ``(B, 16, 64)``.  It differs from
Tok5 only in how that grid is made: each depth frame is CNN-encoded with
shared weights, then each spatial cell attends over its own depth history.
This keeps Teacher token distillation well-defined -- the output can still be
matched directly to the current privileged Teacher terrain tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.perceptive_sonic_teacher.encoder import (
    PerceptiveSonicTeacherSpatialEncoder,
)

# CUDA SDPA kernels can exceed their launch-grid limit for B*N >= 65536.
# Spatial cells are independent sequences, so splitting their batch is exact.
_TEMPORAL_ATTN_BATCH_LIMIT = 16384


class PerceptiveSonicStudentTemporalDepthEncoder(nn.Module):
    """Shared per-frame CNN followed by per-cell temporal self-attention.

    Input is a chronologically ordered ``(B, T, H, W)`` depth history.  The
    latest enhanced frame alone is emitted as ``(B, N, D)`` so the existing
    ProprioQ CrossAttention and ``16 x 64`` DAgger token target stay unchanged.
    """

    def __init__(
        self,
        *,
        depth_shape: tuple[int, int],
        perceptive_dim: int = 64,
        token_grid: tuple[int, int] = (4, 4),
        cnn_strides: tuple[int, int] = (2, 2),
        history_length: int = 10,
        num_heads: int = 4,
        ffn_dim: int = 128,
        activation: str = "SiLU",
    ):
        super().__init__()
        self.history_length = int(history_length)
        self.perceptive_dim = int(perceptive_dim)
        if self.history_length < 2:
            raise ValueError("Temporal depth attention requires at least two frames.")
        if self.perceptive_dim % int(num_heads) != 0:
            raise ValueError(
                f"perceptive_dim={self.perceptive_dim} must divide num_heads={num_heads}."
            )

        # This is intentionally the same spatial CNN/tokenizer used by Tok5,
        # but applied independently to each frame (shared weights).
        self.frame_encoder = PerceptiveSonicTeacherSpatialEncoder(
            height_map_shape=depth_shape,
            perceptive_dim=self.perceptive_dim,
            token_grid=token_grid,
            cnn_strides=cnn_strides,
            in_channels=1,
            use_full_sequence=False,
        )
        self.time_pos_embed = nn.Parameter(
            torch.zeros(1, self.history_length, 1, self.perceptive_dim)
        )
        nn.init.normal_(self.time_pos_embed, std=0.02)

        self.attn_norm = nn.LayerNorm(self.perceptive_dim)
        self.temporal_attn = nn.MultiheadAttention(
            self.perceptive_dim, int(num_heads), batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(self.perceptive_dim)
        act_cls = getattr(nn, activation)
        self.ffn = nn.Sequential(
            nn.Linear(self.perceptive_dim, int(ffn_dim)),
            act_cls(),
            nn.Linear(int(ffn_dim), self.perceptive_dim),
        )

    def forward(self, depth_history: torch.Tensor) -> torch.Tensor:
        """Return latest temporally enhanced spatial tokens ``(B, N, D)``."""
        if depth_history.ndim != 4:
            raise ValueError(
                "Temporal depth encoder expects (B,T,H,W), got "
                f"{tuple(depth_history.shape)}."
            )
        batch, frames, height, width = depth_history.shape
        if frames != self.history_length:
            raise ValueError(
                f"Depth history T={frames} != configured T={self.history_length}."
            )

        # (B,T,H,W) -> per-frame shared CNN -> (B,T,N,D).
        frame_tokens = self.frame_encoder(
            depth_history.reshape(batch * frames, height, width)
        ).reshape(batch, frames, -1, self.perceptive_dim)
        frame_tokens = frame_tokens + self.time_pos_embed.to(dtype=frame_tokens.dtype)

        # Each spatial cell is an independent length-T sequence.  This avoids
        # an unnecessary 160-token global attention while preserving temporal
        # identity of each projected image region.
        tokens_by_cell = frame_tokens.permute(0, 2, 1, 3).reshape(
            batch * frame_tokens.shape[2], frames, self.perceptive_dim
        )
        attn_in = self.attn_norm(tokens_by_cell)
        attn_out = torch.cat(
            [self.temporal_attn(chunk, chunk, chunk, need_weights=False)[0]
             for chunk in attn_in.split(_TEMPORAL_ATTN_BATCH_LIMIT, dim=0)],
            dim=0,
        )
        temporal = tokens_by_cell + attn_out
        temporal = temporal + self.ffn(self.ffn_norm(temporal))
        return temporal[:, -1].reshape(batch, frame_tokens.shape[2], self.perceptive_dim)
