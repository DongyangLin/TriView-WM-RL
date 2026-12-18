"""Pure RSI start-frame sampling for episode-horizon windows (no Isaac deps)."""

from __future__ import annotations
import torch


def sample_episode_horizon_start_frames(
    totals: torch.Tensor, horizon: int, *, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Discrete RSI starts: long clips ``U{0,...,T-H}``, short clips ``0``.

    Args:
        totals: per-env clip lengths in frames ``T_clip``.
        horizon: episode horizon in frames ``H`` (usually ``episode_length_s / dt``).

    Returns:
        Start frame indices with the same shape as ``totals``. When
        ``T_clip <= H`` the start is always 0 so the full clip plays; when
        ``T_clip > H`` the start is uniform over ``{0, 1, ..., T_clip - H}`` so
        the episode window ``[t0, t0+H]`` stays inside the clip.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    totals_i = totals.to(dtype=torch.long)
    max_start = (totals_i - int(horizon)).clamp(min=0)
    u = torch.rand(totals_i.shape, device=totals_i.device, dtype=torch.float32, generator=generator)
    return torch.floor(u * (max_start.to(dtype=torch.float32) + 1.0)).to(dtype=torch.int32)
