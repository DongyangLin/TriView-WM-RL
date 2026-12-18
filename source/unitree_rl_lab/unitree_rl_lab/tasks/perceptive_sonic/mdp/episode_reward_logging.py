"""Episode reward TB aggregation helpers (no Isaac / omni imports)."""

from __future__ import annotations
import torch


def lived_episode_reward_rates(
    episode_sums: torch.Tensor,
    lived_steps: torch.Tensor,
    *,
    step_dt: float,
    max_episode_length_s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-env reward rates under lived-time vs Isaac max-length norms.

    Isaac Lab's default ``Episode_Reward`` is ``mean(sum) / max_episode_length_s``.
    With ``motion_time_out`` (and other early resets) that systematically under-
    reports term density because many episodes never fill the configured horizon.

    Returns:
        lived_rate: ``mean(sum_i / lived_s_i)`` — primary TB口径
        max_norm_rate: ``mean(sum) / max_episode_length_s`` — legacy Isaac口径
        mean_lived_s: mean lived episode length in seconds
    """
    if episode_sums.ndim != 1:
        raise ValueError(f"episode_sums must be 1-D, got {tuple(episode_sums.shape)}")
    if lived_steps.shape != episode_sums.shape:
        raise ValueError(
            f"lived_steps shape {tuple(lived_steps.shape)} != episode_sums shape {tuple(episode_sums.shape)}"
        )
    dt = float(step_dt)
    max_s = float(max_episode_length_s)
    if dt <= 0.0 or max_s <= 0.0:
        raise ValueError("step_dt and max_episode_length_s must be positive")
    lived_s = lived_steps.to(dtype=torch.float32) * dt
    lived_s = torch.clamp(lived_s, min=dt)
    lived_rate = torch.mean(episode_sums / lived_s)
    max_norm_rate = torch.mean(episode_sums) / max_s
    return (lived_rate, max_norm_rate, torch.mean(lived_s))
