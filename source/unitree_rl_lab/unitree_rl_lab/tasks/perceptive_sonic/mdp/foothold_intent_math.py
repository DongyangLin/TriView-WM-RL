"""Tensor-only helpers for privileged future-foothold intent."""

from __future__ import annotations
import torch


def remove_zero_force_sigmoid_tail(
    confidence: torch.Tensor, *, force_threshold: float, force_soft_scale: float
) -> torch.Tensor:
    """Map soft-contact confidence at zero force exactly to zero.

    ``sigmoid((|F|-threshold)/scale)`` otherwise has a positive tail in flight;
    normalizing a stance score by that tail would create an airborne reward.
    """
    scale = max(float(force_soft_scale), 0.0001)
    floor = torch.sigmoid(
        torch.full((), -float(force_threshold) / scale, device=confidence.device, dtype=confidence.dtype)
    )
    return ((confidence - floor) / (1.0 - floor)).clamp(0.0, 1.0)
