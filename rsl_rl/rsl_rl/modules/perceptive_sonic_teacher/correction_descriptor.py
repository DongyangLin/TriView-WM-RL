"""Correction Descriptor layout + Huber loss for SimpleHier z_intent decoder.

Env-side ``kb_correction_descriptor_foot_only`` must emit this exact layout.
The decoder reconstructs future Phase-A sole corrections — never height maps.
"""

from __future__ import annotations

import torch

# Layout (44-D):
#   [0:6]   next-TD sole repair L/R xyz (heading)
#   [6:7]   common elevation demand
#   [7:13]  L/R [flight, u, phase_valid]
#   [13:43] future sole correction curve at u∈{0,.25,.5,.75,1} (5×2×3)
#   [43:44] quality weight = tcrs_valid * kb_confidence
CORRECTION_U_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
CORRECTION_DESCRIPTOR_DIM = 6 + 1 + 6 + 5 * 2 * 3 + 1  # 44
CORRECTION_CURVE_START = 13
CORRECTION_CURVE_DIM = 5 * 2 * 3  # 30
CORRECTION_QUALITY_IDX = 43


def correction_descriptor_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    delta: float = 0.05,
) -> torch.Tensor:
    """Masked Huber over Correction Descriptor dims (excludes quality channel).

    Per-element weights:
    - TD / elev / event: ``quality``
    - curve L/R blocks: ``quality * phase_valid_{L/R}``
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"correction descriptor shape mismatch: pred={tuple(pred.shape)} "
            f"target={tuple(target.shape)}"
        )
    if pred.shape[-1] != CORRECTION_DESCRIPTOR_DIM:
        raise ValueError(
            f"expected correction descriptor dim {CORRECTION_DESCRIPTOR_DIM}, "
            f"got {pred.shape[-1]}"
        )
    quality = target[..., CORRECTION_QUALITY_IDX].clamp(0.0, 1.0)
    phase_l = target[..., 9].clamp(0.0, 1.0)
    phase_r = target[..., 12].clamp(0.0, 1.0)
    weight = torch.zeros_like(pred)
    weight[..., 0:13] = quality[..., None]
    for k in range(len(CORRECTION_U_GRID)):
        base = CORRECTION_CURVE_START + k * 6
        weight[..., base : base + 3] = (quality * phase_l)[..., None]
        weight[..., base + 3 : base + 6] = (quality * phase_r)[..., None]
    err = pred[..., :CORRECTION_QUALITY_IDX] - target[..., :CORRECTION_QUALITY_IDX]
    w = weight[..., :CORRECTION_QUALITY_IDX]
    abs_err = err.abs()
    huber = torch.where(
        abs_err <= float(delta),
        0.5 * err.square() / float(delta),
        abs_err - 0.5 * float(delta),
    )
    denom = w.sum().clamp_min(1.0)
    return (huber * w).sum() / denom
