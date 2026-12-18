"""Next-step dynamics prediction losses for the shared-FSQ Teacher latent.

Targets are privileged next-step quantities (not fed to the actor mean path):
- proprioception frame (MSE regression)
- left/right foot contact as binary classification (BCEWithLogits)
- left/right sole scanner patches (MSE regression)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _mean_masked(values: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """Mean of per-sample ``values`` (B,), optionally masked by ``valid`` (B,)."""
    if valid is None:
        return values.mean()
    w = valid.reshape(-1).float()
    denom = w.sum().clamp_min(1.0)
    return (values * w).sum() / denom


def proprio_prediction_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE over the next proprioception frame."""
    if pred.shape != target.shape:
        raise ValueError(
            f"proprio pred/target shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    per = (pred - target).square().reshape(pred.shape[0], -1).mean(dim=-1)
    return _mean_masked(per, valid)


def contact_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary contact classification for left/right feet.

    ``logits`` / ``target`` are ``(B, 2)``; targets in ``{0, 1}``.
    Uses ``binary_cross_entropy_with_logits`` (not MSE regression).
    """
    if logits.shape != target.shape:
        raise ValueError(
            f"contact logits/target shape mismatch: {tuple(logits.shape)} vs {tuple(target.shape)}"
        )
    if logits.shape[-1] != 2:
        raise ValueError(f"expected contact dim 2 (L,R), got {logits.shape[-1]}")
    per = F.binary_cross_entropy_with_logits(
        logits, target.float().clamp(0.0, 1.0), reduction="none"
    ).mean(dim=-1)
    return _mean_masked(per, valid)


def foot_patch_prediction_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE over concatenated left/right sole scanner patches."""
    if pred.shape != target.shape:
        raise ValueError(
            f"foot_patch pred/target shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    per = (pred - target).square().reshape(pred.shape[0], -1).mean(dim=-1)
    return _mean_masked(per, valid)


def extract_proprio_latest_frame(
    proprio_seq: torch.Tensor,
    *,
    sequence_length: int,
    proprio_term_dims: tuple[int, ...] = (3, 29, 29, 29, 3),
) -> torch.Tensor:
    """Newest proprio frame from Isaac term-major flat history.

    Layout: ``[ang_hist | jp_hist | jv_hist | act_hist | grav_hist]`` where each
    hist is ``(T · d_term)`` with time-major packing inside the term.
    """
    if proprio_seq.ndim == 3:
        return proprio_seq[:, -1].reshape(proprio_seq.shape[0], -1)
    flat = proprio_seq.reshape(proprio_seq.shape[0], -1)
    t = int(sequence_length)
    dims = tuple(int(d) for d in proprio_term_dims)
    frame_dim = int(sum(dims))
    if flat.shape[-1] == frame_dim:
        return flat
    expected = t * frame_dim
    if flat.shape[-1] != expected:
        raise ValueError(
            f"Cannot extract proprio frame: flat={flat.shape[-1]}, "
            f"expected {frame_dim} or {expected} (T={t}, terms={dims})."
        )
    pieces: list[torch.Tensor] = []
    offset = 0
    for d in dims:
        block = flat[:, offset : offset + t * d].reshape(-1, t, d)
        pieces.append(block[:, -1])
        offset += t * d
    return torch.cat(pieces, dim=-1)
