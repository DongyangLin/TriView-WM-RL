"""Residual constraints for G1 motion tracking."""

from collections.abc import Sequence

import torch


def compute_flat_mask(frame: torch.Tensor, variance_threshold: float = 1.0e-4) -> torch.Tensor:
    """Return one weight per flattened height scan. Ignore invalid rays."""
    valid = torch.isfinite(frame)
    count = valid.sum(dim=-1).clamp_min(1)
    values = torch.where(valid, frame, torch.zeros_like(frame))
    mean = values.sum(dim=-1) / count
    var = torch.where(valid, (frame - mean.unsqueeze(-1)).square(), 0.0).sum(dim=-1) / count
    return (valid.any(dim=-1) & (var < variance_threshold)).to(values.dtype).unsqueeze(-1)


def flat_identity_loss(delta_h: torch.Tensor, flat_mask: torch.Tensor) -> torch.Tensor:
    """Average squared joint norms over flat samples only."""
    mask = flat_mask.reshape(-1).bool()
    selected = torch.where(mask[:, None], delta_h.flatten(1), 0.)
    return selected.square().sum() / mask.sum().clamp_min(1)


def upper_waist_residual_magnitude_loss(
    delta: torch.Tensor,
    active_indices: Sequence[int] | torch.Tensor | None,
) -> torch.Tensor:
    """Always-on ``mean(Δ²)`` over waist ∪ upper-body *active* residual dims.

    Indices are into the policy residual axis (``delta_a_active_joint_names`` /
    articulation order), not SDK joint order. Empty / ``None`` indices → 0.
    """
    if active_indices is None:
        return delta.new_zeros(())
    flat = delta.reshape(delta.shape[0], -1)
    if isinstance(active_indices, torch.Tensor):
        idx = active_indices.long().reshape(-1)
        if idx.numel() == 0:
            return flat.new_zeros(())
        if int(idx.max().item()) >= flat.shape[-1] or int(idx.min().item()) < 0:
            raise ValueError(
                f"upper_waist_residual_magnitude indices out of range for "
                f"residual dim={flat.shape[-1]}: {idx.tolist()}"
            )
        return flat.index_select(-1, idx.to(device=flat.device)).pow(2).mean()
    idx_list = [int(i) for i in active_indices]
    if not idx_list:
        return flat.new_zeros(())
    if min(idx_list) < 0 or max(idx_list) >= flat.shape[-1]:
        raise ValueError(
            f"upper_waist_residual_magnitude indices out of range for "
            f"residual dim={flat.shape[-1]}: {idx_list}"
        )
    return flat[:, idx_list].pow(2).mean()
