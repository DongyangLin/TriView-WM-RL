"""Masked per-time path-height regression (no maximum target or output)."""
import torch


def path_height_prediction_loss(pred, packed_target):
    """pred=(B,2,K), packed=(B,4*K); labels/validity never receive gradients.

    Each foot retains all four time samples independently.
    """
    if pred.ndim != 3 or pred.shape[1] != 2:
        raise ValueError("Path prediction must be (B,2,K)")
    b, _, k = pred.shape
    if packed_target.shape != (b, 4 * k):
        raise ValueError(f"Expected packed path labels {(b, 4 * k)}, got {packed_target.shape}")
    target, mask = packed_target.detach().split(2 * k, dim=-1)
    target, mask = target.reshape_as(pred), mask.reshape_as(pred)
    valid = (mask > 0.5) & torch.isfinite(target)
    # Mask before subtract/square so invalid NaNs cannot poison loss/backward.
    error = torch.where(valid, pred, 0.0) - torch.where(valid, target, 0.0)
    denom = valid.sum().clamp_min(1)
    loss = error.square().sum() / denom
    with torch.no_grad():
        complete = valid.all(-1)
        stats = {
            "path_height_valid_fraction": valid.float().mean(),
            "path_height_mae": error.abs().sum() / denom,
            "path_height_complete_fraction": complete.float().mean(),
        }
    return loss, stats
