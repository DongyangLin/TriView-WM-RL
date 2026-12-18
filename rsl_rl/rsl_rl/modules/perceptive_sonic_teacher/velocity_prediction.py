"""Privileged body-frame root-velocity supervision of the proprio latent."""
import torch
import torch.nn.functional as F


def proprio_velocity_prediction_loss(pred, target):
    """Unscaled vx/vy/vz in m/s; average MSE over samples and components."""
    if pred.ndim != 2 or pred.shape[-1] != 3 or target.shape != pred.shape:
        raise ValueError("Velocity prediction and target must both be [batch, 3]")
    target = target.detach()
    if not torch.isfinite(target).all():
        raise ValueError("Non-finite privileged root velocity target")
    loss = F.mse_loss(pred, target)
    error = (pred - target).detach()
    stats = {"proprio_velocity_rmse_m_s": error.square().mean().sqrt()}
    for i, axis in enumerate("xyz"):
        stats[f"proprio_velocity_{axis}_rmse_m_s"] = error[:, i].square().mean().sqrt()
    return loss, stats
