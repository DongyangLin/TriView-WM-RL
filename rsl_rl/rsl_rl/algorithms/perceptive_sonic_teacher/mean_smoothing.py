"""On-policy adjacent-observation mean smoothing; no sampled-action targets.

Inputs are in ActionManager command units (before joint-action scale/offset),
not radians/second. Both endpoints use current parameters and receive gradients.
"""
from __future__ import annotations

import torch


class TemporalMeanPairs:
    """Small metadata only; observations are indexed from existing PPO storage.

    Drop the first observation of every rollout, rather than retaining a second
    observation history. For a 24-step rollout this retains at most 23/24 pairs.
    Identity is (dataset motion id, clip start, playback step), captured PRE-step.
    """

    def __init__(self, storage):
        shape = (storage.num_transitions_per_env, storage.num_envs)
        device = storage.observations.device
        self.identity = torch.zeros(*shape, 3, dtype=torch.long, device=device)
        self.speed = torch.zeros(*shape, device=device)
        self.include = torch.ones(*shape, dtype=torch.bool, device=device)

    def record(self, step, infos):
        identity = infos.get("mean_smoothing_identity")
        speed = infos.get("mean_smoothing_ref_speed")
        if not torch.is_tensor(identity) or not torch.is_tensor(speed):
            raise RuntimeError("Mean smoothing requires PRE-step motion identity and reference speed labels")
        if identity.shape != self.identity[step].shape or speed.shape != self.speed[step].shape:
            raise ValueError("Mean smoothing rollout label shape mismatch")
        self.identity[step].copy_(identity.detach())
        self.speed[step].copy_(speed.detach())
        include = infos.get("mean_smoothing_train_include")
        self.include[step].fill_(True)
        if include is not None:
            self.include[step].copy_(include.detach().bool().reshape_as(self.include[step]))

    def batch(self, storage, indices, max_ref_speed):
        n = storage.num_envs
        previous = (indices - n).clamp_min(0)
        identity = self.identity.flatten(0, 1)
        same_clip = (identity[indices, :2] == identity[previous, :2]).all(-1)
        consecutive = identity[indices, 2] == identity[previous, 2] + 1
        include = self.include.flatten()
        valid = ((indices >= n) & same_clip & consecutive & include[indices] & include[previous]
                 & ~storage.dones.reshape(-1)[previous].bool())
        speed = self.speed.flatten()[indices]
        valid &= torch.isfinite(speed)
        gate = speed < max_ref_speed  # instantaneous CURRENT reference XY; not robot velocity/EMA
        return storage.observations.flatten(0, 1)[previous], valid, gate


def composed_mean(actor, output):
    """Differentiable equivalent of delta-a execution (execution helper is no_grad)."""
    if actor.residual_mode != "delta_a":
        raise ValueError("Mean smoothing currently supports joint-space delta_a only")
    return output["a_sonic"].detach() + actor.residual_scale * actor.expand_delta_a(output["action_mean"])


def mean_smoothing_loss(current_residual, previous_residual, current_command, previous_command,
                        valid, low_ref_gate, residual_coef, command_coef):
    """Mean over joints, then valid pairs; low-speed gate keeps its occupancy weight.

    No dt division, std denominator, stop-gradient mean target, or sampled action.
    Returns graph-connected zero when no valid pair exists.
    """
    valid = valid.reshape(-1).bool()
    gate = low_ref_gate.reshape(-1).bool()
    residual_sq = (current_residual - previous_residual).square().mean(-1)
    command_sq = (current_command - previous_command).square().mean(-1)
    denom = valid.sum().clamp_min(1)
    residual = torch.where(valid & gate, residual_sq, 0.0).sum() / denom
    command = torch.where(valid, command_sq, 0.0).sum() / denom
    total = residual_coef * residual + command_coef * command
    return total, {
        "mean_smoothing_residual": residual,
        "mean_smoothing_command": command,
        "mean_smoothing_weighted": total,
        "mean_smoothing_valid_fraction": valid.float().mean(),
        "mean_smoothing_low_ref_fraction": (valid & gate).sum() / denom,
    }


def gradient_comparison(aux_loss, surrogate_loss, parameters):
    """Diagnostic only, no .grad mutation; rank-local first minibatch, not DDP global."""
    params = [p for p in parameters if p.requires_grad]
    aux = torch.autograd.grad(aux_loss, params, retain_graph=True, allow_unused=True)
    ppo = torch.autograd.grad(surrogate_loss, params, retain_graph=True, allow_unused=True)
    zero = aux_loss.detach().new_zeros(())
    norm_a = sum((g.detach().float().square().sum() for g in aux if g is not None), zero).sqrt()
    norm_p = sum((g.detach().float().square().sum() for g in ppo if g is not None), zero).sqrt()
    dot = sum(((a.detach().float() * p.detach().float()).sum()
               for a, p in zip(aux, ppo) if a is not None and p is not None), zero)
    return {
        "mean_smoothing_grad_norm": norm_a.item(),
        "mean_smoothing_surrogate_grad_norm": norm_p.item(),
        "mean_smoothing_grad_ratio": (norm_a / norm_p.clamp_min(1e-12)).item(),
        "mean_smoothing_grad_cosine": (dot / (norm_a * norm_p).clamp_min(1e-12)).item(),
    }
