"""One-control-step state prediction, masking reset/discontinuous transitions.

Legacy heads do not use action conditioning; the opt-in dynamics variant does.
Labels are detached privileged training data;
they must never enter the actor's fused input. Each task averages independently.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

PATH_DIM = 16
STATE_DIM = 260
PACKED_DIM = PATH_DIM + 2 * STATE_DIM + 3  # 539


def transition_validity(current, following, dones):
    """Reject reset, seek, motion switch and non-consecutive control steps."""
    if current.shape != following.shape or current.shape[-1] not in (PACKED_DIM, 571):
        raise ValueError("Expected matching 539-D legacy or 571-D physical-state labels")
    a, b = current.detach()[..., -3:], following.detach()[..., -3:]
    return (~dones.reshape(-1).bool() & torch.isfinite(a).all(-1)
            & torch.isfinite(b).all(-1) & (a[:, 0] == b[:, 0])
            & (b[:, 1] == a[:, 1] + 1) & (a[:, 2] == b[:, 2])
            & (current.detach()[:, PATH_DIM + STATE_DIM:PATH_DIM + 2*STATE_DIM] > .5).any(-1))


def _mean(values, valid):
    return torch.where(valid, values, 0.0).sum() / valid.sum().clamp_min(1)


def path_state_prediction_loss(predictions, following, current, transition_valid, *,
                               contact_transition_weight=1.0):
    """Return independently normalized losses and persistence/transition probes.

    Packed current/following both include 16 current-reference path labels.
    Only state values in following are future supervision; path supervision
    must continue to use current[:16]. All heights preserve the env's units.
    """
    if not math.isfinite(contact_transition_weight) or contact_transition_weight < 1.0:
        raise ValueError("contact_transition_weight must be finite and >= 1")
    if current.shape != following.shape or current.shape[-1] not in (PACKED_DIM, 571):
        raise ValueError("Expected matching 539-D legacy or 571-D physical-state labels")
    target = following.detach()[:, PATH_DIM:PATH_DIM + STATE_DIM]
    previous = current.detach()[:, PATH_DIM:PATH_DIM + STATE_DIM]
    valid = following.detach()[:, PATH_DIM + STATE_DIM:PATH_DIM + 2*STATE_DIM] > 0.5
    old_valid = current.detach()[:, PATH_DIM + STATE_DIM:PATH_DIM + 2*STATE_DIM] > 0.5
    valid &= torch.isfinite(target) & transition_valid.detach().reshape(-1, 1).bool()
    old_valid &= torch.isfinite(previous)
    losses, stats = {}, {}
    sections = {"sole_height": (0, 2, 0.1), "contact_logits": (2, 4, 1.0),
                "height_scan": (4, 260, 1.0)}
    for name, (start, stop, scale) in sections.items():
        pred = predictions[name]
        if pred.shape != target[:, start:stop].shape:
            raise ValueError(f"Wrong {name} prediction shape: {pred.shape}")
        mask = valid[:, start:stop]
        p = torch.where(mask, pred, 0.0)
        y = torch.where(mask, target[:, start:stop], 0.0)
        if name == "contact_logits":
            mask = mask & (y >= 0) & (y <= 1)
            y = torch.where(mask, y, 0.0)
            # Weight each foot independently; require valid endpoints for weighting.
            old = previous[:, start:stop]
            common = mask & old_valid[:, start:stop] & (old >= 0) & (old <= 1)
            changed = common & ((old > 0.5) != (y > 0.5))
            weights = mask.float() * (1.0 + (contact_transition_weight - 1.0) * changed.float())
            bce = F.binary_cross_entropy_with_logits(p, y, reduction="none")
            losses[name] = (bce * weights).sum() / weights.sum().clamp_min(1.0)
        else:
            losses[name] = _mean((p - y).square(), mask)
        with torch.no_grad():
            stats[f"next_{name}_valid_fraction"] = mask.float().mean()
            common = mask & old_valid[:, start:stop]
            old = torch.where(common, previous[:, start:stop], 0.0)
            if name == "contact_logits":
                guess, truth = p >= 0, y > 0.5
                common &= (old >= 0) & (old <= 1)
                changed = common & ((old > 0.5) != truth)
                touchdown = changed & truth
                liftoff = changed & ~truth
                stable = common & ~changed
                tp = (mask & guess & truth).sum().float()
                fp = (mask & guess & ~truth).sum().float()
                fn = (mask & ~guess & truth).sum().float()
                stats.update({
                    "next_contact_touchdown_accuracy": _mean((guess == truth).float(), touchdown),
                    "next_contact_liftoff_accuracy": _mean((guess == truth).float(), liftoff),
                    "next_contact_stable_false_flip_rate": _mean((guess != truth).float(), stable),
                    "next_contact_transition_loss_fraction": (bce * weights * changed).sum() / (bce * weights).sum().clamp_min(1e-8),
                    "next_contact_precision": tp / (tp + fp).clamp_min(1),
                    "next_contact_recall": tp / (tp + fn).clamp_min(1),
                    "next_contact_f1": 2 * tp / (2 * tp + fp + fn).clamp_min(1),
                    "next_contact_accuracy": _mean((guess == truth).float(), mask),
                    "next_contact_persistence_accuracy": _mean(((old > .5) == truth).float(), common),
                    "next_contact_transition_accuracy": _mean((guess == truth).float(), changed),
                    "next_contact_transition_fraction": changed.sum() / common.sum().clamp_min(1),
                })
            else:
                error = (p - y).square()
                baseline = (old - y).square()
                changed = common & ((old - y).abs() * scale > 0.005)
                stats[f"next_{name}_rmse_m"] = _mean(error, mask).sqrt() * scale
                stats[f"next_{name}_persistence_rmse_m"] = _mean(baseline, common).sqrt() * scale
                stats[f"next_{name}_changed_rmse_m"] = _mean(error, changed).sqrt() * scale
                stats[f"next_{name}_changed_fraction"] = changed.sum() / common.sum().clamp_min(1)
                stats[f"next_{name}_mse_gain_vs_persistence_m2"] = _mean(baseline - error, common) * scale ** 2
    stats["next_state_transition_valid_fraction"] = transition_valid.detach().float().mean()
    return losses, stats
