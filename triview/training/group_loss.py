"""Direct and paired losses on grouped normal impulses, before physical activation."""

import torch
from torch.nn import functional as F

from triview.rssm.contact_decoder import encode_impulse

STRATA = ("support", "side")


def supervised_impulse(prediction, labels, valid):
    if labels is None:
        raise ValueError("Missing final Newton group impulses")
    truth = labels.detach().flatten(0, 1).index_select(-1, prediction.group_ids)
    loaded = truth > 0
    active = valid.flatten()[:, None]
    use = active & prediction.visible
    errors = F.smooth_l1_loss(prediction.raw, encode_impulse(truth), reduction="none")
    # Reduce by group first so the stratification matrix stays small and fixed under graph capture.
    layers = torch.stack((use & ~loaded, use & loaded), -1)
    families = (prediction.strata[:, None] == torch.arange(len(STRATA), device=truth.device)).float().T
    counts = families @ layers.sum(0).float()
    sums = families @ torch.where(layers, errors[..., None], 0.0).sum(0)
    loss = (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    metrics = {
        "dynamics/impulse_loss": loss.detach(),
        "impulse/missing": (active & loaded & ~prediction.visible).sum(),
        "impulse/loaded": (active & loaded).sum(),
        "impulse/absolute_error": torch.where(active, (prediction.impulse.detach() - truth).abs(), 0.0).sum(),
        "impulse/groups": active.sum() * truth.shape[-1],
    }
    for i, name in enumerate(STRATA):
        for j, suffix in enumerate(("empty", "loaded")):
            metrics[f"impulse/{name}/{suffix}/sum"] = sums[i, j].detach()
            metrics[f"impulse/{name}/{suffix}/count"] = counts[i, j]
    return loss, metrics


def impulse_response(prediction, pairs, keep):
    truth = pairs["impulses"].detach().index_select(-1, prediction.group_ids)
    visible = torch.stack(prediction.visible.chunk(2), 1)
    keep = keep & pairs["impulse_valid"]
    missing = ((truth > 0) & ~visible).any(1)
    use = keep[:, None] & visible.any(1) & ~missing

    def difference(x):
        a, b = x.chunk(2)
        return a - b

    raw = torch.where(prediction.visible, prediction.raw, 0.0)
    target = encode_impulse(truth)
    errors = F.smooth_l1_loss(difference(raw), target[:, 0] - target[:, 1], reduction="none")
    numerator = (torch.where(use, errors, 0.0).sum(-1) / use.sum(-1).clamp_min(1)).sum()
    with torch.no_grad():
        a, b = (truth > 0).unbind(1)
        metrics = dict(
            missing=(missing & keep[:, None]).sum(),
            sustained=(use & a & b).sum(),
            appeared=(use & a & ~b).sum(),
            disappeared=(use & ~a & b).sum(),
            unloaded=(use & ~a & ~b).sum(),
        )
        delta = difference(prediction.impulse)
        reference = truth[:, 0] - truth[:, 1]
        xy = difference(prediction.force[..., :2])
        force = pairs["normal_xy"][:, 0] - pairs["normal_xy"][:, 1]
        for name, pred, actual, mask in (
            ("delta_j", delta[..., None], reference[..., None], use),
            ("delta_fxy", xy, force, keep[:, None].expand_as(xy[..., 0])),
        ):
            informative = mask & (actual.norm(dim=-1) > 1.0e-6)
            metrics[name + "_mae"] = torch.where(
                mask, (pred - actual).norm(dim=-1), 0.0
            ).sum() / mask.sum().clamp_min(1)
            metrics[name + "_direction"] = (
                (pred * actual).sum(-1).gt(0) & informative
            ).sum() / informative.sum().clamp_min(1)
            metrics[name + "_signals"] = informative.sum()
    return numerator, use.any(-1).sum(), metrics
