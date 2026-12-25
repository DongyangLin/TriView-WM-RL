# SPDX-License-Identifier: Apache-2.0

"""Rewards evaluated from the predicted physical sensor readings."""

import torch
from triview.training.device_constants import indices_like, values_like

from triview.training.compact_task import with_gradient

from .kernels import gated_sum, sanitize_nonfinite


def stumble_score(forces, ratio, minimum, *, smooth, weight=None):
    """Weight the per-foot event and its straight-through force derivative identically."""
    xy = forces[..., :2].norm(dim=-1)
    margin = xy - ratio * forces[..., 2].abs()
    hard = ((margin > 0.) & (xy > minimum)).to(xy)
    if weight is not None:
        weight = weight.detach()
        hard = hard * weight
    if not smooth:
        return hard.sum(-1)
    proxy = torch.sigmoid(margin / 5.) * torch.sigmoid((xy - minimum) / 5.)
    if weight is not None:
        proxy = proxy * weight
    return with_gradient(hard.sum(-1), proxy.sum(-1))


class PhysicsRewardModel:
    names = ("undesired_contacts", "feet_acc", "foot_stumble", "foot_slip")

    def __init__(self, reward_manager, step_dt, terrain_names):
        self.terms = tuple(reward_manager.get_term_cfg(name) for name in self.names)
        self.step_dt = step_dt
        self.terrain_names = terrain_names

    def stumble_thresholds(self, terrain):
        params = self.terms[2].params
        ratio = torch.full_like(terrain[..., :1], params["ratio"])
        for name, override in params.get("terrain_ratio_overrides", {}).items():
            if name in self.terrain_names:
                selected = terrain[..., 1 + self.terrain_names.index(name), None] > 0.5
                ratio = torch.where(selected, override, ratio)
        return ratio, params["min_xy_force"]

    def __call__(self, bodies, foot_body_ids, foot_forces, peak_contacts, ankle_acceleration, terrain, *, smooth, stumble_weight=None, support_norm=None):
        undesired, accel, _, slip = self.terms
        contact_threshold = undesired.params["threshold"]
        peak_contacts = peak_contacts.clamp_min(0.0)
        illegal = (peak_contacts > contact_threshold).to(peak_contacts)
        if smooth:
            illegal = with_gradient(illegal, torch.sigmoid((peak_contacts - contact_threshold) / 5.0))
        illegal = illegal.sum(-1)

        level = terrain[..., 0].clamp(0.0, 1.0)
        acceleration = ankle_acceleration.square().sum(-1) * (1.0 - accel.params["cost_atten_alpha"] * level).clamp_min(0.0)

        forces = sanitize_nonfinite(foot_forces, nan=0.0, posinf=1e6, neginf=-1e6)
        norm = forces.norm(dim=-1) if support_norm is None else sanitize_nonfinite(support_norm, nan=0.0, posinf=1e6, neginf=0.0)
        collision = stumble_score(forces, *self.stumble_thresholds(terrain), smooth=smooth, weight=stumble_weight)

        force_threshold = slip.params["force_threshold"]
        stance = (norm > force_threshold).to(norm)
        velocities = sanitize_nonfinite(bodies.linear_velocity[..., indices_like(foot_forces, foot_body_ids), :2], nan=0.0, posinf=1000.0, neginf=-1000.0)
        per_foot = 0.5 * velocities.square().sum(-1).clamp_max(1e6) / max(slip.params["sigma_s"] ** 2, 1e-12)
        hard_slip = gated_sum(per_foot, stance, max_penalty=slip.params["max_penalty"])
        if smooth:
            soft_stance = torch.sigmoid((norm - force_threshold) / 5.0)
            soft_slip = gated_sum(per_foot, soft_stance, max_penalty=slip.params["max_penalty"])
            hard_slip = with_gradient(hard_slip, soft_slip)
        components = torch.stack((illegal, acceleration, collision, hard_slip), -1)
        return components * values_like(components, [term.weight * self.step_dt for term in self.terms])
