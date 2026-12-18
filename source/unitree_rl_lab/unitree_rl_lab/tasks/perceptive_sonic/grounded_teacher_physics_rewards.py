# SPDX-License-Identifier: Apache-2.0

"""Teacher F rewards evaluated from the predicted physical sensor readings."""

import torch
from rsl_rl.world_model_teacher.device_constants import indices_like, values_like

from rsl_rl.world_model_teacher.compact_task import with_gradient

from .mdp.reward_math import gated_sum, sanitize_nonfinite


class GroundedTeacherPhysicsRewards:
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

    def __call__(self, bodies, foot_body_ids, foot_forces, peak_contacts, ankle_acceleration, terrain, *, smooth):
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
        xy_force = forces[..., :2].norm(dim=-1)
        z_force = forces[..., 2].abs()
        norm = forces.norm(dim=-1)
        ratio, min_xy = self.stumble_thresholds(terrain)
        margin = xy_force - ratio * z_force
        collision = ((margin > 0.) & (xy_force > min_xy)).to(xy_force).sum(-1)
        if smooth:
            proxy = (torch.sigmoid(margin / 5.0) * torch.sigmoid((xy_force - min_xy) / 5.0)).sum(-1)
            collision = with_gradient(collision, proxy)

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
