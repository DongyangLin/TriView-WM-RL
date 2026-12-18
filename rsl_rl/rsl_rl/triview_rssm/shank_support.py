"""Unilateral terrain support at the shank capsules, independent of foot sensors."""

from typing import NamedTuple

import torch


class Support(NamedTuple):
    jacobian: torch.Tensor  # [batch, shank, xyz, nv], at selected terrain point
    normal: torch.Tensor
    gap: torch.Tensor
    active: torch.Tensor
    friction: torch.Tensor


def shank_support(terrain, shank, jacobian, friction):
    # Same native mesh as the feet. Keep one tread witness per link; a vertical
    # riser must never create a fictitious upward normal.
    c = terrain.mesh.contacts(shank, terrain.shank_samples, terrain.shank_radii)
    from .unified_contact import witness

    at_point, normal, gap, active, _ = witness(c, shank, jacobian)
    return Support(at_point, normal, gap, active, friction[:, None])


def support_solver(contact, response, dt):
    """Local Delassus operator, shared by all four semi-implicit substeps."""
    jac, normal, gap, active, mu = contact
    influence = (jac.flatten(1, 2) @ (response / dt)).unflatten(1, (-1, 3))
    normal_jac = (normal[..., None, :] @ jac).squeeze(-2)
    normal_influence = (normal[..., None, :] @ influence).squeeze(-2)
    coupling = normal_jac @ normal_influence.mT
    # One simultaneous update. Account for coupling when both legs are loaded.
    inverse_mass = coupling.diagonal(dim1=-2, dim2=-1).clamp_min(1.0e-5)
    tangent_mass_inv = ((influence * jac).sum((-1, -2)) - inverse_mass).mul(0.5).clamp_min(1.0e-5)

    def resolve(speed, distance):
        def velocity(v):
            return (jac @ v[:, None, :, None]).squeeze(-1)

        v = velocity(speed)
        vn = (v * normal).sum(-1)
        # Close at most a fraction of an overlap at one substep. Speculative
        # contacts act only when the free step would cross the surface.
        bias = torch.maximum(distance, 0.2 * distance) / dt
        impulse = torch.where(active, (-vn - bias).relu() / inverse_mass, 0.0)
        cross = coupling.flip(-1).diagonal(dim1=-2, dim2=-1).relu()
        impulse = (impulse - 0.5 * cross * impulse.flip(-1) / inverse_mass).relu()
        tangent = v - vn[..., None] * normal
        norm = tangent.norm(dim=-1).clamp_min(1.0e-5)
        drag = torch.minimum(norm / tangent_mass_inv, mu * impulse)
        total = impulse[..., None] * normal - (drag / norm)[..., None] * tangent
        updated = speed + (total.unsqueeze(-2) @ influence).squeeze(-2).sum(1)
        distance = distance + dt * (velocity(updated) * normal).sum(-1)
        return updated, distance, total

    return resolve
