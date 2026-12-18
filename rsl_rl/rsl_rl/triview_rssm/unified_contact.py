"""Learned compliant foot and shank constraints in the articulated velocity solve."""

from typing import NamedTuple

import torch


class Manifold(NamedTuple):
    jacobian: torch.Tensor
    normal: torch.Tensor
    gap: torch.Tensor
    active: torch.Tensor
    friction: torch.Tensor
    point: torch.Tensor
    recovery: torch.Tensor
    compliance: torch.Tensor


def front_faces(c, radii, *, crossing=False):
    """Keep risers intact. A crossing may carry an existing prior, but a
    corrective impulse requires a strictly front-facing centre (10 µm margin).
    Two half segments per capsule, tread and riser interleaved.
    """
    radius = radii.unflatten(-1, (-1, 3))[..., :2].flatten(-2)
    tread = c.valid[..., ::2] & (c.gap[..., ::2] + radius >= (0.0 if crossing else 1.0e-5))
    return c._replace(valid=torch.stack((tread, c.valid[..., 1::2]), -1).flatten(-2))


def witness(c, frames, jac):
    """Point Jacobian at each link's deepest eligible tread contact."""
    n, d = c.normal[..., ::2, :], c.gap[..., ::2]
    ok = c.valid[..., ::2] & (n[..., 2] > 0.35)
    gap, ix = torch.where(ok, d, 1.0).min(-1)
    key = ix[..., None, None].expand(-1, -1, 1, 3)
    point = c.point[..., ::2, :].gather(-2, key).squeeze(-2)
    normal = n.gather(-2, key).squeeze(-2)
    arm = point - frames.position
    linear, angular = jac.split(3, -2)
    at_point = linear + torch.cross(angular.mT, arm.unsqueeze(-2), dim=-1).mT
    return at_point, normal, gap, ok.any(-1), point


def manifold(frame, foot_jac, terrain, shank, shank_jac, friction, raw):
    sole = witness(front_faces(frame.contacts, terrain.side_radii), frame.frames, foot_jac)
    c = terrain.mesh.contacts(shank, terrain.shank_samples, terrain.shank_radii)
    leg = witness(c, shank, shank_jac)
    jac, n, gap, active, point = (torch.cat(pair, 1) for pair in zip(sole, leg, strict=True))
    recovery, compliance = response_parameters(raw)
    return Manifold(jac, n, gap, active, friction[:, None], point, recovery, compliance)


def response_parameters(raw):
    """Predict overlap recovery and compliance per link and 5 ms substep."""
    # The recurrent head predicts a free wrench and two bounded response
    # coefficients. Tie the coefficients to its vertical and tread logits so
    # the sensor decoder and old optimizer state are preserved on migration.
    logits = raw.reshape(-1, 2, 4, 8)
    stiffness = logits[..., 6].sigmoid()
    damping = logits[..., 2].sigmoid()
    beta = 0.04 + 0.08 * stiffness
    compliance = 0.5 + 2.0 * (1.0 - damping)
    # Geometry stores shanks right/left, feet left/right.
    return (
        torch.cat((beta, 0.16 + 0.08 * stiffness.flip(1)), 1),
        torch.cat((compliance, 0.1 * (1.0 - damping.flip(1))), 1),
    )


def coupled_solver(c, response, dt):
    """Solve contact increments AFTER the predicted free wrench and PD.

    One mass factorization per control step. The diagonal regularizer is in
    inverse effective mass units. Two projected Jacobi sweeps, all four links
    together. Only the unfulfilled normal velocity demand creates impulse.
    """
    jac, n = c.jacobian, c.normal
    influence = (jac.flatten(1, 2) @ (response / dt)).unflatten(1, (4, 3))
    jn = (n[..., None, :] @ jac).squeeze(-2)
    kn = (n[..., None, :] @ influence).squeeze(-2)
    coupling = jn @ kn.mT
    inv = coupling.diagonal(dim1=-2, dim2=-1).clamp_min(1.0e-5)
    tangent = ((influence * jac).sum((-1, -2)) - inv).mul(0.5).clamp_min(1.0e-5)
    diag = inv.unsqueeze(-1) * (1.0 + c.compliance)

    def resolve(speed, distance, t):
        v = (jac @ speed[:, None, :, None]).squeeze(-1)
        vn = (v * n).sum(-1)
        bias = torch.maximum(distance, c.recovery[..., t] * distance) / dt
        demand = torch.where(c.active, -vn - bias, 0.0)
        scale = diag[..., t]
        impulse = demand.relu() / scale
        cross = (coupling @ impulse.unsqueeze(-1)).squeeze(-1) - inv * impulse
        impulse = 0.5 * (impulse + torch.where(c.active, (demand - cross).relu() / scale, 0.0))
        vt = v - vn[..., None] * n
        length = vt.norm(dim=-1).clamp_min(1.0e-5)
        drag = torch.minimum(length / tangent, c.friction * impulse)
        total = impulse[..., None] * n - (drag / length)[..., None] * vt
        updated = speed + (total.unsqueeze(-2) @ influence).squeeze(-2).sum(1)
        gap = distance + dt * (jn @ updated[..., None]).squeeze(-1)
        return updated, gap, total

    return resolve


def foot_correction(c, impulses, ankle, dt):
    """The same force / moment about the ankle goes to labels and rewards."""
    force = impulses[:, :2] / dt
    n = c.normal[:, :2, None, :]
    moment = torch.cross((c.point[:, :2] - ankle).unsqueeze(-2), force, dim=-1)
    normal = n * (n * force).sum(-1, keepdim=True)
    return torch.cat((force, moment, normal), -1)
