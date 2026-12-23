"""Foot/foot and crossed foot/shank capsules at the four solver input times."""

import torch

from .mechanics import impact_profile


def pair_geometry(frames, samples, radii, dt):
    """Return gap, direction of force on the left foot and relative normal speed.

    Capsule endpoints are advanced at their current velocities, without future
    observations. Clamp closest segment coordinates, then reproject if needed.
    The discrete choice of witnesses is held fixed for the backward pass.
    """
    pos, vel, r = capsule_endpoints(frames, samples, radii)
    return closest_capsules(pos[:, 0], vel[:, 0], r[0], pos[:, 1], vel[:, 1], r[1], dt)


def capsule_endpoints(frames, samples, radii):
    endpoints = samples.unflatten(-2, (-1, 3))[..., ::2, :]
    r = radii.unflatten(-1, (-1, 3))[..., 0]
    lever = (frames.rotation[:, :, None, None] @ endpoints[..., None]).squeeze(-1)
    pos = frames.position[:, :, None, None] + lever
    vel = frames.linear_velocity[:, :, None, None] + torch.cross(
        frames.angular_velocity[:, :, None, None], lever, dim=-1
    )
    return pos, vel, r


def closest_capsules(pa0, va0, ra, pb0, vb0, rb, dt, *, instantaneous=False):
    """Batched capsule sets, each with one or more segments in world coordinates."""
    time = torch.arange(1 if instantaneous else 4, device=pa0.device, dtype=pa0.dtype) * (dt / 4)

    def sweep(pos, vel):
        return pos[:, None] + time[:, None, None, None] * vel[:, None]

    a, b = sweep(pa0, va0)[:, :, :, None], sweep(pb0, vb0)[:, :, None, :]
    ra = ra.expand(pa0.shape[:2])
    rb = rb.expand(pb0.shape[:2])
    da, db = a[..., 1, :] - a[..., 0, :], b[..., 1, :] - b[..., 0, :]
    w = a[..., 0, :] - b[..., 0, :]

    def dot(x, y):
        return (x * y).sum(-1)

    with torch.no_grad():
        aa, ab, bb = dot(da, da), dot(da, db), dot(db, db)
        aw, bw = dot(da, w), dot(db, w)
        det = aa * bb - ab.square()
        s = torch.where(det > 1.0e-6 * aa * bb, (ab * bw - bb * aw) / det.clamp_min(1.0e-15), 0.0).clamp(
            0.0, 1.0
        )
        t = ((ab * s + bw) / bb.clamp_min(1.0e-12)).clamp(0.0, 1.0)
        s = ((ab * t - aw) / aa.clamp_min(1.0e-12)).clamp(0.0, 1.0)
        offsets = w + s[..., None] * da - t[..., None] * db
        dist = offsets.norm(dim=-1)
        separation = dist - (ra[:, None, :, None] + rb[:, None, None, :])
        idx = separation.flatten(-2).argmin(-1, keepdim=True)

        def pick(x):
            return x.flatten(-2).gather(-1, idx).squeeze(-1)

        si, ti = pick(s), pick(t)
        i, j = idx.squeeze(-1) // rb.shape[1], idx.squeeze(-1) % rb.shape[1]

    def point(x, k, u):
        ends = x.gather(1, k[..., None, None].expand(-1, -1, 2, 3))
        return torch.lerp(ends[..., 0, :], ends[..., 1, :], u[..., None])

    va, vb = point(va0, i, si), point(vb0, j, ti)
    pa = point(pa0, i, si) + time[:, None] * va
    pb = point(pb0, j, ti) + time[:, None] * vb
    speed, d = va - vb, pa - pb
    n = torch.nn.functional.normalize(d, dim=-1, eps=1.0e-5).detach()
    radius_a, radius_b = ra.gather(1, i), rb.gather(1, j)
    midpoint = 0.5 * (pa + pb + (radius_b - radius_a)[..., None] * n)
    return dot(d, n) - radius_a - radius_b, n, dot(speed, n), midpoint


class FootPairLoad(torch.nn.Module):
    """One scalar normal load per pair and solver time, shared across feet."""

    def __init__(self, impact_timing=False):
        super().__init__()
        self.impact_timing = impact_timing
        self.head = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))

    def forward(self, frames, terrain, dt, response=impact_profile):
        gap, axis, vn, point = pair_geometry(frames, terrain.side_samples, terrain.side_radii, dt)
        left = self.resolve(gap, axis, vn, response)
        return torch.stack((left, -left), 1), point

    def resolve(self, gap, axis, vn, response=impact_profile):
        # At deep penetration the closest capsule can switch sides. Keep
        # the approach direction from the start of this control interval.
        axis = torch.where((gap < -0.004)[..., None], axis[:, :1], axis)
        features = torch.stack(
            (gap / 0.01, vn, gap[:, :1].expand_as(gap) / 0.01, vn[:, :1].expand_as(vn)), -1
        )
        strength = torch.nn.functional.softplus(self.head(features.clamp(-6.0, 6.0)).squeeze(-1))
        gate = response(gap, vn, 0.00065) if self.impact_timing else torch.sigmoid(-gap / 0.001)
        magnitude = 200.0 * strength * gate
        return magnitude[..., None] * axis


class FootShankLoad(FootPairLoad):
    """One shared head for both crossed foot/shank pairs."""

    def forward(self, frame, terrain, com, dt, response=impact_profile):
        foot, bodies = frame.frames, frame.bodies
        ids = terrain.shank_ids
        pos, rot, vel, spin = (v.index_select(1, ids) for v in bodies)
        # BodyState velocities are at COM, positions are at the link origin.
        offset = (rot @ com.index_select(1, ids).unsqueeze(-1)).squeeze(-1)
        shank = foot._replace(
            position=pos,
            rotation=rot,
            angular_velocity=spin,
            linear_velocity=vel - torch.cross(spin, offset, dim=-1),
        )

        def segments(links, samples, radii):
            p, v, r = capsule_endpoints(links, samples, radii)
            return p.flatten(0, 1), v.flatten(0, 1), r.expand(*p.shape[:3]).flatten(0, 1)

        gap, axis, vn, point = closest_capsules(
            *segments(foot, terrain.side_samples, terrain.side_radii),
            *segments(shank, terrain.shank_samples, terrain.shank_radii),
            dt,
        )
        force = self.resolve(gap, axis, vn, response)
        return force.unflatten(0, (-1, 2)), point.unflatten(0, (-1, 2)), shank


def wrench_at(force, point, origin):
    """Normal-only internal contact at a shared world-space point."""
    return torch.cat((force, torch.cross(point - origin.unsqueeze(-2), force, dim=-1), force), -1)
