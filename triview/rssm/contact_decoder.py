"""Last solver interval. Forces are supervised per body, never applied twice to motion."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from triview.training.rotations import so3_exp, yaw_mat
from triview.training.state import PhysicalState
from .foot_pair import capsule_endpoints, closest_capsules


class Candidates(NamedTuple):
    gap: torch.Tensor
    normal: torch.Tensor
    lever: torch.Tensor
    velocity: torch.Tensor
    group: torch.Tensor
    valid: torch.Tensor


def last_input(start, end, dt, steps):
    p, rotation, v, w, q, rates = end
    fraction = 1.0 - 1.0 / steps
    return PhysicalState(
        p - dt * v,
        so3_exp(-dt * w) @ rotation,
        torch.lerp(start.linear_velocity, v, fraction),
        torch.lerp(start.angular_velocity, w, fraction),
        q - dt * rates,
        torch.lerp(start.joint_velocity, rates, fraction),
    )


def point_velocity(frame, point):
    lever = point - frame.position
    return frame.linear_velocity + torch.cross(frame.angular_velocity, lever, dim=-1)


def candidates(task, state, xi, allowed):
    """Two terrain families, then one slot per crossed shank and one unordered foot pair."""
    terrain = task.grounded_terrain
    bodies, feet, ground = task.contact_witnesses(state, xi, terrain.side_samples, terrain.side_radii)
    ids = terrain.shank_ids
    p, r, v, w = (x.index_select(1, ids) for x in bodies)
    offset = (r @ task.physics.com(xi).index_select(1, ids).unsqueeze(-1)).squeeze(-1)
    calves = feet._replace(
        position=p, rotation=r, angular_velocity=w, linear_velocity=v - torch.cross(w, offset, dim=-1)
    )
    foot = capsule_endpoints(feet, terrain.side_samples, terrain.side_radii)
    calf = capsule_endpoints(calves, terrain.shank_samples, terrain.shank_radii)

    def flatten(caps):
        pos, vel, radius = caps
        return pos.flatten(0, 1), vel.flatten(0, 1), radius.expand(*pos.shape[:3]).flatten(0, 1)

    def closest(a, b):
        d, n, _, x = closest_capsules(*a, *b, 0.0, instantaneous=True)
        return d, n, x

    d, n, x = closest(flatten(foot), flatten(calf))
    d, n, x = (a.unflatten(0, (-1, 2)).squeeze(2) for a in (d, n, x))
    vel = point_velocity(feet, x) - point_velocity(calves, x)
    pos, speed, radius = foot
    gap, axis, mid = closest((pos[:, 0], speed[:, 0], radius[0]), (pos[:, 1], speed[:, 1], radius[1]))
    relative = point_velocity(feet, mid)
    relative = relative[:, :1] - relative[:, 1:]
    # One left-to-right entry. Its reaction is scattered after decoding.
    pair_gap = torch.cat((gap, torch.ones_like(gap)), 1)
    self_gap = torch.stack((d, pair_gap), -1)
    self_normal = torch.stack((n, axis.expand_as(n)), 2)
    self_valid = (self_gap < 0.09) & (self_normal.square().sum(-1) > 0.5) & allowed
    group = (ground.normal[..., 2].abs() <= 0.35).long()
    slots = torch.stack((torch.full_like(group[..., 0], 2), torch.full_like(group[..., 0], 3)), -1)
    point = torch.cat((ground.point, x.unsqueeze(2), mid.expand_as(x).unsqueeze(2)), 2)
    return Candidates(
        torch.cat((ground.gap, self_gap), 2),
        torch.cat((ground.normal, self_normal), 2),
        point - feet.position.unsqueeze(2),
        torch.cat((ground.velocity, vel.unsqueeze(2), relative.expand_as(vel).unsqueeze(2)), 2),
        torch.cat((group, slots), 2),
        torch.cat((ground.valid, self_valid), 2),
    )


def distribute(logits, scores, normals, mask, dt):
    """Masked softmax over K witnesses. One N s per unit group load."""
    z = scores.unsqueeze(-2).masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = z.softmax(-1) * mask
    return (weights @ normals) * (F.softplus(logits).unsqueeze(-1) / dt)


def combine(forces):
    external = forces[:, :, :3].sum(2)
    pair = forces[:, 0, 3]
    return external + torch.stack((pair, -pair), 1)


def replace_normal(contact, ids, world, rotation):
    local = world @ yaw_mat(rotation)
    return torch.cat((contact[..., :7], contact[..., 7:10].index_copy(1, ids, local), contact[..., 10:]), -1)


class ContactDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dt, self.steps = cfg.physics_dt, cfg.substeps
        self.register_buffer("allowed", torch.tensor(cfg.contact_pairs, dtype=torch.bool).reshape(2, 2))
        self.register_buffer("groups", torch.arange(4))
        self.projection = nn.Linear(1024 + 35, 24)
        self.region = nn.Embedding(len(cfg.regions), 8)
        self.point = nn.Sequential(nn.Linear(16 + 24 + 8 + 4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.score = nn.Linear(64, 1)
        self.loads = nn.Sequential(nn.Linear(4 * 64, 64), nn.SiLU(), nn.Linear(64, 4))
        nn.init.constant_(self.loads[-1].bias, -2.0)

    def forward(self, task, start, end, xi, hidden, increment, ids):
        pose = last_input(start, end, self.dt, self.steps)
        c = candidates(task, pose, xi, self.allowed)
        heading = yaw_mat(end.rotation)[:, None]
        vn = (c.velocity * c.normal).sum(-1)
        tangent = c.velocity - vn[..., None] * c.normal
        scalars = torch.stack(
            (
                c.gap / 0.04,
                vn,
                (c.gap + self.dt * vn) / 0.04,
                task.contact_friction(xi)[:, None, None].expand_as(vn),
            ),
            -1,
        )
        geometry = torch.cat(
            (scalars, c.normal @ heading, c.lever @ heading / 0.1, c.velocity @ heading, tangent @ heading),
            -1,
        )
        finite = torch.isfinite(geometry).flatten(1).all(-1)
        geometry = torch.where(finite[:, None, None, None], geometry, 0.0)
        flags = c.group[..., None] == self.groups
        mask = (flags & c.valid[..., None]).transpose(-1, -2)
        context = self.projection(torch.cat((hidden, increment), -1))[:, None, None]
        region = self.region(ids)[None, :, None]
        shape = (*vn.shape, -1)
        points = self.point(
            torch.cat((geometry, context.expand(shape), region.expand(shape), flags.to(geometry)), -1)
        )
        pooled = (mask.to(points) @ points) / mask.sum(-1, keepdim=True).clamp_min(1)
        loads = self.loads(pooled.flatten(-2))
        normals = torch.where(finite[:, None, None, None], c.normal, 0.0)
        force = combine(distribute(loads, self.score(points).squeeze(-1), normals, mask, self.dt))
        return force, finite & torch.isfinite(force).flatten(1).all(-1)
