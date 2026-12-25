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


LAYOUT = dict(actor_layout="four_branch_history10", contact_layout="external_group_impulse_v2")


V15_LAYOUT = dict(
    LAYOUT, actor_layout="single_frame_no_command_458", actor_hidden_dims=(1024, 1024, 512, 256),
    isolate_contact=True, online_rollout_steps=4, value_layout="safety_q_closed_loop4",
)


def table_hash(table):
    import hashlib
    import json

    content = {k: v for k, v in table.items() if k != "hash"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def validate_layout(metadata, *, controller_only=False):
    cfg = metadata["dynamics_config"]
    table = metadata.get("group_table", {})
    # Legacy v1.14 controllers share the deployment contract, but the WM and Replay do not.
    version = metadata.get("runner_version", 14)
    if version not in (14, 15, 16):
        raise ValueError("External contact layout requires v1.14 or v1.15")
    if version == 14 and any(cfg.get(k) for k in V15_LAYOUT.keys() - LAYOUT.keys()):
        raise ValueError("A v1.14 controller cannot contain a v1.15 head or update layout")
    if version in (15, 16):
        options = metadata.get("config", {})
        value = metadata.get("action_value", {})
        if version == 16:
            if (not cfg.get("response_prior") or not metadata.get("response_prior")
                    or metadata.get("reward_layout") != "progress_support_settle_v16"
                    or metadata.get("curriculum") != "stratified_start_v1"
                    or metadata.get("layout", {}).get("version") != "triview_v16_landing"):
                raise ValueError("Invalid v1.16 S+D+R+C layout")
        elif cfg.get("response_prior"):
            raise ValueError("v1.16 dynamics require a v1.16 checkpoint")
        if (not options.get(f"v{version}") or options.get("v16" if version == 15 else "v15") or options.get("v14") or metadata.get("actor_lr_scale") != .5
                or options.get("actor_lr_scale") != .5 or cfg.get("forecast_steps") != 1
                or not cfg.get("student_depth") or not cfg.get("action_value")
                or (cfg.get("memory_dim"), cfg.get("latent_dim")) != (192, 48)
                or value.get("layout") != V15_LAYOUT["value_layout"] or value.get("horizon") != 32
                or value.get("groups") != ("interaction", "stability") or value.get("gamma") != .99
                or value.get("bootstrap") is not False):
            raise ValueError("Invalid v1.15 single-frame policy or learning rate")
    legacy = version == 14 and controller_only and metadata.get("contact_layout") == "last_group_impulse_v1"
    expected = dict(LAYOUT, contact_layout="last_group_impulse_v1") if legacy else LAYOUT
    if version in (15, 16):
        expected = V15_LAYOUT
    if (
        any(metadata.get(k) != v or cfg.get(k) != v for k, v in expected.items())
        or not table
        or (not legacy and (
            table.get("scope") != "external"
            or table.get("keys") != [(name, kind) for name in cfg["regions"] for kind in ("support", "side")]
        ))
        or table.get("hash") != table_hash(table)
        or metadata.get("group_hash") != table["hash"]
        or (cfg.get("contact_spec") or {}).get("group_hash") != metadata["group_hash"]
    ):
        raise ValueError(
            "Expected external-only impulses, matching Newton group table and versioned Actor"
        )


class GroupPrediction(NamedTuple):
    raw: torch.Tensor
    impulse: torch.Tensor
    visible: torch.Tensor
    force: torch.Tensor
    regions: torch.Tensor
    group_ids: torch.Tensor
    coverage: torch.Tensor
    strata: torch.Tensor
    support: torch.Tensor | None = None


def encode_impulse(x):
    return torch.log1p(x.clamp_max(5.0)) + (x - 5.0).relu() / 6.0


def decode_impulse(raw, visible):
    # At zero take the right derivative. Below zero only the narrow surrogate passes gradients.
    slope = (1.0 + raw.detach() / 0.01).clamp(0.0, 1.0)
    u = torch.where(raw >= 0.0, raw, slope * (raw - raw.detach()))
    cutoff = 1.791759469228055  # log(6)
    value = torch.expm1(u.clamp_max(cutoff)) + 6.0 * (u - cutoff).relu()
    return torch.where(visible, value, 0.0)


def pool_witnesses(points, scores, gap, closing, mask):
    logits = scores - gap / 0.005 + closing / 0.5
    weights = logits.unsqueeze(-2).masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
    visible = mask.any(-1)
    nearest = gap.unsqueeze(-2).masked_fill(~mask, torch.inf).amin(-1)
    approach = closing.unsqueeze(-2).masked_fill(~mask, 0.0).amax(-1)
    stats = torch.stack((torch.where(visible, nearest / 0.04, 0.0), approach, visible.to(gap)), -1)
    return torch.cat((weights @ points, stats), -1), weights, visible


class GroupDecoder(nn.Module):
    """One shared regressor for any number of external support and side groups."""

    def __init__(self, cfg):
        super().__init__()
        from .contact_geometry import RegionGeometry

        self.geometry = RegionGeometry(cfg)
        self.dt, self.steps = cfg.physics_dt, cfg.substeps
        self.projection = nn.Linear(1024 + 35, 24)
        self.region = nn.Embedding(len(cfg.regions), 4)
        self.kind = nn.Embedding(2, 4)
        self.point = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.score = nn.Linear(64, 1)
        self.loads = nn.Sequential(
            nn.Linear(67, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.xavier_uniform_(self.loads[-1].weight, gain=0.01)
        nn.init.zeros_(self.loads[-1].bias)
        self.register_buffer("families", torch.arange(2), persistent=False)

    def forward(self, task, start, end, xi, hidden, increment):
        g = self.geometry
        (gap, normal, lever, velocity, valid), kind = g(task, last_input(start, end, self.dt, self.steps), xi)
        b, r, k = kind.shape
        n = r * k
        heading = yaw_mat(end.rotation)
        vn = (velocity * normal).sum(-1)
        tangent = velocity - vn[..., None] * normal
        scalars = torch.stack(
            (gap / 0.04, vn, (gap + self.dt * vn) / 0.04, task.contact_friction(xi)[:, None].expand_as(vn)),
            -1,
        )
        geometry = torch.cat(
            (scalars, normal @ heading, lever @ heading / 0.1, velocity @ heading, tangent @ heading), -1
        )
        finite = torch.isfinite(geometry).flatten(1).all(-1)
        geometry = torch.where(finite[:, None, None], geometry, 0.0)
        normal = torch.where(finite[:, None, None], normal, 0.0)
        valid = valid & finite[:, None]
        context = self.projection(torch.cat((hidden, increment), -1))[:, None]
        region = self.region(g.regions).repeat_interleave(k, 0)
        grid = self.point(torch.cat((
            geometry, context.expand(-1, n, -1), region.expand(b, -1, -1), self.kind(kind.flatten(1))
        ), -1)).reshape(b, r, k, -1)
        mask = (kind.unsqueeze(-2) == self.families[:, None]) & valid.reshape(b, r, 1, k)
        pooled, alpha, visible = pool_witnesses(
            grid, self.score(grid).squeeze(-1),
            torch.where(finite[:, None], gap, 0.0).reshape(b, r, k),
            torch.where(finite[:, None], (-vn).relu(), 0.0).reshape(b, r, k),
            mask,
        )
        visible = visible.flatten(1)
        raw = self.loads(pooled.flatten(1, 2)).squeeze(-1)
        finite = finite & torch.isfinite(raw).all(-1)
        raw = torch.where(visible & finite[:, None], raw, 0.0)
        impulse = decode_impulse(raw, visible)
        directions = alpha @ normal.reshape(b, r, k, 3)
        forces = directions * (impulse / self.dt).reshape(b, r, 2, 1)
        force = forces.sum(2)
        prediction = GroupPrediction(
            raw, impulse, visible, force, g.regions, g.group_ids, g.coverage, g.strata, forces[:, :, 0]
        )
        return prediction, finite & torch.isfinite(force).flatten(1).all(-1)
