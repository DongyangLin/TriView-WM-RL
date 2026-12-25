"""Scans and rewards on cached terrain or the original triangle mesh."""

from inspect import signature
import xml.etree.ElementTree as ET

import torch

from triview.training.contact_impulse import ContactPatch
from triview.training.device_constants import indices_like, values_like
from triview.training.compact_task import with_gradient
from triview.training.kinematics import CONTACT_FOOT_LINKS, CONTACT_REGIONS, CONTACT_SITE_OFFSET
from triview.training.rotations import quat_to_mat, so3_exp

from triview.sim.terrain.heightfield import TerrainHeightfield
from triview.sim.terrain.side_faces import SIDE_MAX_NORMAL_Z, SIDE_SEARCH_RADIUS, TerrainSideFaces, TerrainSupportFaces
from .foothold import remove_zero_force_sigmoid_tail
from .kernels import (
    footprint_support_fraction,
    swing_clearance_gaussian_kernel,
    unsupported_touchdown_binary_loss,
)


def landing_penalty(gaps, magnitude, timers, dt, params, landing_probability=None):
    """Measured event value, with optional surrogate gradients for imagination."""
    eps = params["support_eps"]
    threshold = params["force_threshold"]
    fraction = (gaps.abs() < eps).float().mean(-1)
    contact_time, last_air = timers[..., 0], timers[..., 3]
    event = ((magnitude > threshold) & (contact_time > 0.) & (contact_time <= dt * 1.01)
             & (last_air >= params["min_air_time"]))
    penalty = unsupported_touchdown_binary_loss(fraction, event, min_support=params["min_support"])
    if landing_probability is None:
        return penalty
    # Use the same ray gaps as the hard value. Nearest height samples retain
    # terrain derivatives where available. A missed ray contributes zero support.
    support = torch.sigmoid((eps - gaps.abs()) / (.2 * eps)).mean(-1)
    deficit = torch.sigmoid((params["min_support"] - support) / .08)
    load = torch.sigmoid((magnitude - threshold) / 5.)
    return with_gradient(penalty, (landing_probability * load * deficit).sum(-1))


def _yaw(rotation):
    x, y = rotation[..., 0, 0], rotation[..., 1, 0]
    forward_valid = x.square() + y.square() >= 1.e-6
    # With vertical forward, use the projected left axis to define heading.
    # Substitute before atan2 so (0, 0) never reaches its backward.
    x = torch.where(forward_valid, x, rotation[..., 1, 1])
    y = torch.where(forward_valid, y, -rotation[..., 0, 1])
    return torch.atan2(y, x)


def _rotate_xy(points, yaw):
    x, y = points.unbind(dim=-1)
    cos, sin = yaw.cos(), yaw.sin()
    return torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)


def _term_parameters(term):
    parameters = signature(term.func).parameters
    defaults = {key: value.default for key, value in parameters.items() if value.default is not value.empty}
    return defaults | term.params


def _foot_capsule_samples(urdf, device, links=CONTACT_FOOT_LINKS, site=CONTACT_SITE_OFFSET):
    """Sample the endpoints and centre of each native capsule axis."""
    robot = ET.parse(urdf).getroot()
    feet, radii = [], []
    for name in links:
        centres, sizes = [], []
        for collision in robot.findall(f"link[@name='{name}']/collision"):
            # Native asset conversion replaces the original cylinders with capsules.
            cylinder = collision.find("geometry/cylinder")
            if cylinder is None:
                raise ValueError(f"Unexpected collider on {name} in the G1 URDF")
            origin = collision.find("origin")
            xyz = torch.tensor([float(value) for value in origin.get("xyz", "0 0 0").split()])
            roll, pitch, yaw = (float(value) for value in origin.get("rpy", "0 0 0").split())
            rotation = (so3_exp(torch.tensor([0., 0., yaw])) @ so3_exp(torch.tensor([0., pitch, 0.]))
                        @ so3_exp(torch.tensor([roll, 0., 0.])))
            offset = xyz - xyz.new_tensor(site)
            half_axis = rotation[:, 2] * (float(cylinder.get("length")) / 2.)
            centres.extend((offset - half_axis, offset, offset + half_axis))
            sizes.extend([float(cylinder.get("radius"))] * 3)
        if not centres:
            raise ValueError(f"Missing native foot colliders on {name}")
        feet.append(torch.stack(centres))
        radii.append(torch.tensor(sizes))
    # Keep the same sample count per foot for the batched geometry query.
    return torch.stack(feet).to(device), torch.stack(radii).to(device)


class TerrainRewardModel:
    """Recompute the same scans and reward formulas at any pose."""

    names = ("foot_stance_support", "unsupported_touchdown", "foot_swept_clearance_gaussian")

    mesh = None

    def __init__(self, env, height_query, body_names, anchor_index, foot_indices, urdf, *, mesh_mode=False):
        if mesh_mode:
            from triview.sim.terrain.mesh import MeshQueries, TorsoDepth
            self.mesh = MeshQueries(height_query._mesh)
            self.camera = TorsoDepth(self.mesh)
        else:
            self.heightfield = TerrainHeightfield.from_warp_mesh(height_query._mesh)
            self.support_field = self.heightfield.support_field()
            self.support_faces = TerrainSupportFaces(height_query._mesh)
            self.side_faces = TerrainSideFaces.from_warp_mesh(height_query._mesh)
        self.substep_times = (torch.arange(env.decimation, device=env.device) + 1) * (env.step_dt / env.decimation)
        self.side_samples, self.side_radii = _foot_capsule_samples(urdf, env.device)
        if mesh_mode:
            # Counterparts ordered by sensing foot: left foot -> right shank.
            shanks = tuple(region.opposite_shank for region in CONTACT_REGIONS)
            self.shank_ids = torch.tensor([body_names.index(link) for link in shanks], device=env.device)
            self.shank_samples, self.shank_radii = _foot_capsule_samples(
                urdf, env.device, shanks, (0., 0., 0.))
        self.scene = env.native_scene
        self.torso = body_names.index("torso_link")
        self.anchor = anchor_index
        self.feet = tuple(foot_indices)
        self.dt = env.step_dt
        self.height_scan = self._scan_pattern("height_scanner", env.device)
        self.foot_scans = tuple(
            self._scan_pattern(name, env.device) for name in ("left_height_scanner", "right_height_scanner")
        )

        terms = [env.reward_manager.get_term_cfg(name) for name in self.names]
        self.weights = tuple(term.weight * self.dt for term in terms)
        self.support, self.touchdown, self.clearance = map(_term_parameters, terms)
        sx, sy = torch.meshgrid(torch.linspace(-.1, .1, 5, device=env.device),
                                torch.linspace(-.04, .04, 3, device=env.device), indexing="ij")
        self.contact_grid = torch.stack((sx.flatten(), sy.flatten()), dim=-1)
        self.terrain_names = tuple(self.scene.terrain.cfg.terrain_generator.sub_terrains)

    def _scan_pattern(self, name, device):
        cfg = self.scene[name].cfg
        rays, _ = cfg.pattern_cfg.func(cfg.pattern_cfg, device)
        return rays + rays.new_tensor(cfg.offset.pos), cfg.max_distance

    def _scan(self, pose, rotation, pattern, *, nearest=False):
        rays, max_distance = pattern
        xy = pose[..., None, :2] + _rotate_xy(rays[..., :2], _yaw(rotation)[..., None])
        ray_start_z = pose[..., None, 2] + rays[..., 2]
        if self.mesh is not None:
            return self.mesh.height(xy, ray_start_z, max_distance)
        heights = self.heightfield.query(xy, nearest=nearest)
        intersects = (heights <= ray_start_z) & (heights >= ray_start_z - max_distance)
        return torch.where(intersects, heights, float("inf"))

    def torso_scan(self, position, rotation):
        hits = self._scan(position, rotation, self.height_scan)
        valid = torch.isfinite(hits)
        values = (position[..., 2, None] - hits - .5).clamp(-1., 5.)
        values = torch.where(valid, values, -1.)
        return values.reshape(*position.shape[:-1], 1, 16, 16), valid.all(-1)

    def height_map(self, state, bodies):
        return self.torso_scan(bodies.position[..., self.torso, :], bodies.rotation[..., self.torso, :, :])[0]

    def contact_geometry(self, foot_position, foot_rotation):
        """TGI's sole contact plane and a five-by-three ground footprint."""
        xy = foot_position[..., None, :2] + _rotate_xy(self.contact_grid, _yaw(foot_rotation)[..., None])
        heights = self.heightfield.query(xy)
        valid = torch.isfinite(heights)
        finite_heights = torch.where(valid, heights, -torch.inf)
        # Select only one slope at ties, including a completely flat patch.
        highest = finite_heights.gather(-1, finite_heights.detach().argmax(-1, keepdim=True)).squeeze(-1)
        gap = torch.where(valid.any(-1), foot_position[..., 2] - highest, 1.e3)
        normal = torch.zeros_like(foot_position)
        normal[..., 2] = 1.
        # Like TGI, condition the network on sole clearance and heights relative to the centre,
        # in addition to the highest-point gap used by the contact gate.
        centre = torch.where(valid[..., 7], heights[..., 7], foot_position[..., 2])
        relative = torch.where(valid, heights - centre[..., None], 0.).clamp(-1., 1.)
        clearance = torch.where(valid[..., 7], foot_position[..., 2] - centre, 0.)
        features = torch.cat((clearance, relative.flatten(-2)), dim=-1)
        return {"phi": gap, "n": normal, "x": foot_position, "foot_R": foot_rotation,
                "features": features, "valid": valid.any(-1).all(-1)}

    def swept_contact_patches(self, frames):
        """Read separate support and side faces at the physics-substep times."""
        times = self.substep_times.to(frames.position)[:, None]
        positions = frames.position.unsqueeze(-2) + frames.linear_velocity.unsqueeze(-2) * times
        rotations = so3_exp(frames.angular_velocity.unsqueeze(-2) * times) @ frames.rotation.unsqueeze(-3)

        grid = self.contact_grid.to(positions)
        footprint = torch.cat((grid, torch.zeros_like(grid[:, :1])), -1)
        sole_points = positions.unsqueeze(-2) + (rotations.unsqueeze(-3) @ footprint[..., None]).squeeze(-1)
        with torch.no_grad():
            # Use the actual vertical-ray hit of each sole point; a height-map
            # finite difference would manufacture ramps at vertical steps.
            heights, normals = self.support_faces.query(sole_points[..., :2])
            vertical_gap = sole_points[..., 2] - heights
            eligible = (normals[..., 2] > SIDE_MAX_NORMAL_Z) & (vertical_gap >= -.04)
            normal_gap = normals[..., 2] * vertical_gap
            closest = torch.where(eligible, normal_gap, float("inf")).argmin(-1, keepdim=True)
            supported = eligible.any(-1)
            xyz = closest[..., None].expand(*closest.shape, 3)
            normal = normals.gather(-2, xyz).squeeze(-2)
            hit_height = heights.gather(-1, closest).squeeze(-1)
        point = sole_points.gather(-2, xyz).squeeze(-2)
        hit = torch.cat((point[..., :2].detach(), hit_height[..., None]), dim=-1)
        gap = torch.where(supported, ((point - hit) * normal).sum(-1), 1.)
        # The sole-centred wrench retains TGI's learned centre-of-pressure moments.
        support = ContactPatch(gap, normal, positions, supported)

        samples = self.side_samples[:, None].to(positions)
        edge_points = positions.unsqueeze(-2) + (rotations.unsqueeze(-3) @ samples[..., None]).squeeze(-1)
        side = ContactPatch(*self.side_faces.query(edge_points, self.side_radii[:, None].to(positions)))
        # The closest phase exposes short contacts to the MLP even if the last sample misses.
        phase = torch.where(side.valid, side.gap.detach(), float("inf")).argmin(-1, keepdim=True)
        normal_world = side.normal.gather(-2, phase[..., None].expand(*phase.shape, 3)).squeeze(-2)
        side_normal = (frames.rotation.transpose(-1, -2) @ normal_world.unsqueeze(-1)).squeeze(-1)
        side_gap = side.gap.gather(-1, phase).squeeze(-1).clamp(-SIDE_SEARCH_RADIUS, SIDE_SEARCH_RADIUS)
        features = torch.cat((side_gap[..., None], side_normal), -1).flatten(-2)
        return support, side, features

    def unsupported_sole(self, foot_position, foot_rotation):
        """TGI 2.5D per-sole unsupported fraction and smooth field deficit."""
        xy = foot_position[..., None, :2] + _rotate_xy(self.contact_grid, _yaw(foot_rotation)[..., None])
        heights = (self.mesh.height(xy, (foot_position[..., 2:3]+.5).expand_as(xy[..., 0]), 2.)
                   if self.mesh is not None else self.heightfield.query(xy, nearest=True))
        valid = torch.isfinite(heights)
        center = torch.where(valid[..., 7], heights[..., 7], 0.)
        relative = (torch.where(valid, heights, 0.) - center[..., None]).abs().clamp_max(1.)
        unsupported = torch.sigmoid((relative - .03) / .01)
        unsupported = torch.where(valid & valid[..., 7, None], unsupported, 1.).mean(-1)
        if self.mesh is not None:
            # TriView-RSSM uses the measured event definition. Only the geometric
            # fraction is needed by touchdown_cut, never a learned/grid field.
            return unsupported, None
        support = self.support_field.query(xy)
        deficit = 1. - torch.where(torch.isfinite(support), support.clamp(0., 1.), 0.).mean(-1)
        return unsupported, deficit

    def _allowed(self, context, params):
        disabled = params.get("disable_terrain_type_names") or ()
        terrain = context["terrain"][..., 1:]
        ids = tuple(i for i, name in enumerate(self.terrain_names) if name in disabled)
        if not ids:
            return torch.ones_like(terrain[..., 0], dtype=torch.bool)
        return ~terrain[..., indices_like(terrain, ids)].bool().any(-1)

    def touchdown_allowed(self, context):
        return self._allowed(context, self.touchdown)

    def __call__(self, state, bodies, context, foot_forces, foot_timers, *, soft_foothold=None,
                 landing_probability=None, history=None, support_norm=None, failure=None, smooth=False):
        position = bodies.position[..., indices_like(foot_forces, self.feet), :]
        rotation = bodies.rotation[..., indices_like(foot_forces, self.feet), :, :]
        heights = torch.stack(tuple(
            self._scan(position[..., index, :], rotation[..., index, :, :], scan, nearest=True)
            for index, scan in enumerate(self.foot_scans)
        ), dim=-2)

        params = self.support
        sole = position[..., 2] + params["sole_z_offset"]
        has_hit = torch.isfinite(heights).any(-1)
        safe_heights = torch.where(has_hit[..., None], heights, 0.)
        support = footprint_support_fraction(
            safe_heights, support_eps=params["support_eps"], expected_sole_z=sole,
            max_height_error=params["max_support_height_error"], soft=True, soft_scale=params["support_soft_scale"],
        )
        support = torch.where(has_hit, support, 0.)
        magnitude = torch.linalg.vector_norm(foot_forces, dim=-1)
        if history is not None and support_norm is None:
            raise ValueError("v1.16 requires separate support forces")
        load = magnitude if history is None else support_norm
        threshold, scale = params["force_threshold"], params["force_soft_scale"]
        contact = remove_zero_force_sigmoid_tail(
            torch.sigmoid((load - threshold) / scale), force_threshold=threshold, force_soft_scale=scale
        )
        expected, confidence = context["reference_contact"].clamp(0., 1.).unbind(-1)
        legal_weight = expected * confidence
        contact_mass = legal_weight.sum(-1)
        contact_quality = (support * (expected * contact) * confidence).sum(-1)
        stance = torch.where(contact_mass > 1.e-6, contact_quality / contact_mass.clamp_min(1.e-6), 0.)

        params = self.touchdown
        if history is not None:
            from triview.training.landing import landing_step
            unsupported, following = landing_step(
                history, position, rotation, self.mesh, magnitude, support_norm, foot_timers, self.dt, params,
                failure, self.touchdown_allowed(context), landing_probability=landing_probability, smooth=smooth)
        elif soft_foothold is None:
            hits = torch.where(torch.isfinite(heights), heights, -1000.)
            sole = position[..., 2] + params["sole_z_offset"]
            unsupported = landing_penalty(sole[..., None] - hits, magnitude, foot_timers, self.dt,
                                          params, landing_probability)
        else:
            contact, unsupported_fraction, deficit = soft_foothold
            unsupported = (contact * (unsupported_fraction + deficit)).sum(-1)
        unsupported = unsupported * self.touchdown_allowed(context)

        params = self.clearance
        ref_anchor = context["reference_bodies"][..., 0, :]
        robot_anchor = bodies.position[..., self.anchor, :2]
        yaw_delta = _yaw(bodies.rotation[..., self.anchor, :, :]) - _yaw(quat_to_mat(ref_anchor[..., 3:7]))
        reference_xy = context["future_foot_xy"][..., :params["lookahead_frames"], :, :]
        reference_xy = reference_xy - ref_anchor[..., None, None, :2]
        path = robot_anchor[..., None, None, :] + _rotate_xy(reference_xy, yaw_delta[..., None, None])
        plane = self.scene.env_origins[:, 2].mean()
        ground = (self.mesh.height(path, (plane+2.5).expand_as(path[..., 0]), 8.)
                  if self.mesh is not None else self.heightfield.query(path))
        within_ray = (ground <= plane + 2.5) & (ground >= plane - 5.5)
        ground = torch.where(within_ray, ground, plane).amax(-2)
        clearance = position[..., 2] + params["sole_z_offset"] - ground
        score = swing_clearance_gaussian_kernel(
            clearance, target_clearance=params["target_clearance"], std=params["clearance_std"]
        )
        swing = foot_forces[..., 2].abs() < params["force_threshold"]
        swept = .5 * (swing * score).sum(-1) * self._allowed(context, params)
        terms = torch.stack((stance, unsupported, swept), dim=-1)
        result = terms * values_like(terms, self.weights)
        return result if history is None else (result, following)
