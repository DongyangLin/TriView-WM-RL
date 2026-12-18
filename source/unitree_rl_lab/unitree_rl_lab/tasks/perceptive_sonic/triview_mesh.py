"""TriView-RSSM static mesh queries. No rasterization, differentiating through BVH traversal or camera."""
import math

import torch
import warp as wp

from rsl_rl.world_model_teacher.rotations import quat_to_mat
from rsl_rl.triview_rssm.mechanics import ContactSet


@wp.func
def _inside(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, n: wp.vec3):
    # p need not be projected first: the normal component cancels.
    return (wp.dot(wp.cross(b-a, p-a), n) >= 0.0 and
            wp.dot(wp.cross(c-b, p-b), n) >= 0.0 and
            wp.dot(wp.cross(a-c, p-c), n) >= 0.0)


@wp.func
def _segment_triangle(x: wp.vec3, y: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, n: wp.vec3):
    # The minimum is attained on an edge pair, at an endpoint projected
    # inside the face, or at an interior intersection of the segment and face.
    dx = wp.dot(x-a, n)
    dy = wp.dot(y-a, n)
    d = float(1.0e20)
    t = float(0.)
    witness = wp.vec3(0.)
    if _inside(x, a, b, c, n):
        d = wp.abs(dx)
        witness = x-dx*n
    if wp.abs(dy) < d and _inside(y, a, b, c, n):
        d = wp.abs(dy)
        witness = y-dy*n
        t = 1.0
    if dx*dy < 0.0:
        u = dx/(dx-dy)
        p = x + u*(y-x)
        if _inside(p, a, b, c, n):
            return u, p, 0.0
    lo = a
    hi = b
    for j in range(3):
        if j == 1:
            lo = b
            hi = c
        if j == 2:
            lo = c
            hi = a
        result = wp.closest_point_edge_edge(x, y, lo, hi, 1.0e-14)
        if result[2] < d:
            t = result[0]
            witness = lo + result[1]*(hi-lo)
            d = result[2]
    return t, witness, d


@wp.kernel(enable_backward=False)
def _witnesses(mesh: wp.uint64, begin: wp.array(dtype=wp.vec3), end: wp.array(dtype=wp.vec3),
               reach: float, u: wp.array(dtype=float), hit: wp.array(dtype=wp.vec3),
               normal: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x = begin[i]
    y = end[i]
    bounds = wp.vec3(reach)
    query = wp.mesh_query_aabb(mesh, wp.min(x, y)-bounds, wp.max(x, y)+bounds)
    # Keep independent winners so a nearby tread cannot suppress a riser.
    best = wp.vec2(reach, reach)
    face = int(0)
    while wp.mesh_query_next(query, face):
        a = wp.mesh_get_point(mesh, 3*face)
        b = wp.mesh_get_point(mesh, 3*face+1)
        c = wp.mesh_get_point(mesh, 3*face+2)
        cross = wp.cross(b-a, c-a)
        if wp.length_sq(cross) < 1.0e-20:
            continue
        n = wp.normalize(cross)
        if n[2] < -0.35:
            continue
        kind = int(n[2] <= 0.35)
        t, q, d = _segment_triangle(x, y, a, b, c, n)
        # Open terrain has no globally signed distance. Reject the deep
        # backside of an adjacent tread/riser before choosing the winner.
        if wp.dot(x+t*(y-x)-q, n) < -0.015:
            continue
        if d < best[kind]:
            best[kind] = d
            j = 2*i + kind
            u[j] = t
            hit[j] = q
            normal[j] = n


@wp.kernel(enable_backward=False)
def _rays(mesh: wp.uint64, start: wp.array(dtype=wp.vec3), direction: wp.array(dtype=wp.vec3),
          far: float, distance: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    ray = wp.mesh_query_ray(mesh, start[i], direction[i], far)
    if ray.result:
        distance[i] = ray.t
        normal[i] = wp.mesh_eval_face_normal(mesh, ray.face)
    else:
        distance[i] = far
        normal[i] = wp.vec3(0.0)


def _vec(x):
    return wp.from_torch(x.reshape(-1, 3), dtype=wp.vec3)


class MeshQueries:
    """All points in world coordinates. Static terrain, outward triangle winding."""

    def __init__(self, mesh):
        self.mesh = mesh
        vertices = wp.to_torch(mesh.points)
        self.device = vertices.device
        z = vertices[:, 2]
        self.top, bottom = torch.stack([z.max()+1., z.min()-1.]).tolist()
        self.far = self.top-bottom

    def _launch(self, kernel, count, args):
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == 'cuda' else None
        wp.launch(kernel, dim=count, inputs=[self.mesh.id, *args], device=self.mesh.device, stream=stream)

    @torch.no_grad()
    def rays(self, origin, direction, far):
        if origin.shape != direction.shape or origin.shape[-1] != 3 or origin.device != self.device:
            raise ValueError("Ray inputs must be matching xyz tensors on the mesh device")
        start = origin.reshape(-1, 3).float().contiguous()
        axis = direction.reshape(-1, 3).float().contiguous()
        distance = start.new_empty(len(start))
        normal = torch.empty_like(start)
        self._launch(_rays, len(start), [_vec(start), _vec(axis), float(far), wp.from_torch(distance), _vec(normal)])
        return distance.view(origin.shape[:-1]), normal.view(origin.shape)

    def height(self, xy, start_z=None, max_distance=None):
        """Exact vertical hit. Stop at grazing faces where height is ill-conditioned."""
        z = torch.full_like(xy[..., 0], self.top) if start_z is None else start_z.detach()
        far = self.far if max_distance is None else min(float(max_distance), 1.e5)
        origin = torch.cat((xy.detach(), z[..., None]), -1)
        down = torch.zeros_like(origin)
        down[..., 2] = -1.
        t, n = self.rays(origin, down, far)
        hit = n.square().sum(-1) > .5
        nz = n[..., 2:]
        slope = -n[..., :2] / torch.where(nz.abs() > .35, nz, 1.)
        slope = torch.where(nz.abs() > .35, slope, 0.)
        h = z - t + ((xy-xy.detach()) * slope).sum(-1)
        return torch.where(hit, h, float('inf'))

    def segments(self, start, end, radius, reach=.09):
        """Continuous segment vs finite triangles. Final axis is [ground, steep].

        The nearest pair is selected without autograd. Envelope theorem gives
        the distance derivative at a unique separated witness. At penetration
        we retain the oriented face normal only for interior projections.
        """
        if start.shape != end.shape or start.shape[-1] != 3 or start.device != self.device or reach <= 0:
            raise ValueError("Expected matching segments on the mesh device and a positive reach")
        with torch.no_grad():
            x = start.reshape(-1, 3).float().contiguous()
            y = end.reshape(-1, 3).float().contiguous()
            alpha = x.new_zeros(len(x)*2)
            pos = x.new_zeros(len(x)*2, 3)
            faces = torch.zeros_like(pos)
            self._launch(_witnesses, len(x), [_vec(x), _vec(y), float(reach), wp.from_torch(alpha),
                                              _vec(pos), _vec(faces)])
            shape = (*start.shape[:-1], 2, 3)
            hit, n = pos.reshape(shape), faces.reshape(shape)
            valid = n.square().sum(-1) > .5
        center = start.unsqueeze(-2) + (end-start).unsqueeze(-2)*alpha.reshape(*shape[:-1], 1)
        delta = center - hit
        with torch.no_grad():
            signed = (delta*n).sum(-1, keepdim=True)
            outside = (delta - n*signed).square().sum(-1, keepdim=True) > 1.e-10
            direction = torch.where(outside, torch.nn.functional.normalize(delta, dim=-1), n)
            direction = torch.where(valid[..., None], direction, 0.)
        d = (delta*direction).sum(-1)
        gap = torch.where(valid, d - radius[..., None], reach)
        # A fixed witness for the discrete solve, differentiable centre of pressure
        # along the selected tangent plane in the backward pass.
        projection = center-d[..., None]*direction
        point = hit + (projection - projection.detach())
        return gap, direction, point, valid

    def contacts(self, frames, samples, radii):
        # Existing Teacher URDF conversion stores (start, midpoint, end) per
        # capsule. Two continuous halves retain separated heel/toe supports.
        capsules = samples.unflatten(-2, (-1, 3))
        segments = torch.stack((capsules[..., :2, :], capsules[..., 1:, :]), -2).flatten(-4, -3)
        radius = radii.unflatten(-1, (-1, 3))[..., :2].flatten(-2)
        endpoints = frames.position[..., None, None, :] + (
            frames.rotation[..., None, None, :, :] @ segments[..., None]).squeeze(-1)
        gap, normal, point, valid = self.segments(endpoints[..., 0, :], endpoints[..., 1, :], radius)
        point = point.flatten(-3, -2)
        point = torch.where(valid.flatten(-2)[..., None], point, frames.position[..., None, :])
        lever = point - frames.position[..., None, :]
        velocity = frames.linear_velocity[..., None, :] + torch.cross(frames.angular_velocity[..., None, :],
                                                                        lever, dim=-1)
        return ContactSet(gap.flatten(-2), normal.flatten(-3, -2), point, velocity, valid.flatten(-2))


class TorsoDepth:
    """Terrain-only pinhole sensor proxy. Network input is metric optical depth, never pose."""

    def __init__(self, mesh_query, shape=(9, 16)):
        self.query = mesh_query
        device = mesh_query.device
        self.offset = torch.tensor([.0487988662, .01, .437802994], device=device)
        self.rotation = quat_to_mat(torch.tensor([.9135367613, .0043633093, .4067366431, 0.], device=device))
        h, w = shape
        v, u = torch.meshgrid(*[(torch.arange(n, device=device)+.5)*(2./n)-1 for n in shape], indexing="ij")
        self.rays = torch.stack([torch.ones_like(u), -u*math.tan(math.radians(89.51)/2),
                                 -v*math.tan(math.radians(58.29)/2)], -1).reshape(h*w, 3)
        self.norm = self.rays.norm(dim=-1)
        self.axes = (self.rays/self.norm[:, None]) @ self.rotation.T

    @torch.no_grad()
    def __call__(self, torso_position, torso_rotation):
        origin = torso_position + (torso_rotation @ self.offset[:, None]).squeeze(-1)
        direction = self.axes @ torso_rotation.transpose(-1, -2)
        t, n = self.query.rays(origin.unsqueeze(-2).expand_as(direction), direction, 5.)
        return torch.where(n.square().sum(-1) > .5, t/self.norm, 2.5).clamp(.1, 2.5)
