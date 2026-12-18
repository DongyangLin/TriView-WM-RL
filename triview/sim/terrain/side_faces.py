"""Differentiable foot distances to steep faces of the original terrain mesh."""

import torch
import warp as wp


SIDE_SEARCH_RADIUS = 0.08
SIDE_MAX_NORMAL_Z = 0.35


@wp.kernel(enable_backward=False)
def _closest_face(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    closest: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh, points[i], SIDE_SEARCH_RADIUS)
    if query.result:
        closest[i] = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        normals[i] = wp.mesh_eval_face_normal(mesh, query.face)
    else:
        closest[i] = points[i]
        normals[i] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def _support_surface(
    mesh: wp.uint64,
    start_z: float,
    max_distance: float,
    xy: wp.array(dtype=wp.vec2),
    height: wp.array(dtype=float),
    normal: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    ray_start = wp.vec3(xy[i][0], xy[i][1], start_z)
    hit = wp.mesh_query_ray(mesh, ray_start, wp.vec3(0.0, 0.0, -1.0), max_distance)
    if hit.result:
        height[i] = start_z - hit.t
        normal[i] = wp.mesh_eval_face_normal(mesh, hit.face)
    else:
        height[i] = 0.0
        normal[i] = wp.vec3(0.0)


class TerrainSupportFaces:
    """Exact original-mesh support planes at the 5×3 sole contact samples."""

    @torch.no_grad()
    def __init__(self, mesh):
        self.mesh = mesh
        z = wp.to_torch(mesh.points)[:, 2]
        bottom, top = torch.stack((z.amin(), z.amax())).tolist()
        self.start_z = top + 1.
        self.max_distance = self.start_z - bottom + 1.

    @torch.no_grad()
    def query(self, xy):
        flat = xy.reshape(-1, 2).to(torch.float32).contiguous()
        height = flat.new_empty(len(flat))
        normal = flat.new_empty(len(flat), 3)
        stream = wp.stream_from_torch(torch.cuda.current_stream(flat.device)) if flat.is_cuda else None
        wp.launch(_support_surface, dim=len(flat),
                  inputs=[self.mesh.id, self.start_z, self.max_distance, wp.from_torch(flat, dtype=wp.vec2)],
                  outputs=[wp.from_torch(height), wp.from_torch(normal, dtype=wp.vec3)],
                  device=self.mesh.device, stream=stream)
        return height.reshape(xy.shape[:-1]).to(xy), normal.reshape(*xy.shape[:-1], 3).to(xy)


class TerrainSideFaces:
    """A static BVH of steep terrain faces; one selected face for each foot sample."""

    @classmethod
    @torch.no_grad()
    def from_warp_mesh(cls, mesh):
        points = wp.to_torch(mesh.points)
        indices = wp.to_torch(mesh.indices).reshape(-1, 3)
        vertices = points[indices.long()]
        cross = torch.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0], dim=-1)
        area = cross.norm(dim=-1)
        steep = (area > 1e-10) & (cross[:, 2].abs() <= SIDE_MAX_NORMAL_Z * area)
        result = cls()
        result.mesh = None
        side_indices = indices[steep].contiguous().flatten()
        if side_indices.numel():
            # Keep the original index winding, so the triangle normal points out of the terrain.
            result.points = mesh.points
            result.indices = wp.from_torch(side_indices, dtype=wp.int32)
            result.mesh = wp.Mesh(points=result.points, indices=result.indices)
        return result

    @torch.no_grad()
    def _nearest(self, points):
        if self.mesh is None:
            return points, torch.zeros_like(points)
        points = points.reshape(-1, 3).to(torch.float32).contiguous()
        closest, normal = torch.empty_like(points), torch.empty_like(points)
        # Share the Torch stream so the outputs can be used without synchronizing the device.
        stream = wp.stream_from_torch(torch.cuda.current_stream(points.device)) if points.is_cuda else None
        wp.launch(_closest_face, dim=points.shape[0], inputs=[self.mesh.id, wp.from_torch(points, dtype=wp.vec3)],
                  outputs=[wp.from_torch(closest, dtype=wp.vec3), wp.from_torch(normal, dtype=wp.vec3)],
                  device=self.mesh.device, stream=stream)
        return closest, normal

    def query(self, points, radii):
        """Return signed gap, outward normal and terrain point for one contact per foot and substep."""
        with torch.no_grad():
            closest, normal = self._nearest(points.detach())
            closest, normal = closest.reshape_as(points).to(points), normal.reshape_as(points).to(points)
            valid = normal.square().sum(-1) > 0.
            gap, _ = _face_gap(points.detach(), closest, normal, radii)
            order = torch.where(valid, gap, float("inf")).argmin(-1, keepdim=True)
            xyz = order[..., None].expand(*order.shape, 3)
            closest = closest.gather(-2, xyz).squeeze(-2)
            normal = normal.gather(-2, xyz).squeeze(-2)
            valid = valid.gather(-1, order).squeeze(-1)
            radius = radii.expand_as(gap).gather(-1, order).squeeze(-1)
        point = points.gather(-2, xyz).squeeze(-2)
        gap, signed = _face_gap(point, closest, normal, radius)
        projected = point - signed[..., None] * normal
        application = closest + (projected - projected.detach())
        return torch.where(valid, gap, SIDE_SEARCH_RADIUS), normal, application, valid


def _face_gap(point, closest, normal, radius):
    displacement = point - closest
    signed = (displacement * normal).sum(-1)
    off_face = displacement - signed[..., None] * normal
    # A point with a projection outside the triangle is separated from its
    # finite face by the Euclidean distance to the edge, regardless of half-space.
    # The small tolerance suppresses barycentric roundoff on coplanar seams.
    on_face = off_face.square().sum(dim=-1) <= (5.e-5 ** 2)
    face_distance = torch.where(on_face, signed, displacement.norm(dim=-1))
    return face_distance - radius, signed
