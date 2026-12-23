"""Batched optical-Z camera with link-local, shared visual mesh BVHs."""

import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import warp as wp

from triview.rssm import vision
from triview.training.rotations import quat_to_mat


@wp.kernel
def _cast(
    terrain: wp.uint64,
    meshes: wp.array(dtype=wp.uint64),
    ids: wp.array(dtype=int),
    bounds: wp.array(dtype=wp.vec4),
    origins: wp.array(dtype=wp.vec3),
    directions: wp.array2d(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    norm: wp.array(dtype=float),
    fresh: wp.array(dtype=wp.bool),
    out: wp.array2d(dtype=float),
):
    env, ray = wp.tid()
    if not fresh[env]:
        return
    o = origins[env]
    d = directions[env, ray]
    ground = wp.mesh_query_ray(terrain, o, d, 2000000.0)
    best = float(2000000.0)
    if ground.result and ground.t > 0.1:
        best = ground.t
    for i in range(meshes.shape[0]):
        link = ids[i]
        inv = wp.transpose(rotations[env, link])
        local_o = inv * (o - positions[env, link])
        local_d = inv * d
        # Conservative local bounding sphere. Query the original triangle BVH
        # for every possible hit, including rays starting inside the sphere.
        sphere = bounds[i]
        center = wp.vec3(sphere[0], sphere[1], sphere[2])
        rel = center - local_o
        along = wp.max(0.0, wp.dot(rel, local_d))
        if (wp.dot(rel, rel) - sphere[3]) * wp.dot(local_d, local_d) > along * along:
            continue
        hit = wp.mesh_query_ray(meshes[i], local_o, local_d, best)
        if hit.result and hit.t > 0.1:
            best = hit.t
    out[env, ray] = wp.min(1000000.0, best / norm[ray])


@wp.kernel
def _artifacts(
    image: wp.array3d(dtype=float), seeds: wp.array(dtype=int), i: int, mask: wp.array3d(dtype=float)
):
    # Student samples a 25x25 patch with a one-pixel zero border via
    # grid_sample(align_corners=False). Evaluate its separable tent directly.
    b, y, x = wp.tid()
    full = int(i == 0)
    prob = wp.where(i == 0, 0.001, 0.0001)
    state = wp.rand_init(seeds[i], (b * 36 + y) * 64 + x)
    if wp.randf(state) >= prob or (full == 0 and image[b, y, x] <= 0.0):
        return
    h = wp.clamp(2.0 + wp.randn(state) * 0.5, 0.0, 36.0)
    w = wp.clamp(2.0 + wp.randn(state) * 0.5, 0.0, 64.0)
    if full == 1:
        h = wp.clamp(62.0 + wp.randn(state) * 1.5, 0.0, 36.0)
        w = wp.clamp(3.0 + wp.randn(state) * 0.01, 0.0, 64.0)
    if h <= 0.0 or w <= 0.0:
        return
    top = wp.max(0.0, float(y) - h * 0.5)
    bottom = wp.min(36.0, float(y) + h * 0.5)
    left = wp.max(0.0, float(x) - w * 0.5)
    right = wp.min(64.0, float(x) + w * 0.5)
    for row in range(wp.max(0, int(top) - 1), wp.min(36, int(bottom) + 1)):
        v = (float(row) * 72.0 / 35.0 - top - bottom) / (bottom - top)
        for col in range(wp.max(0, int(left) - 1), wp.min(64, int(right) + 1)):
            u = (float(col) * 128.0 / 63.0 - left - right) / (right - left)
            alpha = wp.clamp(12.0 - 12.5 * wp.abs(u), 0.0, 1.0) * wp.clamp(12.0 - 12.5 * wp.abs(v), 0.0, 1.0)
            wp.atomic_add(mask, b, row, col, alpha)


def visual_meshes(urdf, names, device):
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    def vector(node, key, default="0 0 0"):
        return np.fromstring(node.get(key, default) if node is not None else default, sep=" ")

    def transform(node):
        origin = node.find("origin")
        mat = np.eye(4)
        mat[:3, :3] = Rotation.from_euler("xyz", vector(origin, "rpy")).as_matrix()
        mat[:3, 3] = vector(origin, "xyz")
        return mat

    root = ET.parse(urdf)
    fixed = {
        j.find("child").get("link"): (j.find("parent").get("link"), transform(j))
        for j in root.findall("joint[@type='fixed']")
    }
    groups = {name: [] for name in names}
    for link in root.findall("link"):
        name = link.get("name")
        pose = np.eye(4)
        while name in fixed:
            name, relative = fixed[name]
            pose = relative @ pose
        for item in link.findall("visual"):
            mesh = item.find("geometry/mesh")
            if mesh is None:
                raise ValueError(f"Unsupported G1 visual primitive on {name}")
            path = Path(urdf).parents[2] / mesh.get("filename").removeprefix("package://unitree_description/")
            obj = trimesh.load_mesh(path, process=False)
            obj.apply_scale(vector(mesh, "scale", "1 1 1"))
            obj.apply_transform(pose @ transform(item))
            groups[name].append(obj)
    for name, meshes in groups.items():
        if meshes:
            obj = trimesh.util.concatenate(meshes)
            center = obj.bounds.mean(axis=0)
            radius = np.linalg.norm(obj.vertices - center, axis=1).max() + 0.002
            yield names.index(name), (*center, radius**2), wp.Mesh(
                wp.array(obj.vertices, dtype=wp.vec3, device=device),
                wp.array(obj.faces.reshape(-1), dtype=int, device=device),
            )


class StudentDepth:
    def __init__(self, query, names, urdf):
        self.query = query
        device = query.device
        self.torso = names.index("torso_link")
        ids, bounds, self.meshes = zip(*visual_meshes(urdf, names, query.mesh.device))
        self.bounds = wp.array(list(bounds), dtype=wp.vec4, device=query.mesh.device)
        self.ids = wp.array(ids, dtype=int, device=query.mesh.device)
        self.handles = wp.array([m.id for m in self.meshes], dtype=wp.uint64, device=query.mesh.device)
        self.offset = torch.tensor([0.0487988662332928, 0.01, 0.4378029937970051], device=device)
        rotation = quat_to_mat(
            torch.tensor([0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0], device=device)
        )
        v, u = torch.meshgrid(torch.arange(36, device=device), torch.arange(64, device=device), indexing="ij")
        rays = torch.stack(
            (
                torch.ones_like(u),
                (31.5 - u) * (1.9829684971963653 / 64),
                (17.5 - v) * (1.1152440419261633 / 36),
            ),
            -1,
        ).reshape(-1, 3)
        self.norm = rays.norm(dim=-1)
        self.axes = (rays / self.norm[:, None]) @ rotation.T
        self.values = torch.tensor([0.0, 0.25, 0.5, 1.0, 3.0], device=device)

    @torch.no_grad()
    def raw(self, positions, rotations, fresh):
        R = rotations[:, self.torso]
        origin = positions[:, self.torso] + (R @ self.offset[:, None]).squeeze(-1)
        direction = self.axes @ R.transpose(-1, -2)
        out = origin.new_zeros(len(origin), 36 * 64)
        stream = wp.stream_from_torch(torch.cuda.current_stream(out.device)) if out.is_cuda else None
        wp.launch(
            _cast,
            dim=out.shape,
            inputs=[
                self.query.mesh.id,
                self.handles,
                self.ids,
                self.bounds,
                wp.from_torch(origin.contiguous(), wp.vec3),
                wp.from_torch(direction.contiguous(), wp.vec3),
                wp.from_torch(positions.detach().contiguous(), wp.vec3),
                wp.from_torch(rotations.detach().contiguous(), wp.mat33),
                wp.from_torch(self.norm),
                wp.from_torch(fresh.contiguous()),
                wp.from_torch(out),
            ],
            device=self.query.mesh.device,
            stream=stream,
        )
        return out.view(-1, 36, 64)

    def noise(self, raw):
        seeds = torch.randint(2**30, (3,), device=raw.device, dtype=torch.int32)

        def mask(image, i):
            out = torch.zeros_like(image)
            stream = wp.stream_from_torch(torch.cuda.current_stream(raw.device)) if raw.is_cuda else None
            wp.launch(
                _artifacts,
                dim=raw.shape,
                inputs=[wp.from_torch(image), wp.from_torch(seeds), i, wp.from_torch(out)],
                device=self.query.mesh.device,
                stream=stream,
            )
            return out.clamp_max_(1.0)

        # The source overwrites every full-block pixel in each permutation
        # iteration. Only the final (uniformly chosen) value and mask survive.
        value = self.values[torch.randint(5, (1,), device=raw.device)]
        x = vision.stereo(
            raw, torch.rand_like(raw), torch.rand_like(raw), torch.rand_like(raw), mask(raw, 0), value
        )
        x = x * (1 - mask(x, 1))
        return vision.blur(torch.lerp(x, torch.full_like(x, 30.0), mask(x, 2)))

    def capture(self, positions, rotations, fresh):
        return self.noise(self.raw(positions, rotations, fresh))
