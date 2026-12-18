"""A world-frame elevation grid rasterized once from the simulator mesh."""

import math

import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _rasterize(
    mesh: wp.uint64,
    x0: float,
    y0: float,
    spacing: float,
    ny: int,
    start_z: float,
    max_distance: float,
    heights: wp.array(dtype=float),
):
    index = wp.tid()
    point = wp.vec3(x0 + float(index // ny) * spacing, y0 + float(index % ny) * spacing, start_z)
    hit = wp.mesh_query_ray(mesh, point, wp.vec3(0.0, 0.0, -1.0), max_distance)
    if hit.result:
        heights[index] = start_z - hit.t
    else:
        heights[index] = wp.inf


class TerrainHeightfield:
    def __init__(self, heights, origin_xy, resolution, *, bounds=None):
        if heights.ndim != 2 or min(heights.shape) < 2 or resolution <= 0:
            raise ValueError("An elevation grid needs two axes and positive resolution")
        self.heights = heights
        self.origin_xy = tuple(origin_xy)
        self.resolution = resolution
        self.nx, self.ny = heights.shape
        self.bounds = bounds if bounds is not None else (
            self.origin_xy,
            (self.origin_xy[0] + (self.nx - 1) * resolution, self.origin_xy[1] + (self.ny - 1) * resolution),
        )

    @classmethod
    @torch.no_grad()
    def from_warp_mesh(cls, mesh, resolution=0.04):
        if resolution <= 0:
            raise ValueError("Elevation grid resolution must be positive")
        points = wp.to_torch(mesh.points)
        lower, upper = torch.stack((points.amin(dim=0), points.amax(dim=0))).tolist()
        # Snap to one world-space lattice across every tile, with a padded cell
        # on each side. Queries still check the real mesh bounds.
        low_cell = [math.floor(value / resolution) - 1 for value in lower[:2]]
        high_cell = [math.ceil(value / resolution) + 1 for value in upper[:2]]
        nx, ny = [hi - lo + 1 for lo, hi in zip(low_cell, high_cell, strict=True)]
        origin = tuple(cell * resolution for cell in low_cell)
        start_z = upper[2] + 1.0
        max_distance = start_z - lower[2] + 1.0
        values = torch.empty(nx * ny, dtype=torch.float32, device=points.device)
        wp.launch(
            _rasterize, dim=values.numel(),
            inputs=[mesh.id, *origin, resolution, ny, start_z, max_distance, wp.from_torch(values)],
            device=mesh.device,
        )
        wp.synchronize_device(mesh.device)
        bounds = (tuple(lower[:2]), tuple(upper[:2]))
        return cls(values.view(nx, ny), origin, resolution, bounds=bounds)

    @torch.no_grad()
    def support_field(self):
        """TGI's Gaussian-smoothed map of surfaces above local gaps."""
        from torch.nn import functional as F

        window, hole_depth, sigma = .5, .25, .05
        k = max(3, int(round(window / self.resolution)) | 1)
        heights = self.heights[None, None].cpu()
        heights = torch.where(torch.isfinite(heights), heights, -torch.inf)
        # Separable max pooling equals the square max filter at lower cost.
        top = F.max_pool2d(heights, (k, 1), stride=1, padding=(k // 2, 0))
        top = F.max_pool2d(top, (1, k), stride=1, padding=(0, k // 2))
        solid = (heights > top - hole_depth).float()
        radius = max(1, round(3 * sigma / self.resolution))
        x = torch.arange(-radius, radius + 1) * self.resolution
        kernel = torch.exp(-.5 * (x / sigma).square())
        kernel /= kernel.sum()
        support = F.conv2d(F.pad(solid, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
        support = F.conv2d(F.pad(support, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
        return TerrainHeightfield(support[0, 0].to(self.heights.device), self.origin_xy,
                                  self.resolution, bounds=self.bounds)

    def query(self, xy, *, nearest=False):
        """Read world XY. Nearest mode keeps bilinear derivatives."""
        x, y = xy.unbind(dim=-1)
        lower, upper = self.bounds
        inside = (x >= lower[0]) & (x <= upper[0]) & (y >= lower[1]) & (y <= upper[1])
        x = torch.where(inside, (x - self.origin_xy[0]) / self.resolution, 0.0).clamp(0, self.nx - 1)
        y = torch.where(inside, (y - self.origin_xy[1]) / self.resolution, 0.0).clamp(0, self.ny - 1)
        ix = x.floor().long().clamp_max(self.nx - 2)
        iy = y.floor().long().clamp_max(self.ny - 2)
        dx, dy = x - ix, y - iy

        closest = self.heights[x.round().long(), y.round().long()].to(xy)
        valid = inside & torch.isfinite(closest)
        safe_closest = torch.where(valid, closest, 0.)

        def corner(i, j):
            h = self.heights[i, j].to(xy)
            return torch.where(torch.isfinite(h), h, safe_closest)

        bottom = torch.lerp(corner(ix, iy), corner(ix + 1, iy), dx)
        top = torch.lerp(corner(ix, iy + 1), corner(ix + 1, iy + 1), dx)
        height = torch.lerp(bottom, top, dy)
        if nearest:
            height = safe_closest + (height - height.detach())
        return torch.where(valid, height, float("inf"))
