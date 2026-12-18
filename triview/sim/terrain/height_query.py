"""World-frame terrain queries using offline height fields or live Isaac Lab raycasts."""

from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
import torch


@runtime_checkable
class TerrainHeightQuery(Protocol):
    """Minimal height interface shared by offline HF and Isaac mesh queries."""

    def sample_heights(self, xy_w: torch.Tensor) -> torch.Tensor:
        """``xy_w`` ``(..., 2)`` → ``(...)`` terrain z."""

    def sample_sole_patch(
        self,
        center_xy: torch.Tensor,
        yaw: torch.Tensor,
        *,
        shape: tuple[int, int] = (21, 21),
        spacing: tuple[float, float] = (0.02, 0.02),
    ) -> torch.Tensor:
        """Yaw-aligned height patch ``(..., H, W)`` centered at ``center_xy``."""


def _sample_sole_patch_via_heights(
    query: TerrainHeightQuery,
    center_xy: torch.Tensor,
    yaw: torch.Tensor,
    *,
    shape: tuple[int, int],
    spacing: tuple[float, float],
) -> torch.Tensor:
    if center_xy.ndim == 1:
        center_xy = center_xy.unsqueeze(0)
        yaw = yaw.reshape(1)
        squeeze = True
    else:
        squeeze = False
    n = int(center_xy.shape[0])
    h, w = (int(shape[0]), int(shape[1]))
    dx, dy = (float(spacing[0]), float(spacing[1]))
    xs = (torch.arange(h, device=center_xy.device, dtype=center_xy.dtype) - (h - 1) / 2.0) * dx
    ys = (torch.arange(w, device=center_xy.device, dtype=center_xy.dtype) - (w - 1) / 2.0) * dy
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    c = torch.cos(yaw).view(n, 1, 1)
    s = torch.sin(yaw).view(n, 1, 1)
    lx = gx.unsqueeze(0).expand(n, -1, -1)
    ly = gy.unsqueeze(0).expand(n, -1, -1)
    wx = center_xy[:, 0:1, None] + c * lx - s * ly
    wy = center_xy[:, 1:2, None] + s * lx + c * ly
    xy = torch.stack([wx, wy], dim=-1)
    z = query.sample_heights(xy.reshape(-1, 2)).reshape(n, h, w)
    return z[0] if squeeze else z


class IsaacMeshHeightQuery:
    """Raycast the ground mesh registered by the scene's terrain sensor.

    Args:
        env: Live Isaac Lab env (mesh must already be loaded).
        mesh_sensor_name: Sensor that owns ``mesh_prim_paths`` (default torso scanner).
        ray_start_height: Added above a reference Z for ray origins.
        ray_max_distance: Max cast length (m).
        reference_z: If set, all rays start at ``reference_z + ray_start_height``;
            otherwise uses ``env_origins.z`` (per-query broadcast).
        preserve_misses: Return NaN for ray misses (evaluation coverage auditing).
            Default False preserves the historical training fallback.
    """

    live_mesh_backed: bool = True

    def __init__(
        self,
        env: Any,
        *,
        mesh_sensor_name: str = "height_scanner",
        ray_start_height: float = 2.5,
        ray_max_distance: float = 8.0,
        reference_z: float | None = None,
        preserve_misses: bool = False,
    ) -> None:
        from isaaclab.sensors import RayCaster

        self.env = env
        self.mesh_sensor_name = str(mesh_sensor_name)
        self.ray_start_height = float(ray_start_height)
        self.ray_max_distance = float(ray_max_distance)
        self.reference_z = reference_z
        self.preserve_misses = bool(preserve_misses)
        self.live_mesh_backed = True
        sensors = getattr(getattr(env, "scene", None), "sensors", None)
        if not sensors or mesh_sensor_name not in sensors:
            raise RuntimeError(
                f"IsaacMeshHeightQuery: sensor {mesh_sensor_name!r} missing on env.scene"
            )
        scanner = sensors[mesh_sensor_name]
        mesh_path = scanner.cfg.mesh_prim_paths[0]
        meshes = getattr(RayCaster, "meshes", None)
        mesh = meshes.get(mesh_path) if meshes else None
        if mesh is None and meshes:
            mesh = meshes.get((mesh_path, scanner.device))
        if mesh is None:
            raise RuntimeError(
                f"IsaacMeshHeightQuery: mesh {mesh_path!r} not in RayCaster.meshes (create env / reset first so the ground mesh is registered)"
            )
        self._mesh_path = mesh_path
        self._mesh = mesh

    @property
    def mesh_prim_path(self) -> str:
        return str(self._mesh_path)

    def sample_heights(self, xy_w: torch.Tensor) -> torch.Tensor:
        from isaaclab.utils.warp import raycast_mesh

        xy = xy_w.to(dtype=torch.float32)
        leading = xy.shape[:-1]
        flat = xy.reshape(-1, 2)
        n = int(flat.shape[0])
        if n == 0:
            return xy.new_zeros(leading)
        if self.reference_z is not None:
            z0 = float(self.reference_z)
        else:
            origins = self.env.scene.env_origins
            z0 = float(origins[:, 2].mean().item()) if origins is not None else 0.0
        starts = flat.new_zeros(n, 3)
        starts[:, :2] = flat
        starts[:, 2] = z0 + self.ray_start_height
        dirs = flat.new_zeros(n, 3)
        dirs[:, 2] = -1.0
        hit = raycast_mesh(
            starts.unsqueeze(0), dirs.unsqueeze(0), mesh=self._mesh, max_dist=self.ray_max_distance
        )[0]
        if hit.ndim >= 3:
            hit_z = hit[0, ..., 2]
        elif hit.ndim == 2:
            hit_z = hit[..., 2]
        else:
            hit_z = hit
        hit_z = hit_z.reshape(n)
        fallback = float("nan") if self.preserve_misses else z0
        hit_z = torch.where(torch.isfinite(hit_z), hit_z, hit_z.new_full((n,), fallback))
        out = hit_z.to(dtype=xy_w.dtype)
        return out.reshape(leading) if leading else out.reshape(())

    def sample_sole_patch(
        self,
        center_xy: torch.Tensor,
        yaw: torch.Tensor,
        *,
        shape: tuple[int, int] = (21, 21),
        spacing: tuple[float, float] = (0.02, 0.02),
    ) -> torch.Tensor:
        return _sample_sole_patch_via_heights(self, center_xy, yaw, shape=shape, spacing=spacing)


def make_height_query_for_env(env: Any, **kwargs) -> IsaacMeshHeightQuery:
    """Factory used by acceptance / future ``_refresh_contact_keyframe_repair_batch``."""
    base = env.unwrapped if hasattr(env, "unwrapped") else env
    return IsaacMeshHeightQuery(base, **kwargs)
