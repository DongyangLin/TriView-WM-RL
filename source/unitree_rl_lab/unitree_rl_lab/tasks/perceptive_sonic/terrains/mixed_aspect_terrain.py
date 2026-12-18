"""Compose square and long-strip terrain banks into one Isaac Lab mesh.

Isaac Lab's :class:`TerrainGenerator` deliberately applies one ``size`` to
every sub-terrain.  That is incompatible with PECP: the legacy terrain suite
is defined on 10 x 10 m square tiles, while a forward course needs a genuinely
narrow 18 x 1.2 m strip.  This adapter builds two unmodified stock generators
and concatenates their meshes and ``(level, type)`` origin tables.

The public contract remains exactly what ``TerrainImporter`` expects:
``terrain_mesh``, ``terrain_origins[num_levels, num_types, 3]`` and
``flat_patches``.  Consequently reset, curriculum and Phase-A continue to
index one terrain-type axis; only the physical bank supplying a column differs.
"""

from __future__ import annotations

import copy
from dataclasses import MISSING

import numpy as np
import trimesh

from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.utils import configclass


def _column_names(sub_terrains: dict, num_cols: int) -> list[str]:
    """Mirror Isaac Lab's deterministic curriculum column assignment."""
    names = list(sub_terrains.keys())
    if not names:
        return ["unknown"] * int(num_cols)
    proportions = np.asarray(
        [max(float(getattr(sub_terrains[name], "proportion", 0.0)), 0.0) for name in names],
        dtype=np.float64,
    )
    total = float(proportions.sum())
    if total <= 0.0:
        return ["unknown"] * int(num_cols)
    cdf = np.cumsum(proportions / total)
    out: list[str] = []
    for col in range(int(num_cols)):
        index = int(np.min(np.where(col / max(int(num_cols), 1) + 0.001 < cdf)[0]))
        out.append(names[index])
    return out


@configclass
class MixedAspectTerrainGeneratorCfg(TerrainGeneratorCfg):
    """Generator config with a 10 x 10 bank and an 18 x 1.2 strip bank."""

    normal_size: tuple[float, float] = (10.0, 10.0)
    strip_size: tuple[float, float] = (18.0, 1.2)
    normal_num_cols: int = 23
    strip_num_cols: int = 10
    strip_bank_gap: float = 10.0
    strip_column_gap: float = 2.0
    """Clear width between neighboring strips, filled by a base-height plane."""
    strip_gap_platform_depth: float = 1.0
    """Downward thickness of the base-height fill platforms."""
    strip_gap_overlap: float = 0.1
    """Extra half-overlap so fill platforms seal against strip edges (no hairline voids)."""
    normal_sub_terrains: dict = MISSING
    strip_sub_terrains: dict = MISSING

    def column_type_names(self) -> list[str]:
        """Type name for each concatenated terrain column, in origin order."""
        return _column_names(self.normal_sub_terrains, self.normal_num_cols) + _column_names(
            self.strip_sub_terrains, self.strip_num_cols
        )


class MixedAspectTerrainGenerator:
    """Two native aspect-ratio banks exposed through the stock generator API."""

    def __init__(self, cfg: MixedAspectTerrainGeneratorCfg, device: str = "cpu"):
        if int(cfg.num_cols) != int(cfg.normal_num_cols) + int(cfg.strip_num_cols):
            raise ValueError(
                "MixedAspectTerrainGeneratorCfg.num_cols must equal "
                "normal_num_cols + strip_num_cols."
            )
        if int(cfg.num_rows) <= 0:
            raise ValueError("MixedAspectTerrainGeneratorCfg.num_rows must be positive.")
        self.cfg = cfg
        self.device = device

        normal = TerrainGenerator(
            self._bank_cfg(
                cfg,
                size=cfg.normal_size,
                num_cols=cfg.normal_num_cols,
                sub_terrains=cfg.normal_sub_terrains,
            ),
            device=device,
        )
        strip_mesh, strip_origins, strip_gap_meshes = self._separated_strip_bank(cfg, device)

        # ``TerrainGenerator`` lays out its assembled mesh in positive grid
        # coordinates (rather than centering the *whole bank* at the origin).
        # Therefore derive the translation from the actual mesh bounds.  The
        # old centre-to-centre expression placed the strip bank inside the
        # square bank: named strip origins then selected an overlapping square
        # tile in video/eval despite carrying the correct column index.
        normal_y_max = float(normal.terrain_mesh.bounds[1, 1])
        strip_y_min = float(strip_mesh.bounds[0, 1])
        strip_y_shift = normal_y_max + float(cfg.strip_bank_gap) - strip_y_min
        strip_mesh.apply_translation((0.0, strip_y_shift, 0.0))
        strip_origins[..., 1] += strip_y_shift
        for mesh in strip_gap_meshes:
            mesh.apply_translation((0.0, strip_y_shift, 0.0))

        self.terrain_mesh = trimesh.util.concatenate(
            (normal.terrain_mesh, strip_mesh, *strip_gap_meshes)
        )
        self.terrain_origins = np.concatenate((normal.terrain_origins, strip_origins), axis=1)
        # PECP does not currently request TerrainGenerator flat-patch samples.
        # Keep a real empty mapping rather than silently returning one bank's
        # incompatible column shape.
        self.flat_patches = {}

    @staticmethod
    def _bank_cfg(
        cfg: MixedAspectTerrainGeneratorCfg,
        *,
        size: tuple[float, float],
        num_cols: int,
        sub_terrains: dict,
    ) -> TerrainGeneratorCfg:
        bank = copy.deepcopy(cfg)
        bank.class_type = TerrainGenerator
        bank.size = tuple(float(v) for v in size)
        bank.num_cols = int(num_cols)
        bank.border_width = 0.0
        bank.sub_terrains = copy.deepcopy(sub_terrains)
        return bank

    def _separated_strip_bank(
        self, cfg: MixedAspectTerrainGeneratorCfg, device: str
    ) -> tuple[trimesh.Trimesh, np.ndarray, list[trimesh.Trimesh]]:
        """Build native-width strips with deterministic base-height fills.

        A stock generator cannot insert spacing between columns.  Generating
        one strip column at a time keeps its origin/height-field semantics
        exact, then a 3.2 m pitch (1.2 m course + 2.0 m fill) is applied.
        """
        names = _column_names(cfg.strip_sub_terrains, cfg.strip_num_cols)
        meshes: list[trimesh.Trimesh] = []
        origins = np.zeros((cfg.num_rows, cfg.strip_num_cols, 3), dtype=np.float32)
        pitch = float(cfg.strip_size[1]) + float(cfg.strip_column_gap)
        center_offset = 0.5 * (int(cfg.strip_num_cols) - 1)
        for col, name in enumerate(names):
            sub_cfg = copy.deepcopy(cfg.strip_sub_terrains[name])
            sub_cfg.proportion = 1.0
            one_cfg = self._bank_cfg(
                cfg,
                size=cfg.strip_size,
                num_cols=1,
                sub_terrains={name: sub_cfg},
            )
            # Strip courses use a custom mesh wrapper; never reuse stock HF-rim caches.
            one_cfg.use_cache = False
            # Same master seed remains reproducible, while duplicate terrain
            # type columns receive independent row-wise difficulty jitter.
            if cfg.seed is not None:
                one_cfg.seed = int(cfg.seed) + 1009 * int(col)
            one = TerrainGenerator(one_cfg, device=device)
            y_offset = (float(col) - center_offset) * pitch
            one.terrain_mesh.apply_translation((0.0, y_offset, 0.0))
            meshes.append(one.terrain_mesh)
            origins[:, col] = one.terrain_origins[:, 0]
            origins[:, col, 1] += y_offset

        fills = self._strip_gap_platforms(cfg, pitch=pitch, center_offset=center_offset)
        return trimesh.util.concatenate(meshes), origins, fills

    @staticmethod
    def _strip_gap_platforms(
        cfg: MixedAspectTerrainGeneratorCfg,
        *,
        pitch: float,
        center_offset: float,
    ) -> list[trimesh.Trimesh]:
        """Fill the strip bank with a solid base-height slab (no inter-thread voids).

        A single overlapping slab covers every strip and every inter-strip gap.
        Per-gap boxes left hairline openings where HF strip edges and box faces
        met at exactly ``±strip_size[1]/2``; the overlap seals those seams.
        """
        depth = float(cfg.strip_gap_platform_depth)
        overlap = max(float(cfg.strip_gap_overlap), 0.0)
        n_cols = int(cfg.strip_num_cols)
        if depth <= 0.0 or n_cols <= 0:
            return []
        strip_y = float(cfg.strip_size[1])
        x_extent = float(cfg.num_rows) * float(cfg.strip_size[0]) + 2.0 * overlap
        y_min = -center_offset * pitch - 0.5 * strip_y - overlap
        y_max = (float(n_cols - 1) - center_offset) * pitch + 0.5 * strip_y + overlap
        y_span = y_max - y_min
        if y_span <= 0.0:
            return []
        y_center = 0.5 * (y_min + y_max)
        # Top face is exactly z=0, i.e. the long-course spawn/valley base.
        mesh = trimesh.creation.box(extents=(x_extent, y_span, depth))
        mesh.apply_translation((0.0, y_center, -0.5 * depth))
        return [mesh]


# ``TerrainImporter`` instantiates ``cfg.class_type``.  Assign after both
# classes are defined so configclass retains normal dataclass construction.
MixedAspectTerrainGeneratorCfg.class_type = MixedAspectTerrainGenerator
