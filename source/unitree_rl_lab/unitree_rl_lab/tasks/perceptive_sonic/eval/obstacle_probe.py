"""Explicit eval-only obstacle packs; never imported by training configs.

Historical boxes source is vendored verbatim from commit
4d02899267730454fd92e6ebd945a52997d27880. No silently aliased geometry names.
These single-type square packs are diagnostics, not the formal mixed v8 mesh.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


PROTOCOL = "obstacle_distribution_probe_v1"
VARIANTS = {"discrete": "discrete_obstacles", "historical_boxes": "scattered_boxes",
            "revised_boxes": "scattered_boxes"}
HISTORICAL_SHA256 = "67a5c0c93642bc9c83662fba796c9040ec7ee507a067cf7b67570374c9779ddf"


def validate_probe(variant: str, terrain_names: set[str]) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown obstacle diagnostic variant {variant!r}")
    expected = {VARIANTS[variant]}
    if terrain_names != expected:
        raise ValueError(f"Obstacle probe {variant} requires ONLY {expected}; got {terrain_names}")


def apply_obstacle_probe(env_cfg, variant: str, terrain_names: set[str], seed: int) -> dict:
    if not variant:
        return {}
    validate_probe(variant, terrain_names)
    from ..terrain_cfg import PECP_SONIC_BASELINE_E_TERRAIN_CFG
    from ..terrains.scattered_boxes import MeshScatteredBoxesTerrainCfg
    from .historical_scattered_boxes_4d02899 import MeshScatteredBoxesTerrainCfg as OldBoxesCfg

    historical = Path(__file__).with_name("historical_scattered_boxes_4d02899.py")
    historical_sha = hashlib.sha256(historical.read_bytes()).hexdigest()
    if historical_sha != HISTORICAL_SHA256:
        raise RuntimeError("Frozen historical boxes source checksum mismatch")
    generator = copy.deepcopy(PECP_SONIC_BASELINE_E_TERRAIN_CFG)
    if variant == "discrete":
        cfg = copy.deepcopy(generator.sub_terrains["discrete_obstacles"])
    elif variant == "historical_boxes":
        cfg = OldBoxesCfg(platform_width=2., border_width=.5)
    else:
        cfg = MeshScatteredBoxesTerrainCfg(platform_width=3., border_width=.5)
    cfg.proportion = 1.
    generator.sub_terrains = {VARIANTS[variant]: cfg}
    generator.num_cols = 8
    generator.num_rows = 12
    generator.seed = int(seed)
    generator.use_cache = False
    generator.curriculum = True
    env_cfg.scene.terrain.terrain_generator = generator
    source = Path(__file__).parent.parent / "terrains/scattered_boxes.py"
    config_json = json.dumps(generator.to_dict(), sort_keys=True, default=str)
    return {"obstacle_probe_protocol": PROTOCOL, "obstacle_probe_variant": variant,
            "obstacle_probe_historical_sha256": historical_sha,
            "obstacle_probe_revised_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "obstacle_probe_layout": "square10m_rows12_cols8_single_type",
            "obstacle_probe_config_json": config_json,
            "obstacle_probe_config_sha256": hashlib.sha256(config_json.encode()).hexdigest(),
            "obstacle_probe_seed": int(seed)}
