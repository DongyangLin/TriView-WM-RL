"""Motion--terrain compatibility contract for narrow long-course tiles.

The long stair/slope bank is only 1.2 m wide.  A reference that drifts too far
in its initial-heading lateral direction is therefore not a meaningful terrain
adaptation sample: it leaves the physical course before the policy can solve a
foot-placement problem.

Catalog versions ship different deterministic subset dirs:

* v8: ``long_strip_lateral_le_0p5m`` (heading-local |y| ≤ 0.5 m)
* v7: ``long_strip_lateral_le_0p6m`` (heading-local |y| ≤ 0.6 m)

``subset_dir="auto"`` (default) picks the first existing candidate so the same
tracking_z / eval code can reproduce v7 runs and train on v8 without cfg forks.
This module deliberately contains no Isaac dependency so both training reset
code and offline schedule generation can use the same key semantics.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable

LONG_STRIP_TERRAIN_NAMES = frozenset({"long_stair_course", "long_slope_course"})
LONG_STRIP_SUBSET_DIR_CANDIDATES = ("long_strip_lateral_le_0p5m", "long_strip_lateral_le_0p6m")
DEFAULT_LONG_STRIP_SUBSET_DIR = "auto"
_MANIFEST_NAME = "long_strip_subset_manifest.json"


def motion_key_aliases(key: str) -> set[str]:
    """Return stable spellings accepted by MotionLib/catalog manifests."""
    raw = str(key).replace("\\", "/")
    without_ext = raw[:-4] if raw.endswith(".pkl") else raw
    base = without_ext.rsplit("/", 1)[-1]
    return {raw, without_ext, base}


def resolve_long_strip_subset_dir(
    motion_root: str | Path, subset_dir: str | None = DEFAULT_LONG_STRIP_SUBSET_DIR
) -> str:
    """Resolve ``subset_dir`` against a motion-lib split root.

    ``auto`` / empty / ``None`` → first existing candidate under ``motion_root``.
    An explicit directory name is returned unchanged (caller still validates).
    """
    root = Path(motion_root).expanduser().resolve()
    token = "auto" if subset_dir is None else str(subset_dir).strip()
    if not token or token.lower() in {"auto", "*"}:
        for name in LONG_STRIP_SUBSET_DIR_CANDIDATES:
            if (root / name / _MANIFEST_NAME).is_file():
                return name
        tried = ", ".join((repr(n) for n in LONG_STRIP_SUBSET_DIR_CANDIDATES))
        raise FileNotFoundError(
            f"long-strip terrain requires a compatibility subset under {root} (tried {tried}). Use a v7 root with `long_strip_lateral_le_0p6m` or a v8 root with `long_strip_lateral_le_0p5m`, or disable long-strip terrain."
        )
    return token


def load_long_strip_compatible_keys(
    motion_root: str | Path, *, subset_dir: str = DEFAULT_LONG_STRIP_SUBSET_DIR
) -> set[str]:
    """Read the lateral-displacement subset manifest under one split root."""
    root = Path(motion_root).expanduser().resolve()
    resolved = resolve_long_strip_subset_dir(root, subset_dir)
    path = root / resolved / _MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"long-strip terrain requires the compatibility subset manifest: {path}. Use a v7 root with `long_strip_lateral_le_0p6m` or a v8 root with `long_strip_lateral_le_0p5m` (requested subset_dir={subset_dir!r} → {resolved!r}), or disable long-strip terrain."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    motions = payload.get("motions")
    if not isinstance(motions, list):
        raise ValueError(f"invalid long-strip subset manifest (motions missing): {path}")
    keys = {
        str(row["key"])
        for row in motions
        if isinstance(row, dict) and isinstance(row.get("key"), str) and row["key"]
    }
    if not keys:
        raise ValueError(f"long-strip subset manifest contains no motion keys: {path}")
    return keys


def compatible_catalog_indices(catalog_keys: Iterable[str], compatible_keys: set[str]) -> list[int]:
    """Indices whose key aliases intersect the manifest's canonical keys."""
    manifest_aliases = compatible_key_aliases(compatible_keys)
    return [
        index
        for index, key in enumerate(catalog_keys)
        if motion_key_aliases(str(key)) & manifest_aliases
    ]


def compatible_key_aliases(compatible_keys: Iterable[str]) -> set[str]:
    """Precompute aliases once for hot reset/schedule membership checks."""
    manifest_aliases: set[str] = set()
    for item in compatible_keys:
        manifest_aliases.update(motion_key_aliases(str(item)))
    return manifest_aliases


def key_is_long_strip_compatible(key: str, compatible_aliases: set[str]) -> bool:
    """Membership check against aliases from :func:`compatible_key_aliases`."""
    return bool(motion_key_aliases(key) & compatible_aliases)
