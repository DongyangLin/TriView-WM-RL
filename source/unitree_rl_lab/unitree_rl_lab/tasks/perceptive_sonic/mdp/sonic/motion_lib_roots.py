"""Combine multiple robot-motion directories into one motion_lib root via dir symlinks.

``gear_sonic`` ``load_data`` only accepts a single file/directory.  We point it at a
cache directory whose children are symlinks to each source (SONIC / GRAIL ``robot/``
trees).  Recursive ``**/*.pkl`` glob then sees all sequences without copying data.

When only one source is selected (e.g. smoke via ``PERCEPTIVE_SONIC_MOTION_LIBS``),
that directory is returned directly — no union cache — so leftover cache symlinks
cannot inflate the motion count.
"""

from __future__ import annotations
import os
from pathlib import Path


def default_motion_lib_sources() -> list[str]:
    """SONIC BONES-SEED robot_filtered + GRAIL terrain robot PKL roots."""
    home = Path.home()
    sonic = home / "humanoid/SONIC_DataSet/motion_lib_bones_seed/robot_filtered"
    grail_data = home / "humanoid/GRAIL_Dataset/data"
    sources = [str(sonic)]
    for terrain in ("curb", "slope", "stair_p1", "stair_p2"):
        sources.append(str(grail_data / terrain / "robot"))
    return sources


def _resolve_sources(sources: list[str] | None) -> list[Path]:
    if sources is None:
        env = os.environ.get("PERCEPTIVE_SONIC_MOTION_LIBS")
        if env:
            sources = [p.strip() for p in env.split(os.pathsep) if p.strip()]
        else:
            sources = default_motion_lib_sources()
    resolved: list[Path] = []
    for src in sources:
        src_p = Path(src).expanduser().resolve()
        if not src_p.is_dir():
            print(f"[perceptive_sonic] skip missing motion root: {src_p}")
            continue
        resolved.append(src_p)
    return resolved


def _prune_stale_symlinks(cache: Path, keep_names: set[str]) -> None:
    """Drop leftover union-cache links from a previous source set."""
    for child in cache.iterdir():
        if child.name in keep_names:
            continue
        if child.is_symlink():
            child.unlink()
        elif child.is_file():
            child.unlink()


def resolve_motion_lib_roots(
    sources: list[str] | None = None, *, cache_dir: str | Path | None = None
) -> str:
    """Return a directory that unions ``sources`` via subdirectory symlinks.

    Missing sources are skipped with a warning print (so a machine without GRAIL
    can still train on SONIC alone).
    """
    resolved = _resolve_sources(sources)
    if not resolved:
        raise FileNotFoundError(
            "No motion_lib sources found. Set PERCEPTIVE_SONIC_MOTION_LIBS or install SONIC_DataSet / GRAIL_Dataset robot PKL trees."
        )
    if len(resolved) == 1:
        root = resolved[0]
        print(f"[perceptive_sonic] motion_lib root={root} (1 source: {root.name})")
        return str(root)
    if cache_dir is None:
        repo_root = Path(__file__).resolve().parents[7]
        cache_dir = repo_root / ".cache" / "perceptive_sonic_motion_lib"
    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    keep_names: set[str] = set()
    linked: list[str] = []
    for i, src_p in enumerate(resolved):
        link_name = f"{i:02d}_{src_p.parent.name}_{src_p.name}"
        keep_names.add(link_name)
        link = cache / link_name
        if link.is_symlink() or link.exists():
            try:
                if link.resolve() == src_p:
                    linked.append(str(src_p))
                    continue
            except FileNotFoundError:
                pass
            if link.is_symlink() or link.is_file():
                link.unlink()
            elif link.is_dir() and (not link.is_symlink()):
                raise RuntimeError(
                    f"motion_lib cache entry is a real directory, not a symlink: {link}"
                )
        link.symlink_to(src_p, target_is_directory=True)
        linked.append(str(src_p))
    _prune_stale_symlinks(cache, keep_names)
    print(
        f"[perceptive_sonic] motion_lib root={cache} ({len(linked)} sources: {', '.join((Path(p).name for p in linked))})"
    )
    return str(cache)
