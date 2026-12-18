"""Resolve G1 vs SMPL SONIC encoder mode for Perceptive Teacher / eval.

Selection order:
1. ``PERCEPTIVE_SONIC_MOTION_ENCODER`` = ``g1`` | ``smpl`` | ``mixed`` | ``auto`` (default auto)
2. Auto: ``smpl`` if ``PERCEPTIVE_SONIC_SMPL_MOTION_LIBS`` is set and exists, else ``g1``

R3A Intent adaptor does not consume raw motion_ref (only ``a_SONIC``, latent,
terrain, proprio), so switching tokenizer branch keeps the residual head compatible.
"""

from __future__ import annotations
import os
from pathlib import Path


def resolve_smpl_motion_lib_roots(sources: list[str] | None = None) -> str | None:
    """Return SMPL motion_lib directory, or None if unset/missing."""
    if sources is None:
        env = os.environ.get("PERCEPTIVE_SONIC_SMPL_MOTION_LIBS", "").strip()
        if not env:
            return None
        sources = [p.strip() for p in env.split(os.pathsep) if p.strip()]
    for src in sources:
        src_p = Path(src).expanduser().resolve()
        if src_p.is_dir():
            print(f"[perceptive_sonic] smpl_motion_lib root={src_p}")
            return str(src_p)
        print(f"[perceptive_sonic] skip missing smpl motion root: {src_p}")
    return None


def resolve_motion_encoder_mode() -> str:
    """Return ``g1``, ``smpl``, or per-pair ``mixed``."""
    raw = os.environ.get("PERCEPTIVE_SONIC_MOTION_ENCODER", "auto").strip().lower()
    if raw in ("g1", "robot"):
        return "g1"
    if raw == "smpl":
        return "smpl"
    if raw == "mixed":
        if not resolve_smpl_motion_lib_roots():
            raise FileNotFoundError(
                "mixed motion encoder requires PERCEPTIVE_SONIC_SMPL_MOTION_LIBS"
            )
        return "mixed"
    if raw not in ("auto", "", "default"):
        print(f"[perceptive_sonic] unknown MOTION_ENCODER={raw!r}, falling back to auto")
    smpl_root = resolve_smpl_motion_lib_roots()
    mode = "smpl" if smpl_root else "g1"
    print(f"[perceptive_sonic] motion encoder mode={mode} (auto)")
    return mode
