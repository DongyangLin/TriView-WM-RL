"""Episode schedule for general Teacher eval (shared seeds / splits)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class EpisodeSpec:
    """Fully specified episode identity (shared across compared checkpoints)."""

    episode_id: str
    split: str
    motion_key: str
    motion_start_step: int
    terrain_name: str
    terrain_level: int
    seed: int = 0
    # Stable index into the columns belonging to ``terrain_name``.  Keeping this
    # in the schedule makes the concrete terrain mesh independent of batch size
    # and episode ordering.
    terrain_variant: int = 0
    # Fixed rollout horizon.  ``None`` is accepted for legacy v1 schedules and
    # resolved by the evaluator without ever crossing the end of the clip.
    episode_steps: int | None = None
    spawn_offset_xy: tuple[float, float] = (0.0, 0.0)
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "EpisodeSpec":
        spawn_offset = tuple(float(v) for v in d.get("spawn_offset_xy", (0.0, 0.0)))
        if len(spawn_offset) != 2:
            raise ValueError(f"spawn_offset_xy must contain two values, got {spawn_offset}")
        episode_steps = None if d.get("episode_steps") is None else int(d["episode_steps"])
        if episode_steps is not None and episode_steps <= 0:
            raise ValueError(f"episode_steps must be positive, got {episode_steps}")
        return EpisodeSpec(
            episode_id=str(d["episode_id"]),
            split=str(d["split"]),
            motion_key=str(d["motion_key"]),
            motion_start_step=int(d.get("motion_start_step", 0)),
            terrain_name=str(d["terrain_name"]),
            terrain_level=int(d["terrain_level"]),
            seed=int(d.get("seed", 0)),
            terrain_variant=int(d.get("terrain_variant", 0)),
            episode_steps=episode_steps,
            spawn_offset_xy=spawn_offset,
            tags=dict(d.get("tags") or {}),
        )


def save_schedule(path: str | Path, specs: Sequence[EpisodeSpec]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "description": (
            "Deterministic Teacher eval schedule. Compare checkpoints on identical "
            "motion/phase/terrain/level/seed specs."
        ),
        "episodes": [s.to_dict() for s in specs],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def load_schedule(path: str | Path) -> list[EpisodeSpec]:
    data = json.loads(Path(path).read_text())
    version = int(data.get("version", 1))
    if version not in (1, 2):
        raise ValueError(f"Unsupported schedule version {version}; expected 1 or 2")
    episodes = data.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("Schedule must contain an episodes list")
    specs = [EpisodeSpec.from_dict(e) for e in episodes]
    ids = [s.episode_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Schedule episode_id values must be unique")
    return specs


def resolve_episode_horizon(
    *,
    motion_total_steps: int,
    motion_start_step: int,
    scheduled_steps: int | None,
    runtime_cap: int | None = None,
) -> int:
    """Return a positive horizon that cannot trigger command auto-resampling."""
    total = int(motion_total_steps)
    start = int(motion_start_step)
    if total < 2:
        raise ValueError(f"Motion must contain at least two frames, got {total}")
    if start < 0 or start >= total - 1:
        raise ValueError(f"motion_start_step={start} outside valid range [0, {total - 2}]")
    requested = 500 if scheduled_steps is None else int(scheduled_steps)
    if requested <= 0:
        raise ValueError(f"episode_steps must be positive, got {requested}")
    if runtime_cap is not None:
        if int(runtime_cap) <= 0:
            raise ValueError(f"runtime cap must be positive, got {runtime_cap}")
        requested = min(requested, int(runtime_cap))
    return min(requested, total - start - 1)


_MOTION_CAT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("injured", re.compile(r"injured", re.I)),
    ("jog", re.compile(r"\bjog_|jog_ff|jog_left|jog_right|jog_", re.I)),
    ("walk", re.compile(r"walk_|sideway|turn_walk", re.I)),
    ("stair", re.compile(r"stair|step_up|step_down", re.I)),
    ("bump", re.compile(r"bump|obstacle", re.I)),
    ("crawl", re.compile(r"crawl|kneel", re.I)),
]


def motion_category(motion_key: str) -> str:
    key = str(motion_key)
    for name, pat in _MOTION_CAT_RULES:
        if pat.search(key):
            return name
    # first token before __ or digit block
    stem = key.split("__")[0]
    tok = re.split(r"[_\d]+", stem)[0] or "other"
    return tok.lower()[:32] or "other"


def build_default_schedule(
    *,
    motion_keys: Sequence[str],
    terrain_names: Sequence[str],
    levels_train_like: Sequence[int],
    levels_hard: Sequence[int],
    held_out_motion_keys: Sequence[str] | None = None,
    seed: int = 0,
    start_phases: Sequence[int] = (0,),
    episode_steps: int = 500,
) -> list[EpisodeSpec]:
    """Build a pragmatic 4-split schedule.

    Notes on feasibility:
    - ``unseen_terrain`` here means *higher difficulty rows* of the same
      PECP types (mesh seed fixed in ``PECP_SONIC_TERRAIN_CFG``). Random-rise
      stairs live on ``PECP_SONIC_UNSEEN_TERRAIN_CFG`` (``--terrain_pack unseen``).
    - ``cross_combo`` = held-out motions × hard levels of seen terrain types.
    """
    specs: list[EpisodeSpec] = []
    eid = 0

    def _add(split: str, mkey: str, level: int, tname: str, phase: int, **kw) -> None:
        nonlocal eid
        eid += 1
        tags = dict(kw.pop("tags", {}) or {})
        tags.setdefault("motion_category", motion_category(mkey))
        # Do not use Python's randomized ``hash()``: this value must remain
        # identical across processes and machines.
        variant_key = f"{seed}|{split}|{mkey}|{phase}|{tname}|{level}".encode()
        variant = int.from_bytes(hashlib.sha256(variant_key).digest()[:4], "little")
        specs.append(
            EpisodeSpec(
                episode_id=f"{split}_{eid:05d}",
                split=split,
                motion_key=mkey,
                motion_start_step=int(phase),
                terrain_name=tname,
                terrain_level=int(level),
                seed=int(seed),
                terrain_variant=variant,
                episode_steps=max(1, int(episode_steps)),
                tags=tags,
                **kw,
            )
        )

    # 1) train_like
    for mkey in motion_keys:
        for level in levels_train_like:
            for tname in terrain_names:
                for phase in start_phases:
                    _add("train_like", mkey, level, tname, phase)

    # 2) unseen_motion
    held = list(held_out_motion_keys or [])
    for mkey in held:
        for level in levels_train_like:
            for tname in terrain_names:
                for phase in start_phases:
                    _add("unseen_motion", mkey, level, tname, phase)

    # 3) unseen_terrain_params ≈ harder rows, same types, train motions
    for mkey in motion_keys:
        for level in levels_hard:
            for tname in terrain_names:
                for phase in start_phases:
                    _add("unseen_terrain", mkey, level, tname, phase)

    # 4) cross_combo = held-out motion × hard terrain
    for mkey in held:
        for level in levels_hard:
            for tname in terrain_names:
                for phase in start_phases:
                    _add("cross_combo", mkey, level, tname, phase)

    return specs


def group_by_terrain_cell(specs: Iterable[EpisodeSpec]) -> dict[tuple[str, int], list[EpisodeSpec]]:
    out: dict[tuple[str, int], list[EpisodeSpec]] = {}
    for s in specs:
        out.setdefault((s.terrain_name, s.terrain_level), []).append(s)
    return out
