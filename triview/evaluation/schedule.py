"""One frozen episode set and its two original traversal orders."""

import gzip
import hashlib
import json
from pathlib import Path
import re
import struct

SCHEDULE_SHA256 = "953490508987850467fa73ae45952c4b8a8a7e170e4bef4db3baae75a0d18394"
ORDER_SHA256 = "b9d2a94e9570eb06725d9e5a9f3037ef2315d1fd97de525a6789c9a3e9c65d08"
LIBRARY_SHA256 = "66aa090a5fd85b1c3e3459153182f7707be674a1a0a32afecf30d3aef59bb96b"
STRIPS = {"long_stair_course", "long_slope_course"}


def load_schedule(window=False, *, max_steps=None):
    data = gzip.decompress(Path(__file__).with_name("schedule.json.gz").read_bytes())
    if hashlib.sha256(data).hexdigest() != SCHEDULE_SHA256:
        raise ValueError("Evaluation schedule changed")
    rows = json.loads(data)["episodes"]
    if max_steps is not None:
        if window or max_steps < 1:
            raise ValueError("Use a positive step cap or the scheduled window")
        # Preserve duration ordering and replace the legacy 300-step request only in memory.
        for row in rows:
            row["episode_steps"] = max_steps
    if window:
        return rows
    order = Path(__file__).with_name("full_order.bin").read_bytes()
    if hashlib.sha256(order).hexdigest() != ORDER_SHA256:
        raise ValueError("Full-motion order changed")
    return [rows[i] for i in struct.unpack(f"<{len(rows)}H", order)]


def check_library(root, rows):
    keys = sorted({r["motion_key"] for r in rows})
    manifest = root / "reference_contact_events_manifest_v1.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Run python scripts/download_motions.py --split test")
    records = json.loads(manifest.read_bytes())["records"]
    # Both published test catalogs contain these exact clips and contact files.
    # The frozen schedule itself restricts long strips to the compatible keys.
    digest = hashlib.sha256()
    for key in keys:
        if key not in records:
            raise ValueError(f"Missing reference contacts for {key}")
        for path in (root / (key + ".pkl"), root / records[key]["sidecar_path"]):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    if len(rows) == 20758 and digest.hexdigest() != LIBRARY_SHA256:
        raise ValueError("Scheduled motion or contact files differ from the frozen test set")
    return keys


def terrain_indices(rows, columns):
    by_name = {}
    for i, name in enumerate(columns):
        by_name.setdefault(name, []).append(i)
    return [by_name[r["terrain_name"]][r["terrain_variant"] % len(by_name[r["terrain_name"]])] for r in rows]


def quotas(rows, lengths, window):
    remaining = [length - r["motion_start_step"] - 1 for r, length in zip(rows, lengths, strict=True)]
    if min(remaining) < 1:
        raise ValueError("Scheduled motion has no valid transition")
    if window:
        return [min(n, r["episode_steps"]) for n, r in zip(remaining, rows)]
    return remaining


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
