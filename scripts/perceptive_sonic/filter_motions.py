#!/usr/bin/env python3
"""Filter source motions by support quality or locomotion kinematics."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib
import numpy as np
from concurrent.futures import as_completed

_SEMANTIC_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("crawl", ("crawl(?:ing|s|ed)?", "army_crawl")),
    ("all_fours", ("(?:on_)?all_fours", "four_point")),
    ("kneel", ("kneel(?:ing|s|ed)?",)),
    ("lie_prone_supine", ("lying", "lie_down", "lay_down", "prone", "supine")),
    ("sit_seated", ("sit(?:ting|s)?", "seated")),
    ("push_up", ("push_?up(?:s)?",)),
    ("plank", ("plank",)),
    ("hand_head_support", ("handstand", "headstand", "cartwheel")),
    ("ground_roll", ("side_roll", "forward_roll", "backward_roll", "combat_roll", "shoulder_roll")),
    ("ground_acrobatics", ("somersault", "tumbling", "tumble", "burpee(?:s)?")),
    ("fall", ("fall(?:ing|s|en)?", "faint(?:ing|s|ed)?")),
    (
        "ground_getup",
        (
            "getup",
            "get_up",
            "get_up_from_(?:the_)?ground",
            "stand_up_from_(?:the_)?ground",
            "stand_up_lying",
        ),
    ),
)
_GROUND_CONTEXT = re.compile(
    "(?:^|_)(?:floor|ground|ab_bicycle|scissor_kick|toe_touchers?|inchworm|fetal_position|spread_out|balled_up|postmortem|toxic_gas_death|flying_superman|swimming|fire_in_the_hole)(?:_|$)"
)


def _normalized_name(path: Path) -> str:
    name = path.stem.lower()
    name = re.sub("__a\\d+$", "", name)
    name = re.sub("[^a-z0-9]+", "_", name).strip("_")
    return name


def _semantic_reason(name: str) -> str | None:
    for reason, patterns in _SEMANTIC_RULES:
        for pattern in patterns:
            if re.search(f"(?:^|_)(?:{pattern})(?:_|$)", name):
                return f"semantic:{reason}"
    return None


def _extract_payload(data: object) -> tuple[str, dict]:
    if not isinstance(data, dict) or not data:
        raise ValueError("empty_or_non_dict")
    if "root_rot" in data and "root_trans_offset" in data:
        return ("", data)
    if len(data) != 1:
        raise ValueError("ambiguous_outer_dict")
    key, payload = next(iter(data.items()))
    if not isinstance(payload, dict):
        raise ValueError("non_dict_payload")
    return (str(key), payload)


def _orientation_metrics(payload: dict) -> dict[str, float | int]:
    root_rot = np.asarray(payload.get("root_rot"), dtype=np.float64)
    root_pos = np.asarray(payload.get("root_trans_offset"), dtype=np.float64)
    if root_rot.ndim != 2 or root_rot.shape[1] != 4 or root_rot.shape[0] < 2:
        raise ValueError("bad_root_rot")
    if root_pos.ndim != 2 or root_pos.shape != (root_rot.shape[0], 3):
        raise ValueError("bad_root_trans_offset")
    if not np.isfinite(root_rot).all() or not np.isfinite(root_pos).all():
        raise ValueError("non_finite_root")
    norm = np.linalg.norm(root_rot, axis=1)
    if np.any(norm < 1e-08):
        raise ValueError("zero_quaternion")
    q = root_rot / norm[:, None]
    up_z = 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)
    z = root_pos[:, 2]
    return {
        "frames": int(root_rot.shape[0]),
        "root_up_z_p10": float(np.quantile(up_z, 0.1)),
        "root_up_z_median": float(np.median(up_z)),
        "root_tilt_fraction_up_z_lt_0_6": float(np.mean(up_z < 0.6)),
        "root_z_p10": float(np.quantile(z, 0.1)),
        "root_z_median": float(np.median(z)),
        "root_z_fraction_lt_0_5": float(np.mean(z < 0.5)),
    }


def evaluate_file(item: tuple[str, float]) -> dict:
    path_str, max_tilt_fraction = item
    path = Path(path_str)
    normalized = _normalized_name(path)
    semantic = _semantic_reason(normalized)
    try:
        data = joblib.load(path)
        key, payload = _extract_payload(data)
        metrics = _orientation_metrics(payload)
    except Exception as exc:
        return {
            "path": path_str,
            "key": path.stem,
            "normalized_name": normalized,
            "keep": False,
            "reason": f"invalid:{exc}",
            "metrics": None,
        }
    reason = semantic
    if reason is None and _GROUND_CONTEXT.search(normalized):
        tilted = metrics["root_tilt_fraction_up_z_lt_0_6"] >= max_tilt_fraction
        sustained_low = metrics["root_z_median"] < 0.5 and metrics["root_z_fraction_lt_0_5"] >= 0.6
        if tilted or sustained_low:
            reason = "posture:name_context_confirms_ground_action"
    return {
        "path": path_str,
        "key": key or path.stem,
        "normalized_name": normalized,
        "keep": reason is None,
        "reason": reason or "keep:foot_supported_or_undetermined",
        "metrics": metrics,
    }


def _parse_support_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--max-tilt-fraction", type=float, default=0.15)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def support_main(argv=None) -> None:
    args = _parse_support_args(argv)
    src = args.src.expanduser().resolve()
    dst = args.dst.expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    if dst.exists():
        raise FileExistsError(f"Output exists; use a new versioned directory: {dst}")
    if not 0.0 <= args.max_tilt_fraction <= 1.0:
        raise ValueError("--max-tilt-fraction must be in [0, 1]")
    files = sorted(src.rglob("*.pkl"))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise RuntimeError(f"No PKLs below {src}")
    print(f"[foot-filter] scanning {len(files)} files with {args.workers} workers", flush=True)
    work = ((str(path), args.max_tilt_fraction) for path in files)
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(evaluate_file, work, chunksize=64), 1):
            results.append(result)
            if index % 5000 == 0 or index == len(files):
                kept = sum((item["keep"] for item in results))
                print(f"[foot-filter] {index}/{len(files)} kept={kept}", flush=True)
    invalid = [item for item in results if item["reason"].startswith("invalid:")]
    if invalid:
        examples = "\n".join((f"  {x['path']}: {x['reason']}" for x in invalid[:10]))
        raise RuntimeError(
            f"Found {len(invalid)} invalid source motions; refusing partial output:\n{examples}"
        )
    kept = [item for item in results if item["keep"]]
    reasons = Counter((item["reason"] for item in results if not item["keep"]))
    summary = {
        "format_version": 1,
        "policy": "loose foot-support filter: semantic ground-support exclusions plus pose confirmation for ground-context names; no speed/travel/duration/leg-activity/global-root-Z filter",
        "source": str(src),
        "output": str(dst),
        "total": len(results),
        "kept": len(kept),
        "rejected": len(results) - len(kept),
        "keep_ratio": len(kept) / len(results),
        "max_tilt_fraction": args.max_tilt_fraction,
        "reject_reasons": dict(reasons.most_common()),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return
    dst.mkdir(parents=True)
    used: set[str] = set()
    for item in kept:
        source_path = Path(item["path"]).resolve()
        name = source_path.name
        if name in used:
            raise RuntimeError(f"Duplicate basename prevents safe MotionLib catalog: {name}")
        used.add(name)
        (dst / name).symlink_to(source_path)
    with (dst / "filter_manifest.jsonl").open("w", encoding="utf-8") as stream:
        for item in results:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    (dst / "filter_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


_BAN_KEYWORDS = (
    "crawl",
    "roll",
    "sit",
    "lie",
    "lying",
    "prone",
    "supine",
    "kneel",
    "fall",
    "getup",
    "get_up",
    "handstand",
    "cartwheel",
)


def _quat_yaw_xyzw(q: np.ndarray) -> np.ndarray:
    """Return yaw for SONIC/MuJoCo motion-lib quaternions (xyzw)."""
    x, y, z, w = q.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def analyze_motion_dict(m: dict) -> dict | None:
    if "root_trans_offset" not in m or "dof" not in m or "root_rot" not in m:
        return None
    rp = np.asarray(m["root_trans_offset"], dtype=np.float64)
    dof = np.asarray(m["dof"], dtype=np.float64)
    root_rot = np.asarray(m["root_rot"], dtype=np.float64)
    if rp.ndim != 2 or rp.shape[0] < 8 or dof.shape[0] != rp.shape[0]:
        return None
    fps = float(m.get("fps", 30.0))
    if fps <= 0.001:
        return None
    dxy = np.diff(rp[:, :2], axis=0)
    step = np.linalg.norm(dxy, axis=1)
    speed = step * fps
    path_xy = float(step.sum())
    total_xy = float(np.linalg.norm(rp[-1, :2] - rp[0, :2]))
    eff = total_xy / max(path_xy, 1e-06)
    yaw = np.unwrap(_quat_yaw_xyzw(root_rot))
    yaw_rate = np.abs(np.diff(yaw)) * fps
    z = rp[:, 2]
    lower_std = (
        float(dof[:, :12].std(axis=0).mean())
        if dof.shape[1] >= 12
        else float(dof.std(axis=0).mean())
    )
    return {
        "T": int(rp.shape[0]),
        "dur_s": float(rp.shape[0] / fps),
        "fps": fps,
        "mean_speed": float(speed.mean()),
        "p50_speed": float(np.median(speed)),
        "total_xy": total_xy,
        "path_xy": path_xy,
        "path_eff": float(eff),
        "mean_yaw_rate": float(yaw_rate.mean()) if len(yaw_rate) else 0.0,
        "z_mean": float(z.mean()),
        "z_range": float(z.max() - z.min()),
        "lower_dof_std": lower_std,
    }


def locomotion_evaluate_file(path_str: str, cfg: dict) -> dict:
    path = Path(path_str)
    out = {"path": path_str, "keep": False, "reason": "", "key": path.stem, "metrics": None}
    name_l = path.name.lower()
    for ban in cfg["ban_keywords"]:
        if ban in name_l:
            out["reason"] = f"keyword:{ban}"
            return out
    try:
        data = joblib.load(path)
    except Exception as exc:
        out["reason"] = f"load:{type(exc).__name__}"
        return out
    if not isinstance(data, dict) or not data:
        out["reason"] = "empty"
        return out
    key, payload = next(iter(data.items()))
    out["key"] = str(key)
    if not isinstance(payload, dict):
        out["reason"] = "bad_payload"
        return out
    metrics = analyze_motion_dict(payload)
    if metrics is None:
        out["reason"] = "missing_fields"
        return out
    out["metrics"] = metrics
    if metrics["dur_s"] < cfg["min_dur_s"]:
        out["reason"] = "too_short"
        return out
    if metrics["z_mean"] < cfg["z_min"] or metrics["z_mean"] > cfg["z_max"]:
        out["reason"] = "pelvis_height"
        return out
    if metrics["mean_speed"] < cfg["min_speed"]:
        out["reason"] = "slow"
        return out
    if metrics["total_xy"] < cfg["min_total_xy"]:
        out["reason"] = "low_net_travel"
        return out
    if metrics["path_xy"] < cfg["min_path_xy"]:
        out["reason"] = "low_path_travel"
        return out
    if metrics["lower_dof_std"] < cfg["min_lower_std"]:
        out["reason"] = "static_legs"
        return out
    if (
        metrics["mean_yaw_rate"] >= cfg["spin_yaw_rate"]
        and metrics["mean_speed"] < cfg["spin_speed_max"]
    ):
        out["reason"] = "spin_in_place"
        return out
    if metrics["path_eff"] < cfg["min_path_eff"] and metrics["mean_speed"] < cfg["min_speed"] * 1.5:
        out["reason"] = "low_path_efficiency"
        return out
    out["keep"] = True
    out["reason"] = "ok"
    return out


def _safe_link_name(key: str, src_name: str) -> str:
    base = re.sub("[^\\w.\\-]+", "_", key)[:120].strip("_") or Path(src_name).stem
    if not base.endswith(".pkl"):
        base = f"{base}.pkl"
    return base


def locomotion_main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--src",
        type=str,
        nargs="+",
        default=[str(Path.home() / "humanoid/SONIC_DataSet/motion_lib_bones_seed/robot_filtered")],
        help="Source directory(ies) of robot .pkl files.",
    )
    parser.add_argument(
        "--dst",
        type=str,
        default=".cache/perceptive_sonic_motion_lib_loco",
        help="Output symlink directory for kept motions.",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--limit", type=int, default=None, help="Only scan first N files (debug).")
    parser.add_argument("--min_speed", type=float, default=0.3)
    parser.add_argument("--min_total_xy", type=float, default=1.0)
    parser.add_argument("--min_path_xy", type=float, default=1.5)
    parser.add_argument("--min_path_eff", type=float, default=0.35)
    parser.add_argument("--min_lower_std", type=float, default=0.08)
    parser.add_argument("--min_dur_s", type=float, default=2.0)
    parser.add_argument("--z_min", type=float, default=0.55)
    parser.add_argument("--z_max", type=float, default=1.25)
    parser.add_argument("--spin_yaw_rate", type=float, default=0.9)
    parser.add_argument("--spin_speed_max", type=float, default=0.2)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args(argv)
    cfg = {
        "min_speed": args.min_speed,
        "min_total_xy": args.min_total_xy,
        "min_path_xy": args.min_path_xy,
        "min_path_eff": args.min_path_eff,
        "min_lower_std": args.min_lower_std,
        "min_dur_s": args.min_dur_s,
        "z_min": args.z_min,
        "z_max": args.z_max,
        "spin_yaw_rate": args.spin_yaw_rate,
        "spin_speed_max": args.spin_speed_max,
        "ban_keywords": list(_BAN_KEYWORDS),
    }
    files: list[Path] = []
    for root in args.src:
        root_p = Path(os.path.expanduser(root))
        if not root_p.exists():
            raise FileNotFoundError(root_p)
        files.extend(sorted(root_p.rglob("*.pkl")))
    if args.limit is not None:
        files = files[: int(args.limit)]
    print(f"[filter] scanning {len(files)} pkls with {args.workers} workers")
    keep: list[dict] = []
    reject_counts: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(locomotion_evaluate_file, str(p), cfg) for p in files]
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            if done_n % 2000 == 0 or done_n == len(files):
                print(f"[filter] progress {done_n}/{len(files)} kept={len(keep)}")
            if res["keep"]:
                keep.append(res)
            else:
                reject_counts[res["reason"]] = reject_counts.get(res["reason"], 0) + 1
    print(f"[filter] kept={len(keep)} / {len(files)}")
    print("[filter] reject reasons:")
    for k, v in sorted(reject_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s} {v}")
    dst = Path(args.dst)
    if not args.dry_run:
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob("*.pkl"):
            if old.is_symlink() or old.is_file():
                old.unlink()
        used_names: set[str] = set()
        for res in keep:
            src = Path(res["path"]).resolve()
            name = _safe_link_name(res["key"], src.name)
            if name in used_names:
                stem = Path(name).stem
                name = f"{stem}_{abs(hash(str(src))) % 10000000}.pkl"
            used_names.add(name)
            link = dst / name
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(src)
        manifest = {
            "src": [str(Path(s).expanduser()) for s in args.src],
            "dst": str(dst.resolve()),
            "n_scanned": len(files),
            "n_kept": len(keep),
            "reject_counts": reject_counts,
            "cfg": cfg,
        }
        (dst / "filter_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[filter] wrote {len(keep)} symlinks → {dst.resolve()}")
        print(f"[filter] export PERCEPTIVE_SONIC_MOTION_LIBS={dst.resolve()}")
    else:
        print("[filter] dry_run: no symlinks written")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Filter source motions by support quality or locomotion kinematics.",
        add_help=False,
    )
    parser.add_argument("command", choices=("support", "locomotion"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {"support": support_main, "locomotion": locomotion_main}
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
