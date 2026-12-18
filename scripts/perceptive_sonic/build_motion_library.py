"""Build the v8 catalog, extend it with AMASS G1 motions for v9, and prepare SMPL pairs.

The shared quality gates are identical for the v8 catalog and v9 additions.
"""

from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import joblib
import numpy as np
import hashlib

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for directory in (REPO_ROOT, SCRIPT_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from prepare_motion_library import FAMILIES, classify_motion
from prepare_motion_library import _max_lateral_offset

DEFAULT_OUTPUT = Path(
    "/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8"
)
BUCKETS = ("forward_normal", "speed_stride", "mild_asymmetric", "gentle_curve")
DEFAULT_TARGETS = {
    "forward_normal": 0.75,
    "speed_stride": 0.1,
    "mild_asymmetric": 0.1,
    "gentle_curve": 0.05,
}
BAN_FAMILIES = frozenset(
    {"sideways_backward", "simple_jump_hop_leap", "low_crouched", "obstacle_stair", "grail_terrain"}
)
BAN_NAME_RE = re.compile(
    "(sideway|sideways|backward|backwards|lateral_walking|pivot|spin|turn_in_place|turning_in_place|jump|hop|leap|leaping|bounce|crouch|stoop|squat|low_height|variable_height|obstacle|stair|stairs|curb)",
    re.I,
)
SPEED_VAR_NAME_RE = re.compile(
    "(stride|pace|variable|max_speed|very_fast|very_slow|\\bslow\\b|\\bfast\\b)", re.I
)
STATIONARY_SPEED = 0.1
SLOW_SPEED_MIN = 0.2
SLOW_SPEED_MAX = 0.6
LONG_STRIP_MAX_LATERAL_M = 0.5
LONG_STRIP_SUBSET_DIR = "long_strip_lateral_le_0p5m"
AGGREGATE_FIELDS = (
    "left_contact_fraction",
    "right_contact_fraction",
    "double_flight_fraction",
    "left_flight_events",
    "right_flight_events",
    "mean_event_confidence",
    "ambiguous_flight_events",
    "low_confidence_flight_events",
    "mean_flight_duration_s",
    "max_flight_duration_s",
)


def _mean_record_fields(records: list[dict]) -> dict[str, float]:
    if not records:
        return {field: 0.0 for field in AGGREGATE_FIELDS}
    return {
        field: float(np.mean([float(record[field]) for record in records]))
        for field in AGGREGATE_FIELDS
    }


def _quat_yaw_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def analyze_motion_kinematics(path: Path) -> dict[str, float] | None:
    """Heading-relative kinematics; speeds use loco (speed≥0.1) when possible."""
    data = joblib.load(path)
    if not isinstance(data, dict) or not data:
        return None
    payload = next(iter(data.values()))
    if not isinstance(payload, dict):
        return None
    if "root_trans_offset" not in payload or "root_rot" not in payload or "dof" not in payload:
        return None
    rp = np.asarray(payload["root_trans_offset"], dtype=np.float64)
    rr = np.asarray(payload["root_rot"], dtype=np.float64)
    dof = np.asarray(payload["dof"], dtype=np.float64)
    fps = float(payload.get("fps", 30.0))
    if rp.ndim != 2 or rp.shape[0] < 8 or rr.shape[0] != rp.shape[0] or (fps <= 0.001):
        return None
    yaw = np.unwrap(_quat_yaw_xyzw(rr))
    dxy = np.diff(rp[:, :2], axis=0)
    step = np.linalg.norm(dxy, axis=1)
    speed = step * fps
    yaw_m = 0.5 * (yaw[:-1] + yaw[1:])
    c, s = (np.cos(yaw_m), np.sin(yaw_m))
    v_fwd = (c * dxy[:, 0] + s * dxy[:, 1]) * fps
    v_lat = (-s * dxy[:, 0] + c * dxy[:, 1]) * fps
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.clip(v_fwd / np.maximum(speed, 1e-09), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cosang))
    moving = speed >= STATIONARY_SPEED
    n_moving = int(moving.sum())
    if n_moving > 0:
        spd_m = speed[moving]
        v_fwd_m = v_fwd[moving]
        v_lat_m = v_lat[moving]
        ang_m = ang_deg[moving]
        mean_speed_loco = float(spd_m.mean())
        yaw_align_frac_45 = float((ang_m < 45.0).mean())
        yaw_align_frac_30 = float((ang_m < 30.0).mean())
        heading_fwd_share = float(np.maximum(v_fwd_m, 0.0).sum() / max(spd_m.sum(), 1e-09))
        heading_lat_share = float(np.abs(v_lat_m).sum() / max(spd_m.sum(), 1e-09))
        moving_frac = float(moving.mean())
    else:
        mean_speed_loco = 0.0
        yaw_align_frac_45 = 0.0
        yaw_align_frac_30 = 0.0
        heading_fwd_share = 0.0
        heading_lat_share = 1.0
        moving_frac = 0.0
    mean_speed_all = float(speed.mean()) if speed.size else 0.0
    mean_speed = mean_speed_loco if n_moving > 0 else mean_speed_all
    dyaw = np.diff(yaw)
    yaw_rate = np.abs(dyaw) * fps
    sgn = np.sign(dyaw)
    sgn[np.abs(dyaw) < 2.0 * np.pi / 180.0] = 0.0
    nz = sgn[sgn != 0]
    reversals = int(np.sum(nz[1:] * nz[:-1] < 0)) if nz.size > 1 else 0
    yaw0 = float(yaw[0])
    c0, s0 = (float(np.cos(-yaw0)), float(np.sin(-yaw0)))
    dxy0 = rp[:, :2] - rp[0, :2]
    loc_x = c0 * dxy0[:, 0] - s0 * dxy0[:, 1]
    loc_y = s0 * dxy0[:, 0] + c0 * dxy0[:, 1]
    net_f = float(loc_x[-1])
    net_l = float(loc_y[-1])
    path_len = float(step.sum())
    fwd_path = float(np.maximum(np.diff(loc_x), 0.0).sum())
    lat_path = float(np.abs(np.diff(loc_y)).sum())
    if dof.shape[1] >= 12:
        left_std = float(dof[:, 0:6].std())
        right_std = float(dof[:, 6:12].std())
        asym = abs(left_std - right_std) / max(0.5 * (left_std + right_std), 1e-06)
    else:
        asym = 0.0
    return {
        "mean_speed": mean_speed,
        "mean_speed_loco": mean_speed_loco,
        "mean_speed_all": mean_speed_all,
        "moving_frac": moving_frac,
        "n_moving_frames": float(n_moving),
        "yaw_align_frac_45": yaw_align_frac_45,
        "yaw_align_frac_30": yaw_align_frac_30,
        "heading_fwd_share": heading_fwd_share,
        "heading_lat_share": heading_lat_share,
        "mean_yaw_rate": float(yaw_rate.mean()) if yaw_rate.size else 0.0,
        "p95_yaw_rate": float(np.percentile(yaw_rate, 95)) if yaw_rate.size else 0.0,
        "yaw_span": float(np.ptp(yaw)),
        "yaw_reversals": float(reversals),
        "z_mean": float(rp[:, 2].mean()),
        "z_min": float(rp[:, 2].min()),
        "asym": float(asym),
        "dur_s": float(rp.shape[0] / fps),
        "net_forward": net_f,
        "lat_over_fwd": abs(net_l) / max(abs(net_f), 0.001),
        "lat_path_ratio": lat_path / max(path_len, 1e-06),
        "fwd_path_frac": fwd_path / max(path_len, 1e-06),
    }


def _gate_cfg_from_args(args: argparse.Namespace) -> dict:
    return {
        "min_dur_s": float(args.min_dur_s),
        "min_z_mean": float(args.min_z_mean),
        "min_z_min": float(args.min_z_min),
        "min_moving_frames": int(args.min_moving_frames),
        "min_yaw_align_frac_45": float(args.min_yaw_align_frac_45),
        "min_heading_fwd_share": float(args.min_heading_fwd_share),
        "max_heading_lat_share": float(args.max_heading_lat_share),
        "max_speed_loco": float(args.max_speed_loco),
        "min_asym_mild": float(args.min_asym_mild),
        "max_asym_mild": float(args.max_asym_mild),
        "gentle_min_yaw_span": float(args.gentle_min_yaw_span),
        "gentle_clear_yaw_span": float(args.gentle_clear_yaw_span),
        "gentle_min_yaw_rate": float(args.gentle_min_yaw_rate),
        "stationary_speed": STATIONARY_SPEED,
    }


def classify_eligible(
    *, family: str, source_path: str, metrics: dict[str, float], cfg: dict
) -> tuple[str, str]:
    """Return ``(bucket, reason)``. bucket ``reject`` means drop."""
    name = Path(source_path).stem.lower()
    if family in BAN_FAMILIES:
        return ("reject", f"ban_family:{family}")
    if BAN_NAME_RE.search(name):
        return ("reject", "ban_name")
    fail: list[str] = []
    if metrics["dur_s"] < cfg["min_dur_s"]:
        fail.append("too_short")
    if metrics["n_moving_frames"] < cfg["min_moving_frames"]:
        fail.append("no_loco")
    if metrics["z_mean"] < cfg["min_z_mean"]:
        fail.append("z_mean_crouch")
    if metrics["z_min"] < cfg["min_z_min"]:
        fail.append("z_min")
    if metrics["yaw_align_frac_45"] < cfg["min_yaw_align_frac_45"]:
        fail.append("yaw_align")
    if metrics["heading_fwd_share"] < cfg["min_heading_fwd_share"]:
        fail.append("heading_fwd_share")
    if metrics["heading_lat_share"] > cfg["max_heading_lat_share"]:
        fail.append("heading_lat_share")
    if metrics["mean_speed_loco"] > cfg["max_speed_loco"]:
        fail.append("too_fast")
    if fail:
        return ("reject", "+".join(fail[:4]))
    is_gentle = (
        metrics["yaw_span"] >= cfg["gentle_min_yaw_span"]
        and metrics["mean_yaw_rate"] >= cfg["gentle_min_yaw_rate"]
        and (family == "turning_curved" or metrics["yaw_span"] >= cfg["gentle_clear_yaw_span"])
    )
    if is_gentle:
        return ("gentle_curve", "keep")
    if family == "asymmetric_injured":
        if metrics["asym"] > cfg["max_asym_mild"]:
            return ("reject", "asym_severe")
        return ("mild_asymmetric", "keep")
    if cfg["min_asym_mild"] <= metrics["asym"] <= cfg["max_asym_mild"]:
        return ("mild_asymmetric", "keep")
    if family == "speed_stride_variation" or SPEED_VAR_NAME_RE.search(name):
        return ("speed_stride", "keep")
    return ("forward_normal", "keep")


def _worker(payload: tuple) -> dict:
    split, key, family, source, source_path, catalog_pkl, sidecar_source, cfg = payload
    record = {
        "split": split,
        "catalog_key": key,
        "family": family,
        "source": source,
        "source_path": source_path,
        "contact_sidecar_path": sidecar_source,
        "bucket": "reject",
        "reason": "",
        "selected": False,
    }
    try:
        metrics = analyze_motion_kinematics(Path(catalog_pkl))
    except Exception as exc:
        record["reason"] = f"load:{type(exc).__name__}"
        return record
    if metrics is None:
        record["reason"] = "bad_motion"
        return record
    bucket, reason = classify_eligible(
        family=family, source_path=source_path, metrics=metrics, cfg=cfg
    )
    record["bucket"] = bucket
    record["reason"] = reason
    record.update(metrics)
    return record


def _filter_contact_manifest(
    source_path: Path, output_split: Path, kept_keys: set[str], family_by_key: dict[str, str]
) -> dict:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    output_sidecars = output_split / "reference_contact_events_v1"
    records = {}
    for key, old_record in source["records"].items():
        if key not in kept_keys:
            continue
        record = dict(old_record)
        record["sidecar_path"] = str(output_sidecars / f"{key}.npz")
        record["status"] = "linked_from_source"
        records[key] = record
    grouped: dict[str, list[dict]] = defaultdict(list)
    for key, record in records.items():
        grouped[family_by_key[key]].append(record)
    result = {key: value for key, value in source.items() if key != "records"}
    result["catalog_root"] = str(output_split)
    result["output_root"] = str(output_sidecars)
    result["selection"] = {
        "total_catalog": len(records),
        "selected": len(records),
        "sample_per_family": None,
        "limit": None,
        "seed": source.get("selection", {}).get("seed", 42),
        "derived_from": str(source_path.parent.parent),
    }
    result["status_counts"] = {"linked_from_source": len(records)}
    result["family_counts"] = dict(Counter(family_by_key.values()))
    result["aggregate"] = _mean_record_fields(list(records.values()))
    result["by_family"] = {
        family: {"count": len(items), **_mean_record_fields(items)}
        for family, items in sorted(grouped.items())
    }
    queues = source.get("qa_review_queues", {})
    result["qa_review_queues"] = {
        name: [key for key in keys if key in kept_keys] for name, keys in queues.items()
    }
    result["records"] = records
    return result


def _write_family_manifest(
    path: Path, catalog_root: Path, records: list[dict], *, runtime_manifest: bool
) -> None:
    payload_records = {}
    family_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for record in records:
        source_path = Path(record["source_path"])
        family, labels, source = classify_motion(source_path)
        payload_records[record["catalog_key"]] = {
            "family": family,
            "labels": labels,
            "source": source,
            "source_path": str(source_path),
            "v8_bucket": record["bucket"],
        }
        family_counts[family] += 1
        source_counts[source] += 1
    payload = {
        "format_version": 1,
        "catalog_root": str(catalog_root),
        "classification": "exclusive priority family plus non-exclusive audit labels",
        "runtime_auto_discovery": runtime_manifest,
        "families": list(FAMILIES),
        "family_counts": dict(family_counts),
        "source_counts": dict(source_counts),
        "v8_bucket_counts": dict(Counter((record["bucket"] for record in records))),
        "records": payload_records,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _select_keep_all(eligible: list[dict]) -> list[dict]:
    selected = list(eligible)
    for record in selected:
        record["selected"] = True
        record["selection_mode"] = "keep_all"
    return selected


def _build_long_strip_subset(split_dir: Path) -> dict:
    """Write ``long_strip_lateral_le_0p5m`` under one split root."""
    dst = split_dir / LONG_STRIP_SUBSET_DIR
    if dst.exists():
        raise FileExistsError(dst)
    selected: list[tuple[Path, float]] = []
    for pkl in sorted(split_dir.glob("*.pkl")):
        try:
            lat = _max_lateral_offset(pkl)
        except Exception as exc:
            print(f"[{split_dir.name}] reject malformed {pkl.name}: {exc}", flush=True)
            continue
        if lat <= LONG_STRIP_MAX_LATERAL_M:
            selected.append((pkl, lat))
    dst.mkdir(parents=True)
    side_dst = dst / "reference_contact_events_v1"
    side_dst.mkdir()
    keys = {p.stem for p, _ in selected}
    for pkl, _ in selected:
        (dst / pkl.name).symlink_to(pkl.resolve())
        side = split_dir / "reference_contact_events_v1" / f"{pkl.stem}.npz"
        if not side.is_file():
            raise FileNotFoundError(side)
        os.link(side, side_dst / side.name)
    for manifest_name in (
        "reference_contact_events_manifest_v1.json",
        "motion_family_manifest.json",
        "motion_family_audit.json",
    ):
        source = split_dir / manifest_name
        if not source.is_file():
            continue
        data = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("motions"), list):
            data["motions"] = [x for x in data["motions"] if str(x.get("key", "")) in keys]
        elif isinstance(data, dict) and isinstance(data.get("records"), dict):
            data["records"] = {k: v for k, v in data["records"].items() if k in keys}
            if "family_counts" in data:
                data["family_counts"] = dict(
                    Counter((str(v.get("family")) for v in data["records"].values()))
                )
        (dst / manifest_name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    report = {
        "source_split": str(split_dir),
        "criterion": "max abs heading-local lateral displacement from frame 0",
        "max_lateral_m": float(LONG_STRIP_MAX_LATERAL_M),
        "selected": len(selected),
        "total": len(list(split_dir.glob("*.pkl"))),
        "max_lateral_selected_m": max((x[1] for x in selected), default=0.0),
        "motions": [{"key": x[0].stem, "max_lateral_m": x[1]} for x in selected],
    }
    (dst / "long_strip_subset_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _parse_v8_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, prog="build_motion_library.py v8")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Paired source catalog with train/test splits, family manifests and contact sidecars",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-dur-s", type=float, default=2.0)
    parser.add_argument("--min-z-mean", type=float, default=0.72)
    parser.add_argument("--min-z-min", type=float, default=0.6)
    parser.add_argument("--min-moving-frames", type=int, default=5)
    parser.add_argument("--min-yaw-align-frac-45", type=float, default=0.7)
    parser.add_argument("--min-heading-fwd-share", type=float, default=0.7)
    parser.add_argument("--max-heading-lat-share", type=float, default=0.55)
    parser.add_argument("--max-speed-loco", type=float, default=2.5)
    parser.add_argument("--min-asym-mild", type=float, default=0.15)
    parser.add_argument("--max-asym-mild", type=float, default=0.4)
    parser.add_argument("--gentle-min-yaw-span", type=float, default=0.4)
    parser.add_argument("--gentle-clear-yaw-span", type=float, default=0.55)
    parser.add_argument("--gentle-min-yaw-rate", type=float, default=0.15)
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs",
        help="Write slow_walk pool mirrors here (json/txt).",
    )
    return parser.parse_args(argv)


def build_v8(argv=None) -> None:
    args = _parse_v8_args(argv)
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists() and (not args.dry_run):
        raise FileExistsError(f"versioned output already exists: {output}")
    cfg = _gate_cfg_from_args(args)
    jobs: list[tuple] = []
    for split in ("train", "test"):
        split_dir = source / split
        sidecar_dir = split_dir / "reference_contact_events_v1"
        family_name = (
            "motion_family_manifest.json" if split == "train" else "motion_family_audit.json"
        )
        family = json.loads((split_dir / family_name).read_text(encoding="utf-8"))
        keys = [
            line.strip()
            for line in (source / f"{split}_motion_keys.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        if args.limit is not None:
            keys = keys[: int(args.limit)]
        for key in keys:
            fam_rec = family["records"][key]
            sidecar = sidecar_dir / f"{key}.npz"
            if not sidecar.is_file():
                raise FileNotFoundError(sidecar)
            pkl = split_dir / f"{key}.pkl"
            if not pkl.exists():
                raise FileNotFoundError(pkl)
            jobs.append(
                (
                    split,
                    key,
                    fam_rec["family"],
                    fam_rec["source"],
                    fam_rec["source_path"],
                    str(pkl.resolve()),
                    str(sidecar),
                    cfg,
                )
            )
    print(f"[v8-build] scanning {len(jobs)} motions with {args.workers} workers", flush=True)
    decisions: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            decisions.append(fut.result())
            if i % 5000 == 0:
                print(f"[v8-build] scored {i}/{len(jobs)}", flush=True)
    eligible = [record for record in decisions if record["bucket"] != "reject"]
    selected_by_split: dict[str, list[dict]] = {}
    for split in ("train", "test"):
        split_eligible = [record for record in eligible if record["split"] == split]
        selected_by_split[split] = _select_keep_all(split_eligible)
    selected = [record for split in ("train", "test") for record in selected_by_split[split]]
    selected_keys = {(record["split"], record["catalog_key"]) for record in selected}
    for record in decisions:
        record["selected"] = (record["split"], record["catalog_key"]) in selected_keys
    train_selected = selected_by_split["train"]
    slow_pool = sorted(
        [
            {
                "catalog_key": r["catalog_key"],
                "mean_speed": float(r["mean_speed_loco"]),
                "mean_speed_loco": float(r["mean_speed_loco"]),
                "mean_speed_all": float(r.get("mean_speed_all", r["mean_speed_loco"])),
                "moving_frac": float(r.get("moving_frac", 0.0)),
                "family": r["family"],
                "bucket": r["bucket"],
                "split": "train",
                "source": r["source"],
                "dur_s": float(r["dur_s"]),
                "yaw_align_frac_45": float(r.get("yaw_align_frac_45", 0.0)),
                "heading_fwd_share": float(r.get("heading_fwd_share", 0.0)),
            }
            for r in train_selected
            if SLOW_SPEED_MIN <= float(r["mean_speed_loco"]) <= SLOW_SPEED_MAX
        ],
        key=lambda row: (row["mean_speed_loco"], row["catalog_key"]),
    )
    fam_ct = Counter((r["family"] for r in slow_pool))
    bucket_ct = Counter((r["bucket"] for r in slow_pool))

    def _bucket_stats(rows: list[dict]) -> dict:
        counts = Counter((record["bucket"] for record in rows))
        total = max(sum(counts.values()), 1)
        return {
            "total": sum(counts.values()),
            "counts": dict(counts),
            "shares": {name: counts.get(name, 0) / total for name in BUCKETS},
        }

    summary = {
        "format_version": 1,
        "source_catalog": str(source),
        "output_catalog": str(output),
        "policy": {
            "description": f"v8: instantaneous heading yaw-align (speed≥0.1 frames); no initial-frame net-forward / sharp-turn reject; slow_walk uses mean_speed_loco∈[{SLOW_SPEED_MIN},{SLOW_SPEED_MAX}]; long_strip |y|≤{LONG_STRIP_MAX_LATERAL_M}m",
            "mix_mode": "keep_all",
            "target_shares": dict(DEFAULT_TARGETS),
            "seed": int(args.seed),
            "kinematic_gates": cfg,
            "ban_families": sorted(BAN_FAMILIES),
            "heading_frame": "instantaneous root yaw (xyzw); moving frames speed≥0.1",
            "slow_walk_boost": {
                "speed_min": SLOW_SPEED_MIN,
                "speed_max": SLOW_SPEED_MAX,
                "families": "*",
                "speed_definition": f"mean of per-frame root XY speed after dropping frames with speed < {STATIONARY_SPEED} m/s",
                "train_pool_size": len(slow_pool),
                "train_pool_by_family": dict(fam_ct),
                "train_pool_by_bucket": dict(bucket_ct),
            },
            "long_strip": {
                "subset_dir": LONG_STRIP_SUBSET_DIR,
                "max_lateral_m": LONG_STRIP_MAX_LATERAL_M,
                "frame": "heading-local y from frame-0 root",
            },
        },
        "total": len(decisions),
        "eligible": len(eligible),
        "selected": len(selected),
        "rejected": len(decisions) - len(eligible),
        "eligible_rate": len(eligible) / max(len(decisions), 1),
        "selected_rate": len(selected) / max(len(decisions), 1),
        "reason_counts": dict(Counter((record["reason"] for record in decisions))),
        "eligible_buckets": _bucket_stats(eligible),
        "selected_buckets": _bucket_stats(selected),
        "by_split": {},
        "by_source": {},
        "by_family": {},
    }
    for field in ("split", "source", "family"):
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record in decisions:
            grouped[str(record[field])].append(record)
        summary[f"by_{field}"] = {
            key: {
                "total": len(items),
                "eligible": sum((item["bucket"] != "reject" for item in items)),
                "selected": sum((item["selected"] for item in items)),
                "reject_reasons": dict(
                    Counter((item["reason"] for item in items if item["bucket"] == "reject"))
                ),
                "eligible_buckets": dict(
                    Counter((item["bucket"] for item in items if item["bucket"] != "reject"))
                ),
                "selected_buckets": dict(
                    Counter((item["bucket"] for item in items if item["selected"]))
                ),
            }
            for key, items in sorted(grouped.items())
        }
    for split in ("train", "test"):
        summary["by_split"][split]["eligible_mix"] = _bucket_stats(
            [record for record in eligible if record["split"] == split]
        )
        summary["by_split"][split]["selected_mix"] = _bucket_stats(selected_by_split[split])
    preview = {
        "train_selected": len(train_selected),
        "test_selected": len(selected_by_split["test"]),
        "slow_walk_train_pool": len(slow_pool),
        "slow_by_family": dict(fam_ct),
        "A443_arc_selected": any(
            (
                r["catalog_key"] == "walk_arc_cw_loop_R_very_slow_001__A443" and r["selected"]
                for r in decisions
            )
        ),
    }
    print(
        json.dumps(
            {
                "preview": preview,
                "summary_rates": {
                    "eligible_rate": summary["eligible_rate"],
                    "selected": summary["selected"],
                    "eligible": summary["eligible"],
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.dry_run:
        print(json.dumps(summary["policy"], indent=2, ensure_ascii=False), flush=True)
        return
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        for split, split_records in selected_by_split.items():
            source_split = source / split
            output_split = temporary / split
            sidecar_dir = output_split / "reference_contact_events_v1"
            output_split.mkdir()
            sidecar_dir.mkdir()
            source_links = {path.stem: path for path in source_split.glob("*.pkl")}
            for record in split_records:
                key = record["catalog_key"]
                source_link = source_links.get(key)
                if source_link is None:
                    raise FileNotFoundError(f"missing source motion link: {split}/{key}")
                (output_split / source_link.name).symlink_to(source_link.resolve())
                sidecar_source = Path(record["contact_sidecar_path"])
                os.link(sidecar_source, sidecar_dir / sidecar_source.name)
            kept_keys = {record["catalog_key"] for record in split_records}
            family_by_key = {record["catalog_key"]: record["family"] for record in split_records}
            contact_manifest = _filter_contact_manifest(
                source_split / "reference_contact_events_manifest_v1.json",
                output / split,
                kept_keys,
                family_by_key,
            )
            (output_split / "reference_contact_events_manifest_v1.json").write_text(
                json.dumps(contact_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            family_name = (
                "motion_family_manifest.json" if split == "train" else "motion_family_audit.json"
            )
            _write_family_manifest(
                output_split / family_name,
                output / split,
                split_records,
                runtime_manifest=split == "train",
            )
            (temporary / f"{split}_motion_keys.txt").write_text(
                "".join((f"{record['catalog_key']}\n" for record in split_records)),
                encoding="utf-8",
            )
        with (temporary / "quality_filter_manifest.jsonl").open("w", encoding="utf-8") as stream:
            for record in decisions:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        (temporary / "quality_filter_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        pool_payload = {
            "description": f"v8 slow_walk_boost pool: selected instantaneous yaw-align motions with mean_speed_loco∈[{SLOW_SPEED_MIN},{SLOW_SPEED_MAX}] (frames with speed<{STATIONARY_SPEED} dropped before mean).",
            "criteria": summary["policy"]["slow_walk_boost"],
            "counts": {
                "train_pool": len(slow_pool),
                "by_family": dict(fam_ct),
                "by_bucket": dict(bucket_ct),
            },
            "motions": slow_pool,
        }
        (temporary / "slow_walk_boost_pool.json").write_text(
            json.dumps(pool_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (temporary / "slow_walk_boost_pool.txt").write_text(
            "".join((f"{r['catalog_key']}\n" for r in slow_pool)), encoding="utf-8"
        )
        temporary.replace(output)
        strip_reports = {}
        for split in ("train", "test"):
            strip_reports[split] = _build_long_strip_subset(output / split)
            print(
                f"[v8-build] long_strip {split}: {strip_reports[split]['selected']}/{strip_reports[split]['total']}",
                flush=True,
            )
        summary["policy"]["long_strip"]["by_split"] = {
            k: {"selected": v["selected"], "total": v["total"]} for k, v in strip_reports.items()
        }
        (output / "quality_filter_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        train_n = len(selected_by_split["train"])
        test_n = len(selected_by_split["test"])
        mix = summary["selected_buckets"]["shares"]
        (output / "README.md").write_text(
            f"# Forward-locomotion motion library (v8)\n\nDerived without modifying `{source}`.\n\n## Gate-1 (selected)\nInstantaneous heading yaw-align on frames with root XY speed ≥ {STATIONARY_SPEED} m/s (frac∠<45°, heading-forward share, heading-lateral share). Family/name bans for sideways / jump / crouch / terrain / obstacle. **No** initial-heading net-forward or sharp-turn yaw-span reject (arcs/loops that walk along heading stay).\n\n## Slow-walk boost\n- Drop frames with speed < {STATIONARY_SPEED} m/s, then mean → `mean_speed_loco`\n- Pool: selected ∩ `mean_speed_loco` ∈ [{SLOW_SPEED_MIN}, {SLOW_SPEED_MAX}], families=`*`\n- Train pool size: {len(slow_pool):,}\n\n## Long-strip subset\n`{LONG_STRIP_SUBSET_DIR}`: heading-local |y| from frame 0 ≤ {LONG_STRIP_MAX_LATERAL_M} m (train {strip_reports['train']['selected']:,} / test {strip_reports['test']['selected']:,}).\n\nmix_mode=`keep_all`; seed={args.seed}.\n\nTrain/test selected: {train_n:,}/{test_n:,}.\n\nSelected shares:\n"
            + "\n".join((f"- {name}: {100.0 * mix.get(name, 0.0):.1f}%" for name in BUCKETS))
            + "\n",
            encoding="utf-8",
        )
        docs_dir = args.docs_dir.expanduser().resolve()
        if docs_dir.is_dir():
            shutil.copy2(
                output / "slow_walk_boost_pool.json",
                docs_dir / "v8_train_slow_walk_boost_pool.json",
            )
            shutil.copy2(
                output / "slow_walk_boost_pool.txt", docs_dir / "v8_train_slow_walk_boost_pool.txt"
            )
    except Exception:
        if temporary.exists():
            print(f"[v8-build] incomplete output retained for audit: {temporary}", flush=True)
        raise
    print(
        f"[v8-build] complete output={output} selected={len(selected)} (train={len(selected_by_split['train'])}, test={len(selected_by_split['test'])}) slow_pool={len(slow_pool)}",
        flush=True,
    )


DEFAULT_V8 = Path(
    "/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8"
)
DEFAULT_AMASS = Path("/opt/ci/ws0001/ws_build_0001/AMASS/motion_lib_v9_g1_raw")
DEFAULT_V9_OUTPUT = Path(
    "/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9"
)


def _split_for_key(key: str, seed: int, train_ratio: float) -> str:
    """Stable split independent of file enumeration / Python hash randomization."""
    digest = hashlib.sha256(f"v9-amass-split:{seed}:{key}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "train" if u < train_ratio else "test"


def _amass_family_and_labels(payload: dict, pkl: Path) -> tuple[str, list[str], str]:
    raw_path = Path(str(payload.get("source_path", pkl.name)))
    family, labels, _ = classify_motion(raw_path)
    return (family, labels, "amass_scalebfm")


def _score_one(item: tuple[str, str, str, list[str], str, dict]) -> dict:
    split, key, source_pkl_s, labels, family, cfg = item
    source_pkl = Path(source_pkl_s)
    record = {
        "split": split,
        "catalog_key": key,
        "family": family,
        "source": "amass_scalebfm",
        "source_path": "",
        "labels": labels,
        "bucket": "reject",
        "reason": "",
        "selected": False,
        "catalog_pkl": str(source_pkl),
    }
    try:
        packed = joblib.load(source_pkl)
        payload = packed[key]
        record["source_path"] = str(payload.get("source_path", source_pkl.name))
        metrics = analyze_motion_kinematics(source_pkl)
        if metrics is None:
            record["reason"] = "bad_motion"
            return record
        bucket, reason = classify_eligible(
            family=family, source_path=record["source_path"], metrics=metrics, cfg=cfg
        )
        record.update(metrics)
        record["bucket"], record["reason"] = (bucket, reason)
        record["selected"] = bucket != "reject"
        return record
    except Exception as exc:
        record["reason"] = f"load:{type(exc).__name__}"
        return record


def _load_contact_records(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("records", {})
    if not isinstance(records, dict):
        raise ValueError(f"invalid contact manifest: {path}")
    return records


def _write_contact_manifest(
    out_split: Path, records: dict[str, dict], family_records: dict[str, dict]
) -> None:
    groups: dict[str, list[dict]] = defaultdict(list)
    for key, record in records.items():
        groups[family_records[key]["family"]].append(record)
    payload = {
        "format_version": 1,
        "catalog_root": str(out_split),
        "output_root": str(out_split / "reference_contact_events_v1"),
        "selection": {
            "total_catalog": len(records),
            "selected": len(records),
            "derived_from": "v8 + amass_scalebfm",
        },
        "status_counts": dict(Counter((str(r.get("status", "unknown")) for r in records.values()))),
        "family_counts": dict(Counter((r["family"] for r in family_records.values()))),
        "aggregate": _mean_record_fields(list(records.values())),
        "by_family": {
            family: {"count": len(rows), **_mean_record_fields(rows)}
            for family, rows in sorted(groups.items())
        },
        "records": records,
        "runtime_contract": {
            "frame_domain": "MotionLib target_fps=50; sidecars generated by prepare_motion_library.py contacts"
        },
    }
    (out_split / "reference_contact_events_manifest_v1.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _write_v9_family_manifest(out_split: Path, records: dict[str, dict], *, runtime: bool) -> None:
    payload = {
        "format_version": 1,
        "catalog_root": str(out_split),
        "classification": "v8 exclusive priority family; AMASS source preserved as amass_scalebfm",
        "runtime_auto_discovery": runtime,
        "families": list(FAMILIES),
        "family_counts": dict(Counter((r["family"] for r in records.values()))),
        "source_counts": dict(Counter((r["source"] for r in records.values()))),
        "v8_bucket_counts": dict(Counter((r["v8_bucket"] for r in records.values()))),
        "records": records,
    }
    name = "motion_family_manifest.json" if runtime else "motion_family_audit.json"
    (out_split / name).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _v8_selected_records(v8: Path, split: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (v8 / "quality_filter_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line).get("split") == split
        and json.loads(line).get("selected")
    ]


def _parse_v9_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, prog="build_motion_library.py v9")
    p.add_argument("--v8", type=Path, default=DEFAULT_V8)
    p.add_argument("--amass", type=Path, default=DEFAULT_AMASS)
    p.add_argument("--output", type=Path, default=DEFAULT_V9_OUTPUT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-dur-s", type=float, default=2.0)
    p.add_argument("--min-z-mean", type=float, default=0.72)
    p.add_argument("--min-z-min", type=float, default=0.6)
    p.add_argument("--min-moving-frames", type=int, default=5)
    p.add_argument("--min-yaw-align-frac-45", type=float, default=0.7)
    p.add_argument("--min-heading-fwd-share", type=float, default=0.7)
    p.add_argument("--max-heading-lat-share", type=float, default=0.55)
    p.add_argument("--max-speed-loco", type=float, default=2.5)
    p.add_argument("--min-asym-mild", type=float, default=0.15)
    p.add_argument("--max-asym-mild", type=float, default=0.4)
    p.add_argument("--gentle-min-yaw-span", type=float, default=0.4)
    p.add_argument("--gentle-clear-yaw-span", type=float, default=0.55)
    p.add_argument("--gentle-min-yaw-rate", type=float, default=0.15)
    return p.parse_args(argv)


def build_v9(argv=None) -> None:
    args = _parse_v9_args(argv)
    v8, amass, output = (
        args.v8.expanduser().resolve(),
        args.amass.expanduser().resolve(),
        args.output.expanduser().resolve(),
    )
    if not v8.is_dir() or not amass.is_dir():
        raise FileNotFoundError(f"v8={v8} amass={amass}")
    if output.exists() and (not args.dry_run):
        raise FileExistsError(f"versioned output exists: {output}")
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("train-ratio must be in (0,1)")
    cfg = _gate_cfg_from_args(args)
    amass_files = sorted(amass.glob("*.pkl"))
    contact_dir = amass / "reference_contact_events_v1"
    if not amass_files or not contact_dir.is_dir():
        raise RuntimeError("AMASS package/contact sidecars missing")
    jobs = []
    for pkl in amass_files:
        packed = joblib.load(pkl)
        key = next(iter(packed))
        payload = packed[key]
        if not (contact_dir / f"{key}.npz").is_file():
            raise FileNotFoundError(contact_dir / f"{key}.npz")
        family, labels, _ = _amass_family_and_labels(payload, pkl)
        jobs.append(
            (_split_for_key(key, args.seed, args.train_ratio), key, str(pkl), labels, family, cfg)
        )
    print(f"[v9-build] scoring AMASS={len(jobs)} workers={args.workers}", flush=True)
    decisions = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_score_one, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            decisions.append(future.result())
            if i % 2000 == 0 or i == len(jobs):
                print(f"[v9-build] scored {i}/{len(jobs)}", flush=True)
    decisions.sort(key=lambda r: r["catalog_key"])
    selected = [r for r in decisions if r["selected"]]
    v8_rows = {split: _v8_selected_records(v8, split) for split in ("train", "test")}
    preview = {
        "amass_total": len(decisions),
        "amass_selected": len(selected),
        "amass_by_split": dict(Counter((r["split"] for r in selected))),
        "v8_by_split": {s: len(v8_rows[s]) for s in v8_rows},
        "reason_counts": dict(Counter((r["reason"] for r in decisions))),
    }
    print(json.dumps(preview, indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    temporary.mkdir(parents=True)
    amass_contacts = _load_contact_records(amass / "reference_contact_events_manifest_v1.json")
    try:
        final_family: dict[str, dict[str, dict]] = {"train": {}, "test": {}}
        final_contacts: dict[str, dict[str, dict]] = {"train": {}, "test": {}}
        for split in ("train", "test"):
            out_split = temporary / split
            out_split.mkdir()
            (out_split / "reference_contact_events_v1").mkdir()
            v8_contact = _load_contact_records(
                v8 / split / "reference_contact_events_manifest_v1.json"
            )
            v8_family_name = (
                "motion_family_manifest.json" if split == "train" else "motion_family_audit.json"
            )
            v8_family = json.loads((v8 / split / v8_family_name).read_text(encoding="utf-8"))[
                "records"
            ]
            for key, meta in v8_family.items():
                pkl = v8 / split / f"{key}.pkl"
                side = v8 / split / "reference_contact_events_v1" / f"{key}.npz"
                (out_split / pkl.name).symlink_to(pkl.resolve())
                os.link(side, out_split / "reference_contact_events_v1" / side.name)
                final_family[split][key] = {**meta, "v8_bucket": meta.get("v8_bucket", "selected")}
                rec = dict(v8_contact[key])
                rec.update(
                    {
                        "catalog_key": key,
                        "sidecar_path": str(out_split / "reference_contact_events_v1" / side.name),
                        "status": "hardlinked_from_v8",
                    }
                )
                final_contacts[split][key] = rec
            for row in selected:
                if row["split"] != split:
                    continue
                key, pkl = (row["catalog_key"], Path(row["catalog_pkl"]))
                side = contact_dir / f"{key}.npz"
                if key in final_family[split]:
                    raise RuntimeError(f"key collision {key}")
                (out_split / pkl.name).symlink_to(pkl.resolve())
                os.link(side, out_split / "reference_contact_events_v1" / side.name)
                final_family[split][key] = {
                    "family": row["family"],
                    "labels": row["labels"],
                    "source": "amass_scalebfm",
                    "source_path": row["source_path"],
                    "v8_bucket": row["bucket"],
                }
                rec = dict(amass_contacts[key])
                rec.update(
                    {
                        "catalog_key": key,
                        "sidecar_path": str(out_split / "reference_contact_events_v1" / side.name),
                        "status": "hardlinked_from_amass",
                    }
                )
                final_contacts[split][key] = rec
            _write_contact_manifest(out_split, final_contacts[split], final_family[split])
            _write_v9_family_manifest(out_split, final_family[split], runtime=split == "train")
            (temporary / f"{split}_motion_keys.txt").write_text(
                "".join((f"{key}\n" for key in sorted(final_family[split]))), encoding="utf-8"
            )
        slow_v8 = json.loads((v8 / "slow_walk_boost_pool.json").read_text(encoding="utf-8")).get(
            "motions", []
        )
        slow_amass = [
            {
                "catalog_key": r["catalog_key"],
                "mean_speed": r["mean_speed_loco"],
                "mean_speed_loco": r["mean_speed_loco"],
                "mean_speed_all": r["mean_speed_all"],
                "moving_frac": r["moving_frac"],
                "family": r["family"],
                "bucket": r["bucket"],
                "split": "train",
                "source": "amass_scalebfm",
                "dur_s": r["dur_s"],
                "yaw_align_frac_45": r["yaw_align_frac_45"],
                "heading_fwd_share": r["heading_fwd_share"],
            }
            for r in selected
            if r["split"] == "train" and SLOW_SPEED_MIN <= r["mean_speed_loco"] <= SLOW_SPEED_MAX
        ]
        slow = sorted(slow_v8 + slow_amass, key=lambda r: (r["mean_speed_loco"], r["catalog_key"]))
        slow_payload = {
            "description": "v9: v8 slow-walk pool plus selected AMASS under identical v8 speed rule.",
            "criteria": {
                "speed_min": SLOW_SPEED_MIN,
                "speed_max": SLOW_SPEED_MAX,
                "stationary_speed": STATIONARY_SPEED,
            },
            "counts": {
                "train_pool": len(slow),
                "by_family": dict(Counter((r["family"] for r in slow))),
                "by_source": dict(Counter((r["source"] for r in slow))),
            },
            "motions": slow,
        }
        (temporary / "slow_walk_boost_pool.json").write_text(
            json.dumps(slow_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (temporary / "slow_walk_boost_pool.txt").write_text(
            "".join((f"{r['catalog_key']}\n" for r in slow)), encoding="utf-8"
        )
        summary = {
            "format_version": 1,
            "base_catalog": str(v8),
            "amass_catalog": str(amass),
            "output_catalog": str(output),
            "policy": {
                "base_membership": "frozen v8 selected membership",
                "amass_gate": "shared build_motion_library.classify_eligible",
                "kinematic_gates": cfg,
                "split": {
                    "method": "sha256(v9-amass-split:seed:key)",
                    "seed": args.seed,
                    "train_ratio": args.train_ratio,
                },
                "mix_mode": "keep_all",
                "target_shares": DEFAULT_TARGETS,
            },
            "amass": {
                "total": len(decisions),
                "selected": len(selected),
                "rejected": len(decisions) - len(selected),
                "reason_counts": dict(Counter((r["reason"] for r in decisions))),
                "by_split": {
                    s: {
                        "total": sum((r["split"] == s for r in decisions)),
                        "selected": sum((r["split"] == s and r["selected"] for r in decisions)),
                    }
                    for s in ("train", "test")
                },
            },
            "final": {
                s: {
                    "total": len(final_family[s]),
                    "by_source": dict(Counter((r["source"] for r in final_family[s].values()))),
                    "by_family": dict(Counter((r["family"] for r in final_family[s].values()))),
                }
                for s in ("train", "test")
            },
        }
        (temporary / "quality_filter_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (temporary / "quality_filter_manifest.jsonl").open("w", encoding="utf-8") as f:
            for row in decisions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(output)
        strips = {s: _build_long_strip_subset(output / s) for s in ("train", "test")}
        summary["long_strip"] = {
            s: {"selected": r["selected"], "total": r["total"]} for s, r in strips.items()
        }
        (output / "quality_filter_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (output / "README.md").write_text(
            "# G1-only motion library (v9)\n\nFrozen v8 members plus ScaleBFM-retargeted AMASS G1 motions accepted by the identical v8 quality gate. No SMPL motion entries are present.\n",
            encoding="utf-8",
        )
    except Exception:
        print(f"[v9-build] incomplete output retained: {temporary}", flush=True)
        raise
    print(json.dumps(summary["final"], indent=2), flush=True)


def _records_for_split(v9_root: Path, split: str) -> dict[str, dict]:
    """Return v9 AMASS records, accepting the older test audit filename."""
    split_root = v9_root / split
    candidates = (
        split_root / "motion_family_manifest.json",
        split_root / "motion_family_audit.json",
    )
    manifest_path = next((path for path in candidates if path.is_file()), None)
    if manifest_path is None:
        raise FileNotFoundError(
            f"{split}: neither family manifest nor audit exists under {split_root}"
        )
    records = json.loads(manifest_path.read_text())["records"]
    return {key: value for key, value in records.items() if value.get("source") == "amass_scalebfm"}


def _motion_lib_target_len(num_frames: int, src_fps: float, dst_fps: float = 50.0) -> int:
    """Frame count after gear_sonic ``arange(0, duration, 1/dst_fps)`` upsample."""
    if num_frames < 2 or abs(float(src_fps) - float(dst_fps)) < 1e-06:
        return int(num_frames)
    duration = (int(num_frames) - 1) / float(src_fps)
    return int(np.arange(0.0, duration, 1.0 / float(dst_fps)).size)


def _repair_sidecar_length(smpl_path: Path, g1_path: Path, target_fps: float = 50.0) -> str:
    """Trim an already-written SMPL sidecar to the runtime G1 upsample length.

    The first full conversion used inclusive linspace 30→50, which is systematically
    one frame longer than motion_lib's exclusive-end arange.  Only ``+1`` mismatches
    are repaired in place; anything else is reported as ``mismatch``.
    """
    g1_pack = joblib.load(g1_path)
    key = smpl_path.stem
    g1 = (
        g1_pack[key]
        if isinstance(g1_pack, dict) and key in g1_pack
        else g1_pack
        if isinstance(g1_pack, dict) and "dof" in g1_pack
        else next(iter(g1_pack.values()))
    )
    smpl_pack = joblib.load(smpl_path)
    flat = not (isinstance(smpl_pack, dict) and key in smpl_pack)
    smpl = smpl_pack if flat else smpl_pack[key]
    g1_n = int(np.asarray(g1["dof"]).shape[0])
    g1_fps = float(g1["fps"])
    expect = _motion_lib_target_len(g1_n, g1_fps, target_fps)
    have = int(np.asarray(smpl["smpl_joints"]).shape[0])
    if have == expect:
        return "ok"
    if have != expect + 1:
        return f"mismatch have={have} expect={expect} g1={g1_n}@{g1_fps}"
    for field in ("pose_aa", "smpl_joints", "transl"):
        if field in smpl:
            smpl[field] = np.asarray(smpl[field])[:expect]
    smpl["fps"] = int(round(target_fps))
    smpl["length_repair"] = "trim_inclusive_endpoint_to_motion_lib_arange"
    out = smpl if flat else {key: smpl}
    tmp = smpl_path.with_suffix(".pkl.tmp")
    joblib.dump(out, tmp)
    tmp.replace(smpl_path)
    return "trimmed"


def _convert_job(job: tuple[str, str, str, str, str, int]) -> dict:
    from scripts.perceptive_sonic.convert_motions import _IDENTITY, convert_one

    key, npz_s, retarget_s, out_s, model_s, target_fps = job
    npz_path = Path(npz_s)
    retarget_path = Path(retarget_s)
    out_path = Path(out_s)
    if out_path.is_file():
        entry = joblib.load(out_path)
        if entry.get("source_npz") == str(npz_path) and int(entry.get("fps", -1)) == target_fps:
            return {
                "key": key,
                "status": "existing",
                "frames": int(np.asarray(entry["pose_aa"]).shape[0]),
            }
    import torch

    result = convert_one(
        npz_path=npz_path,
        key=key,
        smplx_model_path=Path(model_s),
        device=torch.device("cpu"),
        target_fps=float(target_fps),
        min_frames=16,
        world_rot=_IDENTITY,
        retargeted_path=retarget_path,
    )
    if result is None:
        raise RuntimeError("converter skipped clip")
    smpl_pack, _robot_pack = result
    entry = smpl_pack[key]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pkl.tmp")
    joblib.dump(entry, tmp_path)
    tmp_path.replace(out_path)
    return {"key": key, "status": "converted", "frames": int(entry["pose_aa"].shape[0])}


def build_smpl_pairs(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, prog="build_motion_library.py smpl")
    parser.add_argument("--v9-root", type=Path, required=True)
    parser.add_argument("--amass-root", type=Path, required=True)
    parser.add_argument("--retargeted-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test", "all"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit", type=int, help="Convert only the first N selected keys per split (smoke test)."
    )
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument(
        "--repair-lengths",
        action="store_true",
        help="Do not reconvert. Trim existing smpl/*.pkl that are +1 frame vs motion_lib's G1 30→50 upsample (arange exclusive end).",
    )
    parser.add_argument(
        "--smplx-model-path",
        type=Path,
        default=Path(
            "/opt/ci/ws0001/ws_build_0001/GRAIL/imports/GEM-SMPL/inputs/checkpoints/body_models/smplx"
        ),
    )
    args = parser.parse_args(argv)
    v9_root = args.v9_root.expanduser().resolve()
    amass_root = args.amass_root.expanduser().resolve()
    retargeted_root = args.retargeted_root.expanduser().resolve()
    out_root = args.output_root.expanduser().resolve()
    splits = ("train", "test") if args.split == "all" else (args.split,)
    if args.repair_lengths:
        summary: dict[str, object] = {"mode": "repair_lengths", "splits": {}}
        failures: list[str] = []
        for split in splits:
            records = _records_for_split(v9_root, split)
            split_out = out_root / split
            counts = {"ok": 0, "trimmed": 0, "missing": 0, "mismatch": 0}
            for key in sorted(records):
                smpl_path = split_out / f"{key}.pkl"
                g1_path = v9_root / split / f"{key}.pkl"
                if not g1_path.is_file():
                    hits = list((v9_root / split).rglob(f"{key}.pkl"))
                    g1_path = hits[0] if hits else g1_path
                if not smpl_path.is_file() or not g1_path.is_file():
                    counts["missing"] += 1
                    failures.append(
                        f"{split}/{key}: missing smpl={smpl_path.is_file()} g1={g1_path.is_file()}"
                    )
                    continue
                status = _repair_sidecar_length(smpl_path, g1_path, float(args.fps))
                if status == "ok":
                    counts["ok"] += 1
                elif status == "trimmed":
                    counts["trimmed"] += 1
                else:
                    counts["mismatch"] += 1
                    failures.append(f"{split}/{key}: {status}")
            summary["splits"][split] = counts
            print(f"[{split}] repair {counts}", flush=True)
        (out_root / "smpl_length_repair_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        if failures:
            (out_root / "smpl_length_repair_failures.txt").write_text("\n".join(failures) + "\n")
            print(f"FAILED {len(failures)} repairs", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        return 0
    all_manifest: dict[str, object] = {
        "format_version": 1,
        "description": "Corrected official-SONIC 24-joint SMPL sidecars paired to v9 AMASS G1 motions.",
        "coordinate": "z_up_passthrough",
        "target_fps": args.fps,
        "v9_root": str(v9_root),
        "amass_root": str(amass_root),
        "retargeted_root": str(retargeted_root),
        "splits": {},
    }
    failures: list[str] = []
    for split in splits:
        records = _records_for_split(v9_root, split)
        split_out = out_root / split
        jobs: list[tuple[str, str, str, str, str, int]] = []
        for key, record in sorted(records.items())[: args.limit]:
            source_rel = Path(record["source_path"])
            npz_path = amass_root / source_rel.with_suffix(".npz")
            retarget_path = retargeted_root / source_rel
            if not retarget_path.is_file():
                retarget_path = retargeted_root / f"{key}.pkl"
            if not npz_path.is_file() or not retarget_path.is_file():
                failures.append(
                    f"{split}/{key}: npz={npz_path.is_file()} retarget={retarget_path.is_file()}"
                )
                continue
            jobs.append(
                (
                    key,
                    str(npz_path),
                    str(retarget_path),
                    str(split_out / f"{key}.pkl"),
                    str(args.smplx_model_path),
                    args.fps,
                )
            )
        completed: list[dict] = []
        if jobs:
            with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
                future_to_key = {executor.submit(_convert_job, job): job[0] for job in jobs}
                for index, future in enumerate(as_completed(future_to_key), 1):
                    key = future_to_key[future]
                    try:
                        completed.append(future.result())
                    except Exception as exc:
                        failures.append(f"{split}/{key}: {type(exc).__name__}: {exc}")
                    if index % 50 == 0 or index == len(jobs):
                        print(
                            f"[{split}] {index}/{len(jobs)} complete; failures={len(failures)}",
                            flush=True,
                        )
        ok_keys = sorted((item["key"] for item in completed))
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / f"{split}_smpl_motion_keys.txt").write_text(
            "\n".join(ok_keys) + ("\n" if ok_keys else "")
        )
        all_manifest["splits"][split] = {
            "expected_pairs": len(records),
            "written_pairs": len(ok_keys),
            "converted": sum((item["status"] == "converted" for item in completed)),
            "existing": sum((item["status"] == "existing" for item in completed)),
            "smpl_dir": str(split_out),
        }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "smpl_pair_manifest.json").write_text(json.dumps(all_manifest, indent=2) + "\n")
    if failures:
        (out_root / "smpl_pair_failures.txt").write_text("\n".join(failures) + "\n")
        print(
            f"FAILED {len(failures)} pairs; details={out_root / 'smpl_pair_failures.txt'}",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(all_manifest, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Build v8/v9 G1 motion libraries and v9 SMPL pairs", add_help=False
    )
    parser.add_argument("command", choices=("v8", "v9", "smpl"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    builders = {"v8": build_v8, "v9": build_v9, "smpl": build_smpl_pairs}
    return int(builders[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
