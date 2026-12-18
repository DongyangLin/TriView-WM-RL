#!/usr/bin/env python3
"""Prepare source catalogs, family labels, contact sidecars and terrain subsets."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import os
import shutil
import joblib
import numpy as np
import hashlib
import math
import random
from dataclasses import dataclass
import importlib.util
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import torch
from omegaconf import OmegaConf

FAMILIES = (
    "normal_walk_jog_run",
    "turning_curved",
    "sideways_backward",
    "speed_stride_variation",
    "low_crouched",
    "asymmetric_injured",
    "obstacle_stair",
    "simple_jump_hop_leap",
    "grail_terrain",
)


def _tokens(path: Path) -> set[str]:
    return set(re.findall("[a-z]+", path.stem.lower()))


def classify_motion(path: Path) -> tuple[str, list[str], str]:
    """Return exclusive family, audit labels, and source for one resolved PKL."""
    text = path.stem.lower()
    tokens = _tokens(path)
    full = str(path)
    if "/GRAIL_Dataset/" in full:
        return ("grail_terrain", ["grail_terrain"], "grail")
    source = "motiondecode" if "/MotionDecode/" in full else "bones"
    labels: list[str] = []
    is_environment = text.startswith("2.1.") or text.startswith("2.2.")
    if is_environment or bool(tokens & {"obstacle", "stair", "stairs", "curb"}):
        labels.append("obstacle_stair")
    if (
        bool(tokens & {"jump", "hop", "leap", "leaping", "bounce"})
        or "standing_long_jump" in text
        or "leaping_over" in text
    ) and "triple_jump" not in text:
        labels.append("simple_jump_hop_leap")
    if bool(tokens & {"crouch", "stoop", "squat"}) or any(
        (phrase in text for phrase in ("low_height_walking", "variable_height_walking"))
    ):
        labels.append("low_crouched")
    if bool(tokens & {"injured", "inj", "limp", "limping"}):
        labels.append("asymmetric_injured")
    if bool(tokens & {"sideway", "sideways", "backward", "backwards"}) or "lateral_walking" in text:
        labels.append("sideways_backward")
    if bool(tokens & {"turn", "pivot", "spin", "arc", "cw", "ccw"}) or "turning_in_place" in text:
        labels.append("turning_curved")
    if bool(tokens & {"fast", "slow", "pace", "stride", "max"}) or any(
        (phrase in text for phrase in ("brisk_walking", "moderate_speed_running", "sprint_run"))
    ):
        labels.append("speed_stride_variation")
    locomotion = bool(
        tokens & {"walk", "walking", "walks", "jog", "jogging", "run", "running", "sprint"}
    )
    if locomotion:
        labels.append("normal_walk_jog_run")
    priority = (
        "obstacle_stair",
        "simple_jump_hop_leap",
        "low_crouched",
        "asymmetric_injured",
        "sideways_backward",
        "turning_curved",
        "speed_stride_variation",
        "normal_walk_jog_run",
    )
    family = next((name for name in priority if name in labels), "unclassified")
    return (family, labels, source)


def families_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    root = args.catalog.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    output = (args.output or root / "motion_family_manifest.json").expanduser().resolve()
    if output.exists() and (not args.overwrite):
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")
    records: dict[str, dict] = {}
    family_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for link in sorted(root.rglob("*.pkl")):
        target = link.resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Broken motion link: {link}")
        key = link.stem
        if key in records:
            raise RuntimeError(f"Duplicate motion catalog key: {key}")
        family, labels, source = classify_motion(target)
        records[key] = {
            "family": family,
            "labels": labels,
            "source": source,
            "source_path": str(target),
        }
        family_counts[family] += 1
        source_counts[source] += 1
    payload = {
        "format_version": 1,
        "catalog_root": str(root),
        "classification": "exclusive priority family plus non-exclusive audit labels",
        "families": list(FAMILIES),
        "family_counts": dict(family_counts),
        "source_counts": dict(source_counts),
        "records": records,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))


def _yaw_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _max_lateral_offset(path: Path) -> float:
    payload = next(iter(joblib.load(path).values()))
    pos = np.asarray(payload["root_trans_offset"], dtype=np.float64)
    quat = np.asarray(payload["root_rot"], dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or quat.shape != (pos.shape[0], 4):
        raise ValueError("invalid root trajectory")
    yaw0 = float(_yaw_xyzw(quat[:1])[0])
    delta = pos[:, :2] - pos[0, :2]
    lateral = -np.sin(yaw0) * delta[:, 0] + np.cos(yaw0) * delta[:, 1]
    return float(np.abs(lateral).max())


def _filter_json(src: Path, dst: Path, keys: set[str]) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("motions"), list):
            data["motions"] = [x for x in data["motions"] if str(x.get("key", "")) in keys]
        else:
            data = {k: v for k, v in data.items() if k in keys or not isinstance(v, dict)}
    dst.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def subset_main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", default="long_strip_lateral_le_0p5m")
    p.add_argument("--max-lateral-m", type=float, default=0.5)
    args = p.parse_args(argv)
    root = args.root.expanduser().resolve()
    for split in ("train", "test"):
        src = root / split
        dst = src / args.name
        if dst.exists():
            raise FileExistsError(f"refusing to overwrite {dst}")
        selected: list[tuple[Path, float]] = []
        for pkl in sorted(src.glob("*.pkl")):
            try:
                lat = _max_lateral_offset(pkl)
            except Exception as exc:
                print(f"[{split}] reject malformed {pkl.name}: {exc}")
                continue
            if lat <= args.max_lateral_m:
                selected.append((pkl, lat))
        dst.mkdir(parents=True)
        side_dst = dst / "reference_contact_events_v1"
        side_dst.mkdir()
        keys = {p.stem for p, _ in selected}
        for pkl, _ in selected:
            (dst / pkl.name).symlink_to(pkl.resolve())
            side = src / "reference_contact_events_v1" / f"{pkl.stem}.npz"
            if not side.is_file():
                raise FileNotFoundError(side)
            os.link(side, side_dst / side.name)
        for manifest in (
            "reference_contact_events_manifest_v1.json",
            "motion_family_manifest.json",
            "motion_family_audit.json",
        ):
            source = src / manifest
            if source.is_file():
                _filter_json(source, dst / manifest, keys)
        report = {
            "source_split": str(src),
            "criterion": "max abs heading-local lateral displacement from frame 0",
            "max_lateral_m": float(args.max_lateral_m),
            "selected": len(selected),
            "total": len(list(src.glob("*.pkl"))),
            "max_lateral_selected_m": max((x[1] for x in selected), default=0.0),
            "motions": [{"key": x[0].stem, "max_lateral_m": x[1]} for x in selected],
        }
        (dst / "long_strip_subset_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[{split}] {len(selected)}/{report['total']} -> {dst}")


@dataclass(frozen=True)
class Motion:
    source: str
    source_root: Path
    path: Path

    @property
    def relative_path(self) -> Path:
        return self.path.relative_to(self.source_root)


def _discover_bones(root: Path) -> list[Motion]:
    return [Motion("bones", root, path) for path in sorted(root.rglob("*.pkl"))]


def _discover_grail(root: Path) -> list[Motion]:
    paths = sorted(
        (path for path in root.rglob("*.pkl") if "robot" in path.relative_to(root).parts[:-1])
    )
    return [Motion("grail", root, path) for path in paths]


def _discover_motiondecode(root: Path) -> list[Motion]:
    return [Motion("motiondecode", root, path) for path in sorted(root.rglob("*.pkl"))]


def _catalog_key(motion: Motion) -> str:
    """Create a unique, filesystem-safe MotionLib key shorter than NAME_MAX."""
    relative = motion.relative_path.as_posix()
    digest = hashlib.sha256(f"{motion.source}:{relative}".encode()).hexdigest()[:16]
    stem = re.sub("[^A-Za-z0-9_.-]+", "_", motion.path.stem).strip("._")
    stem = stem[:180] or "motion"
    return f"{motion.source}__{digest}__{stem}"


def _require_dir(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {path}")
    return path


def _preflight_motiondecode(
    pkl_root: Path, csv_root: Path | None, dataset_root: Path | None
) -> None:
    if dataset_root is not None:
        partials = list((dataset_root / ".cache").rglob("*.incomplete"))
        if partials:
            raise RuntimeError(
                f"MotionDecode still has {len(partials)} *.incomplete downloads below {dataset_root / '.cache'}; finish the hf download before making the split"
            )
    if csv_root is not None:
        csv_count = sum((1 for _ in csv_root.rglob("*.csv")))
        pkl_count = sum((1 for _ in pkl_root.rglob("*.pkl")))
        if csv_count == 0:
            raise RuntimeError(f"No MotionDecode CSVs found below {csv_root}")
        if pkl_count != csv_count:
            raise RuntimeError(
                f"MotionDecode conversion is incomplete: csv={csv_count}, pkl={pkl_count}. Rerun convert_motiondecode_to_motion_lib.py before splitting."
            )


def _link_name(motion: Motion, used: set[str]) -> str:
    key = _catalog_key(motion)
    if key in used:
        raise RuntimeError(f"Catalog key collision: {key}")
    used.add(key)
    return key


def _write_split(
    output: Path, motions: list[Motion], train_count: int, seed: int, train_ratio: float
) -> None:
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Use a new versioned directory or remove it explicitly."
        )
    output.mkdir(parents=True)
    used: set[str] = set()
    counts: dict[str, Counter[str]] = {"train": Counter(), "test": Counter()}
    manifest_path = output / "manifest.jsonl"
    key_files = {
        "train": (output / "train_motion_keys.txt").open("w", encoding="utf-8"),
        "test": (output / "test_motion_keys.txt").open("w", encoding="utf-8"),
    }
    try:
        with manifest_path.open("w", encoding="utf-8") as manifest:
            for index, motion in enumerate(motions):
                split = "train" if index < train_count else "test"
                key = _link_name(motion, used)
                link_dir = output / split / motion.source
                link_dir.mkdir(parents=True, exist_ok=True)
                link = link_dir / f"{key}.pkl"
                link.symlink_to(motion.path)
                key_files[split].write(key + "\n")
                counts[split][motion.source] += 1
                record = {
                    "index": index,
                    "split": split,
                    "catalog_key": key,
                    "source": motion.source,
                    "source_root": str(motion.source_root),
                    "relative_path": motion.relative_path.as_posix(),
                    "source_path": str(motion.path),
                    "link_path": str(link.relative_to(output)),
                }
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        for stream in key_files.values():
            stream.close()
    summary = {
        "format_version": 1,
        "seed": seed,
        "split_method": "global seeded shuffle; exact count; no filtering/dedup/stratification",
        "train_ratio_requested": train_ratio,
        "total": len(motions),
        "train": train_count,
        "test": len(motions) - train_count,
        "train_ratio_actual": train_count / len(motions),
        "source_totals": dict(Counter((motion.source for motion in motions))),
        "split_source_counts": {split: dict(count) for split, count in counts.items()},
        "roots": {
            source: str(next((m.source_root for m in motions if m.source == source)))
            for source in ("bones", "grail", "motiondecode")
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        f"# Combined motion split\n\nSeed: `{seed}`; train/test: `{train_count}/{len(motions) - train_count}`.\n\nTrain:\n\n```bash\nexport PERCEPTIVE_SONIC_MOTION_LIBS={output / 'train'}\n```\n\nTest:\n\n```bash\nexport PERCEPTIVE_SONIC_MOTION_LIBS={output / 'test'}\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _parse_split_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bones-root",
        type=Path,
        default=Path("~/ws_build_0001/SONIC_DataSet/motion_lib_bones_seed/robot_filtered"),
    )
    parser.add_argument(
        "--grail-data-root", type=Path, default=Path("~/ws_build_0001/GRAIL_Dataset/data")
    )
    parser.add_argument(
        "--motiondecode-root",
        type=Path,
        default=Path("~/ws_build_0001/MotionDecode/motion_lib/robot"),
    )
    parser.add_argument(
        "--motiondecode-csv-root",
        type=Path,
        default=Path("~/ws_build_0001/MotionDecode/samples"),
        help="Used to require one converted PKL per downloaded CSV",
    )
    parser.add_argument(
        "--motiondecode-dataset-root",
        type=Path,
        default=Path("~/ws_build_0001/MotionDecode"),
        help="Used to reject a split while Hugging Face *.incomplete files remain",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and shuffle, but do not create the output catalog",
    )
    return parser.parse_args(argv)


def split_main(argv=None) -> None:
    args = _parse_split_args(argv)
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be between 0 and 1")
    bones_root = _require_dir(args.bones_root, "BONES robot_filtered")
    grail_root = _require_dir(args.grail_data_root, "GRAIL data")
    motiondecode_root = _require_dir(args.motiondecode_root, "MotionDecode motion_lib robot")
    csv_root = _require_dir(args.motiondecode_csv_root, "MotionDecode samples")
    dataset_root = _require_dir(args.motiondecode_dataset_root, "MotionDecode dataset")
    _preflight_motiondecode(motiondecode_root, csv_root, dataset_root)
    by_source = {
        "bones": _discover_bones(bones_root),
        "grail": _discover_grail(grail_root),
        "motiondecode": _discover_motiondecode(motiondecode_root),
    }
    for source, items in by_source.items():
        if not items:
            raise RuntimeError(f"No motion PKLs discovered for {source}")
    motions = [
        motion for source in ("bones", "grail", "motiondecode") for motion in by_source[source]
    ]
    random.Random(args.seed).shuffle(motions)
    train_count = math.floor(len(motions) * args.train_ratio)
    preview = {
        "seed": args.seed,
        "source_totals": {source: len(items) for source, items in by_source.items()},
        "total": len(motions),
        "train": train_count,
        "test": len(motions) - train_count,
    }
    if args.dry_run:
        print(json.dumps(preview, indent=2))
        return
    _write_split(
        args.output.expanduser().resolve(), motions, train_count, args.seed, args.train_ratio
    )


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTACT_MODULE_PATH = (
    REPO_ROOT
    / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/sonic/reference_contact_events.py"
)
CONTACT_SPEC = importlib.util.spec_from_file_location(
    "perceptive_sonic_reference_contact_events", CONTACT_MODULE_PATH
)
if CONTACT_SPEC is None or CONTACT_SPEC.loader is None:
    raise ImportError(f"cannot load contact extraction module: {CONTACT_MODULE_PATH}")
CONTACT_MODULE = importlib.util.module_from_spec(CONTACT_SPEC)
sys.modules[CONTACT_SPEC.name] = CONTACT_MODULE
CONTACT_SPEC.loader.exec_module(CONTACT_MODULE)
ContactExtractionConfig = CONTACT_MODULE.ContactExtractionConfig
extract_contact_events = CONTACT_MODULE.extract_contact_events
validate_contact_event_arrays = CONTACT_MODULE.validate_contact_event_arrays
DEFAULT_CATALOG_ROOT = Path(
    "~/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3"
)
DEFAULT_GEAR_ROOT = Path("~/ws_build_0001/GRAIL/imports/SONIC")
DEFAULT_MJCF = (
    DEFAULT_GEAR_ROOT / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
)
_WORKER_FK = None
_WORKER_FOOT_IDS: tuple[int, int] | None = None
_WORKER_SOLE_OFFSETS: torch.Tensor | None = None


def _extract_payload(data: object) -> dict:
    if not isinstance(data, dict) or not data:
        raise ValueError("motion PKL is empty or not a dict")
    if "pose_aa" in data and "root_trans_offset" in data:
        return data
    if len(data) != 1:
        raise ValueError("motion PKL outer dict is ambiguous")
    payload = next(iter(data.values()))
    if not isinstance(payload, dict):
        raise ValueError("motion payload is not a dict")
    return payload


def _init_worker(
    gear_root_s: str, mjcf_s: str, sole_offsets: tuple[tuple[float, float, float], ...]
) -> None:
    global _WORKER_FK, _WORKER_FOOT_IDS, _WORKER_SOLE_OFFSETS
    gear_root = Path(gear_root_s)
    if str(gear_root) not in sys.path:
        sys.path.insert(0, str(gear_root))
    from gear_sonic.utils.motion_lib.torch_humanoid_batch import Humanoid_Batch

    torch.set_num_threads(1)
    mjcf = Path(mjcf_s)
    cfg = OmegaConf.create(
        {
            "asset": {"assetRoot": str(mjcf.parent) + "/", "assetFileName": mjcf.name},
            "extend_config": [],
        }
    )
    _WORKER_FK = Humanoid_Batch(cfg, device=torch.device("cpu"))
    _WORKER_FOOT_IDS = (
        _WORKER_FK.body_names.index("left_ankle_roll_link"),
        _WORKER_FK.body_names.index("right_ankle_roll_link"),
    )
    _WORKER_SOLE_OFFSETS = torch.tensor(sole_offsets, dtype=torch.float32)


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _process_one(item: tuple[str, str, str, dict, bool]) -> dict:
    catalog_key, source_path_s, output_path_s, config_values, resume = item
    source_path = Path(source_path_s)
    output_path = Path(output_path_s)
    config = ContactExtractionConfig(**config_values)
    try:
        if output_path.is_file() and resume:
            with np.load(output_path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            validate_contact_event_arrays(arrays)
            return _record_for_arrays(
                catalog_key, source_path, output_path, arrays, status="existing"
            )
        payload = _extract_payload(joblib.load(source_path))
        pose = np.asarray(payload["pose_aa"], dtype=np.float32)
        trans = np.asarray(payload["root_trans_offset"], dtype=np.float32)
        source_fps = float(payload.get("fps", 30.0))
        if pose.ndim != 3 or pose.shape[1:] != (30, 3):
            raise ValueError(f"pose_aa must be (T,30,3), got {pose.shape}")
        if trans.shape != (pose.shape[0], 3):
            raise ValueError(f"root_trans_offset shape mismatch: {trans.shape}")
        if source_fps <= 0.0:
            raise ValueError(f"invalid source fps {source_fps}")
        if _WORKER_FK is None or _WORKER_FOOT_IDS is None or _WORKER_SOLE_OFFSETS is None:
            raise RuntimeError("FK worker was not initialized")
        with torch.no_grad():
            fk = _WORKER_FK.fk_batch(
                torch.from_numpy(pose)[None],
                torch.from_numpy(trans)[None],
                return_full=False,
                fps=source_fps,
                target_fps=config.target_fps,
                interpolate_data=True,
                use_parallel_fk=False,
            )
            foot_ids = torch.as_tensor(_WORKER_FOOT_IDS, dtype=torch.long)
            ankle_position = fk.global_translation[0, :, foot_ids]
            ankle_rotation = fk.global_rotation_mat[0, :, foot_ids]
            contact_points = ankle_position[:, :, None, :] + torch.einsum(
                "tfij,kj->tfki", ankle_rotation, _WORKER_SOLE_OFFSETS
            )
            sole_points_w = contact_points[:, :, 0].cpu().numpy()
            contact_points_w = contact_points.cpu().numpy()
            sole_rotation_w = ankle_rotation.cpu().numpy()
        arrays = extract_contact_events(
            sole_points_w, sole_rotation_w, config, contact_points_w=contact_points_w
        )
        validate_contact_event_arrays(arrays)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_savez(output_path, arrays)
        record = _record_for_arrays(
            catalog_key, source_path, output_path, arrays, status="generated"
        )
        record["source_fps"] = source_fps
        record["source_frames"] = int(pose.shape[0])
        return record
    except Exception as exc:
        return {
            "catalog_key": catalog_key,
            "source_path": str(source_path),
            "sidecar_path": str(output_path),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _record_for_arrays(
    catalog_key: str,
    source_path: Path,
    output_path: Path,
    arrays: dict[str, np.ndarray],
    *,
    status: str,
) -> dict:
    stat = source_path.stat()
    contact = arrays["contact_mask"].astype(np.float32)
    event_foot = arrays["flight_event_foot"]
    confidence = arrays["flight_event_confidence"]
    ambiguous = arrays["flight_event_internal_contact_candidates"]
    duration = arrays["flight_event_duration_s"]
    return {
        "catalog_key": catalog_key,
        "source_path": str(source_path),
        "sidecar_path": str(output_path),
        "status": status,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "target_fps": float(arrays["fps"]),
        "target_frames": int(arrays["num_frames"]),
        "left_contact_fraction": float(contact[:, 0].mean()),
        "right_contact_fraction": float(contact[:, 1].mean()),
        "double_flight_fraction": float(np.mean(contact.sum(axis=1) == 0)),
        "left_flight_events": int(np.sum(event_foot == 0)),
        "right_flight_events": int(np.sum(event_foot == 1)),
        "mean_event_confidence": float(confidence.mean()) if len(confidence) else 0.0,
        "ambiguous_flight_events": int(np.sum(ambiguous > 0)),
        "low_confidence_flight_events": int(np.sum(confidence < 0.5)),
        "mean_flight_duration_s": float(duration.mean()) if len(duration) else 0.0,
        "max_flight_duration_s": float(duration.max()) if len(duration) else 0.0,
    }


def _load_family_manifest(catalog: Path) -> dict[str, str]:
    path = catalog / "motion_family_manifest.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(key): str(record.get("family", "unknown"))
        for key, record in payload.get("records", {}).items()
    }


def _select_files(
    files: list[Path],
    *,
    catalog: Path,
    keys_file: Path | None,
    sample_per_family: int | None,
    limit: int | None,
    seed: int,
) -> tuple[list[Path], dict[str, str]]:
    by_key = {path.stem: path for path in files}
    families = _load_family_manifest(catalog)
    if keys_file is not None:
        keys = [line.strip() for line in keys_file.read_text(encoding="utf-8").splitlines()]
        missing = sorted(set(keys) - by_key.keys())
        if missing:
            raise KeyError(f"keys file contains {len(missing)} unknown motions: {missing[:10]}")
        selected = [by_key[key] for key in keys if key]
    elif sample_per_family is not None:
        grouped: dict[str, list[Path]] = defaultdict(list)
        for path in files:
            grouped[families.get(path.stem, "unknown")].append(path)
        rng = random.Random(seed)
        selected = []
        for family in sorted(grouped):
            candidates = grouped[family]
            rng.shuffle(candidates)
            selected.extend(candidates[:sample_per_family])
        selected.sort()
    else:
        selected = files
    if limit is not None:
        selected = selected[:limit]
    return (selected, families)


def _write_qa_plot(record: dict, family: str, plot_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/oppo_grail_matplotlib")
    import matplotlib.pyplot as plt

    with np.load(record["sidecar_path"], allow_pickle=False) as archive:
        points = archive["sole_points_w"]
        speed = archive["linear_speed"]
        acceleration = archive["linear_acceleration"]
        contact = archive["contact_mask"].astype(bool)
        fps = float(archive["fps"])
        liftoff = archive["flight_event_liftoff_frame"]
        touchdown = archive["flight_event_touchdown_frame"]
        event_foot = archive["flight_event_foot"]
    time = np.arange(len(points)) / fps
    figure, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    colors = ("tab:blue", "tab:orange")
    for foot, name in enumerate(("left", "right")):
        axes[0].plot(time, speed[:, foot], color=colors[foot], label=f"{name} speed")
        axes[1].plot(time, acceleration[:, foot], color=colors[foot], label=f"{name} accel")
        axes[2].plot(time, points[:, foot, 2], color=colors[foot], label=f"{name} sole z")
        ymin, ymax = axes[2].get_ylim()
        axes[2].fill_between(
            time, ymin, ymax, where=contact[:, foot], color=colors[foot], alpha=0.12
        )
        for frame in liftoff[event_foot == foot]:
            axes[2].axvline(frame / fps, color=colors[foot], alpha=0.25, linestyle="--")
        for frame in touchdown[event_foot == foot]:
            axes[2].axvline(frame / fps, color=colors[foot], alpha=0.35, linestyle=":")
    axes[0].set_ylabel("speed m/s")
    axes[1].set_ylabel("accel m/s²")
    axes[2].set_ylabel("sole z m")
    axes[2].set_xlabel("time s")
    axes[0].legend(ncol=2)
    axes[2].legend(ncol=2)
    figure.suptitle(f"{family}: {record['catalog_key']}", fontsize=9)
    figure.tight_layout()
    plot_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_dir / f"{record['catalog_key']}.png", dpi=120)
    plt.close(figure)


def _parse_contacts_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--gear-root", type=Path, default=DEFAULT_GEAR_ROOT)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keys-file", type=Path)
    parser.add_argument("--sample-per-family", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-dir", type=Path)
    parser.add_argument("--plot-limit", type=int, default=0)
    parser.add_argument("--target-fps", type=float, default=50.0)
    parser.add_argument("--smoothing-window-s", type=float, default=0.1)
    parser.add_argument("--stationarity-window-s", type=float, default=0.1)
    parser.add_argument("--velocity-on", type=float, default=0.12)
    parser.add_argument("--acceleration-on", type=float, default=3.0)
    parser.add_argument("--stationary-radius", type=float, default=0.025)
    parser.add_argument("--velocity-off", type=float, default=0.22)
    parser.add_argument("--contact-on-s", type=float, default=0.06)
    parser.add_argument("--contact-off-s", type=float, default=0.06)
    parser.add_argument("--min-contact-s", type=float, default=0.06)
    parser.add_argument("--min-flight-s", type=float, default=0.08)
    parser.add_argument("--contact-point-window-s", type=float, default=0.1)
    return parser.parse_args(argv)


def contacts_main(argv=None) -> None:
    args = _parse_contacts_args(argv)
    catalog = args.catalog.expanduser().resolve()
    if not catalog.is_dir():
        raise FileNotFoundError(catalog)
    gear_root = args.gear_root.expanduser().resolve()
    mjcf = args.mjcf.expanduser().resolve()
    if not gear_root.is_dir() or not mjcf.is_file():
        raise FileNotFoundError(f"GEAR/MJCF missing: {gear_root}, {mjcf}")
    output = (args.output or catalog / "reference_contact_events_v1").expanduser().resolve()
    manifest = (
        (args.manifest or catalog / "reference_contact_events_manifest_v1.json")
        .expanduser()
        .resolve()
    )
    if output.exists() and (not args.resume):
        raise FileExistsError(f"output exists; pass --resume to validate/continue: {output}")
    if manifest.exists() and (not args.resume):
        raise FileExistsError(f"manifest exists; pass --resume: {manifest}")
    config = ContactExtractionConfig(
        target_fps=args.target_fps,
        smoothing_window_s=args.smoothing_window_s,
        stationarity_window_s=args.stationarity_window_s,
        velocity_on_mps=args.velocity_on,
        acceleration_on_mps2=args.acceleration_on,
        stationary_radius_m=args.stationary_radius,
        velocity_off_mps=args.velocity_off,
        contact_on_s=args.contact_on_s,
        contact_off_s=args.contact_off_s,
        min_contact_s=args.min_contact_s,
        min_flight_s=args.min_flight_s,
        contact_point_window_s=args.contact_point_window_s,
    )
    config.validate()
    sole_offsets = (
        (0.035, 0.0, -0.035),
        (-0.045, 0.0, -0.035),
        (0.115, 0.03, -0.035),
        (0.115, -0.03, -0.035),
    )
    all_files = sorted(catalog.rglob("*.pkl"))
    selected, families = _select_files(
        all_files,
        catalog=catalog,
        keys_file=args.keys_file.expanduser().resolve() if args.keys_file else None,
        sample_per_family=args.sample_per_family,
        limit=args.limit,
        seed=args.seed,
    )
    if not selected:
        raise RuntimeError(f"no motion PKLs selected below {catalog}")
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"[reference-contact] selected={len(selected)}/{len(all_files)} workers={args.workers} target_fps={config.target_fps} output={output}",
        flush=True,
    )
    work = [
        (
            path.stem,
            str(path.resolve()),
            str(output / f"{path.stem}.npz"),
            asdict(config),
            bool(args.resume),
        )
        for path in selected
    ]
    records: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(gear_root), str(mjcf), sole_offsets),
    ) as executor:
        for index, record in enumerate(executor.map(_process_one, work, chunksize=4), 1):
            records.append(record)
            if index % 100 == 0 or index == len(work):
                errors = sum((item["status"] == "error" for item in records))
                print(f"[reference-contact] {index}/{len(work)} errors={errors}", flush=True)
    errors = [record for record in records if record["status"] == "error"]
    if errors:
        failure_manifest = manifest.with_suffix(".errors.json")
        failure_manifest.write_text(
            json.dumps(errors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        examples = "\n".join(
            (f"  {record['catalog_key']}: {record['error']}" for record in errors[:20])
        )
        raise RuntimeError(
            f"{len(errors)}/{len(records)} motions failed; details={failure_manifest}\n{examples}"
        )
    family_counts = Counter((families.get(record["catalog_key"], "unknown") for record in records))
    status_counts = Counter((record["status"] for record in records))
    numeric_keys = (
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
    aggregate = {key: float(np.mean([record[key] for record in records])) for key in numeric_keys}
    records_by_family: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        records_by_family[families.get(record["catalog_key"], "unknown")].append(record)
    by_family = {
        family: {
            "count": len(items),
            **{key: float(np.mean([record[key] for record in items])) for key in numeric_keys},
        }
        for family, items in sorted(records_by_family.items())
    }
    outliers = {
        "no_complete_flight_event": [
            record["catalog_key"]
            for record in records
            if record["left_flight_events"] + record["right_flight_events"] == 0
        ],
        "high_double_flight_fraction": [
            record["catalog_key"] for record in records if record["double_flight_fraction"] > 0.2
        ],
        "low_mean_event_confidence": [
            record["catalog_key"]
            for record in records
            if record["left_flight_events"] + record["right_flight_events"] > 0
            and record["mean_event_confidence"] < 0.35
        ],
        "long_flight_event": [
            record["catalog_key"] for record in records if record["max_flight_duration_s"] > 1.5
        ],
        "ambiguous_merged_flight": [
            record["catalog_key"] for record in records if record["ambiguous_flight_events"] > 0
        ],
    }
    payload = {
        "format_version": 1,
        "schema": "per-motion compressed NPZ; numeric arrays only; allow_pickle=False",
        "detector": "world-velocity + world-acceleration + local stationarity core; velocity hysteresis; temporal cleanup",
        "catalog_root": str(catalog),
        "output_root": str(output),
        "mjcf": str(mjcf),
        "foot_links": ["left_ankle_roll_link", "right_ankle_roll_link"],
        "sole_contact_points_local": {
            "sole_center": list(sole_offsets[0]),
            "heel": list(sole_offsets[1]),
            "forefoot_left": list(sole_offsets[2]),
            "forefoot_right": list(sole_offsets[3]),
        },
        "config": asdict(config),
        "selection": {
            "total_catalog": len(all_files),
            "selected": len(selected),
            "sample_per_family": args.sample_per_family,
            "limit": args.limit,
            "seed": args.seed,
        },
        "status_counts": dict(status_counts),
        "family_counts": dict(family_counts),
        "aggregate": aggregate,
        "by_family": by_family,
        "qa_review_queues": outliers,
        "runtime_contract": {
            "frame_domain": "MotionLib target_fps=50 after the same Humanoid_Batch interpolation",
            "swing_curve": "sole_points_w[liftoff_frame:touchdown_frame+1, foot]",
            "augmentation_warning": "freeze-frame or temporal motion augmentation must transform sidecars identically or be disabled",
        },
        "records": {record["catalog_key"]: record for record in records},
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.plot_limit > 0:
        plot_dir = args.plot_dir.expanduser().resolve() if args.plot_dir else output / "qa_plots"
        plot_records: list[dict] = []
        family_queues = {family: list(items) for family, items in sorted(records_by_family.items())}
        while len(plot_records) < min(args.plot_limit, len(records)):
            progressed = False
            for items in family_queues.values():
                if items and len(plot_records) < args.plot_limit:
                    plot_records.append(items.pop(0))
                    progressed = True
            if not progressed:
                break
        for record in plot_records:
            _write_qa_plot(record, families.get(record["catalog_key"], "unknown"), plot_dir)
        print(f"[reference-contact] QA plots={min(args.plot_limit, len(records))} at {plot_dir}")
    console_payload = {key: value for key, value in payload.items() if key != "records"}
    console_payload["qa_review_queues"] = {key: len(values) for key, values in outliers.items()}
    print(json.dumps(console_payload, indent=2))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Prepare source catalogs, family labels, contact sidecars and terrain subsets.",
        add_help=False,
    )
    parser.add_argument("command", choices=("families", "subset", "split", "contacts"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {
        "families": families_main,
        "subset": subset_main,
        "split": split_main,
        "contacts": contacts_main,
    }
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
