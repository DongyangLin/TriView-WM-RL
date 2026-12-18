"""Audit motion/sole alignment and reference-contact confidence."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import json
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib
import mujoco
import numpy as np
import torch
import render_motions as render
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from prepare_motion_library import classify_motion

DEFAULT_LIBRARY = Path(
    "~/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3"
)
DEFAULT_OUTPUT = render.REPO_ROOT / "artifacts/v3_pose_alignment_audit"
_WORKER_FK = None
_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_DATA: mujoco.MjData | None = None
_WORKER_BODY_IDS: tuple[int, int] | None = None


def _init_worker(gear_root_s: str, mjcf_s: str) -> None:
    global _WORKER_FK, _WORKER_MODEL, _WORKER_DATA, _WORKER_BODY_IDS
    torch.set_num_threads(1)
    mjcf = Path(mjcf_s)
    _WORKER_FK = render._make_fk(Path(gear_root_s), mjcf)
    _WORKER_MODEL = mujoco.MjModel.from_xml_path(str(mjcf))
    _WORKER_DATA = mujoco.MjData(_WORKER_MODEL)
    _WORKER_BODY_IDS = (
        mujoco.mj_name2id(_WORKER_MODEL, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"),
        mujoco.mj_name2id(_WORKER_MODEL, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"),
    )


def _motion_qpos_at_frames(
    payload: dict, fk, target_fps: float, target_frames: np.ndarray
) -> np.ndarray:
    """Reproduce ``fk_batch`` interpolation without FK for selected frames."""
    from gear_sonic.isaac_utils.rotations import axis_angle_to_quaternion, wxyz_to_xyzw
    from gear_sonic.trl.utils.torch_transform import quaternion_to_angle_axis

    pose = torch.from_numpy(np.asarray(payload["pose_aa"], dtype=np.float32))
    trans = torch.from_numpy(np.asarray(payload["root_trans_offset"], dtype=np.float32))
    source_fps = float(payload.get("fps", 30.0))
    pose = pose[:, : len(fk._parents)]
    source_quat = axis_angle_to_quaternion(pose)
    selected = torch.as_tensor(target_frames, dtype=torch.long)
    if source_fps == target_fps:
        pose_quat = source_quat[selected]
        selected_trans = trans[selected]
    else:
        duration = (len(pose) - 1) / source_fps
        times = torch.arange(0, duration, 1 / target_fps, dtype=torch.float32)[selected]
        phase_frames = times / duration * (len(pose) - 1)
        index_0 = phase_frames.floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(len(pose) - 1))
        blend = phase_frames - index_0
        pose_quat = fk._slerp(source_quat[index_0], source_quat[index_1], blend)
        selected_trans = fk._lerp(trans[index_0], trans[index_1], blend.unsqueeze(1))
    interpolated_pose = quaternion_to_angle_axis(pose_quat)
    root_xyzw = wxyz_to_xyzw(pose_quat[:, 0])
    if not len(fk.actuated_joints_idx) == len(fk.body_names):
        dof = interpolated_pose.sum(dim=-1)[:, fk.actuated_joints_idx]
    else:
        dof = interpolated_pose.sum(dim=-1)[:, 1:]
    qpos = np.empty((len(selected), 7 + dof.shape[1]), dtype=np.float64)
    qpos[:, :3] = selected_trans.cpu().numpy()
    qpos[:, 3:7] = root_xyzw[:, [3, 0, 1, 2]].cpu().numpy()
    qpos[:, 7:] = dof.cpu().numpy()
    return qpos


def _audit_one(task: tuple[dict, float, int, bool]) -> dict:
    metadata, threshold_m, frame_stride, all_frames = task
    try:
        if (
            _WORKER_FK is None
            or _WORKER_MODEL is None
            or _WORKER_DATA is None
            or (_WORKER_BODY_IDS is None)
        ):
            raise RuntimeError("alignment worker was not initialized")
        payload = render._extract_payload(joblib.load(metadata["source_path"]))
        with np.load(metadata["sidecar_path"], allow_pickle=False) as archive:
            sole_points = np.asarray(archive["sole_points_w"], dtype=np.float64)
            target_fps = float(archive["fps"])
        endpoint_indices = np.asarray(
            sorted({0, len(sole_points) // 2, len(sole_points) - 1}), dtype=np.int64
        )
        if all_frames:
            full_qpos = render._motion_qpos(payload, _WORKER_FK, target_fps)
            if sole_points.shape != (len(full_qpos), 2, 3):
                raise ValueError(
                    f"frame/sole shape mismatch: qpos={len(full_qpos)}, sole={sole_points.shape}"
                )
            sampled_frames = np.arange(0, len(full_qpos), frame_stride, dtype=np.int64)
            if sampled_frames[-1] != len(full_qpos) - 1:
                sampled_frames = np.append(sampled_frames, len(full_qpos) - 1)
            sampled_frames = np.unique(np.concatenate((sampled_frames, endpoint_indices)))
            sampled_qpos = full_qpos[sampled_frames]
        else:
            sampled_frames = endpoint_indices
            sampled_qpos = _motion_qpos_at_frames(payload, _WORKER_FK, target_fps, sampled_frames)
        sole_offset = np.array([0.035, 0.0, -0.035], dtype=np.float64)
        errors = np.empty((len(sampled_frames), 2), dtype=np.float64)
        for sample_index, frame in enumerate(sampled_frames):
            _WORKER_DATA.qpos[:] = sampled_qpos[sample_index]
            mujoco.mj_forward(_WORKER_MODEL, _WORKER_DATA)
            for foot, body_id in enumerate(_WORKER_BODY_IDS):
                predicted = (
                    _WORKER_DATA.xpos[body_id]
                    + _WORKER_DATA.xmat[body_id].reshape(3, 3) @ sole_offset
                )
                errors[sample_index, foot] = np.linalg.norm(predicted - sole_points[frame, foot])
        endpoint_errors = []
        for frame in endpoint_indices:
            sample_index_for_frame = int(np.searchsorted(sampled_frames, frame))
            endpoint_errors.extend(errors[sample_index_for_frame].tolist())
        flat_index = int(np.argmax(errors))
        sample_index, foot = np.unravel_index(flat_index, errors.shape)
        maximum = float(errors[sample_index, foot])
        endpoint_maximum = float(max(endpoint_errors))
        return {
            **metadata,
            "status": "ok",
            "would_reject": endpoint_maximum > threshold_m,
            "threshold_m": threshold_m,
            "frames": int(len(sole_points)),
            "audited_frames": int(len(sampled_frames)),
            "audit_scope": "all_frames" if all_frames else "endpoint_triplet",
            "frame_stride": frame_stride,
            "max_error_m": maximum,
            "max_error_frame": int(sampled_frames[sample_index]),
            "max_error_foot": "left" if int(foot) == 0 else "right",
            "p95_error_m": float(np.quantile(errors, 0.95)),
            "mean_error_m": float(errors.mean()),
            "endpoint_max_error_m": endpoint_maximum,
        }
    except Exception as exc:
        return {
            **metadata,
            "status": "error",
            "would_reject": True,
            "threshold_m": threshold_m,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _load_tasks(library: Path, splits: tuple[str, ...]) -> list[dict]:
    tasks = []
    for split in splits:
        path = library / split / "reference_contact_events_manifest_v1.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key, record in sorted(payload["records"].items()):
            source_path = Path(record["source_path"])
            family, labels, source = classify_motion(source_path)
            tasks.append(
                {
                    "split": split,
                    "catalog_key": key,
                    "family": family,
                    "family_labels": labels,
                    "source": source,
                    "source_path": str(source_path),
                    "sidecar_path": record["sidecar_path"],
                }
            )
    return tasks


def _group_summary(records: list[dict], field: str) -> dict[str, dict]:
    totals = Counter((str(record[field]) for record in records))
    rejected = Counter((str(record[field]) for record in records if record["would_reject"]))
    errors = Counter((str(record[field]) for record in records if record["status"] == "error"))
    return {
        key: {
            "total": totals[key],
            "would_reject": rejected[key],
            "would_keep": totals[key] - rejected[key],
            "reject_rate": rejected[key] / totals[key],
            "processing_errors": errors[key],
        }
        for key in sorted(totals)
    }


def _write_summary(
    output: Path,
    library: Path,
    records: list[dict],
    threshold_m: float,
    frame_stride: int,
    all_frames: bool,
) -> dict:
    rejected = [record for record in records if record["would_reject"]]
    valid_errors = [float(record["max_error_m"]) for record in records if record["status"] == "ok"]
    reject_bands = Counter()
    for record in rejected:
        if record["status"] != "ok":
            reject_bands["processing_error"] += 1
            continue
        error_mm = float(record["endpoint_max_error_m"]) * 1000.0
        if error_mm <= 5.0:
            reject_bands["gt_2_to_5_mm"] += 1
        elif error_mm <= 10.0:
            reject_bands["gt_5_to_10_mm"] += 1
        elif error_mm <= 50.0:
            reject_bands["gt_10_to_50_mm"] += 1
        else:
            reject_bands["gt_50_mm"] += 1
    summary = {
        "format_version": 1,
        "policy": "reject if either sole-center error exceeds threshold at the first, middle, or last frame",
        "library": str(library),
        "threshold_m": threshold_m,
        "frame_stride": frame_stride,
        "audit_scope": "all_frames_diagnostic" if all_frames else "endpoint_triplet",
        "total": len(records),
        "would_keep": len(records) - len(rejected),
        "would_reject": len(rejected),
        "reject_rate": len(rejected) / len(records),
        "processing_errors": sum((record["status"] == "error" for record in records)),
        "max_observed_error_m": max(valid_errors) if valid_errors else None,
        "reject_error_bands": dict(reject_bands),
        "by_family": _group_summary(records, "family"),
        "by_split": _group_summary(records, "split"),
        "by_source": _group_summary(records, "source"),
    }
    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output / "summary.json")
    rejected_temporary = output / "would_reject.jsonl.tmp"
    with rejected_temporary.open("w", encoding="utf-8") as stream:
        for record in rejected:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    rejected_temporary.replace(output / "would_reject.jsonl")
    lines = [
        "# v3 pose-alignment audit",
        "",
        f"Criterion: reject when either sole center exceeds {threshold_m * 1000:g} mm at the first, middle, or last frame.",
        "",
        f"Total: {len(records):,}; would reject: {len(rejected):,} ({len(rejected) / len(records):.2%}); processing errors: {summary['processing_errors']}.",
        "",
        "## By family",
        "",
        "| family | total | would reject | reject rate |",
        "|---|---:|---:|---:|",
    ]
    for family, item in summary["by_family"].items():
        lines.append(
            f"| {family} | {item['total']:,} | {item['would_reject']:,} | {item['reject_rate']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## By split",
            "",
            "| split | total | would reject | reject rate |",
            "|---|---:|---:|---:|",
        ]
    )
    for split, item in summary["by_split"].items():
        lines.append(
            f"| {split} | {item['total']:,} | {item['would_reject']:,} | {item['reject_rate']:.2%} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _parse_alignment_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=("train", "test"))
    parser.add_argument("--gear-root", type=Path, default=render.DEFAULT_GEAR_ROOT)
    parser.add_argument("--mjcf", type=Path, default=render.DEFAULT_MJCF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold-mm", type=float, default=2.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Also collect full-trajectory diagnostics; rejection still uses the endpoint triplet",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 8) // 2)))
    parser.add_argument("--limit", type=int, help="Smoke-test only")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def alignment_main(argv=None) -> None:
    args = _parse_alignment_args(argv)
    if args.threshold_mm <= 0.0 or args.frame_stride < 1 or args.workers < 1:
        raise ValueError("threshold, frame stride, and worker count must be positive")
    library = args.library.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    final_path = output / "pose_alignment_audit.jsonl"
    partial_path = output / "pose_alignment_audit.partial.jsonl"
    if final_path.exists() and (not args.resume):
        raise FileExistsError(f"completed audit exists: {final_path}")
    tasks = _load_tasks(library, tuple(args.splits))
    if args.limit is not None:
        tasks = tasks[: args.limit]
    completed: dict[tuple[str, str], dict] = {}
    resume_path = partial_path if partial_path.exists() else final_path
    if args.resume and resume_path.exists():
        for line in resume_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            completed[record["split"], record["catalog_key"]] = record
    remaining = [task for task in tasks if (task["split"], task["catalog_key"]) not in completed]
    print(
        f"[alignment-audit] total={len(tasks)} existing={len(completed)} remaining={len(remaining)} threshold={args.threshold_mm:g}mm frame_stride={args.frame_stride}",
        flush=True,
    )
    mode = "a" if completed else "w"
    threshold_m = args.threshold_mm / 1000.0
    with partial_path.open(mode, encoding="utf-8") as stream:
        work = ((task, threshold_m, args.frame_stride, args.all_frames) for task in remaining)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(
                str(args.gear_root.expanduser().resolve()),
                str(args.mjcf.expanduser().resolve()),
            ),
        ) as executor:
            for index, record in enumerate(
                executor.map(_audit_one, work, chunksize=1), len(completed) + 1
            ):
                completed[record["split"], record["catalog_key"]] = record
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if index % 100 == 0 or index == len(tasks):
                    stream.flush()
                    rejected = sum((x["would_reject"] for x in completed.values()))
                    print(
                        f"[alignment-audit] {index}/{len(tasks)} would_reject={rejected}",
                        flush=True,
                    )
    ordered = [completed[task["split"], task["catalog_key"]] for task in tasks]
    with partial_path.open("w", encoding="utf-8") as stream:
        for record in ordered:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial_path.replace(final_path)
    summary = _write_summary(
        output, library, ordered, threshold_m, args.frame_stride, args.all_frames
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


contacts_DEFAULT_LIBRARY = Path(
    "~/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3"
)
contacts_DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2] / "artifacts/v3_contact_confidence_audit"
)
DEFAULT_ALIGNMENT_AUDIT = (
    Path(__file__).resolve().parents[2]
    / "artifacts/v3_pose_alignment_audit/pose_alignment_audit.jsonl"
)
QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def _load_alignment_groups(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None or not path.is_file():
        return {}
    groups = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        groups[record["split"], record["catalog_key"]] = (
            "alignment_reject" if record["would_reject"] else "alignment_keep"
        )
    return groups


def contacts__load_tasks(
    library: Path, splits: tuple[str, ...], alignment_groups: dict[tuple[str, str], str]
) -> list[dict]:
    tasks = []
    for split in splits:
        manifest_path = library / split / "reference_contact_events_manifest_v1.json"
        records = json.loads(manifest_path.read_text(encoding="utf-8"))["records"]
        for key, record in sorted(records.items()):
            source_path = Path(record["source_path"])
            family, _, source = classify_motion(source_path)
            tasks.append(
                {
                    "split": split,
                    "catalog_key": key,
                    "family": family,
                    "source": source,
                    "sidecar_path": record["sidecar_path"],
                    "manifest_mean_event_confidence": float(record["mean_event_confidence"]),
                    "alignment_group": alignment_groups.get((split, key), "alignment_unknown"),
                }
            )
    return tasks


def _read_one(metadata: dict) -> dict:
    try:
        with np.load(metadata["sidecar_path"], allow_pickle=False) as archive:
            confidence = np.asarray(archive["flight_event_confidence"], dtype=np.float32)
            boundary = np.asarray(archive["flight_event_boundary_confidence"], dtype=np.float32)
            foot = np.asarray(archive["flight_event_foot"], dtype=np.int8)
            candidates = np.asarray(
                archive["flight_event_internal_contact_candidates"], dtype=np.int16
            )
            interval_confidence = np.asarray(
                archive["contact_interval_confidence"], dtype=np.float32
            )
        if not confidence.shape == boundary.shape == foot.shape == candidates.shape:
            raise ValueError("flight-event array shape mismatch")
        if np.any((confidence < 0.0) | (confidence > 1.0)):
            raise ValueError("flight-event confidence outside [0,1]")
        if np.any((boundary < 0.0) | (boundary > 1.0)):
            raise ValueError("boundary confidence outside [0,1]")
        if np.any((foot < 0) | (foot > 1)):
            raise ValueError("invalid flight-event foot")
        mean_confidence = float(confidence.mean()) if len(confidence) else 0.0
        return {
            **metadata,
            "status": "ok",
            "flight_events": int(len(confidence)),
            "left_events": int(np.sum(foot == 0)),
            "right_events": int(np.sum(foot == 1)),
            "ambiguous_events": int(np.sum(candidates > 0)),
            "mean_event_confidence": mean_confidence,
            "median_event_confidence": float(np.median(confidence)) if len(confidence) else None,
            "min_event_confidence": float(confidence.min()) if len(confidence) else None,
            "fraction_ge_0_8": float(np.mean(confidence >= 0.8)) if len(confidence) else None,
            "manifest_mean_abs_error": abs(
                mean_confidence - metadata["manifest_mean_event_confidence"]
            ),
            "_confidence": confidence,
            "_boundary": boundary,
            "_foot": foot,
            "_ambiguous": candidates > 0,
            "_interval_confidence": interval_confidence,
        }
    except Exception as exc:
        return {**metadata, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _quantile_dict(values: np.ndarray) -> dict[str, float | None]:
    if not len(values):
        return {f"p{int(q * 100):02d}": None for q in QUANTILES}
    quantiles = np.quantile(values, QUANTILES)
    return {
        f"p{int(q * 100):02d}": float(value) for q, value in zip(QUANTILES, quantiles, strict=True)
    }


def _event_summary(records: list[dict]) -> dict:
    confidence = np.concatenate([record["_confidence"] for record in records])
    boundary = np.concatenate([record["_boundary"] for record in records])
    ambiguous = np.concatenate([record["_ambiguous"] for record in records])
    intervals = np.concatenate([record["_interval_confidence"] for record in records])
    count = len(confidence)
    motion_means = np.asarray(
        [record["mean_event_confidence"] for record in records], dtype=np.float64
    )
    nonempty_motion_means = np.asarray(
        [record["mean_event_confidence"] for record in records if record["flight_events"] > 0],
        dtype=np.float64,
    )
    nonempty_records = [record for record in records if record["flight_events"] > 0]
    return {
        "motions": len(records),
        "motions_with_flight_events": len(nonempty_records),
        "motions_without_flight_events": sum((record["flight_events"] == 0 for record in records)),
        "motions_with_ambiguous_events": sum(
            (record["ambiguous_events"] > 0 for record in records)
        ),
        "motions_with_any_event_lt_0_5": sum(
            (
                record["min_event_confidence"] is not None and record["min_event_confidence"] < 0.5
                for record in records
            )
        ),
        "motions_with_any_event_lt_0_8": sum(
            (
                record["fraction_ge_0_8"] is not None and record["fraction_ge_0_8"] < 1.0
                for record in records
            )
        ),
        "motions_all_events_ge_0_8": sum((record["fraction_ge_0_8"] == 1.0 for record in records)),
        "motion_mean_confidence_bands_nonempty": {
            "lt_0_5": int(np.sum(nonempty_motion_means < 0.5)),
            "ge_0_5_lt_0_8": int(
                np.sum((nonempty_motion_means >= 0.5) & (nonempty_motion_means < 0.8))
            ),
            "ge_0_8": int(np.sum(nonempty_motion_means >= 0.8)),
        },
        "flight_events": count,
        "left_events": sum((record["left_events"] for record in records)),
        "right_events": sum((record["right_events"] for record in records)),
        "event_confidence_mean": float(confidence.mean()) if count else None,
        "event_confidence_std": float(confidence.std()) if count else None,
        "event_confidence_quantiles": _quantile_dict(confidence),
        "event_confidence_bands": {
            "lt_0_5": int(np.sum(confidence < 0.5)),
            "ge_0_5_lt_0_8": int(np.sum((confidence >= 0.5) & (confidence < 0.8))),
            "ge_0_8": int(np.sum(confidence >= 0.8)),
        },
        "event_fraction_ge_0_8": float(np.mean(confidence >= 0.8)) if count else None,
        "ambiguous_events": int(ambiguous.sum()),
        "ambiguous_event_fraction": float(ambiguous.mean()) if count else None,
        "boundary_confidence_mean": float(boundary.mean()) if len(boundary) else None,
        "ambiguity_penalty_mean": float((boundary - confidence).mean()) if count else None,
        "contact_intervals": len(intervals),
        "contact_interval_confidence_mean": float(intervals.mean()) if len(intervals) else None,
        "contact_interval_confidence_quantiles": _quantile_dict(intervals),
        "motion_mean_confidence_mean_all": float(motion_means.mean()),
        "motion_mean_confidence_quantiles_nonempty": _quantile_dict(nonempty_motion_means),
    }


def _group(records: list[dict], field: str) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[str(record[field])].append(record)
    return {key: _event_summary(items) for key, items in sorted(grouped.items())}


def _foot_summary(records: list[dict], foot_index: int) -> dict:
    confidence = np.concatenate(
        [record["_confidence"][record["_foot"] == foot_index] for record in records]
    )
    boundary = np.concatenate(
        [record["_boundary"][record["_foot"] == foot_index] for record in records]
    )
    ambiguous = np.concatenate(
        [record["_ambiguous"][record["_foot"] == foot_index] for record in records]
    )
    return {
        "flight_events": len(confidence),
        "event_confidence_mean": float(confidence.mean()),
        "event_confidence_std": float(confidence.std()),
        "event_confidence_quantiles": _quantile_dict(confidence),
        "event_confidence_bands": {
            "lt_0_5": int(np.sum(confidence < 0.5)),
            "ge_0_5_lt_0_8": int(np.sum((confidence >= 0.5) & (confidence < 0.8))),
            "ge_0_8": int(np.sum(confidence >= 0.8)),
        },
        "event_fraction_ge_0_8": float(np.mean(confidence >= 0.8)),
        "ambiguous_events": int(ambiguous.sum()),
        "ambiguous_event_fraction": float(ambiguous.mean()),
        "boundary_confidence_mean": float(boundary.mean()),
        "ambiguity_penalty_mean": float((boundary - confidence).mean()),
    }


def _write_markdown(path: Path, summary: dict) -> None:
    overall = summary["overall"]
    lines = [
        "# v3 reference contact-event confidence audit",
        "",
        f"Motions: {overall['motions']:,}; flight events: {overall['flight_events']:,}; processing errors: {summary['processing_errors']}.",
        "",
        f"Event confidence mean: {overall['event_confidence_mean']:.4f}; median: {overall['event_confidence_quantiles']['p50']:.4f}; events >=0.8: {overall['event_fraction_ge_0_8']:.2%}; ambiguous events: {overall['ambiguous_event_fraction']:.2%}.",
        "",
        f"Motions without flight events: {overall['motions_without_flight_events']:,}; motion mean q <0.8: {overall['motion_mean_confidence_bands_nonempty']['lt_0_5'] + overall['motion_mean_confidence_bands_nonempty']['ge_0_5_lt_0_8']:,}; motions containing any q <0.8 event: {overall['motions_with_any_event_lt_0_8']:,}; motions containing ambiguous events: {overall['motions_with_ambiguous_events']:,}.",
        "",
        "## By family",
        "",
        "| family | motions | events | mean q | median q | q >= 0.8 | ambiguous |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family, item in summary["by_family"].items():
        lines.append(
            f"| {family} | {item['motions']:,} | {item['flight_events']:,} | {item['event_confidence_mean']:.4f} | {item['event_confidence_quantiles']['p50']:.4f} | {item['event_fraction_ge_0_8']:.2%} | {item['ambiguous_event_fraction']:.2%} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_contacts_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=contacts_DEFAULT_LIBRARY)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=("train", "test"))
    parser.add_argument("--output", type=Path, default=contacts_DEFAULT_OUTPUT)
    parser.add_argument("--alignment-audit", type=Path, default=DEFAULT_ALIGNMENT_AUDIT)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--limit", type=int, help="Smoke-test only")
    return parser.parse_args(argv)


def contacts_main(argv=None) -> None:
    args = _parse_contacts_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    library = args.library.expanduser().resolve()
    output = args.output.expanduser().resolve()
    alignment_path = args.alignment_audit.expanduser().resolve() if args.alignment_audit else None
    alignment_groups = _load_alignment_groups(alignment_path)
    tasks = contacts__load_tasks(library, tuple(args.splits), alignment_groups)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    print(
        f"[confidence-audit] motions={len(tasks)} workers={args.workers} alignment_groups={len(alignment_groups)}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(_read_one, tasks, chunksize=32))
    errors = [record for record in results if record["status"] != "ok"]
    valid = [record for record in results if record["status"] == "ok"]
    if not valid:
        raise RuntimeError("no valid contact-event sidecars")
    manifest_error_max = max((record["manifest_mean_abs_error"] for record in valid))
    summary = {
        "format_version": 1,
        "library": str(library),
        "confidence_semantics": "flight_event_confidence = boundary confidence penalized by internal near-stationary contact candidates",
        "processing_errors": len(errors),
        "manifest_mean_confidence_max_abs_error": manifest_error_max,
        "overall": _event_summary(valid),
        "by_family": _group(valid, "family"),
        "by_split": _group(valid, "split"),
        "by_source": _group(valid, "source"),
        "by_foot": {"left": _foot_summary(valid, 0), "right": _foot_summary(valid, 1)},
        "by_alignment_group": _group(valid, "alignment_group"),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_markdown(output / "summary.md", summary)
    with (output / "motion_confidence_audit.jsonl").open("w", encoding="utf-8") as stream:
        for record in results:
            public = {key: value for key, value in record.items() if not key.startswith("_")}
            stream.write(json.dumps(public, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Audit motion/sole alignment and reference-contact confidence.", add_help=False
    )
    parser.add_argument("command", choices=("alignment", "contacts"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {"alignment": alignment_main, "contacts": contacts_main}
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
