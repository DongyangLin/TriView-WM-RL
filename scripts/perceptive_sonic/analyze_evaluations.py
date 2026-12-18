#!/usr/bin/env python3
"""Compare paired evaluation results or export TensorBoard curves."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import math
import re

IDENTITY = (
    "episode_id",
    "split",
    "motion_key",
    "motion_start_step",
    "terrain_name",
    "terrain_level",
    "terrain_variant",
    "spawn_offset_xy",
    "seed",
    "scheduled_episode_steps",
)


def _yes(value: str) -> bool:
    return value.lower() in {"true", "1"}


def audit(teacher: Path, mlp: Path, *, bootstrap_samples: int = 4000) -> dict:
    counts = defaultdict(int)
    terrain = defaultdict(lambda: defaultdict(int))
    motion = defaultdict(lambda: [0, 0])
    common_position = {"teacher_f": [0.0, 0], "flatten_mlp": [0.0, 0]}
    with teacher.open(newline="") as ft, mlp.open(newline="") as fm:
        for pair in itertools.zip_longest(csv.DictReader(ft), csv.DictReader(fm)):
            if pair[0] is None or pair[1] is None:
                raise ValueError("Teacher F and Flatten-MLP episode counts differ")
            f, m = pair
            if tuple((f.get(k) for k in IDENTITY)) != tuple((m.get(k) for k in IDENTITY)):
                raise ValueError(
                    f"Episode identity mismatch: {f.get('episode_id')} / {m.get('episode_id')}"
                )
            if (
                f["policy_action"] != "deterministic_mean"
                or m["policy_action"] != "deterministic_mean"
            ):
                raise ValueError(f"Non-deterministic action in {f['episode_id']}")
            fs, ms = (_yes(f["success"]), _yes(m["success"]))
            counts["episodes"] += 1
            counts["teacher_success"] += int(fs)
            counts["flatten_success"] += int(ms)
            counts["both_success"] += int(fs and ms)
            counts["teacher_only_success"] += int(fs and (not ms))
            counts["flatten_only_success"] += int(ms and (not fs))
            bucket = terrain[f["terrain_name"]]
            bucket["episodes"] += 1
            bucket["teacher_success"] += int(fs)
            bucket["flatten_success"] += int(ms)
            bucket["teacher_only_success"] += int(fs and (not ms))
            bucket["flatten_only_success"] += int(ms and (not fs))
            sample = motion[f["motion_key"]]
            sample[0] += int(ms) - int(fs)
            sample[1] += 1
            if fs and ms:
                for name, row in (("teacher_f", f), ("flatten_mlp", m)):
                    n = int(row["sonic_position_samples"])
                    common_position[name][0] += float(row["sonic_mpjpe_l_mm"]) * n
                    common_position[name][1] += n
    if counts["episodes"] != 20758:
        raise ValueError(f"Expected full v8n8 schedule, got {counts['episodes']} episodes")
    if common_position["teacher_f"][1] != common_position["flatten_mlp"][1]:
        raise ValueError("Common-success tracking samples differ")
    arr = np.asarray(list(motion.values()), dtype=np.float64)
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(arr), size=(bootstrap_samples, len(arr)))
    sampled = arr[indices]
    effects = 100 * sampled[:, :, 0].sum(axis=1) / sampled[:, :, 1].sum(axis=1)
    return {
        "source": {
            name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in (("teacher_f", teacher), ("flatten_mlp", mlp))
        },
        "identity_fields": list(IDENTITY),
        "counts": dict(counts),
        "paired_success_difference_pp_flatten_minus_teacher": 100
        * (counts["flatten_success"] - counts["teacher_success"])
        / counts["episodes"],
        "motion_cluster_bootstrap": {
            "unique_motion_keys": len(arr),
            "samples": bootstrap_samples,
            "seed": 42,
            "success_difference_pp_95pct_interval": np.quantile(effects, [0.025, 0.975]).tolist(),
            "interpretation": "Evaluation-motion resampling only; does not measure training-seed variation.",
        },
        "by_terrain": {name: dict(values) for name, values in sorted(terrain.items())},
        "common_success_position_samples": common_position["teacher_f"][1],
        "common_success_weighted_mpjpe_l_mm": {
            name: total / n for name, (total, n) in common_position.items()
        },
    }


def fusion_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--flatten", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.teacher, args.flatten)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "counts": result["counts"],
                "difference_pp": result["paired_success_difference_pp_flatten_minus_teacher"],
                "motion_cluster_bootstrap": result["motion_cluster_bootstrap"],
                "common_success_mpjpe": result["common_success_weighted_mpjpe_l_mm"],
            },
            indent=2,
        )
    )


sonic_IDENTITY = (
    "episode_id",
    "split",
    "motion_key",
    "motion_start_step",
    "terrain_name",
    "terrain_level",
    "terrain_variant",
    "spawn_offset_xy",
    "seed",
    "scheduled_episode_steps",
)


def yes(value: str) -> bool:
    return str(value).lower() in ("true", "1")


def sonic_audit(raw: Path, teacher: Path, student: Path) -> dict:
    files = [p.open(newline="") for p in (raw, teacher, student)]
    try:
        readers = [csv.DictReader(handle) for handle in files]
        counts = {
            "episodes": 0,
            "raw_success_teacher_fail": 0,
            "teacher_success_raw_fail": 0,
            "both_raw_teacher_success": 0,
            "raw_success_student_fail": 0,
            "student_success_raw_fail": 0,
            "all_three_success": 0,
        }
        sums = {name: [0.0, 0] for name in ("raw_sonic", "teacher_f", "student")}
        zero_names: str | None = None
        for rows in itertools.zip_longest(*readers):
            if any((row is None for row in rows)):
                raise ValueError("The three episode files have different row counts")
            r, f, s = rows
            identity = tuple((r.get(key) for key in sonic_IDENTITY))
            if any((tuple((row.get(key) for key in sonic_IDENTITY)) != identity for row in (f, s))):
                raise ValueError(f"Schedule mismatch at episode {r.get('episode_id')}")
            if r["policy_action"] != "deterministic_mean_residual_ablation":
                raise ValueError("Raw SONIC did not use deterministic zero-residual inference")
            if r["residual_probe_protocol"] != "zero_joint_residual_v1":
                raise ValueError("Unexpected zero-residual protocol")
            if float(r["mean_joint_offset_from_sonic_l2"]) != 0.0:
                raise ValueError(f"Nonzero executed residual at {r['episode_id']}")
            names = r["zero_residual_joints"]
            if zero_names is None:
                zero_names = names
                parsed = json.loads(names)
                if len(parsed) != len(set(parsed)) or len(parsed) != 29:
                    raise ValueError("Zero-residual list is not the 29 distinct G1 joints")
            elif names != zero_names:
                raise ValueError("The zeroed joint list varies across episodes")
            raw_ok, teacher_ok, student_ok = (yes(row["success"]) for row in rows)
            counts["episodes"] += 1
            counts["raw_success_teacher_fail"] += int(raw_ok and (not teacher_ok))
            counts["teacher_success_raw_fail"] += int(teacher_ok and (not raw_ok))
            counts["both_raw_teacher_success"] += int(raw_ok and teacher_ok)
            counts["raw_success_student_fail"] += int(raw_ok and (not student_ok))
            counts["student_success_raw_fail"] += int(student_ok and (not raw_ok))
            counts["all_three_success"] += int(raw_ok and teacher_ok and student_ok)
            if raw_ok and teacher_ok and student_ok:
                for name, row in zip(sums, rows):
                    value = float(row["sonic_mpjpe_l_mm"])
                    samples = int(float(row["sonic_position_samples"]))
                    if math.isfinite(value) and samples > 0:
                        sums[name][0] += value * samples
                        sums[name][1] += samples
        if counts["episodes"] == 0 or zero_names is None:
            raise ValueError("No paired episodes")
        position_samples = {name: val[1] for name, val in sums.items()}
        if len(set(position_samples.values())) != 1:
            raise ValueError("Common-success position sample counts differ")
        return {
            "source_csv": {
                "raw_sonic": str(raw),
                "teacher_f": str(teacher),
                "student": str(student),
            },
            "identity_fields": list(sonic_IDENTITY),
            "zero_residual_joint_count": len(json.loads(zero_names)),
            "all_raw_joint_offsets_exactly_zero": True,
            "counts": counts,
            "common_success_position_samples": position_samples,
            "common_success_weighted_mpjpe_l_mm": {
                name: val[0] / val[1] for name, val in sums.items()
            },
            "aggregation": "valid-position-sample weighted over episodes where all three policies succeed",
        }
    finally:
        for handle in files:
            handle.close()


def sonic_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = sonic_audit(args.raw, args.teacher, args.student)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"], sort_keys=True))
    print(args.output)


csv.field_size_limit(64 * 1024 * 1024)
PROTOCOLS = (
    "behavior_protocol",
    "sonic_tracking_protocol",
    "stability_protocol",
    "landing_protocol",
    "contact_event_protocol",
)
LONG_STRIPS = {"long_stair_course", "long_slope_course"}


def groups_for(episode: dict, info: dict, quota: int) -> tuple[str, ...]:
    groups = ["all"]
    duration = quota / 50.0
    groups.append(
        "duration_le_6s"
        if duration <= 6.0
        else "duration_6_to_20s"
        if duration <= 20.0
        else "duration_gt_20s"
    )
    if duration > 6.0:
        groups.append("duration_gt_6s")
    if episode["terrain_name"] in LONG_STRIPS:
        groups.append("long_strip_terrain")
        if duration > 20.0:
            groups.append("duration_gt_20s_long_strip_terrain")
    elif info["root_xy_max_abs_from_start_m"] <= 4.0:
        groups.append("square_reference_xy_within_4m")
        if duration > 6.0:
            groups.append("duration_gt_6s_square_reference_xy_within_4m")
        if duration > 20.0:
            groups.append("duration_gt_20s_square_reference_xy_within_4m")
    else:
        groups.append("square_reference_xy_excursion_gt_4m")
        if duration > 20.0:
            groups.append("duration_gt_20s_square_reference_xy_excursion_gt_4m")
    return tuple(groups)


def cluster_interval(values: dict, seed: int) -> dict:
    arr = np.asarray(list(values.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(4000, len(arr)))
    samples = arr[indices]
    effects = 100.0 * samples[:, :, 0].sum(1) / samples[:, :, 1].sum(1)
    return {
        "unique_motion_keys": len(arr),
        "bootstrap_samples": 4000,
        "seed": seed,
        "difference_pp_95pct_interval": np.quantile(effects, [0.025, 0.975]).tolist(),
        "scope": "fixed trained policies; motion-key resampling, not training-seed uncertainty",
    }


def summarize(plan_path: Path, *, allow_partial: bool = False) -> dict:
    plan = json.loads(plan_path.read_text())
    schedule = Path(plan["fullclip_schedule"])
    schedule_raw = schedule.read_bytes()
    if hashlib.sha256(schedule_raw).hexdigest() != plan["fullclip_sha256"]:
        raise ValueError("Full-clip schedule hash differs from the frozen plan")
    episodes = json.loads(schedule_raw)["episodes"]
    audit = json.loads(schedule.with_name(schedule.stem + "_audit.json").read_text())
    info = audit["motion_metadata"]
    if len(episodes) != int(plan["episode_count"]) or len(episodes) != 20758:
        raise ValueError("Full-clip schedule must contain the full 20,758 episodes")
    expected_ids = [row["episode_id"] for row in episodes]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Duplicate schedule episode identity")
    summaries, per_episode, grouped, missing = ({}, {}, {}, [])
    reference_protocols = None
    for job in plan["jobs"]:
        name = job["name"]
        root = Path(job["out_root"]) / "merged"
        sp, cp, mp = (root / "summary.json", root / "episodes.csv", root / "merge_manifest.json")
        if not all((path.is_file() for path in (sp, cp, mp))):
            missing.append(name)
            continue
        summary = json.loads(sp.read_text())
        manifest = json.loads(mp.read_text())
        if (
            summary["overall"]["n"] != 20758
            or summary.get("evaluation_horizon_mode") != "full_motion_clip"
        ):
            raise ValueError(f"{name} is not the full-population full-motion result")
        if manifest["source_sha256"] != plan["fullclip_sha256"]:
            raise ValueError(f"{name} schedule hash mismatch")
        protocols = {key: summary[key] for key in PROTOCOLS}
        if reference_protocols is None:
            reference_protocols = protocols
        elif protocols != reference_protocols:
            raise ValueError(f"{name} metric protocol mismatch")
        if summary["overall"]["contact_events"]["episode_coverage"] != 1.0:
            raise ValueError(f"{name} missing Sidecar event coverage")
        counts = defaultdict(lambda: {"n": 0, "success": 0, "hard_fail": 0, "kick_events": 0})
        motion_keys_by_group = defaultdict(set)
        results = []
        with cp.open(newline="") as handle:
            rows = csv.DictReader(handle)
            for index, row in enumerate(rows):
                if index >= len(episodes):
                    raise ValueError(f"{name} has extra episode rows")
                episode = episodes[index]
                for field in ("episode_id", "motion_key", "split", "terrain_name"):
                    if row[field] != str(episode[field]):
                        raise ValueError(f"{name} identity mismatch at row {index}, field {field}")
                for field in ("motion_start_step", "terrain_level", "terrain_variant", "seed"):
                    if int(row[field]) != int(episode[field]):
                        raise ValueError(f"{name} identity mismatch at row {index}, field {field}")
                if [float(v) for v in json.loads(row["spawn_offset_xy"])] != [
                    float(v) for v in episode["spawn_offset_xy"]
                ]:
                    raise ValueError(f"{name} spawn offset mismatch at row {index}")
                if row["evaluation_horizon_mode"] != "full_motion_clip":
                    raise ValueError(f"{name} row {index} used short-window mode")
                expected_condition = (
                    "blind_constant_trained"
                    if name == "blind"
                    else "depth_zero_failure"
                    if name == "depthzero"
                    else "normal"
                )
                if row.get("depth_input_condition", "normal") != expected_condition:
                    raise ValueError(f"{name} depth intervention mismatch at row {index}")
                if name == "raw":
                    joints = json.loads(row["zero_residual_joints"])
                    if (
                        row["policy_action"] != "deterministic_mean_residual_ablation"
                        or row["residual_probe_protocol"] != "zero_joint_residual_v1"
                        or len(joints) != 29
                        or (len(set(joints)) != 29)
                        or (float(row["mean_joint_offset_from_sonic_l2"]) != 0.0)
                    ):
                        raise ValueError(
                            f"Raw SONIC has nonzero or incomplete joint residual at row {index}"
                        )
                elif row["policy_action"] != "deterministic_mean":
                    raise ValueError(f"{name} used nondeterministic actions at row {index}")
                if int(row["scheduled_episode_steps"]) != 300:
                    raise ValueError(f"{name} source schedule was changed")
                quota = int(row["executed_step_quota"])
                if quota <= 0:
                    raise ValueError(f"{name} invalid quota at row {index}")
                success = int(row["success"])
                hard = int(row["hard_fail"])
                results.append(
                    (
                        success,
                        hard,
                        quota,
                        float(row["sonic_mpjpe_l_mm"]),
                        int(float(row["sonic_position_samples"])),
                    )
                )
                for group in groups_for(episode, info[episode["motion_key"]], quota):
                    item = counts[group]
                    motion_keys_by_group[group].add(episode["motion_key"])
                    item["n"] += 1
                    item["success"] += success
                    item["hard_fail"] += hard
                    item["kick_events"] += int(float(row["behavior_kick_events"] or 0))
            if len(results) != len(episodes):
                raise ValueError(f"{name} has {len(results)} rows, expected {len(episodes)}")
        summaries[name] = summary
        per_episode[name] = results
        grouped[name] = {
            key: {
                **value,
                "success_rate": value["success"] / value["n"],
                "hard_fail_rate": value["hard_fail"] / value["n"],
                "unique_motion_keys": len(motion_keys_by_group[key]),
            }
            for key, value in counts.items()
        }
    if missing and (not allow_partial):
        raise FileNotFoundError(f"Incomplete full-motion conditions: {missing}")
    pairs = {}
    if "f" in per_episode:
        f = per_episode["f"]
        for name, rows in per_episode.items():
            if name == "f":
                continue
            if any((x[2] != y[2] for x, y in zip(f, rows, strict=True))):
                raise ValueError(f"{name} quota differs from F")
            f_only = sum((x[0] and (not y[0]) for x, y in zip(f, rows, strict=True)))
            other_only = sum((y[0] and (not x[0]) for x, y in zip(f, rows, strict=True)))
            pairs[name] = {
                "f_only_success": f_only,
                "other_only_success": other_only,
                "success_difference_pp_other_minus_f": 100 * (other_only - f_only) / len(f),
            }
            common = [(x, y) for x, y in zip(f, rows, strict=True) if x[0] and y[0]]
            f_samples = sum((x[4] for x, _ in common))
            other_samples = sum((y[4] for _, y in common))
            pairs[name]["common_success_episodes"] = len(common)
            pairs[name]["common_success_mpjpe_l_mm"] = {
                "f": sum((x[3] * x[4] for x, _ in common)) / max(f_samples, 1),
                name: sum((y[3] * y[4] for _, y in common)) / max(other_samples, 1),
            }
            pairs[name]["common_success_position_samples"] = {"f": f_samples, name: other_samples}
            motion_deltas = defaultdict(lambda: [0, 0])
            long_motion_deltas = defaultdict(lambda: [0, 0])
            for episode, f_row, other_row in zip(episodes, f, rows, strict=True):
                key = episode["motion_key"]
                diff = other_row[0] - f_row[0]
                motion_deltas[key][0] += diff
                motion_deltas[key][1] += 1
                if f_row[2] > 1000:
                    long_motion_deltas[key][0] += diff
                    long_motion_deltas[key][1] += 1
            pairs[name]["motion_cluster_bootstrap"] = cluster_interval(motion_deltas, 42)
            pairs[name]["duration_gt20s_motion_cluster_bootstrap"] = cluster_interval(
                long_motion_deltas, 43
            )
    student_pairs = {}
    if "student" in per_episode:
        reference = per_episode["student"]
        for name in ("blind", "depthzero"):
            if name not in per_episode:
                continue
            other = per_episode[name]
            if any((x[2] != y[2] for x, y in zip(reference, other, strict=True))):
                raise ValueError(f"{name} quota differs from normal Student")
            reference_only = sum(
                (x[0] and (not y[0]) for x, y in zip(reference, other, strict=True))
            )
            other_only = sum((y[0] and (not x[0]) for x, y in zip(reference, other, strict=True)))
            deltas = defaultdict(lambda: [0, 0])
            for episode, ref_row, other_row in zip(episodes, reference, other, strict=True):
                cell = deltas[episode["motion_key"]]
                cell[0] += other_row[0] - ref_row[0]
                cell[1] += 1
            student_pairs[name] = {
                "student_only_success": reference_only,
                "other_only_success": other_only,
                "success_difference_pp_other_minus_student": 100
                * (other_only - reference_only)
                / len(reference),
                "motion_cluster_bootstrap": cluster_interval(deltas, 44),
            }
    return {
        "plan": str(plan_path),
        "source_schedule_sha256": plan["source_sha256"],
        "fullclip_schedule_sha256": plan["fullclip_sha256"],
        "episode_count": len(episodes),
        "missing": missing,
        "metadata": {
            "raw_motion_duration_median_s": audit["duration_s_percentiles_episode_weighted"][
                "median"
            ],
            "source_xy_excursion_gt_4m_episodes": audit["source_xy_excursion_gt_4m_episodes"],
            "boundary_caveat": audit["reference_boundary_caveat"],
        },
        "overall": {
            name: {
                "success_rate": item["overall"]["success_rate"],
                "hard_fail_rate": item["overall"]["hard_fail_rate"],
                "collision_free_success_rate_proxy": item["overall"]["behavior"][
                    "collision_free_success_rate_proxy"
                ],
                "kick_events_per_valid_episode": item["overall"]["behavior"][
                    "kick_events_per_valid_episode"
                ],
                "touchdown_support_ratio": item["overall"]["behavior"]["touchdown_support_ratio"],
                "slip_mean_m_s": item["overall"]["behavior"]["slip_mean_m_s"],
                "mpjpe_l_mm": item["overall"]["sonic_tracking"]["mpjpe_l_mm"],
                "extra_touchdowns_per_observed_island": item["overall"]["contact_events"][
                    "extra_touchdowns_per_observed_island"
                ],
                "fragmented_observed_island_fraction": item["overall"]["contact_events"][
                    "fragmented_observed_island_fraction"
                ],
                "roll_centered_rms_deg": item["overall"]["stability"][
                    "roll_error_centered_rms_deg"
                ],
                "pitch_centered_rms_deg": item["overall"]["stability"][
                    "pitch_error_centered_rms_deg"
                ],
            }
            for name, item in summaries.items()
        },
        "by_group": grouped,
        "paired_vs_f": pairs,
        "paired_vs_student": student_pairs,
    }


def matrix_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    result = summarize(args.plan, allow_partial=args.allow_partial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("complete:", list(result["overall"]), "missing:", result["missing"])
    for name, values in result["overall"].items():
        print(
            name,
            f"success={values['success_rate']:.4%}",
            f"hardfail={values['hard_fail_rate']:.4%}",
        )


_EPISODE_LENGTH_TAG = "Train/mean_episode_length"
_LIVED_DIAG_TAG = "Diagnostics/mean_lived_episode_length_s"
_EPISODE_REWARD_PREFIX = "Episode_Reward/"
_MAXNORM_PREFIX = "Episode_Reward_MaxNorm/"
_LIVED_APPROX_PREFIX = "Episode_Reward_LivedApprox/"


def _load_event_accumulator():
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing tensorboard package. Try running inside the training env, e.g. `source ~/miniconda3/etc/profile.d/conda.sh && conda activate sonic`."
        ) from exc
    return EventAccumulator


def _sanitize_tag(tag: str) -> str:
    return tag.replace("/", "__").replace(" ", "_")


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir", type=Path, help="TensorBoard run directory containing events.out.tfevents.*"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path. Default: <run_dir>/tb_scalars_stride<stride>.csv",
    )
    parser.add_argument(
        "--step-stride", type=int, default=10, help="Sample every N training steps. Default: 10"
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=None,
        help="First sampled step. Default: min scalar step rounded down",
    )
    parser.add_argument(
        "--end-step",
        type=int,
        default=None,
        help="Last sampled step. Default: max scalar step rounded up",
    )
    parser.add_argument(
        "--start-step-tag",
        default=None,
        help="Use this scalar tag's first step as the default start step. Useful for resume runs, where a few helper tags may start near step 0 and would otherwise pad the CSV with empty rows.",
    )
    parser.add_argument(
        "--end-step-tag",
        default=None,
        help="Use this scalar tag's latest step as the default end step. Useful when exporting all tags but excluding wall-clock helper tags such as Train/mean_reward/time from determining the sampled range.",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=None,
        help="Scalar tag to export. Can be repeated. Default: export all scalar tags.",
    )
    parser.add_argument(
        "--tag-prefix",
        action="append",
        default=None,
        help="Export scalar tags with this prefix. Can be repeated. Combined with --tag if set.",
    )
    parser.add_argument(
        "--raw-tag-names",
        action="store_true",
        help="Keep raw TensorBoard tag names as CSV headers. Default sanitizes '/' to '__'.",
    )
    parser.add_argument(
        "--lived-reward-approx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When the run lacks Diagnostics/mean_lived_episode_length_s, derive Episode_Reward_LivedApprox/* from Episode_Reward + Train/mean_episode_length. Default: on.",
    )
    parser.add_argument(
        "--episode-length-s",
        type=float,
        default=None,
        help="Override max episode length in seconds (default: read params/env.yaml or 20).",
    )
    parser.add_argument(
        "--step-dt",
        type=float,
        default=None,
        help="Override env step_dt seconds (default: sim.dt * decimation from env.yaml, else 0.02).",
    )
    return parser.parse_args(argv)


def _read_env_horizon(run_dir: Path) -> tuple[float | None, float | None]:
    """Return (episode_length_s, step_dt) from params/env.yaml when present."""
    path = run_dir / "params" / "env.yaml"
    if not path.is_file():
        return (None, None)
    text = path.read_text(errors="ignore")
    ep_m = re.search("^episode_length_s:\\s*([0-9.eE+-]+)\\s*$", text, re.M)
    dt_m = re.search("^  dt:\\s*([0-9.eE+-]+)\\s*$", text, re.M)
    dec_m = re.search("^decimation:\\s*([0-9]+)\\s*$", text, re.M)
    ep_s = float(ep_m.group(1)) if ep_m else None
    step_dt = None
    if dt_m and dec_m:
        step_dt = float(dt_m.group(1)) * float(dec_m.group(1))
    return (ep_s, step_dt)


def _latest_value_at_or_before(
    series: list[tuple[int, float]], step: int, cursor: list[int]
) -> float | None:
    idx = cursor[0]
    while idx < len(series) and series[idx][0] <= step:
        idx += 1
    cursor[0] = idx
    if idx == 0:
        return None
    return series[idx - 1][1]


def derive_lived_reward_approx_series(
    episode_reward: list[tuple[int, float]],
    mean_episode_length: list[tuple[int, float]],
    *,
    max_episode_steps: float,
) -> list[tuple[int, float]]:
    """Rebuild lived densites: ``max_norm * max_steps / mean_episode_length``."""
    if max_episode_steps <= 0.0:
        raise ValueError("max_episode_steps must be positive")
    out: list[tuple[int, float]] = []
    cursor = [0]
    for step, value in episode_reward:
        ep_len = _latest_value_at_or_before(mean_episode_length, step, cursor)
        if ep_len is None or not math.isfinite(ep_len) or ep_len <= 0.0:
            continue
        if not math.isfinite(value):
            continue
        out.append((step, value * (max_episode_steps / ep_len)))
    return out


def derive_lived_diag_series(
    mean_episode_length: list[tuple[int, float]], *, max_episode_steps: float, step_dt: float
) -> dict[str, list[tuple[int, float]]]:
    lived_s = [
        (step, float(ep_len) * step_dt)
        for step, ep_len in mean_episode_length
        if math.isfinite(ep_len) and ep_len > 0.0
    ]
    ratio = [
        (step, float(ep_len) / max_episode_steps)
        for step, ep_len in mean_episode_length
        if math.isfinite(ep_len) and ep_len > 0.0 and (max_episode_steps > 0.0)
    ]
    return {
        "Diagnostics/mean_lived_episode_length_s_approx": lived_s,
        "Diagnostics/lived_over_max_episode_s_approx": ratio,
    }


def _should_add_lived_approx(all_tags: list[str], selected: list[str]) -> bool:
    if _LIVED_DIAG_TAG in all_tags:
        return False
    return any(
        (
            tag.startswith(_EPISODE_REWARD_PREFIX)
            and (not tag.startswith(_MAXNORM_PREFIX))
            and (not tag.startswith(_LIVED_APPROX_PREFIX))
            for tag in selected
        )
    )


def tensorboard_main(argv=None) -> None:
    args = _parse_args(argv)
    if args.step_stride <= 0:
        raise SystemExit("--step-stride must be positive")
    if not args.run_dir.is_dir():
        raise SystemExit(f"Run directory does not exist: {args.run_dir}")
    if not any(args.run_dir.glob("events.out.tfevents.*")):
        raise SystemExit(f"No TensorBoard event files found in: {args.run_dir}")
    EventAccumulator = _load_event_accumulator()
    accumulator = EventAccumulator(str(args.run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = list(accumulator.Tags().get("scalars", []))
    if not tags:
        raise SystemExit(f"No scalar tags found in: {args.run_dir}")
    selected: list[str] = []
    explicit = set(args.tag or [])
    prefixes = tuple(args.tag_prefix or [])
    for tag in tags:
        if explicit or prefixes:
            if tag in explicit or (prefixes and tag.startswith(prefixes)):
                selected.append(tag)
        else:
            selected.append(tag)
    missing = sorted(explicit.difference(tags))
    if missing:
        raise SystemExit("Requested tags not found:\n" + "\n".join(missing))
    if not selected:
        raise SystemExit("No scalar tags selected")
    series: dict[str, list[tuple[int, float]]] = {}
    min_step: int | None = None
    max_step: int | None = None

    def _load_tag(tag: str) -> None:
        nonlocal min_step, max_step
        if tag in series:
            return
        values = [(int(event.step), float(event.value)) for event in accumulator.Scalars(tag)]
        if not values:
            return
        values.sort(key=lambda item: item[0])
        series[tag] = values
        min_step = values[0][0] if min_step is None else min(min_step, values[0][0])
        max_step = values[-1][0] if max_step is None else max(max_step, values[-1][0])

    for tag in selected:
        _load_tag(tag)
    for bound_tag in (args.start_step_tag, args.end_step_tag):
        if bound_tag and bound_tag in tags:
            _load_tag(bound_tag)
    derived_note = ""
    if args.lived_reward_approx and _should_add_lived_approx(tags, selected):
        if _EPISODE_LENGTH_TAG not in tags:
            print(f"[WARN] Cannot derive Episode_Reward_LivedApprox: missing {_EPISODE_LENGTH_TAG}")
        else:
            _load_tag(_EPISODE_LENGTH_TAG)
            yaml_ep_s, yaml_step_dt = _read_env_horizon(args.run_dir)
            ep_s = float(args.episode_length_s or yaml_ep_s or 20.0)
            step_dt = float(args.step_dt or yaml_step_dt or 0.02)
            max_steps = math.ceil(ep_s / step_dt)
            eplen = series.get(_EPISODE_LENGTH_TAG)
            if not eplen:
                print(f"[WARN] {_EPISODE_LENGTH_TAG} has no values; skip lived approx")
            else:
                added: list[str] = []
                for tag in list(selected):
                    if not tag.startswith(_EPISODE_REWARD_PREFIX):
                        continue
                    if tag.startswith(_MAXNORM_PREFIX) or tag.startswith(_LIVED_APPROX_PREFIX):
                        continue
                    term = tag[len(_EPISODE_REWARD_PREFIX) :]
                    approx_tag = _LIVED_APPROX_PREFIX + term
                    if approx_tag in series:
                        continue
                    derived = derive_lived_reward_approx_series(
                        series[tag], eplen, max_episode_steps=float(max_steps)
                    )
                    if not derived:
                        continue
                    series[approx_tag] = derived
                    selected.append(approx_tag)
                    added.append(approx_tag)
                for diag_tag, diag_series in derive_lived_diag_series(
                    eplen, max_episode_steps=float(max_steps), step_dt=step_dt
                ).items():
                    if diag_tag not in series and diag_series:
                        series[diag_tag] = diag_series
                        selected.append(diag_tag)
                        added.append(diag_tag)
                derived_note = f"Derived {len(added)} lived-approx tags (max_steps={max_steps}, step_dt={step_dt}, episode_length_s={ep_s})"
                print(f"[INFO] {derived_note}")
    if min_step is None or max_step is None:
        raise SystemExit("Selected scalar tags have no values")
    if args.start_step is not None:
        start = args.start_step
    elif args.start_step_tag is not None:
        if args.start_step_tag not in series:
            raise SystemExit(
                f"--start-step-tag was not exported or has no values: {args.start_step_tag}"
            )
        start = int(
            math.ceil(series[args.start_step_tag][0][0] / args.step_stride) * args.step_stride
        )
    else:
        start = min_step // args.step_stride * args.step_stride
    if args.end_step is not None:
        end = args.end_step
    elif args.end_step_tag is not None:
        if args.end_step_tag not in series:
            raise SystemExit(
                f"--end-step-tag was not exported or has no values: {args.end_step_tag}"
            )
        end = int(math.ceil(series[args.end_step_tag][-1][0] / args.step_stride) * args.step_stride)
    else:
        end = int(math.ceil(max_step / args.step_stride) * args.step_stride)
    if end < start:
        raise SystemExit("--end-step must be >= --start-step")
    out = args.out or args.run_dir / f"tb_scalars_stride{args.step_stride}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    header_tags = selected if args.raw_tag_names else [_sanitize_tag(tag) for tag in selected]
    cursors = {tag: 0 for tag in selected}
    current: dict[str, float | None] = {tag: None for tag in selected}
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *header_tags])
        for step in range(start, end + 1, args.step_stride):
            row: list[int | float | str] = [step]
            for tag in selected:
                values = series[tag]
                idx = cursors[tag]
                while idx < len(values) and values[idx][0] <= step:
                    current[tag] = values[idx][1]
                    idx += 1
                cursors[tag] = idx
                value = current[tag]
                row.append("" if value is None else value)
            writer.writerow(row)
    print(f"Exported {len(selected)} scalar tags to {out}")
    print(f"Sampled steps: {start}..{end} stride={args.step_stride}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Compare paired evaluation results or export TensorBoard curves.",
        add_help=False,
    )
    parser.add_argument("command", choices=("fusion", "sonic", "matrix", "tensorboard"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {
        "fusion": fusion_main,
        "sonic": sonic_main,
        "matrix": matrix_main,
        "tensorboard": tensorboard_main,
    }
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
