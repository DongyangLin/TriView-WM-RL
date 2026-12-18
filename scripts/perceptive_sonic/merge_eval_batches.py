#!/usr/bin/env python3
"""Validate and merge motion or paired velocity-bin evaluation results."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import math
import random
from collections import defaultdict

csv.field_size_limit(64 * 1024 * 1024)


def _load_aggregate(repo_root: Path):
    path = repo_root / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/eval/results.py"
    spec = importlib.util.spec_from_file_location("perceptive_sonic_eval_results", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load aggregation module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.aggregate


def _load_manifest(manifest_path: Path) -> tuple[dict, Path]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    source = Path(manifest["source_schedule"])
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_hash != manifest["source_sha256"]:
        raise ValueError("source schedule changed after batch files were generated")
    return (manifest, source)


def validate_batch(
    manifest_path: Path, batch_root: Path, batch_name: str, checkpoint: Path | None = None
) -> list[dict[str, str]]:
    """Validate one result for safe resume/skip decisions."""
    manifest, _ = _load_manifest(manifest_path)
    matches = [b for b in manifest["batches"] if b["name"] == batch_name]
    if len(matches) != 1:
        raise ValueError(f"unknown batch name: {batch_name}")
    batch = matches[0]
    csv_path = batch_root / batch_name / "episodes.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = [str(x) for x in batch["episode_ids"]]
    actual = [str(r.get("episode_id", "")) for r in rows]
    if actual != expected:
        raise ValueError(f"episode IDs do not match {batch_name}")
    if checkpoint is not None:
        expected_checkpoint = str(checkpoint.resolve())
        actual_checkpoints = {str(Path(r.get("checkpoint", "")).resolve()) for r in rows}
        if actual_checkpoints != {expected_checkpoint}:
            raise ValueError(f"checkpoint mismatch in {batch_name}: {sorted(actual_checkpoints)}")
    return rows


def merge_batches(manifest_path: Path, batch_root: Path, out_dir: Path) -> dict:
    manifest_path = manifest_path.resolve()
    manifest, source = _load_manifest(manifest_path)
    actual_hash = manifest["source_sha256"]
    schedule = json.loads(source.read_text())
    expected_all = [str(e["episode_id"]) for e in schedule["episodes"]]
    rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    fieldname_set: set[str] = set()
    checkpoints: set[str] = set()
    tasks: set[str] = set()
    horizon_modes: set[str] = set()
    for batch in manifest["batches"]:
        csv_path = batch_root / batch["name"] / "episodes.csv"
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            current_fields = list(reader.fieldnames or [])
        current = validate_batch(manifest_path, batch_root, batch["name"])
        if fieldnames is None:
            fieldnames = list(current_fields)
            fieldname_set = set(current_fields)
        elif current_fields != fieldnames:
            shared = fieldname_set & set(current_fields)
            if "episode_id" not in shared:
                raise ValueError(f"CSV schema mismatch in {csv_path}")
            for col in current_fields:
                if col not in fieldname_set:
                    fieldnames.append(col)
                    fieldname_set.add(col)
        expected = [str(x) for x in batch["episode_ids"]]
        actual = [str(r.get("episode_id", "")) for r in current]
        if actual != expected:
            raise ValueError(
                f"episode mismatch in {csv_path}: expected {len(expected)} ordered rows, got {len(actual)}"
            )
        checkpoints.update((r.get("checkpoint", "") for r in current))
        tasks.update((r.get("task", "") for r in current))
        horizon_modes.update(
            (r.get("evaluation_horizon_mode", "scheduled_window") for r in current)
        )
        rows.extend(current)
    actual_all = [str(r["episode_id"]) for r in rows]
    if actual_all != expected_all:
        raise ValueError("merged episode IDs do not exactly match the source schedule")
    if len(checkpoints) != 1:
        raise ValueError(f"batches contain different checkpoints: {sorted(checkpoints)}")
    if len(tasks) != 1:
        raise ValueError(f"batches contain different tasks: {sorted(tasks)}")
    if len(horizon_modes) != 1:
        raise ValueError(f"batches contain different horizon modes: {sorted(horizon_modes)}")
    expected_horizon_mode = str(manifest.get("evaluation_horizon_mode", "scheduled_window"))
    if horizon_modes != {expected_horizon_mode}:
        raise ValueError(
            f"Evaluation horizon mismatch: expected {expected_horizon_mode}, got {sorted(horizon_modes)}"
        )
    aggregate = _load_aggregate(Path(__file__).resolve().parents[2])
    summary = aggregate(rows)
    summary["evaluation_horizon_mode"] = next(iter(horizon_modes))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    merge_info = {
        "source_schedule": str(source),
        "source_sha256": actual_hash,
        "batch_manifest": str(manifest_path),
        "batch_count": len(manifest["batches"]),
        "episode_count": len(rows),
        "checkpoint": next(iter(checkpoints)),
        "task": next(iter(tasks)),
        "evaluation_horizon_mode": next(iter(horizon_modes)),
    }
    (out_dir / "merge_manifest.json").write_text(
        json.dumps(merge_info, indent=2, ensure_ascii=False) + "\n"
    )
    (out_dir / "NOTES.md").write_text(
        "# Batched Teacher evaluation\n\nLanding diagnostics pool raw cost over valid control frames and force quantiles over individual first-observed-contact events, not batch means or physics peak forces. See landing_protocol and coverage.\n\nEach schedule shard ran in a fresh Isaac process. `episodes.csv` is ordered exactly like the source schedule, and `summary.json` was recomputed from all episode rows rather than averaged from per-batch summaries.\n\nWhen present, `sonic_tracking` follows the recorded `sonic_tracking_protocol`: SONIC Table 4 position/difference sums pooled over position-frame counts, with valid-difference means and episode means also exposed. Success uses only the existing terrain success criterion, without a SONIC SR proxy. Check episode coverage: historical rows without the metrics are not backfilled.\nStability metrics pool valid-frame moments (centering within each episode), and complete contiguous 2s spectral windows, never RMS averages. Missing old rows are not zeros; check episode and spectral coverage. Protocol mismatches are rejected. Frequency bands are reference-yaw angular-error diagnostics, not proof that oscillation is unintended.\nBehavior diagnostics are pooled from episode counts/sums, not batch means; threshold/protocol mismatches are rejected. behavior_events_json retains per-foot approach events. Check missing lift/contact pairs, censored encounters, valid-frame coverage and exposure. Long-horizon eligibility uses quota >=20s including early failures, not survived duration; these remain behavioral proxies, not obstacle IDs.\n"
    )
    return summary


def motion_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check-batch")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.check_batch:
        rows = validate_batch(
            args.manifest, args.batch_root, args.check_batch, checkpoint=args.checkpoint
        )
        print(f"[check] {args.check_batch}: {len(rows)} verified rows")
        return
    if args.out_dir is None:
        parser.error("--out-dir is required unless --check-batch is used")
    summary = merge_batches(args.manifest, args.batch_root, args.out_dir)
    print(f"[merge] episodes={summary['overall']['n']} out={args.out_dir.resolve()}")
    print("[merge] overall:", json.dumps(summary["overall"], indent=2))


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    frames = sum((row["valid_frames"] for row in rows))
    early_frames = sum((row["early_valid_frames"] for row in rows))
    stance = sum((row["stance_samples"] for row in rows))
    slip = sum((row["slip_samples"] for row in rows))
    touchdowns = sum((row["touchdowns"] for row in rows))
    div = lambda total, count: None if count == 0 else total / count
    return {
        "n": n,
        "traversal_rate": div(sum((row["traversed"] for row in rows)), n),
        "survival_rate": div(sum((row["survived"] for row in rows)), n),
        "hard_failure_rate": div(sum((row["hard_fail"] for row in rows)), n),
        "mean_progress_m": div(sum((row["progress_m"] for row in rows)), n),
        "speed_mae_m_s": div(sum((row["speed_abs_error_sum"] for row in rows)), frames),
        "speed_mae_first_2s_m_s": div(
            sum((row["early_speed_abs_error_sum"] for row in rows)), early_frames
        ),
        "speed_rmse_m_s": None
        if frames == 0
        else math.sqrt(sum((row["speed_sq_error_sum"] for row in rows)) / frames),
        "stance_support_fraction": div(sum((row["stance_support_sum"] for row in rows)), stance),
        "stance_slip_speed_m_s": div(sum((row["slip_speed_sum"] for row in rows)), slip),
        "first_contact_force_mean_n": div(
            sum((row["touchdown_force_sum"] for row in rows)), touchdowns
        ),
        "short_recontacts_per_touchdown": div(
            sum((row["short_recontacts"] for row in rows)), touchdowns
        ),
        "roll_rms_deg": None
        if frames == 0
        else math.sqrt(sum((row["roll_sq_sum"] for row in rows)) / frames) * 180 / math.pi,
        "pitch_rms_deg": None
        if frames == 0
        else math.sqrt(sum((row["pitch_sq_sum"] for row in rows)) / frames) * 180 / math.pi,
        "valid_frames": frames,
        "touchdowns": touchdowns,
    }


def paired(rows_base: list[dict], rows_residual: list[dict]) -> dict:
    a = {row["episode_id"]: row for row in rows_base}
    b = {row["episode_id"]: row for row in rows_residual}
    if set(a) != set(b):
        raise ValueError("Paired episode IDs do not match")
    ids = sorted(a)
    return {
        "n": len(ids),
        "base_only_traversed": sum((a[k]["traversed"] and (not b[k]["traversed"]) for k in ids)),
        "residual_only_traversed": sum(
            (b[k]["traversed"] and (not a[k]["traversed"]) for k in ids)
        ),
        "both_traversed": sum((a[k]["traversed"] and b[k]["traversed"] for k in ids)),
        "base_only_survived": sum((a[k]["survived"] and (not b[k]["survived"]) for k in ids)),
        "residual_only_survived": sum((b[k]["survived"] and (not a[k]["survived"]) for k in ids)),
    }


def paired_geometry_bootstrap(base: list[dict], residual: list[dict], draws: int = 2000) -> dict:
    """Resample paired geometry variants within each terrain and level."""
    by_id = {row["episode_id"]: row for row in residual}
    strata: dict[tuple[str, int], dict[int, list[tuple[int, int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in base:
        other = by_id[row["episode_id"]]
        strata[row["terrain"], row["terrain_level"]][row["geometry_variant"]].append(
            (row["traversed"], other["traversed"], row["survived"], other["survived"])
        )
    clustered = []
    for variants in strata.values():
        values = []
        for rows in variants.values():
            if len(rows) != 4:
                raise ValueError("Each geometry variant must contain all four speed bins")
            values.append(tuple((sum((x[i] for x in rows)) for i in range(4))))
        clustered.append(values)
    rng = random.Random(42)
    traversal_deltas, survival_deltas = ([], [])
    for _ in range(draws):
        totals = [0, 0, 0, 0]
        for stratum in clustered:
            for _ in range(len(stratum)):
                chosen = stratum[rng.randrange(len(stratum))]
                for i in range(4):
                    totals[i] += chosen[i]
        traversal_deltas.append((totals[1] - totals[0]) / len(base))
        survival_deltas.append((totals[3] - totals[2]) / len(base))
    traversal_deltas.sort()
    survival_deltas.sort()
    lo, hi = (int(draws * 0.025), int(draws * 0.975))
    return {
        "unit": "paired geometry variant; stratified by terrain and level; four speeds clustered",
        "draws": draws,
        "traversal_delta_residual_minus_base_95pct": [traversal_deltas[lo], traversal_deltas[hi]],
        "survival_delta_residual_minus_base_95pct": [survival_deltas[lo], survival_deltas[hi]],
        "interpretation": "uncertainty over fixed evaluation geometry sampling, not training seeds",
    }


def locomotion_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    schedule_bytes = args.schedule.read_bytes()
    schedule = json.loads(schedule_bytes)
    expected = {row["episode_id"]: row for row in schedule["episodes"]}
    sha = hashlib.sha256(schedule_bytes).hexdigest()
    rows = {}
    batch_contracts = {}
    checkpoints = {}
    for mode in ("base", "residual"):
        data = []
        for terrain in schedule["terrains"]:
            for start in (0, 8):
                path = args.root / mode / terrain / f"batch_{start:02d}" / "summary.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
                result = json.loads(path.read_text())
                if (
                    result["policy"] != mode
                    or result["terrain"] != terrain
                    or result["schedule_sha256"] != sha
                ):
                    raise ValueError(f"Protocol mismatch: {path}")
                checkpoint_pair = (result["blind_checkpoint"], result["residual_checkpoint"])
                if checkpoints and next(iter(checkpoints.values())) != checkpoint_pair:
                    raise ValueError(f"Checkpoint mismatch: {path}")
                checkpoints[mode, terrain, start] = checkpoint_pair
                if (
                    result["variant_start"] != start
                    or result["variant_count"] != 8
                    or len(result["episodes"]) != 128
                ):
                    raise ValueError(f"Incomplete batch: {path}")
                contract = (
                    result["terrain_seed"],
                    result["variant_start"],
                    result["variant_count"],
                    result.get("depth_protocol", "legacy_height_only"),
                )
                batch_key = (terrain, start)
                if batch_key in batch_contracts and batch_contracts[batch_key] != contract:
                    raise ValueError(f"Unpaired terrain generation for {batch_key}")
                batch_contracts[batch_key] = contract
                data.extend(result["episodes"])
        indexed = {row["episode_id"]: row for row in data}
        if len(data) != len(expected) or set(indexed) != set(expected):
            raise ValueError(f"{mode} does not cover the fixed schedule exactly")
        for key, row in indexed.items():
            for name in (
                "terrain",
                "terrain_level",
                "geometry_variant",
                "speed_bin",
                "command_vx_m_s",
            ):
                if row[name] != expected[key][name]:
                    raise ValueError(f"Schedule field {name} differs for {key}")
        rows[mode] = indexed
    for key in expected:
        x, y = (rows["base"][key], rows["residual"][key])
        if (
            max(
                (abs(a - b) for a, b in zip(x["initial_xy_relative_m"], y["initial_xy_relative_m"]))
            )
            > 1e-05
        ):
            raise ValueError(f"Unpaired initial position for {key}")
    ordered = {mode: [rows[mode][key] for key in expected] for mode in rows}
    report = {
        "protocol": {
            "schedule": str(args.schedule.resolve()),
            "schedule_sha256": sha,
            "episodes_per_policy": len(expected),
            "paired_initial_xy": True,
            "blind_checkpoint": next(iter(checkpoints.values()))[0],
            "residual_checkpoint": next(iter(checkpoints.values()))[1],
            "pass_definition": "4 m commanded-heading progress before 4/v+2 s; remain in terrain corridor; no hard failure",
            "survival_definition": "no hard termination before progress or speed-bin deadline",
            "foot_contact_threshold_n": 15.0,
            "support_definition": "fraction of sole scan samples within 2 cm of terrain during actual stance",
            "short_recontact_window_s": 0.3,
        },
        "policies": {},
        "paired": {},
    }
    for mode, data in ordered.items():
        report["policies"][mode] = {
            "overall": summarize(data),
            "by_speed_bin": {
                name: summarize([r for r in data if r["speed_bin"] == name])
                for name, _ in schedule["speed_bins"]
            },
            "by_terrain": {
                terrain: summarize([r for r in data if r["terrain"] == terrain])
                for terrain in schedule["terrains"]
            },
            "by_level": {
                str(level): summarize([r for r in data if r["terrain_level"] == level])
                for level in schedule["levels"]
            },
            "by_terrain_speed_bin": {
                terrain: {
                    name: summarize(
                        [r for r in data if r["terrain"] == terrain and r["speed_bin"] == name]
                    )
                    for name, _ in schedule["speed_bins"]
                }
                for terrain in schedule["terrains"]
            },
        }
    report["paired"]["overall"] = paired(ordered["base"], ordered["residual"])
    report["paired"]["geometry_bootstrap"] = paired_geometry_bootstrap(
        ordered["base"], ordered["residual"]
    )
    report["paired"]["by_speed_bin"] = {
        name: paired(
            [r for r in ordered["base"] if r["speed_bin"] == name],
            [r for r in ordered["residual"] if r["speed_bin"] == name],
        )
        for name, _ in schedule["speed_bins"]
    }
    report["paired"]["by_terrain"] = {
        terrain: paired(
            [r for r in ordered["base"] if r["terrain"] == terrain],
            [r for r in ordered["residual"] if r["terrain"] == terrain],
        )
        for terrain in schedule["terrains"]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for mode in ("base", "residual"):
        result = report["policies"][mode]["overall"]
        print(
            f"{mode}: n={result['n']} traverse={result['traversal_rate']:.3%} survive={result['survival_rate']:.3%} speed_mae={result['speed_mae_m_s']:.3f}"
        )
    print(f"paired={report['paired']['overall']} output={args.output}")


def locomotion_comparison_main(argv=None):
    """Audit and summarize a matched base / Teacher / depth Student evaluation."""
    parser = argparse.ArgumentParser(description=locomotion_comparison_main.__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads((args.root / "launch_manifest.json").read_text())
    schedule_bytes = Path(manifest["schedule"]).read_bytes()
    schedule = json.loads(schedule_bytes)
    expected = {row["episode_id"]: row for row in schedule["episodes"]}
    digest = hashlib.sha256(schedule_bytes).hexdigest()
    indexed = {role: {} for role in ("base", "teacher", "student")}
    generation = {}
    depth_protocol = None
    for job in manifest["jobs"]:
        if job["kind"] != "eval":
            continue
        result = json.loads(Path(job["output"]).read_text())
        role = job["role"]
        expected_residual = manifest["teacher_checkpoint"] if role == "teacher" else manifest["student_checkpoint"]
        assert result["blind_checkpoint"] == manifest["blind_checkpoint"]
        assert result["residual_checkpoint"] == expected_residual
        assert result["schedule_sha256"] == digest
        assert result["policy"] == ("base" if role == "base" else "residual")
        assert result["action_inverse_max_error"] <= 1e-5
        assert result["terrain"] == job["terrain"] and result["variant_start"] == job["start"]
        assert result["variant_count"] == 8 and len(result["episodes"]) == 128
        if depth_protocol is None:
            depth_protocol = result["depth_protocol"]
        assert depth_protocol == result["depth_protocol"]
        key = (job["terrain"], job["start"])
        contract = (result["terrain_seed"], result["variant_count"])
        if key in generation:
            assert generation[key] == contract
        generation[key] = contract
        for row in result["episodes"]:
            eid = row["episode_id"]
            assert eid not in indexed[role]
            for field, value in expected[eid].items():
                assert row[field] == value, (eid, field)
            indexed[role][eid] = row
    for role, rows in indexed.items():
        assert rows.keys() == expected.keys(), role
    max_initial_error = 0.0
    for eid in expected:
        base = indexed["base"][eid]
        for role in ("teacher", "student"):
            for field in ("initial_xy_relative_m", "initial_root_state", "initial_joint_state"):
                lhs, rhs = base[field], indexed[role][eid][field]
                error = max(abs(a - b) for a, b in zip(lhs, rhs))
                max_initial_error = max(max_initial_error, error)
                assert error < 1e-5, (role, eid, field, error)
    rows = {role: [items[eid] for eid in expected] for role, items in indexed.items()}
    report = {"schedule_sha256": digest, "episodes_per_policy": len(expected),
              "depth_protocol": depth_protocol, "max_initial_state_error": max_initial_error,
              "policies": {}, "paired": {}}
    for role, items in rows.items():
        report["policies"][role] = {
            "overall": summarize(items),
            "nonflat": summarize([r for r in items if r["terrain"] != "flat"]),
            "by_terrain": {t: summarize([r for r in items if r["terrain"] == t]) for t in schedule["terrains"]},
            "by_speed_bin": {b: summarize([r for r in items if r["speed_bin"] == b]) for b, _ in schedule["speed_bins"]},
            "by_level": {str(l): summarize([r for r in items if r["terrain_level"] == l]) for l in schedule["levels"]},
            "by_terrain_speed_bin": {t: {b: summarize([r for r in items if r["terrain"] == t and r["speed_bin"] == b]) for b, _ in schedule["speed_bins"]} for t in schedule["terrains"]},
        }
    for first, second in (("base", "teacher"), ("base", "student"), ("teacher", "student")):
        report["paired"][f"{second}_minus_{first}"] = {
            "counts": paired(rows[first], rows[second]),
            "geometry_bootstrap": paired_geometry_bootstrap(rows[first], rows[second]),
        }
    merged = args.root / "merged"
    merged.mkdir(exist_ok=True)
    (merged / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["n", "traversal_rate", "survival_rate", "speed_mae_m_s", "stance_support_fraction",
              "stance_slip_speed_m_s", "short_recontacts_per_touchdown", "roll_rms_deg", "pitch_rms_deg"]
    with (merged / "comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=["policy", "terrain", *fields])
        writer.writeheader()
        for role, stats in report["policies"].items():
            for terrain, values in {"overall": stats["overall"], "nonflat": stats["nonflat"], **stats["by_terrain"]}.items():
                writer.writerow({"policy": role, "terrain": terrain, **{f: values[f] for f in fields}})
    lines = ["# Blind-backbone zero-shot comparison", "", f"{len(expected):,} paired episodes per policy; identical initial root/joint states (max error {max_initial_error:g}).", "",
             "| Policy | Traversal % | Survival % | Speed MAE m/s | Stance support | Slip m/s | Short recontacts/TD |", "|---|---:|---:|---:|---:|---:|---:|"]
    for role, stats in report["policies"].items():
        s = stats["overall"]
        lines.append(f"| {role} | {s['traversal_rate']*100:.2f} | {s['survival_rate']*100:.2f} | {s['speed_mae_m_s']:.4f} | {s['stance_support_fraction']:.4f} | {s['stance_slip_speed_m_s']:.4f} | {s['short_recontacts_per_touchdown']:.4f} |")
    lines += ["", "Teacher uses the previous privileged height-map NoHRef ActionDynamics residual; Student uses the new NoHRef depth residual. All policies use blind model_9999 as the base and the same 25 Hz depth sensor pipeline. This compares trained residual systems with different supervision and sensing; it does not isolate architecture alone."]
    (merged / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Validate and merge motion or paired velocity-bin evaluation results.",
        add_help=False,
    )
    parser.add_argument("command", choices=("motion", "locomotion", "locomotion-comparison"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    if argv[0].startswith("-"):
        argv.insert(0, "motion")
    args, remaining = parser.parse_known_args(argv)
    handlers = {"motion": motion_main, "locomotion": locomotion_main, "locomotion-comparison": locomotion_comparison_main}
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
