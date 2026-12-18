"""Prepare evaluation batches, complete-motion schedules or velocity bins."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import hashlib
import json
import shlex
from pathlib import Path
import joblib
import numpy as np


def _q(value: str | Path) -> str:
    return shlex.quote(str(value))


def prepare_batched_eval(
    schedule: Path, *, batch_size: int, out_dir: Path | None = None, repo_root: Path | None = None
) -> tuple[Path, Path]:
    """Write schedule shards, a manifest, and an executable runner.

    Returns ``(manifest_path, runner_path)``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    schedule = schedule.resolve()
    raw = schedule.read_bytes()
    payload = json.loads(raw)
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("schedule must contain a non-empty episodes list")
    episode_ids = [str(e["episode_id"]) for e in episodes]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("schedule episode_id values must be unique")
    terrain_pack = str(payload.get("terrain_pack", "pecp")).strip().lower()
    horizon_mode = str(payload.get("evaluation_horizon_mode", "scheduled_window"))
    if horizon_mode not in {"scheduled_window", "full_motion_clip"}:
        raise ValueError(f"Unsupported evaluation_horizon_mode: {horizon_mode}")
    if terrain_pack not in ("pecp", "train", "unseen", "unseen_terrain"):
        raise ValueError(
            f"Unsupported schedule terrain_pack {terrain_pack!r}; expected pecp/train/unseen/unseen_terrain"
        )
    repo_root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    out_dir = (out_dir or schedule.parent / f"{schedule.stem}_batches_{batch_size}").resolve()
    shards_dir = out_dir / "schedules"
    shards_dir.mkdir(parents=True, exist_ok=True)
    batches: list[dict] = []
    for index, start in enumerate(range(0, len(episodes), batch_size), start=1):
        chunk = episodes[start : start + batch_size]
        name = f"batch_{index:04d}"
        shard_path = shards_dir / f"{name}.json"
        shard_payload = dict(payload)
        shard_payload["description"] = (
            f"Batch {index} of deterministic schedule {schedule.name}; episode definitions are unchanged."
        )
        shard_payload["batch"] = {
            "index": index,
            "start": start,
            "count": len(chunk),
            "source_schedule": str(schedule),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
        }
        shard_payload["episodes"] = chunk
        shard_path.write_text(json.dumps(shard_payload, indent=2, ensure_ascii=False) + "\n")
        batches.append(
            {
                "name": name,
                "index": index,
                "start": start,
                "count": len(chunk),
                "schedule": str(shard_path),
                "episode_ids": [str(e["episode_id"]) for e in chunk],
                "unique_motion_count": len({str(e["motion_key"]) for e in chunk}),
            }
        )
    manifest = {
        "version": 1,
        "source_schedule": str(schedule),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "episode_count": len(episodes),
        "batch_size": batch_size,
        "batch_count": len(batches),
        "evaluation_horizon_mode": horizon_mode,
        "batches": batches,
    }
    manifest_path = out_dir / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    default_max_load = max(int(batch_size), max((int(b["unique_motion_count"]) for b in batches)))
    merge_script = repo_root / "scripts/perceptive_sonic/merge_eval_batches.py"
    eval_script = repo_root / "scripts/perceptive_sonic/eval_teacher_general.py"
    activate_script = repo_root / "scripts/activate_oppo_grail_env.sh"
    lines = [
        "#!/usr/bin/env bash",
        "# Generated file: one fresh Isaac process per schedule batch.",
        "set -euo pipefail",
        f"ROOT={_q(repo_root)}",
        f"MANIFEST={_q(manifest_path)}",
        'CKPT="${CKPT:?set CKPT=/path/to/model.pt}"',
        'TASK="${TASK:-Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1}"',
        'GPU="${GPU:-0}"',
        f'MAX_LOAD_MOTIONS="${{MAX_LOAD_MOTIONS:-{default_max_load}}}"',
        'FULL_METRICS="${FULL_METRICS:-1}"',
        f'''FULL_MOTION_CLIP="${{FULL_MOTION_CLIP:-{(1 if horizon_mode == "full_motion_clip" else 0)}}}"''',
        'ZERO_RESIDUAL_JOINTS="${ZERO_RESIDUAL_JOINTS:-}"',
        'DELTA_A_SEQ="${DELTA_A_SEQ:-0}"',
        'SONIC_OFFSET_DIAG="${SONIC_OFFSET_DIAG:-0}"',
        f'TERRAIN_PACK="${{TERRAIN_PACK:-{terrain_pack}}}"',
        f'MOTION_LIB="${{PERCEPTIVE_SONIC_MOTION_LIBS:-{repo_root}/.cache/perceptive_sonic_motion_lib_loco}}"',
        'SMPL_MOTION_LIB="${PERCEPTIVE_SONIC_SMPL_MOTION_LIBS:-}"',
        'MOTION_ENCODER="${PERCEPTIVE_SONIC_MOTION_ENCODER:-}"',
        'STAMP="$(date +%Y%m%d_%H%M%S)"',
        'OUT_ROOT="${OUT_ROOT:-$(dirname "${CKPT}")/evals/batched_' + schedule.stem + '_${STAMP}}"',
        'mkdir -p "${OUT_ROOT}/logs"',
        'cd "${ROOT}"',
        "# Use the caller's activated environment; optionally activate explicitly.",
        'if [[ -n "${EVAL_CONDA_SH:-}" ]]; then source "${EVAL_CONDA_SH}"; conda activate "${EVAL_CONDA_ENV:-sonic}"; fi',
        f"source {_q(activate_script)}",
        'export CUDA_VISIBLE_DEVICES="${GPU}"',
        'export PERCEPTIVE_SONIC_MOTION_LIBS="${MOTION_LIB}"',
        'if [[ -n "${SMPL_MOTION_LIB}" ]]; then export PERCEPTIVE_SONIC_SMPL_MOTION_LIBS="${SMPL_MOTION_LIB}"; fi',
        'if [[ -n "${MOTION_ENCODER}" ]]; then export PERCEPTIVE_SONIC_MOTION_ENCODER="${MOTION_ENCODER}"; fi',
        'echo "[batched-eval] batches='
        + str(len(batches))
        + " episodes="
        + str(len(episodes))
        + ' GPU=${GPU} out=${OUT_ROOT} encoder=${PERCEPTIVE_SONIC_MOTION_ENCODER:-<auto>}"',
        "",
    ]
    for batch in batches:
        name = batch["name"]
        count = int(batch["count"])
        shard = batch["schedule"]
        lines.extend(
            [
                f'BATCH_OUT="${{OUT_ROOT}}/{name}"',
                f'if python {_q(merge_script)} --manifest "${{MANIFEST}}" --batch-root "${{OUT_ROOT}}" --check-batch {name} --checkpoint "${{CKPT}}" >/dev/null 2>&1; then',
                f'  echo "[batched-eval] skip {name}: {count}/{count} verified rows complete"',
                "else",
                f'  echo "[batched-eval] run {name}: {count} envs"',
                "  CMD=(python " + _q(eval_script) + " --mode eval",
                '    --task "${TASK}"',
                '    --checkpoint "${CKPT}"',
                f"    --schedule {_q(shard)}",
                f"    --num_envs {count}",
                '    --max_num_load_motions "${MAX_LOAD_MOTIONS}"',
                '    --out_dir "${BATCH_OUT}"',
                '    --terrain_pack "${TERRAIN_PACK}"',
                "    --headless)",
                '  if [[ "${FULL_METRICS}" == "1" ]]; then CMD+=(--full_metrics); fi',
                '  if [[ "${FULL_MOTION_CLIP}" == "1" ]]; then CMD+=(--full_motion_clip); fi',
                '  if [[ -n "${ZERO_RESIDUAL_JOINTS}" ]]; then CMD+=(--zero_residual_joints "${ZERO_RESIDUAL_JOINTS}"); fi',
                '  if [[ "${DELTA_A_SEQ:-0}" == "1" ]]; then CMD+=(--delta_a_consistency); fi',
                '  if [[ "${SONIC_OFFSET_DIAG:-0}" == "1" ]]; then CMD+=(--sonic_offset_diag); fi',
                '  if [[ -n "${MAX_STEPS:-}" ]]; then CMD+=(--max_steps "${MAX_STEPS}"); fi',
                '  if [[ "${STOCHASTIC:-0}" == "1" ]]; then CMD+=(--stochastic); fi',
                f'  "${{CMD[@]}}" 2>&1 | tee "${{OUT_ROOT}}/logs/{name}.log"',
                "  python "
                + _q(merge_script)
                + f' --manifest "${{MANIFEST}}" --batch-root "${{OUT_ROOT}}" --check-batch {name} --checkpoint "${{CKPT}}"',
                "fi",
                "",
            ]
        )
    lines.extend(
        [
            "python "
            + _q(merge_script)
            + ' --manifest "${MANIFEST}" --batch-root "${OUT_ROOT}" --out-dir "${OUT_ROOT}/merged"',
            'echo "[batched-eval] complete: ${OUT_ROOT}/merged"',
        ]
    )
    runner_path = out_dir / "run_eval_batches.sh"
    runner_path.write_text("\n".join(lines) + "\n")
    runner_path.chmod(493)
    return (manifest_path, runner_path)


def split_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    manifest, runner = prepare_batched_eval(
        args.schedule, batch_size=args.batch_size, out_dir=args.out_dir
    )
    print(f"[batched-eval] manifest: {manifest}")
    print(f"[batched-eval] runner:   {runner}")


def motion_metadata(path: Path) -> dict:
    data = joblib.load(path)
    if "root_trans_offset" not in data:
        if len(data) != 1:
            raise ValueError(f"Expected one motion in {path}")
        data = next(iter(data.values()))
    pos = np.asarray(data["root_trans_offset"])
    fps = float(np.asarray(data["fps"]).reshape(()))
    if (
        pos.ndim != 2
        or pos.shape[1] < 2
        or len(pos) < 2
        or (fps <= 0)
        or (not np.isfinite(pos).all())
    ):
        raise ValueError(f"Invalid root trajectory or fps: {path}")
    return {
        "duration_s": (len(pos) - 1) / fps,
        "root_xy_max_abs_from_start_m": float(np.abs(pos[:, :2] - pos[0, :2]).max()),
        "source_frames": len(pos),
        "source_fps": fps,
    }


def build(source: Path, motion_root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    raw = source.read_bytes()
    payload = json.loads(raw)
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Source schedule has no episodes")
    ids = [e["episode_id"] for e in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source episode IDs")
    keys = {str(e["motion_key"]) for e in episodes}
    info = {key: motion_metadata(motion_root / f"{key}.pkl") for key in sorted(keys)}
    indexed = list(enumerate(episodes))
    indexed.sort(key=lambda item: (info[str(item[1]["motion_key"])]["duration_s"], item[0]))
    reordered = [episode for _, episode in indexed]
    if {e["episode_id"] for e in reordered} != set(ids) or len(reordered) != len(episodes):
        raise AssertionError("Reordering changed episode membership")
    seconds = np.array([info[str(e["motion_key"])]["duration_s"] for e in reordered])
    excursions = np.array(
        [info[str(e["motion_key"])]["root_xy_max_abs_from_start_m"] for e in reordered]
    )
    out = {
        **{key: value for key, value in payload.items() if key != "episodes"},
        "description": "Full motion clips: exact source episode set, sorted by source duration; no clip selection or truncation.",
        "source_schedule": str(source.resolve()),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "evaluation_horizon_mode": "full_motion_clip",
        "episode_order": "source motion duration ascending, source order for ties",
        "episodes": reordered,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    stats = {
        "source_schedule": str(source.resolve()),
        "source_sha256": out["source_sha256"],
        "output_schedule": str(output.resolve()),
        "episode_count": len(episodes),
        "unique_motion_count": len(keys),
        "episode_ids_identical_as_set": True,
        "duration_s_percentiles_episode_weighted": {
            name: float(np.percentile(seconds, pct))
            for name, pct in (("min", 0), ("median", 50), ("p90", 90), ("p95", 95), ("max", 100))
        },
        "source_xy_excursion_gt_4m_episodes": int((excursions > 4.0).sum()),
        "source_xy_excursion_gt_4m_fraction": float((excursions > 4.0).mean()),
        "reference_boundary_caveat": "10x10 m square tile: >4m excursion is a conservative start-tile departure warning; long-strip terrain has different bounds.",
        "motion_root": str(motion_root.resolve()),
        "motion_metadata": info,
    }
    output.with_name(output.stem + "_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def fullclip_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--motion-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    stats = build(args.source, args.motion_root, args.output)
    print(
        f"wrote {stats['episode_count']} original episodes ({stats['unique_motion_count']} motions)"
    )
    print(f"source XY excursion >4m: {stats['source_xy_excursion_gt_4m_episodes']} episodes")


TERRAINS = (
    "flat",
    "pyramid_stairs",
    "inverse_pyramid_stairs",
    "random_pyramid_stairs",
    "random_inverse_pyramid_stairs",
    "discrete_obstacles",
    "random_grid",
    "rough",
    "rough_pyramid_slope",
    "long_stair_course",
    "long_slope_course",
)
LEVELS = (2, 5, 8, 11)
SPEED_BINS = (("0p2_0p4", 0.3), ("0p4_0p6", 0.5), ("0p6_0p8", 0.7), ("0p8_1p0", 0.9))


def locomotion_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=16)
    args = parser.parse_args(argv)
    if args.variants < 1:
        raise ValueError("variants must be positive")
    episodes = [
        {
            "episode_id": f"{terrain}_L{level}_v{bin_name}_g{variant:02d}",
            "terrain": terrain,
            "terrain_level": level,
            "geometry_variant": variant,
            "speed_bin": bin_name,
            "command_vx_m_s": speed,
        }
        for terrain in TERRAINS
        for level in LEVELS
        for variant in range(args.variants)
        for bin_name, speed in SPEED_BINS
    ]
    payload = {
        "version": 1,
        "seed": 42,
        "terrains": TERRAINS,
        "levels": LEVELS,
        "speed_bins": SPEED_BINS,
        "geometry_variants_per_cell": args.variants,
        "target_progress_m": 4.0,
        "deadline_margin_s": 2.0,
        "speed_command_frame": "robot body",
        "lateral_command_m_s": 0.0,
        "yaw_command_rad_s": 0.0,
        "episodes": episodes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    args.output.write_text(data)
    print(
        f"episodes={len(episodes)} schedule_sha256={hashlib.sha256(data.encode()).hexdigest()} out={args.output}"
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Prepare evaluation batches, complete-motion schedules or velocity bins.",
        add_help=False,
    )
    parser.add_argument("command", choices=("split", "fullclip", "locomotion"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {"split": split_main, "fullclip": fullclip_main, "locomotion": locomotion_main}
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
