"""Evaluate TriView or frozen SONIC on the fixed test schedule in Newton."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triview.evaluation.results import aggregate
from triview.evaluation.schedule import SCHEDULE_SHA256, check_library, load_schedule


def parse_args():
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--checkpoint", type=Path, help="TriView model_*.pt")
    policy.add_argument("--sonic", action="store_true", help="Run the frozen base without residuals")
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument(
        "--window", action="store_true", help="Cap episodes at 300 steps instead of full clips"
    )
    horizon.add_argument("--max-steps", type=int, help="Cap each clip at this many control steps")
    parser.add_argument("--smoke", action="store_true", help="Check two clips across all 11 terrains")
    parser.add_argument("--value-step",choices=("bounded","fixed"),help="v1.12–v1.15 Q ascent with a 0.01 RMS cap")
    parser.add_argument("--no-value-check",action="store_true",help="Ablation without predicted gain rejection")
    parser.add_argument("--reward-step", type=float, default=0., help="v1.11 one-step Reward Head ascent, RMS action units")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed batches")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion-root", type=Path, default=ROOT / ".local/motion_library_v9/test")
    parser.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    parser.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/sonic_release_g1.pt")
    parser.add_argument("--native-asset-cache", type=Path, default=ROOT / ".cache/scene")
    add_launcher_args(parser)
    parser.set_defaults(visualizer="none", headless=True)
    args = parser.parse_args()
    if not math.isfinite(args.reward_step) or args.reward_step < 0 or (args.reward_step and not args.checkpoint):
        parser.error("--reward-step requires a checkpoint and a finite nonnegative RMS step")
    if args.value_step and (not args.checkpoint or args.reward_step):
        parser.error("--value-step requires a v1.12–v1.15 checkpoint without --reward-step")
    if args.no_value_check and not args.value_step:
        parser.error("--no-value-check requires --value-step")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.resume and not (args.output / "batches").is_dir():
        parser.error("No evaluation batches to resume")
    if (args.output / ("smoke" if args.smoke else "merged") / "summary.json").exists():
        parser.error("This evaluation is already complete")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory for each measurement")
    return args


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_batch(path, specs, limits, metadata):
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row, spec, quota in zip(rows, specs, limits, strict=True):
        expected = dict(metadata, episode_id=spec["episode_id"], executed_step_quota=quota)
        # csv.DictWriter serializes None (e.g. uncalibrated value_ref) as an empty field.
        if any(row.get(k) != ("" if v is None else str(v)) for k, v in expected.items()):
            raise ValueError(f"Incompatible episode or evaluation settings in {path}")
        # Older completed batches predate the action-rate diagnostic.
        row.setdefault("mean_action_rate_l2", "")
        steps = float(row["steps"])
        if not 0 < steps <= quota or (steps < quota and not int(row["hard_fail"])):
            raise ValueError(f"Incomplete rollout in {path}")
    return rows


def report(output, specs, rows, metadata, smoke):
    if [r["episode_id"] for r in rows] != [r["episode_id"] for r in specs]:
        raise ValueError("Missing or out-of-order evaluation results")
    if not smoke and len(rows) != 20758:
        raise ValueError("Incomplete evaluation")
    summary = aggregate(rows)
    summary.update(metadata, complete=not smoke)
    if metadata.get("policy_action") == "sensor_value_ascent":
        # The CSV stores the simulator's FP32 step counter. Reset actions are never corrected.
        count = sum(max(float(row["steps"]) - 1, 0) for row in rows)
        summary["value_eligible_steps"] = int(count)
        for key in ("accepted", "predicted_gain", "rms"):
            total = sum(float(row[f"value_{key}_sum"]) for row in rows)
            summary[f"value_{key}"] = total / max(count, 1)
    path = output / ("smoke" if smoke else "merged")
    path.mkdir(exist_ok=True)
    write_rows(path / "episodes.csv", rows)
    temp = path / "summary.tmp"
    temp.write_text(json.dumps(finite_json(summary), indent=2, allow_nan=False) + "\n")
    temp.replace(path / "summary.json")
    print(f"[eval] {path}  n={len(rows)}  success={summary['overall']['success_rate']:.2%}", flush=True)


def main():
    args = parse_args()
    specs = load_schedule(args.window, max_steps=args.max_steps)
    if args.smoke:
        smoke_keys = {"jog_ff_loop_180_R_004__A358", "inj_torso_walk_180_R_001__A121_M"}
        specs = [row for row in specs if row["motion_key"] in smoke_keys]
    keys = check_library(args.motion_root, specs)
    n = min(len(specs), args.batch_size)
    sys.path.insert(0, str(args.sonic_root))
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import instantiate
    from gear_sonic.trl.utils import torch_transform as qops
    from scripts.export import load_controller
    from triview.evaluation.newton import EvaluationEnv, ScheduledMotions
    from triview.evaluation.terrains import evaluation_terrain
    from triview.sim.backend.scene import make_native_scene_cfg, make_native_sim_cfg, original_sonic_robot_cfg
    from triview.sim.bridge.snapshot import fingerprint_terrain_mesh
    from triview.training.policy import FrozenSonicBase

    device = args.device or "cuda:0"
    base = controller = None
    external_only = False
    if args.sonic:
        base = FrozenSonicBase(args.sonic_base).to(device).eval()
    else:
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
        controller = load_controller(saved, args.sonic_base).to(device).eval()
        from triview.rssm.contact_decoder import LAYOUT
        external_only = saved["metadata"].get("dynamics_config", {}).get("contact_layout") == LAYOUT["contact_layout"]
        if args.reward_step:
            from triview.evaluation.reward_step import CorrectedController
            if saved["metadata"]["runner_version"] != 11:
                raise ValueError("Reward Head intervention requires v1.11")
            controller = CorrectedController(controller, args.reward_step)
        if args.value_step:
            from triview.evaluation.value_step import corrected
            controller = corrected(saved,controller,fixed=args.value_step=="fixed",check=not args.no_value_check)
        del saved
    batches = args.output / "batches"
    batches.mkdir(parents=True, exist_ok=args.resume)
    with (args.checkpoint or args.sonic_base).open("rb") as stream:
        checkpoint_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = dict(
        task="TriView-G1",
        checkpoint_sha256=checkpoint_digest,
        schedule_sha256=SCHEDULE_SHA256,
        batch_size=n,
        episode_count=len(specs),
        checkpoint=str((args.checkpoint or args.sonic_base).resolve()),
        policy_action="sonic" if args.sonic else "deterministic_mean",
        evaluation_horizon_mode="scheduled_window" if args.window else "full_motion_clip",
    )
    if args.reward_step:
        metadata.update(policy_action="sensor_reward_ascent", reward_step_rms=args.reward_step)
    if args.value_step or hasattr(controller, "adapter"):
        metadata.update(controller.settings())
    if args.max_steps is not None:
        metadata.update(evaluation_horizon_mode="capped_clip", max_steps=args.max_steps)
    print(f"[eval] {metadata}  episodes={len(specs)}  motions={len(keys)}  batch={n}", flush=True)
    bank = ScheduledMotions(args.motion_root, args.sonic_root, keys, num_envs=n, device=device)
    robot, provenance = original_sonic_robot_cfg(args.sonic_root, args.native_asset_cache)
    cfg = make_native_scene_cfg(robot, num_envs=n, full_terrain=True)
    cfg.terrain.terrain_generator = evaluation_terrain()
    sim_cfg = make_native_sim_cfg(device, args)
    rows = []
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        scene = instantiate(cfg)
        sim.reset()
        scene.update(0.005)
        for start in range(0, len(specs), n):
            batch = specs[start : start + n]
            limits = bank.pin(scene, batch + [batch[-1]] * (n - len(batch)), args.window or args.max_steps is not None)
            if start == 0:
                env = EvaluationEnv(scene, sim, robot, None, quaternion_ops=qops, motion_bank=bank)
                if external_only:
                    from triview.sim.backend.wrench import BodyRecorder
                    feet = env.reward_manager.get_term_cfg("foot_slip").params["sensor_cfg"].body_ids
                    undesired = env.reward_manager.get_term_cfg("undesired_contacts").params["sensor_cfg"].body_ids
                    env.wrench_recorder = BodyRecorder(env, feet, undesired, external_only=True)
                    metadata["contact_scope"] = "external"
                if controller is not None and getattr(controller.sensor, "visual", None) is not None:
                    from triview.sim.terrain.student_depth import StudentDepth
                    env.student = StudentDepth(env.camera.query, env.body.body_names, provenance["urdf"])
                    metadata["depth_input_condition"] = "student_dagger_v1"
                metadata["mesh_sha256"] = fingerprint_terrain_mesh(env.geometry_query)
            path = batches / f"batch_{start // n:04d}.csv"
            if not (args.resume and path.exists()):
                if start:
                    env.reset(torch.arange(n, device=device))
                if hasattr(env, "student"):
                    # A resumed run may skip earlier batches and their sensor draws.
                    torch.cuda.manual_seed(42 + start)
                result = env.evaluate(batch, limits, controller, base, metadata)
                if external_only:
                    env.wrench_recorder.groups.check()
                write_rows(path, result)
            rows.extend(read_batch(path, batch, limits[: len(batch)].tolist(), metadata))
            print(f"[eval] {len(rows)}/{len(specs)}  steps={int(limits.max())}", flush=True)
        report(args.output, specs, rows, metadata, args.smoke)


if __name__ == "__main__":
    main()
