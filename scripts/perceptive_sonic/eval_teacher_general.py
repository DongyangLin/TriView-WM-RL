"""General Teacher evaluation CLI (deterministic mean by default).

Shared episode identity across checkpoints:
  motion key + start phase, terrain type/level, and seed.
Policy actions = deterministic **mean** residual→joint, or ``--stochastic``
sampling from ``N(μ,σ)`` then residual→joint (for σ-vs-mean diagnostics).

Examples::

    # 1) write shared schedule (no Isaac needed)
    python scripts/perceptive_sonic/eval_teacher_general.py --mode write_schedule \\
      --motion_keys_file logs/tmux/record_r2_r3_motion_keys_seed42.txt \\
      --held_out_motion_keys_file logs/tmux/record_r2_r3_motion_keys_seed42.txt \\
      --schedule_out logs/evals/schedules/r2_r3_compare_seed42.json \\
      --terrains pyramid_stairs,inverse_pyramid_stairs,random_grid,gaps \\
      --levels_train 3,4 --levels_hard 5,6 --seed 42

    # Unseen random-rise stairs (eval later with --terrain_pack unseen)
    python scripts/perceptive_sonic/eval_teacher_general.py --mode write_schedule \\
      --motion_keys_file ... --held_out_motion_keys_file ... \\
      --schedule_out logs/evals/schedules/unseen_random_stairs_seed42.json \\
      --terrains random_pyramid_stairs,random_inverse_pyramid_stairs \\
      --levels_train 3,4 --levels_hard 5,6 --seed 42

    # 2) eval one ckpt (R2 / R3 / … reuse the same schedule JSON)
    export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
    python scripts/perceptive_sonic/eval_teacher_general.py --mode eval \\
      --task Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1 \\
      --checkpoint .../model_29880.pt \\
      --schedule logs/evals/schedules/r2_r3_compare_seed42.json \\
      --num_envs 256 --headless

Metrics (see out_dir/NOTES.md for deferred items):
success(progress∧no-hard-term∧no-long-stall), stall rates, path fidelity,
  termination breakdown, tracking raw errors, terrain adaptation proxies,
  SONIC Table 4 14-link MPJPE-L / velocity / acceleration distances,
  split tables (train_like / unseen_motion / unseen_terrain / cross_combo).
"""

from __future__ import annotations
import argparse
import pathlib
import sys
from collections import defaultdict
import json
import os
import subprocess

_DEFAULT_MODES = "normal,top_mask,random_mask,uniform_attn,no_terrain"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="General Teacher eval (mean or stochastic Δa).")
    p.add_argument("--mode", choices=("write_schedule", "eval", "attention"), default="eval")
    p.add_argument("--task", default="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1")
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--prediction_metrics", action="store_true", help="Audit ActionDynamics one-step predictions against exact labels and persistence.")
    p.add_argument("--disable_fabric", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument(
        "--stochastic",
        action="store_true",
        default=False,
        help="Sample residual from N(μ,σ) then map to joints (default: deterministic mean).",
    )
    p.add_argument(
        "--control_intent_mode",
        choices=("normal", "zero", "permuted"),
        default="normal",
        help="Teacher-only causal intervention on the actor's control_intent: normal leaves it intact; zero removes it; permuted applies a deterministic cyclic batch permutation. Reward, critic and terrain targets remain unchanged.",
    )
    p.add_argument(
        "--profile_steps",
        type=int,
        default=0,
        help="Synchronize CUDA and print policy/env/observation/metric timings for the first N steps.",
    )
    p.add_argument("--schedule", type=str, default=None)
    p.add_argument(
        "--full_motion_clip",
        action="store_true",
        default=False,
        help="Run each scheduled motion from its pinned start to its last safe control step, ignoring the short episode_steps cap. Cannot be combined with --max_steps.",
    )
    p.add_argument(
        "--zero_residual_joints",
        default="",
        help="Eval-only comma-separated G1 policy joints forced back to frozen SONIC.",
    )
    p.add_argument("--schedule_out", type=str, default=None)
    p.add_argument(
        "--batch_size",
        type=int,
        default=1024,
        help="In write_schedule mode, also generate a one-process-per-batch runner.",
    )
    p.add_argument("--motion_keys_file", type=str, default=None)
    p.add_argument("--held_out_motion_keys_file", type=str, default=None)
    p.add_argument("--terrains", default="pyramid_stairs,inverse_pyramid_stairs,random_grid,gaps")
    p.add_argument(
        "--terrain_pack",
        default="pecp",
        choices=("pecp", "unseen"),
        help="Eval mesh: pecp=train uniform stairs; unseen=PECP + random-rise stairs.",
    )
    p.add_argument("--levels_train", default="3,4")
    p.add_argument("--levels_hard", default="5,6")
    p.add_argument("--start_phases", default="0")
    p.add_argument(
        "--episode_steps",
        type=int,
        default=500,
        help="Fixed control-step horizon written into every new schedule episode.",
    )
    p.add_argument("--progress_success", type=float, default=0.75)
    p.add_argument("--stall_max_s", type=float, default=1.0)
    p.add_argument(
        "--behavior-metrics",
        "--behavior_metrics",
        dest="behavior_metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Contact/anticipation diagnostics via mesh queries (default on; extra runtime cost).",
    )
    p.add_argument(
        "--full_metrics",
        action="store_true",
        default=False,
        help="Also compute foot-scanner support/clearance/slip (slower).",
    )
    p.add_argument(
        "--delta_a_consistency",
        action="store_true",
        default=False,
        help="Per-episode Δa flight coherence (C1, R_coherence, Δp_cmd). Canonical V6 seq test.",
    )
    p.add_argument(
        "--sonic_offset_diag",
        action="store_true",
        default=False,
        help="Also FK Teacher vs SONIC sole XYZ each step (root-local). Cheap joint offsets always log; enable this for flat high-step diagnosis.",
    )
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--max_num_load_motions", type=int, default=None)
    p.add_argument(
        "--obstacle_probe",
        default="",
        choices=("", "discrete", "historical_boxes", "revised_boxes"),
        help="Eval-only single-type square diagnostic; not formal v8 mesh.",
    )
    p.add_argument(
        "--modes", default=_DEFAULT_MODES, help="Comma-separated CrossAttn ablation modes."
    )
    p.add_argument("--attn_topk", type=int, default=4)
    p.add_argument(
        "--cross_attn_diag",
        action="store_true",
        default=os.environ.get("PERCEPTIVE_SONIC_ATTENTION_DIAGNOSTICS", "0").lower()
        in ("1", "true", "yes"),
        help="Record H_attn / centroid / ROI mass → cross_attn_summary.json.",
    )
    p.add_argument("--attn_roi_half_x", type=float, default=0.3)
    p.add_argument("--attn_roi_half_y", type=float, default=0.2)
    p.add_argument("--attn_roi_forward", type=float, default=0.4)
    p.add_argument(
        "--diag_on_modes",
        default="normal",
        help="Modes that enable attention-stat logging (default: normal).",
    )
    p.add_argument("--_worker_mode", default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--attn_ablation_mode",
        choices=("normal", "top_mask", "random_mask", "uniform_attn", "no_terrain"),
        default=os.environ.get("ATTN_MODE", "normal"),
    )
    return p


def write_schedule(args: argparse.Namespace) -> None:
    root = pathlib.Path(__file__).resolve().parents[2]
    sched_path = (
        root
        / "source"
        / "unitree_rl_lab"
        / "unitree_rl_lab"
        / "tasks"
        / "perceptive_sonic"
        / "eval"
        / "schedule.py"
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location("pecp_eval_schedule", sched_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    build_default_schedule = mod.build_default_schedule
    save_schedule = mod.save_schedule

    def _keys(path: str | None) -> list[str]:
        if not path:
            return []
        return [ln.strip() for ln in pathlib.Path(path).read_text().splitlines() if ln.strip()]

    def _ints(s: str) -> list[int]:
        return [int(x) for x in s.split(",") if x.strip() != ""]

    keys = _keys(args.motion_keys_file)
    if not keys:
        raise SystemExit("--motion_keys_file required for write_schedule")
    held = _keys(args.held_out_motion_keys_file)
    if held and set(held) == set(keys):
        held = keys[1::2]
        keys = keys[0::2]
        print(f"[schedule] split shared key file → train={len(keys)} held={len(held)}")
    terrains = [x.strip() for x in args.terrains.split(",") if x.strip()]
    specs = build_default_schedule(
        motion_keys=keys,
        terrain_names=terrains,
        levels_train_like=_ints(args.levels_train),
        levels_hard=_ints(args.levels_hard),
        held_out_motion_keys=held,
        seed=int(args.seed),
        start_phases=_ints(args.start_phases) or [0],
        episode_steps=int(args.episode_steps),
    )
    out = args.schedule_out or f"logs/evals/schedules/teacher_eval_seed{args.seed}.json"
    save_schedule(out, specs)
    from prepare_evaluations import prepare_batched_eval

    out_path = pathlib.Path(out).resolve()
    batch_manifest, batch_runner = prepare_batched_eval(
        out_path,
        batch_size=int(args.batch_size),
        out_dir=out_path.parent / f"{out_path.stem}_batches_{args.batch_size}",
        repo_root=root,
    )
    by: dict[str, int] = defaultdict(int)
    for s in specs:
        by[s.split] += 1
    print(f"[schedule] wrote {len(specs)} episodes → {out}")
    for k, v in sorted(by.items()):
        print(f"  {k}: {v}")
    print(f"[schedule] batch manifest → {batch_manifest}")
    print(f"[schedule] batch runner   → {batch_runner}")


def run_isaac_eval(args_cli: argparse.Namespace) -> None:
    import os
    from isaaclab.app import AppLauncher

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "rsl_rl"))
    import cli_args

    _kit_args(args_cli)
    app = AppLauncher(args_cli).app
    try:
        from isaaclab.utils.assets import retrieve_file_path
        from isaaclab_tasks.utils import get_checkpoint_path
        from unitree_rl_lab.tasks.perceptive_sonic.eval.run_eval import run_eval
        from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

        run_eval(
            args_cli,
            parse_env_cfg=parse_env_cfg,
            parse_rsl_rl_cfg=cli_args.parse_rsl_rl_cfg,
            retrieve_file_path=retrieve_file_path,
            get_checkpoint_path=get_checkpoint_path,
        )
    except BaseException:
        import traceback

        print("[eval] FATAL during run_eval:", flush=True)
        traceback.print_exc()
        exc_path = getattr(args_cli, "out_dir", None)
        if exc_path:
            try:
                pathlib.Path(exc_path).mkdir(parents=True, exist_ok=True)
                (pathlib.Path(exc_path) / "_fatal.txt").write_text(traceback.format_exc())
            except OSError:
                pass
        raise
    finally:
        print("[eval] closing SimulationApp…", flush=True)
        try:
            app.close()
        except BaseException:
            import traceback

            traceback.print_exc()
        print("[eval] SimulationApp close returned", flush=True)


def main() -> None:
    pre = build_parser().parse_known_args()[0]
    if pre.mode == "attention" or pre._worker_mode:
        attention_main()
        return
    if pre.mode == "write_schedule":
        write_schedule(build_parser().parse_args())
        return
    from isaaclab.app import AppLauncher

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "rsl_rl"))
    import cli_args

    parser = build_parser()
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    run_isaac_eval(args_cli)


def merge_ablation_compare(mode_dirs: dict[str, pathlib.Path]) -> dict:
    rows = []
    for mode, d in mode_dirs.items():
        sp = d / "summary.json"
        if not sp.is_file():
            rows.append({"mode": mode, "error": f"missing {sp}"})
            continue
        s = json.loads(sp.read_text())
        overall = s.get("overall", s)
        term = overall.get("termination_rates") or {}
        rows.append(
            {
                "mode": mode,
                "n": overall.get("n"),
                "success_rate": overall.get("success_rate"),
                "mean_anchor_xy_rmse": overall.get("mean_anchor_xy_rmse"),
                "term_bad_orientation_rate": term.get(
                    "bad_orientation", overall.get("term_anchor_ori_rate")
                ),
                "mean_stance_support": overall.get("mean_stance_support"),
                "mean_touchdown_support": overall.get("mean_touchdown_support"),
                "mean_swing_collision_count": overall.get("mean_swing_collision_count"),
                "mean_delta_a_norm": overall.get("mean_delta_a_norm"),
                "mean_progress_ratio": overall.get("mean_progress_ratio"),
                "hard_fail_rate": overall.get("hard_fail_rate"),
                "behavior": overall.get("behavior", {}),
            }
        )
    by = {r["mode"]: r for r in rows if "success_rate" in r}
    hint = "insufficient modes to score normal>random>top ordering"
    try:
        sn = float(by["normal"]["success_rate"])
        sr = float(by["random_mask"]["success_rate"])
        st = float(by["top_mask"]["success_rate"])
        if sn > sr > st:
            hint = "success: normal > random_mask > top_mask (supports informative attention)"
        else:
            hint = f"success ordering normal={sn:.3f} random={sr:.3f} top={st:.3f} (does not match ideal normal>random>top)"
    except (KeyError, TypeError, ValueError):
        pass
    return {"modes": rows, "evidence_hint": hint}


def _kit_args(args: argparse.Namespace) -> None:
    local = pathlib.Path(
        os.environ.get(
            "UNITREE_ISAAC_ASSET_ROOT",
            "/opt/ci/ws0001/ws_build_0001/isaac_assets_local/Assets/Isaac/5.1",
        )
    )
    if not local.exists():
        return
    root = str(local)
    args.kit_args = " ".join(
        [
            getattr(args, "kit_args", None) or "",
            f"--/persistent/isaac/asset_root/default={root}",
            f"--/persistent/isaac/asset_root/cloud={root}",
            f"--/persistent/isaac/asset_root/nvidia={root}",
        ]
    ).strip()


def run_worker(args: argparse.Namespace) -> None:
    mode = str(args._worker_mode)
    diag_modes = {m.strip() for m in str(args.diag_on_modes).split(",") if m.strip()}
    args.attn_ablation_mode = mode
    args.cross_attn_diag = bool(args.cross_attn_diag) or mode in diag_modes
    run_isaac_eval(args)


def orchestrate(args: argparse.Namespace, modes: list[str], out_root: pathlib.Path) -> None:
    """Spawn one Isaac worker process per ablation mode, then merge."""
    script = str(pathlib.Path(__file__).resolve())
    mode_dirs: dict[str, pathlib.Path] = {}
    for mode in modes:
        mode_dir = out_root / "modes" / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        mode_dirs[mode] = mode_dir
        cmd = [sys.executable, script, "--_worker_mode", mode, "--out_dir", str(mode_dir)]
        skip = {"modes", "out_dir", "_worker_mode"}
        for action in build_parser()._actions:
            dest = action.dest
            if dest in skip or dest == "help":
                continue
            val = getattr(args, dest, None)
            if val is None or val == argparse.SUPPRESS:
                continue
            opt = None
            for o in action.option_strings:
                if o.startswith("--"):
                    opt = o
                    break
            if opt is None:
                continue
            if isinstance(val, bool):
                if val:
                    cmd.append(opt)
                elif isinstance(action, argparse.BooleanOptionalAction):
                    cmd.append(next((o for o in action.option_strings if o.startswith("--no-"))))
                continue
            cmd.extend([opt, str(val)])
        for key in ("checkpoint", "load_run", "load_checkpoint", "experiment_name"):
            val = getattr(args, key, None)
            if val is None or val == "":
                continue
            flag = f"--{key}"
            if flag not in cmd:
                cmd.extend([flag, str(val)])
        for key in ("headless", "enable_cameras"):
            if bool(getattr(args, key, False)):
                flag = f"--{key}"
                if flag not in cmd:
                    cmd.append(flag)
        print(f"[cross_attn] spawn mode={mode}\n  {' '.join(cmd[:8])} …", flush=True)
        proc = subprocess.run(cmd, cwd=str(pathlib.Path(__file__).resolve().parents[2]))
        if proc.returncode != 0:
            print(f"[cross_attn] WARN mode={mode} exited {proc.returncode}", flush=True)
    compare = merge_ablation_compare(mode_dirs)
    compare_path = out_root / "ablation_compare.json"
    compare_path.write_text(json.dumps(compare, indent=2))
    print(f"[cross_attn] wrote {compare_path}", flush=True)
    print(f"[cross_attn] evidence: {compare.get('evidence_hint')}", flush=True)
    normal_attn = out_root / "modes" / "normal" / "cross_attn_summary.json"
    if normal_attn.is_file():
        (out_root / "cross_attn_summary_normal.json").write_text(normal_attn.read_text())


def attention_main() -> None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "rsl_rl"))
    import cli_args
    from isaaclab.app import AppLauncher

    parser = build_parser()
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args._worker_mode:
        run_worker(args)
        return
    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    if not modes:
        raise SystemExit("--modes is empty")
    ckpt = getattr(args, "checkpoint", None) or ""
    stamp = pathlib.Path(str(ckpt)).stem if ckpt else "ckpt"
    out_root = pathlib.Path(
        args.out_dir or f"logs/evals/cross_attn/{stamp}_seed{int(args.seed)}"
    ).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "invoke.json").write_text(
        json.dumps(
            {
                "modes": modes,
                "schedule": args.schedule,
                "checkpoint": ckpt,
                "task": args.task,
                "obstacle_probe": args.obstacle_probe,
                "attn_topk": args.attn_topk,
                "cross_attn_diag": bool(args.cross_attn_diag),
            },
            indent=2,
        )
    )
    if len(modes) == 1:
        args._worker_mode = modes[0]
        args.out_dir = str(out_root / "modes" / modes[0])
        pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        run_worker(args)
        compare = merge_ablation_compare({modes[0]: pathlib.Path(args.out_dir)})
        (out_root / "ablation_compare.json").write_text(json.dumps(compare, indent=2))
        attn = pathlib.Path(args.out_dir) / "cross_attn_summary.json"
        if attn.is_file():
            (out_root / "cross_attn_summary_normal.json").write_text(attn.read_text())
        return
    orchestrate(args, modes, out_root)


if __name__ == "__main__":
    main()
