# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Train the TriView RSSM and G1 residual policy in Newton."""
import argparse
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import random
import sys
import subprocess
from datetime import timedelta

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


from triview import compat


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="TriView-G1", help=argparse.SUPPRESS)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument(
        "--max_iterations", type=int, default=1000, help="Absolute target iteration, including on resume"
    )
    versions = parser.add_mutually_exclusive_group()
    parser.add_argument("--active-contact-regions", nargs="+", help="v1.14 Newton link names for fine contact decoding")
    versions.add_argument("--v16", action="store_true", default=None, help="v1.16 stratified terrain, response prior, progress and landing quality")
    versions.add_argument("--v15", action="store_true", default=None, help="v1.15 command-free Actor and four-step safety Q")
    versions.add_argument("--v14", action="store_true", default=None, help="v1.14 last-step impulses and ten-frame actor")
    versions.add_argument("--v13", action="store_true", default=None, help="v1.13 bounded online critic and imagined MSE")
    versions.add_argument("--v12", action="store_true", default=None, help="v1.12 full BPTT, contact impulses and sensor action value")
    versions.add_argument("--v11", action="store_true", default=None, help="v1.11 segmented Actor and calibrated Critic")
    versions.add_argument("--v10", action="store_true", default=None, help="v1.10 Depth Student camera and paired Newton supervision")
    parser.add_argument("--response-coef", type=float, help="v1.10 response weight (.1, zero for depth-only)")
    parser.add_argument("--response-epsilon", type=float, choices=(.01, .03, .05))
    parser.add_argument("--architecture", choices=("film", "v1"), default="film")
    parser.add_argument("--v1-eval", type=Path, help="Frozen V1 checkpoint for matched Newton episodes")
    parser.add_argument("--value-direction-audit",action="store_true", help="Frozen v1.12–v1.15 action-value interventions")
    parser.add_argument("--reward-direction-audit", action="store_true",
                        help="Frozen v1.11 sensor Reward Head interventions in Newton")
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument(
        "--eval-modes", nargs="+",
        choices=("base", "none", "physical", "film"),
        help="Paired Newton evaluation, including the uncorrected 'none' baseline",
    )
    parser.add_argument("--eval-film-checkpoint", type=Path)
    parser.add_argument("--v1-audit", action="store_true", help="Audit reconstruction and gradients on Newton replay")
    parser.add_argument("--v1-audit-every", type=int, default=0)
    parser.add_argument("--prefetch-motions", action="store_true", help="v1.13 CPU prefetch with an independent subset seed")
    parser.add_argument("--paired-audit-gpus", nargs="+", type=int, help="Optional spare physical GPU per rank")
    parser.add_argument("--training-paired-audit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--archive-iterations", nargs="+", type=int, default=[])
    parser.add_argument("--residual-head", choices=("absolute", "quadratic"),
                        help="V1 residual output, defaults to absolute for new runs")
    parser.add_argument("--consistency-target", choices=("action", "residual"),
                        help="Supervise future V1 actions (default) or residuals")
    parser.add_argument("--train-correction", choices=("none", "physical"),
                        help="V1 inner correction. Defaults to none for new runs, inherited on resume")
    parser.add_argument("--fork-train-correction", action="store_true",
                        help="Change V1 training correction on resume into a fresh run")
    parser.add_argument("--correction-delay", type=int, default=200)
    parser.add_argument("--correction-lr", type=float, default=.1)
    parser.add_argument("--max-update", type=float, default=.02)
    parser.add_argument("--residual-step-limit", type=float, help="V1 per-step bound (0 disables)")
    parser.add_argument("--residual-normalization-scale", type=float)
    parser.add_argument("--step-normalization-scale", type=float)
    parser.add_argument("--exploration", choices=("trajectory", "action"),
                        help="V1 Newton collection only. Default: correlated trajectory offsets")
    parser.add_argument("--exploration-rho", type=float, help="AR(1) offset correlation in [0,1), default .95")
    parser.add_argument("--nominal-coef", type=float)
    parser.add_argument("--continuity-coef", type=float, help="Quadratic head only")
    parser.add_argument("--acceleration-coef", type=float, help="Quadratic head only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--run_name", default="triview")
    parser.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    parser.add_argument(
        "--native-asset-cache",
        type=Path,
        default=ROOT / ".cache/scene",
        help="Directory containing current_g1_usd/asset_manifest.json",
    )
    parser.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/sonic_release_g1.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/triview")
    parser.add_argument("--resume", type=Path)
    terrain_args = parser.add_mutually_exclusive_group()
    terrain_args.add_argument("--full-terrain", dest="full_terrain", action="store_true")
    terrain_args.add_argument(
        "--small-terrain",
        dest="full_terrain",
        action="store_false",
        help="2x8 terrain bank for finite integration diagnostics",
    )
    parser.set_defaults(full_terrain=True)
    parser.add_argument("--max-motions", type=int, default=4096)
    parser.add_argument("--buffer_steps", type=int, default=200)
    parser.add_argument("--replay_budget_gib", type=float, default=8.0)
    parser.add_argument("--warmup_steps", type=int, help="Initial collection (v1.9/v1.10 9, legacy 64)")
    parser.add_argument("--wm_only_iters", type=int, help="WM pretraining iterations (v1.9/v1.10 0, v1.8 1000, legacy 300)")
    parser.add_argument("--utd", type=float, default=0.4)
    parser.add_argument("--wm_window", type=int, default=8)
    parser.add_argument("--wm_updates", type=int, help="WM updates per iteration (v1.9/v1.10 10, legacy 8)")
    parser.add_argument("--triview-rssm", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument(
        "--action-chunk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Predict a residual per forecast step and execute only step zero",
    )
    parser.add_argument("--unified-contact", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--fork-unified-contact",
        action="store_true",
        help="Explicitly migrate a split-wrench checkpoint to the coupled solver",
    )
    parser.add_argument("--shank-support", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--fork-shank-support",
        action="store_true",
        help="Enable terrain response on a legacy split-wrench run",
    )
    parser.add_argument(
        "--compare-shank-support",
        action="store_true",
        help="Compare frozen actor on the identical Newton trace",
    )
    parser.add_argument(
        "--fork-objective",
        action="store_true",
        help="Allow only TriView objective changes on explicit resume",
    )
    parser.add_argument("--real-value-coef", type=float)
    parser.add_argument(
        "--detach-sonic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Treat SONIC as an external reference only during actor backpropagation",
    )
    parser.add_argument("--adaptive-value", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--preimpact-coef", type=float)
    parser.add_argument(
        "--value-state-rms", type=float, help="Optional RMS threshold on normalized Critic inputs"
    )
    parser.add_argument("--imagination-guard", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--critic-huber-delta", type=float, help="TriView value regression threshold (0 for MSE)"
    )
    parser.add_argument(
        "--real-residual-coef",
        type=float,
        default=None,
        help="v1.8 to v1.10 per-step squared residual control cost (default .01), legacy Actor energy otherwise",
    )
    parser.add_argument(
        "--residual-limit",
        type=float,
        default=None,
        help="Per-joint residual bound (0 disables, default 0 for V1 and .2 for FiLM)",
    )
    parser.add_argument(
        "--chunk-consistency",
        type=float,
        help="Align future predictions with detached replans inside valid imagination",
    )
    parser.add_argument(
        "--forecast-steps", type=int, help="V1 residual steps (default 1) or FiLM prior steps (default 5)"
    )
    parser.add_argument(
        "--actor-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture TriView rollout and its VJP",
    )
    parser.add_argument("--side-envelope", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--record-wrench", action="store_true", help="Record Newton foot wrenches without changing the model"
    )
    parser.add_argument(
        "--contact-sources",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Split recorded Newton wrenches by collision partner (default on for new recordings)",
    )
    parser.add_argument(
        "--collect-contact-labels",
        type=Path,
        help="Frozen TriView checkpoint. Collect one replay only, without learning.",
    )
    parser.add_argument(
        "--fd-probe",
        choices=(
            "base",
            "ablation",
            "suite",
            "contact",
            "gradient",
            "physics",
            "impact",
            "preimpact",
            "transfer",
            "refinement",
            "random",
            "slip",
            "clearance",
            "stumble",
            "support",
            "actor",
            "wm",
            "policy",
        ),
        help="Frozen Newton directional derivative audit",
    )
    parser.add_argument("--fd-baseline", type=Path)
    parser.add_argument(
        "--save-actor-start",
        action="store_true",
        help="Save exact sensor history and motion contexts for offline FD replay",
    )
    parser.add_argument("--fd-reset-seed", type=int, default=101)
    parser.add_argument("--fd-extra-reset-seed", type=int, help="Second frozen Newton cohort for base probe")
    parser.add_argument("--fd-scale", type=float, default=0.0)
    parser.add_argument(
        "--contact-reset-seed", type=int, help="Reseed noisy frozen audits only after restoring the scene"
    )
    parser.add_argument(
        "--contact-scene-from",
        type=Path,
        help="Reuse a common curriculum and physics snapshot for frozen contact audits",
    )
    parser.add_argument(
        "--direct-wrench", action="store_true", help="Predict link wrench and normal resultant directly"
    )
    parser.add_argument(
        "--surface-normals", action="store_true", help="Use two mesh normals with --direct-wrench"
    )
    parser.add_argument(
        "--impact-timing",
        action="store_true",
        help="Enable three-source impact response and substep timing supervision",
    )
    parser.add_argument(
        "--split-wrench",
        action="store_true",
        help="TriView terrain, foot-pair and opposite-shank wrenches with source supervision",
    )
    parser.add_argument(
        "--foot-pair", action="store_true", help="Estimate equal and opposite inter-foot contact loads"
    )
    parser.add_argument(
        "--local-side", action="store_true", help="Use solver input times and local gap/speed for steep faces"
    )
    parser.add_argument(
        "--side-amplitude", type=float, help="Conditional substep impact amplitude loss coefficient"
    )
    parser.add_argument(
        "--wrench-coef", type=float, help="Substep load supervision (default 1 for direct, 0 for projected)"
    )
    parser.add_argument(
        "--view-kl",
        type=float,
        default=0.1,
        help="Relative privileged-to-sensor KL weight, 0 restores two edges",
    )
    parser.add_argument(
        "--film-delay", type=int, default=200, help="Actor-only iterations after WM warmup before joint FiLM"
    )
    parser.add_argument("--contact-adjoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--switch-guard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_hidden", type=int, nargs=3, default=(1024, 1024, 1024), help=argparse.SUPPRESS)
    parser.add_argument(
        "--wm_batch",
        type=int,
        default=None,
        help="WM windows per rank; default splits reference global batch2048 across ranks; 0 explicitly uses local num_envs",
    )
    parser.add_argument(
        "--pi_batch", type=int, help="Global Actor rollout batch (v1.10 2048, v1.9 4096, legacy 2048)"
    )
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument(
        "--force_calibration",
        type=float,
        default=0.25,
        help="Log-magnitude and 15 N threshold supervision of shared contact wrench",
    )
    parser.add_argument(
        "--event-touchdown",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use substep contact clocks and touchdown events in imagination",
    )
    parser.add_argument("--foot_velocity_coef", type=float, default=0.5)
    parser.add_argument("--contact_phase_coef", type=float, default=0.25)
    parser.add_argument("--stumble_coef", type=float, default=0.5)
    parser.add_argument(
        "--flat_identity_coef",
        type=float,
        default=0.03,
        help="Flat-ground residual energy per valid flat step for new V1 runs",
    )
    parser.add_argument(
        "--upper_waist_coef",
        type=float,
        default=0.01,
        help="Upper-body and waist residual regularization per imagined control step",
    )
    parser.add_argument("--action_noise", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr_decay_iters", type=int, default=100000)
    parser.add_argument("--motion_reload_interval", type=int, default=250)
    parser.add_argument("--checkpoint_every", type=int, default=2000)
    parser.add_argument(
        "--checkpoint_keep",
        type=int,
        default=0,
        help="Keep all checkpoints by default (0), or retain the latest N.",
    )
    parser.add_argument("--replay_device", choices=("cpu", "device"), default="device")
    parser.add_argument('--amp', choices=('none', 'bf16'), default='bf16')
    parser.add_argument('--tf32', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        '--wm-graph',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Capture local WM forward/backward on CUDA when --no-compile',
    )
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--distributed", action="store_true", help="Train one shared model using synchronized ranks"
    )
    parser.add_argument("--nproc_per_node", type=int, default=2)
    try:
        from isaaclab.app import add_launcher_args
    except ModuleNotFoundError as exc:
        if exc.name != 'isaaclab':
            raise
        if not {'-h', '--help'}.intersection(sys.argv):
            parser.error('Newton training requires Isaac Lab. See docs/setup.md.')
    else:
        add_launcher_args(parser)
    parser.set_defaults(amp="none", tf32=False, wm_graph=True, actor_graph=True, stumble_coef=None)
    args = parser.parse_args()
    if args.architecture != "v1" and any(x is not None for x in (
        args.residual_head, args.consistency_target, args.exploration, args.exploration_rho, args.residual_normalization_scale, args.step_normalization_scale
    )):
        parser.error("Residual head, exploration and normalization options require V1")
    if args.training_paired_audit and not args.v1_eval:
        parser.error("Training audit worker requires a checkpoint")
    if args.paired_audit_gpus:
        count = args.nproc_per_node if args.distributed else 1
        if len(args.paired_audit_gpus) != count or len(set(args.paired_audit_gpus)) != count or min(args.paired_audit_gpus) < 0:
            parser.error("Provide a distinct spare GPU per local rank")
    if args.train_correction is not None and (args.architecture != "v1" or args.v1_eval):
        parser.error("--train-correction requires V1 training")
    if args.fork_train_correction and (not args.resume or args.train_correction is None):
        parser.error("--fork-train-correction requires --resume and an explicit --train-correction")
    if args.value_direction_audit and (args.reward_direction_audit or not args.v1_eval or args.eval_modes or args.eval_film_checkpoint):
        parser.error("--value-direction-audit requires an exclusive --v1-eval")
    if args.reward_direction_audit and (not args.v1_eval or args.eval_modes or args.eval_film_checkpoint):
        parser.error("--reward-direction-audit requires --v1-eval without alternate controllers")
    if (args.eval_modes or args.eval_film_checkpoint) and not args.v1_eval:
        parser.error("Evaluation modes require --v1-eval")
    if args.eval_modes and (len(set(args.eval_modes)) != len(args.eval_modes) or "none" not in args.eval_modes):
        parser.error("Use unique evaluation modes including the paired baseline 'none'")
    if bool(args.eval_film_checkpoint) != ("film" in (args.eval_modes or ())):
        parser.error("Select film and provide --eval-film-checkpoint together")
    if args.v1_eval and (args.architecture != "v1" or args.distributed or args.resume or args.v1_audit
                         or not 1 <= args.eval_steps <= 1000):
        parser.error("V1 evaluation needs --architecture v1, one process, 1..1000 steps and no resume/audit")
    if args.v1_audit_every < 0 or (args.v1_eval and args.v1_audit_every):
        parser.error("Periodic audits require training and a nonnegative interval")
    if (args.v1_audit or args.v1_audit_every) and args.architecture != "v1":
        parser.error("--v1-audit requires --architecture v1")
    if args.architecture == "v1" and (args.collect_contact_labels or args.fork_objective
                                       or args.fork_shank_support or args.fork_unified_contact):
        parser.error("Legacy solver probes and checkpoint forks require --architecture film")
    if args.impact_timing:
        args.split_wrench = True
    if args.split_wrench:
        if args.contact_sources is False:
            parser.error("--split-wrench requires Newton source recording")
        args.direct_wrench = args.surface_normals = args.foot_pair = args.local_side = True
        args.contact_sources = True
    if args.side_amplitude is None:
        args.side_amplitude = 48.0 if args.impact_timing else (12.0 if args.split_wrench else 0.0)
    if args.fork_unified_contact:
        if not args.resume or args.fork_shank_support or args.unified_contact is False:
            parser.error("--fork-unified-contact needs an independent resume fork")
        args.unified_contact = True
    if args.unified_contact:
        if args.shank_support is False or args.fork_shank_support:
            parser.error("Unified contact includes shank support. Use --fork-unified-contact for migration")
        args.shank_support = True
    if args.fork_shank_support:
        if not args.resume or args.shank_support is False:
            parser.error("--fork-shank-support requires a resume and enables shank support")
        args.shank_support = True
    if args.compare_shank_support and (
        args.fd_probe != "base" or not args.split_wrench or args.shank_support
    ):
        parser.error("Paired shank audit needs a legacy split-wrench base FD probe")
    if args.fork_objective and not args.resume:
        parser.error("--fork-objective requires --resume")
    if args.fd_probe and (
        not args.collect_contact_labels
        or (args.contact_scene_from and args.fd_probe not in ("base", "ablation", "contact", "gradient"))
    ):
        parser.error(
            "FD requires --collect-contact-labels. Only base, contact, gradient and ablation may use a shared checkpoint scene"
        )
    if args.fd_extra_reset_seed is not None and (
        args.fd_probe != "base" or args.fd_extra_reset_seed == args.fd_reset_seed
    ):
        parser.error("A second reset seed requires a base probe and a distinct seed")
    if args.fd_probe == "ablation" and (
        not args.contact_scene_from
        or args.fd_baseline
        or args.fd_scale
        or args.buffer_steps != 512
        or args.replay_device != "device"
    ):
        parser.error("Ablations require a shared scene and 512 device replay steps without interventions")
    if args.fd_probe in ("impact", "preimpact", "physics") and not args.fd_baseline:
        parser.error("Impact and physics replays require --fd-baseline with matching data")
    if args.fd_probe in ("transfer", "suite", "refinement", "contact", "gradient") and args.fd_baseline:
        parser.error("Transfer and suite probes generate their own baseline")
    if args.fd_probe and not np.isfinite(args.fd_scale):
        parser.error("FD scale must be finite")
    if not args.fd_probe and (args.fd_baseline or args.fd_scale):
        parser.error("FD options require --fd-probe")
    if args.save_actor_start and args.fd_probe != "base":
        parser.error("--save-actor-start requires --fd-probe=base")
    if args.contact_reset_seed is not None and (args.fd_probe or not args.contact_scene_from):
        parser.error("--contact-reset-seed requires a noisy --contact-scene-from collection")
    if args.contact_scene_from and not args.collect_contact_labels:
        parser.error("--contact-scene-from only applies to --collect-contact-labels")
    if args.collect_contact_labels:
        if args.resume or args.distributed or args.contact_sources is False:
            parser.error(
                "Frozen contact collection requires a fresh single-process TriView run with contact sources"
            )
        args.record_wrench = True
    if args.contact_sources and not (args.direct_wrench or args.wrench_coef):
        args.record_wrench = True
    if args.surface_normals and not args.direct_wrench:
        parser.error("--surface-normals requires --direct-wrench")
    if (args.foot_pair or args.local_side or args.side_amplitude) and not args.surface_normals:
        parser.error("Side impact modeling requires --direct-wrench --surface-normals")
    if args.task not in ("TriView-G1", compat.LEGACY_TASK):
        parser.error("Only TriView-G1 is supported")
    args.task = "TriView-G1"
    if args.distributed and args.nproc_per_node < 2:
        parser.error("Distributed training requires at least two local ranks")
    if args.max_iterations < 1 or args.num_envs < 1:
        parser.error("Positive environment/iteration counts required")
    # Keep the original variable as a fallback for archived experiment commands.
    motion_root = os.environ.get("TRIVIEW_MOTION_LIBS") or os.environ.get(compat.LEGACY_MOTION_ENV)
    if not motion_root:
        parser.error("Set TRIVIEW_MOTION_LIBS to a motion library containing the contact manifest")
    required = [
        (Path(motion_root) / 'reference_contact_events_manifest_v1.json', 'check TRIVIEW_MOTION_LIBS'),
        (args.sonic_root / 'gear_sonic/envs/manager_env/robots/g1.py', 'check --sonic-root'),
        (args.sonic_base, 'run python scripts/prepare_sonic.py'),
        (
            args.native_asset_cache / 'current_g1_usd/asset_manifest.json',
            'run python scripts/prepare_assets.py',
        ),
    ]
    for path, hint in required:
        if not path.is_file():
            parser.error(f"Missing {path} ({hint})")
    return args, motion_root


def training_config(args):
    import torch
    from triview.sim.runner import TriViewTrainingConfig

    # Exact resume keeps legacy loss and rejection semantics.
    prior = (
        torch.load(args.resume, weights_only=True, mmap=True, map_location="cpu")["metadata"]
        if args.resume
        else None
    )
    if args.architecture == "v1" and (prior or args.v1_eval):
        from triview.rssm.trajectory import TrajectoryConfig

        origin = prior or torch.load(args.v1_eval, weights_only=True, mmap=True, map_location="cpu")["metadata"]
        if origin.get("lineage") != "triview_v1":
            raise ValueError("V1 requires a V1 checkpoint")
        curve = TrajectoryConfig.from_saved(origin["trajectory"])
        head = origin["policy_architecture"]
        args.legacy_absolute = origin["runner_version"] == 5
        args.legacy_replay = origin["runner_version"] < 7
        args.legacy_v7 = origin["runner_version"] == 7
        args.legacy_v8 = origin["runner_version"] == 8
        version = origin["runner_version"]
        if any(getattr(args, f"v{v}") and version != v for v in (10, 11, 12, 13, 14, 15, 16)):
            raise ValueError("Requested version differs from checkpoint")
        if version in (14, 15, 16):
            from triview.rssm.contact_decoder import validate_layout
            validate_layout(origin)
            if args.active_contact_regions is None:
                args.active_contact_regions = origin["config"]["active_contact_regions"]
        args.v16 = version == 16
        args.v15 = version == 15
        args.v14 = version == 14
        args.v13 = version == 13
        args.v12 = version == 12
        args.v11 = version == 11
        args.v10 = version in (10, 11, 12, 13, 14, 15, 16)
        if (args.v11 or args.v12 or args.v13 or args.v14 or args.v15 or args.v16) and args.stumble_coef is None:
            args.stumble_coef = origin["dynamics_config"]["stumble_coef"]
        if args.v10:
            for key in ("response_coef", "response_epsilon"):
                if getattr(args, key) is None:
                    setattr(args, key, origin["config"][key])
        if args.forecast_steps is not None and args.forecast_steps != curve.steps:
            raise ValueError("Changing forecast steps requires a fresh run")
        if args.residual_head is not None and args.residual_head != head:
            raise ValueError("Changing the residual head requires a fresh run")
        if head == "absolute" and "physical" in (args.eval_modes or ()):
            raise ValueError("Physical correction evaluation requires a quadratic checkpoint")
        defaults = dict(
            residual_head=head,
            consistency_target=origin["config"].get("consistency_target", "residual"),
            forecast_steps=curve.steps,
            wm_only_iters=origin["config"]["wm_only_iters"],
            warmup_steps=origin["config"]["warmup_steps"],
            wm_updates=origin["config"]["wm_updates"],
            real_residual_coef=origin["config"].get("real_residual_coef", 0.),
            nominal_coef=origin["dynamics_config"]["nominal_coef"],
            chunk_consistency=origin["dynamics_config"]["chunk_consistency"],
            residual_limit=curve.limit or 0., residual_step_limit=curve.step_limit or 0.,
            residual_normalization_scale=curve.residual_normalization_scale,
            step_normalization_scale=curve.step_normalization_scale,
            exploration=origin["config"].get("exploration", "action"),
            exploration_rho=origin["config"].get("exploration_rho", .95),
        )
        for key, value in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    if args.architecture == "v1" and prior:
        args.source_train_correction = prior["config"].get("train_correction", "physical")
        if args.train_correction is None:
            args.train_correction = args.source_train_correction
        if args.fork_train_correction != (args.train_correction != args.source_train_correction):
            raise ValueError("Use --fork-train-correction only when changing training correction")
    if args.shank_support is None or args.unified_contact is None:
        origin = prior
        if args.collect_contact_labels:
            origin = torch.load(
                args.collect_contact_labels, weights_only=True, mmap=True, map_location="cpu"
            )["metadata"]
        for key in ("shank_support", "unified_contact"):
            if getattr(args, key) is None:
                setattr(args, key, bool(origin and origin["config"].get(key, False)))
    if args.contact_sources is None:
        args.contact_sources = prior is None or "contact_sources" in prior
    for key in ("real_value_coef", "adaptive_value", "preimpact_coef", "value_state_rms", "detach_sonic"):
        if getattr(args, key) is None:
            setattr(
                args, key, (prior["config"] if prior else {}).get(key, getattr(TriViewTrainingConfig, key))
            )
    if args.imagination_guard is None:
        args.imagination_guard = (
            prior["config"].get("imagination_guard", False)
            if prior
            else TriViewTrainingConfig.imagination_guard
        )
    if args.critic_huber_delta is None:
        args.critic_huber_delta = (
            prior["config"].get("critic_huber_delta", 0.0)
            if prior
            else TriViewTrainingConfig.critic_huber_delta
        )

    if args.stumble_coef is None:
        args.stumble_coef = 2.
    # Batch sizes are resolved by for_num_envs once the world size is known.
    options = {
        field.name: getattr(args, field.name)
        for field in fields(TriViewTrainingConfig)
        if hasattr(args, field.name) and getattr(args, field.name) is not None
    }
    if args.active_contact_regions:
        if not (args.v14 or args.v15 or args.v16):
            raise ValueError("--active-contact-regions requires --v14, --v15 or --v16")
        options["active_contact_regions"] = tuple(args.active_contact_regions)
    options['wm_hidden'] = tuple(args.wm_hidden)
    options['replay_budget_bytes'] = int(args.replay_budget_gib * 1024**3)
    config = TriViewTrainingConfig(**options)
    if (args.v1_audit or args.v1_audit_every) and not config.v9 and config.warmup_steps < 32:
        raise ValueError("Legacy V1 audits require at least 32 warmup steps")
    args.warmup_steps, args.wm_updates, args.pi_batch = config.warmup_steps, config.wm_updates, config.pi_batch
    args.wm_only_iters = config.wm_only_iters
    args.real_residual_coef = config.real_residual_coef
    return config


def launch(args):
    """Start local ranks, or resolve the worker output and resume paths."""
    if args.distributed and "LOCAL_RANK" not in os.environ:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={args.nproc_per_node}",
                str(ROOT / "scripts/rsl_rl/train.py"),
                *sys.argv[1:],
            ],
            check=True,
        )
        raise SystemExit(0)
    rank = int(os.environ.get("RANK", "0")) if args.distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if args.distributed else 0
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if args.distributed else 1
    run_dir = args.output / args.run_name
    if args.distributed:
        run_dir = run_dir / f"rank_{rank}"
        args.device = f"cuda:{local_rank}"
    if args.resume and args.distributed:
        args.resume = Path(str(args.resume).replace("{rank}", str(rank)))
    if (
        (args.fork_objective or args.fork_shank_support or args.fork_unified_contact or args.fork_train_correction)
        and run_dir.exists()
        and any(run_dir.iterdir())
    ):
        raise FileExistsError("Use an empty output directory for checkpoint forks")
    if args.resume and args.resume.is_dir():
        if args.distributed:
            common = None
            for peer in range(world_size):
                names = {p.name for p in (args.resume / f"rank_{peer}").glob("model_*.pt")}
                common = names if common is None else common & names
            if not common:
                raise FileNotFoundError("No checkpoint iteration completed by every rank")
            latest = max(common, key=lambda name: int(Path(name).stem.split("_")[-1]))
            args.resume = args.resume / f"rank_{rank}" / latest
        else:
            checkpoints = sorted(args.resume.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
            if not checkpoints:
                raise FileNotFoundError(f"No checkpoint: {args.resume}")
            args.resume = checkpoints[-1]
    if run_dir.exists() and any(run_dir.iterdir()) and args.resume is None:
        raise FileExistsError(f"Use a new run name or explicit --resume: {run_dir}")
    return rank, local_rank, world_size, run_dir


def stratify_terrain(terrain, sonic_stride, rank):
    """One deterministic assignment, before RSI. Preserve columns and the SONIC partition."""
    import torch

    cols, origins = terrain.terrain_types, terrain.terrain_origins
    ids = torch.arange(len(cols), device=cols.device)
    ids = ids[ids % sonic_stride != 0]
    ids = ids[cols[ids].argsort(stable=True)]
    levels = (torch.arange(len(ids), device=cols.device) + rank) % len(origins)
    terrain.terrain_levels[ids] = levels.to(terrain.terrain_levels.dtype)
    terrain.env_origins[ids] = origins[levels, cols[ids]]


def main():
    args, motion_root = parse_args()
    rank, local_rank, world_size, run_dir = launch(args)
    from isaaclab.app import launch_simulation

    sys.path.insert(0, str(args.sonic_root))

    import torch
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import instantiate
    from gear_sonic.trl.utils import torch_transform as qops
    from triview.sim.backend.scene import make_native_scene_cfg, make_native_sim_cfg, original_sonic_robot_cfg
    from triview.sim.motion.bank import MotionBank
    from triview.sim.env import TriViewEnv
    from triview.sim.bridge.snapshot import fingerprint_terrain_mesh
    from triview.sim.bridge.compact import CompactReplayAdapter
    from triview.sim.runner import TriViewRunner

    if args.distributed:
        torch.cuda.set_device(local_rank)
    plan = None
    worker_rank = rank
    if args.training_paired_audit:
        saved = torch.load(args.v1_eval, map_location="cpu", mmap=True, weights_only=True)
        worker_rank = saved["metadata"]["rank"]
        plan = saved["runner_state"]["motion_plan"]
        del saved
    worker_seed = args.seed + worker_rank
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    print(
        f"[WM-rank] rank={rank}/{world_size} device={args.device} seed={worker_seed} envs={args.num_envs} motions={args.max_motions}",
        flush=True,
    )
    config = training_config(args)
    if (args.prefetch_motions or args.paired_audit_gpus or args.training_paired_audit) and not config.bounded_critic:
        raise ValueError("Asynchronous training options require v1.13–v1.15")
    motion_bank = MotionBank(
        motion_root,
        args.sonic_root,
        num_envs=args.num_envs,
        device=args.device or "cuda:0",
        max_motions=args.max_motions, plan=plan, training_storage=config.bounded_critic,
    )
    motion_bank.pinned_start = bool(args.v1_eval and not args.training_paired_audit)
    robot_cfg, provenance = original_sonic_robot_cfg(args.sonic_root, args.native_asset_cache)
    scene_cfg = make_native_scene_cfg(robot_cfg, num_envs=args.num_envs, full_terrain=args.full_terrain)
    sim_cfg = make_native_sim_cfg(args.device or "cuda:0", args)
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        # Scene geometry must agree across ranks. Motion loading consumes the
        # worker RNG before this point; isolate it from the shared terrain seed.
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(args.seed)
            np.random.seed(args.seed)
            with torch.random.fork_rng(devices=[local_rank]):
                torch.manual_seed(args.seed)
                scene = instantiate(scene_cfg)
                sim.reset()
                scene.update(0.005)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        if config.v16 and not args.v1_eval and not args.resume:
            stratify_terrain(scene.terrain, 4, rank)
        env = TriViewEnv(
            scene, sim, robot_cfg, None, quaternion_ops=qops, motion_bank=motion_bank, training_features=True,
            sonic_stride=4 if config.v8 and (not args.v1_eval or args.training_paired_audit) else 0,
        )
        adapter = CompactReplayAdapter(
            env,
            height_query=env.geometry_query,
            mesh_mode=True, v16=config.v16,
            scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query),
            urdf=provenance["urdf"],
        )
        if args.distributed:
            # Initialize NCCL after MotionLib's serial CPU loading/initial Manager.
            torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=60))
        try:
            runner = TriViewRunner(
                env,
                adapter,
                sonic_base=args.sonic_base,
                urdf=provenance["urdf"],
                run_dir=run_dir,
                config=config,
            )
            if args.resume:
                runner.resume(
                    args.resume,
                    fork_objective=args.fork_objective,
                    fork_train_correction=args.fork_train_correction,
                    fork_shank_support=args.fork_shank_support,
                    fork_unified_contact=args.fork_unified_contact,
                )
            with (run_dir / "launches.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "config": asdict(config),
                            "start_iteration": runner.iteration,
                        }
                    )
                    + "\n"
                )
            if args.v1_eval:
                from scripts.diagnostics.eval_v1 import evaluate
                evaluate(runner, args)
            elif args.collect_contact_labels:
                if args.fd_probe == 'physics':
                    from scripts.diagnostics.audit_newton import replay_newton

                    replay_newton(runner, args)
                elif args.fd_probe in ('impact', 'preimpact'):
                    from scripts.diagnostics.audit_impact_fd import impact_fd

                    impact_fd(runner, args)
                elif args.fd_probe:
                    from scripts.diagnostics.audit_fd import collect_fd

                    collect_fd(runner, args)
                else:
                    from scripts.diagnostics.audit_sources import collect

                    collect(
                        runner,
                        args.collect_contact_labels,
                        args.sonic_base,
                        args.seed,
                        args.contact_scene_from,
                        args.contact_reset_seed,
                    )
            else:
                print(
                    "[WM-runner] TriView RSSM with G1 tracking rewards, observation noise, DR33 and curriculum",
                    flush=True,
                )
                worker = None
                if args.paired_audit_gpus:
                    from scripts.diagnostics.async_audit import PairedAudit
                    worker = PairedAudit(args, local_rank, run_dir)
                runner.learn(args.max_iterations, audit_every=args.v1_audit_every, archive=args.archive_iterations,
                             prefetch=args.prefetch_motions, paired_worker=worker)
                if args.v1_audit and runner.replay.size >= 32:
                    from scripts.diagnostics.audit_v1 import audit
                    audit(runner)
            device = torch.device(args.device or "cuda:0")
            if device.type == "cuda":
                memory = {
                    "pytorch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "pytorch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                }
                (run_dir / "cuda_memory.json").write_text(json.dumps(memory, indent=2) + "\n")
                print(f"[WM-memory] {json.dumps(memory)}", flush=True)
        except BaseException:
            import traceback

            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            if args.distributed:
                # Let torchrun detect the failed worker and stop its peer. A
                # collective destroy here can hide the exception behind a hang.
                os._exit(1)
            raise
        else:
            if args.distributed and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
