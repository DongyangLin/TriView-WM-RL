# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Multi-iteration Teacher F WM branch with explicit noise/DR/curriculum.

Use scripts/rsl_rl/train.py with --world-model or --triview-rssm. Native physics and
all reward/reset/reference semantics come from this project's Teacher F chain.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import sys
import subprocess
from datetime import timedelta

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"rsl_rl"))
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--max_iterations", type=int, default=1000, help="Absolute target iteration, including on resume")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--run_name", default="teacher_f_wm")
parser.add_argument("--sonic-root", type=Path, default=Path.home()/"humanoid/GRAIL/imports/SONIC")
parser.add_argument("--native-asset-cache", type=Path, default=ROOT/".cache/world_model_native_scene",
                    help="Directory containing current_g1_usd/asset_manifest.json")
parser.add_argument("--sonic-base", type=Path, default=ROOT/".cache/world_model_training/sonic_release_g1.pt")
parser.add_argument("--output", type=Path, default=ROOT/"logs/rsl_rl/world_model/teacher_f")
parser.add_argument("--resume", type=Path)
terrain_args = parser.add_mutually_exclusive_group()
terrain_args.add_argument("--full-terrain", dest="full_terrain", action="store_true")
terrain_args.add_argument("--small-terrain", dest="full_terrain", action="store_false", help="2x8 terrain bank for finite integration diagnostics")
parser.set_defaults(full_terrain=True)
parser.add_argument("--max-motions", type=int, default=4096)
parser.add_argument("--buffer_steps", type=int, default=200)
parser.add_argument("--replay_budget_gib", type=float, default=8.)
parser.add_argument("--warmup_steps", type=int, default=64)
parser.add_argument("--wm_only_iters", type=int, default=300)
parser.add_argument("--utd", type=float, default=.4)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_updates", type=int, default=8)
parser.add_argument("--triview-rssm", action="store_true", help="Use TriView-RSSM with raw triangle contacts and sensor FiLM")
parser.add_argument("--action-chunk", action=argparse.BooleanOptionalAction, default=True,
                    help="Predict a residual per forecast step and execute only step zero")
parser.add_argument("--unified-contact",action=argparse.BooleanOptionalAction,default=None)
parser.add_argument("--fork-unified-contact",action="store_true",help="Explicitly migrate a split-wrench checkpoint to the coupled solver")
parser.add_argument("--shank-support", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--fork-shank-support", action="store_true", help="Enable terrain response on a legacy split-wrench run")
parser.add_argument("--compare-shank-support", action="store_true", help="Compare frozen actor on the identical Newton trace")
parser.add_argument("--fork-objective", action="store_true", help="Allow only TriView objective changes on explicit resume")
parser.add_argument("--real-value-coef", type=float)
parser.add_argument("--detach-sonic", action=argparse.BooleanOptionalAction, default=None,
                    help="Treat SONIC as an external reference only during actor backpropagation")
parser.add_argument("--adaptive-value", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--preimpact-coef", type=float)
parser.add_argument("--value-state-rms", type=float, help="Optional RMS threshold on normalized Critic inputs")
parser.add_argument("--imagination-guard", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--critic-huber-delta", type=float, help="TriView value regression threshold (0 for MSE)")
parser.add_argument("--real-residual-coef", type=float, default=None,
                    help="Actor-only squared residual cost at the real replay start")
parser.add_argument("--residual-limit", type=float, default=None,
                    help="TriView per-joint residual bound before exploration (0 for legacy unbounded policies)")
parser.add_argument("--chunk-consistency", type=float, default=.05,
                    help="Align future residuals with detached replans inside valid imagination")
parser.add_argument("--forecast-steps", type=int, default=5, help="Prior steps for the TriView-RSSM counterfactual")
parser.add_argument("--actor-graph", action=argparse.BooleanOptionalAction, default=False, help="Capture TriView rollout and its VJP")
parser.add_argument("--side-envelope", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--record-wrench", action="store_true", help="Record Newton foot wrenches without changing the model")
parser.add_argument("--contact-sources", action=argparse.BooleanOptionalAction, default=None,
                    help="Split recorded Newton wrenches by collision partner (default on for new recordings)")
parser.add_argument("--collect-contact-labels", type=Path, help="Frozen TriView checkpoint. Collect one replay only, without learning.")
parser.add_argument("--fd-probe", choices=("base","ablation","suite","contact","gradient","physics","impact","preimpact","transfer","refinement","random","slip","clearance","stumble","support","actor","wm","policy"),
                    help="Frozen Newton directional derivative audit")
parser.add_argument("--fd-baseline", type=Path)
parser.add_argument("--save-actor-start", action="store_true", help="Save exact sensor history and motion contexts for offline FD replay")
parser.add_argument("--fd-reset-seed", type=int, default=101)
parser.add_argument("--fd-extra-reset-seed", type=int, help="Second frozen Newton cohort for base probe")
parser.add_argument("--fd-scale", type=float, default=0.)
parser.add_argument("--contact-reset-seed", type=int, help="Reseed noisy frozen audits only after restoring the scene")
parser.add_argument("--contact-scene-from", type=Path, help="Reuse a common curriculum and physics snapshot for frozen contact audits")
parser.add_argument("--direct-wrench", action="store_true", help="Predict link wrench and normal resultant directly")
parser.add_argument("--surface-normals", action="store_true", help="Use two mesh normals with --direct-wrench")
parser.add_argument("--impact-timing", action="store_true",
                    help="Enable three-source impact response and substep timing supervision")
parser.add_argument("--split-wrench", action="store_true",
                    help="TriView terrain, foot-pair and opposite-shank wrenches with source supervision")
parser.add_argument("--foot-pair", action="store_true", help="Estimate equal and opposite inter-foot contact loads")
parser.add_argument("--local-side", action="store_true", help="Use solver input times and local gap/speed for steep faces")
parser.add_argument("--side-amplitude", type=float, help="Conditional substep impact amplitude loss coefficient")
parser.add_argument("--wrench-coef", type=float, help="Substep load supervision (default 1 for direct, 0 for projected)")
parser.add_argument("--view-kl", type=float, default=.1, help="Relative privileged-to-sensor KL weight, 0 restores two edges")
parser.add_argument("--film-delay", type=int, default=200, help="Actor-only iterations after WM warmup before joint FiLM")
parser.add_argument("--contact-adjoint", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--switch-guard", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--wm_hidden", type=int, nargs=3, default=(1024, 1024, 1024))
parser.add_argument("--wm_batch", type=int, default=None, help="WM windows per rank; default splits reference global batch2048 across ranks; 0 explicitly uses local num_envs")
parser.add_argument("--pi_batch", type=int, default=2048, help="Global Actor rollout batch, split evenly across ranks")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--force_calibration", type=float, default=.25, help="Log-magnitude and 15 N threshold supervision of shared contact wrench")
parser.add_argument("--event-touchdown", action=argparse.BooleanOptionalAction, default=True,
                    help="Use substep contact clocks and Teacher's event reward in imagination")
parser.add_argument("--foot_velocity_coef", type=float, default=.5)
parser.add_argument("--contact_phase_coef", type=float, default=.25)
parser.add_argument("--stumble_coef", type=float, default=.5)
parser.add_argument("--flat_identity_coef", type=float, default=.03, help="Teacher flat-ground identity loss on the mean residual")
parser.add_argument("--upper_waist_coef", type=float, default=.01, help="Teacher upper-body and waist residual regularization per imagined control step")
parser.add_argument("--action_noise", type=float, default=.1)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--lr_decay_iters", type=int, default=100000)
parser.add_argument("--motion_reload_interval", type=int, default=250)
parser.add_argument("--checkpoint_every", type=int, default=2000)
parser.add_argument("--checkpoint_keep", type=int, default=0, help="Keep all checkpoints by default (0), or retain the latest N.")
parser.add_argument("--replay_device", choices=("cpu","device"), default="device")
parser.add_argument('--amp',choices=('none','bf16'),default='bf16')
parser.add_argument('--tf32',action=argparse.BooleanOptionalAction,default=True)
parser.add_argument('--wm-graph', action=argparse.BooleanOptionalAction, default=True, help='Capture local WM forward/backward on CUDA when --no-compile')
parser.add_argument('--compile',action=argparse.BooleanOptionalAction,default=False)
parser.add_argument("--distributed", action="store_true", help="Train one shared model using synchronized ranks")
parser.add_argument("--nproc_per_node", type=int, default=2)
add_launcher_args(parser)
if "--triview-rssm" in sys.argv:
    parser.set_defaults(amp="none", tf32=False, wm_graph=True, actor_graph=True, stumble_coef=2., run_name="triview_rssm",
                        sonic_root=ROOT/".local/dependencies/GEAR_SONIC",
                        output=ROOT/"logs/rsl_rl/triview_rssm/teacher_f")
args = parser.parse_args()
if args.impact_timing:
    args.split_wrench = True
if args.split_wrench:
    if args.contact_sources is False:
        parser.error("--split-wrench requires Newton source recording")
    args.direct_wrench = args.surface_normals = args.foot_pair = args.local_side = True
    args.contact_sources = True
if args.side_amplitude is None:
    args.side_amplitude = 48. if args.impact_timing else (12. if args.split_wrench else 0.)
if args.fork_unified_contact:
    if not args.resume or args.fork_shank_support or args.unified_contact is False:
        parser.error("--fork-unified-contact needs an independent resume fork")
    args.unified_contact = True
if args.unified_contact is not None and not args.triview_rssm:
    parser.error("--unified-contact requires TriView")
if args.unified_contact:
    if args.shank_support is False or args.fork_shank_support:
        parser.error("Unified contact includes shank support. Use --fork-unified-contact for migration")
    args.shank_support = True
if args.fork_shank_support:
    if not args.resume or args.shank_support is False:
        parser.error("--fork-shank-support requires a resume and enables shank support")
    args.shank_support = True
if args.shank_support is not None and not args.triview_rssm:
    parser.error("--shank-support requires TriView")
if args.compare_shank_support and (args.fd_probe != "base" or not args.split_wrench or args.shank_support):
    parser.error("Paired shank audit needs a legacy split-wrench base FD probe")
if args.fork_objective and (not args.triview_rssm or not args.resume):
    parser.error("--fork-objective requires --triview-rssm and --resume")
refinements = ("real_value_coef", "adaptive_value", "preimpact_coef", "value_state_rms", "detach_sonic")
if not args.triview_rssm and any(getattr(args, k) is not None for k in refinements):
    parser.error("Contact and value refinement requires TriView")
if not args.triview_rssm and (args.imagination_guard is not None or args.critic_huber_delta is not None):
    parser.error("Imagination guard and Huber regression require TriView")
if args.fd_probe and (not args.collect_contact_labels or (args.contact_scene_from and args.fd_probe not in ("base","ablation","contact","gradient"))):
    parser.error("FD requires --collect-contact-labels. Only base, contact, gradient and ablation may use a shared checkpoint scene")
if args.fd_extra_reset_seed is not None and (args.fd_probe != "base" or args.fd_extra_reset_seed == args.fd_reset_seed):
    parser.error("A second reset seed requires a base probe and a distinct seed")
if args.fd_probe == "ablation" and (not args.contact_scene_from or args.fd_baseline or args.fd_scale
                                      or args.buffer_steps != 512 or args.replay_device != "device"):
    parser.error("Ablations require a shared scene and 512 device replay steps without interventions")
if args.fd_probe in ("impact", "preimpact", "physics") and not args.fd_baseline:
    parser.error("Impact and physics replays require --fd-baseline with matching data")
if args.fd_probe in ("transfer","suite","refinement","contact","gradient") and args.fd_baseline:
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
    if args.resume or args.distributed or args.contact_sources is False or not args.triview_rssm:
        parser.error("Frozen contact collection requires a fresh single-process TriView run with contact sources")
    args.record_wrench = True
if args.contact_sources is not None and not args.triview_rssm:
    parser.error("--contact-sources requires --triview-rssm")
if args.contact_sources and not (args.direct_wrench or args.wrench_coef):
    args.record_wrench = True
if args.surface_normals and not args.direct_wrench:
    parser.error("--surface-normals requires --direct-wrench")
if (args.foot_pair or args.local_side or args.side_amplitude) and not args.surface_normals:
    parser.error("Side impact modeling requires --direct-wrench --surface-normals")
if (args.real_residual_coef is not None or args.residual_limit is not None or args.record_wrench or args.direct_wrench or args.wrench_coef is not None) and not args.triview_rssm:
    parser.error("Residual and wrench experiments require --triview-rssm")
if args.task != "Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel":
    parser.error("This WM branch supports only Teacher F / PaperBaseline1")
if args.max_iterations < 1 or args.num_envs < 1:
    parser.error("Positive environment/iteration counts required")
if not os.environ.get("PERCEPTIVE_SONIC_MOTION_LIBS"):
    parser.error("Set PERCEPTIVE_SONIC_MOTION_LIBS explicitly")
if args.distributed and "LOCAL_RANK" not in os.environ:
    if args.nproc_per_node < 2:
        parser.error("Distributed training requires at least two ranks")
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone",
        f"--nproc_per_node={args.nproc_per_node}",str(ROOT/"scripts/rsl_rl/train.py"),
        *([] if args.triview_rssm else ["--world-model"]), *sys.argv[1:]],check=True)
    raise SystemExit(0)
rank = int(os.environ.get("RANK","0")) if args.distributed else 0
local_rank = int(os.environ.get("LOCAL_RANK","0")) if args.distributed else 0
world_size = int(os.environ.get("WORLD_SIZE","1")) if args.distributed else 1
run_dir = args.output/args.run_name
if args.distributed:
    run_dir = run_dir/f"rank_{rank}"
    args.device = f"cuda:{local_rank}"
if args.resume and args.distributed:
    args.resume = Path(str(args.resume).replace("{rank}", str(rank)))
if (args.fork_objective or args.fork_shank_support or args.fork_unified_contact) and run_dir.exists() and any(run_dir.iterdir()):
    raise FileExistsError("Use an empty output directory for objective forks")
if args.resume and args.resume.is_dir():
    if args.distributed:
        common = None
        for peer in range(world_size):
            names = {p.name for p in (args.resume/f"rank_{peer}").glob("model_*.pt")}
            common = names if common is None else common & names
        if not common:
            raise FileNotFoundError("No checkpoint iteration completed by every rank")
        latest = max(common,key=lambda name:int(Path(name).stem.split("_")[-1]))
        args.resume = args.resume/f"rank_{rank}"/latest
    else:
        checkpoints = sorted(args.resume.glob("model_*.pt"),key=lambda p:int(p.stem.split("_")[-1]))
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint: {args.resume}")
        args.resume = checkpoints[-1]
if run_dir.exists() and any(run_dir.iterdir()) and args.resume is None:
    raise FileExistsError(f"Use a new run name or explicit --resume: {run_dir}")
sys.path.insert(0, str(args.sonic_root))

import torch
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import make_native_scene_cfg, make_native_sim_cfg, original_sonic_robot_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_motion import TeacherMotionBank
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import fingerprint_terrain_mesh
from unitree_rl_lab.tasks.perceptive_sonic.world_model_compact_bridge import CompactTeacherAdapter
from unitree_rl_lab.tasks.perceptive_sonic.world_model_runner import TeacherFTrainingConfig, TriViewTrainingConfig, TeacherFWorldModelRunner

if args.distributed:
    torch.cuda.set_device(local_rank)
worker_seed = args.seed+rank
random.seed(worker_seed)
np.random.seed(worker_seed)
torch.manual_seed(worker_seed)
print(f"[WM-rank] rank={rank}/{world_size} device={args.device} seed={worker_seed} envs={args.num_envs} motions={args.max_motions}",flush=True)
config_type = TriViewTrainingConfig if args.triview_rssm else TeacherFTrainingConfig
if args.triview_rssm:
    # Exact resume keeps legacy loss and rejection semantics.
    prior = torch.load(args.resume, weights_only=True, mmap=True, map_location="cpu")["metadata"] if args.resume else None
    if args.shank_support is None or args.unified_contact is None:
        origin = prior
        if args.collect_contact_labels:
            origin = torch.load(args.collect_contact_labels, weights_only=True, mmap=True, map_location="cpu")["metadata"]
        for key in ("shank_support","unified_contact"):
            if getattr(args,key) is None:
                setattr(args,key,bool(origin and origin["config"].get(key, False)))
    if args.contact_sources is None:
        args.contact_sources = prior is None or "contact_sources" in prior
    for key in refinements:
        if getattr(args, key) is None:
            setattr(args, key, (prior["config"] if prior else {}).get(key, getattr(TriViewTrainingConfig, key)))
    if args.imagination_guard is None:
        args.imagination_guard = prior["config"].get("imagination_guard", False) if prior else TriViewTrainingConfig.imagination_guard
    if args.critic_huber_delta is None:
        args.critic_huber_delta = prior["config"].get("critic_huber_delta", 0.) if prior else TriViewTrainingConfig.critic_huber_delta
rssm_options = dict(real_residual_coef=TriViewTrainingConfig.real_residual_coef if args.real_residual_coef is None else args.real_residual_coef,
                    **{k: getattr(args, k) for k in refinements},
                    imagination_guard=args.imagination_guard, critic_huber_delta=args.critic_huber_delta,
                    residual_limit=TriViewTrainingConfig.residual_limit if args.residual_limit is None else args.residual_limit,
                    forecast_steps=args.forecast_steps, film_delay=args.film_delay, view_kl=args.view_kl,
                    record_wrench=args.record_wrench, direct_wrench=args.direct_wrench, contact_sources=args.contact_sources,
                    surface_normals=args.surface_normals, wrench_coef=args.wrench_coef,
                    impact_timing=args.impact_timing,
                    split_wrench=args.split_wrench, foot_pair=args.foot_pair, local_side=args.local_side, side_amplitude=args.side_amplitude,
                    action_chunk=args.action_chunk, chunk_consistency=args.chunk_consistency,
                    actor_graph=args.actor_graph, side_envelope=args.side_envelope,
                    shank_support=args.shank_support, unified_contact=args.unified_contact, switch_guard=args.switch_guard, contact_adjoint=args.contact_adjoint) if args.triview_rssm else {}
config = config_type(**rssm_options, **{key: getattr(args, key) for key in (
    "buffer_steps", "warmup_steps", "wm_only_iters", "utd", "wm_window", "wm_updates", "wm_batch", "pi_batch",
    "event_touchdown", "foot_velocity_coef", "contact_phase_coef", "stumble_coef",
    "horizon", "action_noise", "upper_waist_coef", "flat_identity_coef", "force_calibration", "lr", "lr_decay_iters", "motion_reload_interval", "checkpoint_every", "checkpoint_keep", "replay_device", "amp", "tf32", "compile", "wm_graph")},
    wm_hidden=tuple(args.wm_hidden), replay_budget_bytes=int(args.replay_budget_gib*1024**3))
motion_bank = TeacherMotionBank(os.environ["PERCEPTIVE_SONIC_MOTION_LIBS"], args.sonic_root,
    num_envs=args.num_envs, device=args.device or "cuda:0", max_motions=args.max_motions)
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
            scene.update(.005)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    env = NativeTeacherFEnv(scene, sim, robot_cfg, None, quaternion_ops=qops, motion_bank=motion_bank, training_features=True)
    adapter=CompactTeacherAdapter(env,height_query=env.geometry_query,mesh_mode=args.triview_rssm,
        scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query),urdf=provenance["urdf"])
    if args.distributed:
        # Initialize NCCL after MotionLib's serial CPU loading/initial Manager.
        torch.distributed.init_process_group("nccl",timeout=timedelta(minutes=60))
    try:
        runner = TeacherFWorldModelRunner(env, adapter, sonic_base=args.sonic_base, urdf=provenance["urdf"],
            run_dir=run_dir, config=config)
        if args.resume:
            runner.resume(args.resume, fork_objective=args.fork_objective, fork_shank_support=args.fork_shank_support,
                          fork_unified_contact=args.fork_unified_contact)
        with (run_dir/"launches.jsonl").open("a") as stream:
            stream.write(json.dumps({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "config": asdict(config), "start_iteration": runner.iteration})+"\n")
        if args.collect_contact_labels:
            sys.path.insert(0, str(ROOT))
            if args.fd_probe == 'physics':
                from scripts.perceptive_sonic.audit_triview_newton import replay_newton
                replay_newton(runner, args)
            elif args.fd_probe in ('impact', 'preimpact'):
                from scripts.perceptive_sonic.audit_triview_impact_fd import impact_fd
                impact_fd(runner,args)
            elif args.fd_probe:
                from scripts.perceptive_sonic.audit_triview_fd import collect_fd
                collect_fd(runner, args)
            else:
                from scripts.perceptive_sonic.audit_triview_sources import collect
                collect(runner, args.collect_contact_labels, args.sonic_base, args.seed, args.contact_scene_from, args.contact_reset_seed)
        else:
            print("[WM-runner] Teacher F multi-iteration branch; observation noise/reference DR33/curriculum enabled; interval pushes disabled", flush=True)
            runner.learn(args.max_iterations)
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
