# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Historical v4 full-snapshot smoke/oracle, not the production v5 architecture.

For current acceptance use train.py --world-model with bounded max_iterations,
and check_world_model_compact.py for original Teacher F reward/state parity.

Real Base+Residual collection, AE/re-encoding, WM fitting, imagined BPTT Actor,
TD(lambda) Critic, and algorithm checkpoint reload. Supports deterministic
fixture or live motion sampling; full training randomization/curriculum is pending.
"""

import argparse
from dataclasses import asdict
import json
import os
import random
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"rsl_rl"))
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel-Smoke")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--max_iterations", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--run_name", default="teacher_f_wm_actor_smoke")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--wm_updates", type=int, default=10)
parser.add_argument("--horizon", type=int, default=4)
parser.add_argument("--live-motion", action="store_true", help="Collect from original MotionLibRobot with Teacher F horizon RSI/reset noise")
parser.add_argument("--max-motions", type=int, default=4)
parser.add_argument("--sonic-root", type=Path, default=Path.home()/"humanoid/GRAIL/imports/SONIC")
parser.add_argument("--sonic-base", type=Path, default=ROOT/".cache/world_model_training/sonic_release_g1.pt")
parser.add_argument("--rsi-fixture", type=Path, default=ROOT/".cache/world_model_native_scene/teacher_rsi.npz")
parser.add_argument("--output", type=Path, default=ROOT/"logs/rsl_rl/world_model/teacher_f_smoke")
add_launcher_args(parser)
args = parser.parse_args()
if args.max_iterations != 1 or args.horizon < 1 or args.steps <= args.horizon+1 or args.wm_updates < 1:
    parser.error("Smoke requires exactly one iteration, positive horizon/WM updates and sufficient collection steps")
if args.task != "Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel-Smoke":
    parser.error("This dispatch only accepts the explicitly scoped Teacher F world-model smoke task")
sys.path.insert(0, str(args.sonic_root))

import torch
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import make_native_scene_cfg, make_native_sim_cfg, original_sonic_robot_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import PaperBaselineSnapshotAdapter, fingerprint_terrain_mesh
from rsl_rl.world_model_teacher import (ReplayConfig, WorldModelReplay, WorldModelCollector, GeometryAutoencoder, GeometryConfig,
    JointWorldModel, WorldModelConfig, update_world_model_normalizers, world_model_multistep_loss, FrozenSonicBase,
    ResidualActor, ResidualActorConfig, WorldModelTeacherPolicy, TeacherFInputProvider, ValueCritic, critic_features,
    ImaginedStart, imagined_actor_critic_update, unflatten_state)
from rsl_rl.world_model_teacher.reward_contract import CONTEXT_FIELDS, MEMORY_FIELDS
from rsl_rl.world_model_teacher.checkpoint import save_checkpoint, load_checkpoint

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
args.full_terrain = False
motion_bank = None
if args.live_motion:
    from unitree_rl_lab.tasks.perceptive_sonic.world_model_motion import TeacherMotionBank
    motion_bank = TeacherMotionBank(os.environ["PERCEPTIVE_SONIC_MOTION_LIBS"], args.sonic_root,
                                   num_envs=args.num_envs, device=args.device or "cuda:0", max_motions=args.max_motions)
robot_cfg, provenance = original_sonic_robot_cfg(args.sonic_root, ROOT/".cache/world_model_native_scene")
cfg = make_native_scene_cfg(robot_cfg, num_envs=args.num_envs, full_terrain=False)
sim_cfg = make_native_sim_cfg(args.device or "cuda:0", args)
run_dir = args.output/args.run_name
if (run_dir/"model_0.pt").exists():
    raise FileExistsError(f"Refusing to overwrite existing smoke checkpoint: {run_dir}")
run_dir.mkdir(parents=True, exist_ok=True)

with launch_simulation(sim_cfg, args):
    sim = SimulationContext(sim_cfg)
    scene = instantiate(cfg)
    sim.reset()
    scene.update(.005)
    env = NativeTeacherFEnv(scene, sim, robot_cfg, args.rsi_fixture, quaternion_ops=qops, motion_bank=motion_bank)
    adapter = PaperBaselineSnapshotAdapter(env, physics_context=env.physics_context(), height_query=env.geometry_query,
                                           scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query))
    snapshot = adapter.read()
    layout = adapter.layout
    reward = adapter.build_hybrid_reward(provenance["urdf"])
    replay = WorldModelReplay(ReplayConfig(args.steps, args.num_envs, (16, 16), layout.dimension(CONTEXT_FIELDS),
        layout.dimension(MEMORY_FIELDS), tuple(env.reward_manager.active_terms), max_bytes=512*1024**2, device=env.device), schema_id=adapter.schema_id)
    ae = GeometryAutoencoder(GeometryConfig(height_shape=(16, 16))).to(env.device)
    policy = WorldModelTeacherPolicy(FrozenSonicBase(args.sonic_base), ResidualActor(ResidualActorConfig())).to(env.device)
    base_before = {name: value.clone() for name, value in policy.base.state_dict().items()}
    provider = TeacherFInputProvider(layout, env.default_position, scene["robot"].data.default_joint_vel.torch)
    with torch.no_grad():
        frame = provider.proprio(unflatten_state(snapshot.state), snapshot.fields["previous_action"])
        history = frame[:, None].expand(-1, 10, -1).clone()
    adapter.install()
    collector = WorldModelCollector(adapter, env.step, replay)
    try:
        with torch.no_grad():
            for _ in range(args.steps):
                snapshot = adapter.read()
                context, _ = layout.pack(snapshot.fields)
                state = unflatten_state(snapshot.state)
                geometry = ae.encode(snapshot.height)
                decision = policy(history, provider.motion_reference(state, context), geometry)
                output = collector.collect(decision.action, decision.residual)
                following = adapter.read()
                frame = provider.proprio(unflatten_state(following.state), following.fields["previous_action"])
                appended = provider.append_history(history, frame)
                ended = output[2] | output[3]
                history = torch.where(ended[:, None, None], frame[:, None].expand(-1, 10, -1), appended)
    finally:
        adapter.uninstall()
    print(f"[WM-smoke] collected {replay.size} vector steps with official frozen SONIC", flush=True)
    window = replay.sample_windows(min(8, args.num_envs*2), 4)
    ae_optimizer = torch.optim.Adam(ae.parameters(), lr=2e-4)
    height = torch.cat((window["height"][window["valid"]], window["next_height"][window["valid"]]), 0)
    ae_loss = ae.reconstruction_loss(height)["loss"]
    ae_loss.backward()
    ae_optimizer.step()
    ae_optimizer.zero_grad(set_to_none=True)
    batch = replay.to_world_model_batch(window, ae)
    model = JointWorldModel(WorldModelConfig(context_dim=batch.context.shape[-1], memory_dim=batch.memory.shape[-1], control_dim=29)).to(env.device)
    wm_optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    update_world_model_normalizers(model, batch)
    for _ in range(args.wm_updates):
        wm_optimizer.zero_grad(set_to_none=True)
        wm_loss = world_model_multistep_loss(model, batch)["loss"]
        wm_loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite real-window WM gradient")
        wm_optimizer.step()
    assert all(parameter.grad is None for parameter in ae.parameters())
    # Valid starts need H+1 real exogenous contexts and a complete real history.
    selected = None
    for age in range(replay.size-args.horizon):
        for env_id in range(args.num_envs):
            start = torch.tensor([age], device=env.device)
            ids = torch.tensor([env_id], device=env.device)
            candidate = replay.windows(start, ids, args.horizon+1)
            if not candidate["valid"].all() or candidate["episode_end"][:, :args.horizon].any() or not candidate["continuation"][:, :args.horizon].all():
                continue
            try:
                actual_history = replay.history(start, ids)
            except ValueError:
                continue
            if not actual_history["valid"].all():
                continue
            selected = candidate, actual_history, ids
            break
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError("No continuous real start/history available for imagined validation")
    candidate, actual_history, ids = selected
    selected_provider = TeacherFInputProvider(layout, env.default_position[ids], scene["robot"].data.default_joint_vel.torch[ids])
    memory_fields = layout.unpack(actual_history["memory"], MEMORY_FIELDS)
    with torch.no_grad():
        history = selected_provider.proprio(unflatten_state(actual_history["state"]), memory_fields["previous_action"])
        state = unflatten_state(candidate["state"][:, 0])
        geometry = ae.encode(candidate["height"][:, 0])
        memory = candidate["memory"][:, 0]
        contexts = candidate["context"].transpose(0, 1)
        base_action = policy.base(history, selected_provider.motion_reference(state, contexts[0]))
        policy.actor.norm.update(policy.actor.inputs(history[:, -1], base_action, geometry))
        value_input = critic_features(state, geometry, contexts[0], memory)
    critic = ValueCritic(value_input.shape[-1]).to(env.device)
    actor_optimizer = torch.optim.Adam(policy.actor.parameters(), lr=2e-4, betas=(.9, .95))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=2e-4)
    actor_before = {name: value.clone() for name, value in policy.actor.named_parameters()}
    metrics = imagined_actor_critic_update(model, reward, policy, critic, selected_provider,
        ImaginedStart(state, geometry, memory, history), contexts, actor_optimizer, critic_optimizer)
    assert metrics["first_action_grad_norm"] > 0
    assert any(not torch.equal(actor_before[name], value) for name, value in policy.actor.named_parameters())
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in policy.base.parameters())
    for name, value in policy.base.state_dict().items():
        torch.testing.assert_close(value, base_before[name], atol=0, rtol=0)
    metadata = {"task": args.task, "live_motion_sampling": args.live_motion, "teacher_reset_noise": args.live_motion,
              "motion_keys": list(motion_bank.keys) if motion_bank is not None else None,
              "motion_start_frames": env.reference.motion_start_time_steps.tolist(),
              "motion_lengths": env.reference.motion_num_steps.tolist(), "schema_id": adapter.schema_id, "layout": asdict(layout), "integration_smoke": True, "fixture_reference": not args.live_motion}
    modules = {"geometry": ae, "world_model": model, "policy": policy, "critic": critic, "hybrid_reward": reward}
    optimizers = {"geometry": ae_optimizer, "world_model": wm_optimizer, "actor": actor_optimizer, "critic": critic_optimizer}
    checkpoint = run_dir/"model_0.pt"
    save_checkpoint(checkpoint, modules, optimizers, metadata=metadata, iteration=1, replay=replay)
    with torch.no_grad():
        expected = policy(history, selected_provider.motion_reference(state, contexts[0]), geometry).action.clone()
        next(policy.actor.parameters()).add_(1.)
    resumed = load_checkpoint(checkpoint, modules, optimizers, metadata=metadata, replay=replay)
    with torch.no_grad():
        actual = policy(history, selected_provider.motion_reference(state, contexts[0]), geometry).action
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    report = {"task": args.task, "live_motion_sampling": args.live_motion, "teacher_reset_noise": args.live_motion,
              "motion_keys": metadata["motion_keys"], "motion_start_frames": metadata["motion_start_frames"],
              "motion_lengths": metadata["motion_lengths"], "seed": args.seed, "num_envs": args.num_envs, "real_collection_steps": args.steps,
              "horizon": args.horizon, "wm_updates": args.wm_updates, "ae_loss": float(ae_loss.detach()),
              "wm_loss": float(wm_loss.detach()), "metrics": {k: float(v) if torch.is_tensor(v) else v for k, v in metrics.items()},
              "frozen_sonic_unchanged": True, "wm_encoder_gradient_isolation": True, "checkpoint": str(checkpoint),
              "resumed_iteration": resumed, "checkpoint_action_error": float((actual-expected).abs().max()),
              "replay_saved": True, "production_sampler_randomization_curriculum_ready": False,
              "full_production_training_ready": False}
    (run_dir/"smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print("Learning iteration 0: "+json.dumps(report, ensure_ascii=False), flush=True)
