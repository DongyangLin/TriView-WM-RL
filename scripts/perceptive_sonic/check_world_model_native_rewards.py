# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Teacher F real rewards, termination, pre-reset collector and replay check.

Deterministic original-motion fixture; no policy training, curriculum or domain
randomization acceptance. Learned-term ground truth is used ONLY as a hybrid
composition oracle, never as an imagined-policy reward implementation.
"""

import argparse
import json
import os
import random
import numpy as np
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"rsl_rl"))
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sonic-root", type=Path, default=Path.home()/"humanoid/GRAIL/imports/SONIC")
parser.add_argument("--check-numerical-recovery", action="store_true")
parser.add_argument("--numerical-injection", choices=("nan","finite"), default="nan")
parser.add_argument("--training-features", action="store_true")
parser.add_argument("--live-motion", action="store_true", help="Use original MotionLibRobot catalog sampling and Teacher reset noise")
parser.add_argument("--max-motions", type=int, default=4)
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=16)
parser.add_argument("--full-terrain", action="store_true")
parser.add_argument("--check-hybrid-fk", action="store_true", help="Also compare full FK-composed hybrid oracle; separate from measured-body formula parity")
parser.add_argument("--rsi-fixture", type=Path, default=ROOT/".cache/world_model_native_scene/teacher_rsi.npz")
parser.add_argument("--output", type=Path, default=ROOT/"logs/runtime_checks/world_model_native_teacher_f_rewards.json")
add_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 3 or args.steps < 4:
    parser.error("Need >=3 envs and >=4 steps for failure/timeout/unaffected-row checks")
sys.path.insert(0, str(args.sonic_root))

import torch
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import make_native_scene_cfg, make_native_sim_cfg, original_sonic_robot_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import PaperBaselineSnapshotAdapter, fingerprint_terrain_mesh
from rsl_rl.world_model_teacher import (ReplayConfig, WorldModelReplay, WorldModelCollector, GeometryAutoencoder,
    GeometryConfig, JointWorldModel, WorldModelConfig, update_world_model_normalizers, world_model_multistep_loss,
    BodyState, unflatten_state)
from rsl_rl.world_model_teacher.rotations import quat_to_mat
from rsl_rl.world_model_teacher.reward_contract import CONTEXT_FIELDS, MEMORY_FIELDS
from rsl_rl.world_model_teacher.reward_partition import component_indices

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
motion_bank = None
if args.live_motion:
    from unitree_rl_lab.tasks.perceptive_sonic.world_model_motion import TeacherMotionBank
    motion_bank = TeacherMotionBank(os.environ["PERCEPTIVE_SONIC_MOTION_LIBS"], args.sonic_root,
                                   num_envs=args.num_envs, device=args.device or "cuda:0", max_motions=args.max_motions)

cache = ROOT/".cache/world_model_native_scene"
robot_cfg, provenance = original_sonic_robot_cfg(args.sonic_root, cache)
scene_cfg = make_native_scene_cfg(robot_cfg, num_envs=args.num_envs, full_terrain=args.full_terrain)
sim_cfg = make_native_sim_cfg(args.device or "cuda:0", args)
with launch_simulation(sim_cfg, args):
    sim = SimulationContext(sim_cfg)
    scene = instantiate(scene_cfg)
    sim.reset()
    scene.update(.005)
    env = NativeTeacherFEnv(scene, sim, robot_cfg, args.rsi_fixture, quaternion_ops=qops, motion_bank=motion_bank, training_features=args.training_features)
    if motion_bank is not None:
        # Partial reset must update the selected motion/anchor/caches without
        # changing other environments' actual physics or reference identity.
        poses = scene["robot"].data.root_link_pose_w.torch.clone()
        joints = scene["robot"].data.joint_pos.torch.clone()
        identities = env.reference.motion_ids.clone()
        starts = env.reference.motion_start_time_steps.clone()
        env.reset(torch.tensor([0], device=env.device))
        torch.testing.assert_close(scene["robot"].data.root_link_pose_w.torch[1:], poses[1:], atol=1e-6, rtol=0)
        torch.testing.assert_close(scene["robot"].data.joint_pos.torch[1:], joints[1:], atol=1e-6, rtol=0)
        assert torch.equal(env.reference.motion_ids[1:], identities[1:])
        assert torch.equal(env.reference.motion_start_time_steps[1:], starts[1:])
        torch.testing.assert_close(env.reference.body_quat_w,
            motion_bank.lib.get_body_quat_w(env.reference.motion_ids, env.reference._frames()))
        max_start = (env.reference.motion_num_steps-env.max_episode_length).clamp(min=0)
        assert ((env.reference.motion_start_time_steps >= 0) & (env.reference.motion_start_time_steps <= max_start)).all()
    adapter = PaperBaselineSnapshotAdapter(env, physics_context=env.physics_context, height_query=env.geometry_query,
                                           scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query))
    first_snapshot = adapter.read()
    torch.testing.assert_close(first_snapshot.fields["physics"],env.physics_context())
    torch.testing.assert_close(first_snapshot.fields["joint_defaults"][:,0],env.default_position)
    expected_height = (scene.sensors["height_scanner"].data.pos_w.torch[:,2,None]
        -scene.sensors["height_scanner"].data.ray_hits_w.torch[...,2]-.5).clamp(-1.,5.).reshape(args.num_envs,16,16)
    torch.testing.assert_close(first_snapshot.height,expected_height)
    if env.dr is not None:
        assert (env.dr.defaults-env.dr.nominal_default).abs().max()>0
        assert (env.dr.coms-env.dr.nominal_com).abs().max()>0
        env.dr.check_fixed_properties()

    hybrid = adapter.build_hybrid_reward(provenance["urdf"])
    names = tuple(env.reward_manager.active_terms)
    learned_indices = component_indices(names, hybrid.predicted_term_names)
    analytic_indices = component_indices(names, hybrid.analytic_names)
    replay = WorldModelReplay(ReplayConfig(max(args.steps, 8), args.num_envs, (16, 16),
        adapter.layout.dimension(CONTEXT_FIELDS), adapter.layout.dimension(MEMORY_FIELDS), names,
        max_bytes=512*1024**2, device=env.device), schema_id=adapter.schema_id)
    adapter.install()
    collector = WorldModelCollector(adapter, env.step, replay)
    max_term_error = torch.zeros(len(analytic_indices), device=env.device)
    composition_error, fk_composition_error, reward_sum_error = 0., 0., 0.
    failures = timeouts = 0
    # Controlled fixtures: env0 reaches the original 1000-step time limit;
    # env1 violates the original orientation limit; other rows stay untouched.
    initial_levels = scene.terrain.terrain_levels.clone()
    env.episode_length_buf[0] = env.max_episode_length-1
    tilt = scene["robot"].data.root_link_pose_w.torch[1:2].clone()
    tilt[:, 3:7] = tilt.new_tensor([torch.sin(torch.tensor(.75)), 0., 0., torch.cos(torch.tensor(.75))])
    scene["robot"].write_root_link_pose_to_sim_index(root_pose=tilt, env_ids=torch.tensor([1], device=env.device))
    scene.write_data_to_sim()
    sim.forward()
    try:
        with torch.no_grad():
            for step in range(args.steps):
                before = adapter.read()
                if args.check_numerical_recovery and step == 2:
                    bad_velocity = scene["robot"].data.joint_vel.torch[2:3].clone()
                    bad_velocity[:,0] = float("nan") if args.numerical_injection == "nan" else 1e8
                    scene["robot"].write_joint_velocity_to_sim_index(velocity=bad_velocity,env_ids=torch.tensor([2],device=env.device))
                    scene.write_data_to_sim()
                    sim.forward()
                action = env.hold_action.clone()
                residual = torch.zeros_like(action)
                output = collector.collect(action, residual)
                after, reward, terminated, timeout, components = adapter.capture
                failures += int(terminated.sum())
                timeouts += int(timeout.sum())
                if step == 0:
                    assert timeout[0] and not terminated[0], (terminated, timeout)
                    assert terminated[1] and not timeout[1], (terminated, timeout)
                    assert env.episode_length_buf[:2].eq(0).all()
                    assert env.episode_length_buf[2:].eq(1).all()
                    penalty = components[:, names.index("is_terminated")]
                    assert penalty[0] == 0 and penalty[1] < 0, penalty
                    following = adapter.read()
                    assert not torch.allclose(after.state[:2], following.state[:2])
                    if args.training_features:
                        assert not replay.data["continuation"][0,2]
                        assert not torch.allclose(after.state[2],following.state[2])
                        if args.num_envs > 3:
                            torch.testing.assert_close(after.state[3:],following.state[3:],atol=1e-5,rtol=1e-5)
                        assert scene.terrain.terrain_levels[0] == initial_levels[0]+1
                        assert scene.terrain.terrain_levels[1] == (initial_levels[1]-1).clamp(min=0)
                        assert env.curriculum_updates >= 2 and env.dr.push_count == 0
                    else:
                        torch.testing.assert_close(after.state[2:], following.state[2:], atol=1e-5, rtol=1e-5)
                        assert replay.data["continuation"][0, 2:].all()
                bodies = after.fields["robot_bodies"]
                real_body = BodyState(bodies[..., :3], quat_to_mat(bodies[..., 3:7]), bodies[..., 7:10], bodies[..., 10:13])
                analytic = hybrid.analytic_from_bodies(unflatten_state(after.state), real_body, before.fields, action, residual)
                oracle_valid = before.valid & after.valid
                if args.check_numerical_recovery and step == 2:
                    assert not after.valid[2] and terminated[2] and env.numerical_resets>=1
                    assert components[2].eq(0).all()
                if args.check_numerical_recovery and step == 4:
                    assert after.valid[2], "Numerically reset world did not recover"
                errors = torch.where(oracle_valid[:,None],(analytic-components[:,analytic_indices]).abs(),0.).amax(0)
                max_term_error = torch.maximum(max_term_error, errors)
                composition_error = max(composition_error, float(torch.where(oracle_valid,(analytic.sum(-1)+components[:, learned_indices].sum(-1)-reward).abs(),0.).max()))
                if args.check_hybrid_fk:
                    context, memory = adapter.layout.pack(before.fields)
                    _, next_memory = adapter.layout.pack(after.fields)
                    oracle_prediction = SimpleNamespace(state=unflatten_state(after.state), memory=next_memory,
                        learned_reward_components=components[:, learned_indices], reward_term_names=hybrid.predicted_term_names)
                    mixed = hybrid(oracle_prediction, context, memory, action, residual)
                    fk_composition_error = max(fk_composition_error, float(torch.where(oracle_valid,(mixed.total-reward).abs(),0.).max()))
                reward_sum_error = max(reward_sum_error, float((components.sum(-1)-reward).abs().max()))
                assert torch.isfinite(components).all()
                print(f"[Teacher-F-reward] step {step+1}/{args.steps} analytic_error={float(errors.max()):.3g} fail={int(terminated.sum())} timeout={int(timeout.sum())}", flush=True)
    finally:
        adapter.uninstall()
    assert float(max_term_error.max()) < 1e-4, dict(zip(hybrid.analytic_names, max_term_error.tolist()))
    assert composition_error < 1e-4 and fk_composition_error < 1e-4 and reward_sum_error < 1e-5
    # One small WM fit on REAL collected windows, not a synthetic dynamics test.
    ae = GeometryAutoencoder(GeometryConfig(height_shape=(16, 16))).to(env.device)
    window = replay.sample_windows(min(8, args.num_envs*2), 4)
    ae_optimizer = torch.optim.Adam(ae.parameters(), lr=1e-4)
    heights = torch.cat((window["height"][window["valid"]], window["next_height"][window["valid"]]), 0)
    geometry_loss = ae.reconstruction_loss(heights)["loss"]
    geometry_loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in ae.parameters())
    ae_optimizer.step()
    ae_optimizer.zero_grad(set_to_none=True)
    # All latents/targets below must be regenerated AFTER this real-data AE step.
    batch = replay.to_world_model_batch(window, ae)
    model = JointWorldModel(WorldModelConfig(context_dim=batch.context.shape[-1], memory_dim=batch.memory.shape[-1],
                                            control_dim=29, hidden_dims=(64, 64))).to(env.device)
    update_world_model_normalizers(model, batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss = world_model_multistep_loss(model, batch)
    loss["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad is None for p in ae.parameters())
    optimizer.step()
    report = {"profile": "Paper_baseline1EnvCfg", "scope": "Live MotionLib transitions; NOT full training" if args.live_motion else "Real deterministic fixture transitions; NOT full training",
              "training_features":args.training_features,
              "curriculum_updates":env.curriculum_updates,
              "domain_randomization":env.dr.report() if env.dr is not None else None,
              "solver_parameter_readback":env.dr.audit_solver() if env.dr is not None else None,
              "actual_physics_context":True,"height_scan_original_formula":True,
              "live_motion_sampling": args.live_motion, "teacher_reset_noise": args.live_motion,
              "motion_keys": list(motion_bank.keys) if motion_bank is not None else None,
              "motion_start_frames": env.reference.motion_start_time_steps.tolist(),
              "motion_lengths": env.reference.motion_num_steps.tolist(),
              "num_envs": args.num_envs, "steps": args.steps, "full_terrain": args.full_terrain,
              "reward_names": names, "analytic_max_errors": dict(zip(hybrid.analytic_names, max_term_error.tolist())),
              "hybrid_ground_truth_composition_error": composition_error, "reward_component_sum_error": reward_sum_error,
              "hybrid_fk_ground_truth_composition_error": fk_composition_error if args.check_hybrid_fk else None,
              "observed_failures": failures, "observed_timeouts": timeouts,
              "numerical_recovery_checked":args.check_numerical_recovery,"numerical_resets":env.numerical_resets,
              "pre_reset_capture": True, "partial_reset_checked": True, "termination_history_length": 101,
              "wm_real_window_loss": float(loss["loss"].detach()), "wm_valid_transitions": int(loss["valid_transitions"]),
              "geometry_real_batch_loss": float(geometry_loss.detach()), "encoder_gradient_isolated_from_wm": True,
              "replay_bytes": replay.allocated_bytes, "reward_collector_passed": True,
              "production_sampling_randomization_curriculum_ready": False, "full_teacher_ready": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"[Teacher-F-reward] report: {args.output}", flush=True)
