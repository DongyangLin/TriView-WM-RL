# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Probe this project's Teacher RSI/asset/terrain/sensors on the native backend.

No motion commands/rewards/training yet. This is not a substitute task or an
acceptance claim for the full 28-term reward/collector pipeline.
"""

import argparse
import json
import os
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rsl_rl"))
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sonic-root", type=Path, default=Path.home()/"humanoid/GRAIL/imports/SONIC")
parser.add_argument("--num-envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=16)
parser.add_argument("--full-terrain", action="store_true")
parser.add_argument("--rsi-fixture", type=Path, default=ROOT/".cache/world_model_native_scene/teacher_rsi.npz")
parser.add_argument("--output", type=Path, default=ROOT/"logs/runtime_checks/world_model_native_teacher_rsi.json")
add_launcher_args(parser)
args = parser.parse_args()
sys.path.insert(0, str(args.sonic_root))

import torch
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import make_native_scene_cfg, make_native_sim_cfg, original_sonic_robot_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_reset import initialize_from_teacher_fixture
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_reference import TeacherFReferenceState
from gear_sonic.trl.utils import torch_transform as teacher_quaternion_ops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import physical_state_from_xyzw
from rsl_rl.world_model_teacher import DifferentiableKinematics
from rsl_rl.world_model_teacher.rotations import quat_to_mat

cache = ROOT/".cache/world_model_native_scene"
cache.mkdir(parents=True, exist_ok=True)
robot_cfg, provenance = original_sonic_robot_cfg(args.sonic_root, cache)
scene_cfg = make_native_scene_cfg(robot_cfg, num_envs=args.num_envs, full_terrain=args.full_terrain)
sim_cfg = make_native_sim_cfg(args.device or "cuda:0", args)
print("[native-probe] config ready", provenance, flush=True)

with launch_simulation(sim_cfg, args):
    sim = SimulationContext(sim_cfg)
    scene = instantiate(scene_cfg)
    sim.reset()
    scene.update(.005)
    robot = scene["robot"]
    parameter_errors = {}
    for attribute, config_attribute in (("joint_stiffness", "stiffness"), ("joint_damping", "damping"),
                                         ("joint_armature", "armature"), ("joint_effort_limits", "effort_limit_sim"),
                                         ("joint_vel_limits", "velocity_limit_sim")):
        expected = []
        for name in robot.joint_names:
            groups = [cfg for cfg in robot_cfg.actuators.values() if any(re.fullmatch(pattern, name) for pattern in cfg.joint_names_expr)]
            if len(groups) != 1:
                raise RuntimeError(f"Joint actuator mapping is ambiguous: {name}")
            value = getattr(groups[0], config_attribute)
            if isinstance(value, dict):
                matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
                if len(matches) != 1:
                    raise RuntimeError(f"Actuator parameter mapping is ambiguous: {name}/{attribute}")
                value = matches[0]
            expected.append(float(value))
        actual = getattr(robot.data, attribute).torch
        parameter_errors[attribute] = float((actual-actual.new_tensor(expected)).abs().max())
    import mujoco
    source_model = mujoco.MjModel.from_xml_path(provenance["asset_conversion"]["mjcf"])
    source_mass = [source_model.body_mass[mujoco.mj_name2id(source_model, mujoco.mjtObj.mjOBJ_BODY, name)] for name in robot.body_names]
    mass_error = float((robot.data.body_mass.torch-robot.data.body_mass.torch.new_tensor(source_mass)).abs().max())
    target, initial_pose, initialization = initialize_from_teacher_fixture(scene, sim, args.rsi_fixture)
    print("[native-probe] Teacher RSI initialization", initialization, flush=True)
    reference = TeacherFReferenceState(scene, sim, args.rsi_fixture, initialization, quaternion_ops=teacher_quaternion_ops)
    initial_orientation_target = reference.body_quat_relative_w.clone()
    initial_ref_path_error = float((reference.traj_ref_xy[:, 0]-reference.robot_anchor_pos_w[:, :2]).abs().max())
    initial_sidecar = reference.reference_contact_mask().clone()
    native_q = robot.data.root_link_pose_w.torch[:, 3:7]
    assert native_q.shape[-1] == 4
    kin = DifferentiableKinematics(provenance["urdf"], tuple(robot.joint_names), tuple(robot.body_names)).to(sim_cfg.device)
    errors = {name: 0. for name in ("position", "rotation", "com_velocity", "angular_velocity")}
    scanner_checks = {}
    peak_force, peak_speed, peak_root_displacement = 0., 0., 0.
    for step in range(args.steps):
        robot.set_joint_position_target_index(target=target)
        for _ in range(4):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(.005)
        pose, vel = robot.data.root_link_pose_w.torch, robot.data.root_link_vel_w.torch
        peak_speed = max(peak_speed, float(vel[:, :3].norm(dim=-1).max()))
        peak_root_displacement = max(peak_root_displacement, float((pose[:,2]-initial_pose[:,2]).abs().max()))
        peak_force = max(peak_force, float(scene["contact_forces"].data.net_forces_w.torch.norm(dim=-1).max()))
        state = physical_state_from_xyzw(pose, vel, robot.data.joint_pos.torch, robot.data.joint_vel.torch)
        bodies = kin(state, robot.data.body_com_pos_b.torch)
        native_pose = robot.data.body_link_pose_w.torch
        q = native_pose[..., 3:7]
        expected = (native_pose[..., :3], quat_to_mat(torch.cat((q[..., 3:], q[..., :3]), -1)),
                    robot.data.body_com_vel_w.torch[..., :3], robot.data.body_com_vel_w.torch[..., 3:])
        for name, actual, value in zip(errors, bodies, expected):
            errors[name] = max(errors[name], float((actual-value).abs().max()))
        for name in ("height_scanner", "left_height_scanner", "right_height_scanner"):
            value = scene[name].data.ray_hits_w
            value = value.torch if hasattr(value, "torch") else value
            scanner_checks[name] = {"shape": list(value.shape), "finite_fraction": float(torch.isfinite(value).all(-1).float().mean())}
        if step in (0, args.steps-1):
            print(f"[native-probe] step {step+1}/{args.steps}; FK {errors}; root_z={float(pose[:,2].mean()):.3f}", flush=True)
        reference._env.common_step_counter = step+1
        reference.sync_traj_robot_history()
        reference.advance_reference()
    contact = scene["contact_forces"].data
    forces = contact.net_forces_w.torch
    assert torch.isfinite(forces).all()
    checks = {"fk": max(errors.values()) < .02, "finite_forces": bool(torch.isfinite(forces).all()),
              "teacher_f_reference_path": initial_ref_path_error < 1e-5,
              "teacher_f_orientation_cache": bool(torch.equal(reference.body_quat_relative_w, initial_orientation_target)),
              "teacher_f_sidecar": bool(torch.isfinite(reference.reference_contact_confidence()).all()),
              "teacher_rsi_initialization": max(initialization["errors"].values()) < 1e-4,
              "original_actuator_parameters": max(parameter_errors.values()) < 1e-4,
              "original_body_masses": mass_error < 1e-4,
              "geometry_covered": all(check["finite_fraction"] > .99 for check in scanner_checks.values()),
              "contact_observed": peak_force > 1., "no_explosive_motion": peak_speed < 15. and peak_root_displacement < 1.}
    report = {"scope": "Current asset/PD + PaperBaseline terrain + native sensors; NOT full Teacher reward/training",
              "simulation_authority": "perceptive_sonic_env_cfg.py:PerceptiveSonicTeacherEnvCfg",
              "initialization_authority": "mdp/tracking_z.py:_reload_robot_rsi_state_from_starts/_finalize_reset_geometry",
              "initialization": initialization,
              "teacher_profile": reference.profile,
              "reference_cache": {"tracked_body_names": list(reference.cfg.body_names),
                                   "path_start_error": initial_ref_path_error,
                                   "path_points": reference.traj_ref_n_pts.tolist(),
                                   "robot_history_lengths": reference.traj_robot_hist_len.tolist(),
                                   "reference_anchor_z_offset": reference.reference_anchor_z_offset.tolist(),
                                   "initial_sidecar_contact": initial_sidecar.tolist(),
                                   "final_sidecar_contact": reference.reference_contact_mask().tolist(),
                                   "final_absolute_frames": reference.raw_absolute_frame().tolist(),
                                   "path_and_sidecar_reset_ready": True,
                                   "full_commandterm_and_sampling_ready": False},
              "provenance": provenance, "num_envs": args.num_envs, "control_steps": args.steps,
              "physics_dt": .005, "decimation": 4, "full_terrain": args.full_terrain,
              "use_mujoco_contacts": False,
              "body_names": list(robot.body_names), "joint_names": list(robot.joint_names),
              "native_quaternion_order": "xyzw", "wm_quaternion_order": "wxyz", "fk_max_errors": errors,
              "actuator_max_errors": parameter_errors, "body_mass_max_error": mass_error,
              "scanners": scanner_checks, "contact_force_shape": list(forces.shape),
              "contact_history_shape": list(contact.net_forces_w_history.torch.shape),
              "contact_peak_force": peak_force, "peak_root_speed": peak_speed,
              "peak_root_z_displacement": peak_root_displacement, "checks": checks, "scene_passed": all(checks.values()),
              "full_teacher_ready": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(f"[native-probe] report: {args.output}", flush=True)
    assert all(checks.values()), checks
