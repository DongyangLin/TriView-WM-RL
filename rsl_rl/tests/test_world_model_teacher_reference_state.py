# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Original Teacher F path/cache/sidecar behavior, including partial resets."""

import ast
import importlib.util
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from types import ModuleType

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


shared = load(BASE/"teacher_reference_state.py", "shared_teacher_path")
old = load(Path(__file__).parent/"fixtures/teacher_reference_original.py", "original_teacher_path")
resets = load(BASE/"teacher_reset_state.py", "shared_teacher_reset")


def state(base):
    class Adapter(base):
        def _rsi_xy_rebase_enabled(self):
            return True
    cmd = Adapter()
    cmd.num_envs, cmd.device = 3, "cpu"
    cmd._traj_buf_ready = False
    cmd._traj_sync_step = cmd._path_prog_commit_step = -1
    cmd._rsi_xy_rebase_active = True
    cmd.motion_ids = torch.zeros(3, dtype=torch.long)
    cmd.motion_start_time_steps = torch.tensor([0, 47, 599])
    cmd.time_steps = torch.zeros(3, dtype=torch.long)
    cmd.motion_anchor_body_index = 0
    t = torch.arange(600)*.02
    sequence = torch.stack((t.cos(), t.sin(), t*0+.8), -1)[:, None, :]
    origins = torch.tensor([[10., 20., 0.], [30., -10., .3], [-7., 6., -.2]])
    cmd.rsi_xy_anchor = sequence[cmd.motion_start_time_steps, 0, :2].clone()
    cmd.robot_anchor_pos_w = origins+torch.tensor([.02, -.01, .8])
    yaw = torch.tensor([0., .7, -.8])
    cmd.robot_anchor_quat_w = torch.stack(((yaw/2).cos(), yaw*0, yaw*0, (yaw/2).sin()), -1)
    cmd._env = NS(common_step_counter=0, scene=NS(env_origins=origins))
    cmd.motion_lib = NS(get_time_step_total=lambda ids: torch.full_like(ids, 600), get_body_pos_w=lambda ids, frames: sequence[frames])
    cmd.reference_contact_events = NS(frame_offsets=torch.tensor([0, 600]),
                                      contact_mask=torch.stack((torch.arange(600)%2 == 0, torch.arange(600)%2 == 1), -1),
                                      contact_confidence=torch.full((600, 2), .8))
    return cmd


def test_shared_path_projection_time_target_and_sidecar_match_original():
    current, original = state(shared.TeacherPathReferenceState), state(old.TeacherPathReferenceState)
    ids = torch.arange(3)
    for cmd in (current, original):
        cmd._rebuild_aligned_ref_paths(ids)
    for name in ("traj_ref_xy", "traj_ref_cumlen", "traj_ref_n_pts", "traj_ref_rel_idx"):
        torch.testing.assert_close(getattr(current, name), getattr(original, name), atol=0, rtol=0)
    assert current.traj_ref_n_pts.tolist() == [512, 512, 1]
    xy = current.robot_anchor_pos_w[:, :2]+torch.tensor([.12, -.04])
    for kwargs in ({}, {"center_s": torch.tensor([1., 2., 0.]), "band_s": .2}):
        for a, b in zip(current.project_robot_onto_ref_path(xy, **kwargs), original.project_robot_onto_ref_path(xy, **kwargs)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    for cmd in (current, original):
        cmd.time_steps = torch.tensor([7, 24, 99])
    torch.testing.assert_close(current.ref_path_target_arclength(), original.ref_path_target_arclength(), atol=0, rtol=0)
    torch.testing.assert_close(current.reference_contact_mask(), original.reference_contact_mask(), atol=0, rtol=0)
    torch.testing.assert_close(current.reference_contact_confidence(), original.reference_contact_confidence(), atol=0, rtol=0)
    # Last clip frame is clamped instead of reading another motion's sidecar.
    torch.testing.assert_close(current.reference_contact_mask()[2], current.reference_contact_events.contact_mask[-1].float())


def test_partial_path_reset_and_per_step_commits_preserve_other_envs():
    cmd = state(shared.TeacherPathReferenceState)
    cmd._rebuild_aligned_ref_paths(torch.arange(3))
    cmd.traj_robot_xy_hist.fill_(7)
    cmd.traj_robot_hist_len.fill_(5)
    cmd._reset_robot_hist(torch.tensor([0, 2]))
    assert cmd.traj_robot_xy_hist[1].eq(7).all() and cmd.traj_robot_hist_len[1] == 5
    assert cmd.traj_robot_hist_len[[0, 2]].eq(0).all()
    cmd.sync_traj_robot_history()
    once = cmd.traj_robot_hist_len.clone()
    cmd.sync_traj_robot_history()
    torch.testing.assert_close(cmd.traj_robot_hist_len, once)
    cmd.commit_path_progress_state(torch.ones(3), torch.ones(3)*2)
    cmd.commit_path_progress_state(torch.ones(3)*99, torch.ones(3)*99)
    torch.testing.assert_close(cmd.traj_s_proj_prev, torch.ones(3))
    cmd._env.common_step_counter += 1
    cmd.commit_path_progress_state(torch.ones(3)*3, torch.ones(3)*4)
    torch.testing.assert_close(cmd.traj_s_proj_prev, torch.ones(3)*3)


def original_reset_namespace():
    source = (Path(__file__).parent/"fixtures/teacher_reward_state_original.py").read_text()
    class RemoveImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return node if node.module == "__future__" else None
    tree = RemoveImports().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    ns = {}
    exec(compile(tree, "original_teacher_reset", "exec"), ns)
    return ns


def reset_env():
    env = NS(num_envs=3, device="cpu", _sidecar_illegal_cache_step=12,
             _foothold_actual_clearance_cache="old", _foothold_actual_v4_clearance_cache="old")
    resets.reset_sidecar_contact_reward_state(env)
    resets.reset_anchor_xy_recovery_reward_state(env)
    for name in resets._SIDECAR_STATE_NAMES+resets._SIDECAR_EP_STATE_NAMES:
        getattr(env, name).fill_(7)
    env._r4_anchor_xy_recovery_prev_error.fill_(3)
    env._r4_anchor_xy_recovery_valid.fill_(True)
    env._sidecar_illegal_cache_step = 12
    env.masks = []
    env._foothold_actual_target_state = NS(reset=lambda mask: env.masks.append(mask.clone()))
    return env


def test_teacher_reward_cache_subset_reset_matches_original_full_hook():
    current, original = reset_env(), reset_env()
    ids = torch.tensor([0, 2])
    ns = original_reset_namespace()
    cmd = ns["OriginalReset"]()
    cmd._env, cmd.num_envs, cmd.device = original, 3, "cpu"
    cmd._env_ids_to_tensor = lambda value: torch.as_tensor(value, dtype=torch.long)
    cmd._reset_contact_event_reward_caches(ids)
    resets.reset_teacher_reward_caches(current, ids)
    for name in resets._SIDECAR_STATE_NAMES+resets._SIDECAR_EP_STATE_NAMES+(
        "_r4_anchor_xy_recovery_prev_error", "_r4_anchor_xy_recovery_valid"):
        torch.testing.assert_close(getattr(current, name), getattr(original, name), atol=0, rtol=0)
    assert current._sidecar_illegal_cache_step is None
    assert not hasattr(current, "_foothold_actual_clearance_cache")
    assert not hasattr(current, "_foothold_actual_v4_clearance_cache")
    assert current._sidecar_contact_accum_actual_s[1].eq(7).all()
    torch.testing.assert_close(current.masks[0], original.masks[0])


def test_teacher_f_native_cache_future_reference_and_profile_guard(tmp_path):
    # Pure backend protocol fixture; actual GPU scene is checked separately.
    package = ModuleType("native_teacher_reference_test")
    package.__path__ = [str(BASE)]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__+".world_model_native_reference")
    from test_world_model_teacher_hybrid_reward import quat_mul, quat_inv, quat_apply, heading
    ops = NS(quat_mul=quat_mul, quat_inv=quat_inv, quat_apply=quat_apply, get_heading_q=heading)
    source = ast.parse((BASE/"perceptive_sonic_env_cfg.py").read_text())
    names = next(ast.literal_eval(node.value) for node in source.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "_SONIC_BODY_NAMES")
    positions = np.zeros((100, len(names), 3), dtype=np.float32)
    positions[..., 0] = np.arange(100)[:, None]*.1
    positions[..., 2] = .8
    quaternions = np.zeros((100, len(names), 4), dtype=np.float32)
    quaternions[..., 0] = 1
    metadata = {"teacher_profile": "Paper_baseline1EnvCfg", "target_fps": 50, "frame_indices": [0, 60]}
    fixture = tmp_path/"reference.npz"
    def save(profile):
        np.savez(fixture, body_names=np.array(names), joint_names=np.array([f"joint{i}" for i in range(29)]), metadata=np.array(json.dumps(metadata|{"teacher_profile": profile})),
                 all_joint_position=np.zeros((100, 29), dtype=np.float32), all_joint_velocity=np.zeros((100, 29), dtype=np.float32),
                 all_body_position=positions, all_body_quaternion=quaternions,
                 all_body_linear_velocity=positions*0, all_body_angular_velocity=positions*0,
                 contact_mask=np.stack((np.arange(100)%2 == 0, np.arange(100)%2 == 1), -1),
                 contact_confidence=np.ones((100, 2), dtype=np.float32)*.75)
    save("Paper_baseline1EnvCfg")
    origins = torch.tensor([[10., 20., 0.], [-10., 30., .2], [6., -7., .4]])
    pose = torch.cat((origins, torch.zeros(3, 3), torch.ones(3, 1)), -1)
    robot = NS(body_names=names, joint_names=[f"joint{i}" for i in range(29)], data=NS(joint_pos=NS(torch=torch.zeros(3, 29)), root_link_pose_w=NS(torch=pose)))
    class Scene(dict):
        pass
    scene = Scene(robot=robot)
    scene.device, scene.env_origins = "cpu", origins
    initialization = {"rsi_xy_anchor": [[0., 0.], [6., 0.], [0., 0.]]}
    cmd = module.TeacherFReferenceState(scene, NS(), fixture, initialization, quaternion_ops=ops)
    assert cmd.num_bodies == 14 and cmd.num_future_frames == 10 and cmd.frame_skips == 5
    torch.testing.assert_close(cmd.traj_ref_xy[:, 0], origins[:, :2])
    future = cmd.body_pos_w_multi_future.reshape(3, 10, 14, 3)
    torch.testing.assert_close(future[:, 0], cmd.body_pos_w)
    assert cmd.future_time_steps[1, -1] == 99
    cache = cmd.body_quat_relative_w.clone()
    cmd.advance_reference()
    torch.testing.assert_close(cmd.body_quat_relative_w, cache)
    torch.testing.assert_close(cmd.reference_contact_mask()[0], torch.tensor([0., 1.]))
    cmd._env._sidecar_contact_accum_actual_s.fill_(9)
    cmd.traj_robot_xy_hist.fill_(7)
    cmd.reset_reference_caches(torch.tensor([0]))
    assert cmd._env._sidecar_contact_accum_actual_s[0].eq(0).all()
    assert cmd._env._sidecar_contact_accum_actual_s[1:].eq(9).all()
    assert cmd.traj_robot_xy_hist[1:].eq(7).all()
    save("Paper_baseline1NoSweptEnvCfg")
    with pytest.raises(ValueError, match="Teacher F"):
        module.TeacherFReferenceState(scene, NS(), fixture, initialization, quaternion_ops=ops)
