# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Initialization parity with this project's original tracking_z Teacher code."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[2]
path = ROOT/"source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/world_model_spawn.py"
spec = importlib.util.spec_from_file_location("teacher_spawn_math", path)
spawn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spawn)


def original_snap_functions():
    # Compare to the pre-extraction repository implementation, not a second
    # hand-written oracle matching the new helper's implementation.
    source = (Path(__file__).parent/"fixtures/teacher_spawn_original.py").read_text()
    class NoImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return None
    names = {"snap_command_root_z_to_terrain", "snap_robot_feet_clearance_to_terrain"}
    nodes = [NoImports().visit(node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(tree)
    ns = {"torch": torch, "_get_body_indexes": lambda *args: [1, 2], "make_height_query_for_env": lambda env: env.query}
    exec(compile(tree, "original_teacher_tracking_z", "exec"), ns)
    return ns


def command():
    root = torch.arange(39, dtype=torch.float32).reshape(3, 13)/10
    body = torch.tensor([[[0., 0., .8], [.1, 0., .1], [.2, .1, .2]],
                         [[1., 2., 1.], [1.1, 2., .9], [1.2, 2.1, .8]],
                         [[2., 3., 2.], [2.1, 3., .1], [2.2, 3.1, .2]]])
    robot = NS(data=NS(root_state_w=root.clone(), body_pos_w=body.clone()))
    robot.find_bodies = lambda *a, **kw: ([1, 2], [])
    robot.write_root_state_to_sim = lambda value, env_ids: robot.data.root_state_w.__setitem__(env_ids, value)
    env = NS(scene=NS(env_origins=torch.zeros(3, 3), write_data_to_sim=lambda: None), sim=NS(forward=lambda: None))
    env.query = NS(sample_heights=lambda xy: .3*xy[:, 0]+.2*xy[:, 1]-.5)
    return NS(robot=robot, device="cpu", _env=env, anchor_pos_w=body[:, 0], body_pos_w=body)


def test_reference_z_snap_matches_original_teacher_and_preserves_other_state():
    original = original_snap_functions()["snap_command_root_z_to_terrain"]
    cmd, ids = command(), torch.tensor([0, 2])
    before = cmd.robot.data.root_state_w.clone()
    terrain = cmd._env.query.sample_heights(before[ids, :2])
    expected = spawn.reference_root_z(terrain, cmd.anchor_pos_w[ids, 2], cmd.body_pos_w[ids][:, [1, 2], 2])
    original(cmd, ids)
    torch.testing.assert_close(cmd.robot.data.root_state_w[ids, 2], expected, atol=0, rtol=0)
    torch.testing.assert_close(cmd.robot.data.root_state_w[:, 3:], before[:, 3:], atol=0, rtol=0)
    torch.testing.assert_close(cmd.robot.data.root_state_w[1], before[1], atol=0, rtol=0)


def test_zero_dof_standing_snap_can_drop_root_and_matches_original_teacher():
    original = original_snap_functions()["snap_robot_feet_clearance_to_terrain"]
    cmd, ids = command(), torch.tensor([0, 1, 2])
    before = cmd.robot.data.root_state_w.clone()
    feet = cmd.robot.data.body_pos_w[:, [1, 2]]
    terrain = cmd._env.query.sample_heights(feet[..., :2].reshape(-1, 2)).reshape(3, 2).amax(-1)
    expected = spawn.standing_root_z(before[:, 2], terrain, feet[..., 2])
    original(cmd, ids)
    torch.testing.assert_close(cmd.robot.data.root_state_w[:, 2], expected, atol=0, rtol=0)
    assert (expected < before[:, 2]).any()


def test_frame_zero_mid_clip_xy_preserves_noise_and_uses_matching_rsi_anchor():
    origins = torch.tensor([[10., 20.], [-10., 30.]])
    frame0 = torch.tensor([[3., 5.], [2., -7.]])
    midclip = frame0 + torch.tensor([[4., 2.], [-3., 1.]])
    noise = torch.tensor([[.01, -.02], [-.03, .04]])
    for anchor in (frame0, midclip):
        actual = spawn.rebase_rsi_xy(origins+anchor+noise, anchor, origins)
        torch.testing.assert_close(actual, origins+noise)
        torch.testing.assert_close(spawn.rebase_rsi_xy(origins+anchor+noise, anchor, origins, evaluating=True), origins)
    wrong = spawn.rebase_rsi_xy(origins+frame0+noise, midclip, origins)
    assert not torch.allclose(wrong, origins+noise)
