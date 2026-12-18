# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Original 101-frame termination, total-force rewards and native reset protocol."""

import ast
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic"


def package():
    name = "teacher_native_reward_test"
    if name not in sys.modules:
        module = ModuleType(name)
        module.__path__ = [str(BASE)]
        sys.modules[name] = module
    return name


def original_no_progress():
    source = (Path(__file__).parent/"fixtures/teacher_termination_original.py").read_text()
    class NoIsaacImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return node if node.module == "__future__" else None
        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
                return None
            return self.generic_visit(node)
    tree = NoIsaacImports().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    class Base:
        def __init__(self, *args):
            pass
    ns = {"ManagerTermBase": Base}
    exec(compile(tree, "original_teacher_termination", "exec"), ns)
    return ns["PersistentPathNoProgress"]


def test_original_101_frame_stall_termination_and_subset_reset():
    current_class = importlib.import_module(package()+".teacher_termination_state").TeacherPathNoProgressState
    cmd = NS(anchor_pos_w=torch.zeros(3, 3), robot_anchor_pos_w=torch.zeros(3, 3))
    env = NS(num_envs=3, device="cpu", step_dt=.02, command_manager=NS(get_term=lambda _: cmd))
    params = dict(command_name="motion", window_seconds=2., window_progress_threshold=.5,
                  persistence_seconds=.75, min_window_reference_displacement=.2)
    cfg = NS(params=params)
    current, original = current_class(cfg, env), original_no_progress()(cfg, env)
    assert current.history_length == 101
    first = None
    for step in range(150):
        cmd.anchor_pos_w[:2, 0] = step*.02
        cmd.robot_anchor_pos_w[1, 0] = step*.02  # env1 keeps up; env2 has stationary reference
        actual, expected = current(env, **params), original(env, **params)
        torch.testing.assert_close(actual, expected)
        if actual[0] and first is None:
            first = step
        assert not actual[1:].any()
    assert first == 137  # 101-frame window + ceil(.75/.02) persistence, zero-indexed
    for term in (current, original):
        term.reset(torch.tensor([0]))
    assert current.valid_steps[0] == 0 and current.valid_steps[1] == 101
    torch.testing.assert_close(current(env, **params), original(env, **params))
    assert current.persistence_counter[0] == 0


def test_total_force_contact_history_is_not_replaced_by_normal_force():
    module = importlib.import_module(package()+".teacher_legacy_rewards")
    total = torch.zeros(2, 3, 2, 3)
    total[0, 0, 0, 0] = 30.  # tangential impulse, only in historical sample
    normal = torch.zeros_like(total)
    env = NS(scene=NS(sensors={"contact": NS(data=NS(net_forces_w_history=total, net_normal_forces_w_history=normal))}))
    cfg = NS(name="contact", body_ids=[0, 1])
    torch.testing.assert_close(module.undesired_contacts(env, 20., cfg), torch.tensor([1, 0]))


def test_native_teacher_data_view_preserves_link_pose_com_velocity_and_wxyz():
    module = importlib.import_module(package()+".world_model_native_views")
    native = NS(root_link_pose_w=NS(torch=torch.tensor([[4., 5., .8, 0., 0., 0., 1.]])),
                root_com_vel_w=NS(torch=torch.tensor([[1., 2., 3., 4., 5., 6.]])),
                body_link_pose_w=NS(torch=torch.tensor([[[4., 5., .8, 0., 0., 0., 1.]]])),
                body_com_vel_w=NS(torch=torch.tensor([[[1., 2., 3., 4., 5., 6.]]])),
                body_link_vel_w=NS(torch=torch.zeros(1, 1, 6)))
    view = module.TeacherDataView(native)
    torch.testing.assert_close(view.root_quat_w, torch.tensor([[1., 0., 0., 0.]]))
    torch.testing.assert_close(view.projected_gravity_b, torch.tensor([[0., 0., -1.]]))
    torch.testing.assert_close(view.body_lin_vel_w, torch.tensor([[[1., 2., 3.]]]))
    assert not torch.equal(view.body_lin_vel_w, view.body_link_lin_vel_w)


def test_lazy_mdp_preserves_all_original_public_exports():
    tree = ast.parse((BASE/"mdp/__init__.py").read_text())
    actual = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_EXPORTS")
    expected = json.loads((Path(__file__).parent/"fixtures/teacher_mdp_exports.json").read_text())
    assert {key: list(value) for key, value in actual.items()} == expected
