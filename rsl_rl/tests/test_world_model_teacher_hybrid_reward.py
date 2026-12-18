# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Task-function oracle parity, FK velocities, hybrid labels and actor BPTT."""

import ast
import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn import functional as F

from rsl_rl.world_model_teacher import (
    ANALYTIC_REWARD_TERMS, LEARNED_REWARD_TERMS, AnalyticTermSpec, DifferentiableKinematics,
    HybridReward, JointWorldModel, PhysicalState, RewardInputLayout, WorldModelBatch, WorldModelConfig,
    update_world_model_normalizers, world_model_multistep_loss,
)
from rsl_rl.world_model_teacher.reward_contract import CONTEXT_FIELDS, MEMORY_FIELDS, PAPER_REWARD_DEPENDENCIES
from rsl_rl.world_model_teacher.rotations import mat_to_quat, quat_to_mat, so3_exp

ROOT = Path(__file__).resolve().parents[2]
MDP = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp"
BODY_NAMES = ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


def quat_mul(a, b):
    av, bv = a[..., 1:], b[..., 1:]
    return torch.cat((a[..., :1]*b[..., :1]-(av*bv).sum(-1, keepdim=True),
                      a[..., :1]*bv+b[..., :1]*av+torch.linalg.cross(av, bv)), -1)


def quat_inv(a):
    return torch.cat((a[..., :1], -a[..., 1:]), -1)/a.square().sum(-1, keepdim=True)


def quat_apply(a, x):
    t = 2*torch.linalg.cross(a[..., 1:], x)
    return x+a[..., :1]*t+torch.linalg.cross(a[..., 1:], t)


def heading(q):
    return F.normalize(torch.stack((q[..., 0], torch.zeros_like(q[..., 0]), torch.zeros_like(q[..., 0]), q[..., 3]), -1), dim=-1)


def original_functions():
    """Execute ORIGINAL task function ASTs; strip only imports/annotations.

    Keeps original calculations while avoiding Isaac/omni initialization.
    Quaternion primitives are independent Torch formulas, not the hybrid code.
    """
    namespace = {"torch": torch, "get_heading_q": heading, "quat_apply": quat_apply,
                 "quat_mul": quat_mul, "quat_inv": quat_inv, "SOLE_OFFSET_LOCAL": (.035, 0., -.035),
                 "_FOOT_BODY_NAMES": BODY_NAMES[1:3],
                 "_get_body_indexes": lambda command, names: [i for i, name in enumerate(command.cfg.body_names) if names is None or name in names],
                 "_finite_reward": lambda value: torch.nan_to_num(value, nan=0., posinf=0., neginf=0.),
                 "terrain_curriculum_level_gate": lambda env, **kw: env.level,
                 "SceneEntityCfg": lambda *a, **kw: NS(body_ids=[1, 2], **kw)}
    def angular_error(a, b):
        delta = quat_mul(a, quat_inv(b))
        return 2*torch.atan2(delta[..., 1:].norm(dim=-1), delta[..., 0].abs())
    namespace["quat_error_magnitude"] = angular_error

    class RemoveImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return None
        def visit_Import(self, node):
            return None

    selected = {
        "tracking_z.py": {"body_pos_relative_robot_anchored"},
        "adapt_lead_rewards.py": {"track_error_relative_body_pos", "track_error_relative_body_ori"},
        "keybody_rewards.py": {"_gauss_from_unit_sq", "_lin_vel_xy_sigma", "_motion_cmd", "robot_sole_pos_w", "ref_sole_pos_w"}
            | {"track_sonic_anchor_pos_xy_neg_gaussian", "track_sonic_anchor_rel_z_neg_gaussian", "track_anchor_ori_neg_gaussian",
               "track_relative_body_pos_neg_gaussian", "track_relative_body_ori_neg_gaussian", "track_sonic_anchor_pos_xy_gaussian",
               "track_sonic_anchor_rel_z_gaussian", "track_sonic_anchor_ori_gaussian", "track_sonic_anchor_lin_vel_xy",
               "track_relative_body_pos_gaussian", "track_relative_body_ori_gaussian", "track_relative_body_lin_vel_gaussian",
               "track_relative_body_ang_vel_gaussian"},
        "balanced_terrain_rewards.py": {"terrain_tracking_deadzone", "_pos_gauss_with_deadzone",
            "track_relative_body_pos_gaussian_lower_level_deadzone", "track_relative_body_ori_gaussian_lower_level_deadzone"},
        "perceptive_rewards.py": {"meta_action_rate_on_low_ref_lin_vel_xy_l2"},
    }
    for filename, wanted in selected.items():
        nodes = [RemoveImports().visit(node) for node in ast.parse((MDP/filename).read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in wanted]
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        ast.fix_missing_locations(code)
        exec(compile(code, str(MDP/filename), "exec"), namespace)
    namespace["ensure_two_foot_entity"] = lambda env, cfg, **kw: cfg or NS(name="robot", body_ids=[1, 2])
    namespace["sanitize_nonfinite"] = torch.nan_to_num
    return namespace


@pytest.fixture
def fixture(tmp_path):
    torch.manual_seed(27)
    # A 29-joint connected URDF with both moving and fixed links; no external assets.
    links = ["pelvis"] + list(BODY_NAMES[1:]) + [f"aux{i}" for i in range(24)]
    xml = ["<robot name='test'>"] + [f"<link name='{name}'/>" for name in links]
    for i in range(29):
        parent = "pelvis" if i < 3 else links[i]
        xml.append(f"<joint name='joint{i}' type='revolute'><parent link='{parent}'/><child link='{links[i+1]}'/>"
                   f"<origin xyz='0.1 0.03 -0.04' rpy='0.1 0.2 0.05'/><axis xyz='0 1 0'/></joint>")
    xml += ["<link name='fixed_tip'/><joint name='fixed' type='fixed'><parent link='right_wrist_yaw_link'/><child link='fixed_tip'/><origin xyz='0.1 0 0'/></joint>", "</robot>"]
    path = tmp_path/"robot.urdf"
    path.write_text("".join(xml))
    kin = DifferentiableKinematics(str(path), tuple(f"joint{i}" for i in range(29)), BODY_NAMES).double()
    n, b = 3, len(BODY_NAMES)
    state = PhysicalState(torch.randn(n, 3, dtype=torch.float64), so3_exp(torch.randn(n, 3, dtype=torch.float64)*.2),
                          torch.randn(n, 3, dtype=torch.float64)*.2, torch.randn(n, 3, dtype=torch.float64)*.3,
                          torch.randn(n, 29, dtype=torch.float64)*.2, torch.randn(n, 29, dtype=torch.float64)*.3)
    com = torch.randn(n, b, 3, dtype=torch.float64)*.04
    bodies = kin(state, com)
    fields = {name: torch.zeros(n, 2, dtype=torch.float64) for name in CONTEXT_FIELDS+MEMORY_FIELDS}
    ref_q = mat_to_quat(so3_exp(torch.randn(n, b, 3, dtype=torch.float64)*.3))
    fields["reference_bodies"] = torch.cat((bodies.position+.03*torch.randn_like(bodies.position), ref_q,
                                              bodies.linear_velocity+.1, bodies.angular_velocity-.2), -1)
    fields["reference_anchor"] = fields["reference_bodies"][:, 0].clone()
    fields["reference_body_orientation_target"] = mat_to_quat(so3_exp(torch.randn(n, b, 3, dtype=torch.float64)*.15))
    fields["future_reference"] = fields["reference_bodies"][:, None].expand(n, 4, b, 13).clone()
    fields["body_com"] = com
    fields["terrain_metadata"] = torch.tensor([[0., 1.], [.5, 1.], [1., 1.]], dtype=torch.float64)
    fields["previous_action"] = torch.randn(n, 29, dtype=torch.float64)*.1
    fields["previous_residual"] = torch.randn(n, 29, dtype=torch.float64)*.1
    fields["joint_limits"] = torch.tensor([-.1, .1], dtype=torch.float64).expand(n, 29, 2)
    fields["reference_contact"] = torch.tensor([[[1., 1.], [0., 1.]]], dtype=torch.float64).expand(n, 2, 2)
    layout = RewardInputLayout.resolve(fields, tuple(PAPER_REWARD_DEPENDENCIES))
    upper, lower = (0, 3, 4, 5), (1, 2)
    specs = []
    for name in ANALYTIC_REWARD_TERMS:
        params, ids = {}, ()
        weight = .5
        if name == "track_sonic_anchor_pos_xy": params = {"std_xy": .3, "maha_coef": 1.}
        elif name == "track_sonic_anchor_rel_z": params = {"std_z": .5, "maha_coef": 1.}
        elif name == "track_sonic_anchor_lin_vel_xy": params, weight = {"std_v": 1., "maha_coef": 1.}, 1.
        elif name == "track_sonic_anchor_ori": params = {"std": .4, "maha_coef": 1.}
        elif name.startswith("track_sonic_"):
            ids = lower if "lower" in name else upper
            quantity = name.split("_", 3)[-1]
            stds = {"pos": .45 if "lower" in name else .3, "ori": .5 if "lower" in name else .4,
                    "lin_vel": 1.5 if "lower" in name else 1., "ang_vel": 3.925 if "lower" in name else 3.14}
            params = {"std": stds[quantity], "maha_coef": 1.}
            if name == "track_sonic_lower_pos": params |= {"dead_lo": .02, "dead_hi": .1}
            if name == "track_sonic_lower_ori": params |= {"dead_lo": .1, "dead_hi": .3}
        elif name == "action_rate_l2": weight = -.05
        elif name == "residual_rate_low_ref_vel_xy": params, weight = {"max_ref_lin_vel_xy": .1}, -3.
        elif name == "joint_limit": weight = -10.
        elif name == "anti_shake_ang_vel": params, ids, weight = {"threshold": .1}, (4, 5), -.005
        elif name == "foot_ref_stance_gate": weight = 1e-6
        specs.append(AnalyticTermSpec(name, weight, params, ids, tuple(range(29))))
    hybrid = HybridReward(layout, kin, reference_body_names=BODY_NAMES, terms=tuple(specs), step_dt=.02)
    return hybrid, state, fields, bodies


def test_fk_com_velocities_match_finite_difference(fixture):
    hybrid, state, fields, bodies = fixture
    dt = 1e-6
    following = PhysicalState(state.position+dt*state.linear_velocity,
                              so3_exp(dt*state.angular_velocity) @ state.rotation,
                              state.linear_velocity, state.angular_velocity,
                              state.joint_position+dt*state.joint_velocity, state.joint_velocity)
    next_bodies = hybrid.kinematics(following, fields["body_com"])
    p0 = bodies.position+(bodies.rotation @ fields["body_com"].unsqueeze(-1)).squeeze(-1)
    p1 = next_bodies.position+(next_bodies.rotation @ fields["body_com"].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close((p1-p0)/dt, bodies.linear_velocity, atol=3e-7, rtol=3e-6)


def test_all_analytic_tracking_terms_match_original_task_function_oracles(fixture):
    hybrid, state, fields, bodies = fixture
    ns = original_functions()
    action, control = torch.randn(3, 29, dtype=torch.float64)*.1, torch.randn(3, 29, dtype=torch.float64)*.1
    command = NS(cfg=NS(body_names=BODY_NAMES), anchor_pos_w=fields["reference_anchor"][..., :3],
                 anchor_quat_w=fields["reference_anchor"][..., 3:7], anchor_lin_vel_w=fields["reference_anchor"][..., 7:10],
                 body_pos_w=fields["reference_bodies"][..., :3], body_quat_w=fields["reference_bodies"][..., 3:7],
                 body_lin_vel_w=fields["reference_bodies"][..., 7:10], body_ang_vel_w=fields["reference_bodies"][..., 10:13],
                 body_quat_relative_w=fields["reference_body_orientation_target"],
                 robot_anchor_pos_w=bodies.position[:, 0], robot_anchor_quat_w=mat_to_quat(bodies.rotation[:, 0]),
                 robot_anchor_lin_vel_w=bodies.linear_velocity[:, 0],
                 robot_body_pos_w=bodies.position, robot_body_quat_w=mat_to_quat(bodies.rotation),
                 robot_body_lin_vel_w=bodies.linear_velocity, robot_body_ang_vel_w=bodies.angular_velocity)
    env = NS(device="cpu", command_manager=NS(get_term=lambda name: command), level=fields["terrain_metadata"][:, 0],
             scene={"robot": NS(data=NS(body_pos_w=bodies.position, body_quat_w=mat_to_quat(bodies.rotation)))},
             _last_meta_action=control, _prev_meta_action=fields["previous_residual"])
    actual = hybrid.analytic_from_bodies(state, bodies, fields, action, control)
    from rsl_rl.world_model_teacher.reward_contract import PAPER_REWARD_FUNCTION_NAMES
    for i, term in enumerate(hybrid.terms):
        name, params = term.name, dict(term.params)
        if name.startswith("track_sonic_"):
            if term.body_indices:
                params["body_names"] = [BODY_NAMES[index] for index in term.body_indices]
            if name == "track_sonic_anchor_rel_z": params["asset_cfg"] = NS(name="robot", body_ids=[1, 2])
            raw = ns[PAPER_REWARD_FUNCTION_NAMES[name]](env, **params)
        elif name == "residual_rate_low_ref_vel_xy":
            raw = ns["meta_action_rate_on_low_ref_lin_vel_xy_l2"](env, **params)
        elif name == "action_rate_l2": raw = (action-fields["previous_action"]).square().sum(-1)
        elif name == "joint_limit": raw = (F.relu(-.1-state.joint_position)+F.relu(state.joint_position-.1)).sum(-1)
        elif name == "anti_shake_ang_vel": raw = F.relu(bodies.angular_velocity[:, [4, 5]].norm(dim=-1)-.1).square().mean(-1)
        else: raw = torch.ones(3, dtype=torch.float64)
        torch.testing.assert_close(actual[:, i], raw*term.weight*.02, atol=2e-8, rtol=2e-6, msg=name)


def test_hybrid_bptt_and_no_double_weighting(fixture):
    hybrid, state, fields, bodies = fixture
    context, memory = hybrid.layout.pack(fields)
    hybrid = hybrid.float()
    state = PhysicalState(*(value.float() for value in state))
    model = JointWorldModel(WorldModelConfig(context_dim=context.shape[-1], memory_dim=memory.shape[-1],
                                            control_dim=29, hidden_dims=(32,)))
    for head in (model.state_head, model.reward_head): torch.nn.init.normal_(head.weight, std=.01)
    model.requires_grad_(False)
    action = torch.randn(3, 29, requires_grad=True)
    prediction = model(state, torch.zeros(3, 16, 4, 4), action, context, memory=memory, control=action)
    output = hybrid(prediction, context, memory, action, action)
    torch.testing.assert_close(output.learned_components.sum(-1), prediction.learned_reward)
    torch.testing.assert_close(output.total, output.analytic_components.sum(-1)+prediction.learned_reward)
    history = hybrid.layout.unpack(output.next_memory, MEMORY_FIELDS)
    torch.testing.assert_close(history["previous_action"], action)
    torch.testing.assert_close(history["previous_residual"], action)
    tracking_columns = [i for i, name in enumerate(hybrid.analytic_names) if name.startswith("track_sonic_")]
    tracking_gradient = torch.autograd.grad(output.analytic_components[:, tracking_columns].sum(), action, retain_graph=True)[0]
    assert torch.isfinite(tracking_gradient).all() and tracking_gradient.abs().sum() > 0
    output.total.mean().backward()
    assert torch.isfinite(action.grad).all() and action.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    assert set(ANALYTIC_REWARD_TERMS).isdisjoint(LEARNED_REWARD_TERMS)
    assert set(ANALYTIC_REWARD_TERMS) | set(LEARNED_REWARD_TERMS) == set(PAPER_REWARD_DEPENDENCIES)
    assert (len(ANALYTIC_REWARD_TERMS), len(LEARNED_REWARD_TERMS)) == (17, 11)


def test_reward_head_supervises_only_learned_terms_and_requires_component_labels():
    from test_world_model_teacher_dynamics import windows, tiny_model
    batch, model = windows(), tiny_model()
    baseline = world_model_multistep_loss(model, batch)
    # Add an analytic term with deliberately huge targets: neither normalized
    # WM loss nor learned reward statistics may train on this term or total.
    batch.reward_components = torch.cat((batch.reward_components, torch.full((2, 3, 1), 1e6)), -1)
    batch.reward_term_names += ("track_sonic_anchor_pos_xy",)
    batch.reward += 1e6
    changed = world_model_multistep_loss(model, batch)
    for name in baseline: torch.testing.assert_close(changed[name], baseline[name])
    update_world_model_normalizers(model, batch)
    torch.testing.assert_close(model.reward_norm.mean, torch.full((11,), 2.))
    with pytest.raises(ValueError, match="per-term"):
        world_model_multistep_loss(model, replace(batch, reward_components=None))
    with pytest.raises(ValueError, match="only the learned"):
        WorldModelConfig(context_dim=0, reward_term_names=("track_sonic_anchor_pos_xy",))


def test_runtime_builder_resolves_cfg_weights_body_intersection_and_joint_order(fixture, tmp_path):
    from test_world_model_teacher_collection import bridge
    hybrid, state, fields, bodies = fixture
    names = ("track_sonic_anchor_pos_xy", "anti_shake_ang_vel", "joint_limit")
    configs = {
        names[0]: NS(weight=.73, params={"command_name": "motion", "std_xy": .27, "maha_coef": 1.}),
        names[1]: NS(weight=-.006, params={"command_name": "motion", "body_names": ["head_link", "left_wrist_yaw_link"], "threshold": 1.2}),
        names[2]: NS(weight=-9., params={"asset_cfg": NS(name="robot", joint_ids=[1, 4])}),
    }
    adapter = bridge.PaperBaselineSnapshotAdapter.__new__(bridge.PaperBaselineSnapshotAdapter)
    adapter.layout = replace(hybrid.layout, reward_names=names)
    adapter.reward_names = names
    adapter.command = NS(cfg=NS(body_names=BODY_NAMES, anchor_body="pelvis"))
    adapter.env = NS(device="cpu", step_dt=.02,
                     scene={"robot": NS(body_names=BODY_NAMES, joint_names=hybrid.kinematics.joint_names)},
                     reward_manager=NS(get_term_cfg=lambda name: configs[name]))
    result = adapter.build_hybrid_reward(str(tmp_path/"robot.urdf"))
    assert result.terms[0].weight == .73 and result.terms[0].params["std_xy"] == .27
    assert result.terms[1].body_indices == (4,)  # absent head ignored, as original helper
    assert result.terms[2].joint_indices == (1, 4)
    assert "asset_cfg" in configs[names[2]].params  # original config never mutated


def test_hybrid_checkpoint_safe_load_and_component_order_binding(fixture):
    hybrid, state, fields, bodies = fixture
    data = io.BytesIO()
    torch.save(hybrid.state_dict(), data)
    data.seek(0)
    hybrid.load_state_dict(torch.load(data, weights_only=True))
    ctx, mem = hybrid.layout.pack(fields)
    hybrid = hybrid.float()
    state = PhysicalState(*(value.float() for value in state))
    config = WorldModelConfig(context_dim=ctx.shape[-1], memory_dim=mem.shape[-1], control_dim=29, hidden_dims=(16,))
    model = JointWorldModel(config)
    action = torch.zeros(3, 29)
    prediction = model(state, torch.zeros(3, 16, 4, 4), action, ctx, memory=mem, control=action)
    with pytest.raises(ValueError, match="ordering"):
        hybrid(prediction._replace(reward_term_names=prediction.reward_term_names[::-1]), ctx, mem, action, action)
    reordered = JointWorldModel(replace(config, reward_term_names=config.reward_term_names[::-1]))
    with pytest.raises(ValueError, match="ordering"):
        reordered.load_state_dict(model.state_dict())
