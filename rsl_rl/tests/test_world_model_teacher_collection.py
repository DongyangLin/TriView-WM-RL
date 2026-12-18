# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Reward-conditioning omissions, raw replay and pre-reset collection timing."""

import ast
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS, ModuleType

import pytest
import torch

from rsl_rl.world_model_teacher import (
    GeometryAutoencoder, GeometryConfig, JointWorldModel, ReplayConfig, WorldModelCollector,
    WorldModelConfig, WorldModelReplay, world_model_multistep_loss,
)
from rsl_rl.world_model_teacher.reward_contract import (
    CONTEXT_FIELDS, MEMORY_FIELDS, PAPER_REWARD_DEPENDENCIES, PAPER_REWARD_FUNCTION_NAMES, RewardInputLayout,
)
from rsl_rl.world_model_teacher.state import PhysicalState, invariant_features

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/world_model_bridge.py"
_bridge_package = ModuleType("wm_bridge_package")
_bridge_package.__path__ = [str(BRIDGE.parent)]
sys.modules[_bridge_package.__name__] = _bridge_package
spec = importlib.util.spec_from_file_location("wm_bridge_package.world_model_bridge", BRIDGE)
bridge = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bridge
spec.loader.exec_module(bridge)


def fields(n=2):
    result = {name: torch.zeros(n, 2) for name in CONTEXT_FIELDS + MEMORY_FIELDS}
    result["reference_bodies"] = torch.zeros(n, 3, 13)
    result["future_reference"] = torch.zeros(n, 4, 3, 13)
    result["previous_action"] = torch.zeros(n, 29)
    result["previous_residual"] = torch.zeros(n, 29)
    result["episode_clock"] = torch.zeros(n, 3)
    return result


def test_reward_dependency_manifest_covers_exact_current_paper_objective():
    tree = ast.parse((ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/perceptive_sonic_env_cfg.py").read_text())
    names = set()
    functions = {}
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name in ("PerceptiveSonicRewardsCfg", "PaperBaselineRewardsCfg"):
            for item in cls.body:
                if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
                    if isinstance(item.value, ast.Call):
                        names.add(item.targets[0].id)
                        func = next(kw.value for kw in item.value.keywords if kw.arg == "func")
                        functions[item.targets[0].id] = ast.unparse(func).split(".")[-1]
                    elif isinstance(item.value, ast.Constant) and item.value.value is None:
                        names.discard(item.targets[0].id)
                        functions.pop(item.targets[0].id, None)
    assert names == set(PAPER_REWARD_DEPENDENCIES)
    assert len(names) == 28
    assert functions == PAPER_REWARD_FUNCTION_NAMES
    source = ast.parse((ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/teacher_reset_state.py").read_text())
    # New hidden sidecar state must not silently escape the snapshot adapter.
    values = {item.targets[0].id: ast.literal_eval(item.value) for item in source.body
              if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
              and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str)}
    state_names = next(item.value for item in source.body if isinstance(item, ast.Assign)
                       and isinstance(item.targets[0], ast.Name) and item.targets[0].id == "_SIDECAR_STATE_NAMES")
    assert set(bridge.SIDECAR_ATTRIBUTES) == {values[element.id] for element in state_names.elts}


def test_missing_reference_geometry_history_and_unknown_rewards_fail():
    raw = fields()
    names = tuple(PAPER_REWARD_DEPENDENCIES)
    layout = RewardInputLayout.resolve(raw, names)
    for omitted in ("reference_bodies", "future_reference", "foot_scans", "sidecar_memory", "path_progress"):
        with pytest.raises(ValueError, match="fields"):
            layout.pack({name: value for name, value in raw.items() if name != omitted})
    with pytest.raises(ValueError, match="Unaudited reward"):
        RewardInputLayout.resolve(raw, ("new_reward",))
    raw["future_reference"] = raw["future_reference"][:, :3]
    with pytest.raises(ValueError, match=">=4"):
        RewardInputLayout.resolve(raw, names)


def test_unvalidated_isaac3_state_convention_is_rejected_before_collection():
    bridge.require_validated_task_state_convention(NS())
    for backend in ("newton", "physx"):
        with pytest.raises(RuntimeError, match="xyzw"):
            bridge.require_validated_task_state_convention(NS(__backend_name__=backend))


def test_native_xyzw_boundary_keeps_world_position_and_link_velocity():
    pose = torch.tensor([[4., -2., .8, 0., 0., 2**-.5, 2**-.5]])
    velocity = torch.tensor([[1., 2., 3., 4., 5., 6.]])
    state = bridge.physical_state_from_xyzw(pose, velocity, torch.zeros(1, 29), torch.zeros(1, 29))
    torch.testing.assert_close(state.position, pose[:, :3])
    torch.testing.assert_close(state.linear_velocity, velocity[:, :3])
    torch.testing.assert_close(state.angular_velocity, velocity[:, 3:])
    torch.testing.assert_close(state.rotation[0], torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), atol=2e-7, rtol=1e-6)


def test_identical_latent_cannot_hide_different_ref_raw_geometry_history_or_world_xy():
    raw = fields()
    layout = RewardInputLayout.resolve(raw, tuple(PAPER_REWARD_DEPENDENCIES))
    model = JointWorldModel(WorldModelConfig(context_dim=layout.dimension(CONTEXT_FIELDS),
                                            memory_dim=layout.dimension(MEMORY_FIELDS), control_dim=29,
                                            hidden_dims=(16,), latent_shape=(1, 2, 2)))
    state = PhysicalState(torch.zeros(2, 3), torch.eye(3).expand(2, 3, 3),
                          torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 29), torch.zeros(2, 29))
    z, action, control = torch.zeros(2, 1, 2, 2), torch.zeros(2, 29), torch.zeros(2, 29)
    context, memory = layout.pack(raw)
    original = model.inputs(state, z, action, context, memory=memory, control=control)
    for name in ("reference_bodies", "future_reference", "foot_scans", "torso_scan", "sidecar_memory", "path_progress", "physics"):
        altered = {key: value.clone() for key, value in raw.items()}
        altered[name] += 1
        c, m = layout.pack(altered)
        assert not torch.equal(model.inputs(state, z, action, c, memory=m, control=control), original)
    moved = state._replace(position=state.position + torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(invariant_features(moved), invariant_features(state))
    assert not torch.equal(model.inputs(moved, z, action, context, memory=memory, control=control), original)
    assert not torch.equal(model.inputs(state, z, action, context, memory=memory, control=control+1), original)
    with pytest.raises(ValueError, match="memory"):
        model(state, z, action, context)


def replay_config(steps=4, n=2, context_dim=3, memory_dim=5, reward_terms=2):
    return ReplayConfig(steps, n, (4, 4), context_dim, memory_dim, ("action_rate_l2", "is_terminated"), max_bytes=10**8)


def transition(replay, tick):
    data = {name: torch.zeros(replay.config.num_envs, *shape, dtype=dtype) for name, (shape, dtype) in replay.spec.items()}
    data["state"][:, 3] = data["next_state"][:, 3] = 1.
    data["state"][:, 0] = tick
    data["next_state"][:, 0] = tick+1
    data["height"].fill_(tick*.1)
    data["next_height"].fill_((tick+1)*.1)
    data["episode_step"].fill_(tick)
    data["valid"].fill_(True)
    data["continuation"].fill_(True)
    data["reward_components"].fill_(.25)
    data["reward"].fill_(.5)
    return data


def test_raw_replay_wrap_identity_budget_atomic_add_and_latest_ae_encoding():
    cfg = replay_config(steps=3)
    with pytest.raises(ValueError, match="budget"):
        WorldModelReplay(replace(cfg, max_bytes=1), schema_id="test")
    replay = WorldModelReplay(cfg, schema_id="test")
    for tick in range(4):
        data = transition(replay, tick)
        replay.add(data, schema_id="test")
        data["height"].fill_(99)  # no alias to source env data
    window = replay.windows(torch.tensor([0]), torch.tensor([0]), 3)
    torch.testing.assert_close(window["state"][0, :, 0], torch.tensor([1., 2., 3.]))
    assert window["height"].max() < 1
    ae = GeometryAutoencoder(GeometryConfig(height_shape=(4, 4)))
    batch = replay.to_world_model_batch(window, ae)
    old = batch.geometry.clone()
    with torch.no_grad():
        ae.encoder[-1].bias.add_(1)
    latest = replay.to_world_model_batch(window, ae)
    torch.testing.assert_close(latest.geometry, old+1)
    torch.testing.assert_close(latest.next_geometry, ae.encode(window["next_height"]))
    assert not latest.geometry.requires_grad
    model = JointWorldModel(WorldModelConfig(context_dim=cfg.context_dim, memory_dim=cfg.memory_dim,
                                            control_dim=29, hidden_dims=(16,), reward_term_names=("is_terminated",)))
    result = world_model_multistep_loss(model, latest)
    result["loss"].backward()
    assert model.memory_head.weight.grad is not None
    assert all(p.grad is None for p in ae.parameters())
    bad = transition(replay, 4)
    bad["reward_components"].fill_(1.)
    before, ptr = replay.data["state"].clone(), replay.ptr
    with pytest.raises(ValueError, match="do not sum"):
        replay.add(bad, schema_id="test")
    assert replay.ptr == ptr and torch.equal(before, replay.data["state"])


@pytest.mark.parametrize("boundary", ["episode", "gap", "push", "end"])
def test_window_boundaries_cut_recursive_chain(boundary):
    replay = WorldModelReplay(replay_config(), schema_id="test")
    for tick in range(3):
        data = transition(replay, tick)
        if boundary == "episode" and tick >= 1:
            data["episode_id"].fill_(1)
        if boundary == "gap" and tick >= 1:
            data["episode_step"] += 2
        if boundary == "push" and tick == 0:
            data["continuation"].fill_(False)
        if boundary == "end" and tick == 0:
            data["episode_end"].fill_(True)
        replay.add(data, schema_id="test")
    window = replay.windows(torch.tensor([0]), torch.tensor([0]), 3)
    ae = GeometryAutoencoder(GeometryConfig(height_shape=(4, 4)))
    batch = replay.to_world_model_batch(window, ae)
    assert torch.equal(batch.mask(), torch.tensor([[True, False, False]]))


class FakeAdapter:
    """Real bridge hook on a tiny autoresetting environment, not a physics test."""

    def __init__(self):
        self.num_envs = 2
        self.raw = fields()
        self.layout = RewardInputLayout.resolve(self.raw, ("action_rate_l2", "is_terminated"))
        self.schema_id = "fake"
        self.capture = None
        self.pos = torch.zeros(2)
        self.step_count = torch.zeros(2)
        self.calls = 0
        self.reward_manager = NS(compute=self.compute)
        self.termination_manager = NS(terminated=torch.zeros(2, dtype=torch.bool), time_outs=torch.zeros(2, dtype=torch.bool))
        self.env = self
        self._original_compute = None
        self._last_meta_action = torch.zeros(2, 29)
        self._prev_meta_action = torch.zeros(2, 29)

    def read(self):
        state = torch.zeros(2, 71)
        state[:, 3] = 1
        state[:, 0] = self.pos
        raw = {name: value.clone() for name, value in self.raw.items()}
        raw["episode_clock"][:, 0] = self.step_count
        return bridge.WorldModelSnapshot(state, self.pos[:, None, None].expand(2, 4, 4).clone(), raw, torch.ones(2, dtype=torch.bool))

    def compute(self, dt):
        self.calls += 1
        self.reward_manager._step_reward = torch.tensor([[1., -3.], [1., 0.]])
        return self.reward_manager._step_reward.sum(-1)*dt

    install = bridge.PaperBaselineSnapshotAdapter.install
    uninstall = bridge.PaperBaselineSnapshotAdapter.uninstall
    prepare_action = bridge.PaperBaselineSnapshotAdapter.prepare_action
    clear_ended = bridge.PaperBaselineSnapshotAdapter.clear_ended

    def step(self, action):
        self.raw["previous_action"].copy_(action)
        self.pos += 1
        self.step_count += 1
        self.termination_manager.terminated = torch.tensor([True, False])
        self.termination_manager.time_outs = torch.tensor([False, True])
        reward = self.reward_manager.compute(.02)
        term, timeout = self.termination_manager.terminated.clone(), self.termination_manager.time_outs.clone()
        self.pos.fill_(100.)  # autoreset state must NOT be stored as next_state
        self.step_count.zero_()
        return None, reward, term, timeout, {}


def test_real_capture_hook_collects_pre_reset_once_and_restores_manager():
    adapter = FakeAdapter()
    replay = WorldModelReplay(replay_config(context_dim=adapter.layout.dimension(CONTEXT_FIELDS),
                                            memory_dim=adapter.layout.dimension(MEMORY_FIELDS)), schema_id="fake")
    original = adapter.reward_manager.compute
    adapter.install()
    try:
        collector = WorldModelCollector(adapter, adapter.step, replay)
        collector.collect(torch.ones(2, 29)*.3, torch.ones(2, 29)*.1)
        assert adapter.calls == 1
        torch.testing.assert_close(replay.data["next_state"][0, :, 0], torch.ones(2))
        assert torch.equal(replay.data["terminated"][0], torch.tensor([True, False]))
        assert replay.data["episode_end"][0].all()
        torch.testing.assert_close(replay.data["next_height"][0], torch.ones(2, 4, 4))
        torch.testing.assert_close(replay.data["action"][0], torch.ones(2, 29)*.3)
        assert not adapter._last_meta_action.any()
        assert collector.episode_ids.eq(1).all()
    finally:
        adapter.uninstall()
    assert adapter.reward_manager.compute is original


def test_snapshot_adapter_reads_real_named_sources_without_com_or_latent_substitution():
    n, bodies, joints = 2, 3, 29
    quat = torch.zeros(n, bodies, 4)
    quat[..., 0] = 1
    pos = torch.zeros(n, bodies, 3)
    data = NS(body_pos_w=pos, body_quat_w=quat, body_lin_vel_w=torch.ones_like(pos)*9,
              body_ang_vel_w=torch.zeros_like(pos), body_link_pos_w=pos,
              body_link_quat_w=quat, body_link_lin_vel_w=torch.ones_like(pos)*2,
              body_link_ang_vel_w=torch.zeros_like(pos), joint_pos=torch.zeros(n, joints),
              joint_vel=torch.zeros(n, joints), default_joint_pos=torch.zeros(n, joints), default_joint_vel=torch.zeros(n, joints), joint_acc=torch.zeros(n, joints),
              body_com_pos_b=torch.zeros(n, bodies, 3),
              soft_joint_pos_limits=torch.zeros(n, joints, 2))
    names = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]
    robot = NS(data=data, body_names=names, joint_names=[str(i) for i in range(joints)])
    command = NS(cfg=NS(body_names=names), num_bodies=bodies, num_future_frames=4,
                 future_joint_reference=torch.zeros(n, 10, 58),
                 body_quat_relative_w=quat.clone(),
                 body_pos_w=pos.clone(), body_quat_w=quat.clone(), body_lin_vel_w=torch.zeros_like(pos),
                 body_ang_vel_w=torch.zeros_like(pos), anchor_pos_w=pos[:, 0].clone(),
                 anchor_quat_w=quat[:, 0].clone(), anchor_lin_vel_w=torch.zeros(n, 3), anchor_ang_vel_w=torch.zeros(n, 3),
                 robot_anchor_pos_w=pos[:, 0], robot_anchor_quat_w=quat[:, 0],
                 body_pos_w_multi_future=pos[:, None].expand(n, 4, bodies, 3).clone(),
                 body_quat_w_multi_future=quat[:, None].expand(n, 4, bodies, 4).clone(),
                 body_lin_vel_w_multi_future=torch.zeros(n, 4, bodies, 3), body_ang_vel_w_multi_future=torch.zeros(n, 4, bodies, 3),
                 reference_contact_mask=lambda: torch.ones(n, 2), reference_contact_confidence=lambda: torch.ones(n, 2),
                 time_steps=torch.zeros(n), motion_num_steps=torch.ones(n)*100, motion_start_time_steps=torch.zeros(n))
    sensors = {name: NS(data=NS(ray_hits_w=torch.zeros(n, count, 3), pos_w=torch.zeros(n,3))) for name, count in
               (("height_scanner", 256), ("left_height_scanner", 36), ("right_height_scanner", 36))}
    contact = NS(net_forces_w=torch.zeros(n, bodies, 3), net_forces_w_history=torch.zeros(n, 3, bodies, 3))
    for name in ("current_contact_time", "last_contact_time", "current_air_time", "last_air_time"):
        setattr(contact, name, torch.zeros(n, bodies))
    sensors["contact_forces"] = NS(data=contact)

    class Scene(dict):
        pass

    scene = Scene(robot=robot)
    scene.sensors, scene.env_origins = sensors, torch.zeros(n, 3)
    scene.terrain = NS(cfg=NS(terrain_generator=NS(sub_terrains={"flat": None})),
                       terrain_types=torch.zeros(n, dtype=torch.long), terrain_levels=torch.zeros(n), max_terrain_level=12)
    progress = NS(history_index=0, history_length=101, robot_xy_history=torch.zeros(101, n, 2),
                  reference_xy_history=torch.zeros(101, n, 2), valid_steps=torch.zeros(n), persistence_counter=torch.zeros(n))
    def action_rate_l2():
        pass

    env = NS(scene=scene, num_envs=n, device="cpu", episode_length_buf=torch.zeros(n), max_episode_length=1000,
             _perceptive_sonic_terrain_type_names_by_column=["flat"],
             command_manager=NS(get_term=lambda name: command),
             action_manager=NS(action=torch.zeros(n, 29)),
             termination_manager=NS(get_term_cfg=lambda name: NS(func=progress)),
             reward_manager=NS(active_terms=("action_rate_l2",),
                               get_term_cfg=lambda name: NS(func=action_rate_l2, weight=-.05, params={})))
    adapter = bridge.PaperBaselineSnapshotAdapter(env, physics_context=torch.ones(n, 5),
                                                  height_query=NS(sample_heights=lambda xy: torch.zeros(xy.shape[0]),
                                                                  live_mesh_backed=True, preserve_misses=True),
                                                  scene_fingerprint="0"*64)
    before = adapter.read()
    torch.testing.assert_close(before.state[:, 7:10], torch.ones(n, 3)*2)  # link, not COM=9
    assert before.valid.all()
    assert before.fields["contact_force_history"].shape == (n, 3, bodies, 3)
    assert before.fields["foot_scans"].shape == (n, 2, 36, 4)
    assert before.fields["sidecar_memory"].shape == (n, 2, 9)
    assert before.fields["path_progress"].shape == (n, 406)
    command.body_pos_w_multi_future[:, 1:, :, 2] += .2
    changed = adapter.read()
    assert not torch.equal(before.fields["future_reference"], changed.fields["future_reference"])
    env._sidecar_contact_accum_actual_s = torch.ones(n, 2)
    assert not torch.equal(before.fields["sidecar_memory"], adapter.read().fields["sidecar_memory"])


@pytest.mark.parametrize("push", [False, True])
def test_collector_next_memory_uses_advanced_reference_and_cuts_post_reward_push(push):
    adapter = FakeAdapter()
    replay = WorldModelReplay(replay_config(context_dim=adapter.layout.dimension(CONTEXT_FIELDS),
                                            memory_dim=adapter.layout.dimension(MEMORY_FIELDS)), schema_id="fake")

    def step(action):
        adapter.raw["previous_action"].copy_(action)
        adapter.pos += 1
        adapter.step_count += 1
        adapter.raw["future_path_terrain"] += 1
        adapter.raw["previous_residual"].copy_(adapter._last_meta_action)
        reward = adapter.reward_manager.compute(.02)
        # command advancement happens AFTER capture; it changes query points.
        adapter.raw["future_path_terrain"] += 10
        adapter.raw["future_reference"] += 1
        if push:
            adapter.pos += 5
        return None, reward, adapter.termination_manager.terminated.clone(), adapter.termination_manager.time_outs.clone(), {}

    adapter.install()
    try:
        collector = WorldModelCollector(adapter, step, replay)
        collector.collect(torch.ones(2, 29)*.3, torch.ones(2, 29)*.1)
        expected = {key: value.clone() for key, value in adapter.raw.items()}
        expected["episode_clock"][:, 0] = adapter.step_count
        if push:
            expected["future_path_terrain"] -= 10
        _, memory = adapter.layout.pack(expected)
        torch.testing.assert_close(replay.data["next_memory"][0], memory)
        assert replay.data["continuation"][0].eq(not push).all()
        torch.testing.assert_close(replay.data["next_state"][0, :, 0], torch.ones(2))
    finally:
        adapter.uninstall()
