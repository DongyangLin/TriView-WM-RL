# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""TriView-RSSM offline integration check with a replay on CPU.

The source replay is read-only. Its mesh and SONIC must match byte-for-byte.
Legacy observations are reconstructed from recorded states. This tests shapes,
causality, reward semantics and gradient flow, never policy performance.
"""
import argparse
from copy import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from triview.rssm.model import pack_sensor
from triview.rssm.mechanics import contact_features
from triview.rssm.policy import SensorController
from triview.rssm.replay import RSSMReplay
from triview.training import (AnalyticTermSpec, DifferentiableKinematics, HybridReward, RewardInputLayout,
    CompactReplayConfig, CompactInputProvider, CompactLayout, ReferencePhysics, TrackingTask, ValueCritic)
from triview.training.compact_loss import compact_multistep_loss, update_compact_normalizers
from triview.training.compact_task import FailureConfig
from triview.training.compact_trainer import CompactStart, compact_actor_critic_update
from triview.training.reference_context import ReferenceFrames
from triview.training.rotations import quat_to_mat, yaw_mat
from triview.training.state import unflatten_state
from triview.training.trainer import ImaginedUpdateConfig
from triview.sim.rewards.grounded_physics import PhysicsRewardModel
from triview.sim.rewards.grounded_terrain import TerrainRewardModel
from triview.sim.bridge.snapshot import fingerprint_terrain_mesh
from triview.sim.rewards.config import reward_and_termination_configs
from triview.sim.backend.scene import original_sonic_robot_cfg, make_native_scene_cfg
from triview.sim.runner import TriViewTrainingConfig, build_triview_modules


class BackwardOnly:
    """Collect gradients from the production BPTT routine without any updates."""
    def __init__(self, module):
        self.module = module

    def zero_grad(self, set_to_none):
        self.module.zero_grad(set_to_none=set_to_none)

    def step(self):
        pass


def mesh_query(cfg, expected, cache):
    if cache is None:
        from isaaclab.terrains import TerrainGenerator
        scene = TerrainGenerator(cfg, device='cpu')
        v, f = scene.terrain_mesh.vertices, scene.terrain_mesh.faces
    else:
        with np.load(cache, allow_pickle=False) as arrays:
            v, f = arrays['vertices'], arrays['faces']
    mesh = wp.Mesh(points=wp.array(np.asarray(v, dtype=np.float32), dtype=wp.vec3, device='cpu'),
                   indices=wp.array(np.asarray(f, dtype=np.int32).ravel(), dtype=wp.int32, device='cpu'))
    query = NS(_mesh=mesh)
    if fingerprint_terrain_mesh(query) != expected:
        raise ValueError("Reconstructed terrain differs from the saved world. Refusing to relabel.")
    return query


def motor_constants(cfg, joint_names):
    def get(name, field):
        group, = [g for g in cfg.actuators.values() if any(re.fullmatch(p, name) for p in g.joint_names_expr)]
        value = getattr(group, field)
        if isinstance(value, dict):
            value, = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
        return float(value)
    values = {key: torch.tensor([get(name, field) for name in joint_names]) for key, field in (
        ('joint_stiffness', 'stiffness'), ('joint_damping', 'damping'),
        ('joint_effort_limits', 'effort_limit_sim'), ('joint_armature', 'armature'))}
    # Match WorldModelNativeEnv. Rounding gains before division changes the
    # commanded position by an ulp, enough to branch on a different mesh face.
    values['action_scale'] = torch.tensor([
        .25*get(name, 'effort_limit_sim')/get(name, 'stiffness') for name in joint_names])
    return values


def build(saved, args):
    import mujoco
    meta, state = saved['metadata'], saved['modules']['task']
    if meta.get("runner_version") in (14, 15, 16):
        from triview.rssm.contact_decoder import validate_layout
        validate_layout(meta)
    cfg, source = original_sonic_robot_cfg(args.sonic_root, args.cache)
    if hashlib.sha256(args.sonic_base.read_bytes()).hexdigest() != meta['sonic_sha256']:
        raise ValueError("SONIC checkpoint mismatch")
    scene = make_native_scene_cfg(cfg, num_envs=args.batch, full_terrain=not getattr(args, "small_terrain", False))
    query = mesh_query(scene.terrain.terrain_generator, meta['scene_fingerprint'], args.mesh)
    _, joints, bodies = state['analytic.kinematics._extra_state']
    kin = DifferentiableKinematics(source['urdf'], joints, bodies)
    spec = state['analytic._extra_state']
    engine = HybridReward(RewardInputLayout(**spec['layout']), kin,
        reference_body_names=tuple(bodies[i] for i in spec['ref_to_robot']),
        terms=tuple(AnalyticTermSpec(**v) for v in spec['terms']),
        step_dt=spec['step_dt'], predicted_term_names=spec['predicted_term_names'])
    physics = ReferencePhysics(*(state['physics.'+key] for key in (
        'default_position', 'default_velocity', 'nominal_mass', 'nominal_com', 'joint_limits')),
        state['physics._extra_state']['torso_id'])
    spec = state['_extra_state']
    layout = CompactLayout(**spec['layout'])
    task = TrackingTask(layout, physics, engine, spec['termination_weight'],
                              FailureConfig(**spec['failure']), spec['contact_weights'], spec['critic_frame'])
    task.load_state_dict(state, strict=True)
    # The v19 snapshot does not pack fixed PD gains or inertias. Resolve them
    # from the source G1 declaration and merged MJCF, never from learned weights.
    mj = mujoco.MjModel.from_xml_path(source['asset_conversion']['mjcf'])
    ids = [mj.body(name).id for name in bodies]
    torch.testing.assert_close(torch.Tensor(mj.body_mass[ids]), physics.nominal_mass, atol=2.e-5, rtol=2.e-5)
    axes = quat_to_mat(torch.Tensor(mj.body_iquat[ids]))
    inertia = axes @ torch.diag_embed(torch.Tensor(mj.body_inertia[ids])) @ axes.mT
    motor = motor_constants(cfg, joints)
    task.register_buffer('action_scale', motor['action_scale'], persistent=False)
    terrain = scene.terrain.terrain_generator
    native = {name: NS(cfg=getattr(scene, name)) for name in
              ('height_scanner', 'left_height_scanner', 'right_height_scanner')}
    class Scanners(dict):
        pass
    native = Scanners(native)
    native.env_origins = torch.zeros(1, 3)
    native.terrain = NS(cfg=scene.terrain)
    terms, _ = reward_and_termination_configs()
    manager = NS(get_term_cfg=lambda name: getattr(terms, name))
    env = NS(device='cpu', decimation=4, step_dt=.02, native_scene=native, reward_manager=manager)
    task.grounded_terrain = TerrainRewardModel(env, query, bodies, engine.anchor_index, engine.foot_indices,
                                                  source['urdf'], mesh_mode=True)
    task.physics_rewards = PhysicsRewardModel(manager, .02, tuple(terrain.sub_terrains))
    sensor_dim = saved['replay']['config']['physical_sensor_dim']
    task.undesired_contact_count = sensor_dim-6-sum('ankle' in name for name in joints)
    if meta.get("lineage") == "triview_v1":
        from scripts.export import load_controller
        from triview.rssm.decoders import KinematicRSSM, V1Config

        from triview.training.observation_noise import ObservationNoise

        noise = meta["training_contract"]["noise"]
        task.observation_noise = ObservationNoise(
            noise["PolicyCfg"], noise["MotionRefG1Cfg"]["motion_anchor_ori_b_mf_nonflat"]
        )
        model = KinematicRSSM(V1Config(**meta["dynamics_config"]))
        if model.config.student_depth:
            from triview.sim.terrain.student_depth import StudentDepth
            task.grounded_terrain.student = StudentDepth(task.grounded_terrain.mesh, bodies, source["urdf"])
        model.load_state_dict(saved["modules"]["world_model"], strict=True)
        policy = load_controller(saved, args.sonic_base).policy
        config = meta["config"]
        policy.set_feedback(
            config.get("train_correction", "physical") == "physical"
            and saved["iteration"] > config["wm_only_iters"] + config["correction_delay"]
        )
        policy.actor.requires_grad_(True)
        return task, model, policy
    adapter = NS(task=task, physics=physics, sensor_dim=sensor_dim, env=env,
                 physics_reader=NS(fixed_joints=motor, nominal_inertia=inertia))
    model, policy = build_triview_modules(adapter, args.sonic_base, TriViewTrainingConfig())
    return task, model, policy


def contexts(saved, task, window, horizon):
    options = saved['metadata']['replay_storage']
    identity = window['reference_id'][:, 0]
    output = torch.empty(horizon+1, len(identity), task.layout.context_dim)
    for generation in identity[:, 0].unique().tolist():
        use = identity[:, 0] == generation
        frames = ReferenceFrames(**saved['runner_state']['reference_cache'][generation])
        output[:, use] = frames.contexts(task.layout, identity[use, 1], identity[use, 2],
            window['reference_origin'][use, 0], window['context'][use, 0], horizon,
            options['reference_frame_skips'], options['foot_ids'])
    return output


@torch.no_grad()
def load_replay(saved, task, args):
    history = 32 if saved["replay"]["config"].get("rssm_dim") else 15
    rows = min(saved['replay']['size'], max(args.window + history, 32))
    count = min(saved['replay']['config']['num_envs'], max(2*args.batch, 16))
    cfg = CompactReplayConfig(**(saved['replay']['config'] | dict(device='cpu', steps=rows, num_envs=count)))
    if saved["metadata"].get("lineage") == "triview_v1":
        from triview.rssm.replay import V1Replay

        if saved["metadata"]["runner_version"] in (10, 11, 12, 13, 14, 15, 16):
            from triview.rssm.replay import DepthReplay
            cfg = CompactReplayConfig(**(saved["replay"]["config"] | dict(device="cpu")))
            replay = DepthReplay(cfg, schema_id=saved["replay"]["schema_id"])
            replay.load_state_dict(saved["replay"])
            return replay
        replay = V1Replay(cfg, schema_id=saved["replay"]["schema_id"])
        for key, storage in replay.data.items():
            storage.copy_(saved["replay"]["data"][key][-rows:, :count])
        replay.size = rows
        return replay
    replay = RSSMReplay(cfg, schema_id='offline_triview_reconstructed')
    source = saved['replay']['data']
    ids = torch.randperm(source['valid'].shape[1])[:count]
    for k, data in replay.data.items():
        if k not in ('sensor', 'alignment_contact'):
            data.copy_(source[k][-rows:, ids])
    replay.size = rows
    replay.ptr = 0
    terrain = task.grounded_terrain
    state = unflatten_state(replay.data['state'].flatten(0, 1))
    xi = replay.data['physics'].flatten(0, 1)
    previous = task.layout.memory(replay.data['memory'].flatten(0, 1))['previous_action']
    provider = CompactInputProvider(task.layout, task.physics, xi)
    frame = task.mesh_frame(state, xi)
    replay.data['alignment_contact'].copy_(contact_features(frame).reshape(rows, count, -1))
    bodies = frame.bodies
    depth = terrain.camera(bodies.position[:, terrain.torso], bodies.rotation[:, terrain.torso])
    sensor = pack_sensor(provider.proprio(state, previous), depth)
    replay.data['sensor'].copy_(sensor.reshape_as(replay.data['sensor']))
    return replay


@torch.no_grad()
def recorded_reward_errors(task, source, saved, compare_grid):
    """Matched states, forces, reference and timers. Only change the terrain query."""
    valid = source['valid'].nonzero(as_tuple=True)
    terrain = task.grounded_terrain
    names = (*task.physics_rewards.names, *terrain.names)
    indices = [task.layout.reward_names.index(name) for name in names]
    expected = source['reward_components'][valid][:, indices]
    reconstructions = {'mesh': []}
    if compare_grid:
        from triview.sim.terrain.heightfield import TerrainHeightfield
        legacy = copy(terrain)
        legacy.mesh = None
        legacy.heightfield = TerrainHeightfield.from_warp_mesh(terrain.mesh.mesh)
        reconstructions['grid_4cm'] = []
    for start in range(0, len(expected), 2048):
        ids = tuple(v[start:start+2048] for v in valid)
        compact = {key: source[key][ids][:, None] for key in ('reference_id', 'reference_origin', 'context')}
        context = task.layout.context(contexts(saved, task, compact, 0)[0])
        state = unflatten_state(source['next_state'][ids])
        measured = source['auxiliary_target'][ids]
        bodies = task.bodies(state, source['physics'][ids])
        forces = (yaw_mat(state.rotation)[:, None] @ measured[:, 10:16].reshape(-1, 2, 3, 1)).squeeze(-1)
        split = 16+task.undesired_contact_count
        physical = task.physics_rewards(bodies, task.analytic.foot_indices, forces, measured[:, 16:split],
                                        measured[:, split:split+4], context['terrain'], smooth=False,
                                        support_norm=source['last_support_norm'][ids] if 'last_support_norm' in source else None)
        timers = measured[:, 2:10].reshape(-1, 2, 4)
        for mode, results in reconstructions.items():
            query = terrain if mode == 'mesh' else legacy
            geometry = query(state, bodies, context, forces, timers)
            results.append(torch.cat((physical, geometry), -1))

    report = {'rows': len(expected)}
    for mode, results in reconstructions.items():
        value = torch.cat(results)
        error = (value-expected).abs()
        if not torch.isfinite(error).all():
            raise AssertionError("Nonfinite measured reward")
        report[mode] = {name: dict(max=float(d.max()), mean=float(d.mean()), above_1e_minus_5=int((d > 1.e-5).sum()),
                                  nonzero=int((expected[:, i] != 0.).sum()))
                        for i, (name, d) in enumerate(zip(names, error.T))}
        for event in ('unsupported_touchdown', 'foot_stumble'):
            i = names.index(event)
            pred, actual = value[:, i] != 0., expected[:, i] != 0.
            report[mode][event].update(false_positive=int((pred & ~actual).sum()),
                                       false_negative=int((actual & ~pred).sum()))
    return report


@torch.no_grad()
def contact_coverage(task, source):
    """Geometric availability before applying any learned contact coefficients.

    Compare the two face classes at the current state to the measured next
    forces. Requery the next recorded pose only as a diagnostic for missing
    steep faces. Never feed this information back to the prediction or guard.
    """
    from triview.training.reference_context import seed_fields
    from triview.rssm.mechanics import switch_risk
    valid = source['valid'].nonzero(as_tuple=True)
    groups = {}
    def count(group, **metrics):
        out = groups.setdefault(group, {})
        for name, metric in metrics.items():
            out[name] = out.get(name, 0)+int(metric.sum())
    for start in range(0, len(valid[0]), 2048):
        ids = tuple(v[start:start+2048] for v in valid)
        state = unflatten_state(source['state'][ids])
        frame = task.mesh_frame(state, source['physics'][ids])
        c = frame.contacts
        gap = c.gap.unflatten(-1, (-1, 2))
        available = c.valid.unflatten(-1, (-1, 2))
        projected = gap+.02*(c.normal*c.velocity).sum(-1).unflatten(-1, (-1, 2))
        nearby = available & (projected < .01)
        measured = source['auxiliary_target'][ids]
        normals = measured[:, 10:16].reshape(-1, 2, 3)
        terrain = seed_fields(task.layout, source['context'][ids])['terrain']
        ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
        xy, z = normals[..., :2].norm(dim=-1), normals[..., 2]
        stumble = (xy > minimum) & (xy > ratio*z.abs())
        stairs = torch.stack([terrain[..., i+1] > .5 for i, name in
                              enumerate(task.physics_rewards.terrain_names) if 'stair' in name], -1).any(-1)
        loaded = normals.norm(dim=-1) > 15.
        for name, label, k in [('upward_15n', z > 15., 0), ('stumble', stumble, 1),
                               ('stumble_stairs', stumble & stairs[:, None], 1)]:
            count(name, positives=label, in_range=label & available[..., k].any(-1),
                  swept_within_1cm=label & nearby[..., k].any(-1),
                  touching=label & (available[..., k] & (gap[..., k] <= 0.)).any(-1))
        row, foot = (stumble & ~available[..., 1].any(-1)).nonzero(as_tuple=True)
        if row.numel():
            missing_ids = tuple(v[row] for v in ids)
            following = unflatten_state(source['next_state'][missing_ids])
            later = task.mesh_frame(following, source['physics'][missing_ids]).contacts
            recovered = later.valid[torch.arange(len(row), device=row.device), foot, 1::2].any(-1)
            count('stumble', recovered_only_at_next_pose=recovered)
            count('stumble_stairs', recovered_only_at_next_pose=recovered & stairs[row])
        risk = switch_risk(c)
        timers = measured[:, 2:10].reshape(-1, 2, 4)
        landing = (loaded & (timers[..., 0] > 0.) & (timers[..., 0] <= .0201)).any(-1)
        count('guard', transitions=torch.ones_like(risk), flagged=risk, landing=landing, flagged_landing=risk & landing)
    return groups


def benchmark(task, model, policy, saved, batch, start, reference):
    """Matched eager CPU kernels only. Excludes data loading, camera I/O and optimizer."""
    from triview.training.compact_model import CompactModelConfig, CompactWorldModel
    from triview.sim.terrain.heightfield import TerrainHeightfield
    from triview.sim.terrain.side_faces import TerrainSideFaces, TerrainSupportFaces

    def timing(call, warmup, trials):
        for _ in range(warmup):
            call()
        elapsed = []
        for _ in range(trials):
            tick = time.perf_counter_ns()
            call()
            elapsed.append((time.perf_counter_ns()-tick)*1.e-6)
        return dict(trials=trials, p50_ms=float(np.median(elapsed)), p95_ms=float(np.quantile(elapsed, .95)),
                    p99_ms=float(np.quantile(elapsed, .99)))

    current = task.grounded_terrain
    mesh = current.mesh.mesh
    legacy = copy(current)
    legacy.mesh = None
    legacy.heightfield = TerrainHeightfield.from_warp_mesh(mesh)
    legacy.support_faces = TerrainSupportFaces(mesh)
    legacy.side_faces = TerrainSideFaces.from_warp_mesh(mesh)
    cfg = CompactModelConfig(**saved['metadata']['dynamics_config'])
    previous = CompactWorldModel(cfg, task.analytic.kinematics.contact_joint_mask)
    previous.load_state_dict(saved['modules']['world_model'])
    report = dict(threads=torch.get_num_threads(), mode='CPU eager fp32',
                  v19_wm_parameters=sum(p.numel() for p in previous.parameters()))
    try:
        uncached = replace(batch, alignment_contact=None)
        for tag, net, terrain, sample in [('v19', previous, legacy, batch),
                                          ('triview_requery', model, current, uncached),
                                          ('triview', model, current, batch)]:
            task.grounded_terrain = terrain
            def backward():
                net.zero_grad(set_to_none=True)
                compact_multistep_loss(net, task, sample)['loss'].backward()
            report[tag+'_wm_forward_backward'] = timing(backward, 2, 7)
            net.zero_grad(set_to_none=True)
    finally:
        task.grounded_terrain = current

    ctrl = SensorController(model.sensor, policy)
    observed = start.sensor_prefix[0][:1, -1]
    proprio = torch.cat((observed[:, :61], observed[:, 90:93]), -1)
    inputs = (*ctrl.initial(1), observed[:, 61:90], torch.tensor([False]), proprio, observed[:, 93:], reference[:1])
    original = policy.feedback
    try:
        with torch.inference_mode():
            for tag, enabled in [('history', False), ('film', True)]:
                policy.feedback = enabled
                report[tag+'_sensor_b1'] = timing(lambda: ctrl(*inputs), 30, 230)
    finally:
        policy.feedback = original
    return report


def grad_norm(module):
    norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.


def audit(args):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    wp.init()
    saved = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=True)
    task, model, policy = build(saved, args)
    replay = load_replay(saved, task, args)
    params = [p for module in (model, policy) for p in module.parameters()]
    versions = [p._version for p in params]
    report = dict(source=str(Path(*args.checkpoint.parts[-3:])), horizon=args.horizon, mesh=saved['metadata']['scene_fingerprint'],
                  sensor='reconstructed_clean_proprio_and_terrain_depth', updates=0,
                  replay_rows=int(replay.data['valid'].sum()), window=args.window, batch=args.batch,
                  reward_errors=recorded_reward_errors(task,
                      saved['replay']['data'] if args.full_rewards else replay.data, saved, args.compare_grid))
    if args.contacts:
        report['contact_coverage'] = contact_coverage(task, saved['replay']['data'])
    batch = replay.sample_dynamics_batch(args.batch, args.window, 'cpu')
    update_compact_normalizers(model, task, batch)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        requery = compact_multistep_loss(model, task, replace(batch, alignment_contact=None))['loss']
    loss = compact_multistep_loss(model, task, batch)
    torch.testing.assert_close(loss['loss'].detach(), requery, atol=1.e-5, rtol=1.e-6)
    report['alignment_cache_loss_delta'] = float((loss['loss'].detach()-requery).abs())
    loss['loss'].backward()
    report['wm'] = {k: float(loss[k].detach()) for k in (
        'valid_transitions', 'log_loss', 'rssm/kl_sensor_nats', 'rssm/kl_privileged_nats', 'rssm/kl_view_nats',
        'rssm/observed_pairs')}
    report['gradients'] = {name: grad_norm(module) for name, module in (
        ('privileged', model.privileged_head), ('posterior', model.sensor.posterior_head),
        ('prior', model.sensor.prior_head), ('transition', model.sensor.transition),
        ('load', model.sensor.load_head), ('residual_force', model.residual_head))}
    w, history, _ = replay.sample_imagination(args.batch, args.horizon)
    prefix = tuple(history[key] for key in ('sensor', 'action', 'episode_step'))
    state, xi, memory = unflatten_state(w['state'][:, 0]), w['physics'][:, 0], w['memory'][:, 0]
    provider = CompactInputProvider(task.layout, task.physics, xi)
    z = task.terrain_height(state, task.bodies(state, xi))
    refs = contexts(saved, task, w, args.horizon)
    start = CompactStart(state, z, memory, prefix[0][..., :93], xi, None, w['initial_contact'], prefix)
    features = task.critic_features(state, z, refs[0], memory, xi, provider)
    critic = ValueCritic(features.shape[-1])
    stats = compact_actor_critic_update(model, task, policy, critic, provider, start, refs,
        BackwardOnly(policy), BackwardOnly(critic), ImaginedUpdateConfig(critic_epochs=1, critic_minibatches=1),
        upper_waist_coef=.01, flat_identity_coef=.03)
    report['actor'] = {k: float(stats[k]) for k in (
        'actor_grad_norm', 'first_action_grad_norm', 'imagined_valid_fraction',
        'actor_effective_horizon', 'touchdown_cut_fraction', 'switch_cut_fraction',
        'actor_chunk_length', 'actor_chunk_mse', 'actor_tail_grad_norm', 'film_grad_norm')}
    report['actor']['feedback'] = policy.feedback
    report['dynamics_config'] = model.get_extra_state()
    report['actor']['rewards'] = len([key for key in stats if key.startswith('imagined_reward/')])
    report['gradients'].update(actor=grad_norm(policy.actor.trunk), film=grad_norm(policy.actor.film))
    report['frozen_grad'] = dict(wm=grad_norm(model), sonic=grad_norm(policy.base))
    controller = SensorController(model.sensor, policy)
    report['parameters'] = {k: sum(p.numel() for p in v.parameters()) for k, v in (
        ('wm', model), ('sensor', model.sensor), ('actor', policy.actor), ('controller_with_sonic', controller))}
    if not all(0. < v < float('inf') for v in report['gradients'].values()) or any(report['frozen_grad'].values()):
        raise AssertionError(f"Gradient isolation failed: {report}")
    if report['actor']['rewards'] != 28 or not stats['actor_updated'] or not stats['first_action_grad_norm'] > 0.:
        raise AssertionError(f"Invalid actor path: {report}")
    if args.profile:
        report['benchmark'] = benchmark(task, model, policy, saved, batch, start,
                                        provider.motion_reference(state, refs[0], add_noise=False))
    if versions != [p._version for p in params]:
        raise AssertionError("The audit changed model or policy weights")
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--mesh', type=Path, help='Optional matching npz with vertices and faces')
    parser.add_argument('--cache', type=Path, default=ROOT/'.cache/scene')
    parser.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    parser.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/sonic_release_g1.pt')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--horizon', type=int, default=8)
    parser.add_argument('--profile', action='store_true', help='Compare CPU kernel latency with v19')
    parser.add_argument('--contacts', action='store_true', help='Check current witnesses against all next-step force labels')
    parser.add_argument('--full-rewards', action='store_true', help='Check every valid transition in the snapshot')
    parser.add_argument('--compare-grid', action='store_true', help='Recompute the old raster reward on identical frames')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    summary = json.dumps(audit(args), indent=2, allow_nan=False)
    print(summary)
    if args.report:
        args.report.write_text(summary+'\n')
