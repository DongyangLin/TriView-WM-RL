# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Short paired TriView WM-only fits on immutable v19 replay. Never updates the policy.

Use --prepare once to cache CPU raycasts. Fit on three of each four rank 0
environments, validate on the rest, and report rank 1 separately. All variants
use identical weights, sequence samples and reparameterization noise per seed.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import warp as wp
from torch.utils._pytree import tree_map

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_replay import build, CompactInputProvider, CompactReplayConfig
from rsl_rl.triview_rssm.mechanics import contact_features
from rsl_rl.triview_rssm.model import Belief, gaussian_kl, pack_sensor
from rsl_rl.triview_rssm.replay import RSSMReplay
from rsl_rl.world_model_teacher.compact_loss import update_compact_normalizers
from rsl_rl.world_model_teacher.dynamics_graph import DynamicsGraph
from rsl_rl.world_model_teacher.execution import configure_execution
from rsl_rl.world_model_teacher.reference_context import seed_fields
from rsl_rl.world_model_teacher.rotations import yaw_mat
from rsl_rl.world_model_teacher.state import PhysicalState, local_state_difference, unflatten_state
from unitree_rl_lab.tasks.perceptive_sonic.triview_mesh import MeshQueries, TorsoDepth


def fingerprint(saved):
    data = saved['replay']['data']
    h = hashlib.sha256(saved['metadata']['scene_fingerprint'].encode())
    for k in ('state', 'physics', 'memory'):
        h.update(data[k].contiguous().numpy())
    return h.hexdigest()


@torch.no_grad()
def prepare(saved, task, dest):
    data = saved['replay']['data']
    outputs = []
    terrain = task.grounded_terrain
    for i in range(0, len(data['valid']), 2):
        def get(k):
            return data[k][i:i+2].flatten(0, 1)
        state, xi = unflatten_state(get('state')), get('physics')
        previous = task.layout.memory(get('memory'))['previous_action']
        provider = CompactInputProvider(task.layout, task.physics, xi)
        frame = task.mesh_frame(state, xi)
        depth = terrain.camera(frame.bodies.position[:, terrain.torso], frame.bodies.rotation[:, terrain.torso])
        outputs.append((pack_sensor(provider.proprio(state, previous), depth), contact_features(frame)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    packed = [torch.cat(v).reshape(*data['valid'].shape, -1) for v in zip(*outputs)]
    torch.save(dict(sensor=packed[0], alignment_contact=packed[1], digest=fingerprint(saved)), dest)
    print('Prepared', dest, flush=True)


def to_device(task, device):
    t = task.grounded_terrain
    m = t.mesh.mesh
    mesh = wp.Mesh(points=m.points.to(str(device)), indices=m.indices.to(str(device)))
    t.mesh = MeshQueries(mesh)
    t.camera = TorsoDepth(t.mesh)
    for k, value in vars(t).items():
        setattr(t, k, tree_map(lambda x: x.to(device) if torch.is_tensor(x) else x, value))
    t.scene.env_origins = t.scene.env_origins.to(device)
    return task.to(device)


def subset(saved, cache, columns, device):
    cfg = CompactReplayConfig(**(saved['replay']['config'] | dict(device=str(device), num_envs=len(columns))))
    replay = RSSMReplay(cfg, schema_id='triview_fit')
    raw = saved['replay']['data']
    replay.size = saved['replay']['size']
    replay.ptr = replay.size % cfg.steps
    for key, storage in replay.data.items():
        src = cache[key] if key in cache else raw[key]
        storage[:replay.size].copy_(src[:replay.size].index_select(1, columns))
    return replay


def fixed_batches(replay, batch, horizon):
    dev = replay.data['state'].device
    envs = torch.arange(replay.config.num_envs, device=dev)
    starts = torch.arange(0, replay.size-horizon+1, horizon, device=dev)
    t, e = torch.meshgrid(starts, envs, indexing='ij')
    for i, j in zip(t.flatten().split(batch), e.flatten().split(batch), strict=True):
        yield replay.dynamics_windows(i, j, horizon, dev)


@torch.no_grad()
def predict(model, task, batch):
    """Mean-latent rollouts. No measurements after the start enter the physics branch."""
    seed = model.start_memory(batch)
    h = filtered = prior = seed
    state = PhysicalState(*(v[:, 0] for v in batch.state))
    force, err, kl, loads, std = [], [], [], [], []
    previous = task.layout.memory(batch.memory)['previous_action']
    for i in range(batch.action.shape[1]):
        xi, a = batch.physics[:, i], batch.action[:, i]
        frame = task.mesh_frame(state, xi)
        out = model(h, state, previous[:, i], a, xi, frame, task)
        force.append(out.normal_contact_force)
        h, state = out.hidden, out.state
        real = PhysicalState(*(v[:, i] for v in batch.state))
        target = PhysicalState(*(v[:, i] for v in batch.next_state))
        err.append(local_state_difference(target, state))
        q = model.sensor.posterior(filtered, batch.sensor[:, i])
        p = model.sensor.prior(filtered)
        star = model.privileged(filtered, real, previous[:, i], task.physics.normalize(xi),
                                batch.alignment_contact[:, i])
        kl.append(torch.stack((gaussian_kl(star, p), gaussian_kl(q, p), gaussian_kl(star, q)), -1))
        std.append(torch.stack([v.std.mean(-1) for v in (star, q, p)], -1))
        filtered = model.sensor.advance(Belief(filtered, q.mean), a)
        prior = filtered if i == 0 else model.sensor.advance(Belief(prior, model.sensor.prior(prior).mean), a)
        loads.append(torch.stack((model.sensor.forecast(filtered), model.sensor.forecast(prior)), 1))
    return tuple(torch.stack(v, 1) for v in (force, err, kl, loads, std))


def scores(estimate, actual, use):
    pred, truth = estimate[use].flatten(), actual[use].flatten()
    positive, label = pred > 0., truth > 0.
    tp, fp, fn = (int(x.sum()) for x in (positive & label, positive & ~label, ~positive & label))
    ordered = label[pred.argsort(descending=True, stable=True)]
    ranks = torch.arange(1, ordered.numel()+1, device=pred.device)
    # Precision at the end of each group of tied scores.
    sorted_scores = pred.sort(descending=True).values
    end = torch.cat((sorted_scores[:-1] != sorted_scores[1:], torch.ones_like(ordered[:1])))
    counts = ordered.cumsum(0)[end]
    delta = counts.diff(prepend=counts.new_zeros(1))
    ap = ((counts / ranks[end])*delta).sum() / max(1, tp+fn)
    return dict(samples=label.numel(), tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1), ap=float(ap))


def stair_mask(task, terrain):
    return torch.stack([terrain[..., i+1] > .5 for i, name in
                          enumerate(task.physics_rewards.terrain_names) if 'stair' in name], -1).any(-1)


@torch.no_grad()
def validate(model, task, replay, batch_size):
    records = []
    for batch in fixed_batches(replay, batch_size, 8):
        result = predict(model, task, batch)
        mask = batch.mask()
        terrain = seed_fields(task.layout, batch.context)['terrain']
        normal = batch.auxiliary_target[..., 10:16].unflatten(-1, (2, 3))
        total = batch.auxiliary_target[..., 10+model.config.physical_sensor_dim:][:, :, :6].unflatten(-1, (2, 3))
        local = (yaw_mat(batch.next_state.rotation).mT.unsqueeze(-3) @ total[..., None]).squeeze(-1)
        target = torch.asinh(torch.cat((normal.flatten(-2), local.flatten(-2)), -1)/50.)
        records.append((*result, mask, terrain, normal, target))
    pred, err, kl, loads, std, valid, terrain, normal, target = [torch.cat(v) for v in zip(*records)]
    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
    stairs = stair_mask(task, terrain)
    def margin(v):
        return v[..., :2].norm(dim=-1) - (ratio*v[..., 2].abs()).clamp_min(minimum)
    residual = (loads-target.unsqueeze(-2)).abs().mean(-1)
    force, truth = margin(pred), margin(normal)
    report = dict(valid=int(valid.sum()), kl=kl[valid].mean(0).tolist(), sigma=std[valid].mean(0).tolist(),
                  sensor_force_mae=residual[valid].mean(0).tolist(),
                  position_mm=float(err[..., :3].norm(dim=-1)[valid].mean()*1000),
                  joint_mae=float(err[..., 12:41].abs()[valid].mean()))
    for key, select in [('all', valid), ('stairs', valid & stairs)]:
        report[key] = scores(force, truth, select)
        report[key+'_step1'] = scores(force[:, 0], truth[:, 0], select[:, 0])
    return report


def probe_inputs(task, saved, cache):
    data = saved['replay']['data']
    valid, steps, episodes = (data[k] for k in ('valid', 'episode_step', 'episode_id'))
    previous = torch.zeros_like(valid)
    previous[1:] = (data['continuation'][:-1] & valid[:-1] & (steps[1:] == steps[:-1]+1)
                    & (episodes[1:] == episodes[:-1]))
    features = cache['alignment_contact']
    nearest = features[..., :40].unflatten(-1, (2, 20))
    envelope = features[..., 40:].unflatten(-1, (2, 8))
    history = torch.where(previous[..., None, None], envelope.roll(1, 0), 0.)
    x = torch.cat((nearest, envelope, history), -1)
    terrain = seed_fields(task.layout, data['context'])['terrain']
    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
    normal = data['auxiliary_target'][..., 10:16].unflatten(-1, (2, 3))
    label = normal[..., :2].norm(dim=-1) > (ratio*normal[..., 2].abs()).clamp_min(minimum)
    return x[valid].flatten(0, 1), label[valid].flatten(), stair_mask(task, terrain)[valid].repeat_interleave(2)


def probe(train, test, report):
    """Can a per-foot geometry-only readout distinguish next-interval side impacts?"""
    from torch import nn
    x, y, _ = train
    v, z, stairs = test
    results = []
    for seed in (42, 142, 242):
        for mode, width in [('nearest', 20), ('current', 24), ('sweep', 28), ('history', 36)]:
            torch.manual_seed(seed)
            a, b = x.clone(), v.clone()
            a[:, width:] = 0.
            b[:, width:] = 0.
            net = nn.Sequential(nn.Linear(36, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
            optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
            pos = y.nonzero().flatten()
            for _ in range(850):
                ids = torch.cat([torch.randint(len(y), (768,)), pos[torch.randint(len(pos), (64,))]])
                loss = nn.functional.binary_cross_entropy_with_logits(net(a[ids]).flatten(), y[ids].float())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                logit = net(b).flatten()
                row = dict(mode=mode, seed=seed, all=scores(logit, z, torch.ones_like(stairs)),
                           stairs=scores(logit, z, stairs))
            results.append(row)
            print(mode, seed, row['all']['ap'], row['stairs']['ap'], flush=True)
    report.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


@torch.no_grad()
def paired_checkpoints(args, task, model, datasets, scene):
    """Score both decoders on identical real 8-step windows, with no optimizer or normalization updates."""
    from copy import copy
    from rsl_rl.triview_rssm.model import RSSMConfig
    from rsl_rl.world_model_teacher.compact_model import CompactModelConfig, CompactWorldModel
    from unitree_rl_lab.tasks.perceptive_sonic.terrain_heightfield import TerrainHeightfield
    from unitree_rl_lab.tasks.perceptive_sonic.terrain_side_faces import TerrainSideFaces, TerrainSupportFaces

    def read(path):
        snap = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        if snap['metadata']['scene_fingerprint'] != scene:
            raise ValueError('Cannot compare mismatched terrains')
        return snap

    tri, old = map(read, args.evaluate)
    if tri['metadata'].get('lineage') != 'triview_rssm' or old['metadata']['runner_version'] != 19:
        raise ValueError('Expected a TriView checkpoint followed by a WM v19 checkpoint')
    original = task.grounded_terrain
    mesh = original.mesh.mesh
    legacy = copy(original)
    legacy.mesh = None
    legacy.heightfield = TerrainHeightfield.from_warp_mesh(mesh)
    legacy.support_faces = TerrainSupportFaces(mesh)
    legacy.side_faces = TerrainSideFaces.from_warp_mesh(mesh)
    model.config = RSSMConfig(**tri['metadata']['dynamics_config'])
    previous = CompactWorldModel(CompactModelConfig(**old['metadata']['dynamics_config']),
                                 task.analytic.kinematics.contact_joint_mask)
    for net, snapshot in ((model, tri), (previous, old)):
        net.load_state_dict(snapshot['modules']['world_model'], strict=True)
        net.eval().cuda()
    report = dict(iteration=args.iteration, training_updates=0, mesh=scene,
                  checkpoints=[str(Path(*p.parts[-3:])) for p in args.evaluate])
    for name, data in datasets.items():
        records = []
        for batch in fixed_batches(data, 2048, 8):
            state = PhysicalState(*(v[:, 0] for v in batch.state))
            a, b = state, state
            h = model.start_memory(batch)
            prev = task.layout.memory(batch.memory)['previous_action'][:, 0]
            terrain = seed_fields(task.layout, batch.context)['terrain']
            normal = batch.auxiliary_target[..., 10:16].unflatten(-1, (2, 3))
            rows = []
            for j in range(8):
                xi, u = batch.physics[:, j], batch.action[:, j]
                frame = task.mesh_frame(a, xi)
                out = model(h, a, prev, u, xi, frame, task)
                task.grounded_terrain = legacy
                _, z, valid, geometry = task.terrain_contact_observation(b, xi)
                ref = previous(b, z, task.actuator_target(u, xi), task.physics.normalize(xi),
                               task.actuator_target(prev, xi), geometry, friction=task.contact_friction(xi))
                task.grounded_terrain = original
                h, a, b, prev = out.hidden, out.state, ref.state, u
                truth = PhysicalState(*(v[:, j] for v in batch.next_state))
                rows.append((out.normal_contact_force, ref.normal_contact_force, local_state_difference(truth, a),
                             local_state_difference(truth, b), frame.valid, valid & geometry.valid))
            records.append((batch.mask(), terrain, normal, *(torch.stack(v, 1) for v in zip(*rows))))
        mask, terrain, normal, a, b, err_a, err_b, va, vb = [torch.cat(v) for v in zip(*records)]
        ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)

        def margin(v):
            return v[..., :2].norm(dim=-1) - (ratio*v[..., 2].abs()).clamp_min(minimum)

        actual = margin(normal)
        # Also report full valid-replay denominators. Neither model can improve
        # its score by invalidating its own hard windows.
        common = mask & (va & vb).long().cumprod(1).bool()
        stairs = stair_mask(task, terrain)
        result = dict(valid=int(mask.sum()), common_valid=int(common.sum()), models={})
        for tag, estimate, error in [('triview', a, err_a), ('v19', b, err_b)]:
            if not torch.isfinite(error[mask]).all() or not torch.isfinite(estimate[mask]).all():
                raise FloatingPointError(f'Nonfinite prediction on held-out data in {tag}')
            pred = margin(estimate)
            metrics = dict(position_mm=float(error[..., :3].norm(dim=-1)[mask].mean()*1000),
                           joint_mae=float(error[..., 12:41].abs()[mask].mean()))
            for subset, use in [('all', mask), ('stairs', mask & stairs), ('common_stairs', common & stairs)]:
                metrics[subset] = scores(pred, actual, use)
                metrics[subset+'_step1'] = scores(pred[:, 0], actual[:, 0], use[:, 0])
            result['models'][tag] = metrics
            print(name, tag, metrics['position_mm'], metrics['stairs'], flush=True)
        report[name] = result
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


def main(args):
    configure_execution('none', False)
    wp.init()
    torch.manual_seed(args.seed)
    def snapshot(rank):
        return torch.load(args.run/f'rank_{rank}'/f'model_{args.iteration}.pt', weights_only=True,
                          map_location='cpu', mmap=True)
    def cache_path(rank):
        return args.observations / f'observations_{args.iteration}_{rank}.pt'
    raw = snapshot(0)
    task, initial, _ = build(raw, args)
    if args.prepare:
        for rank in (0, 1):
            saved = snapshot(rank)
            if saved['metadata']['scene_fingerprint'] != raw['metadata']['scene_fingerprint']:
                raise ValueError('Mismatched terrains')
            prepare(saved, task, cache_path(rank))
        return
    device = torch.device('cpu' if args.probe else 'cuda:0')
    if not args.probe:
        task = to_device(task, device)
    datasets = {}
    for rank in (0, 1):
        saved = snapshot(rank)
        if saved['metadata']['scene_fingerprint'] != raw['metadata']['scene_fingerprint']:
            raise ValueError('Mismatched terrains')
        cache = torch.load(cache_path(rank), weights_only=True, map_location='cpu', mmap=True)
        if cache['digest'] != fingerprint(saved):
            raise ValueError('Cache belongs to a different replay')
        if args.probe:
            datasets[rank] = probe_inputs(task, saved, cache)
            continue
        n = saved['replay']['config']['num_envs']
        # Terrain families occupy contiguous ID ranges, so a contiguous split
        # would leave the validation set with no stairs at all.
        columns = torch.arange(n)
        if args.evaluate:
            datasets[f'rank_{rank}'] = subset(saved, cache, columns, device)
        elif rank == 0:
            datasets['train'] = subset(saved, cache, columns[columns%4 != 3], device)
            datasets['validation'] = subset(saved, cache, columns[columns%4 == 3], device)
        elif args.test:
            datasets['test'] = subset(saved, cache, columns, device)
    if args.probe:
        return probe(datasets[0], datasets[1], args.report)
    if args.evaluate:
        return paired_checkpoints(args, task, initial, datasets, raw['metadata']['scene_fingerprint'])
    train = datasets.pop('train')
    print('Loaded train and validation', args.variants, flush=True)
    initial.to(device)
    for batch in fixed_batches(train, 2048, 8):
        update_compact_normalizers(initial, task, batch)
    results = []
    for variant in args.variants:
        kl, side, stumble = map(float, variant.split(','))
        model = deepcopy(initial)
        model.config = replace(model.config, view_kl=kl, side_envelope=bool(side), stumble_coef=stumble)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0002, fused=True)
        graph = DynamicsGraph(model, task)
        torch.manual_seed(args.seed+1)
        tick = time.monotonic()
        for i in range(1, args.updates+1):
            batch = train.sample_dynamics_batch(args.batch, 8, device)
            optimizer.zero_grad(set_to_none=True)
            loss = graph.backward(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if i % 100 == 0:
                print(variant, i, float(loss['log_loss']), round(time.monotonic()-tick, 2), flush=True)
            if i in args.at or i == args.updates:
                result = dict(seed=args.seed, batch=args.batch, updates=i, view_kl=kl, side_envelope=bool(side),
                              stumble_coef=stumble, checkpoint=args.iteration, source=args.run.name,
                              validation_split='rank0_id_mod_4_eq_3')
                with torch.random.fork_rng(devices=[device]):
                    for name, data in datasets.items():
                        result[name] = validate(model, task, data, 2048)
                results.append(result)
                print(json.dumps(result, allow_nan=False), flush=True)
                args.report.write_text(json.dumps(results, allow_nan=False, indent=2)+'\n')
        del graph, optimizer, model


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--iteration', type=int, default=26999)
    p.add_argument('--cache', type=Path, default=ROOT/'.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path)
    p.add_argument('--observations', type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--evaluate', nargs=2, type=Path, metavar=('TRIVIEW', 'V19'),
                      help='Compare saved checkpoints on both ranks without any updates')
    mode.add_argument('--probe', action='store_true', help='CPU geometry ablation on rank 0 -> rank 1')
    mode.add_argument('--prepare', action='store_true', help='Reconstruct clean observations on CPU')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--updates', type=int, default=600)
    p.add_argument('--at', type=int, nargs='*', default=[])
    p.add_argument('--variants', nargs='+', default=['0,0,.5', '0,1,.5', '.5,1,.5', '1,1,.5'],
                   help='Triples of view KL weight, envelope on/off, stumble weight')
    p.add_argument('--test', action='store_true')
    p.add_argument('--report', type=Path)
    opt = p.parse_args()
    if not opt.prepare and not opt.report:
        p.error('Specify --report for a fit')
    main(opt)
