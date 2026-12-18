"""Matched offline dynamics fit. Train exclusively on rank 0, test on rank 1."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_fit import (
    build, CompactReplayConfig, configure_execution, DynamicsGraph, fixed_batches, local_state_difference,
    PhysicalState, scores, seed_fields, stair_mask, to_device, update_compact_normalizers, yaw_mat,
)
from rsl_rl.triview_rssm.model import Belief, ContactRSSM
from rsl_rl.triview_rssm.replay import ContactSourceReplay, WrenchReplay
from rsl_rl.world_model_teacher.state import select_lanes, state_is_valid, unflatten_state


def dataset(saved, device):
    data = saved['replay']
    cfg = CompactReplayConfig(**(data['config'] | dict(device=str(device))))
    cls = ContactSourceReplay if 'wrench_by_source' in data['data'] else WrenchReplay
    replay = cls(cfg, schema_id=data['schema_id'])
    replay.load_state_dict(data)
    meta = saved.get("metadata", {})
    if meta.get("dynamics_config", {}).get("split_wrench"):
        replay.enable_source_supervision(meta["contact_sources"])
    return replay


@torch.no_grad()
def check_labels(data, sensor_dim):
    d = data.data
    valid = d['valid'][:data.size]
    wrench = d['wrench'][:data.size][valid]
    aux = d['auxiliary_target'][:data.size][valid]
    end = 10 + sensor_dim
    force = aux[:, end:end+6].reshape(-1, 2, 3)
    local = aux[:, 10:16].reshape(-1, 2, 3)
    rotation = unflatten_state(d["next_state"][:data.size][valid]).rotation
    normal = (yaw_mat(rotation)[:, None] @ local.unsqueeze(-1)).squeeze(-1)
    diffs = []
    for pred, truth in [(wrench[..., :3].mean(-2), force), (wrench[:, :, -1, 6:], normal)]:
        torch.testing.assert_close(pred, truth, atol=.02, rtol=1.e-4)
        diffs.append(float((pred-truth).abs().max()))
    return dict(transitions=len(wrench), mean_force_max_error_N=diffs[0], normal_max_error_N=diffs[1],
                peak_moment_Nm=float(wrench[..., 3:6].norm(dim=-1).max()))


@torch.no_grad()
def rollout(model, task, batch):
    h = prior = model.start_memory(batch)
    state = PhysicalState(*(v[:, 0] for v in batch.state))
    prev = task.layout.memory(batch.memory)['previous_action'][:, 0]
    real_mask = batch.mask()
    live = real_mask[:, 0]
    rows = []
    for i in range(batch.action.shape[1]):
        xi, a = batch.physics[:, i], batch.action[:, i]
        frame = task.mesh_frame(state, xi)
        out = model(h, state, prev, a, xi, frame, task)
        # A diverged branch must not pass nonfinite coordinates into Warp's
        # BVH traversal. Keep the real denominator, count failure through the
        # suffix, use a held state and zero predicted load on that suffix.
        live = (live & real_mask[:, i] & frame.valid & state_is_valid(out.state)
                & torch.isfinite(out.substep_wrench).flatten(1).all(-1))
        state = PhysicalState(*(select_lanes(live, v, old) for v, old in zip(out.state, state)))
        h, prev = select_lanes(live, out.hidden, 0.), a
        q = model.sensor.posterior(prior, batch.sensor[:, 0]) if i == 0 else model.sensor.prior(prior)
        prior = model.sensor.advance(Belief(prior, q.mean), a)
        sensor = 50.*model.sensor.forecast(prior).sinh()
        target = PhysicalState(*(v[:, i] for v in batch.next_state))
        err = local_state_difference(target, state)
        rows.append((select_lanes(live, out.substep_wrench, 0.), err, sensor, live))
    pred, err, sensor, ok = [torch.stack(x, 1) for x in zip(*rows)]
    if not torch.isfinite(err[real_mask]).all() or not torch.isfinite(pred[real_mask]).all():
        raise ValueError("Nonfinite prediction on valid test trajectory")
    terrain = seed_fields(task.layout, batch.context)['terrain']
    if batch.wrench is None:
        end = 10 + model.config.physical_sensor_dim
        total = batch.auxiliary_target[..., end:end+6].unflatten(-1, (2, 3))
        local = (yaw_mat(batch.next_state.rotation).mT.unsqueeze(-3) @ total.unsqueeze(-1)).squeeze(-1)
        normal = batch.auxiliary_target[..., 10:16]
        return pred, normal.unflatten(-1, (2, 3)), err, real_mask, terrain, ok, sensor, torch.cat((normal, local.flatten(-2)), -1)
    total = batch.wrench[..., :3].mean(-2)
    local_total = (yaw_mat(batch.next_state.rotation).mT.unsqueeze(-3) @ total.unsqueeze(-1)).squeeze(-1)
    sensor_target = torch.cat((batch.auxiliary_target[..., 10:16], local_total.flatten(-2)), -1)
    return pred, batch.wrench, err, real_mask, terrain, ok, sensor, sensor_target


@torch.no_grad()
def validate(model, task, replay, horizon):
    model.eval()
    records = [rollout(model, task, b) for b in fixed_batches(replay, 1024, horizon)]
    pred, truth, err, mask, terrain, ok, sensor, target = [torch.cat(v) for v in zip(*records)]
    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
    stairs = stair_mask(task, terrain)
    def margin(v):
        return v[..., :2].norm(dim=-1) - (ratio*v[..., 2].abs()).clamp_min(minimum)
    score, label = margin(pred[..., -1, 6:]), margin(truth[..., -1, 6:])
    sensor_score = margin(sensor[..., :6].unflatten(-1, (2, 3)))
    report = {}
    for k in sorted({1, 4, 5, 8, 16, horizon}):
        if k > horizon:
            continue
        i = k-1
        keep = mask[:, i]
        error = err[:, i][keep]
        # Do not remove failed predictions. Count them separately.
        diff = (pred[:, i]-truth[:, i])[keep]
        active = truth[:, i][keep][..., :3].norm(dim=-1) > 15.
        actual = label[:, i][keep] > 0
        row = dict(n=int(keep.sum()), invalid=int((~ok[:, :k].all(1) & keep).sum()),
                   position_mm=float(error[:, :3].norm(dim=-1).mean()*1000),
                   rotation_rad=float(error[:, 3:6].norm(dim=-1).mean()),
                   velocity_m_s=float(error[:, 6:9].norm(dim=-1).mean()),
                   joint_mae_rad=float(error[:, 12:41].abs().mean()),
                   prior_mae_N=float((sensor[:, i]-target[:, i])[keep].abs().mean()),
                   side_xy_error_N=float(diff[..., -1, 6:8][actual].norm(dim=-1).mean()) if actual.any() else None)
        for name, value in zip(('force_N', 'moment_Nm', 'normal_N'), diff.split(3, -1)):
            row[name] = dict(mean_l2=float(value.norm(dim=-1).mean()),
                             loaded_l2=float(value[active].norm(dim=-1).mean()),
                             average_l2=float(value.mean(-2).norm(dim=-1).mean()))
        report[str(k)] = row
    for key, use in [('all', mask), ('stairs', mask & stairs)]:
        report[key] = scores(score, label, use)
        report[key+'_first'] = scores(score[:, 0], label[:, 0], use[:, 0])
        report[key+'_prior'] = scores(sensor_score, label, use)
    return report



@torch.no_grad()
def external(args, task, initial, raw, device):
    """Compare both online checkpoints on the same independent, harder terrain replay."""
    from scripts.perceptive_sonic.audit_triview_fit import fingerprint, subset
    from rsl_rl.triview_rssm.model import RSSMConfig

    def read(path):
        snap = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if snap['metadata']['scene_fingerprint'] != raw['metadata']['scene_fingerprint']:
            raise ValueError("Terrain mismatch")
        return snap

    models = {}
    for path in (args.run, args.compare):
        snap = read(path / 'rank_0' / f'model_{args.iteration}.pt')
        net = ContactRSSM(RSSMConfig(**snap['metadata']['dynamics_config']), deepcopy(initial.solver))
        net.load_state_dict(snap['modules']['world_model'], strict=True)
        models[path.name] = net.eval().to(device)
    report = dict(iteration=args.iteration, test_source=args.legacy.name, checkpoint=args.legacy_iteration,
                  updates=0, ranks={})
    for rank in (0, 1):
        snap = read(args.legacy / f'rank_{rank}' / f'model_{args.legacy_iteration}.pt')
        cache = torch.load(args.observations / f'observations_{args.legacy_iteration}_{rank}.pt',
                           weights_only=True, mmap=True, map_location='cpu')
        if cache['digest'] != fingerprint(snap):
            raise ValueError("Sensor cache mismatch")
        replay = subset(snap, cache, torch.arange(snap['replay']['config']['num_envs']), device)
        result = {}
        for key, net in models.items():
            result[key] = {}
            for horizon in (8, 32):
                records = [rollout(net, task, b) for b in fixed_batches(replay, 1024, horizon)]
                pred, normal, err, mask, terrain, ok, sensor, target = [torch.cat(v) for v in zip(*records)]
                ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
                stairs = stair_mask(task, terrain)
                def margin(f):
                    return f[..., :2].norm(dim=-1) - (ratio*f[..., 2].abs()).clamp_min(minimum)
                score, label = margin(pred[..., -1, 6:]), margin(normal)
                prior_score = margin(sensor[..., :6].unflatten(-1, (2, 3)))
                r = dict(valid=int(mask.sum()), invalid=int((mask & ~ok).sum()))
                for name, use in [('all', mask), ('stairs', mask & stairs)]:
                    r[name] = scores(score, label, use)
                    r[name+'_first'] = scores(score[:, 0], label[:, 0], use[:, 0])
                    r[name+'_prior'] = scores(prior_score, label, use)
                for k in (1, 5, 8, 16, 32):
                    if k > horizon:
                        continue
                    i = k - 1
                    valid = mask[:, i]
                    e = err[:, i][valid]
                    r[str(k)] = dict(position_mm=float(e[:, :3].norm(dim=-1).mean()*1000),
                                     joint_mae_rad=float(e[:, 12:41].abs().mean()),
                                     prior_mae_N=float((sensor[:, i]-target[:, i])[valid].abs().mean()))
                result[key][str(horizon)] = r
                print(rank, key, horizon, r['stairs'], flush=True)
                del records
        report['ranks'][rank] = result
        args.report.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
        del replay


def force_proxy(task, snapshots):
    """Apply the unchanged stumble rule to noise-free total vs normal forces."""
    rows = []
    for snap in snapshots:
        data = snap['replay']['data']
        terrain = seed_fields(task.layout, data['context'])['terrain']
        ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
        def margin(f):
            return f[..., :2].norm(dim=-1) - (ratio*f[..., 2].abs()).clamp_min(minimum)
        wrench = data['wrench'][..., -1, :]
        rows.append((margin(wrench[..., :3]), margin(wrench[..., 6:]), data['valid'], stair_mask(task, terrain)))
    pred, truth, use, stairs = map(torch.cat, zip(*rows))
    return dict(all=scores(pred, truth, use), stairs=scores(pred, truth, use & stairs))


def main(args):
    configure_execution('none', False)
    wp.init()
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    def snapshot(rank):
        return torch.load(args.run/f'rank_{rank}'/f'model_{args.iteration}.pt', map_location='cpu',
                          mmap=True, weights_only=True)
    raw, held = snapshot(0), snapshot(1)
    if raw['metadata']['scene_fingerprint'] != held['metadata']['scene_fingerprint']:
        raise ValueError("Different terrains")
    task, initial, _ = build(raw, args)
    if args.proxy:
        result = force_proxy(task, (raw, held))
        args.report.write_text(json.dumps(result, indent=2)+'\n')
        return
    task = to_device(task, device)
    if args.compare:
        return external(args, task, initial, raw, device)
    train, test = (dataset(x, device) for x in (raw, held))
    report = dict(seed=args.seed, batch=args.batch, updates=args.updates, run=args.run.name,
                  iteration=args.iteration, mesh=raw['metadata']['scene_fingerprint'],
                  audits=[check_labels(x, initial.config.physical_sensor_dim) for x in (train, test)], fits={})
    print(report, flush=True)
    initial.to(device)
    for batch in fixed_batches(train, 2048, 8):
        update_compact_normalizers(initial, task, batch)
    for name in args.variants:
        direct = name.startswith('direct')
        cfg = replace(initial.config, direct_wrench=direct, surface_normals=name == 'direct_surface',
                      wrench_coef=float(name in ('direct', 'direct_surface', 'projected_labels')))
        torch.manual_seed(args.seed)
        model = ContactRSSM(cfg, deepcopy(initial.solver)).to(device)
        # Common parameters and normalizers start identically, even downstream of the different heads.
        source = initial.state_dict()
        with torch.no_grad():
            for key, x in model.state_dict().items():
                if torch.is_tensor(x) and source[key].shape == x.shape:
                    x.copy_(source[key])
        optimizer = torch.optim.Adam(model.parameters(), lr=.0002, fused=True)
        graph = DynamicsGraph(model, task)
        torch.manual_seed(args.seed+1)
        start = time.monotonic()
        for i in range(1, args.updates+1):
            batch = train.sample_dynamics_batch(args.batch, 8, device)
            optimizer.zero_grad(set_to_none=True)
            loss = graph.backward(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if i % 100 == 0:
                print(name, i, float(loss['log_loss']), round(time.monotonic()-start, 2), flush=True)
        result = dict(parameters=sum(x.numel() for x in model.parameters()),
                      h8=validate(model, task, test, 8), h32=validate(model, task, test, 32))
        report['fits'][name] = result
        args.report.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
        print(name, result['h8']['1'], result['h8']['stairs'], flush=True)
        del graph, model, optimizer


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--iteration', type=int, default=95)
    p.add_argument('--cache', type=Path, default=ROOT/'.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--updates', type=int, default=800)
    p.add_argument('--variants', nargs='+', choices=['baseline', 'direct', 'projected_labels', 'direct_unlabeled', 'direct_surface'],
                   default=['baseline', 'direct', 'projected_labels'])
    p.add_argument('--report', type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--proxy', action='store_true', help='Use measured total force in the Teacher stumble rule')
    mode.add_argument('--compare', type=Path, help="Second dual-GPU run. Score both checkpoints without fitting.")
    p.add_argument('--legacy', type=Path)
    p.add_argument('--legacy-iteration', type=int, default=28499)
    p.add_argument('--observations', type=Path)
    args = p.parse_args()
    if args.compare and not (args.legacy and args.observations):
        p.error("--compare requires --legacy and --observations")
    main(args)
