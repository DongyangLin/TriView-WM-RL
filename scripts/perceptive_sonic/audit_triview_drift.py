"""Offline contact diagnostics. Only baseline and carry propagate predictions.

Oracles replace current contact-query inputs at the same baseline state. They
never advance the recurrent memory or change the next state or controls.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'rsl_rl'), str(ROOT / 'source/unitree_rl_lab')]
from scripts.perceptive_sonic.audit_triview_wrench import (
    build, configure_execution, dataset, fixed_batches, seed_fields, to_device, yaw_mat,
)
from scripts.perceptive_sonic.summarize_triview_impacts import onset_counts, rates
from rsl_rl.triview_rssm.mechanics import direct_loads, impact_profile
from rsl_rl.triview_rssm.model import ContactRSSM, RSSMConfig
from rsl_rl.world_model_teacher.state import PhysicalState, select_lanes, state_is_valid


class Carry:
    """One gate per foot/surface class, foot pair or crossed pair, local to a window."""

    def __init__(self):
        self.last = None

    def __call__(self, gap, speed, width):
        result = impact_profile(gap, speed, width, self.last)
        self.last = torch.sigmoid(-gap[..., -1] / width)
        return result


def revelocity(c, f):
    lever = c.point - f.position[..., None, :]
    velocity = f.linear_velocity[..., None, :] + torch.cross(f.angular_velocity[..., None, :], lever, dim=-1)
    return c._replace(velocity=velocity)


def substitutions(net, task, frame, state, xi, real, out):
    """Freeze the RSSM and its global load parameters. Recompute local geometry and heads."""
    terrain = task.grounded_terrain
    dt, com = net.solver.dt, task.physics.com(xi)
    bodies, truth = task.analytic.kinematics.bodies_and_contact(real, com)
    params = net.sensor.load_head(out.hidden)
    f = frame.frames

    def query(feet):
        return terrain.mesh.contacts(feet, terrain.side_samples, terrain.side_radii)

    def normal(feet, contacts, links=frame.bodies):
        hybrid = frame._replace(frames=feet, contacts=contacts, bodies=links)
        ground = direct_loads(contacts, yaw_mat(state.rotation), params, dt, surface_normals=True,
                              local_side=net.local_side, impact_timing=True)
        pair, _ = net.pair(feet, terrain, dt)
        crossed, _, _ = net.shank(hybrid, terrain, com, dt)
        return ground.normal + (pair + crossed)

    position = f._replace(position=truth.position)
    rotation = f._replace(rotation=truth.rotation)
    velocity = f._replace(linear_velocity=truth.linear_velocity, angular_velocity=truth.angular_velocity)
    pose = f._replace(position=truth.position, rotation=truth.rotation)
    c = query(truth)
    loads = {
        'position': normal(position, query(position)),
        'rotation': normal(rotation, query(rotation)),
        'velocity': normal(velocity, revelocity(frame.contacts, velocity)),
        'pose': normal(pose, revelocity(c, pose)),
        'feet': normal(truth, c),
        'feet_shanks': normal(truth, c, bodies),
    }
    delta = f.position - truth.position
    rotation_cos = ((f.rotation * truth.rotation).sum((-1, -2)) - 1.) / 2.
    error = torch.stack([delta.norm(dim=-1)*1000, delta[..., 2].abs()*1000,
                         rotation_cos.clamp(-1., 1.).acos().rad2deg(),
                         (f.linear_velocity - truth.linear_velocity).norm(dim=-1),
                         (f.angular_velocity - truth.angular_velocity).norm(dim=-1)], -1)
    return loads, error


def rollout(net, task, batch, *, carry):
    # Every batch contains independent contiguous prefixes. Ended lanes remain
    # masked to the end. No per-window gate enters the module state dict.
    mask = batch.mask()
    live = mask[:, 0]
    prev = task.layout.memory(batch.memory)['previous_action'][:, 0]
    memory = net.start_memory(batch)
    state = PhysicalState(*(v[:, 0] for v in batch.state))
    rows = []
    options = dict(responses=(Carry(), Carry(), Carry())) if carry else {}
    for i in range(mask.shape[1]):
        xi, action = batch.physics[:, i], batch.action[:, i]
        frame = task.mesh_frame(state, xi)
        out = net(memory, state, prev, action, xi, frame, task, **options)
        live = live & mask[:, i] & frame.valid & state_is_valid(out.state)
        live = live & torch.isfinite(out.substep_wrench).flatten(1).all(-1)
        row = {'carry' if carry else 'base': out.substep_wrench[..., 6:]}
        if not carry:
            real = PhysicalState(*(v[:, i] for v in batch.state))
            loads, row['error'] = substitutions(net, task, frame, state, xi, real, out)
            row.update(loads)
        row['ok_carry' if carry else 'ok'] = live
        state = PhysicalState(*(select_lanes(live, v, last) for v, last in zip(out.state, state)))
        row['root_carry' if carry else 'root'] = 1000*(state.position - batch.next_state.position[:, i]).norm(dim=-1)
        memory, prev = select_lanes(live, out.hidden, 0.), action
        rows.append(row)
    return {key: torch.stack([r[key] for r in rows], 1) for key in rows[0]}


def compare(net, task, b):
    rows = rollout(net, task, b, carry=False) | rollout(net, task, b, carry=True)
    mask = b.mask()
    if (mask & ~(rows['ok'] & rows['ok_carry'])).any():
        raise ValueError('Diverged rollout, refusing to discard predictions')
    terrain = seed_fields(task.layout, b.context)['terrain']
    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
    rows.update(mask=mask, truth=b.wrench[..., 6:], ratio=ratio, minimum=torch.full_like(ratio, minimum))
    # No drift or pre-window contact history is available on the first step.
    for k, v in rows.items():
        if v.ndim == 5 and k != 'truth':
            torch.testing.assert_close(v[:, 0], rows['base'][:, 0], atol=.01, rtol=1.e-4)
    return {k: v.cpu() for k, v in rows.items() if k not in ('ok', 'ok_carry')}


def metrics(rows):
    mask = rows['mask']
    truth = rows['truth']
    threshold = rows['ratio'][..., None]

    def side(n):
        return n[..., :2].norm(dim=-1) > (threshold * n[..., 2].abs()).clamp_min(rows['minimum'][..., None])

    actual = side(truth)
    hit = actual[..., -1] & mask[..., None]
    target = truth[..., -1, :2].norm(dim=-1)
    result = {}
    for k, v in rows.items():
        if v.ndim != 5 or k == 'truth':
            continue
        if not torch.isfinite(v[mask]).all():
            raise ValueError(k)
        pred = side(v)
        xy = v[..., -1, :2].norm(dim=-1)
        yes = pred[..., -1] & mask[..., None]
        def count(p, t):
            return rates(int((p & t).sum()), int(p.sum()), int(t.sum()))

        def edges(p, t, valid):
            a = onset_counts(p, t, valid)
            return dict(**a, f1=2*a['exact']/max(1, a['predicted']+a['actual']))

        def sub(x):
            return x.transpose(2, 3).flatten(1, 2)
        result[k] = dict(
            all=count(yes, hit), after_start=count(yes[:, 1:], hit[:, 1:]),
            blocks_of_eight=[count(p, t) for p, t in zip(yes.split(8, 1), hit.split(8, 1))],
            by_step=[count(p, t) for p, t in zip(yes.unbind(1), hit.unbind(1))],
            side=edges(pred[..., -1], actual[..., -1], mask),
            touch=edges(v[..., -1, :].norm(dim=-1)>15., truth[..., -1, :].norm(dim=-1)>15., mask),
            substep=edges(sub(pred), sub(actual), mask.repeat_interleave(4, 1)),
            predicted_N=float(xy[hit].sum())/max(1, int(hit.sum())),
            mae_N=float((target - xy)[hit].abs().sum())/max(1, int(hit.sum())),
            changed_last=int((yes ^ (side(rows['base'])[..., -1] & mask[..., None])).sum()),
            normal_mae_N=float((v - truth).norm(dim=-1)[mask].mean()),
        )
    result['input_drift'] = [
        dict(n=int(m.sum()), **dict(zip(('mm','z_mm','deg','m_s','rad_s'), err[m].mean((0, 1)).tolist())))
        for m, err in zip(mask.unbind(1), rows['error'].unbind(1))]
    result['root_end_mm'] = {k: float(rows[k][:, -1][mask[:, -1]].mean()) for k in ('root', 'root_carry')}
    return result


@torch.no_grad()
def main(args):
    configure_execution('none', False)
    wp.init()
    device = torch.device(args.device)
    def read(path):
        return torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    saved = read(args.run / 'rank_0/model_499.pt')
    fit = read(args.fit)
    cfg = replace(RSSMConfig(**saved['metadata']['dynamics_config']), **json.loads(fit['options']))
    if not cfg.impact_timing or fit['scene'] != saved['metadata']['scene_fingerprint']:
        raise ValueError('Need a matching impact-timing model')
    task, initial, _ = build(saved, args)
    task = to_device(task, device)
    model = ContactRSSM(cfg, initial.solver)
    model.load_state_dict(fit.pop('weights'))
    model = model.to(device).eval()
    records = []
    started = time.monotonic()
    for step in args.steps:
        labels = read(args.sources_root / f'tvcheck_source{step}{args.group}_1217/contact_labels.pt')
        if (labels['scene_fingerprint'] != fit['scene'] or labels['iteration'] != step or
                labels['replay']['schema_id'] != saved['metadata']['schema_id']):
            raise ValueError('Incompatible Newton replay')
        buf = labels['replay']
        columns = slice(1+2*args.shard, None, 2*args.shards)
        buf['data'] = {k: v[:, columns] for k, v in buf['data'].items()}
        buf['config']['num_envs'] = buf['data']['valid'].shape[1]
        replay = dataset(labels, device)
        for i, b in enumerate(fixed_batches(replay, args.batch, args.horizon)):
            records.append(compare(model, task, b))
            if i % 4 == 0:
                print(step, i+1, round(time.monotonic()-started, 2), flush=True)
        del replay
    rows = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    meta = dict(fit=fit, steps=args.steps, group=args.group, horizon=args.horizon,
                shard=args.shard, shards=args.shards)
    if args.dump:
        torch.save((meta, rows), args.dump)
    report = dict(meta=meta, results=metrics(rows))
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')



def combine(paths):
    """Join all disjoint CPU shards in time-major, then environment order."""
    shards = [torch.load(path, map_location='cpu', weights_only=True, mmap=True) for path in paths]
    shards.sort(key=lambda x: x[0]['shard'])
    meta = shards[0][0]
    if len(shards) != meta['shards'] or any(m != (meta | {'shard': i}) for i, (m, _) in enumerate(shards)):
        raise ValueError('Missing, duplicate or incompatible drift shards')
    if 512 % len(shards):
        raise ValueError('Choose a divisor of 512 for equal-size shards')
    envs = 512 // len(shards)
    rows = {k: torch.stack([r[k].unflatten(0, (-1, envs)) for _, r in shards], 2).flatten(0, 2)
            for k in shards[0][1]}
    report = dict(meta={k: v for k, v in meta.items() if k != 'shard'}, results=metrics(rows),
                  paired_interval=intervals(rows))
    if len(meta['steps']) > 1:
        report['by_policy'] = {
            str(step): metrics({k: v.chunk(len(meta['steps']))[i] for k, v in rows.items()})
            for i, step in enumerate(meta['steps'])
        }
    return report


def intervals(rows):
    """Paired descriptive bootstrap on 512 environment IDs shared across source policies."""
    ref, mask = rows['truth'], rows['mask']
    ratio, minimum = rows['ratio'], rows['minimum']

    def event(v):
        n = v[..., -1, :]
        return (n[..., :2].norm(dim=-1) > (ratio*n[..., 2].abs()).clamp_min(minimum)) & mask[..., None]

    def per_id(flag):
        return flag.unflatten(0, (-1, 512)).sum(dim=(0, 2, 3)).float()

    ids = torch.randint(512, (2000, 512), generator=torch.Generator().manual_seed(42))
    weights = torch.zeros(2000, 512).scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float))

    def draws(pred, actual):
        matches = weights @ per_id(pred & actual)
        total = weights @ (per_id(pred) + per_id(actual))
        return 200 * matches / total.clamp_min(1)

    def edges(x):
        return x[:, 1:] & ~x[:, :-1] & mask[:, :-1, None]

    def scores(x):
        p, t = event(x), event(ref)
        return torch.stack((draws(p, t), draws(p[:, -1:], t[:, -1:]), draws(edges(p), edges(t))), 1)

    base = scores(rows['base'])
    return {k: dict(zip(('all', 'last', 'onset'),
                        torch.quantile(scores(v)-base, torch.tensor([.025,.975]), dim=0).T.tolist()))
            for k, v in rows.items() if v.ndim == 5 and k not in ('truth', 'base')}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--sources-root', type=Path, required=True)
    p.add_argument('--group', choices=['b','c'], default='c')
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--steps', nargs='+', type=int, default=[499,1499,2499])
    p.add_argument('--horizon', type=int, default=8)
    p.add_argument('--device', default='cpu', choices=['cpu','cuda:0'])
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--dump', type=Path)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=ROOT/'.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path, required=True)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards <= 512 or 512 % args.shards:
        p.error("Use a valid shard index and a divisor of 512")
    main(args)
