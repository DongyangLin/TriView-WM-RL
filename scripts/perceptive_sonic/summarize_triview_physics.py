"""Newton comparisons with matched episode, lane, action and ground datum."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch


def read(p):
    return torch.load(p, weights_only=True, map_location="cpu", mmap=True)


def local_errors(pred, truth):
    height = pred["raw"][..., 2] - truth["raw"][..., 2]
    ground = pred["floor"][..., 0] - truth["floor"][..., 0]
    return height, ground, height - ground


def compare(a, truth, sim, mask, steps):
    height, ground, relative = local_errors(a, truth)
    z = a['raw'][1:, :, 2]
    fresh = sim['root'][:, :, 2]
    gap = a['feet'][1:, ..., 2] - a['floor'][1:, :, 1:]
    keep = a['valid'][-1] & mask
    if not keep.any():
        return {'n': 0}

    def avg(value):
        return float(value[keep].double().mean())

    def step(i):
        j = i - 1
        diff = z[j] - fresh[j]
        return dict(
            n=int(keep.sum()),
            world_bias=avg(height[i]),
            terrain_bias=avg(ground[i]),
            local_bias=avg(relative[i]),
            local_mae=avg(relative[i].abs()),
            newton_bias=avg(diff),
            newton_mae=avg(diff.abs()),
            low30=int(((diff < -0.3) & keep).sum()),
            foot_below=avg((gap[j] < -0.10).all(-1)),
            root_l2=avg((a['raw'][i, :, :3] - sim['root'][j]).norm(dim=-1)),
            delta_z=avg(z[j] - a['raw'][0, :, 2]),
            delta_ground=avg(a['floor'][i, :, 0] - a['floor'][0, :, 0]),
            spin_peak=float(a['spin'][i, keep].max()),
            qd_peak=float(a['raw'][i, keep, 42:].abs().max()),
        )

    return {i: step(i) for i in steps}


def actor_results(path):
    from scripts.perceptive_sonic.summarize_triview_fd import discounted

    out = {}
    for f in sorted(path.glob('fd*.pt')):
        x, y = read(f), read(path / ('support_' + f.name))
        for key in ('start', 'ended', 'reward', 'real_value', 'terms'):
            torch.testing.assert_close(x[key], y[key], rtol=0.0, atol=0.0)
        assert len(x['reward']) >= 480

        def masks(d):
            end = d['duration']
            survived = torch.cat((torch.ones_like(d['ended'][:1]), (~d['ended']).cumprod(0).bool()))
            alive = d['alive'] & survived[end, torch.arange(len(end))]
            return alive, (end == 32) & alive & ~d['switch'] & ~d['touchdown']

        common = masks(x)[1] & masks(y)[1]

        def row(d):
            end = d['duration']
            alive, full = masks(d)
            dz = d['predicted_features'][:, 0] - d['real_features'][:, 0]
            tgt = discounted(d, end, 448)
            err = d['predicted_value'] - tgt
            real_err = d['real_value'][end, torch.arange(len(end))] - tgt

            def group(m):
                if not m.any():
                    return {'n': 0}
                return dict(
                    n=int(m.sum()),
                    bias=float(dz[m].mean()),
                    mae=float(dz[m].abs().mean()),
                    v_mae=float(err[m].abs().mean()),
                    v_bias=float(err[m].mean()),
                    real_v_mae=float(real_err[m].abs().mean()),
                )

            g = d['gradients']
            return dict(
                common=group(common),
                full=group(full),
                all=group(alive),
                mean_duration=float(end.float().mean()),
                action_error=float(d['first_action_error']),
                finite=bool(g.isfinite().all()),
                max_norm=float(g[-1].norm(dim=-1).max()),
                policy_norm=float(d['policy_grad_norm']),
            )

        out[x['reset_seed']] = dict(before=row(x), after=row(y))
    return out


def loads(pred, sim, ids, mask):
    r = sim['external'][:, :, ids, :, 2].mean(-1)[:, mask]
    p = pred['shank_force'][:, mask, :, 2]

    def counts(a, b):
        return dict(
            true=int((a > 15).sum()),
            pred=int((b > 15).sum()),
            tp=int(((a > 15) & (b > 15)).sum()),
            mae=float((a - b).abs().mean()),
        )

    return dict(first=counts(r[0], p[0]), each=counts(r, p), peak=counts(r.sum(-1).amax(0), p.sum(-1).amax(0)))


def alarm_stats(paths):
    results = []
    for path in paths:
        d = read(path)
        keep = d['valid']
        rows = torch.arange(len(keep))
        first = d['first'] - 1
        assert keep[rows, first].all()
        n = d['newton'].abs()
        p = d['health'][..., [0, 1, 6, 7]]
        threshold = torch.tensor([100.0, 100.0, 1.25, 1.25])
        i = d['reward'].amin(-1).argmin()
        j = d['reward'][i].argmin()
        results.append(
            dict(
                source=str(path),
                n=len(n),
                starts=len(d['start'].unique(dim=0)),
                environments=len(d['env'].unique()),
                valid_steps=int(keep.sum()),
                alarm_newton=((n > threshold) & keep[..., None]).any(1).sum(0).tolist(),
                alarm_first=(n[rows, first] > threshold).sum(0).tolist(),
                pred_peak=p[keep].amax(0).tolist(),
                real_peak=n[keep].amax(0).tolist(),
                worst=dict(
                    seed=int(d['seed'][i]),
                    lane=int(d['env'][i]),
                    step=int(j) + 1,
                    first=int(first[i]) + 1,
                    pred=p[i, j].tolist(),
                    real=n[i, j].tolist(),
                    reward=float(d['reward'][i, j]),
                ),
            )
        )
    return results


def report(args):
    source = read(args.source)
    d = source['replay']['data']
    sim = read(args.newton)
    if sim['mesh'] != source['scene_fingerprint'] or Path(sim['source']).resolve() != args.source.resolve():
        raise ValueError('Newton labels do not match')
    anchor = read(args.baseline)
    if Path(anchor['source']).resolve() != args.source.resolve():
        raise ValueError('Model source differs')
    alternatives = {path.stem: read(path) for path in args.compare}
    results = dict(recorder=sim['recorder'], source=str(args.source), windows={})
    for t, base in anchor['runs'].items():
        s, p = base['real'], base['model']
        fresh = sim['branches'][f'{t}_32']
        other = {}
        for k, v in alternatives.items():
            if t not in v['runs']:
                continue
            if Path(v['source']).resolve() != args.source.resolve():
                raise ValueError(k)
            if Path(v['checkpoint']).resolve() != Path(anchor['checkpoint']).resolve():
                raise ValueError('Unmatched weights')
            for mode, y in v['runs'][t].items():
                torch.testing.assert_close(y['raw'][0], s['raw'][0])
                key = 'revised_model' if mode == 'model' else mode
                if key in other or key in base:
                    raise ValueError('Duplicate model variant')
                other[key] = y
        m = s['valid'][-1] & p['valid'][-1]
        label = source['terrain'][t, :, 1:]
        torch.testing.assert_close(label.sum(1), torch.ones_like(label[:, 0]))
        stairs = label[:, source['terrain_names'].index('pyramid_stairs')].bool()
        down = (s['floor'][-1, :, 0] - s['floor'][0, :, 0]) < -0.04
        old = m & ~p['switch'][:-1].any(0)
        large = m & ((p['raw'][-1, :, 2] - s['raw'][-1, :, 2]) < -0.30)
        masks = dict(
            all=m,
            fixed=old,
            large=large,
            other=m & ~large,
            stairs_down=m & stairs & down,
            stairs_rest=m & stairs & ~down,
            even=m & (torch.arange(len(m)) % 2 == 0),
            odd=m & (torch.arange(len(m)) % 2 == 1),
        )
        masks.update({k: m & label[:, i].bool() for i, k in enumerate(source['terrain_names'])})
        # The initial origin is tied to the reset tile. Curriculum changes
        # can move it later, so use the saved heading for all motion windows.
        raw = s['raw']
        qw, qx, qy, qz = raw[0, :, 3:7].unbind(-1)
        forward = torch.stack((1 - 2 * (qy.square() + qz.square()), 2 * (qx * qy + qw * qz)), -1)
        along = ((raw[-1, :, :2] - raw[0, :, :2]) * forward).sum(-1)
        if 'external' in fresh:
            forces = fresh['external'][..., 2].mean(-1)
            ids = [i for i, k in enumerate(sim['links']) if k not in source['contact_sources']['feet']]
            bearing = forces[:, :, ids].sum(-1).amax(0) > 15.0
            masks.update(extra=m & bearing, feet_only=m & ~bearing)
        out = {}
        for group, mask in masks.items():
            if not mask.any():
                continue
            steps = (1, 4, 8, 12, 16, 24, 32) if group in ('all', 'fixed', 'extra', 'large') else (32,)
            item = {
                key: compare(y, s, fresh, mask, steps)
                for key, y in {**base, **other}.items()
                if group in ('all', 'fixed', 'extra', 'large') or key in ('real', 'model', 'revised_model')
            }
            item['count'] = int(mask.sum())
            item['n_drop'] = int((mask & down).sum())
            item['n_large'] = int((mask & large).sum())
            item['n_forward'] = int((mask & (along > 0.0)).sum())
            if t == 0:
                origin = sim['origins'][mask]
                item['origin_radius_m'] = float((raw[0, mask, :2] - origin[:, :2]).norm(dim=-1).mean())
                item['origin_height_error_m'] = float((s['floor'][0, mask, 0] - origin[:, 2]).abs().max())
            if 'external' in fresh:
                item['extra'] = int((mask & bearing).sum())
                item['vertical_N'] = {
                    key: float(forces[:, mask, i].mean())
                    for i, key in enumerate(sim['links'])
                    if forces[:, mask, i].abs().max() > 1.0
                }
            out[group] = item
        if 'measured_feet' in other:
            matched = m & bearing & other['measured_feet']['valid'][-1] & other['measured_legs']['valid'][-1]
            out['oracle'] = {
                k: compare(other[k], s, fresh, matched, (8, 16, 32)) for k in ('measured_feet', 'measured_legs')
            }
        if 'revised_model' in other:
            rev = other['revised_model']
            if not rev['valid'][-1][m].all():
                raise ValueError('Invalid revised trajectory inside the comparison set')
            ids = [sim['links'].index(k) for k in ('right_knee_link', 'left_knee_link')]
            out['loads'] = loads(rev, fresh, ids, m)
            bearing = fresh['external'][:, :, ids, :, 2].mean(-1).sum(-1).amax(0) > 15.0
            pred = rev['shank_force'][..., 2].sum(-1).amax(0) > 15.0
            for label, choose in [
                ('true', bearing & pred),
                ('false', ~bearing & pred),
                ('neither', ~bearing & ~pred),
                ('miss', bearing & ~pred),
            ]:
                valid = m & choose
                out['loads'][label] = {
                    key: compare(r, s, fresh, valid, (32,)) for key, r in [('before', p), ('after', rev)]
                }

            # Compare at the start of the first predicted support interval.
            ix = (m & pred & ~bearing).nonzero(as_tuple=True)[0]
            when = (rev['shank_force'][:, ix, :, 2].sum(-1) > 15.0).int().argmax(0)
            out['loads']['false_below_5cm'] = {
                key: int(((r['feet'][when, ix, :, 2] - r['floor'][when, ix, 1:]).amin(-1) < -0.05).sum())
                for key, r in [('pred', rev), ('real', s)]
            }
            for key, r in [('before', p), ('after', rev)]:
                f = r['force'][:, m]
                g = fresh['terrain_force'][:, m]
                out['loads'][key] = dict(
                    foot_z_mae=float((f - g)[..., 2].abs().mean()),
                    foot_xy_mag_mae=float((f[..., :2].norm(dim=-1) - g[..., :2].norm(dim=-1)).abs().mean()),
                )
        valid = s['valid']

        def hit(force):
            return force[..., :2].norm(dim=-1) > (force[..., 2].abs() * source['ratio'][t : t + 32]).clamp_min(
                source['minimum']
            )

        hr = hit(d['wrench'][t : t + 32, ..., -1, 6:])
        hn = hit(fresh['normal'])
        out['reproduction'] = dict(
            hits=int(hr[valid].sum()),
            repeat_hits=int(hn[valid].sum()),
            exact_hits=int((hr & hn)[valid].sum()),
            max_qd=float(fresh['joint_speed'][valid].max()),
            max_spin=float(fresh['body_spin'][valid].max()),
            max_reward=float(d['reward'][t : t + 32][valid].abs().max()),
            max_component=float(d['reward_components'][t : t + 32][valid].abs().max()),
        )
        results['windows'][t] = out
    if args.alarms:
        results['alarms'] = alarm_stats(args.alarms)
    if args.actor:
        results['actor'] = actor_results(args.actor)
    args.output.write_text(json.dumps(results, indent=None, allow_nan=False) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['baseline', 'source', 'newton', 'output']:
        p.add_argument(k, type=Path)
    p.add_argument('--compare', nargs='+', type=Path, default=[])
    p.add_argument('--actor', type=Path)
    p.add_argument('--alarms', nargs='+', type=Path)
    report(p.parse_args())
