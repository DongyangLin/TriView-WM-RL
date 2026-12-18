"""Compare physical replay, same-start action differences and actual policy steps."""

import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.perceptive_sonic.summarize_triview_physics import read
from scripts.perceptive_sonic.summarize_triview_fd import discounted, interval


def physical(baseline, candidate, simfile):
    a, b, n = map(read, (baseline, candidate, simfile))
    if len({Path(x['source']).resolve() for x in (a, b, n)}) != 1:
        raise ValueError('Mismatch between action sources')
    src = read(a['source'])
    if n['mesh'] != src['scene_fingerprint']:
        raise ValueError('Mesh changed')

    def ids(part):
        return [n['links'].index(side + '_' + part + '_link') for side in ('left', 'right')]

    samples = {}
    for t, raw in a['runs'].items():
        s, p = raw['real'], raw['model']
        y = b['runs'][t]['model']
        sim = n['branches'][f'{t}_32']
        mask = s['valid'][-1]
        for z in (p, y):
            torch.testing.assert_close(z['raw'][0], s['raw'][0])
            if not z['valid'][-1][mask].all():
                raise ValueError(f'Lost valid lanes at {t}')
        feet = sim['external'][:, :, ids('ankle_roll'), :, 2]
        shank = sim['external'][:, :, ids('knee'), :, 2].mean(-1).sum(-1)
        bearing = shank.amax(0) > 15.0

        # The calculated sole site, not the ankle-link origin, is used on both sides.
        def low(r):
            return r['feet'][1:, ..., 2] - r['floor'][1:, :, 1:] < -0.05

        actual = low(s)

        def first(x):
            contact = (x > 15.0).permute(1, 2, 0, 3).flatten(2)
            return torch.where(contact.any(-1), contact.int().argmax(-1), contact.shape[-1])

        def score(r):
            z = r['raw'][-1, :, 2] - sim['root'][-1, :, 2]
            below = low(r)
            wrong = below & ~actual
            sh = r['shank_force'][..., 2].sum(-1)
            pred = sh.amax(0) > 15.0
            f = r['substeps']
            delta = f - feet
            first_true = first(feet)
            first_pred = first(f)
            error = (first_true - first_pred).abs()
            paired = (first_true < 128) & (first_pred < 128)
            late = (first_true > 0) & (first_true < 128)

            def avg(x):
                return x.float().flatten(1).mean(-1)

            exact = sh[0] > 15
            truth = shank[0] > 15
            return dict(
                first_shank_true=truth,
                first_shank_pred=exact,
                first_shank_tp=truth & exact,
                first_impulse=(delta[0].sum(-1) * 0.005).abs().mean(-1),
                abs_z=z.abs(),
                bias=z,
                large=z.abs() > 0.30,
                low=below.any(0).any(-1),
                false_low=wrong.any(0).any(-1),
                false_steps=wrong.sum((0, 2)),
                missed_low=(actual & ~below).any(0).any(-1),
                true_support=bearing,
                detected=pred & bearing,
                false_support=pred & ~bearing,
                missed_support=bearing & ~pred,
                shank_mae=(sh - shank).abs().mean(0),
                fz_mae=delta.abs().mean((0, 2, 3)),
                impulse_mae=delta.sum(-1).abs().mean((0, 2)) * 0.005,
                impulse_drift=delta.sum((0, 3)).abs().mean(-1) * 0.005,
                onset=avg(error),
                paired=paired.sum(-1),
                paired_error=(error * paired).sum(-1),
                late=late.sum(-1),
                late_within_one=((error <= 1) & late).sum(-1),
                misses=((first_true < 128) & (first_pred == 128)).sum(-1),
                ghosts=((first_true == 128) & (first_pred < 128)).sum(-1),
            )

        stairs = src['terrain'][t, :, 1 + src['terrain_names'].index('pyramid_stairs')].bool()
        down = stairs & ((s['floor'][-1, :, 0] - s['floor'][0, :, 0]) < -0.04)
        samples[t] = dict(mask=mask, down=down, truth=actual.any(0).any(-1), old=score(p), new=score(y))

    def group(times, stairs=False):
        def cat(fn):
            return torch.cat([fn(samples[t]) for t in times])

        valid = cat(lambda d: d['mask'] & d['down'] if stairs else d['mask'])
        result = dict(n=int(valid.sum()), true_low=int(cat(lambda d: d['truth'])[valid].sum()))
        for key in ['old', 'new']:
            row = {}
            for metric in samples[0][key]:
                x = cat(lambda d: d[key][metric])[valid]
                row[metric] = float(x.mean()) if x.is_floating_point() else int(x.sum())
            row.update(
                precision=row['detected'] / max(1, row['detected'] + row['false_support']),
                recall=row['detected'] / max(1, row['true_support']),
                paired_ms=5 * row['paired_error'] / max(1, row['paired']),
                late_rate=row['late_within_one'] / max(1, row['late']),
            )
            result[key] = row
        return result

    moving = [t for t in samples if t]
    return dict(
        before=str(a['checkpoint']),
        after=str(b['checkpoint']),
        source=a['source'],
        reset=group([0]),
        moving=group(moving),
        down=group(moving, True),
        windows={t: group([t]) for t in moving},
    )


def probes(folders, variants=('shank', 'unified')):
    results = {}
    all_deltas = {}
    for folder in folders:

        def load(k):
            return read(folder / (k + '.pt'))

        ref = load(variants[0])

        def match(d):
            assert d['checkpoint'] == ref['checkpoint'] and d['reset_seed'] == ref['reset_seed']
            for key, x in ref['start'].items():
                if key != 'action':
                    torch.testing.assert_close(d['start'][key], x, atol=0.0, rtol=0.0)

        def pair(name):
            a, b = load(name + '_p'), load(name + '_m')
            match(a)
            match(b)
            assert a['scale'] == -b['scale']
            return a, b

        r1, r2 = pair(variants[0] + '_random')
        dx = (r1['start']['action'] - r2['start']['action']) / (2.0 * r1['scale'])
        target = (discounted(r1, 0, 32) - discounted(r2, 0, 32)) / (2.0 * r1['scale'])
        result = {}
        for variant in variants:
            base = load(variant)
            if len(base['reward']) < 256:
                raise ValueError('Need 256 Newton steps for policy comparisons')
            match(base)
            torch.testing.assert_close(base['reward'], ref['reward'], rtol=0.0, atol=0.0)
            if variants[1] == 'frozen_base':
                for name in ('wm_reward', 'duration', 'switch', 'touchdown', 'alive', 'predicted_features',
                             'predicted_value', 'value_gain', 'policy_loss'):
                    torch.testing.assert_close(base[name], ref[name], rtol=0., atol=0.)
            actor = pair(variant + '_actor')
            policy = pair(variant + '_policy')
            adam = load(variant + '_adam')
            match(adam)
            g = base['gradients'][-1]
            torch.testing.assert_close(
                actor[0]['start']['action'] - actor[1]['start']['action'],
                2 * actor[0]['scale'] * torch.nn.functional.normalize(g, dim=-1, eps=1.0e-8),
                rtol=1.0e-5,
                atol=2.0e-6,
            )
            prediction = (dx * g).sum(-1)
            use = (prediction.abs() > 1.0e-6) & (target.abs() > 1.0e-6)
            peak = g.norm(dim=-1).argmax()
            row = dict(
                peak_lane=int(peak),
                peak_grad=float(g[peak].norm()),
                peak_random_prediction=float(prediction[peak]),
                peak_random_fd=float(target[peak]),
                peak_actor_fd=float(
                    (discounted(actor[0], 0, 32) - discounted(actor[1], 0, 32))[peak] / (2 * actor[0]['scale'])
                ),
                steps=len(adam['reward']),
                rms_action=float((adam['start']['action'] - ref['start']['action']).square().mean().sqrt()),
                policy_norm=float(base['policy_grad_norm']),
                action_error=float(base['first_action_error']),
                random_agreement=interval((prediction[use] * target[use] > 0).float()),
                mean_duration=float(base['duration'].float().mean()),
            )
            for h in (32, 256):
                if h > len(ref['reward']):
                    continue
                for k, v in [
                    ('base', ref),
                    ('adam', adam),
                    ('policy_plus', policy[0]),
                    ('policy_minus', policy[1]),
                ]:
                    row[k + str(h)] = float(discounted(v, 0, h).mean())
                row['adam_delta' + str(h)] = interval(discounted(adam, 0, h) - discounted(ref, 0, h))
            deltas = dict(
                actor_plus32=discounted(actor[0], 0, 32) - discounted(ref, 0, 32),
                actor32=discounted(actor[0], 0, 32) - discounted(actor[1], 0, 32),
                policy256=discounted(policy[0], 0, 256) - discounted(policy[1], 0, 256),
                policy32=discounted(policy[0], 0, 32) - discounted(policy[1], 0, 32),
                adam32=discounted(adam, 0, 32) - discounted(ref, 0, 32),
                plus256=discounted(policy[0], 0, 256) - discounted(ref, 0, 256),
                adam256=discounted(adam, 0, 256) - discounted(ref, 0, 256),
            )
            for key, x in deltas.items():
                row[key + '_effect'] = interval(x)
                all_deltas.setdefault(key, {}).setdefault(variant, []).append(x)
            result[variant] = row
        results[ref['reset_seed']] = result
    results["paired"] = {}
    for key, v in all_deltas.items():
        before, after = [torch.stack(v[k]).mean(0) for k in variants]
        results['paired'][key] = {
            variants[0]: interval(before), variants[1]: interval(after), 'delta': interval(after - before)
        }
    return results


def policy_returns(folders, variants=('shank', 'unified')):
    """Paired rewards through termination. Resample environment IDs across both reset seeds."""
    before, after = folders
    effects = {}
    rows = {}
    for path in sorted(before.glob('fd*.pt')):
        f = path.name
        x, y = read(before / f), read(after / f)
        for k in ('seed', 'reset_seed', 'scene_from'):
            if x[k] != y[k]:
                raise ValueError(f'Mismatch {k}')
        for k, z in x['start'].items():
            if k != 'action':
                torch.testing.assert_close(z, y['start'][k], rtol=0.0, atol=0.0)

        if min(len(t["reward"]) for t in (x, y)) < 480:
            raise ValueError("Short policy evaluation")

        def alive_prefix(d):
            return d['ended'].long().cumsum(0) - d['ended'].long() == 0

        common = (alive_prefix(x) & alive_prefix(y))[:448].long().sum(0)
        matched = (
            (common > 32)
            & (x['duration'] == 32)
            & (y['duration'] == 32)
            & x['alive']
            & y['alive']
            & ~x['switch']
            & ~y['switch']
            & ~x['touchdown']
            & ~y['touchdown']
        )

        def metrics(d):
            mask = alive_prefix(d)[:448]
            terms = discounted(d, 0, 448, 'terms')
            return dict(
                g32=discounted(d, 0, 32),
                g128=discounted(d, 0, 128),
                g448=discounted(d, 0, 448),
                alive_steps=mask.double().sum(0),
                terminated=(mask & d['terminated'][:448]).any(0).double(),
                common_return=discounted(d, 0, common),
                common_clearance=discounted(d, 0, common, 'terms')[:, 1],
                slip=terms[:, 0],
                clearance=terms[:, 1],
                stumble=terms[:, 2],
                support=terms[:, 3],
                step_reward=d['reward'].double().mean(0),
            )

        a, b = metrics(x), metrics(y)
        rows[x['reset_seed']] = {k: [float(a[k].mean()), float(b[k].mean())] for k in a}
        rows[x['reset_seed']]['common_h32'] = dict(
            count=int(matched.sum()),
            value_mae=[
                float((d['predicted_value'] - discounted(d, 32, 448))[matched].abs().mean()) for d in (x, y)
            ],
            height_mae=[
                float((d['predicted_features'][:, 0] - d['real_features'][:, 0])[matched].abs().mean())
                for d in (x, y)
            ],
            policy_grad=[float(d['policy_grad_norm']) for d in (x, y)],
        )
        for k in a:
            effects.setdefault(k, []).append((a[k], b[k]))
    rows['pooled'] = {}
    for k, pairs in effects.items():
        x, y = (torch.stack(v).mean(0) for v in zip(*pairs, strict=True))
        rows['pooled'][k] = {variants[0]: float(x.mean()), variants[1]: float(y.mean()), 'change': interval(y - x)}
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--physics', nargs=3, type=Path)
    modes.add_argument('--policies', nargs=2, type=Path)
    modes.add_argument('--probes', nargs='+', type=Path)
    parser.add_argument('--gradient', action='store_true', help="Compare unified with detached SONIC")
    args = parser.parse_args()
    variants = ('unified', 'frozen_base') if args.gradient else ('shank', 'unified')
    if args.policies:
        data = policy_returns(args.policies, variants)
    elif args.physics:
        data = physical(*args.physics)
    else:
        data = probes(args.probes, variants)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
