"""Evaluate signed Newton probes, excluding every post-reset reward."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.perceptive_sonic.audit_triview_fd import GAMMA, TERMS, H, direction


def interval(x):
    a = np.asarray(x, dtype=np.float64)
    if not len(a):
        return None
    rng = np.random.default_rng(41)
    means = rng.choice(a, (3000, len(a))).mean(1)
    return dict(n=len(a), mean=float(a.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())


def discounted(data, start, length, key='reward'):
    """Vector of variable-horizon returns, absorbing after the first end, including its reward."""
    n = data['reward'].shape[1]
    t = torch.arange(len(data[key]))[:, None]
    stop = data['ended'].long().cumsum(0) - data['ended'].long()
    mask = (t >= start) & (t < start + length) & (stop == 0)
    weights = mask * GAMMA ** (t - start).clamp_min(0).double()
    return (data[key] * weights.reshape(len(t), n, *([1] * (data[key].ndim - 2)))).sum(0)


def calibration(base):
    d = base['duration']
    lane = (d, torch.arange(len(d)))
    V = base['real_value']
    horizon = min(448, len(V) - H - 1)
    if horizon < 1:
        raise ValueError("Need observed outcomes after the last possible handoff")
    survived = torch.cat((torch.ones_like(base['ended'][:1]), (~base['ended']).cumprod(0).bool()))
    paired = base['alive'] & survived[lane]
    early = base['switch'] | base['touchdown']
    output = {}
    for name, start, estimate, valid in (
        ('initial', torch.zeros_like(d), V[0], d >= 0),
        ('real_handoff', d, V[lane], paired),
        ('imagined_handoff', d, base['predicted_value'], paired),
        ('switch', d, base['predicted_value'], paired & base['switch']),
        ('touch_only', d, base['predicted_value'], paired & base['touchdown'] & ~base['switch']),
        ('horizon', d, base['predicted_value'], paired & ~early & (d == H)),
    ):
        if not valid.any():
            continue
        real = discounted(base, start, horizon)
        error = estimate - real
        row = dict(
            estimate=float(estimate[valid].mean()),
            observed=float(real[valid].mean()),
            bias=interval(error[valid]),
            mae=float(error[valid].abs().mean()),
            correlation=(
                float(torch.corrcoef(torch.stack([estimate[valid], real[valid]]))[0, 1])
                if valid.sum() > 1 and real[valid].std() > 0 and estimate[valid].std() > 0
                else None
            ),
            terminated=int((valid & ~survived[start + horizon, lane[1]]).sum()),
        )
        for length in sorted({n for n in (8, 32, 128, horizon) if n <= horizon}):
            idx = (start + length, lane[1])
            td = estimate - discounted(base, start, length) - GAMMA**length * V[idx] * survived[idx]
            row['bias_' + str(length)] = interval(td[valid])
        output[name] = row
    wm = (base['wm_reward'] * GAMMA ** torch.arange(H)[:, None] * (torch.arange(H)[:, None] < d)).sum(0)
    model_bootstrap = GAMMA**d * base['alive'] * base['predicted_value']
    real_pre = discounted(base, 0, d)
    real_tail = GAMMA**d * discounted(base, d, horizon)
    use = d > 0
    output['decomposition'] = dict(
        tail_steps=horizon,
        n=int(use.sum()),
        mean_h=float(d.float().mean()),
        model_prefix=float(wm[use].mean()),
        real_prefix=float(real_pre[use].mean()),
        model_tail=float(model_bootstrap[use].mean()),
        real_tail=float(real_tail[use].mean()),
        prefix_bias=interval((wm - real_pre)[use]),
        tail_bias=interval((model_bootstrap - real_tail)[use]),
        total_bias=interval((wm + model_bootstrap - real_pre - real_tail)[use]),
        predicted_alive_real_end=int((base['alive'] & ~survived[lane]).sum()),
        predicted_end_real_alive=int((~base['alive'] & survived[lane]).sum()),
        pure_state_shift=interval((base['predicted_value'] - V[lane])[paired]),
    )
    return output


def agreement(model, actual, use):
    measured = use & (actual.abs() > 1.0e-6)
    test = measured & (model.abs() > 1.0e-6)
    return dict(
        model=interval(model[use]),
        newton=interval(actual[use]),
        newton_nonzero=int(measured.sum()),
        model_nonzero=int((use & (model.abs() > 1.0e-6)).sum()),
        agreement=interval(((model * actual)[test] > 0).float()),
        correlation=(
            float(torch.corrcoef(torch.stack([model[use], actual[use]]))[0, 1])
            if use.sum() > 1 and model[use].std() > 0 and actual[use].std() > 0
            else None
        ),
    )


def compare(base, plus, minus):
    scale = plus['scale']
    probe = plus['probe']
    if scale <= 0 or minus['scale'] != -scale or probe != minus['probe']:
        raise ValueError('Need matched central differences')
    for side in (plus, minus):
        for k in ('seed', 'checkpoint', 'reset_seed'):
            assert side[k] == base[k]
        for k in base['start']:
            if k != 'action':
                assert torch.equal(side['start'][k], base['start'][k]), k
    length = base['duration'].clamp_max(8)
    active = length > 0

    def diff(h, key='reward'):
        return (discounted(plus, 0, h, key) - discounted(minus, 0, h, key)) / (2 * scale)

    out = dict(
        probe=probe,
        scale=scale,
        action_rms=float(((plus['start']['action'] - minus['start']['action']) / 2).square().mean().sqrt()),
    )
    if probe != 'policy':
        step = direction(probe, base)
        expected = (base['gradients'] * step).sum(-1)
        torch.testing.assert_close(
            plus['start']['action'] - minus['start']['action'], 2 * scale * step, atol=2e-6, rtol=1e-5
        )
        actual = diff(length, 'terms')
        out['terms'] = {k: agreement(expected[i], actual[:, i], active) for i, k in enumerate(TERMS)}
        out['wm'] = agreement((base['wm_grad'] * step).sum(-1), diff(base['duration']), active)
        out['return32'] = agreement(expected[4], diff(32), active)
    available = min(len(v['reward']) for v in (base, plus, minus))
    horizons = [h for h in (1, 8, 32, 64, 128, 448) if h <= available]
    out['term_change'] = {k: interval(diff(length, 'terms')[:, i][active]) for i, k in enumerate(TERMS)}
    out['return_abs_per_pair'] = {str(h): float(diff(h)[active].abs().mean()) for h in horizons}
    out['term_abs_per_pair'] = {
        k: float(diff(length, 'terms')[active, i].abs().mean()) for i, k in enumerate(TERMS)
    }
    out['returns'] = {str(h): interval(diff(h)[active]) for h in horizons}
    out['difference_from_base'] = {
        str(h): interval((discounted(plus, 0, h) - discounted(base, 0, h))[active]) for h in horizons
    }
    return out


def grouped_interval(values, mask):
    """Percentile interval for the row mean, resampling whole environment columns."""
    keep = mask.any(0)
    if not keep.any():
        return None
    n = mask.sum(0)[keep].numpy()
    total = torch.where(mask, values.double(), 0.0).sum(0)[keep].numpy()
    rng = np.random.default_rng(71)
    index = rng.integers(len(n), size=(3000, len(n)))
    means = total[index].sum(1) / n[index].sum(1)
    return dict(
        n=int(n.sum()),
        lanes=len(n),
        mean=float(total.sum() / n.sum()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def impact_stats(record):
    output = {}
    for name, mask in [('side', record['original']), ('negative', ~record['original'])]:
        use = mask & record['valid']
        null = record['null']
        row = dict(
            n=int(use.sum()),
            lanes=int(use.any(0).sum()),
            recon_rate=float((null[use][:, :, 0] != 0.0).float().mean()),
            model_rate=float((record['model'][use][:, 0] != 0.0).float().mean()),
            grad_coverage=float((record['norm'][use] > 1.0e-6).float().mean()),
        )
        for key in ('null', 'small', 'ascent', 'random'):
            diff = record[key][:, :, 0] - record[key][:, :, 1]
            g = record['projection'] if key == 'random' else record['norm']
            hit = use & (g.abs() > 1.0e-6)
            stats = {}
            for j, label in enumerate(('hard', 'proxy', 'negative_xy_newtons')):
                y = diff[:, :, j]
                stats[label] = dict(
                    improve=int((use & (y > 1.0e-6)).sum()),
                    worsen=int((use & (y < -1.0e-6)).sum()),
                    delta=grouped_interval(y, use),
                    abs_delta=float(y[use].abs().mean()),
                    agreement=grouped_interval((y * g) > 0.0, hit & (y.abs() > 1.0e-6)),
                )
            row[key] = stats
        if 'true_terms' in record:
            for j, term in enumerate(TERMS):
                channel = 3 + j
                direct = record[term][:, :, 0, channel] - record[term][:, :, 1, channel]
                noise = null[:, :, 0, channel] - null[:, :, 1, channel]
                rand = record['random'][:, :, 0, channel] - record['random'][:, :, 1, channel]
                mag = record['term_norm'][:, :, j]
                proj = record['term_projection'][:, :, j]
                available = use & (mag > 1.0e-6)
                signal = direct.abs() > torch.maximum(noise.abs(), noise.new_tensor(1.0e-6))
                row[term] = dict(
                    replay_mae=float((null[:, :, 0, channel] - record['true_terms'][:, :, j])[use].abs().mean()),
                    null_mae=float(noise[use].abs().mean()),
                    active=int(available.sum()),
                    mean_abs=float(direct[use].abs().mean()),
                    delta=grouped_interval(direct, use),
                    active_delta=grouped_interval(direct, available),
                    agreement=grouped_interval(direct > 0.0, available & (direct.abs() > 1.0e-6)),
                    above_noise=grouped_interval(direct > 0.0, available & signal),
                    random=grouped_interval(
                        rand * proj > 0.0, use & (proj.abs() > 1.0e-6) & (rand.abs() > 1.0e-6)
                    ),
                )
        output[name] = row
    return output


def transferred(base, folder):
    output = json.loads((folder / 'transfer.json').read_text())
    for name in ('full', 'short', 'detach', 'adam'):
        plus, minus = (read(folder / f'{name}_{sign}.pt') for sign in ('p', 'm'))
        row = compare(base, plus, minus)
        for h in (n for n in (128, 224) if n <= len(plus["reward"])):
            r = discounted(plus, 0, h)
            row['returns'][str(h)] = interval((r - discounted(minus, 0, h)) / (2 * plus['scale']))
            row['difference_from_base'][str(h)] = interval(r - discounted(base, 0, h))
        output[name] = row
    return output


def read(path):
    return torch.load(path, weights_only=True, map_location='cpu')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--pair', nargs=2, type=Path, action='append', default=[])
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    base = read(args.base)
    if 'original' in base:
        args.report.write_text(json.dumps(impact_stats(base), indent=2, allow_nan=False) + '\n')
        sys.exit()
    if (args.base.parent / 'transfer.json').exists():
        args.report.write_text(json.dumps(transferred(base, args.base.parent), indent=2, allow_nan=False) + '\n')
        sys.exit()
    if not args.pair:
        args.pair = [
            (f, f.with_name(f.name.replace('_p.pt', '_m.pt')))
            for f in sorted(args.base.parent.glob('*_p.pt'))
            if f.with_name(f.name.replace('_p.pt', '_m.pt')).is_file()
        ]
    data = dict(
        base=str(args.base),
        first_action_error=float(base['first_action_error']),
        policy_grad_norm=float(base['policy_grad_norm']),
        calibration=calibration(base),
        pairs=[compare(base, read(a), read(b)) for a, b in args.pair],
    )
    args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
