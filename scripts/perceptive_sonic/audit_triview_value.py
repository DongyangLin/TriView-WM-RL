"""Small, read-only-checkpoint experiment. Fit real n-step targets on private critic copies."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_guard import (
    build,
    read,
    to_device,
    unflatten_state,
    ValueCritic,
    CompactInputProvider,
    configure_execution,
)
from scripts.perceptive_sonic.summarize_triview_fd import discounted, interval
from rsl_rl.world_model_teacher.reference_context import ReferenceFrames, seed_fields
from rsl_rl.world_model_teacher.compact_trainer import critic_regression


@torch.no_grad()
def features(saved, task, critic):
    data = saved['replay']['data']
    options = saved['metadata']['replay_storage']
    frames = {
        int(k): ReferenceFrames(**{name: v.cuda() for name, v in fields.items()})
        for k, fields in saved['runner_state']['reference_cache'].items()
    }
    result = []
    if not data['valid'].all() or (~data['continuation'] & ~data['episode_end']).any():
        raise ValueError("Replay has non-episode discontinuities")
    for ids in torch.arange(0, len(data['valid']), 4).split(8):

        def flat(key):
            return data[key][ids].flatten(0, 1).cuda()

        ref_id, origin, seed = flat('reference_id'), flat('reference_origin'), flat('context')
        context = seed.new_empty(len(seed), task.layout.context_dim)
        for g in ref_id[:, 0].unique().tolist():
            m = ref_id[:, 0] == g
            context[m] = frames[g].contexts(
                task.layout,
                ref_id[m, 1],
                ref_id[m, 2],
                origin[m],
                seed[m],
                0,
                options['reference_frame_skips'],
                options['foot_ids'],
            )[0]
        state, xi = unflatten_state(flat('state')), flat('physics')
        bodies = task.bodies(state, xi)
        z = task.terrain_height(state, bodies)
        features = task.critic_features(
            state,
            z,
            context,
            flat('memory'),
            xi,
            CompactInputProvider(task.layout, task.physics, xi),
            bodies=bodies,
        )
        result.append(features.view(len(ids), -1, features.shape[-1]))
    x = torch.cat(result)
    v = critic(x)
    end = data['episode_end'].cuda()
    clip = seed_fields(task.layout, data['context'])['motion_completed'][..., 0].bool().cuda()
    timeout = end & ~clip & ~data['terminated'].cuda()
    output = {}
    for n in (32, 128):
        rows = torch.arange(len(x) - n // 4, device=x.device)
        ids = rows[:, None] * 4 + torch.arange(n, device=x.device)
        done = end[ids]
        valid = (done.long().cumsum(1) - done.long()) == 0
        use = ~(timeout[ids] & valid).any(1)
        r = data['reward'].cuda()[ids]
        target = (r * valid * (0.99 ** torch.arange(n, device=x.device))[None, :, None]).sum(1)
        target += 0.99**n * ~done.any(1) * v[rows + n // 4]
        output[n] = (x[rows][use], target[use], use)
    return output


@torch.no_grad()
def evaluate(model, samples, frozen):
    out = {}
    for key, (x, y, mask) in samples.items():
        pred = model(x)
        diff = pred - y
        # Average per environment first to avoid treating overlapping windows as independent.
        groups = torch.zeros_like(mask, dtype=diff.dtype)
        groups[mask] = diff
        present = mask.any(0)
        mean = groups.sum(0)[present] / mask.sum(0)[present]
        out[key] = dict(
            count=len(y),
            prediction=float(pred.mean()),
            target=float(y.mean()),
            bias=interval(mean.cpu()),
            mae=float(diff.abs().mean()),
            rmse=float(diff.square().mean().sqrt()),
        )
    for key, x, y in frozen:
        diff = model(x) - y
        out[key] = dict(
            count=len(y),
            bias=interval(diff.cpu()),
            mae=float(diff.abs().mean()),
            rmse=float(diff.square().mean().sqrt()),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--cache', type=Path, default=ROOT / '.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT / '.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT / '.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--frozen', type=Path, nargs='*', default=[])
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    configure_execution('none', False)
    wp.init()
    source = read(args.run / 'rank_0/model_1499.pt')
    other = read(args.run / 'rank_1/model_1499.pt')
    task, _, _ = build(source, args)
    task = to_device(task, torch.device('cuda:0'))
    critic = ValueCritic(source['modules']['critic']['norm.mean'].numel()).cuda()
    critic.load_state_dict(source['modules']['critic'])
    train = features(source, task, critic)
    test = features(other, task, critic)
    frozen = []
    for file in args.frozen:
        f = read(file)
        h = f['duration']
        mask = f['alive'] & ~((torch.arange(len(f['ended']))[:, None] < h) & f['ended']).any(0)
        future = discounted(f, h, 448)[mask].cuda()
        for k in ('real_features', 'predicted_features'):
            x = f[k][mask].cuda()
            ref = f['real_value'][h, torch.arange(len(h))] if k == 'real_features' else f['predicted_value']
            torch.testing.assert_close(critic(x).detach(), ref[mask].cuda(), atol=2.0e-5, rtol=1.0e-5)
            frozen.append((file.parent.name + '_' + k, x, future))
    output = dict(original=evaluate(critic, test, frozen))
    for n in (32, 128):
        x, y, _ = train[n]
        for delta in (0.0, 2.0, 5.0):
            torch.manual_seed(11)
            current = deepcopy(critic)
            opt = torch.optim.Adam(current.parameters(), lr=2.0e-4, fused=True)
            opt.load_state_dict(deepcopy(source['optimizers']['critic']))
            for i in range(40):
                ids = torch.randint(len(y), (4096,), device=x.device)
                loss = critic_regression(current(x[ids]) - y[ids], delta).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(current.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                if i + 1 in (5, 20, 40):
                    output[f'h{n}_delta{delta:g}_step{i+1}'] = evaluate(current, test, frozen)
        args.report.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print('Saved', args.report)


if __name__ == '__main__':
    main()
