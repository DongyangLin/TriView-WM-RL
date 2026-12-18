"""Replay a frozen Newton reset. Intervene on backward paths only, with forward parity checks."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import warp as wp
from torch.utils._pytree import tree_map

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_guard import (
    build,
    to_device,
    ValueCritic,
    CompactInputProvider,
    CompactStart,
    _actor_rollout,
    configure_execution,
    unflatten_state,
    load_controller,
    ContactRSSM,
    RSSMConfig,
    valid_prefix_returns,
)
from scripts.perceptive_sonic.audit_triview_fd import probe_config, direction, prefix_mask
import rsl_rl.triview_rssm.model as dynamics


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def detach(x):
    return tree_map(lambda v: v.detach() if torch.is_tensor(v) else v, x)


def intervene(stack, model, policy, mode):
    def hook(module, fn):
        stack.callback(module.register_forward_pre_hook(fn).remove)

    if mode == 'policy':
        hook(policy, lambda m, args: detach(args))
    elif mode == 'base':
        stack.enter_context(patch.object(policy, 'detach_sonic', True))
    elif mode in ('history', 'reference', 'gyro', 'position', 'speed', 'previous', 'gravity'):
        original = policy.base.action_and_reference_latent

        def frozen_input(history, ref):
            if mode == 'reference':
                return original(history, ref.detach())
            if mode == 'history':
                return original(history.detach(), ref)
            fields = list(history.split((3, 29, 29, 29, 3), -1))
            i = ('gyro', 'position', 'speed', 'previous', 'gravity').index(mode)
            fields[i] = fields[i].detach()
            return original(torch.cat(fields, -1), ref)

        stack.enter_context(patch.object(policy.base, 'action_and_reference_latent', frozen_input))
    elif mode == 'load':
        hook(model.solver, lambda m, a: (*a[:4], detach(a[4]), a[5]))
    elif mode in ('geometry', 'gap', 'velocity'):

        def freeze(m, a):
            c = a[5].contacts
            fields = ('gap', 'velocity', 'point', 'normal') if mode == 'geometry' else (mode,)
            c = c._replace(**{k: getattr(c, k).detach() for k in fields})
            return *a[:5], a[5]._replace(contacts=c), a[6]

        hook(model, freeze)
    elif mode in ('gate', 'head', 'terrain'):
        original = dynamics.direct_loads

        def decode(c, y, p, *args, **kw):
            load = original(
                detach(c) if mode == 'gate' else c, y, p.detach() if mode == 'head' else p, *args, **kw
            )
            return detach(load) if mode == 'terrain' else load

        stack.enter_context(patch.object(dynamics, 'direct_loads', decode))
    elif mode == 'residual':
        hook(model.solver, lambda m, a: (*a[:-1], a[-1].detach()))
    elif mode == 'hidden':
        hook(model, lambda m, a: (a[0].detach(), *a[1:]))
    elif mode != 'original':
        raise ValueError(mode)


def main(args):
    configure_execution('none', False)
    wp.init()
    data = read(args.inputs)
    base = read(args.baseline)
    for k in ('checkpoint', 'scene_from', 'reset_seed'):
        if data[k] != base[k]:
            raise ValueError(f'Mismatched {k}')
    lane = int(base['gradients'][-1].norm(dim=-1).argmax())
    for k, v in data['start'].items():
        torch.testing.assert_close(v, base['start'][k], atol=0, rtol=0)
    saved = read(data['checkpoint'])
    args.batch = len(data['start']['action'])
    task, initial, _ = build(saved, args)
    task = to_device(task, torch.device('cuda:0'))
    meta = saved['metadata']
    model = ContactRSSM(RSSMConfig(**meta['dynamics_config']), initial.solver)
    model.load_state_dict(saved['modules']['world_model'])
    model.config = replace(model.config, shank_support=True, unified_contact=True)
    model.requires_grad_(False).eval().cuda()
    policy = load_controller(saved, args.sonic_base).policy.cuda()
    policy.detach_sonic = False
    policy.actor.requires_grad_(True)
    critic = ValueCritic(saved['modules']['critic']['norm.mean'].numel()).cuda()
    critic.load_state_dict(saved['modules']['critic'])
    critic.requires_grad_(False).eval()
    cfg = NS(**({'preimpact_coef': 0.0, 'value_state_rms': 0.0, 'adaptive_value': False} | meta['config']))
    s, prefix, refs, contact = tree_map(
        lambda v: v.cuda(), (data['start'], data['prefix'], data['refs'], data['contact'])
    )
    xi = s['physics']
    state = unflatten_state(s['state'])
    provider = CompactInputProvider(
        task.layout, task.physics, xi, noise=None, body_names=task.analytic.kinematics.body_names
    )
    z = task.terrain_height(state, task.bodies(state, xi))
    start = CompactStart(state, z, s['memory'], prefix[0][..., :93], xi, None, contact, prefix)
    kernels = NS(dynamics=model, reward=task.step, critic_features=task.critic_features, imagined_step=None)
    print('Peak lane', lane)

    def rollout(delta, h):
        return _actor_rollout(
            model,
            task,
            policy,
            critic,
            provider,
            start,
            refs[: h + 1],
            probe_config(cfg),
            kernels,
            cfg.upper_waist_coef,
            cfg.flat_identity_coef,
            delta,
        )

    forwards = []

    def test(mode, h=32, *, reward_only=False):
        delta = torch.zeros_like(s['action'], requires_grad=True)
        controls = []

        def capture(m, a):
            controls.append(a[3])

        with ExitStack() as stack:
            intervene(stack, model, policy, mode)
            stack.callback(model.register_forward_pre_hook(capture).remove)
            if reward_only:
                # Zero the tail, including its contribution through soft survival.
                stack.callback(critic.register_forward_hook(lambda m, a, v: torch.zeros_like(v)).remove)
            out = rollout(delta, h)
        torch.testing.assert_close(controls[0], s['action'], atol=2e-5, rtol=1e-5)
        if h == 32:
            if not forwards:
                forwards.append(out[9].cpu())
                diff = (forwards[0] - base['wm_reward']).abs()
                torch.testing.assert_close(forwards[0], base['wm_reward'], atol=1e-5, rtol=1e-5)
                print(
                    'reward vs archive',
                    diff[:, lane].max().item(),
                    diff.max(dim=1).values[:6].tolist(),
                    diff.mean().item(),
                )
            torch.testing.assert_close(out[9].cpu(), forwards[0], atol=0, rtol=0)
        g, *control = torch.autograd.grad(-out[0] * out[6], (delta, *controls))
        n = g.norm(dim=-1)
        print(mode, h, n.quantile(n.new_tensor([0.5, 0.99, 1.0])).tolist(), n[lane].item())
        return dict(gradient=g.cpu(), control=torch.stack(control).norm(dim=-1).cpu())

    @torch.no_grad()
    def matched():
        # Hold the baseline horizon fixed between signs. Exclude invalid
        # destinations so contact cuts cannot create a mismatched tail.
        d = 0.04 * direction('random', base).cuda()
        p, m = rollout(d, 32), rollout(-d, 32)
        weights = (0.99 ** torch.arange(32, device=d.device))[:, None]
        slope = ((p[9] - m[9]) * weights).cumsum(0) / 0.08
        valid = (p[11] & m[11]).cumprod(0).bool()
        return dict(slope=slope.cpu(), valid=valid.cpu())

    @torch.no_grad()
    def finite(epsilon, axis):
        d = direction(axis, base).cuda()

        def value(x):
            o = rollout(x, 32)
            v = critic(o[8].flatten(0, 1)).view_as(o[9])
            vals = torch.cat([critic(o[7])[None], v])

            def returns(values):
                return valid_prefix_returns(o[9], o[10], values, o[11], o[14], 0.99, 1.0)[0]

            length = prefix_mask(o[11], o[14]).sum(0)
            return torch.stack([returns(vals), returns(torch.zeros_like(vals))]), length

        p, a = value(epsilon * d)
        m, b = value(-epsilon * d)
        slopes = (p - m) / (2 * epsilon)
        print(axis, epsilon, slopes[:, lane].tolist(), int(a[lane]), int(b[lane]), int((a != b).sum()))
        return dict(slopes=slopes.cpu(), plus=a.cpu(), minus=b.cpu())

    result = {}
    for mode in args.modes:
        if mode == 'matched':
            result[mode] = matched()
        elif mode == 'reward':
            result[mode] = {
                branch: {h: test(branch, h, reward_only=True) for h in (1, 2, 4, 8, 16, 32)}
                for branch in ('original', 'base')
            }
        elif mode == 'sweep':
            result[mode] = {h: test('original', h) for h in [1, 4, 8, 12, 16, 20, 24, 28, 30, 31, 32]}
        elif mode in ('actor', 'random'):
            result[mode] = {eps: finite(eps, mode) for eps in (0.04, 0.01, 0.001, 0.0001)}
        else:
            result[mode] = test(mode)
        if mode == 'original':
            torch.testing.assert_close(result[mode]['gradient'], base['gradients'][-1], atol=2e-4, rtol=1e-4)
            print('max delta gradient', (result[mode]['gradient'] - base['gradients'][-1]).abs().max().item())
        torch.save(result, args.output)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('inputs', type=Path)
    p.add_argument('baseline', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument(
        '--modes',
        nargs='+',
        default='original base history reference policy load geometry residual hidden actor random sweep'.split(),
    )
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=ROOT / '.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT / '.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT / '.cache/world_model_training/sonic_release_g1.pt')
    main(p.parse_args())
