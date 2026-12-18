"""Frozen checkpoint stress test for TriView imagination. No checkpoint writes."""

import argparse
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_collapse import (
    build,
    contexts,
    to_device,
    ValueCritic,
    CompactInputProvider,
    CompactStart,
    ImaginedUpdateConfig,
    _actor_rollout,
    configure_execution,
    unflatten_state,
    load_controller,
    dataset,
    TeacherObservationNoise,
    teacher_f_training_contract,
    ContactRSSM,
    RSSMConfig,
    valid_prefix_returns,
)


def summary(v):
    return dict(
        zip(
            ('min', 'p50', 'p99', 'p9999', 'max'),
            v.float().cpu().quantile(torch.tensor([0.0, 0.5, 0.99, 0.9999, 1.0])).tolist(),
        )
    )


@torch.no_grad()
def measure_real(task, paths):
    rows = []
    for file in paths:
        d = read(file)['replay']['data']
        for idx in torch.arange(len(d['valid'])).split(16):
            mask = d['valid'][idx]
            state = unflatten_state(d['next_state'][idx][mask].cuda())
            bodies = task.bodies(state, d['physics'][idx][mask].cuda())
            parts = d['reward_components'][idx][mask].cuda()
            rows.append(
                torch.stack(
                    (
                        state.joint_velocity.abs().amax(-1),
                        bodies.angular_velocity.norm(dim=-1).amax(-1),
                        parts.sum(-1).abs(),
                        parts.abs().amax(-1),
                        parts[:, task.analytic_names.index('anti_shake_ang_vel')].abs(),
                    )
                )
            )
    data = torch.cat(rows, 1).cpu()
    return dict(
        samples=data.size(1),
        **{k: summary(v) for k, v in zip(('joint', 'body', 'reward', 'component', 'shake'), data)},
    )


def read(file):
    return torch.load(file, weights_only=True, mmap=True, map_location='cpu')


@torch.no_grad()
def stress(args, saved, task, initial):
    from rsl_rl.world_model_teacher.compact_trainer import critic_regression
    from rsl_rl.world_model_teacher.state import PhysicalState

    cfg = saved['metadata']['config']
    model = ContactRSSM(RSSMConfig(**saved['metadata']['dynamics_config']), initial.solver)
    model.load_state_dict(saved['modules']['world_model'])
    if args.shank_support:
        from dataclasses import replace

        model.config = replace(model.config, shank_support=True)
    model = model.eval().cuda()
    policy = load_controller(saved, args.sonic_base).policy.cuda()
    replay = dataset(saved, 'cpu')
    noise = teacher_f_training_contract()['noise']
    noise = TeacherObservationNoise(noise['PolicyCfg'], noise['MotionRefG1Cfg']['motion_anchor_ori_b_mf_nonflat'])
    critic = ValueCritic(saved['modules']['critic']['norm.mean'].numel()).cuda()
    critic.load_state_dict(saved['modules']['critic'])

    def sample(seed):
        torch.manual_seed(seed)
        w, hist, _ = replay.sample_imagination(args.batch, 32)
        refs = contexts(saved, task, w, 32).cuda()
        state = unflatten_state(w['state'][:, 0].cuda())
        return (
            *state,
            w['physics'][:, 0].cuda(),
            w['memory'][:, 0].cuda(),
            w['initial_contact'].cuda(),
            *(hist[k].cuda() for k in ('sensor', 'action', 'episode_step')),
            refs,
        )

    static = sample(args.seed)

    def inputs():
        state = PhysicalState(*static[:6])
        xi, memory, contact = static[6:9]
        prefix, refs = static[9:12], static[12]
        provider = CompactInputProvider(task.layout, task.physics, xi, noise=noise)
        z = task.terrain_height(state, task.bodies(state, xi))
        start = CompactStart(state, z, memory, prefix[0][..., :93], xi, None, contact, prefix)
        return provider, start, refs

    def forward(guard=False):
        provider, start, refs = inputs()
        result = _actor_rollout(
            model,
            task,
            policy,
            critic,
            provider,
            start,
            refs,
            ImaginedUpdateConfig(imagination_guard=guard),
            None,
            0.0,
            0.0,
            start.geometry.new_zeros(args.batch, 29),
        )
        x = torch.cat([result[7][None], result[8]])
        return x, critic(x), *result[9:13], *result[15:19]

    if args.optimizer_check:
        from copy import deepcopy
        from rsl_rl.triview_rssm.actor_graph import ActorGraph
        from rsl_rl.world_model_teacher.compact_trainer import compact_actor_critic_update

        output = {}
        holdout = sample(args.seed + 7000)
        held = PhysicalState(*holdout[:6])
        xi = holdout[6]
        features = task.critic_features(
            held,
            task.terrain_height(held, task.bodies(held, xi)),
            holdout[-1][0],
            holdout[7],
            xi,
            CompactInputProvider(task.layout, task.physics, xi),
        )
        reference = critic(features)
        for guard, delta, graph_mode in (
            (False, 0.0, False),
            (False, 2.0, False),
            (True, 0.0, False),
            (True, 2.0, False),
            (True, 2.0, True),
        ):
            policy.load_state_dict(saved['modules']['policy'])
            policy.actor.requires_grad_(True)
            critic.load_state_dict(saved['modules']['critic'])
            actor_opt = torch.optim.Adam(policy.actor.parameters(), lr=cfg['lr'], fused=True)
            value_opt = torch.optim.Adam(critic.parameters(), lr=cfg['lr'], fused=True)
            actor_opt.load_state_dict(deepcopy(saved['optimizers']['actor']))
            value_opt.load_state_dict(deepcopy(saved['optimizers']['critic']))
            torch.manual_seed(args.seed)
            with torch.enable_grad():
                result = compact_actor_critic_update(
                    model,
                    task,
                    policy,
                    critic,
                    *inputs(),
                    actor_opt,
                    value_opt,
                    config=ImaginedUpdateConfig(
                        imagination_guard=guard,
                        critic_huber_delta=delta,
                        real_residual_coef=cfg['real_residual_coef'],
                    ),
                    actor_graph=ActorGraph() if graph_mode else None,
                    upper_waist_coef=cfg['upper_waist_coef'],
                    flat_identity_coef=cfg['flat_identity_coef'],
                )
            change = critic(features) - reference
            key = f'guard{int(guard)}_huber{int(delta)}_graph{int(graph_mode)}'
            metrics = {k: v.tolist() if torch.is_tensor(v) else v for k, v in result.items()}
            metrics.update(
                holdout_value_shift=float(change.mean()), holdout_value_rms=float(change.square().mean().sqrt())
            )
            output[key] = metrics
            print(key, result['critic_loss'].item(), metrics['holdout_value_rms'], flush=True)
        return output

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    if args.export_alarms:
        actions = []
        hook = model.register_forward_pre_hook(lambda _, inputs: actions.append(inputs[3].clone()))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x, values, reward, terminal, valid, timeout, parts, cut, switch, health = forward()

    if args.export_alarms:
        from rsl_rl.world_model_teacher.state import flatten_state

        hook.remove()
        if len(actions) != 32:
            raise RuntimeError('Expected one action per step')
        events = []
        for seed in range(args.seed, args.seed + args.batches):
            for dst, src in zip(static, sample(seed), strict=True):
                dst.copy_(src)
            graph.replay()
            alarm = health[..., 4:6].bool().any(-1)
            first = valid & alarm & (alarm.long().cumsum(0) == 1)
            if not first.any():
                continue
            t, e = first.nonzero(as_tuple=True)
            torch.manual_seed(seed)
            _, _, envs = replay.sample_imagination(args.batch, 32)
            raw = flatten_state(PhysicalState(*static[:6]))
            events.append(
                dict(
                    seed=torch.full_like(e, seed),
                    env=envs[e.cpu()].cuda(),
                    lane=e,
                    first=t + 1,
                    start=raw[e],
                    physics=static[6][e],
                    actions=torch.stack(actions, 1)[e],
                    health=health[:, e].transpose(0, 1),
                    reward=reward[:, e].T,
                    valid=valid[:, e].T,
                )
            )
        if not events:
            raise ValueError('No alarms to replay')
        bank = {key: torch.cat([d[key] for d in events]).cpu() for key in events[0]}
        torch.save(dict(checkpoint=str(args.checkpoint), bank=bank), args.export_alarms)
        return dict(n=len(bank['env']), min_reward=float(bank['reward'].amin()), path=str(args.export_alarms))

    def evaluate(mask):
        target = valid_prefix_returns(reward, terminal, values, mask, timeout | switch, 0.99, 0.95)
        error = torch.where(mask, target - values[:-1], 0.0)
        mse = error.square().sum() / mask.sum()
        loss = critic_regression(error, 2.0).sum() / mask.sum()
        return (
            target,
            error,
            torch.stack(
                (
                    mse,
                    loss,
                    error.abs().max(),
                    (error.abs() > 2.0).sum() / mask.sum(),
                    (error.abs() > 2.0).logical_and(mask).sum().float(),
                )
            ),
        )

    rows, examples, worst = [], [], -1
    for k in range(args.batches):
        seed = args.seed + k
        for dst, src in zip(static, sample(seed), strict=True):
            dst.copy_(src)
        graph.replay()
        alarm = health[..., 4:6].bool().any(-1)
        keep = valid & ~alarm.cummax(0).values
        raw, error, base = evaluate(valid)
        target, clean, guarded = evaluate(keep)
        alarms = valid & alarm & (alarm.long().cumsum(0) == 1)
        row = torch.cat(
            (base, guarded, torch.stack([valid.sum(), keep.sum(), alarms.sum()]), health[..., :4].amax((0, 1)))
        ).tolist()
        rows.append(row)
        if k % 25 == 0 or row[0] > 10:
            print(seed, row, flush=True)
        if row[2] > worst:
            worst = row[2]
            worst_seed = seed
        for t, e in alarms.nonzero().tolist():
            j = int(reward[:, e].argmin())
            examples.append(
                dict(
                    seed=seed,
                    lane=e,
                    first=t + 1,
                    low_step=j + 1,
                    min_reward=float(reward[j, e]),
                    min_term=task.analytic_names[int(parts[j, e].argmin())],
                    peak=float(error[:, e].abs().max()),
                    guarded_peak=float(clean[:, e].abs().max()),
                    switch_before=bool(switch[:t, e].any()),
                    touchdown_before=bool(cut[:t, e].any()),
                    trace=torch.cat(
                        (health[:, e, :6], reward[:, e, None], error[:, e, None], clean[:, e, None]), -1
                    ).tolist(),
                )
            )
    for dst, src in zip(static, sample(worst_seed), strict=True):
        dst.copy_(src)
    graph.replay()
    keep = valid & ~health[..., 4:6].bool().any(-1).cummax(0).values
    raw, _, _ = evaluate(valid)
    target, _, _ = evaluate(keep)
    torch.manual_seed(worst_seed)
    _, _, comp, _, comp_valid, *_ = forward(True)
    torch.testing.assert_close(keep, comp_valid)
    torch.testing.assert_close(comp, torch.where(keep, reward, 0.0))
    gradients = {}
    for name, mask, labels in [('original', valid, raw), ('guarded', keep, target)]:
        for delta in (0.0, 2.0):
            with torch.enable_grad():
                diff = critic(x[:-1][mask]) - labels[mask]
                loss = critic_regression(diff, delta).mean()
                grads = torch.autograd.grad(loss, tuple(critic.parameters()))
                gradients[name + str(delta)] = float(torch.cat([g.flatten() for g in grads]).norm())
    fields = ['mse', 'huber', 'peak', 'tail_fraction', 'tail_count']
    names = (
        fields
        + ['clean_' + key for key in fields]
        + ['valid', 'kept', 'alarms', 'joint', 'body', 'reward', 'term']
    )
    data = torch.tensor(rows)
    return dict(
        checkpoint=str(args.checkpoint),
        shank_support=args.shank_support,
        seed=args.seed,
        batches=args.batches,
        batch=args.batch,
        totals=dict(zip(names[10:13], data[:, 10:13].sum(0).tolist())),
        metrics={key: summary(col) for key, col in zip(names, data.T)},
        worst_seed=worst_seed,
        gradients=gradients,
        examples=examples,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--cache', type=Path, default=ROOT / '.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT / '.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT / '.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--batches', type=int, default=256)
    p.add_argument('--seed', type=int, default=1700)
    p.add_argument('--shank-support', action='store_true')
    p.add_argument('--export-alarms', type=Path)
    p.add_argument('--optimizer-check', action='store_true')
    p.add_argument('--real', type=Path, nargs='+')
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    if min(args.batch, args.batches) <= 0:
        p.error("Positive batch count and size required")
    configure_execution('none', False)
    wp.init()
    saved = read(args.checkpoint)
    task, initial, _ = build(saved, args)
    task = to_device(task, torch.device('cuda:0'))
    if args.real:
        result = measure_real(task, args.real)
    else:
        result = stress(args, saved, task, initial)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print("Saved", args.report, flush=True)


if __name__ == '__main__':
    main()
