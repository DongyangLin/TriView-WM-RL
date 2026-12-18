"""Frozen Newton paired directional derivatives and value calibration.

Use the native train.py --triview-rssm --collect-contact-labels ... --fd-probe
entry point. Reset all lanes and verify the complete pre-intervention inputs on every probe.
"""

from dataclasses import replace
from types import SimpleNamespace

import torch
from rsl_rl.world_model_teacher.compact_trainer import CompactStart, _actor_rollout
from rsl_rl.world_model_teacher.state import unflatten_state
from rsl_rl.world_model_teacher.trainer import ImaginedUpdateConfig

TERMS = ('foot_slip', 'foot_swept_clearance_gaussian', 'foot_stumble', 'foot_stance_support')
START = 0  # Intervene at RSI, before any uncontrolled divergence in Newton.
H = 32
GAMMA = 0.99


def probe_config(cfg):
    return ImaginedUpdateConfig(
        imagination_guard=True,
        real_residual_coef=cfg.real_residual_coef,
        adaptive_value=cfg.adaptive_value,
        value_state_rms=cfg.value_state_rms,
        preimpact_coef=cfg.preimpact_coef,
    )


def prefix_mask(valid, stop):
    return valid & torch.cat([torch.ones_like(valid[:1]), (~stop[:-1]).cumprod(0).bool()])


@torch.no_grad()
def real_values(runner, data, steps):
    """Same mesh rays and features as value training, evaluated on real states."""
    values, features_all = [], []
    for t in range(START, steps, 8):
        part = {
            k: data[k][t : min(t + 8, steps)].flatten(0, 1)
            for k in ('state', 'physics', 'memory', 'context', 'reference_id', 'reference_origin')
        }
        xi = part['physics']
        state = unflatten_state(part['state'])
        bodies = runner.task.bodies(state, xi)
        z = runner.task.terrain_height(state, bodies)
        context = runner.replay.context_resolver(part['reference_id'], part['reference_origin'], part['context'])
        features = runner.task.critic_features(
            state, z, context, part['memory'], xi, runner._provider(physics=xi), bodies=bodies
        )
        values.append(runner.critic(features).view(-1, runner.env.num_envs))
        if t <= START + H:
            features_all.append(features.reshape(-1, runner.env.num_envs, features.shape[-1]))
    return torch.cat(values), torch.cat(features_all)


def audit_actor(runner, data, indices, *, capture=None):
    """Use production cuts/adjoints. Differentiate each reward up to min(8, Actor cut)."""
    task = runner.task
    lanes = torch.arange(runner.env.num_envs, device=runner.device)
    history = runner.replay.history(torch.full_like(lanes, START), lanes)
    prefix = tuple(history[k] for k in ('sensor', 'action', 'episode_step'))
    xi = data['physics'][START]
    state = unflatten_state(data['state'][START])
    contact = torch.zeros_like(data['auxiliary_target'][0, :, -2:])
    if START:
        contact = torch.where(
            data['episode_step'][START, :, None] > 0, data['auxiliary_target'][START - 1, :, -2:], contact
        )
    start = CompactStart(
        state, runner._height(state, xi), data['memory'][START], prefix[0][..., :93], xi, None, contact, prefix
    )
    refs = runner.adapter.reference_cache.contexts(
        task.layout,
        data['reference_id'][START],
        data['reference_origin'][START],
        data['context'][START],
        H,
        runner.adapter.foot_ref_ids,
    )
    if capture is not None:
        # The reset motion bank can differ from both checkpoint generations.
        capture.update(prefix=prefix, refs=refs, contact=contact)
    components = []

    def record(*args, **kw):
        out = task.step(*args, **kw)
        components.append(out.analytic_components[:, indices])
        return out

    kernels = SimpleNamespace(
        dynamics=runner.model, reward=record, critic_features=task.critic_features, imagined_step=None
    )
    provider = runner._provider(physics=xi)
    delta = torch.zeros_like(data['action'][START], requires_grad=True)
    cfg = runner.config
    params = tuple(runner.policy.actor.parameters())
    runner.policy.actor.requires_grad_(True)

    def rollout():
        return _actor_rollout(
            runner.model,
            task,
            runner.policy,
            runner.critic,
            provider,
            start,
            refs,
            probe_config(cfg),
            kernels,
            cfg.upper_waist_coef,
            cfg.flat_identity_coef,
            delta,
        )

    decisions = []
    hook = runner.policy.register_forward_hook(lambda mod, args, out: decisions.append(out.action.detach()))
    try:
        out = rollout()
    finally:
        hook.remove()
    torch.testing.assert_close(decisions[0], data['action'][START], atol=2.0e-5, rtol=1.0e-5)
    valid, stop = out[11], out[14]
    active = prefix_mask(valid, stop)
    discount = GAMMA ** torch.arange(H, device=xi.device)
    weighted = (active[:8] * discount[:8, None])[..., None]
    terms = (weighted * torch.stack(components[:8])).sum((0, 1))
    derivatives = [torch.autograd.grad(x, delta, retain_graph=True)[0] for x in terms]
    # The real-start regularizer has no dependence on the action intervention.
    derivatives.append(-torch.autograd.grad(out[0], delta, retain_graph=True)[0] * out[6])
    gradients = torch.stack(derivatives)
    objective = (
        out[0] + cfg.upper_waist_coef * out[1] + cfg.flat_identity_coef * out[2] + cfg.chunk_consistency * out[3]
    )
    descent = torch.autograd.grad(objective, params)
    norm = torch.stack([g.square().sum() for g in descent]).sum().sqrt()
    direction = {k: -g / norm for (k, _), g in zip(runner.policy.actor.named_parameters(), descent, strict=True)}
    duration = active.long().sum(0)
    lane = (duration.clamp_min(1) - 1, lanes)
    value = runner.critic(out[8][lane]).detach()
    alive = (duration > 0) & (out[10][lane] < 0.5)
    # Separate gradient contributions from the final value and the WM prefix.
    components.clear()
    hook = runner.critic.register_forward_hook(lambda mod, inputs, y: y.detach())
    try:
        wm = rollout()
        wm_grad = -torch.autograd.grad(wm[0], delta)[0] * wm[6]
    finally:
        hook.remove()
    return dict(
        gradients=gradients,
        wm_grad=wm_grad,
        duration=duration,
        value_gain=out[18][..., 10][lane] if cfg.adaptive_value else None,
        contact_uncertainty=out[18][..., 8][lane] if cfg.adaptive_value else None,
        predicted_features=out[8][lane],
        alive=alive,
        predicted_value=value,
        wm_reward=out[9],
        switch=out[17][lane],
        touchdown=out[16][lane],
        policy_direction=direction,
        policy_grad_norm=norm,
        policy_loss=objective.detach(),
        first_action_error=(decisions[0] - data['action'][START]).abs().amax(),
    )


def direction(probe, source):
    if probe == 'null':
        return torch.zeros_like(source['wm_grad'])
    if probe == 'random':
        g = torch.Generator().manual_seed(3481)
        x = torch.randn(source['gradients'].shape[1:], generator=g)
    elif probe == 'wm':
        x = source['wm_grad']
    else:
        i = ('slip', 'clearance', 'stumble', 'support', 'actor').index(probe)
        x = source['gradients'][i]
    return torch.nn.functional.normalize(x, dim=-1, eps=1.0e-8)


def warm_directions(runner, args, refinement=False, full_only=False):
    """Evaluate transfer to fresh Newton starts from two replay batches (one per rank)."""
    from copy import deepcopy
    from scripts.perceptive_sonic.audit_triview_guard import read, dataset, contexts, CompactInputProvider
    from rsl_rl.world_model_teacher.observation_noise import TeacherObservationNoise

    cfg = runner.config
    saved = read(args.collect_contact_labels)
    policy = runner.policy
    policy.actor.requires_grad_(True)
    p = dict(policy.actor.named_parameters())
    initial = {k: v.detach().clone() for k, v in p.items()}
    params = runner.training_contract['noise']
    noise = TeacherObservationNoise(
        params['PolicyCfg'], params['MotionRefG1Cfg']['motion_anchor_ori_b_mf_nonflat']
    )
    gradients = {}
    counts = {}
    for rank in (0, 1):
        ck = read(args.collect_contact_labels.parents[1] / f'rank_{rank}' / args.collect_contact_labels.name)
        replay = dataset(ck, 'cpu')
        seed = 9000 + args.fd_reset_seed * 2 + rank
        torch.manual_seed(seed)
        w, hist, _ = replay.sample_imagination(1024, H)
        refs = contexts(ck, runner.task, w, H).to(runner.device)
        state = unflatten_state(w['state'][:, 0].to(runner.device))
        xi, mem = (w[k][:, 0].to(runner.device) for k in ('physics', 'memory'))
        prefix = tuple(hist[k].to(runner.device) for k in ('sensor', 'action', 'episode_step'))
        start = CompactStart(
            state,
            runner._height(state, xi),
            mem,
            prefix[0][..., :93],
            xi,
            None,
            w['initial_contact'].to(runner.device),
            prefix,
        )
        provider = CompactInputProvider(runner.layout, runner.task.physics, xi, noise=noise)
        variants = (
            (('full', 32), ('adaptive', 32), ('both', 32))
            if refinement
            else (('full', 32), ('short', 8), ('detach', 32))
        )
        if full_only:
            variants = variants[:1]
        for name, h in variants:
            update = probe_config(cfg)
            if refinement:
                update = replace(
                    update,
                    adaptive_value=name != 'full',
                    value_state_rms=0.0 if name == 'full' else args.value_state_rms,
                    preimpact_coef=args.preimpact_coef if name == 'both' else 0.0,
                )
            torch.manual_seed(seed)
            hook = runner.critic.register_forward_hook(lambda m, x, y: y.detach()) if name == 'detach' else None
            try:
                out = _actor_rollout(
                    runner.model,
                    runner.task,
                    policy,
                    runner.critic,
                    provider,
                    start,
                    refs[: h + 1],
                    update,
                    None,
                    cfg.upper_waist_coef,
                    cfg.flat_identity_coef,
                    xi.new_zeros(len(xi), 29),
                )
            finally:
                if hook:
                    hook.remove()
            aux = cfg.upper_waist_coef * out[1] + cfg.flat_identity_coef * out[2] + cfg.chunk_consistency * out[3]
            objective = out[0] + aux
            grads = torch.autograd.grad(objective, tuple(p.values()))
            vector = torch.cat([g.flatten() for g in grads])
            gradients[name] = gradients.get(name, 0.0) + 0.5 * vector
            counts[f'{rank}_{name}'] = [int(out[6]), int(out[5])]
            del out, objective, aux
        del replay
    opt = torch.optim.Adam(p.values(), lr=cfg.lr, fused=True)
    opt.load_state_dict(deepcopy(saved['optimizers']['actor']))

    def unpack(v):
        return {
            k: a.view_as(x) for (k, x), a in zip(p.items(), v.split([v.numel() for v in p.values()]), strict=True)
        }

    for k, g in unpack(gradients['full']).items():
        p[k].grad = g.clone()
    torch.nn.utils.clip_grad_norm_(p.values(), 1.0, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_value_(p.values(), 0.1)
    opt.step()
    step = torch.cat([(x.detach() - initial[k]).flatten() for k, x in p.items()])
    # Equal rank weights above. For the Adam comparison the saved momentum is
    # carried over, with no additional world model step or action collection.
    vectors = {k: -v / v.norm() for k, v in gradients.items()}
    vectors['adam'] = step
    diagnostics = dict(
        counts=counts,
        norm={k: float(v.norm()) for k, v in gradients.items()},
        adam_norm=float(step.norm()),
        cosine_to_full={
            k: float(torch.nn.functional.cosine_similarity(v, vectors['full'], dim=0)) for k, v in vectors.items()
        },
    )
    if refinement:
        vectors.pop("adam")
        for name in ("adaptive", "both"):
            diagnostics["cosine_to_" + name] = {
                k: float(torch.nn.functional.cosine_similarity(v, vectors[name], dim=0))
                for k, v in vectors.items()
            }
    return {k: unpack(v) for k, v in vectors.items()}, diagnostics


def transfer(runner, args):
    from copy import copy
    import json

    args = copy(args)
    refinement = args.fd_probe == 'refinement'
    if refinement and not args.preimpact_coef:
        raise ValueError("Provide the preimpact coefficient to probe")
    args.fd_probe, args.fd_scale, args.fd_baseline = 'base', 0.0, None
    file = runner.run_dir / 'fd.pt'
    single(runner, args, file)
    vectors, report = warm_directions(runner, args, refinement)
    (runner.run_dir / 'transfer.json').write_text(json.dumps(report, indent=2) + '\n')
    args.fd_baseline = file
    args.fd_probe = 'policy'
    for name, vec in vectors.items():
        for sign in ('p', 'm'):
            args.fd_scale = (1.0 if name == 'adam' else 0.03) * (1.0 if sign == 'p' else -1.0)
            single(runner, args, runner.run_dir / f'{name}_{sign}.pt', weights=vec)


def ablation_cohorts(runner, args):
    """Four fixed cohorts, one simulator startup. Re-load weights and physics before every cohort."""
    from copy import copy
    from scripts.perceptive_sonic.audit_triview_sources import collect

    if runner.replay.config.steps != 512:
        raise ValueError("Ablation needs 512 available steps")
    for name, seed in (("noise", None), ("repeat", 303)):
        runner.replay.size = runner.replay.ptr = 0
        trial = collect(
            runner,
            args.collect_contact_labels,
            args.sonic_base,
            args.seed,
            args.contact_scene_from,
            seed,
            compact_steps=400,
        )
        torch.save(trial, runner.run_dir / (name + ".pt"))
        del trial
    base = copy(args)
    base.fd_probe = "base"
    for name, seed in (("fd", 101), ("fd_202", 202)):
        base.fd_reset_seed = seed
        single(runner, base, runner.run_dir / (name + ".pt"))


def contact_probe(runner, args):
    """Compare support variants on paired Newton resets and held-out Adam transfers."""
    import json
    from copy import copy

    compare_gradients = args.fd_probe == 'gradient'
    variants = ('unified', 'frozen_base') if compare_gradients else ('shank', 'unified')
    args = copy(args)
    folder = runner.run_dir
    # Load the very same frozen model, collect once, and use the identical
    # reward labels and observations for the two differentiable predictions.
    args.fd_probe = 'base'
    args.fd_scale = 0.0
    old = runner.model.config
    if not old.split_wrench or old.unified_contact:
        raise ValueError("Need a pre-unification split-wrench checkpoint")
    baseline = folder / 'fd.pt'
    single(runner, args, baseline)
    data = runner.replay.data
    ids = [runner.task.analytic_names.index(k) for k in TERMS]
    payload = torch.load(baseline, weights_only=True, map_location='cpu')
    _, features = real_values(runner, data, len(payload['reward']))
    from torch.utils._pytree import tree_map

    updates = {}
    for name in variants:
        with torch.random.fork_rng(devices=[runner.device]):
            runner.model.config = replace(old, shank_support=True, unified_contact=name != 'shank')
            old_detach = runner.policy.detach_sonic
            if compare_gradients:
                runner.policy.detach_sonic = name == 'frozen_base'
            try:
                pred = audit_actor(runner, data, ids)
                pred['real_features'] = features[
                    pred['duration'], torch.arange(runner.env.num_envs, device=runner.device)
                ]
                if not pred['gradients'].isfinite().all() or pred['first_action_error'] > 1.0e-6:
                    raise ValueError('Invalid actor derivative or start mismatch')
                pred = tree_map(lambda v: v.detach().cpu().clone() if torch.is_tensor(v) else v, pred)
                torch.save(payload | pred | dict(variant=name), folder / (name + '.pt'))
                # warm_directions takes a step on the current actor. Reload
                # the original weights before the next differentiable branch.
                actor = runner.policy.actor
                state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
                try:
                    vectors, stats = warm_directions(runner, args, full_only=True)
                finally:
                    actor.load_state_dict(state)
                updates[name] = vectors['adam']
                (folder / (name + '.json')).write_text(json.dumps(stats, indent=2) + '\n')
            finally:
                runner.model.config = old
                runner.policy.detach_sonic = old_detach
    for name in variants:
        args.fd_baseline = folder / (name + '.pt')
        args.fd_probe = 'policy'
        args.fd_scale = 1.0
        single(runner, args, folder / (name + '_adam.pt'), weights=updates[name])
    for probe in ('random', 'actor', 'policy'):
        for name in variants[:1] if probe == 'random' else variants:
            args.fd_baseline = folder / (name + '.pt')
            args.fd_probe = probe
            for suffix, sign in [('p', 1.0), ('m', -1.0)]:
                args.fd_scale = sign * (0.03 if probe == 'policy' else 0.04)
                single(runner, args, folder / f'{name}_{probe}_{suffix}.pt')


def collect_fd(runner, args):
    if args.fd_probe in ("contact", "gradient"):
        return contact_probe(runner, args)
    if args.fd_probe == "ablation":
        return ablation_cohorts(runner, args)
    if args.fd_probe == 'base' and args.fd_extra_reset_seed is not None:
        from copy import copy

        single(runner, args, runner.run_dir / 'fd.pt')
        second = copy(args)
        second.fd_reset_seed = args.fd_extra_reset_seed
        return single(runner, second, runner.run_dir / f'fd_{second.fd_reset_seed}.pt')
    if args.fd_probe in ('transfer', 'refinement'):
        return transfer(runner, args)
    if args.fd_probe != 'suite':
        return single(runner, args, runner.run_dir / 'fd.pt')
    from copy import copy

    args = copy(args)
    scale = args.fd_scale or 0.06
    args.fd_probe, args.fd_scale = 'base', 0.0
    args.fd_baseline = None
    file = runner.run_dir / 'fd.pt'
    single(runner, args, file)
    args.fd_baseline = file
    # Two identical unperturbed replays quantify residual solver noise.
    for probe in ('null', 'random', 'slip', 'clearance', 'stumble', 'support', 'actor', 'wm', 'policy'):
        for sign in ('p', 'm'):
            args.fd_probe = probe
            args.fd_scale = (0.03 if probe == 'policy' else scale) * (1 if sign == 'p' else -1)
            single(runner, args, runner.run_dir / f'{probe}_{sign}.pt')


def single(runner, args, dest, weights=None):
    from torch.utils._pytree import tree_map
    from scripts.perceptive_sonic.export_triview import load_controller

    checkpoint = args.collect_contact_labels
    saved = torch.load(checkpoint, mmap=True, weights_only=True, map_location='cpu')
    meta = saved['metadata']
    for k in ('scene_fingerprint', 'physics_constants_hash', 'num_envs', 'dynamics_config', 'layout'):
        if meta[k] != runner.metadata[k]:
            raise ValueError(f'Incompatible {k}')
    base = args.fd_probe == 'base'
    if base != (args.fd_baseline is None) or base != (args.fd_scale == 0.0):
        raise ValueError('Signed probes need --fd-baseline and a nonzero --fd-scale')
    source = None if base else torch.load(args.fd_baseline, weights_only=True, map_location='cpu')
    if source and (
        source['seed'] != args.seed
        or source.get('reset_seed') != args.fd_reset_seed
        or source['checkpoint'] != str(checkpoint)
    ):
        raise ValueError('Signed probe and baseline must match')
    controller = load_controller(saved, args.sonic_base).to(runner.device)
    runner.policy = controller.policy
    runner.model.load_state_dict(saved['modules']['world_model'])
    runner.critic.load_state_dict(saved['modules']['critic'])
    for module in (runner.model, runner.critic):
        module.requires_grad_(False).eval()
    runner.config = replace(
        runner.config,
        action_noise=0.0,
        adaptive_value=meta['config'].get('adaptive_value', False),
        value_state_rms=meta['config'].get('value_state_rms', 0.0),
        preimpact_coef=meta['config'].get('preimpact_coef', 0.0),
        **{
            k: meta['config'][k]
            for k in (
                'wm_only_iters',
                'film_delay',
                'residual_limit',
                'real_residual_coef',
                'upper_waist_coef',
                'flat_identity_coef',
            )
        },
    )
    runner.iteration = saved['iteration'] - 1
    runner.noise = None
    scene = saved
    if args.contact_scene_from:
        scene = torch.load(args.contact_scene_from, mmap=True, weights_only=True, map_location='cpu')
        for key in ('scene_fingerprint', 'physics_constants_hash', 'num_envs', 'motion_root', 'max_motions'):
            if scene['metadata'][key] != meta[key]:
                raise ValueError(f'Mismatched frozen scene {key}')
    runner.env.load_training_state_dict(scene['runner_state']['environment'])
    torch.manual_seed(args.fd_reset_seed)
    runner.replay.size = runner.replay.ptr = 0
    runner.env.reset(torch.arange(runner.env.num_envs, device=runner.device))
    runner.collector.mark_external_reset()
    runner._reset_history()
    observe = runner._observe_real_transition
    steps = runner.replay.config.steps
    if args.fd_probe not in ('base', 'policy'):
        steps = min(steps, START + 64)
    if steps < START + H + 1 or runner.config.replay_device != 'device':
        raise ValueError('FD needs enough device replay for the requested horizon')
    runner.adapter.install()
    runner._observe_real_transition = lambda *a: None  # freeze all normalization statistics
    hook = None
    try:
        runner.collect(START)
        if args.fd_probe == 'policy':
            with torch.no_grad():
                for k, p in runner.policy.actor.named_parameters():
                    p.add_((weights or source['policy_direction'])[k].to(p), alpha=args.fd_scale)
        elif not base:
            shift = args.fd_scale * direction(args.fd_probe, source).to(runner.device)

            def perturb(module, inputs, out):
                return out._replace(residual=out.residual + shift, action=out.action + shift)

            hook = runner.policy.register_forward_hook(perturb)
        runner.collect(1)
        if hook:
            hook.remove()
            hook = None
        runner.collect(steps - START - 1)
    finally:
        if hook:
            hook.remove()
        runner._observe_real_transition = observe
        runner.adapter.uninstall()
    data = runner.replay.data
    if runner.replay.size != steps or not data['valid'][:steps].all():
        raise RuntimeError('Incomplete or invalid Newton rollout')
    ids = [runner.task.analytic_names.index(k) for k in TERMS]
    payload = dict(
        seed=args.seed,
        reset_seed=args.fd_reset_seed,
        checkpoint=str(checkpoint),
        scene_from=str(args.contact_scene_from or checkpoint),
        probe=args.fd_probe,
        scale=args.fd_scale,
        start={
            k: data[k][START].clone()
            for k in (
                'state',
                'memory',
                'sensor',
                'physics',
                'reference_id',
                'reference_origin',
                'context',
                'action',
            )
        },
        terms=data['reward_components'][START:steps, :, ids],
        reward=data['reward'][START:steps],
        terminated=data['terminated'][START:steps],
        ended=data['episode_end'][START:steps],
    )
    if base:
        payload['real_value'], features = real_values(runner, data, steps)
        try:
            if getattr(args, "compare_shank_support", False):
                original = runner.model.config
                if original.shank_support:
                    raise ValueError("Expected baseline without shank support")
                with torch.random.fork_rng(devices=[runner.device]):
                    try:
                        runner.model.config = replace(original, shank_support=True)
                        alt = audit_actor(runner, data, ids)
                        alt['real_features'] = features[
                            alt['duration'], torch.arange(runner.env.num_envs, device=runner.device)
                        ]
                        combined = dict(payload, **alt, shank_support=True)
                        torch.save(
                            tree_map(lambda v: v.detach().cpu().clone() if torch.is_tensor(v) else v, combined),
                            dest.with_name('support_' + dest.name),
                        )
                    finally:
                        runner.model.config = original
            payload.update(audit_actor(runner, data, ids,
                                      capture=payload if getattr(args, 'save_actor_start', False) else None))
            payload['real_features'] = features[
                payload['duration'], torch.arange(runner.env.num_envs, device=runner.device)
            ]
        except Exception:
            # Preserve matched real outcomes if the differentiable replay check fails.
            torch.save(
                tree_map(lambda v: v.cpu() if torch.is_tensor(v) else v, payload), runner.run_dir / 'unpaired.pt'
            )
            raise
    else:
        for k, v in payload['start'].items():
            if k != 'action':
                torch.testing.assert_close(
                    v.cpu(), source['start'][k], atol=0.0, rtol=0.0, msg=lambda x: k + ' mismatch ' + x
                )
        if args.fd_probe != 'policy':
            torch.testing.assert_close(
                payload['start']['action'], source['start']['action'].to(shift) + shift, atol=1.0e-6, rtol=1.0e-6
            )
    payload = tree_map(lambda v: v.detach().cpu().clone() if torch.is_tensor(v) else v, payload)
    torch.save(payload, dest)
    print('[FD] saved', args.fd_probe, args.fd_scale, steps, runner.run_dir, flush=True)
