"""Frozen, paired first-residual interventions on the same Newton episodes."""

from copy import copy
from dataclasses import replace

import torch
from torch.nn.functional import cosine_similarity

from triview.training.physical_rollout import actor_rollout
from triview.training.segmented import ActionClip, segment_returns
from triview.training.state import PhysicalState, unflatten_state


def critic_at(runner, provider, source):
    state = unflatten_state(source.state)
    x = runner.task.critic_features(
        state, source.height[:, None], source.context, source.memory, source.physics, provider
    )
    return runner.critic(x), runner.bootstrap_critic.bootstrap(x)


def record_newton(record, runner, provider, source, records, live, invalid, terminal, truncated):
    """Take the endpoint only from live lanes. Keep terminal rewards and never bootstrap a reset."""
    if len(records) not in (8, 16, 32, 64) and live.any():
        return

    def discounted(name):
        series = torch.stack([torch.where(use, stats[name], 0.0) for use, _, stats in records])
        return (0.99 ** torch.arange(len(series), device=live.device)[:, None] * series).sum(0)

    physical, control = discounted("reward"), discounted("control_cost")
    tail = torch.zeros_like(physical)
    if live.any():
        tail = 0.99 ** len(records) * torch.where(live, critic_at(runner, provider, source)[1], 0.0)
    support = torch.stack([torch.where(use[:, None], stats["feet"], False) for use, _, stats in records])
    use = torch.stack([use for use, _, _ in records])
    switch = ((support[1:] != support[:-1]).any(-1) & use[1:]).any(0)
    valid = ~invalid & ~truncated & (~live | source.valid) & torch.isfinite(physical - control + tail)
    row = dict(
        valid=valid,
        terminal=terminal.clone(),
        switch=switch,
        physical=physical,
        control=control,
        net=physical - control,
        tail=tail,
        support=support,
    )
    for h in (8, 16, 32, 64):
        if h == len(records) or (h > len(records) and not live.any()):
            record[h] = row


@torch.enable_grad()
def gradients(runner, provider, start, refs, cfg, critic, camera_seed, horizon=8):
    """Differentiate a full prefix in unnormalized return units on a small spread of ordinary lanes."""
    env = runner.env
    eligible = torch.arange(env.num_envs, device=refs.device)
    if env.sonic_only is not None:
        eligible = eligible[~env.sonic_only]
    terrain = runner.layout.context(refs[0])["terrain"][:, 1:].argmax(-1)
    eligible = eligible[terrain[eligible].argsort(stable=True)]
    n = min(64, len(eligible))
    ids = eligible[torch.arange(n, device=refs.device) * len(eligible) // n]
    local = replace(
        start,
        state=PhysicalState(*(x[ids] for x in start.state)),
        geometry=start.geometry[ids],
        memory=start.memory[ids],
        history=start.history[ids],
        physics=start.physics[ids],
        sensor_prefix=tuple(x[ids] for x in start.sensor_prefix),
        residual_velocity=start.residual_velocity[ids],
    )
    inputs = copy(provider)
    inputs.physics = local.physics
    zeros = local.residual_velocity
    clip = ActionClip(horizon, n, refs.device)
    if runner.config.dual_response:
        clip.cap.copy_(runner.action_clip.cap)

    class StopAction:
        @staticmethod
        def watch(action, t):
            action.register_hook(torch.zeros_like)

    def run(clipping):
        delta = torch.zeros_like(zeros, requires_grad=True)
        trace = dict(actions=[], contacts=[], camera_rows=(ids, env.num_envs))
        with torch.random.fork_rng(devices=[refs.device]):
            output = actor_rollout(
                runner.model,
                runner.task,
                runner.policy,
                critic,
                inputs,
                local,
                refs[:horizon+1, ids],
                replace(cfg, action_clip=clipping),
                zeros,
                runner.config.flat_identity_coef if clipping is StopAction else 0.0,
                intervention=delta,
                camera_seed=camera_seed,
                audit=trace,
            )
        if clipping is StopAction:
            main, upper, flat = output[:3]
            return main + runner.config.upper_waist_coef * upper + runner.config.flat_identity_coef * flat
        reward, done, values, valid, timeout = trace["trajectory"]
        total = segment_returns(reward, done, values, valid, timeout, cfg.gamma, width=horizon)[0]

        def derivative(y, retain=False):
            return torch.autograd.grad(y.sum(), delta, retain_graph=retain)[0].detach()

        if clipping is not None:
            return derivative(total)
        net = segment_returns(reward, done, torch.zeros_like(values), valid, timeout, cfg.gamma, width=horizon)[0]
        reward_grad = derivative(net, True)
        tail_grad = derivative(total - net, True)
        g = derivative(total)
        support = torch.stack(trace["contacts"])
        return dict(
            ids=ids,
            raw=g,
            reward=reward_grad,
            tail=tail_grad,
            cap=float(clip.cap),
            valid=valid.all(0) | (valid & ((done >= 0.5) | timeout)).any(0),
            switch=((support[1:] != support[:-1]).any(-1) & valid[1:]).any(0),
            terminal=((done >= 0.5) & valid).any(0),
        )

    result = run(None)
    result["clipped"] = run(clip) if clip.cap.item() else result["raw"]
    if runner.config.action_value and horizon == 32:
        # Suppress only the adjoints of final action nodes. Direct residual costs
        # and regularizers still reach the actor. Leave optimizer buffers intact.
        params = tuple(runner.policy.actor.parameters())
        flags = [p.requires_grad for p in params]
        try:
            runner.policy.actor.requires_grad_(True)
            direct = torch.autograd.grad(run(StopAction), params, allow_unused=True)
            result["bypass_peak"] = float(torch.stack([g.abs().amax() for g in direct if g is not None]).amax())
        finally:
            for p, enabled in zip(params, flags, strict=True):
                p.requires_grad_(enabled)
    return result


def value_errors(record, lanes, horizon):
    row = record[horizon]
    result = {}
    for key, mask in (("all", lanes), ("complete", lanes & row["terminal"]),
                      ("continuing", lanes & ~row["terminal"])):
        use = mask & row["valid"]
        metrics = result[key] = dict(samples=int(use.sum()))
        if use.any():
            target = row["net"] + row["tail"]
            for name in ("online", "bounded" if "bounded" in record else "target"):
                error = (record[name] - target)[use]
                metrics[name + "_mae"] = float(error.abs().mean())
                metrics[name + "_bias"] = float(error.mean())
    return result


def compare(a, b, use, eps):
    ok = use & torch.isfinite(a) & torch.isfinite(b)
    decisive = ok & (a.abs() > eps) & (b.abs() > eps)
    report = dict(valid=int(ok.sum()), near_zero=int((ok & ~decisive).sum()), decisive=int(decisive.sum()))
    if ok.any():
        report.update(
            mae=float((a - b)[ok].abs().mean()), estimate=float(a[ok].mean()), actual=float(b[ok].mean())
        )
    if decisive.any():
        report["sign_agreement"] = float((a[decisive].sign() == b[decisive].sign()).float().mean())
    return report


def directional_report(probe, rows, signed, direction, eps, terrain, names, horizon=8):
    ids = probe["ids"]
    a, b = rows[1], rows[-1]
    plus, minus = signed[1][horizon], signed[-1][horizon]

    def wm(row):
        return row["wm_return"] - row["wm_control_cost"] + row["wm_bootstrap"]

    no_tail = (a["wm_return"]-a["wm_control_cost"]-b["wm_return"]+b["wm_control_cost"])[ids]
    wm_fd = (wm(a) - wm(b))[ids] / (2 * eps)
    real_fd = (plus["net"] + plus["tail"] - minus["net"] - minus["tail"])[ids] / (2 * eps)
    valid = probe["valid"] & (a["valid"] & b["valid"] & plus["valid"] & minus["valid"])[ids]
    valid &= torch.isfinite(probe["raw"]).all(-1) & torch.isfinite(probe["clipped"]).all(-1)
    degenerate = probe["raw"].norm(dim=-1) < 1.0e-8
    switch = probe["switch"] | (plus["switch"] | minus["switch"])[ids]
    width = min(len(plus["support"]), len(minus["support"]))
    switch |= (plus["support"][:width, ids] != minus["support"][:width, ids]).any((0, 2))
    terminal = (
        probe["terminal"]
        | (plus["terminal"] | minus["terminal"] | a["wm_termination"].bool() | b["wm_termination"].bool())[
            ids
        ]
    )
    report = dict(
        starts=len(ids),
        invalid=int((~valid).sum()),
        degenerate=int((valid & degenerate).sum()),
        threshold=probe["cap"],
        depth_stop_gradient=True,
    )
    if "bypass_peak" in probe:
        report["bypass_param_grad_peak"] = probe["bypass_peak"]
    use = valid & ~degenerate
    groups = dict(all=use, smooth=use & ~switch & ~terminal, switch=use & switch, terminal=use & terminal)
    for i, name in enumerate(names):
        if name == "flat" or "stair" in name or "grid" in name:
            groups[name] = use & (terrain[ids] == i)
    for key, mask in groups.items():
        sub = report[key] = {"samples": int(mask.sum())}
        if not mask.any():
            continue
        decided = mask & (no_tail.abs()>.001) & (wm_fd.abs()*(2*eps)>.001)
        if decided.any():
            sub["tail_flip"] = float(((no_tail*wm_fd)[decided]<0).float().mean())
        sub["raw_clipped_cosine"] = float(cosine_similarity(probe["raw"][mask],probe["clipped"][mask]).mean())
        for version in ("raw", "clipped"):
            grad = probe[version]
            ad = (grad * direction[ids]).sum(-1)
            sub[version + "_wm"] = compare(ad, wm_fd, mask, 0.001 / (2 * eps))
            sub[version + "_newton"] = compare(ad, real_fd, mask, 0.001 / (2 * eps))
        sub["wm_newton"] = compare(wm_fd, real_fd, mask, 0.001 / (2 * eps))
        for name in ("reward", "tail", "raw", "clipped"):
            sub[name + "_norm"] = float(probe[name][mask].norm(dim=-1).mean())
        sub["reward_tail_cosine"] = float(
            cosine_similarity(probe["reward"][mask], probe["tail"][mask]).mean()
        )
    return report


def intervention_report(probe, control, plus, minus, steps):
    ids = probe["ids"]
    result = {}
    for h in (8, 16, 32, 64):
        if h > steps:
            continue
        a, b, c = plus[h], minus[h], control[h]
        size = probe["raw"].norm(dim=-1)
        use = probe["valid"] & torch.isfinite(size) & (size > 1.0e-8)
        use &= (a["valid"] & b["valid"] & c["valid"])[ids]
        targets = ids[use]
        row = result[f"h{h}"] = dict(samples=len(targets))
        if not len(targets):
            continue
        for name, p, q in (("plus_zero", a, c), ("minus_zero", b, c), ("plus_minus", a, b)):
            diff = (p["net"] - q["net"])[targets]
            row[name] = dict(
                net=float(diff.mean()),
                positive=float((diff > 0).float().mean()),
                physical=float((p["physical"] - q["physical"])[targets].mean()),
                control=float((p["control"] - q["control"])[targets].mean()),
                terminal_disagreement=float((p["terminal"] != q["terminal"])[targets].float().mean()),
            )
        diff = (a["net"] - b["net"])[targets]
        if h == 64:
            early = (plus[32]["net"] - minus[32]["net"])[targets]
            predicted = early + (plus[32]["tail"] - minus[32]["tail"])[targets]
            for key, estimate in (("net32", early), ("bootstrapped32", predicted)):
                decided = (estimate.abs() > .001) & (diff.abs() > .001)
                row[key + "_decisive"] = int(decided.sum())
                if decided.any():
                    row[key + "_flip"] = float(((estimate * diff)[decided] < 0).float().mean())
        for key in ("tail", "reward"):
            projection = cosine_similarity(probe[key][use], probe["raw"][use])
            for label, mask in (("aligned", projection > 0), ("opposed", projection < 0)):
                if mask.any():
                    row[key + "_" + label] = dict(samples=int(mask.sum()), gain=float(diff[mask].mean()))
    return result
