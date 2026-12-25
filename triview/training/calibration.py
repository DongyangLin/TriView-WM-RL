"""v1.11 Newton value labels. The extra replay row supplies a state, never a reward."""

import torch

from .reference_context import seed_fields
from .segmented import REAL_BATCH, EMA_RATE
from .state import unflatten_state


@torch.no_grad()
def update_target(online, target):
    for dst, src in zip(target.parameters(), online.parameters(), strict=True):
        dst.lerp_(src, EMA_RATE)
    for dst, src in zip(target.buffers(), online.buffers(), strict=True):
        dst.copy_(src)


@torch.no_grad()
def newton_prefix(window, clip, gamma, cost):
    """Terminate before inspecting padding. Pure timeouts lack a complete pre-reset observation."""
    valid = window["valid"]
    terminal = (window["terminated"] | clip)[:, :-1]
    done = terminal | window["episode_end"][:, :-1]
    required = torch.cat((torch.ones_like(done[:, :1]), (~done).cumprod(1).bool()), 1)
    used, tail = required[:, :-1], required[:, -1]
    timeout = (used & done & ~terminal).any(1)
    net = window["reward"][:, :-1] - cost * window["control"][:, :-1].square().sum(-1)
    keep = (~required | valid).all(1) & ~timeout & (~used | torch.isfinite(net)).all(1)
    powers = gamma ** torch.arange(net.shape[1], device=net.device)
    value = (torch.where(used & keep[:, None], net, 0.0) * powers).sum(1)
    return value, keep, tail, timeout


def reference_mask(identity, entries, *, clip_end=None):
    """Check generation, clip and frame before any reference-table lookup."""
    gen, motion, frame = identity.unbind(-1)
    same = (gen == gen[:, :1]) & (motion == motion[:, :1])
    expected = frame[:, :1] + torch.arange(frame.shape[1], device=frame.device)
    known = torch.zeros_like(same)
    for key, table in entries.items():
        offsets = table.offsets
        index = motion[:, :1].clamp(0, len(offsets) - 2)
        length = offsets[index + 1] - offsets[index]
        aligned = frame == expected
        # Newton advances the completion flag after clamping the final reference.
        # Only one consecutive duplicate at the true clip boundary is legitimate.
        if clip_end is not None:
            aligned |= clip_end & (expected == length) & (frame == length - 1)
        known |= aligned & (gen == key) & (motion == index) & (frame >= 0) & (frame < length)
    return same & known


@torch.no_grad()
def newton_value_errors(prediction, labels, keep, tail):
    """Separate complete Newton returns from windows with a learned continuation."""
    metrics = {}
    for prefix, mask in (("critic_real_", keep), ("critic_newton/terminal_", keep & ~tail),
                         ("critic_newton/continuing_", keep & tail)):
        count = mask.sum()
        error = torch.where(mask, prediction - labels, 0.)
        metrics[prefix + "samples"] = count
        metrics[prefix + "mae"] = error.abs().sum() / count.clamp_min(1)
        metrics[prefix + "bias"] = error.sum() / count.clamp_min(1)
    return metrics


@torch.no_grad()
def sample_calibration(runner, gamma=0.99, *, samples=None):
    replay, task = runner.replay, runner.task
    device, generator = runner.device, runner.value_rng
    if replay.size < 33:
        return None, {"critic_newton/available": 0}

    def choose(n):
        return torch.randint(n, (REAL_BATCH,), device=device, generator=generator)

    starts = choose(min(200, replay.size) - 32) + max(0, replay.size - 200)
    train = replay.group_ids[1]
    envs = train.to(device)[choose(len(train))]
    fields = ("reward", "control", "terminated", "context", "reference_id")
    safety = samples is not None and (getattr(runner.config, "v15", False) or getattr(runner.config, "v16", False))
    if safety:
        fields += ("reward_components",)
    w = {k: v.to(device) for k, v in replay.windows(starts, envs, 33, fields=fields).items()}
    clip = seed_fields(task.layout, w["context"])["motion_completed"][..., 0].bool()
    w["valid"] &= reference_mask(
        w["reference_id"], runner.adapter.reference_cache.entries,
        clip_end=(clip & w["episode_end"]) if runner.config.action_value else None,
    )
    w["valid"] &= torch.isfinite(w["context"]).all(-1)
    if safety:
        from .reward_groups import safety_return, safety_reward
        # Replay.windows already masks discontinuities, including premature timeouts.
        reward = safety_reward(w["reward_components"][:, :32], replay.config.reward_term_names)
        samples["safety"] = safety_return(reward, w["valid"][:, :32], (w["terminated"] | clip)[:, :32], gamma)
    net, keep, tail, timeout = newton_prefix(w, clip, gamma, runner.config.real_residual_coef)
    rows = (starts + replay.ptr - replay.size) % replay.config.steps
    ids = envs.repeat(2)
    rows = torch.cat((rows, (rows + 32) % replay.config.steps))
    storage = replay.data["valid"].device
    index = rows.to(storage), ids.to(storage)

    def read(key):
        return replay.data[key][index].to(device)

    features = net.new_zeros(2 * REAL_BATCH, runner.critic.norm.mean.numel())
    fields = [read(k) for k in ("state", "physics", "memory", "reference_origin", "context")]
    good = torch.cat((keep, keep & tail))
    for field in fields:
        good &= torch.isfinite(field).all(-1)
    # Compact before resolving references. A rank may have no valid endpoint at all.
    if samples is not None:
        samples["slow"] = torch.zeros_like(keep)
    if good.any():
        state, xi, memory, origin, seed = (x[good] for x in fields)
        context = replay.context_resolver(read("reference_id")[good], origin, seed)
        if samples is not None:
            speed = task.layout.context(context)["reference_bodies"][:,0,7:9].norm(dim=-1)
            truth = torch.zeros_like(good)
            truth[good] = speed < runner.metadata["slow_threshold"]
            samples["slow"] = truth[:REAL_BATCH]
        state = unflatten_state(state)
        bodies = task.bodies(state, xi)
        height, geometry_ok = task.terrain_observation(state, xi, bodies)
        data = task.critic_features(
            state, height, context, memory, xi, runner._provider(physics=xi), bodies=bodies
        )
        ok = geometry_ok & torch.isfinite(data).all(-1)
        features[good] = torch.where(ok[:, None], data, 0.0)
        good[good.clone()] = ok
    x, endpoint = features.chunk(2)
    start_ok, end_ok = good.chunk(2)
    keep &= start_ok & (~tail | end_ok)
    value = runner.bootstrap_critic.bootstrap(endpoint)
    labels = net + gamma**32 * torch.where(tail & keep, value, 0.0)
    keep &= torch.isfinite(labels)
    metrics = {
        "critic_newton/available": REAL_BATCH,
        "critic_newton/discard_timeout": timeout.sum(),
        "critic_newton/discard_invalid": (~keep & ~timeout).sum(),
        "critic_newton/terminal": (keep & ~tail).sum(),
        "critic_newton/bootstrap": (keep & tail).sum(),
    }
    if samples is not None:
        samples.update(starts=starts, envs=envs)
    if runner.config.bounded_critic:
        # Compare the unbounded critic to Newton before any optimizer or norm update.
        metrics.update(newton_value_errors(runner.critic(x), labels, keep, tail))
    return (x, torch.where(keep, labels, 0.0), keep), metrics


@torch.no_grad()
def feature_error(runner, snapshot):
    """Check the same pre-control frame through the live and compressed replay paths."""
    replay, task = runner.replay, runner.task
    row = (replay.ptr - 1) % replay.config.steps
    ids = replay.data["valid"][row].nonzero().flatten()[:32]
    if not len(ids):
        return {}

    def read(name):
        return replay.data[name][row, ids].to(runner.device)

    xi = read("physics")
    provider = runner._provider(physics=xi)
    state = unflatten_state(read("state"))
    context = replay.context_resolver(read("reference_id"), read("reference_origin"), read("context"))
    restored = task.critic_features(state, runner._height(state, xi), context, read("memory"), xi, provider)
    ids = ids.to(runner.device)
    live = task.critic_features(
        unflatten_state(snapshot.state[ids]),
        snapshot.height[ids, None],
        snapshot.context[ids],
        snapshot.memory[ids],
        snapshot.physics[ids],
        provider,
    )
    return {"critic_newton/feature_max_error": float((live - restored).abs().max())}
