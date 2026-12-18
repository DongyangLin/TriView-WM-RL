"""Optional TriView calibration and actor surrogates. No deployment dependencies."""

import torch

from triview.training.reference_context import seed_fields
from triview.training.state import unflatten_state


@torch.no_grad()
def replay_target(reward, valid, end, terminated, clip, tail, gamma):
    """Inputs include an extra row for V(s_n). windows() checked all incoming edges."""
    n = reward.shape[1] - 1
    done = end[:, :n]
    before = torch.cat((torch.ones_like(done[:, :1]), (~done).cumprod(1).bool()), 1)
    # The reset observation cannot supply the missing time-limit bootstrap.
    timeout = done & ~(terminated | clip)[:, :n]
    keep = (~before | valid).all(1) & ~(before[:, :-1] & timeout).any(1)
    discount = gamma ** torch.arange(n, device=reward.device)
    value = (torch.where(before[:, :-1], reward[:, :n], 0.0) * discount).sum(1)
    value += gamma**n * torch.where(before[:, -1], tail, 0.0)
    return torch.where(keep, value, 0.0), keep


@torch.no_grad()
def sample_real_values(runner, batch, gamma):
    """Uniform replay starts independent of actor sampling. Reconstruct only endpoints."""
    replay, task = runner.replay, runner.task
    device = replay.data["valid"].device
    n = 32
    if replay.size <= n:
        return None
    generator = torch.Generator(device=device).manual_seed(
        71843 + runner.iteration * runner.world_size + runner.rank
    )
    start = torch.randint(replay.size - n, (batch,), device=device, generator=generator)
    envs = torch.randint(replay.config.num_envs, (batch,), device=device, generator=generator)
    w = replay.windows(start, envs, n + 1, fields=("reward", "terminated", "context"))
    clip = seed_fields(task.layout, w["context"])["motion_completed"][..., 0].bool()
    rows = (start + replay.ptr - replay.size) % replay.config.steps
    last = (rows + n) % replay.config.steps
    # Invalid endpoints may have unusable reference ids. Replace with a valid
    # observation before FK and normalization; excluded labels still have zero weight.
    rows = torch.cat((rows, last))
    ids = envs.repeat(2)
    good = replay.data["valid"][rows, ids]
    fallback = good.long().argmax()
    rows = torch.where(good, rows, rows.gather(0, fallback.view(1)))
    ids = torch.where(good, ids, ids.gather(0, fallback.view(1)))

    def get(name):
        return replay.data[name][rows, ids].to(runner.device)

    context = replay.context_resolver(get("reference_id"), get("reference_origin"), get("context"))
    state, xi = unflatten_state(get("state")), get("physics")
    bodies = task.bodies(state, xi)
    z = task.terrain_height(state, bodies)
    features = task.critic_features(
        state, z, context, get("memory"), xi, runner._provider(physics=xi), bodies=bodies
    )
    x, tail = features.chunk(2)
    target, keep = replay_target(
        w["reward"],
        w["valid"],
        w["episode_end"],
        w["terminated"],
        clip,
        runner.critic(tail).to(device),
        gamma,
    )
    return x, target.to(x.device), keep.to(x.device)


@torch.no_grad()
def contact_uncertainty(contacts, support):
    """Proxy for uncertainty, not posterior variance. Compare load to tread proximity."""
    tread = contacts.valid[..., ::2] & (contacts.normal[..., ::2, 2] > 0.5)
    distance = torch.where(tread, contacts.gap[..., ::2], 0.1).amin(-1)
    geometry = torch.sigmoid((0.002 - distance) / 0.003)
    ambiguity = 4.0 * support * (1.0 - support)
    return torch.maximum(ambiguity, (support - geometry).abs()).amax(-1).clamp(0.0, 1.0)


@torch.no_grad()
def value_gain(uncertainty, touchdown, switch):
    """Retain long, consistent paths. Limit gradients at unsupported landings."""
    mean = uncertainty.cumsum(0) / torch.arange(1, len(uncertainty) + 1, device=uncertainty.device)[:, None]
    gain = (1.0 - 0.8 * uncertainty) * (1.0 - 0.6 * mean)
    gain = torch.where(touchdown, gain.clamp_max(0.2), gain)
    return torch.where(switch, 0.0, gain)


def scale_gradient(value, gain):
    return value.detach() + gain.detach() * (value - value.detach())


def preimpact_risk(contacts, dt=0.02):
    """Two-frame swept clearance at the predicted destination, before side contact.

    Odd witnesses are risers. Mask moving-away, penetrated and floor candidates.
    Keep derivatives through gap and speed, not witness choice or normals.
    """
    gap = contacts.gap[..., 1::2]
    normal = contacts.normal[..., 1::2, :].detach()
    closing = -(contacts.velocity[..., 1::2, :] * normal).sum(-1)
    active = contacts.valid[..., 1::2] & (gap > 0.001) & (normal[..., 2].abs() < 0.5) & (closing > 0.0)
    speed = torch.where(active, closing, 0.0)
    sweep = torch.sigmoid((0.003 + (2.0 * dt) * speed - torch.where(active, gap, 0.1)) / 0.008)
    return (sweep * speed / (0.75 + speed)).amax(-1).sum(-1)


@torch.no_grad()
def state_confidence(normalizer, features, threshold):
    """Attenuate a confident contact prediction on atypical imagined states."""
    energy = normalizer(features).square().mean(-1)
    return (threshold**2 / energy.clamp_min(threshold**2)).nan_to_num(0.0)
