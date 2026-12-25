"""v1.16 training rewards shared by Newton and differentiable rollouts."""
import torch

from .device_constants import values_like


def _smooth(x):
    u = x.clamp(0., 1.)
    return u.square() * (3. - 2. * u)


def progress_deficit(reference, position, older, velocity_error, ready):
    """Unweighted penalty. velocity_error is robot minus reference in world XY."""
    travel = torch.where(ready[..., None], reference - older, 0.)
    distance = travel.norm(dim=-1)
    direction = travel / distance.clamp_min(.05)[..., None]
    lag = ((reference - position) * direction).sum(-1)
    deficit = (-(velocity_error * direction).sum(-1)).relu().square()
    weight = .1 * _smooth((distance - .05) / .05) * _smooth(lag / .30)
    return weight * deficit / (deficit + (.30 / .64) ** 2)


def support_gate(load, threshold=15., scale=5.):
    """Support resultant only. A side contact is not a load-bearing foot."""
    from triview.sim.rewards.foothold import remove_zero_force_sigmoid_tail
    return remove_zero_force_sigmoid_tail(
        torch.sigmoid((load - threshold) / scale), force_threshold=threshold, force_soft_scale=scale
    )


def sole_coverage(position, rotation, mesh, *, smooth):
    # Match evaluation/behavior_observer.py. No flat-ground fill on missing rays.
    grid = values_like(position, tuple((x, y, -.035) for x in (-.045, .035, .115) for y in (-.04, 0., .04)))
    points = position.unsqueeze(-2) + grid @ rotation.transpose(-2, -1)
    xy, z = points[..., :2], points[..., 2]
    height = mesh.height(xy)
    gap = torch.where(torch.isfinite(height), z - height, 1.)
    fraction = (gap.abs() < .02).to(z).mean(-1)
    if not smooth:
        return fraction
    # A horizontal tread has zero height slope even right at its edge. Use
    # nearby membership differences for XY, never interpolate across a void.
    offset = values_like(xy, ((.02, 0.), (-.02, 0.), (0., .02), (0., -.02)))
    neighbor = mesh.height(xy.detach().unsqueeze(-2) + offset)
    near = torch.sigmoid((.02 - (z.detach()[..., None] - neighbor).abs()) / .004)
    dx = (near[..., ::2] - near[..., 1::2]) / .04
    soft = torch.sigmoid((.02 - (z - height.detach()).abs()) / .004)
    proxy = (soft + ((xy - xy.detach()) * dx).sum(-1)).mean(-1)
    return fraction + (proxy - proxy.detach())


def settle(history, event, quality, failure, target=.9):
    """One cost per landing. Memory is [E(t-5:t), q(t-3:t)] per foot."""
    pending, previous = history.split((5, 3), -1)
    q = torch.cat((previous, quality[..., None]), -1)
    pairs = torch.minimum(q[..., :-1], q[..., 1:])
    # For age 5/4/3 only the last 3/2/1 complete pairs are eligible.
    score = torch.stack((pairs.amax(-1), pairs[..., 1:].amax(-1), pairs[..., 2]), -1)
    due = pending[..., 0] * (1. - score[..., 0] / target).relu()
    early = (pending[..., 1:3] * (1. - score[..., 1:] / target).relu()).sum(-1)
    early = early + pending[..., 3:].sum(-1) + event
    cost = due + failure[..., None] * early
    following = torch.cat((pending[..., 1:], event[..., None], q[..., 1:]), -1)
    return cost.sum(-1), following


def landing_step(history, position, rotation, mesh, magnitude, support, timers, dt, params,
                 failure, allowed, *, landing_probability=None, smooth=False):
    contact, air = timers[..., 0], timers[..., 3]
    threshold = params["force_threshold"]
    event = ((magnitude > threshold) & (contact > 0.) & (contact <= dt * 1.01)
             & (air >= params["min_air_time"])).to(position)
    if smooth and landing_probability is not None:
        proxy = landing_probability * torch.sigmoid((magnitude - threshold) / 5.)
        event = event + (proxy - proxy.detach())
    quality = support_gate(support) * sole_coverage(position, rotation, mesh, smooth=smooth)
    return settle(history, event * allowed[..., None], quality, failure, params["min_support"])
