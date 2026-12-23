"""Short Actor adjoints on one continuous trajectory, with global action-gradient calibration."""

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map_only

from .distributed import active

SEGMENT = 8
WINDOW = 100
REAL_BATCH = 1024
REAL_WEIGHT = 0.5
EMA_RATE = 0.01
CONTRACT = dict(
    segment_steps=SEGMENT,
    real_batch=REAL_BATCH,
    real_weight=REAL_WEIGHT,
    real_window=32,
    recent_steps=200,
    target_rate=EMA_RATE,
    clip_window=WINDOW,
    clip_quantile=0.99,
    clip_rate=0.1,
    gamma=0.99,
    lam=0.95,
)


def boundary(*state):
    """Only cut graph edges. Nested FK, mesh witnesses and sensory caches keep their values."""
    return tree_map_only(torch.Tensor, torch.Tensor.detach, state)


def segment_returns(reward, terminal, values, valid, timeout, gamma, width=SEGMENT):
    """All segments in parallel. Keep V at each last valid state, including a refused suffix."""
    from .compact_trainer import valid_prefix_returns

    def split(x):
        return x.reshape(-1, width, x.shape[-1]).transpose(0, 1)

    state_values = torch.cat((values[:-1:width][None], split(values[1:])), 0)
    targets = valid_prefix_returns(
        split(reward), split(terminal), state_values, split(valid), split(timeout), gamma, 1.0
    )
    return torch.where(valid[::width], targets[0], 0.0)


@torch.no_grad()
def segment_metrics(reward, terminal, values, valid, timeout, gamma):
    returns = segment_returns(reward, terminal, values, valid, timeout, gamma)
    net = segment_returns(reward, terminal, torch.zeros_like(values), valid, timeout, gamma)
    counts = valid[::SEGMENT].sum(-1)
    lengths = valid.reshape(len(counts), SEGMENT, -1).sum((1, 2))
    stats = dict(
        actor_valid_segments=counts.sum(), actor_valid_starts=valid[0].sum(), actor_valid_steps=valid.sum()
    )
    for j in range(len(counts)):
        key = f"segment/{j * SEGMENT}"
        n = counts[j].clamp_min(1)
        stats[key + "/count"] = counts[j]
        stats[key + "/net"] = net[j].sum() / n
        stats[key + "/tail"] = (returns[j] - net[j]).sum() / n
        stats[key + "/length"] = lengths[j] / n
    return stats


def gradient_ratio(extra, main, parameters):
    params = [p for p in parameters if p.requires_grad]

    def norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.stack([g.square().sum() for g in grads if g is not None]).sum().sqrt()

    return norm(extra) / norm(main).clamp_min(1.0e-12)


def global_sum(tensor):
    x = tensor.detach().clone()
    if active():
        dist.all_reduce(x)
    return x


def actor_sum(objective, upper, flat, valid, steps, flat_fraction, segment_steps=SEGMENT):
    """Undo local means before backward. Units at each action are independent of partitioning."""
    segments = valid[::segment_steps].sum() if segment_steps else valid[0].sum()
    flats = (steps * flat_fraction).round()
    ns, nt, nf = global_sum(torch.stack((segments, steps, flats)).float()).unbind()
    loss = (
        objective * segments + upper * steps * (ns / nt.clamp_min(1)) + flat * flats * (ns / nf.clamp_min(1))
    )
    return loss, ns


def clip_action(gradient, cap):
    g = gradient.float()
    norm = g.norm(dim=-1)
    factor = torch.where(cap > 0, (cap / (norm + 1.0e-8)).clamp_max(1.0), 1.0)
    return (g * factor[..., None]).to(gradient.dtype), norm, norm * factor


def histogram(norms, mask):
    """Log2 bins at 1/64 octave. Sum both count and mass to estimate top-1% concentration."""
    values = torch.where(mask & (norms > 0), norms, 0.0)
    index = ((values.clamp_min(2.0**-64).log2() + 64) * 64).long().clamp(0, 8191)
    hist = norms.new_zeros((2, 8192))
    hist[0].scatter_add_(0, index.flatten(), (values > 0).float().flatten())
    hist[1].scatter_add_(0, index.flatten(), values.flatten())
    return global_sum(hist)


def quantiles(hist):
    count, mass = hist
    cdf = count.cumsum(0)
    n = cdf[-1]
    ranks = hist.new_tensor([0.5, 0.95, 0.99]) * (n - 1).clamp_min(0)

    def estimate(rank):
        i = torch.searchsorted(cdf, rank, right=True).clamp_max(len(count) - 1)
        return mass[i] / count[i].clamp_min(1)

    q = torch.lerp(estimate(ranks.floor()), estimate(ranks.ceil()), ranks.frac())
    fraction = ((cdf - 0.99 * n) / count.clamp_min(1)).clamp(0.0, 1.0)
    return q, (mass * fraction).sum() / mass.sum().clamp_min(1.0e-30)


def actor_chunk_size(batch, full):
    limit = 512 if full else 1024
    return limit if batch > limit and batch % limit == 0 else batch


class ActionClip:
    """Hooks are captured as CUDA operations. Only advance() changes calibration, after an optimizer step."""

    def __init__(self, horizon, batch, device, *, fixed=False):
        self.fixed = fixed
        self.frozen = False
        self.cap = torch.zeros((), device=device)
        self.updates = 0
        self.window = []
        self.norms = torch.zeros(horizon, batch, 2, device=device)
        chunk = actor_chunk_size(batch, fixed)
        self.scratch = torch.zeros_like(self.norms[:, :chunk]) if chunk < batch else self.norms

    def state_dict(self):
        state = dict(cap=float(self.cap), updates=self.updates, window=self.window.copy())
        if self.fixed:
            state["frozen"] = self.frozen
        return state

    def load_state_dict(self, state):
        if self.fixed != ("frozen" in state):
            raise ValueError("Incompatible action gradient calibration")
        self.frozen = state.get("frozen", False)
        self.cap.fill_(state["cap"])
        self.updates, self.window = state["updates"], state["window"].copy()

    def watch(self, action, t):
        def backward(grad):
            clipped, before, after = clip_action(grad, self.cap)
            self.scratch[t].copy_(torch.stack((before, after), -1))
            return clipped

        action.register_hook(backward)

    def save_chunk(self, index):
        # The first-step perturbation is reached last, before the next graph replay.
        self.norms[:, index].copy_(self.scratch)

    def advance(self, p99):
        if self.fixed and (self.frozen or p99 <= 0):
            return
        self.updates += 1
        if p99 > 0:
            self.window.append(p99)
        if self.updates % WINDOW == 0:
            if self.window:
                import statistics

                value = statistics.median(self.window)
                self.cap.lerp_(self.cap.new_tensor(value), 0.1 if self.cap.item() else 1.0)
            if self.fixed:
                self.frozen = True
            else:
                self.window.clear()

    @torch.no_grad()
    def finish(self, valid, *, verify=False):
        from .distributed import all_ranks_have

        if not all_ranks_have(torch.isfinite(self.norms).all(), self.cap.device):
            raise FloatingPointError("Nonfinite action gradient before parameter clipping")
        before, after = self.norms.unbind(-1)
        metrics = {"threshold": self.cap.clone()}
        for key, values in (("before", before), ("after", after)):
            q, share = quantiles(histogram(values, valid))
            metrics.update({f"{key}_p{p}": x for p, x in zip((50, 95, 99), q)})
            metrics[key + "_top1_share"] = share
        clipped, n = global_sum(torch.stack(((valid & (after < before)).sum(), valid.sum())))
        metrics["fraction"] = clipped / n.clamp_min(1)
        if verify or (self.fixed and not self.frozen):
            x = torch.where(valid, before, 0.0).contiguous()
            if active():
                gathered = torch.empty((dist.get_world_size() * len(x), x.size(1)), device=x.device)
                dist.all_gather_into_tensor(gathered, x)
                x = gathered
            x = x[x > 0]
            if x.numel():
                exact = torch.quantile(x, 0.99)
                metrics["p99_relative_error"] = (metrics["before_p99"] / exact - 1).abs()
                if self.fixed:
                    metrics["before_p99"] = exact
        return {"action_grad/" + k: v for k, v in metrics.items()}


def check_segments(model, task, policy, critic, provider, start, contexts, config, upper, flat):
    """Small paired forwards outside the training graph. Never touch clip buffers or RNG streams."""
    from copy import copy
    from dataclasses import replace
    from .physical_rollout import actor_rollout

    index = slice(0, 16)
    local = replace(
        start,
        state=type(start.state)(*(x[index] for x in start.state)),
        geometry=start.geometry[index],
        memory=start.memory[index],
        history=start.history[index],
        physics=start.physics[index],
        sensor_prefix=tuple(x[index] for x in start.sensor_prefix),
        residual_velocity=start.residual_velocity[index],
    )
    inputs = copy(provider)
    inputs.physics = local.physics
    delta = local.residual_velocity.new_zeros(local.residual_velocity.shape, requires_grad=True)

    def run(width, trace):
        cfg = replace(config, segment_steps=width, action_clip=None)
        with torch.random.fork_rng(devices=[delta.device] if delta.is_cuda else []):
            return actor_rollout(
                model, task, policy, critic, inputs, local, contexts[:, index], cfg, delta, flat, audit=trace
            )

    reference, trace = {"actions": [], "states": []}, {"actions": [], "states": []}
    with torch.no_grad():
        previous = run(0, reference)
    out = run(SEGMENT, trace)
    report = {"reward_max_error": (previous[9] - out[9]).abs().max()}
    for key in ("actions", "states"):
        report[key + "_max_error"] = (
            (torch.stack(reference[key]) - torch.stack(trace[key]).detach()).abs().max()
        )
    report["regularizer_grad_ratio"] = gradient_ratio(
        upper * out[1] + flat * out[2], out[0], policy.actor.parameters()
    )
    returns = segment_returns(*trace["trajectory"], config.gamma)
    report["cross_boundary_grad"] = torch.autograd.grad(returns[1].sum(), delta)[0].norm()
    return {"segment_check/" + k: v.detach() for k, v in report.items()}
