"""Rank-local intervention pairs and globally weighted first-order WM updates."""

import torch
import torch.distributed as dist

from .distributed import active
from .v1_loss import response_errors, response_loss, sensor_response_prediction

GROUPS = ("linear", "angular", "joint")
WIDTHS = (3, 3, 29)


def directions(n, generator, device):
    return torch.randint(2, (n, 29), device=device, generator=generator).float() * 2 - 1


def calibrate(response, repeat, valid, floor=1.0e-5):
    def sums(values):
        safe = torch.where(valid[:, None], values.float(), 0.0)
        return torch.stack(
            [part.square().sum() / width for part, width in zip(safe.split(WIDTHS, -1), WIDTHS)]
        )

    stats = torch.cat((sums(response), sums(repeat), valid.sum()[None]))
    if active():
        dist.all_reduce(stats)
    if not stats[-1] or not torch.isfinite(stats).all():
        raise ValueError("No finite Newton calibration pairs")
    signal, noise = (stats[:-1] / stats[-1]).sqrt().chunk(2)
    return signal.maximum(noise).clamp_min(floor), noise


class PairReplay:
    """Separate partitions prevent an imbalance of source rates from changing the training mixture."""

    def __init__(self, device, seed, capacity=1024):
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.capacity = capacity
        self.steps = 0
        self.sizes = [0, 0]
        self.cursor = [0, 0]
        self.data = {}

    def partitions(self):
        n = self.capacity // 4
        return ((0, n), (n, self.capacity - n))

    @torch.no_grad()
    def add(self, pairs):
        if not self.data:
            self.data = {
                key: value.new_zeros(self.capacity, *value.shape[1:]) for key, value in pairs.items()
            }
        if pairs.keys() != self.data.keys():
            raise ValueError("Pair schema changed")
        for i, (offset, limit) in enumerate(self.partitions()):
            rows = (pairs["valid"] & (pairs["sonic"] == (i == 0))).nonzero().flatten()[-limit:]
            ids = offset + (torch.arange(len(rows), device=self.device) + self.cursor[i]) % limit
            for key, value in pairs.items():
                self.data[key][ids] = value[rows]
            self.cursor[i] = (self.cursor[i] + len(rows)) % limit
            self.sizes[i] = min(limit, self.sizes[i] + len(rows))

    def sample(self):
        slots, masks = [], []
        for size, count, (offset, _) in zip(self.sizes, (2, 6), self.partitions()):
            order = torch.randperm(max(1, size), device=self.device, generator=self.generator)
            seq = torch.arange(count, device=self.device)
            slots.append(offset + order[seq % len(order)])
            masks.append(seq < size)
        ids = torch.cat(slots)
        result = {k: v[ids] for k, v in self.data.items()}
        result["valid"] &= torch.cat(masks)
        return result

    def state_dict(self):
        return dict(
            steps=self.steps,
            sizes=self.sizes.copy(),
            cursor=self.cursor.copy(),
            rng=self.generator.get_state(),
            data={k: v.to("cpu", copy=True) for k, v in self.data.items()},
        )

    def load_state_dict(self, state):
        self.steps, self.sizes, self.cursor = state["steps"], state["sizes"].copy(), state["cursor"].copy()
        self.generator.set_state(state["rng"].cpu())
        self.data = {k: v.to(self.device, copy=True) for k, v in state["data"].items()}
        if any(len(x) != self.capacity for x in self.data.values()):
            raise ValueError("Incompatible response replay capacity")


def response_parameters(model, dual):
    yield tuple(model.dynamics.trunk.parameters()) + tuple(model.dynamics.increment.parameters())
    if dual:
        s = model.sensor
        yield tuple(p for m in (s.visual, s.posterior_head, s.prior_head, s.transition, s.proprio_head)
                    for p in m.parameters())


def local_response(model, task, pairs, scales):
    """Both local numerators and their gradients, without collectives or writes to .grad."""
    dual = "sensor_h" in pairs
    losses = [response_loss(model, task, pairs, scales)]
    if dual:
        losses.append(response_errors(*sensor_response_prediction(model.sensor, pairs), pairs, scales))
    rows = []
    for params, (loss, count, metrics) in zip(response_parameters(model, dual), losses, strict=True):
        rows.append((torch.stack((loss.detach(), count)), metrics, torch.autograd.grad(loss, params)))
    return rows


def merge_gradients(model, task, pairs, scales, weight, audit=False, *, graph=None, view=None):
    """Reuse the WM capture's parameter view. Each branch keeps its own global denominator."""
    if graph is None:
        rows = local_response(model, task, pairs, scales)
    else:
        keys = tuple(sorted(pairs))

        def evaluate(scale, *values):
            return local_response(view, task, dict(zip(keys, values)), scale)

        rows = graph(evaluate, scales, *(pairs[k] for k in keys))
    totals = torch.stack([row[0] for row in rows])
    world = 1
    if active():
        dist.all_reduce(totals)
        world = dist.get_world_size()
    result = {}
    params = response_parameters(model, len(rows) == 2)
    for prefix, group, stats, (_, metrics, grads) in zip(("response/", "sensor_response/"), params, totals, rows):
        result.update(_merge(group, grads, stats, dict(metrics), weight, world, audit, prefix))
    return result


def _merge(params, gradients, stats, metrics, weight, world, audit, prefix):
    scale = weight * world / stats[1].clamp_min(1)
    metrics.update(loss=stats[0] / stats[1].clamp_min(1), global_valid=stats[1])
    with torch.no_grad():
        weighted = torch._foreach_mul(gradients, scale)
        main = [p.grad for p in params]
        if audit:
            a, b = (torch.cat([x.flatten() for x in xs]) for xs in (main, weighted))
            if active():
                dist.all_reduce(a)
                dist.all_reduce(b)
            metrics["grad_ratio"] = b.norm() / a.norm().clamp_min(1.0e-12)
            metrics["grad_cosine"] = torch.nn.functional.cosine_similarity(a, b, dim=0)
        torch._foreach_add_(main, weighted)
    return {prefix + key: value for key, value in metrics.items()}
