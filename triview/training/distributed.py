# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Synchronous data-parallel WM training, with rank-local simulation/replay."""
import torch
import torch.distributed as dist


def active():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


@torch.no_grad()
def broadcast_modules(modules):
    if active():
        for module in modules:
            for tensor in (*module.parameters(), *module.buffers()):
                dist.broadcast(tensor, src=0)


@torch.no_grad()
def average_flat_gradient(flat):
    if active():
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())


@torch.no_grad()
def average_gradients(parameters):
    if not active():
        return
    parameters = [p for p in parameters if p.requires_grad]
    if not parameters:
        return
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters])
    average_flat_gradient(flat)
    # Graph replay writes into fixed gradient buffers. Preserve their identity.
    sources, destinations = [], []
    for parameter, vector in zip(parameters, flat.split([p.numel() for p in parameters])):
        if parameter.grad is None:
            parameter.grad = torch.empty_like(parameter)
        destinations.append(parameter.grad)
        sources.append(vector.view_as(parameter))
    torch._foreach_copy_(destinations, sources)


def all_rank_flags(*values):
    """Reduce several independent all-rank predicates with one host sync."""
    flags = torch.stack(values).to(torch.int32)
    if active():
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    return flags.bool().tolist()


def minibatch_weights(counts):
    """Compute global empty flags and rank weights for fixed critic partitions."""
    local = counts.float()
    total = local.clone()
    if active():
        dist.all_reduce(total)
        local = local * dist.get_world_size()
    return (total == 0).tolist(), local / total.clamp_min(1)


def all_ranks_have(value, device):
    if not active():
        return bool(value)
    # Avoid a blocking device-to-host copy before the collective.
    flag = torch.as_tensor(value, device=device).bool().to(torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


@torch.no_grad()
def global_moments(x):
    """Stable count-weighted moments, including unequal valid-row counts."""
    n = x.shape[0]
    mean = x.mean(0) if n else x.new_zeros(x.shape[-1])
    var = x.var(0, unbiased=False) if n else torch.zeros_like(mean)
    if not active():
        return n, mean, var
    total = torch.cat((mean*n, x.new_tensor([n])))
    dist.all_reduce(total)
    count = total[-1]
    if count == 0:
        return 0, mean, var
    global_mean = total[:-1]/count
    m2 = n*(var+(mean-global_mean).square())
    dist.all_reduce(m2)
    return count, global_mean, m2/count


def sample_weighted_loss(loss, count):
    """Compensate rank averaging when valid supervised row counts differ."""
    if not active():
        return loss
    local = torch.as_tensor(count,device=loss.device,dtype=loss.dtype)
    total = local.detach().clone()
    dist.all_reduce(total)
    return loss*(local*dist.get_world_size()/total.clamp_min(1))


@torch.no_grad()
def weight_branch_gradients(branches, counts):
    """Weight disjoint local means after backward, outside the captured WM graph."""
    if not active():
        return
    weights = sample_weighted_loss(torch.ones_like(counts, dtype=torch.float32), counts)
    for branch, weight in zip(branches, weights, strict=True):
        torch._foreach_mul_([p.grad for p in branch], weight)
