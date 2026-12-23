# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Two-process synchronization with unequal local counts and conditional updates."""
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from triview.training.distributed import average_gradients, sample_weighted_loss, all_ranks_have
from triview.training.world_model import RunningNorm


def _worker(rank, rendezvous, output):
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2)
    try:
        data = torch.full((1 if rank==0 else 3,1),1. if rank==0 else 3.)
        norm = RunningNorm(1)
        norm.update(data)
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.SGD([parameter],lr=.01)
        loss = (parameter*data).square().mean()
        sample_weighted_loss(loss,len(data)).backward()
        average_gradients([parameter])
        torch.testing.assert_close(parameter.grad,torch.tensor(14.))
        optimizer.step()
        from triview.training.compact_trainer import weighted_rollout_loss

        # One rank has no flat steps. Discounted masses are 1 and 1.75.
        p = torch.nn.Parameter(torch.ones(4))
        valid = torch.tensor([[True], [bool(rank)], [bool(rank)]])
        starts = valid[0].sum()
        steps = valid.sum()
        fraction = torch.tensor(0. if rank == 0 else 2/3)
        ret, energy, aux, flat = p * (1 + 2 * rank)
        weighted_rollout_loss(ret + energy, energy, aux, flat, starts, steps, fraction, valid, .5).backward()
        average_gradients([p])
        torch.testing.assert_close(p.grad, torch.tensor([2., 6.25 / 2.75, 2.5, 3.]))
        p.grad = None
        ret, _, aux, flat = p * (1 + 2 * rank)
        weighted_rollout_loss(ret, None, aux, flat, starts, steps, fraction, valid, .5).backward()
        average_gradients([p])
        torch.testing.assert_close(p.grad, torch.tensor([2., 0., 2.5, 3.]))
        # Rank 0 only has step one. Recursive supervision skips it but shares
        # the four-step global denominator with the original WM objective.
        wm = torch.nn.Parameter(torch.ones(2))
        local = (wm[0] * valid.sum() + .25 * wm[1] * valid[1:].sum()) / steps
        sample_weighted_loss(local, steps).backward()
        average_gradients([wm])
        torch.testing.assert_close(wm.grad, torch.tensor([1., .125]))
        from triview.training.distributed import weight_branch_gradients
        sensor, dynamics = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
        ((sensor + dynamics) * (1 + 2 * rank)).sum().backward()
        # Rank 0 has no valid dynamics predictions, but has one valid sensor sample.
        weight_branch_gradients(((sensor,), (dynamics,)), torch.stack((steps, valid[1:].sum())))
        average_gradients((sensor, dynamics))
        torch.testing.assert_close(sensor.grad, torch.tensor([2.5]))
        torch.testing.assert_close(dynamics.grad, torch.tensor([3.]))
        from triview.sim.logging.v1 import global_episode_metrics

        totals = torch.tensor([[0., 1., 0.], [1., 1., 0.]]) if rank == 0 else torch.tensor(
            [[3., 0., 2.], [3., 3., 2.]])
        rates = global_episode_metrics(totals, ("real/success", "real/fall", "real/flat_success"))
        assert rates == {"global/success": .75, "global/fall": .25, "global/flat_success": 1.,
                         "global/episodes": 4., "global/flat_episodes": 2.}
        grouped = torch.tensor([[0., 1., 5.], [0., 1., 1.]]) if rank == 0 else torch.tensor(
            [[2., 0., 9.], [2., 1., 1.]])
        rates = global_episode_metrics(torch.cat((totals, grouped), 1), (
            "real/success", "real/fall", "real/flat_success", "sonic/success", "train/success", "train/episode_return",
        ))
        assert rates["global/sonic/episodes"] == 2 and rates["global/sonic/success"] == 1
        assert rates["global/train/success"] == .5 and rates["global/train/episode_return"] == 7
        assert not all_ranks_have(rank==0,'cpu')
        from triview.training.distributed import all_rank_flags, minibatch_weights
        from triview.training.distributed import average_flat_gradient
        from triview.training.dynamics_graph import DynamicsGraph

        layer = torch.nn.Linear(3, 2)
        graph = DynamicsGraph(layer, None)
        graph.gradients = tuple(torch.full_like(p, rank + 1.) for p in graph.parameters)
        graph._copy_gradients()
        layer.bias.grad.mul_(2.)
        average_flat_gradient(graph.flat_grad)
        torch.testing.assert_close(layer.weight.grad, torch.full_like(layer.weight, 1.5))
        torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 3.))
        layer.zero_grad(set_to_none=True)
        graph._copy_gradients()
        assert all(torch.equal(p.grad, torch.full_like(p, rank + 1.)) for p in graph.parameters)

        flags = torch.tensor([True, rank == 0, rank == 1, False])
        assert all_rank_flags(*flags) == [all_ranks_have(flag, 'cpu') for flag in flags]
        counts = torch.tensor([0, 1, 8, 0] if rank == 0 else [0, 3, 0, 9])
        skip, weights = minibatch_weights(counts)
        assert skip == [True, False, False, False]
        for count, weight in zip(counts, weights):
            expected = sample_weighted_loss(torch.ones(()), count)
            torch.testing.assert_close(weight, expected, atol=0, rtol=0)
        result={'mean':float(norm.mean),'var':float(norm.var),'count':float(norm.count),'parameter':float(parameter.detach())}
        Path(output,f'rank_{rank}.json').write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def test_two_rank_moments_gradients_and_collective_skip(tmp_path):
    mp.spawn(_worker,args=(str(tmp_path/'group'),str(tmp_path)),nprocs=2,join=True)
    results=[json.loads((tmp_path/f'rank_{rank}.json').read_text()) for rank in range(2)]
    assert results[0]==results[1]
    assert results[0]['mean']==2.5 and results[0]['var']==.75 and results[0]['count']==4
    torch.testing.assert_close(torch.tensor(results[0]['parameter']),torch.tensor(.86))
