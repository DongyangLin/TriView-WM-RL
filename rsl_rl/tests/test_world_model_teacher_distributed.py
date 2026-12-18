# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Two-process synchronization with unequal local counts and conditional updates."""
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rsl_rl.world_model_teacher.distributed import average_gradients, sample_weighted_loss, all_ranks_have
from rsl_rl.world_model_teacher.world_model import RunningNorm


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
        assert not all_ranks_have(rank==0,'cpu')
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
