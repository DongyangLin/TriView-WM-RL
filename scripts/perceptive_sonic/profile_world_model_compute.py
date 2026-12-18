# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Bounded shape-matched microbenchmarks; no simulator or training job started."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'rsl_rl'))
import torch
from rsl_rl.world_model_teacher import WorldModelReplay, ReplayConfig


def dense_sample(replay,batch_size,horizon,history_length=10):
    """Previous dense-candidate algorithm, including redundant clone traffic."""
    def old_windows(starts,envs,length):
        return {k:v.clone() for k,v in replay.windows(starts,envs,length).items()}
    for _ in range(8):
        count=max(batch_size*2,32)
        starts=torch.randint(replay.size-horizon,(count,))
        envs=torch.randint(replay.config.num_envs,(count,))
        window=old_windows(starts,envs,horizon+1)
        good=window['valid'].all(-1)&~window['episode_end'][:,:horizon].any(-1)&window['continuation'][:,:horizon].all(-1)
        steps=window['episode_step'][:,0]
        back=torch.minimum(torch.arange(history_length-1,-1,-1)[None],steps[:,None])
        rows=(replay.ptr-replay.size+starts[:,None]-back)%replay.config.steps
        indices=envs[:,None].expand_as(rows)
        good&=(back<=starts[:,None]).all(-1)
        good&=(replay.data['episode_id'][rows,indices]==window['episode_id'][:,:1]).all(-1)
        good&=(replay.data['episode_step'][rows,indices]==steps[:,None]-back).all(-1)
        good&=replay.data['valid'][rows,indices].all(-1)
        eligible=good.nonzero(as_tuple=True)[0]
        if eligible.numel():
            choice=eligible[torch.randint(eligible.numel(),(batch_size,))]
            starts,envs=starts[choice],envs[choice]
            result=old_windows(starts,envs,horizon+1)
            old_windows(starts,envs,1)
            history={k:v.clone() for k,v in replay.history(starts,envs,history_length).items()}
            return result,history,envs
    raise RuntimeError('No eligible benchmark starts')


def replay_bench(args):
    torch.set_num_threads(1)
    cfg=ReplayConfig(64,8192,(16,16),3771,2728,tuple(f'r{i}' for i in range(28)),32*1024**3,device='cpu')
    replay=WorldModelReplay(cfg,schema_id='shape-only-performance')
    for value in replay.data.values():
        value.zero_()
    replay.data['valid'].fill_(True)
    replay.data['continuation'].fill_(True)
    replay.data['episode_step'].copy_(torch.arange(64)[:,None]+500)
    replay.data['state'][:,:,0].copy_(torch.arange(64)[:,None])
    replay.size=64
    records=[]
    for threads,kind in ((1,'previous_dense'),(1,'metadata_first'),(8,'metadata_first')):
        torch.set_num_threads(threads)
        samples=[]
        for _ in range(args.repeats):
            gc.collect();torch.manual_seed(42)
            start=time.perf_counter()
            out=(dense_sample(replay,2048,32) if kind=='previous_dense' else replay.sample_imagination(2048,32))
            samples.append(time.perf_counter()-start)
            checksum=float(out[0]['state'][:,0,0].sum())
            del out
        records.append({'algorithm':kind,'threads':threads,'seconds':samples,'median_seconds':statistics.median(samples),'start_checksum':checksum})
    return {'scope':'CPU sampling only; synthetic values, exact production tensor layout','replay_bytes':replay.allocated_bytes,'actor_batch_per_rank':2048,'horizon':32,'results':records}


class MLP(torch.nn.Module):
    def __init__(self,inp,heads):
        super().__init__()
        from rsl_rl.world_model_teacher.world_model import mlp
        self.trunk=mlp(inp,[2048]*3,1,torch.nn.SiLU,True)[:-1]
        self.heads=torch.nn.ModuleList([torch.nn.Linear(2048,width) for width in heads])
    def forward(self,x):
        h=self.trunk(x)
        return tuple(head(h).float() for head in self.heads)


def network_bench(args):
    torch.set_num_threads(8)
    records=[]
    for name,inp,heads in (('reference_wm',133,[70]),('ported_wm',6893,[70,256,11,1,2728])):
        for precision,compiled in (('fp32',False),('tf32',False),('bf16',False),('bf16',True)):
            torch.backends.cuda.matmul.allow_tf32=precision!='fp32'
            torch.backends.cudnn.allow_tf32=True
            torch.manual_seed(4)
            net=MLP(inp,heads).cuda()
            run=torch.compile(net) if compiled else net
            x=torch.randn(1024,inp,device='cuda',requires_grad=True)
            def iteration():
                net.zero_grad(set_to_none=True);x.grad=None
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                    ys=run(x)
                sum(y.square().mean() for y in ys).backward()
            for _ in range(3): iteration()
            torch.cuda.synchronize();t=time.perf_counter()
            for _ in range(10):iteration()
            torch.cuda.synchronize()
            records.append({'model':name,'precision':precision,'compiled':compiled,'milliseconds_per_forward_backward':1000*(time.perf_counter()-t)/10,'parameters':sum(p.numel() for p in net.parameters())})
            del net,run,x;gc.collect();torch.cuda.empty_cache()
    return {'scope':'MLP-only forward/backward at batch1024; no FK/rewards/simulation/NCCL','gpu':torch.cuda.get_device_name(0),'results':records}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('replay','network'),required=True)
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=replay_bench(args) if args.mode=='replay' else network_bench(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
