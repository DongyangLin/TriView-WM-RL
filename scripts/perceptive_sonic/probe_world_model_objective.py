# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Read-only split of Actor reward vs terminal-Critic input gradients."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rsl_rl'))
import torch
from profile_world_model_updates import restore
from rsl_rl.world_model_teacher.reference_context import ReferenceFrames
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.compact_model import height_features
from rsl_rl.world_model_teacher.state import unflatten_state
from rsl_rl.world_model_teacher.trainer import frozen_parameters


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--batch',type=int,default=64);p.add_argument('--horizon',type=int,default=32)
    args=p.parse_args();torch.set_num_threads(8);torch.manual_seed(1234)
    saved,task,model,policy,critic,replay=restore(args.checkpoint,'cuda:0')
    window,hist,envs=replay.sample_imagination(args.batch,args.horizon)
    xi=window['physics'][:,0].cuda();m=window['memory'][:,0].cuda();state=unflatten_state(window['state'][:,0].cuda())
    z=height_features(window['height'][:,0].cuda());provider=CompactInputProvider(task.layout,task.physics,xi)
    previous=task.layout.memory(hist['memory'])['previous_action']
    history=provider.proprio(unflatten_state(hist['state'].cuda()),previous.cuda(),physics=hist['physics'].cuda())
    ids=window['reference_id'][:,0].cuda();origins=window['reference_origin'][:,0].cuda();initial=window['context'][:,0].cuda()
    contexts=torch.empty(args.horizon+1,args.batch,887,device='cuda')
    for generation in ids[:,0].unique().tolist():
        entry=ReferenceFrames(**{k:v.cuda() for k,v in saved['runner_state']['reference_cache'][generation].items()})
        use=ids[:,0]==generation
        contexts[:,use]=entry.contexts(task.layout,ids[use,1],ids[use,2],origins[use],initial[use],args.horizon,5,task.analytic.ref_foot_indices)
    rewards=[];failures=[]
    with frozen_parameters(model,critic):
        for t in range(args.horizon):
            decision=policy(history,provider.motion_reference(state,contexts[t]),z,actor_proprio=provider.actor_proprio(state,m))
            prediction=model(state,z,decision.action,task.physics.normalize(xi))
            result=task.step(model,prediction,contexts[t],m,xi,decision.action,decision.residual)
            state,z,m=prediction.state,prediction.geometry,result.next_memory
            history=provider.append_history(history,provider.proprio(state,decision.action))
            rewards.append(result.total);failures.append(result.failure)
        R,D=torch.stack(rewards),torch.stack(failures);alive=torch.cumprod(1-D,0)
        before=torch.cat((torch.ones_like(alive[:1]),alive[:-1]),0)
        discount=.99**torch.arange(args.horizon,device='cuda')[:,None]
        reward_objective=(discount*before*R).sum(0).mean()
        terminal_value=critic(task.critic_features(state,z,contexts[-1],m,xi,provider))
        bootstrap_objective=(.99**args.horizon*alive[-1]*terminal_value).mean()
        parameters=list(policy.actor.parameters())
        gr=torch.autograd.grad(reward_objective,parameters,retain_graph=True,allow_unused=True)
        gv=torch.autograd.grad(bootstrap_objective,parameters,allow_unused=True)
    nr=sum(g.square().sum() for g in gr if g is not None).sqrt();nv=sum(g.square().sum() for g in gv if g is not None).sqrt()
    dot=sum((a*b).sum() for a,b in zip(gr,gv) if a is not None and b is not None)
    report={'checkpoint':str(args.checkpoint),'scope':'model-generated trajectories from saved real starts, deterministic policy inputs; not paired ground-truth value calibration; no optimizer step',
        'batch':args.batch,'horizon':args.horizon,'reward_return_mean':float(reward_objective.detach()),
        'terminal_bootstrap_mean':float(bootstrap_objective.detach()),'reward_actor_gradient_norm':float(nr),
        'bootstrap_actor_gradient_norm':float(nv),'gradient_ratio_bootstrap_over_reward':float(nv/nr.clamp_min(1e-12)),
        'gradient_cosine':float(dot/(nr*nv).clamp_min(1e-12)),
        'terminal_value_mean':float(terminal_value.detach().mean()),'terminal_value_max':float(terminal_value.detach().max()),
        'value_exceeds_task_upper_bound_fraction':float((terminal_value.detach()>24.000002).float().mean()),
        'predicted_reward_mean':float(R.detach().mean()),'mean_survival':float(alive[-1].detach().mean())}
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()
