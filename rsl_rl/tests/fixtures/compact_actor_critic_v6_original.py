# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Pre-optimization v6 Actor/Critic update; gradient parity oracle."""
import torch
from rsl_rl.world_model_teacher.state import PhysicalState
from rsl_rl.world_model_teacher.trainer import frozen_parameters,td_lambda_targets,ImaginedUpdateConfig
from rsl_rl.world_model_teacher.distributed import average_gradients

def compact_actor_critic_update(model,task,policy,critic,provider,start,contexts,actor_optimizer,critic_optimizer,config=ImaginedUpdateConfig(),*,timings=None):
    # Opt-in synchronized profiling only; normal training introduces no extra
    # CUDA synchronization. Mirrors the reference repository's PROFILE splits.
    import time
    clock=[0.]
    def mark(name=None):
        if timings is None:return
        if start.geometry.is_cuda:torch.cuda.synchronize(start.geometry.device)
        now=time.perf_counter()
        if name is not None:timings[name]=now-clock[0]
        clock[0]=now
    mark()
    state=PhysicalState(*(v.detach() for v in start.state));z=start.geometry.detach();m=start.memory.detach();history=start.history.detach()
    xi=start.physics.detach();normalized=task.physics.normalize(xi);contexts=contexts.detach();H=len(contexts)-1
    if H<1:raise ValueError('Imagined rollout needs H+1 external contexts')
    features=[];rewards=[];failures=[];actions=[]
    model.zero_grad(set_to_none=True);critic.zero_grad(set_to_none=True)
    with frozen_parameters(model,critic):
        for t in range(H):
            features.append(task.critic_features(state,z,contexts[t],m,xi,provider))
            reference=provider.motion_reference(state,contexts[t])
            decision=policy(history,reference,z,actor_proprio=provider.actor_proprio(state,m))
            decision.action.retain_grad();actions.append(decision.action)
            prediction=model(state,z,decision.action,normalized)
            result=task.step(model,prediction,contexts[t],m,xi,decision.action,decision.residual)
            state,z,m=prediction.state,prediction.geometry,result.next_memory
            history=provider.append_history(history,provider.proprio(state,decision.action))
            rewards.append(result.total);failures.append(result.failure)
        features.append(task.critic_features(state,z,contexts[-1],m,xi,provider))
        R,D=torch.stack(rewards),torch.stack(failures)
        alive=torch.cumprod(1-D,0);before=torch.cat((torch.ones_like(alive[:1]),alive[:-1]),0)
        discount=config.gamma**torch.arange(H,device=z.device,dtype=z.dtype)[:,None]
        J=(discount*before*R).sum(0)+config.gamma**H*alive[-1]*critic(features[-1])
        loss=-J.mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite compact Actor objective')
        mark('actor_forward')
        actor_optimizer.zero_grad(set_to_none=True);loss.backward()
        mark('actor_backward')
        parameters=[p for p in policy.parameters() if p.requires_grad]
        average_gradients(parameters)
        norm=torch.nn.utils.clip_grad_norm_(parameters,config.max_grad_norm)
        torch.nn.utils.clip_grad_value_(parameters,.1)
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite compact Actor gradient')
        first_gradient=actions[0].grad.detach().norm();actor_optimizer.step()
        mark('actor_optimizer')
    X=torch.stack([x.detach() for x in features]);critic.norm.update(X)
    with torch.no_grad():targets=td_lambda_targets(R.detach(),D.detach(),critic(X),config.gamma,config.lam)
    inputs,labels=X[:-1].flatten(0,1),targets.flatten();value_losses=[]
    mark('critic_features_and_targets')
    for _ in range(config.critic_epochs):
        order=torch.randperm(len(labels),device=z.device)
        for ids in torch.tensor_split(order,min(config.critic_minibatches,len(labels))):
            value_loss=(critic(inputs[ids])-labels[ids]).square().mean()
            critic_optimizer.zero_grad(set_to_none=True);value_loss.backward();average_gradients(critic.parameters())
            value_norm=torch.nn.utils.clip_grad_norm_(critic.parameters(),config.max_grad_norm)
            if not torch.isfinite(value_norm):raise FloatingPointError('Nonfinite compact Critic gradient')
            critic_optimizer.step();value_losses.append(value_loss.detach())
    mark('critic_updates')
    return {'actor_loss':loss.detach(),'critic_loss':torch.stack(value_losses).mean(),'actor_grad_norm':norm.detach(),
        'first_action_grad_norm':first_gradient,'mean_survival':alive[-1].detach().mean(),
        'mean_imagined_reward':R.detach().mean(),'critic_samples':len(labels)}
