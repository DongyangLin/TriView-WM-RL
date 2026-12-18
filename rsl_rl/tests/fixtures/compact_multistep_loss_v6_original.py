# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Pre-optimization v6 loss; numerical/gradient parity oracle, 2026-11-16."""
import torch
from torch.nn import functional as F
from rsl_rl.world_model_teacher.state import PhysicalState,local_state_difference

def compact_multistep_loss(model,task,batch):
    mask=batch.mask();count=mask.sum()
    if not mask.any():raise ValueError('No valid compact window')
    state=PhysicalState(*(v[:,0].detach() for v in batch.state));z=batch.geometry[:,0].detach();memory=batch.memory[:,0].detach()
    totals={key:z.new_zeros(()) for key in ('state_mse','height_mse','height_edge_mse','reward_mse','contact_bce','timer_mse')}
    scale=torch.maximum(model.increment_norm.std(),model.state_error_floor)
    labels=batch.rewards().detach()
    for t in range(mask.shape[1]):
        xi=batch.physics[:,t].detach()
        prediction=model(state,z,batch.action[:,t].detach(),task.physics.normalize(xi))
        mixed=task.step(model,prediction,batch.context[:,t].detach(),memory,xi,batch.action[:,t].detach(),batch.control[:,t].detach())
        target=PhysicalState(*(v[:,t].detach() for v in batch.next_state))
        errors={'state_mse':(local_state_difference(target,prediction.state)/scale).square().mean(-1),
          'height_mse':(prediction.geometry-batch.next_geometry[:,t].detach()).square().mean((-3,-2,-1)),
          'height_edge_mse':sum((torch.diff(prediction.geometry,dim=axis)-torch.diff(batch.next_geometry[:,t].detach(),dim=axis)).square().mean((-3,-2,-1)) for axis in (-2,-1)),
          'reward_mse':((mixed.learned_components-labels[:,t])/model.reward_norm.std().clamp_min(.001)).square().mean(-1),
          'contact_bce':F.binary_cross_entropy_with_logits(mixed.contact_logits,batch.auxiliary_target[:,t,:2].detach(),reduction='none').mean(-1),
          'timer_mse':((mixed.timers-batch.auxiliary_target[:,t,2:].detach())/model.timer_norm.std().clamp_min(.001)).square().mean(-1)}
        for key,value in errors.items():totals[key]+=torch.where(mask[:,t],value,0.).sum()
        state,z,memory=prediction.state,prediction.geometry,mixed.next_memory
    result={key:value/count for key,value in totals.items()}
    result['loss']=sum(result.values());result['valid_transitions']=count
    return result
