# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Read-only v6 checkpoint audit against its saved real transitions.

No simulator, optimizer step or training resume. Saved replay was used during
training, so these are calibration/rollout checks, not held-out validation.
"""
import argparse,json,sys
from dataclasses import replace,asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rsl_rl'))
import torch
from profile_world_model_updates import restore
from rsl_rl.world_model_teacher.state import PhysicalState,unflatten_state,local_state_difference
from rsl_rl.world_model_teacher.compact_model import CompactPrediction,CompactEventPrediction,COMPACT_LEARNED_TERMS
from rsl_rl.world_model_teacher.compact_loss import compact_multistep_loss


def stats(value):
    value=value.detach().float().flatten()
    return {'n':value.numel(),'mean':float(value.mean()),'rmse':float(value.square().mean().sqrt()),
        'p50':float(value.quantile(.5)),'p95':float(value.quantile(.95)),
        'abs_p50':float(value.abs().quantile(.5)),'abs_p95':float(value.abs().quantile(.95)),
        'min':float(value.min()),'max':float(value.max())} if value.numel() else {'n':0}


def sampling_audit(replay,horizon):
    N=replay.config.num_envs;device=replay.data['valid'].device
    envs=torch.arange(N,device=device);back0=torch.arange(9,-1,-1,device=device)
    total_history=total_reference=total_current=0
    for age in range(replay.size):
        start=torch.full((N,),age,device=device,dtype=torch.long)
        first=replay.windows(start,envs,1,fields=())
        step=first['episode_step'][:,0];back=torch.minimum(back0[None],step[:,None])
        rows=(replay.ptr-replay.size+start[:,None]-back)%replay.config.steps
        ids=envs[:,None].expand_as(rows)
        history=(back<=age).all(-1)&first['valid'][:,0]
        history &= (replay.data['episode_id'][rows,ids]==first['episode_id'][:,:1]).all(-1)
        history &= (replay.data['episode_step'][rows,ids]==step[:,None]-back).all(-1)
        history &= replay.data['valid'][rows,ids].all(-1)
        row=(replay.ptr-replay.size+age)%replay.config.steps
        ref_ok=replay.data['memory'][row,:,-1]>horizon
        total_history+=int(history.sum());total_reference+=int((history&ref_ok).sum())
        if age<replay.size-horizon:
            future=replay.windows(start,envs,horizon+1,fields=())
            good=history & future['valid'].all(-1)&~future['episode_end'][:,:horizon].any(-1)&future['continuation'][:,:horizon].all(-1)
            total_current+=int(good.sum())
    batches=[]
    for _ in range(3):
        try:
            window,_,ids=replay.sample_imagination(2048,horizon)
            keys=torch.stack((ids,window['episode_id'][:,0],window['episode_step'][:,0]),-1)
            batches.append({'batch':2048,'unique_start_count':len(torch.unique(keys,dim=0))})
        except ValueError as error:batches.append({'error':str(error)})
    return {'history_valid_starts':total_history,'reference_length_eligible_starts':total_reference,
        'legacy_future_survival_eligible_starts':total_current,'actual_sample_batches':batches,
        'sampling_mode':'independent_exogenous_v7' if replay.config.reference_schedule else 'legacy_future_window_v6',
        'reference_length_comparison':'same valid history plus raw motion remaining>H; excludes future real survival as a criterion'}


def component_report(predicted,target,names,ranges=None):
    report={}
    for i,name in enumerate(names):
        p=predicted[...,i]
        positive=name in ('foot_stance_support','foot_swept_clearance_gaussian')
        low,high=(ranges or {}).get(name,[0.,.04] if positive else [None,0.])
        violations=torch.zeros_like(p,dtype=torch.bool)
        if low is not None:violations|=p<low-1e-6
        if high is not None:violations|=p>high+1e-6
        report[name]={'predicted':stats(p),
            'physical_range':[low,high],
            'range_violation_fraction':float(violations.float().mean())}
        if target is not None:
            y=target[...,i];report[name].update(true=stats(y),error=stats(p-y),mae=float((p-y).abs().mean()))
            projected=p.clamp(min=low,max=high) if low is not None else p.clamp(max=high)
            report[name]['physical_projection_mse_gain']=float((p-y).square().mean()-(projected-y).square().mean())
    return report


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--batch',type=int,default=512)
    p.add_argument('--horizon',type=int,default=32);p.add_argument('--seed',type=int,default=47)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validation-replay',type=Path,help='Independent, never-fitted real labels instead of the checkpoint training replay')
    p.add_argument('--apply-finite-cost-bounds',action='store_true',help='Read-only sensitivity probe: apply known finite cost caps to an existing bounded head without refitting')
    args=p.parse_args();torch.set_num_threads(8);torch.manual_seed(args.seed)
    saved,task,model,policy,critic,replay=restore(args.checkpoint,'cuda:0')
    validation_metadata=None
    if args.validation_replay:
        from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
        validation=torch.load(args.validation_replay,map_location='cpu',weights_only=True)
        config=validation['replay']['config'];config.setdefault('compact_context',False);replay=CompactReplay(CompactReplayConfig(**config),schema_id=validation['replay']['schema_id'])
        replay.load_state_dict(validation['replay']);validation_metadata=validation['metadata']
    if args.apply_finite_cost_bounds:
        if not validation_metadata or not model.config.bounded_rewards:raise ValueError('This probe needs a bounded head and independent real reward ranges')
        ranges=validation_metadata['reward_component_ranges']
        caps=tuple(-ranges[n][0] if ranges[n][0] is not None and n not in ('foot_stance_support','foot_swept_clearance_gaussian') else None for n in task.learned_names)
        model.config=replace(model.config,negative_reward_caps=caps,
            touchdown_disabled_terrain_indices=tuple(validation_metadata.get('touchdown_disabled_terrain_indices',model.config.touchdown_disabled_terrain_indices)))
    window=replay.sample_windows(args.batch,args.horizon)
    batch=replay.to_world_model_batch(window,'cuda:0');mask=batch.mask()
    names=task.learned_names;labels=batch.rewards();B,K=mask.shape
    flat=lambda x:x.flatten(0,1)
    state=PhysicalState(*(flat(v) for v in batch.state));following=PhysicalState(*(flat(v) for v in batch.next_state))
    xi=flat(batch.physics);context=flat(batch.context);memory=flat(batch.memory);action=flat(batch.action);control=flat(batch.control)
    z=flat(batch.geometry);z1=flat(batch.next_geometry);gt=flat(batch.auxiliary_target)
    prediction=model(state,z,action,task.physics.normalize(xi));events=model.events(prediction,task.layout.memory(memory)['foot_timers'].flatten(-2))
    condition=task.condition(prediction.state,task.bodies(prediction.state,xi),context,memory,events,None)
    rewards=model.interaction_rewards(prediction,condition);valid=mask.flatten()
    gt_event=CompactEventPrediction(gt[...,:2],torch.zeros_like(gt[...,:2]),gt[...,2:])
    oracle_condition=task.condition(following,task.bodies(following,xi),context,memory,gt_event,None)
    conditioned=model.interaction_rewards(prediction,oracle_condition)
    total_labels=flat(batch.reward_components);learned_indices=[batch.reward_names.index(n) for n in names]
    class Oracle:
        def events(self,prediction,previous_timers):return gt_event
        def interaction_rewards(self,prediction,condition):return total_labels[:,learned_indices]
    mixed=task.step(Oracle(),CompactPrediction(following,z1,prediction.hidden),context,memory,xi,action,control,smooth=False)
    indices=[batch.reward_names.index(n) for n in task.analytic_names]
    analytic_error=(mixed.analytic_components-total_labels[:,indices])[valid]
    normalizers={name:{'count':float(norm.count),'std':stats(norm.std())} for name,norm in
        [('input',model.input_norm),('increment',model.increment_norm),('reward',model.reward_norm),('condition',model.condition_norm)]}
    ranges=validation_metadata.get('reward_component_ranges') if validation_metadata else None
    report={'checkpoint':str(args.checkpoint),'iteration':saved['iteration'],'scope':__doc__,
        'replay_size':replay.size,'replay_envs':replay.config.num_envs,'seed':args.seed,'normalizers':normalizers,
        'teacher_forced_reward_components':component_report(rewards[valid],flat(labels)[valid],names,ranges),
        'perfect_next_state_and_events_reward_components':component_report(conditioned[valid],flat(labels)[valid],names,ranges),
        'analytic_oracle_errors':{name:stats(analytic_error[:,i]) for i,name in enumerate(task.analytic_names)},
        'oracle_total_error':stats((mixed.total-total_labels.sum(-1))[valid]),
        'true_reward_max':float(total_labels.sum(-1)[valid].max()),'theoretical_upper_bound':.24000002,
        'validation_replay':str(args.validation_replay) if args.validation_replay else None,'validation_metadata':validation_metadata,
        'model_config_evaluated':asdict(model.config),'finite_cost_bounds_sensitivity_only':args.apply_finite_cost_bounds,
        'rollout':{},'action_sweep':{}}
    ref=task.layout.context(flat(batch.context))['reference_contact']
    no_stance=(ref[...,0]*ref[...,1]).sum(-1)<=1e-6
    disabled=torch.zeros_like(no_stance)
    if model.config.swept_disabled_terrain_indices:
        terrain=task.layout.context(flat(batch.context))['terrain'][...,1:]
        disabled=terrain[...,list(model.config.swept_disabled_terrain_indices)].sum(-1)>.5
    report['logical_constraint_checks']={
        'no_reference_stance_count':int((no_stance&valid).sum()),
        'support_nonzero_without_reference_stance':int(((rewards[...,names.index('foot_stance_support')].abs()>1e-6)&no_stance&valid).sum()),
        'swept_disabled_terrain_count':int((disabled&valid).sum()),
        'swept_nonzero_on_disabled_terrain':int(((rewards[...,names.index('foot_swept_clearance_gaussian')].abs()>1e-6)&disabled&valid).sum())}
    td_disabled=torch.zeros_like(no_stance)
    td_indices=validation_metadata.get('touchdown_disabled_terrain_indices',model.config.touchdown_disabled_terrain_indices) if validation_metadata else model.config.touchdown_disabled_terrain_indices
    if td_indices:
        terrain=task.layout.context(flat(batch.context))['terrain'][...,1:]
        td_disabled=terrain[...,list(td_indices)].sum(-1)>.5
    report['logical_constraint_checks'].update(touchdown_disabled_terrain_count=int((td_disabled&valid).sum()),
        touchdown_nonzero_on_disabled_terrain=int(((rewards[...,names.index('unsupported_touchdown')].abs()>1e-6)&td_disabled&valid).sum()))
    previous=labels[:,:-1];truth=labels[:,1:];use=mask[:,1:]
    teacher=rewards.reshape(B,K,-1)[:,1:]
    report['one_step_vs_persistence']={name:{'model_error':stats((teacher-truth)[...,i][use]),
        'persistence_error':stats((previous-truth)[...,i][use])} for i,name in enumerate(names)}
    # Open-loop real executed actions, predicted state/HM/task memory only.
    state=PhysicalState(*(v[:,0] for v in batch.state));z=batch.geometry[:,0];m=batch.memory[:,0]
    for t in range(K):
        xi=batch.physics[:,t];prediction=model(state,z,batch.action[:,t],task.physics.normalize(xi))
        result=task.step(model,prediction,batch.context[:,t],m,xi,batch.action[:,t],batch.control[:,t])
        if t+1 in (1,2,4,8,16,32):
            use=mask[:,t];true=PhysicalState(*(v[:,t] for v in batch.next_state))
            error=local_state_difference(true,prediction.state)
            report['rollout'][str(t+1)]={'valid':int(use.sum()),
                'root_position_error_m':stats(error[use,:3].norm(dim=-1)),
                'rotation_error_rad':stats(error[use,3:6].norm(dim=-1)),
                'joint_position_error_rad':stats(error[use,12:41]),'joint_velocity_error_rad_s':stats(error[use,41:]),
                'hm_error_m':stats((prediction.geometry-batch.next_geometry[:,t])[use]),
                'hm_outside_real_clip_fraction':float(((prediction.geometry[use]<-1)|(prediction.geometry[use]>5)).float().mean()) if use.any() else None,
                'predicted_total':stats(result.total[use]),'true_total':stats(batch.reward_components[:,t].sum(-1)[use]),
                'reward_error':stats((result.total-batch.reward_components[:,t].sum(-1))[use]),
                'reward_components':component_report(result.learned_components[use],labels[:,t][use],names,ranges) if use.any() else {}}
            print('horizon',t+1,'valid',int(use.sum()),flush=True)
        state,z,m=prediction.state,prediction.geometry,result.next_memory
    # Counterfactual model extrapolation, no claim of ground-truth reward for
    # changed actions. Same real initial rows, fixed random direction per row.
    state=PhysicalState(*(v[:,0] for v in batch.state));z=batch.geometry[:,0];m=batch.memory[:,0];xi=batch.physics[:,0]
    a0=batch.action[:,0];direction=torch.randn_like(a0);use=mask[:,0]
    for amplitude in (0.,.1,.5,1.,2.,4.,8.):
        action=a0+amplitude*direction
        pred=model(state,z,action,task.physics.normalize(xi))
        out=task.step(model,pred,batch.context[:,0],m,xi,action,batch.control[:,0]+amplitude*direction)
        report['action_sweep'][str(amplitude)]={'action':stats(action[use]),'predicted_total':stats(out.total[use]),
            'exceeds_total_upper_bound_fraction':float((out.total[use]>.24000002).float().mean()),
            'components':component_report(out.learned_components[use],None,names,ranges)}
    report['actor_start_sampling']=sampling_audit(replay,args.horizon)
    # Different units/normalization can conceal perception under-training.
    # Measure, rather than infer importance from the scalar loss values alone.
    if args.validation_replay:
        report['scope']='Independent new real transition calibration; no fitting or optimizer step; only read stored policy-generated trajectories.'
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
        print('saved heldout calibration',args.output,flush=True)
        return
    with torch.enable_grad():
        probe=replay.to_world_model_batch(replay.sample_windows(128,8),'cuda:0')
        losses=compact_multistep_loss(model,task,probe);parameters=list(model.trunk.parameters())
        gradients={}
        for key,value in losses.items():
            if key in ('loss','valid_transitions'):continue
            grad=torch.autograd.grad(value,parameters,retain_graph=True,allow_unused=True)
            gradients[key]={'loss':float(value.detach()),'trunk_gradient_norm':float(sum(g.square().sum() for g in grad if g is not None).sqrt())}
        report['single_minibatch_loss_gradient_probe']=gradients
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('saved',args.output,flush=True)


if __name__=='__main__':main()
