# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Bounded algorithm-only timing from a real small-run checkpoint.

No simulator, distributed workers or training job. Replays saved real windows
at production batch sizes; imagined starts repeat saved valid initial states.
This isolates compute and copies, not 8192-env physics/contact distributions.
"""
import argparse,json,sys,time
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rsl_rl'))
import torch
from rsl_rl.world_model_teacher import FrozenSonicBase,ResidualActor,ResidualActorConfig,WorldModelTeacherPolicy,ValueCritic
from rsl_rl.world_model_teacher.compact_model import CompactModelConfig,CompactWorldModel,height_features
from rsl_rl.world_model_teacher.compact_contract import CompactPhysics,ReferencePhysics,CompactLayout
from rsl_rl.world_model_teacher.compact_task import CompactTeacherTask,FailureConfig
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
from rsl_rl.world_model_teacher.compact_loss import update_compact_normalizers,compact_multistep_loss
from rsl_rl.world_model_teacher.compact_trainer import CompactStart,compact_actor_critic_update
from rsl_rl.world_model_teacher.hybrid_reward import HybridReward,AnalyticTermSpec
from rsl_rl.world_model_teacher.kinematics import DifferentiableKinematics
from rsl_rl.world_model_teacher.reward_contract import RewardInputLayout
from rsl_rl.world_model_teacher.state import unflatten_state


def restore(path,device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["metadata"].get("runner_version", 0) >= 9:
        raise ValueError(
            "This historical profiler requires a checkpoint with learned reward and height heads. "
            "Terrain-grounded Teacher F diagnostics use the native runner's iterations.jsonl."
        )
    modules = saved["modules"]
    s = modules["task"]
    extra=s['physics._extra_state'];values=[s['physics.'+k] for k in ('default_position','default_velocity','nominal_mass','nominal_com','joint_limits')]
    if isinstance(extra,dict):physics=ReferencePhysics(*values,extra['torso_id'])
    else:
        mass_ids,torso_id,shapes=extra;physics=CompactPhysics(*values,mass_ids,torso_id,shapes)
    _,joints,bodies=s['analytic.kinematics._extra_state']
    asset=json.loads((ROOT/'.cache/world_model_native_scene/current_g1_usd/asset_manifest.json').read_text())
    kin=DifferentiableKinematics(asset['urdf'],joints,bodies)
    a=s['analytic._extra_state']
    engine=HybridReward(RewardInputLayout(**a['layout']),kin,reference_body_names=tuple(bodies[i] for i in a['ref_to_robot']),
        terms=tuple(AnalyticTermSpec(**term) for term in a['terms']),step_dt=a['step_dt'],predicted_term_names=a['predicted_term_names'])
    t=s['_extra_state'];layout=CompactLayout(**t['layout'])
    task=CompactTeacherTask(layout,physics,engine,t['termination_weight'],FailureConfig(**t['failure']),t['contact_weights'],critic_frame=t.get('critic_frame','legacy_raw_world')).to(device)
    task.load_state_dict(s)
    model=CompactWorldModel(CompactModelConfig(**({'bounded_rewards':False,'physical_reward_gates':False}|saved['metadata']['dynamics_config']))).to(device);model.load_state_dict(modules['world_model'])
    policy=WorldModelTeacherPolicy(FrozenSonicBase(ROOT/'.cache/world_model_training/sonic_release_g1.pt'),ResidualActor(ResidualActorConfig())).to(device)
    policy.load_state_dict(modules['policy']);critic=ValueCritic(modules['critic']['norm.mean'].numel()).to(device);critic.load_state_dict(modules['critic'])
    saved['replay']['config'].setdefault('reference_schedule',False)
    saved['replay']['config'].setdefault('compact_context',False)
    replay=CompactReplay(CompactReplayConfig(**saved['replay']['config']),schema_id=saved['replay']['schema_id']);replay.load_state_dict(saved['replay'])
    if replay.config.compact_context:
        from rsl_rl.world_model_teacher.reference_context import ReferenceFrames
        entries={int(g):ReferenceFrames(**{k:v.to(device) for k,v in entry.items()})
            for g,entry in saved['runner_state']['reference_cache'].items()}
        storage=saved['metadata']['replay_storage']
        def resolve(identity,origin,seed):
            identity=identity.to(device);origin=origin.to(device);seed=seed.to(device)
            result=torch.empty(len(identity),layout.context_dim,device=device)
            for generation in identity[:,0].unique().tolist():
                ids=(identity[:,0]==generation).nonzero(as_tuple=True)[0]
                result[ids]=entries[generation].contexts(layout,identity[ids,1],identity[ids,2],origin[ids],seed[ids],
                    0,storage['reference_frame_skips'],storage['foot_ids'])[0]
            return result
        replay.context_resolver=resolve
    return saved,task,model,policy,critic,replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'logs/rsl_rl/world_model/teacher_f/teacher_f_tb_aligned_allterrains_g12_20261116/rank_0/model_2.pt')
    p.add_argument('--output',type=Path,default=ROOT/'logs/runtime_checks/world_model_update_profile.json')
    p.add_argument('--wm-batch',type=int,default=1024);p.add_argument('--pi-batch',type=int,default=2048)
    p.add_argument('--wm-updates',type=int,default=10);p.add_argument('--horizon',type=int,default=32)
    p.add_argument('--amp',choices=('none','bf16'),default='none')
    p.add_argument('--compile',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--tf32',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--new-wm-batch',type=int,default=8192);p.add_argument('--threads',type=int,default=1)
    args=p.parse_args();torch.set_num_threads(args.threads);torch.manual_seed(42)
    saved,task,model,policy,critic,replay=restore(args.checkpoint,'cuda:0')
    from rsl_rl.world_model_teacher.execution import configure_execution,CompactKernels
    configure_execution(args.amp,args.tf32);kernels=CompactKernels(model,task,enabled=args.compile)
    opt=torch.optim.Adam(model.parameters(),lr=.0002);aopt=torch.optim.Adam(policy.actor.parameters(),lr=.0002);vopt=torch.optim.Adam(critic.parameters(),lr=.0002)
    report={'scope':__doc__,'checkpoint':str(args.checkpoint),'gpu':torch.cuda.get_device_name(0),'threads':args.threads,
        'tf32':torch.backends.cuda.matmul.allow_tf32,'amp':args.amp,'compiled':args.compile,'wm_batch':args.wm_batch,'pi_batch':args.pi_batch,
        'horizon':args.horizon,'distributed':False,'wm_updates':[],'actor_critic':[]}
    counts={'fk':0}
    def count(*_):counts['fk']+=1
    hook=None if args.compile else task.analytic.kinematics.register_forward_hook(count)
    def measure(fn):
        torch.cuda.synchronize();t=time.perf_counter();value=fn();torch.cuda.synchronize()
        return value,time.perf_counter()-t
    def wm_update(batch_size):
        counts['fk']=0;times={}
        window,times['sample_cpu']=measure(lambda:replay.sample_windows(batch_size,8))
        batch,times['copy_and_batch']=measure(lambda:replay.to_world_model_batch(window,'cuda:0'))
        if saved['metadata']['runner_version']<7:
            _,times['normalizers']=measure(lambda:update_compact_normalizers(model,task,batch))
        else:times['normalizers']=0. # v7 observes them once in real collect
        opt.zero_grad(set_to_none=True)
        losses,times['forward_loss']=measure(lambda:compact_multistep_loss(model,task,batch,kernels))
        _,times['backward']=measure(lambda:losses['loss'].backward())
        gradient=[None]
        def step():
            gradient[0]=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(gradient[0]):raise FloatingPointError('Nonfinite WM diagnostic gradient')
            opt.step()
        _,times['optimizer']=measure(step)
        times['total']=sum(times.values());times['fk_calls']=None if args.compile else counts['fk'];times['loss']=float(losses['loss'].detach())
        times['gradient_norm']=float(gradient[0])
        model.zero_grad(set_to_none=True);return times
    # Warm kernels/optimizer allocation before the measured WM updates.
    wm_update(args.wm_batch)
    for i in range(args.wm_updates):
        row=wm_update(args.wm_batch);report['wm_updates'].append(row);print('wm',i,row,flush=True)
    # Repeated saved real starting states retain the actual asset/reference/DR
    # inputs without claiming an H32 trajectory existed in the short fixture.
    window=replay.sample_windows(args.pi_batch,1)
    state=unflatten_state(window['state'][:,0].cuda());z=height_features(window['height'][:,0].cuda())
    xi=window['physics'][:,0].cuda();memory=window['memory'][:,0].cuda();context=replay.resolved_context(window,'cuda:0')[:,0]
    provider=CompactInputProvider(task.layout,task.physics,xi)
    frame=provider.proprio(state,task.layout.memory(memory)['previous_action']);history=frame[:,None].expand(-1,10,-1).clone()
    start=CompactStart(state,z,memory,history,xi);contexts=context[None].expand(args.horizon+1,-1,-1)
    for i in range(3):
        timings={};counts['fk']=0
        values=compact_actor_critic_update(model,task,policy,critic,provider,start,contexts,aopt,vopt,timings=timings,kernels=kernels)
        timings['total']=sum(timings.values());timings['fk_calls']=None if args.compile else counts['fk'];timings['actor_loss']=float(values['actor_loss'])
        print('actor',i,timings,flush=True)
        if i:report['actor_critic'].append(timings)
    if args.new_wm_batch:
        report['requested_batch_probe']={'batch':args.new_wm_batch,**wm_update(args.new_wm_batch)}
    if hook is not None:hook.remove()
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('report',args.output,flush=True)


if __name__=='__main__':main()
