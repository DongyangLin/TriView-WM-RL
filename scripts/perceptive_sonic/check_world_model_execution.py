# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Bounded GPU numerical/gradient check; no simulator or training launch.

Uses saved real transitions and the official frozen SONIC. Small batches and
hidden layers deliberately test execution correctness, not training throughput.
"""
import argparse,copy,json,sys,time
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rsl_rl'))
import torch
from profile_world_model_updates import restore
from rsl_rl.world_model_teacher.compact_model import CompactModelConfig,CompactWorldModel
from rsl_rl.world_model_teacher.compact_loss import compact_multistep_loss
from rsl_rl.world_model_teacher.compact_trainer import CompactStart,compact_actor_critic_update
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.execution import configure_execution,CompactKernels
from rsl_rl.world_model_teacher import FrozenSonicBase,ResidualActor,ResidualActorConfig,WorldModelTeacherPolicy,ValueCritic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'logs/rsl_rl/world_model/teacher_f/teacher_f_v7_repair_ddp_g12_20261116/rank_0/model_2.pt')
    parser.add_argument('--output',type=Path,default=ROOT/'logs/runtime_checks/world_model_v8_execution.json')
    parser.add_argument('--backend',default='inductor');args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(138)
    saved,task,old_model,old_policy,old_critic,replay=restore(args.checkpoint,'cuda:0')
    task.critic_frame='source_xyyaw'
    model=CompactWorldModel(replace(old_model.config,hidden_dims=(32,32),reward_hidden_dims=(16,16))).cuda()
    for name in ('input_norm','increment_norm','geometry_norm','timer_norm','reward_norm','condition_norm'):
        getattr(model,name).load_state_dict(getattr(old_model,name).state_dict())
    del old_model,old_policy,old_critic
    with torch.no_grad():
        for head in (model.state_head,model.geometry_head,model.contact_head,model.timer_head,model.interaction_head[-1]):head.weight.normal_(std=.001)
    batch=replay.to_world_model_batch(replay.sample_windows(4,2),'cuda:0')
    reference=copy.deepcopy(model)
    report={'scope':__doc__,'checkpoint':str(args.checkpoint),'gpu':torch.cuda.get_device_name(),
        'batch':4,'wm_window':2,'horizon':2,'backend':args.backend,'rows':[]}
    def check(label,amp,compiled):
        configure_execution(amp,True)
        kernels=CompactKernels(model,task,enabled=compiled,backend=args.backend)
        model.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.perf_counter()
        loss=compact_multistep_loss(model,task,batch,kernels);loss['loss'].backward();torch.cuda.synchronize()
        grads=torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        assert torch.isfinite(grads).all() and grads.abs().max()>0
        print(f'[execution] {label} loss={float(loss["loss"].detach()):.6g} elapsed={time.perf_counter()-t:.2f}s',flush=True)
        return {'mode':label,'loss':float(loss['loss'].detach()),'gradient_norm':float(grads.norm()),
            'cold_seconds':time.perf_counter()-t},grads.detach().clone(),kernels
    eager,eg,_=check('eager_fp32','none',False);report['rows'].append(eager)
    fp32,cg,_=check('compiled_fp32','none',True);report['rows'].append(fp32)
    torch.testing.assert_close(torch.tensor(fp32['loss']),torch.tensor(eager['loss']),atol=2e-5,rtol=2e-4)
    torch.testing.assert_close(cg,eg,atol=3e-5,rtol=3e-3)
    bf16,bg,kernels=check('compiled_bf16','bf16',True);report['rows'].append(bf16)
    bf16['gradient_relative_l2_error']=float((bg-eg).norm()/eg.norm().clamp_min(1e-12))
    bf16['loss_relative_error']=abs(bf16['loss']-eager['loss'])/max(abs(eager['loss']),1e-12)
    assert bf16['loss_relative_error']<.05 and bf16['gradient_relative_l2_error']<.1
    state=type(batch.state)(*(v[:2,0].detach() for v in batch.state));xi=batch.physics[:2,0];c=batch.context[:2,0];m=batch.memory[:2,0];z=batch.geometry[:2,0]
    provider=CompactInputProvider(task.layout,task.physics,xi)
    policy=WorldModelTeacherPolicy(FrozenSonicBase(ROOT/'.cache/world_model_training/sonic_release_g1.pt'),ResidualActor(ResidualActorConfig(hidden_dims=(32,32)))).cuda()
    critic=ValueCritic(task.critic_features(state,z,c,m,xi,provider).shape[-1],hidden_dims=(32,)).cuda()
    before={k:v.clone() for k,v in policy.base.state_dict().items()}
    history=provider.proprio(state,task.layout.memory(m)['previous_action'])[:,None].expand(-1,10,-1).clone()
    start=CompactStart(state,z,m,history,xi)
    # Reference schedules for this bounded gradient test are repeated saved
    # contexts, not a quality or rollout calibration measurement.
    contexts=c[None].expand(3,-1,-1)
    t=time.perf_counter()
    values=compact_actor_critic_update(model,task,policy,critic,provider,start,contexts,
        torch.optim.Adam(policy.actor.parameters()),torch.optim.Adam(critic.parameters()),kernels=kernels)
    torch.cuda.synchronize()
    report['joint']={k:float(v) if torch.is_tensor(v) else v for k,v in values.items()}
    report['joint']['cold_seconds']=time.perf_counter()-t
    assert values['first_action_grad_norm']>0
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v,before[k]) for k,v in policy.base.state_dict().items())
    assert set(reference.state_dict())==set(model.state_dict())
    report['peak_allocated_bytes']=torch.cuda.max_memory_allocated();report['passed']=True
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
