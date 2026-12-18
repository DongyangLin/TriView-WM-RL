# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
"""Source loss/critic parity, lossless replay seeds and compiled gradients."""
import copy
import torch
import pytest
from test_world_model_teacher_hybrid_reward import fixture
from test_world_model_teacher_compact import setup,Base
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.compact_model import CompactWorldModel,CompactModelConfig
from rsl_rl.world_model_teacher.compact_loss import CompactBatch,compact_multistep_loss
from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
from rsl_rl.world_model_teacher.compact_contract import CompactLayout,CONTEXT_SHAPES
from rsl_rl.world_model_teacher.reference_context import ReferenceFrames,context_seed
from rsl_rl.world_model_teacher.state import PhysicalState
from rsl_rl.world_model_teacher.rotations import quat_to_mat,yaw_mat,so3_exp
from rsl_rl.world_model_teacher.execution import CompactKernels,configure_execution
from rsl_rl.world_model_teacher import ValueCritic,ResidualActor,ResidualActorConfig,WorldModelTeacherPolicy
from rsl_rl.world_model_teacher.compact_trainer import CompactStart,compact_actor_critic_update


def test_critic_matches_source_reanchoring_and_separates_translation(fixture):
    task,state,xi,c,m=setup(fixture);provider=CompactInputProvider(task.layout,task.physics,xi)
    state=state._replace(rotation=so3_exp(torch.tensor([[.2,-.1,.6]]).expand(3,-1)))
    z=torch.zeros(3,1,16,16);ref=task.layout.context(c)['reference_bodies'];bp=task.bodies(state,xi).position[:,task.analytic.ref_to_robot]
    Ht=yaw_mat(state.rotation).transpose(-1,-2);refR=quat_to_mat(ref[:,0,3:7])
    align=yaw_mat(state.rotation@refR.transpose(-1,-2))
    anchor=torch.cat((state.position[:,:2],ref[:,0,2:3]),-1)
    reanchored=anchor[:,None]+(align[:,None]@(ref[:,:,:3]-ref[:,0:1,:3])[...,None]).squeeze(-1)
    expected=(Ht[:,None]@(reanchored-bp)[...,None]).squeeze(-1).flatten(-2)
    features=task.critic_features(state,z,c,m,xi,provider)
    torch.testing.assert_close(features[:,71:113],expected)
    torch.testing.assert_close(features[:,142:145],(Ht@(ref[:,0,:3]-state.position)[...,None]).squeeze(-1))
    shifted=c.clone();fields=task.layout.context(shifted);fields['reference_bodies'][...,:2]+=torch.tensor([7.,-11.])
    after=task.critic_features(state,z,shifted,m,xi,provider)
    torch.testing.assert_close(after[:,71:113],features[:,71:113],atol=2e-6,rtol=2e-5)
    assert (after[:,142:145]-features[:,142:145]).abs().max()>1.


def test_compact_replay_seed_roundtrip_and_reference_generation_lookup():
    layout=CompactLayout(('reward',));n=80
    bodies=torch.randn(n,14,13);bodies[...,3:7]=torch.tensor([1.,0.,0.,0.])
    bank=ReferenceFrames(torch.tensor([0,n]),bodies,torch.randn(n,58),torch.rand(n,2,2))
    fields={k:torch.randn(2,*s) for k,s in CONTEXT_SHAPES};fields['motion_completed'].zero_()
    c=layout.pack_context(fields);seed=context_seed(layout,c)
    frame=torch.tensor([7,16]);motion=torch.zeros(2,dtype=torch.long);origin=torch.randn(2,3)
    full=bank.contexts(layout,motion,frame,origin,c,32,5,(6,12))
    restored=bank.contexts(layout,motion,frame,origin,seed,32,5,(6,12))
    torch.testing.assert_close(restored,full,atol=0,rtol=0)
    cfg=CompactReplayConfig(8,2,(16,16),887,493,('reward',),1024**2,compact_context=True)
    replay=CompactReplay(cfg,schema_id='test')
    row={k:torch.zeros(2,*s,dtype=dtype) for k,(s,dtype) in replay.spec.items()}
    row['context']=c;row['valid'].fill_(True);row['reference_id'][:,2]=frame;row['reference_origin']=origin
    replay.add(row,schema_id='test')
    window=replay.windows(torch.zeros(2,dtype=torch.long),torch.arange(2),1)
    replay.context_resolver=lambda identity,origin,initial:bank.contexts(layout,identity[:,1],identity[:,2],origin,initial,0,5,(6,12))[0]
    torch.testing.assert_close(replay.resolved_context(window,'cpu')[:,0],full[0],atol=0,rtol=0)
    del replay.context_resolver
    sampled = replay.sample_dynamics_batch(8, 1, 'cpu')
    assert sampled.context.shape == (8, 1, seed.shape[-1])
    assert torch.all((sampled.context[:, 0, None] == seed).all(-1).any(-1))
    saved=replay.state_dict();other=CompactReplay(cfg,schema_id='test');other.load_state_dict(saved)
    assert other.data['context'].shape[-1]==65
    assert replay.allocated_bytes==8*2*(5424-27*4) # production has 28 reward terms


def make_batch(task,state,xi,c,m,K=2):
    expand=lambda x:x[:,None].expand(-1,K,*x.shape[1:]).clone()
    z=torch.randn(3,1,16,16)*.01
    return CompactBatch(PhysicalState(*(expand(v) for v in state)),PhysicalState(*(expand(v) for v in state)),
        expand(z),expand(z)+.01,torch.zeros(3,K,29),torch.zeros(3,K,29),expand(xi),expand(c),expand(m),
        torch.zeros(3,K,28),task.layout.reward_names,torch.rand(3,K,16)*.1,
        torch.zeros(3,K,dtype=torch.bool),torch.zeros(3,K,dtype=torch.bool),torch.ones(3,K,dtype=torch.bool))


def test_compiled_tensor_kernels_preserve_loss_and_joint_update_gradients(fixture):
    torch.manual_seed(17);configure_execution()
    task,state,xi,c,m=setup(fixture);model=CompactWorldModel(CompactModelConfig(99,hidden_dims=(16,16)))
    with torch.no_grad():
        for head in (model.state_head,model.physical_head,model.timer_head):head.weight.normal_(std=.001)
    batch=make_batch(task,state,xi,c,m);batch.valid[0,-1]=False
    other=copy.deepcopy(model);kernels=CompactKernels(other,task,enabled=True,backend='aot_eager')
    eager=compact_multistep_loss(model,task,batch);compiled=compact_multistep_loss(other,task,batch,kernels)
    eager['loss'].backward();compiled['loss'].backward()
    for key in eager:torch.testing.assert_close(compiled[key],eager[key])
    for a,b in zip(model.parameters(),other.parameters()):
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=2e-5,rtol=2e-4)
    assert set(model.state_dict())==set(other.state_dict())
    provider=CompactInputProvider(task.layout,task.physics,xi)
    actor=ResidualActor(ResidualActorConfig(hidden_dims=(16,16)))
    policy=WorldModelTeacherPolicy(Base(),actor);z=batch.geometry[:,0]
    history=provider.proprio(state,task.layout.memory(m)['previous_action'])[:,None].expand(-1,10,-1).clone()
    features=task.critic_features(state,z,c,m,xi,provider);critic=ValueCritic(features.shape[-1],hidden_dims=(16,))
    start=CompactStart(state,z,m,history,xi);contexts=c[None].expand(3,-1,-1)
    eager_policy=copy.deepcopy(policy);eager_critic=copy.deepcopy(critic)
    torch.manual_seed(41)
    expected=compact_actor_critic_update(model,task,eager_policy,eager_critic,provider,start,contexts,
        torch.optim.Adam(eager_policy.actor.parameters()),torch.optim.Adam(eager_critic.parameters()))
    torch.manual_seed(41)
    stats=compact_actor_critic_update(other,task,policy,critic,provider,start,contexts,
        torch.optim.Adam(actor.parameters()),torch.optim.Adam(critic.parameters()),kernels=kernels)
    for key in ('actor_loss','critic_loss','first_action_grad_norm'):
        torch.testing.assert_close(stats[key],expected[key],atol=2e-5,rtol=2e-4)
    for a,b in zip(policy.actor.parameters(),eager_policy.actor.parameters()):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-4)
    assert stats['first_action_grad_norm']>0 and torch.isfinite(stats['actor_loss'])
    assert all(p.grad is None for p in other.parameters())


def test_replay_snapshot_is_chronological_and_owned_after_wrap():
    cfg=CompactReplayConfig(4,1,(16,16),887,493,('reward',),1024**2)
    replay=CompactReplay(cfg,schema_id='test')
    row={k:torch.zeros(1,*s,dtype=dtype) for k,(s,dtype) in replay.spec.items()}
    for step in range(7):
        row['state'].fill_(step);replay.add(row,schema_id='test')
    saved=replay.state_dict()
    assert saved['data']['state'][:,0,0].tolist()==[3.,4.,5.,6.]
    replay.data['state'].zero_()
    assert saved['data']['state'][:,0,0].tolist()==[3.,4.,5.,6.]
    other=CompactReplay(cfg,schema_id='test');other.load_state_dict(saved)
    torch.testing.assert_close(other.data['state'],saved['data']['state'])
