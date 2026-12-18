# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Reference DR33, grounded physical reward formulas and unbiased start sampling."""
import torch
from rsl_rl.world_model_teacher.compact_contract import ReferencePhysics,CompactLayout,CONTEXT_SHAPES
from rsl_rl.world_model_teacher.compact_model import CompactWorldModel,CompactModelConfig
from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
from rsl_rl.world_model_teacher.reference_context import ReferenceFrames


def test_reference_physics33_reconstructs_actual_values_and_normalization():
    q=torch.randn(29);com=torch.randn(30,3)*.01
    codec=ReferencePhysics(q,torch.zeros(29),torch.ones(30),com,torch.tensor([-2.,2.]).expand(29,2),15)
    xi=torch.cat((torch.tensor([[.3],[1.2]]),torch.randn(2,29)*.005,torch.randn(2,3)*.01),-1)
    actual=codec.encode(codec.defaults(xi)[:,0],torch.ones(2,30),codec.com(xi),xi[:,:1].expand(-1,32))
    torch.testing.assert_close(actual,xi)
    expected=torch.cat(((xi[:,:1]-.75)/.45,xi[:,1:30]/.01,xi[:,30:]/.05),-1)
    torch.testing.assert_close(codec.normalize(xi),expected)
    assert codec.dimension==33
    assert CompactWorldModel(CompactModelConfig(33,hidden_dims=(16,16))).input_dim==389


def test_grounded_physical_rewards_keep_original_values_and_gradients():
    import importlib
    from types import SimpleNamespace
    from test_world_model_teacher_native_rewards import package

    cls = importlib.import_module(package()+".grounded_teacher_physics_rewards").GroundedTeacherPhysicsRewards
    weights = (-3.0, -2.5e-6, -15.0, -2.0)
    params = (
        {"threshold": 20.0},
        {"cost_atten_alpha": 0.75},
        {"ratio": 3.0, "min_xy_force": 1.0},
        {"force_threshold": 15.0, "sigma_s": 0.25, "max_penalty": 1.0},
    )
    terms = {name: SimpleNamespace(weight=w, params=p) for name, w, p in zip(cls.names, weights, params)}
    rewards = cls(SimpleNamespace(get_term_cfg=terms.__getitem__), 0.02, ("flat",))
    forces = torch.tensor([[[20., 0., 2.], [0., 0., 14.]]], requires_grad=True)
    peaks = torch.tensor([[21., 19., 0.]], requires_grad=True)
    acceleration = torch.tensor([[100., 200.]], requires_grad=True)
    velocities = torch.tensor([[[0.125, 0., 0.], [1., 0., 0.]]])
    output = rewards(SimpleNamespace(linear_velocity=velocities), (0,1), forces, peaks,
                     acceleration, torch.tensor([[0.8, 1.]]), smooth=True)
    expected = torch.tensor([[-0.06, -0.001, -0.30, -0.005]])
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    for value in (forces, peaks, acceleration):
        assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0.0


def test_imagined_start_sampling_does_not_condition_on_future_survival():
    replay=CompactReplay(CompactReplayConfig(64,512,(16,16),887,493,('reward',),512*1024**2,device='cpu'),schema_id='v7-test')
    for value in replay.data.values():value.zero_()
    replay.size=64;replay.ptr=0;replay.data['valid'].fill_(True)
    replay.data['continuation'].fill_(True)
    replay.data['episode_step'].copy_(torch.arange(64)[:,None]+50)
    replay.data['memory'][...,-3]=replay.data['episode_step']
    replay.data['memory'][...,-2]=1000;replay.data['memory'][...,-1]=200
    replay.data['reference_id'][...,2]=replay.data['episode_step']
    torch.manual_seed(47);before,_,env_before=replay.sample_imagination(2048,32)
    replay.data['episode_end'].fill_(True);replay.data['continuation'].fill_(False)
    torch.manual_seed(47);after,_,env_after=replay.sample_imagination(2048,32)
    assert torch.equal(env_before,env_after)
    assert torch.equal(before['reference_id'],after['reference_id'])
    keys=torch.stack((env_after,after['reference_id'][:,0,2]),-1)
    assert len(torch.unique(keys,dim=0))>1800
    assert after['state'].shape[1]==1  # no future real states are sampled


def test_reference_contexts_advance_motion_without_any_real_future_trajectory():
    layout=CompactLayout(('reward',));n=150
    bodies=torch.zeros(n,14,13);bodies[...,3]=1.
    bodies[...,0]=torch.arange(n)[:,None]*.01+torch.arange(14)[None]*.05
    joints=torch.arange(n)[:,None]*.001+torch.arange(58)[None]*.01
    contact=torch.ones(n,2,2);bank=ReferenceFrames(torch.tensor([0,n]),bodies,joints,contact)
    fields={k:torch.zeros(2,*shape) for k,shape in CONTEXT_SHAPES}
    fields['orientation_target'][...,0]=1.;initial=layout.pack_context(fields)
    frames=torch.tensor([3,20]);origin=torch.tensor([[2.,3.,0.],[10.,-3.,1.]])
    result=bank.contexts(layout,torch.zeros(2,dtype=torch.long),frames,origin,initial,32,5,(6,12))
    c=layout.context(result)
    torch.testing.assert_close(c['reference_bodies'][32,:,:,:3],bodies[frames+32,:,:3]+origin[:,None])
    future=frames[:,None]+torch.arange(10)*5
    expected=torch.cat((joints[future][...,:29].flatten(1),joints[future][...,29:].flatten(1)),-1).reshape(2,10,58)
    torch.testing.assert_close(c['future_joint_reference'][0],expected)
    torch.testing.assert_close(c['future_root_quaternion'][0], bodies[future][..., 0, 3:7], atol=0, rtol=0)
    expected_feet = bodies[future[:, :4]][..., [6, 12], :2] + origin[:, None, None, :2]
    torch.testing.assert_close(c['future_foot_xy'][0], expected_feet, atol=0, rtol=0)
    assert result.shape==(33,2,887)
