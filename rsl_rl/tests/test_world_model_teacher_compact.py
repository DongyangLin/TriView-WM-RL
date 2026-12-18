# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Compact dynamics boundary, deterministic task history and Actor gradients."""
from types import SimpleNamespace as NS
import torch
from torch import nn
import pytest
from rsl_rl.world_model_teacher.compact_contract import CompactLayout,CompactPhysics,CONTEXT_SHAPES,MEMORY_SHAPES
from rsl_rl.world_model_teacher.compact_model import CompactModelConfig,CompactWorldModel,height_features
from rsl_rl.world_model_teacher.compact_task import CompactTeacherTask,FailureConfig,advance_path,advance_sidecar
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.compact_loss import CompactBatch,update_compact_normalizers,compact_multistep_loss
from rsl_rl.world_model_teacher.compact_trainer import CompactStart,compact_actor_critic_update
from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
from rsl_rl.world_model_teacher import ValueCritic,ResidualActor,ResidualActorConfig,WorldModelTeacherPolicy
from rsl_rl.world_model_teacher.state import PhysicalState,invariant_features
from rsl_rl.world_model_teacher.rotations import so3_exp,mat_to_quat
from test_world_model_teacher_hybrid_reward import fixture
from test_world_model_teacher_native_rewards import package


class FixtureTerrain:
    names = ("foot_stance_support", "unsupported_touchdown", "foot_swept_clearance_gaussian")

    def height_map(self, state, bodies):
        return state.position[..., 2, None, None, None].expand(-1, 1, 16, 16)

    def __call__(self, state, bodies, context, foot_forces, foot_timers):
        return torch.zeros_like(state.position)


class FixturePhysicsRewards:
    names = ("undesired_contacts", "feet_acc", "foot_stumble", "foot_slip")

    def __call__(self, bodies, foot_indices, foot_forces, peak_contacts, ankle_acceleration, terrain, *, smooth):
        return foot_forces.new_zeros((*foot_forces.shape[:-2], 4))


def setup(fixture):
    old,state,_,_=fixture
    from rsl_rl.world_model_teacher.kinematics import DifferentiableKinematics
    # Existing generated URDF has 29 moving joints; select fourteen bodies.
    names=(*old.kinematics.body_names,*[f'aux{i}' for i in range(8)])
    # Locate the fixture URDF using its module's serialized offsets is not
    # needed: reconstruct the same tree from its exact joint names.
    import tempfile
    from pathlib import Path
    links=['pelvis',*list(old.kinematics.body_names[1:]),*[f'aux{i}' for i in range(24)]]
    xml=['<robot name="compact">']+[f'<link name="{name}"/>' for name in links]
    for i in range(29):
        parent='pelvis' if i<3 else links[i]
        xml.append(f'<joint name="joint{i}" type="revolute"><parent link="{parent}"/><child link="{links[i+1]}"/><origin xyz="0.1 0.03 -0.04"/><axis xyz="0 1 0"/></joint>')
    xml.append('</robot>')
    with tempfile.TemporaryDirectory() as directory:
        file=Path(directory)/'compact_teacher_unit.urdf';file.write_text(''.join(xml))
        kin=DifferentiableKinematics(str(file),tuple(f'joint{i}' for i in range(29)),names).float()
    old.kinematics=kin;old.ref_to_robot=tuple(range(14))
    old.foot_indices=(1,2);old.anchor_index=0;old.ref_foot_indices=(1,2)
    state=PhysicalState(*(v.float() for v in state))
    codec=CompactPhysics(torch.zeros(29),torch.zeros(29),torch.ones(14),torch.zeros(14,3),
        torch.tensor([-.1,.1]).expand(29,2),(3,4,5),3,32)
    xi=torch.cat((torch.zeros(3,29),torch.ones(3,3),torch.zeros(3,3),torch.ones(3,32)*.7,torch.ones(3,32)*.6),-1)
    layout=CompactLayout(old.layout.reward_names)
    task=CompactTeacherTask(layout,codec,old,-30.)
    task.grounded_terrain=FixtureTerrain()
    task.physics_rewards=FixturePhysicsRewards()
    bodies=kin(state,codec.com(xi))
    reference=torch.cat((bodies.position,mat_to_quat(bodies.rotation),bodies.linear_velocity,bodies.angular_velocity),-1)
    c={k:torch.zeros(3,*shape) for k,shape in CONTEXT_SHAPES}
    c['reference_bodies']=reference;c['orientation_target']=reference[...,3:7]
    c['future_root_quaternion']=reference[:,None,0,3:7].expand(-1,10,-1).clone()
    c['future_foot_xy']=reference[:,None,[1,2],:2].expand(-1,4,-1,-1).clone()
    c['reference_contact'].fill_(1.)
    m={k:torch.zeros(3,*shape) for k,shape in MEMORY_SHAPES}
    m['episode_clock'][:,1:]=torch.tensor([1000.,500.])
    return task,state,xi,layout.pack_context(c),layout.pack_memory(m)


def test_physics_codec_and_core_equivariance(fixture):
    task,state,xi,context,memory=setup(fixture)
    model=CompactWorldModel(CompactModelConfig(99,hidden_dims=(32,32)))
    z=torch.randn(3,1,16,16);a=torch.randn(3,29)
    assert model.input_dim==455 and model.state_head.out_features==70
    assert not hasattr(model, "geometry_head") and not hasattr(model, "interaction_head")
    assert not hasattr(model,'memory_head') and not hasattr(model,'termination_head')
    assert context.shape[-1]==887 and memory.shape[-1]==493
    shift=state.position.new_tensor([20.,-4.,0.]);yaw=so3_exp(torch.tensor([0.,0.,.8]))
    transformed=state._replace(position=state.position@yaw.T+shift,rotation=yaw@state.rotation,
        linear_velocity=state.linear_velocity@yaw.T,angular_velocity=state.angular_velocity@yaw.T)
    torch.testing.assert_close(model.inputs(state,z,a,task.physics.normalize(xi)),model.inputs(transformed,z,a,task.physics.normalize(xi)),atol=2e-6,rtol=2e-6)
    first=model(state,z,a,task.physics.normalize(xi));second=model(transformed,z,a,task.physics.normalize(xi))
    torch.testing.assert_close(second.state.position,first.state.position@yaw.T+shift)
    torch.testing.assert_close(first.physical,second.physical)
    with pytest.raises(TypeError):model(state,z,a,xi,context=context)
    assert model.events(first,torch.zeros(3,8)).timers.shape==(3,8)
    with pytest.raises(ValueError):model(state,torch.zeros(3,16,4,4),a,xi)


def test_raw_height_replay_targets_preserve_every_pixel(fixture):
    from rsl_rl.world_model_teacher.state import flatten_state
    task,state,xi,context,memory=setup(fixture)
    replay=CompactReplay(CompactReplayConfig(16,3,(16,16),887,493,task.layout.reward_names,
        16*1024**2,device='cpu',physics_dim=99),schema_id='raw_test')
    expand=lambda x:x[:,None].expand(-1,3,*x.shape[1:]).clone()
    height=torch.randn(3,3,16,16);following=torch.randn_like(height)
    window={'height':height,'next_height':following,'valid':torch.ones(3,3,dtype=torch.bool),
        'episode_end':torch.zeros(3,3,dtype=torch.bool),'terminated':torch.zeros(3,3,dtype=torch.bool),
        'state':expand(flatten_state(state)),'next_state':expand(flatten_state(state)),
        'action':torch.zeros(3,3,29),'control':torch.zeros(3,3,29),'physics':expand(xi),
        'context':expand(context),'memory':expand(memory),'reward_components':torch.zeros(3,3,28),
        'auxiliary_target':torch.zeros(3,3,10)}
    batch=replay.to_world_model_batch(window,'cpu')
    assert batch.geometry.shape==(3,3,1,16,16)
    assert torch.equal(batch.geometry.squeeze(-3),height)
    assert torch.equal(batch.next_geometry.squeeze(-3),following)
    pixel=torch.randn(3,16,16,requires_grad=True)
    height_features(pixel).sum().backward()
    assert pixel.grad.eq(1).all()


def test_compact_physics_reconstructs_randomized_dofs(fixture):
    task,_,xi,_,_=setup(fixture);codec=task.physics
    xi=xi.clone();xi[:,:29]=torch.randn(3,29)*.01
    xi[:,29:32]=torch.tensor([.8,1.7,2.3]);xi[:,32:35]=torch.randn(3,3)*.02
    mass=codec.nominal_mass.expand(3,-1).clone();mass[:,list(codec.mass_ids)]*=xi[:,29:32]
    kd=torch.full((3,32),30.);zeta=xi[:,67:];ke=(kd/(2*zeta)).square()
    actual=codec.encode(codec.defaults(xi)[:,0],mass,codec.com(xi),xi[:,35:67],ke,kd)
    torch.testing.assert_close(actual,xi)


def test_physical_prediction_keeps_action_gradient(fixture):
    task,state,xi,_,_=setup(fixture)
    model=CompactWorldModel(CompactModelConfig(99,hidden_dims=(32,32)))
    # A fitted model has nonzero output weights. Check the actual physics path,
    # independently of the direct analytic action-rate reward.
    with torch.no_grad():model.state_head.weight.normal_(std=.02)
    action=torch.randn(3,29,requires_grad=True)
    result=model(state,torch.randn(3,1,16,16),action,task.physics.normalize(xi))
    gradient=torch.autograd.grad(result.state.joint_position.square().sum(),action)[0]
    assert gradient.abs().sum()>0 and torch.isfinite(gradient).all()


def test_hard_path_transition_matches_original_101_frame_state():
    import importlib
    cls=importlib.import_module(package()+'.teacher_termination_state').TeacherPathNoProgressState
    command=NS(robot_anchor_pos_w=torch.zeros(3,3),anchor_pos_w=torch.zeros(3,3))
    env=NS(num_envs=3,device='cpu',step_dt=.02,command_manager=NS(get_term=lambda _:command))
    cfg=FailureConfig();params=dict(window_seconds=2.,window_progress_threshold=.5,persistence_seconds=.75,min_window_reference_displacement=.2)
    original=cls(NS(params=params),env);path=torch.zeros(3,406);smooth_path=path.clone()
    for step in range(150):
        command.anchor_pos_w[:2,0]=step*.02;command.robot_anchor_pos_w[1,0]=step*.02
        expected=original(env,**params)
        path,_,actual=advance_path(path,command.robot_anchor_pos_w[:,:2],command.anchor_pos_w[:,:2],cfg,smooth=False)
        smooth_path,_,smooth_failure=advance_path(smooth_path,command.robot_anchor_pos_w[:,:2],command.anchor_pos_w[:,:2],cfg,smooth=True)
        assert torch.equal(actual.bool(),expected)
        torch.testing.assert_close(smooth_path,path,atol=0,rtol=0)
        torch.testing.assert_close(smooth_failure,actual,atol=0,rtol=0)
    assert expected.tolist()==[True,False,False]


def test_sidecar_known_updates_and_soft_gradient():
    side=torch.zeros(1,2,9);expected=torch.ones(1,2);confidence=torch.ones(1,2);end=torch.zeros(1)
    for _ in range(2):side=advance_sidecar(side,expected,confidence,torch.ones(1,2)*.9,end,.02)
    torch.testing.assert_close(side[...,1],torch.full((1,2),.036))
    assert side[...,3].eq(1).all() and side[...,6].eq(1).all()
    side=advance_sidecar(side,torch.zeros_like(expected),confidence,torch.zeros(1,2),end,.02)
    assert side[...,:7].eq(0).all()
    actual=torch.full((1,2),.6,requires_grad=True)
    hard=advance_sidecar(torch.zeros_like(side),expected,confidence,actual,end,.02,smooth=False)
    smooth=advance_sidecar(torch.zeros_like(side),expected,confidence,actual,end,.02,smooth=True)
    torch.testing.assert_close(smooth,hard,atol=0,rtol=0)
    smooth.sum().backward();assert actual.grad.abs().sum()>0 and torch.isfinite(actual.grad).all()


def test_failure_forward_keeps_original_thresholds_with_actor_gradient(fixture):
    task,state,_,context,memory=setup(fixture)
    angle=torch.tensor([[0.,.79,0.],[0.,.81,0.],[0.,.0,0.]],requires_grad=True)
    predicted=state._replace(rotation=so3_exp(angle))
    hard,_,_=task.failure(predicted,context,memory,smooth=False)
    smooth,_,_=task.failure(predicted,context,memory,smooth=True)
    torch.testing.assert_close(smooth,hard,atol=0,rtol=0)
    smooth.sum().backward()
    assert torch.isfinite(angle.grad).all() and angle.grad.abs().sum()>0


class Base(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Linear(157,29)
    def forward(self,h,r):return self.net(torch.cat((h[:,-1],r[:,0]),-1))


def test_compact_multistep_and_actor_critic_isolation(fixture):
    task,state,xi,c,m=setup(fixture)
    model=CompactWorldModel(CompactModelConfig(99,hidden_dims=(32,32)))
    z=torch.randn(3,1,16,16)*.1;K=3
    expand=lambda x:x[:,None].expand(-1,K,*x.shape[1:]).clone()
    labels=torch.zeros(3,K,28);aux=torch.cat((torch.rand(3,K,2),torch.rand(3,K,8)*.1,torch.rand(3,K,6)*10),-1)
    batch=CompactBatch(PhysicalState(*(expand(v) for v in state)),PhysicalState(*(expand(v) for v in state)),
        expand(z),expand(z)+.01,torch.zeros(3,K,29),torch.zeros(3,K,29),expand(xi),expand(c),expand(m),labels,
        task.layout.reward_names,aux,torch.zeros(3,K,dtype=torch.bool),torch.zeros(3,K,dtype=torch.bool),torch.ones(3,K,dtype=torch.bool))
    batch.valid[0,2]=False
    batch.episode_end[1,1]=True
    with torch.no_grad():
        for head in (model.state_head,model.physical_head,model.timer_head):
            head.weight.normal_(std=.001)
    update_compact_normalizers(model,task,batch)
    # Neither analytical rewards nor labels can leak into the dynamics loss.
    result=compact_multistep_loss(model,task,batch)
    torch.testing.assert_close(result["log_loss"],result["loss"].detach()/K)
    invalid = ~batch.mask()
    # Invalid suffixes can contain poisoned values because replay only validates valid rows.
    batch.action[invalid] = float("nan")
    batch.physics[invalid] = float("nan")
    batch.auxiliary_target[invalid] = float("nan")
    for field in batch.next_state:
        field[invalid] = float("nan")
    batch.reward_components.fill_(100.)
    torch.testing.assert_close(compact_multistep_loss(model,task,batch)["loss"],result["loss"])
    compact_multistep_loss(model,task,batch)['loss'].backward()
    assert model.state_head.weight.grad is not None and model.physical_head.weight.grad is not None
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    provider=CompactInputProvider(task.layout,task.physics,xi)
    frame=provider.proprio(state,torch.zeros(3,29));history=frame[:,None].expand(-1,10,-1).clone()
    policy=WorldModelTeacherPolicy(Base(),ResidualActor(ResidualActorConfig(hidden_dims=(32,32))))
    base={k:v.clone() for k,v in policy.base.state_dict().items()}
    features=task.critic_features(state,z,c,m,xi,provider)
    assert features.shape[-1]==1239
    critic=ValueCritic(1239,hidden_dims=(16,8))
    aopt=torch.optim.Adam(policy.actor.parameters(),lr=.0002);vopt=torch.optim.Adam(critic.parameters(),lr=.0002)
    old=policy.actor.net[-1].weight.detach().clone()
    stats=compact_actor_critic_update(model,task,policy,critic,provider,CompactStart(state,z,m,history,xi),
        c[None].expand(4,-1,-1),aopt,vopt)
    assert stats['first_action_grad_norm']>0 and torch.isfinite(stats['actor_loss'])
    assert not torch.equal(old,policy.actor.net[-1].weight)
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v,base[k]) for k,v in policy.base.state_dict().items())


def test_impulse_actor_critic_keeps_terminal_transition_and_discards_invalid_destination(fixture):
    from rsl_rl.world_model_teacher.contact_impulse import ContactGeometry, ContactPatch

    task, state, xi, c, m = setup(fixture)
    task.register_buffer('action_scale', torch.ones(29), persistent=False)

    class SoftFixtureTerrain(FixtureTerrain):
        def touchdown_allowed(self, context):
            return context["terrain"][..., 0] < 1.

        def __call__(self, state, bodies, context, forces, timers, *, soft_foothold=None):
            return super().__call__(state, bodies, context, forces, timers)

    task.grounded_terrain = SoftFixtureTerrain()
    task.grounded_terrain.unsupported_sole = lambda position, rotation: (position[..., 2].sigmoid(), position[..., 2] * 0.)

    def contact_geometry(physical):
        position = physical.position[:, None].expand(-1, 2, -1)
        rotation = physical.rotation[:, None].expand(-1, 2, -1, -1)
        hinges = physical.position.new_zeros((len(position), 29, 3))
        normal = position.new_tensor([0., 0., 1.]).expand_as(position)
        side_normal = position.new_tensor([-1., 0., 0.]).expand_as(position)
        gap = position[..., 2, None] * 0.
        active = torch.ones_like(gap, dtype=torch.bool)
        support = ContactPatch(gap, normal.unsqueeze(-2), position.unsqueeze(-2), active)
        side = ContactPatch(gap, side_normal.unsqueeze(-2), position.unsqueeze(-2), active)
        return ContactGeometry(gap.squeeze(-1), normal, position, rotation, hinges, hinges,
                               position.new_zeros((len(position), 40)), torch.ones(len(position), dtype=torch.bool),
                               support, side)

    queries = [0]

    def terrain_observation(physical, xi, bodies=None):
        # The second lane leaves the map on the second predicted state.
        valid = torch.tensor([True, queries[0] < 2, True])
        queries[0] += 1
        return task.terrain_height(physical, bodies), valid

    def terrain_contact_observation(physical, xi):
        bodies = task.bodies(physical, xi)
        height, valid = terrain_observation(physical, xi, bodies)
        return bodies, height, valid, contact_geometry(physical)

    task.contact_geometry = contact_geometry
    task.terrain_contact_observation = terrain_contact_observation
    step = task.step
    advances = [0]

    def first_lane_falls(*args, **kwargs):
        out = step(*args, **kwargs)
        failure = out.failure
        if advances[0] == 0:
            failure = torch.where(torch.tensor([True, False, False]), 1., failure)
        advances[0] += 1
        return out._replace(failure=failure)

    task.step = first_lane_falls
    model = CompactWorldModel(
        CompactModelConfig(99, hidden_dims=(8,), physical_sensor_dim=9, contact_impulse=True, side_contact=True),
        torch.ones(2, 29),
    )
    z = task.terrain_height(state, None)
    action = torch.zeros(3, 29)
    prediction = model(state, z, action, xi, action, contact_geometry(state))
    assert prediction.physical.shape == (3, 3)
    torch.testing.assert_close(model.foot_forces(prediction), prediction.total_contact_force)
    assert (prediction.normal_contact_force[..., 0] < 0.).all()
    assert (prediction.normal_contact_force[..., 2] > 0.).all()
    contact_grad, auxiliary_grad = torch.autograd.grad(
        model.foot_forces(prediction).square().sum(),
        (model.contact_head.bias, model.physical_head.bias),
        allow_unused=True,
    )
    assert torch.isfinite(contact_grad).all() and contact_grad.abs().sum() > 0
    assert auxiliary_grad is None

    # The same terrain gate controls the soft support objective and the Actor cutoff.
    terrain_context = task.layout.context(c.clone())
    terrain_context["terrain"][1, 0] = 1.
    supports = task.step(model, prediction, task.layout.pack_context(terrain_context), m, xi, action, action)
    assert supports.unsupported_sole[0].gt(0.).all()
    assert supports.unsupported_sole[1].eq(0.).all()
    advances[0] = 0

    provider = CompactInputProvider(task.layout, task.physics, xi)
    policy = WorldModelTeacherPolicy(Base(), ResidualActor(ResidualActorConfig(hidden_dims=(8,))))
    history = provider.proprio(state, torch.zeros(3, 29))[:, None].expand(-1, 10, -1).clone()
    critic = ValueCritic(task.critic_features(state, z, c, m, xi, provider).shape[-1], hidden_dims=(8,))
    from rsl_rl.world_model_teacher.trainer import ImaginedUpdateConfig
    stats = compact_actor_critic_update(
        model, task, policy, critic, provider, CompactStart(state, z, m, history, xi, initial_contact=torch.zeros(3, 2)),
        c[None].expand(4, -1, -1), torch.optim.Adam(policy.actor.parameters()), torch.optim.Adam(critic.parameters()),
        ImaginedUpdateConfig(critic_epochs=1, critic_minibatches=1),
    )
    assert stats['actor_updated']
    assert stats['critic_samples'] == 5  # Fall 1, invalid destination 1, surviving lane 3.
    assert torch.isfinite(stats['critic_loss'])

    # The production replay tail contains mean total force, any contact and support separately.
    mask = torch.ones(3, 1, dtype=torch.bool)
    measured = torch.zeros(3, 1, 29)
    measured[..., 10:16] = torch.tensor([-30., 0., 30., 0., 0., 60.])
    measured[..., 19:25] = measured[..., 10:16]
    measured[..., -4:] = torch.tensor([1., 1., 0., 1.])
    state_sequence = PhysicalState(*(value[:, None] for value in state))
    batch = CompactBatch(state_sequence, state_sequence, z[:, None], z[:, None], action[:, None], action[:, None],
                         xi[:, None], c[:, None], m[:, None], torch.zeros(3, 1, len(task.layout.reward_names)),
                         task.layout.reward_names, measured, ~mask, ~mask, mask)
    queries[0] = 0
    update_compact_normalizers(model, task, batch)
    compiled = torch.compile(model.forward, backend="eager", fullgraph=True)
    compiled_result = compiled(state, z, action, xi, action, contact_geometry(state))
    torch.testing.assert_close(compiled_result.normal_contact_force,
                               model(state, z, action, xi, action, contact_geometry(state)).normal_contact_force)

    loss = compact_multistep_loss(model, task, batch)
    assert loss['impulse_normal_force_huber'] > 0. and torch.isfinite(loss['impulse_support_bce'])
    loss['loss'].backward()
    contact_grad = model.contact_head.bias.grad.unflatten(0, (2, 11))
    assert torch.isfinite(contact_grad).all() and contact_grad[:, 7:].abs().sum() > 0.
