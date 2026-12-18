# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Conditioning on actual calibration, sensor-noise gradients and task authority."""
import importlib
import torch
from rsl_rl.world_model_teacher import TeacherFInputProvider
from rsl_rl.world_model_teacher.observation_noise import TeacherObservationNoise
from rsl_rl.world_model_teacher.reward_contract import RewardInputLayout, CONTEXT_FIELDS, MEMORY_FIELDS
from rsl_rl.world_model_teacher.state import unflatten_state
from test_world_model_teacher_native_rewards import package


def test_original_teacher_event_modes_ranges_and_sensor_noise():
    contract = importlib.import_module(package()+'.world_model_training_contract').teacher_f_training_contract()
    events = contract['events']
    assert {key:v['mode'] for key,v in events.items()} == {'physics_material':'startup','add_joint_default_pos':'startup',
        'base_com':'startup','randomize_rigid_body_mass':'startup','push_robot':'interval'}
    assert events['push_robot']['interval_range_s'] == (4.,6.)
    assert events['randomize_rigid_body_mass']['params']['mass_distribution_params'] == (.8,2.5)
    noise = TeacherObservationNoise(contract['noise']['PolicyCfg'],(-.05,.05))
    torch.manual_seed(17)
    x = torch.zeros(2048,93,requires_grad=True)
    y = noise.proprio(x)
    bounds = torch.tensor(noise.bounds)
    assert (y>=bounds[:,0]).all() and (y<=bounds[:,1]).all()
    assert y[:,61:90].eq(0).all() # original previous actions are not noised
    y.sum().backward()
    torch.testing.assert_close(x.grad,torch.ones_like(x))
    ref = torch.zeros(32,10,64,requires_grad=True)
    noised = noise.reference(ref)
    assert noised[...,:58].eq(0).all() and noised[...,58:].abs().max()<=.05
    noised.sum().backward()
    torch.testing.assert_close(ref.grad,torch.ones_like(ref))


def test_replay_calibration_overrides_current_environment_defaults():
    from test_world_model_teacher_collection import fields as make_fields
    fields = make_fields()
    fields['joint_defaults'] = torch.zeros(2,2,29)
    fields['joint_defaults'][:,0] = torch.tensor([.01,-.01])[:,None]
    layout = RewardInputLayout.resolve(fields,('action_rate_l2',))
    context,_ = layout.pack(fields)
    raw = torch.zeros(2,71)
    raw[:,3] = 1
    raw[:,13:42] = .2
    state = unflatten_state(raw)
    provider = TeacherFInputProvider(layout,torch.ones(2,29)*99.)
    actual = provider.proprio(state,torch.zeros(2,29),context)
    torch.testing.assert_close(actual[:,3:32],state.joint_position-fields['joint_defaults'][:,0])
    # A future startup/restart may sample new defaults; old replay must still
    # reconstruct its own observation, not consult those live parameters.
    provider.default_position.fill_(-99.)
    torch.testing.assert_close(provider.proprio(state,torch.zeros(2,29),context),actual)
    history_state = unflatten_state(raw[:,None].expand(-1,10,-1))
    hist_context = context[:,None].expand(-1,10,-1)
    hist = provider.proprio(history_state,torch.zeros(2,10,29),hist_context)
    torch.testing.assert_close(hist,actual[:,None].expand_as(hist))


def test_native_sensor_view_refreshes_lazy_buffers_after_reset():
    from types import SimpleNamespace as NS
    view_class = importlib.import_module(package()+'.world_model_native_views').TeacherSensorView
    class LazySensor:
        tick = 0
        @property
        def data(self):
            # A native sensor only recomputes hits at .data access.
            return NS(ray_hits_w=torch.full((1,4,3),float(self.tick)),pos_w=torch.ones(1,3)*self.tick)
    sensor = LazySensor()
    view = view_class(sensor)
    assert view.data.ray_hits_w.eq(0).all()
    sensor.tick = 7
    assert view.data.ray_hits_w.eq(7).all()
    assert view.data.pos_w.eq(7).all()


def test_numerical_padding_excludes_only_failed_rows_and_preserves_healthy_labels():
    from test_world_model_teacher_collection import bridge
    state = torch.zeros(3,71)
    state[:,3] = 1
    height = torch.ones(3,16,16)
    fields = {"robot_bodies":torch.randn(3,30,13),"context":torch.randn(3,29)}
    expected = {key:value.clone() for key,value in fields.items()}
    fields["robot_bodies"][1,4,8] = float('nan')
    clean_state,clean_height,clean,valid = bridge.sanitize_numerical_snapshot(state,height,fields,torch.zeros(3,dtype=torch.bool))
    assert valid.tolist()==[True,False,True]
    assert torch.isfinite(clean_state).all() and torch.isfinite(clean_height).all()
    for key,value in clean.items():
        assert torch.isfinite(value).all() and value[1].eq(0).all()
        torch.testing.assert_close(value[[0,2]],expected[key][[0,2]],atol=0,rtol=0)
    assert torch.equal(clean_state[[0,2]],state[[0,2]])
    assert clean_height[1].eq(0).all()


def test_finite_simulation_explosion_is_not_valid_supervision():
    from test_world_model_teacher_collection import bridge
    state=torch.zeros(2,71); state[:,3]=1
    height=torch.ones(2,16,16)
    fields={"robot_bodies":torch.ones(2,30,13),"joint_acceleration":torch.zeros(2,29)}
    fields["robot_bodies"][1,4,8]=1e12
    _,_,clean,valid=bridge.sanitize_numerical_snapshot(state,height,fields,torch.zeros(2,dtype=torch.bool))
    assert valid.tolist()==[True,False]
    assert clean["robot_bodies"][1].eq(0).all()
    assert clean["robot_bodies"][0].eq(1).all()
