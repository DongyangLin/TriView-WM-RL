"""TriView-RSSM algorithm contracts. No robot asset, simulator or optimizer."""
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

from rsl_rl.triview_rssm.model import (
    Belief, Gaussian, RSSMConfig, SENSOR_DIM, SensorRSSM, gaussian_kl, pack_sensor, shared_kl,
)
from rsl_rl.triview_rssm.mechanics import (
    ContactSet, MeshFrame, contact_features, generalized_contact, project_loads, switch_risk,
)
from rsl_rl.triview_rssm.policy import RSSMPolicy, SensorController
from rsl_rl.triview_rssm.replay import RSSMReplay
from rsl_rl.world_model_teacher.compact_replay import CompactReplay, CompactReplayConfig
from rsl_rl.world_model_teacher.kinematics import ContactFrames
from rsl_rl.world_model_teacher.state import PhysicalState
from rsl_rl.world_model_teacher.trainer import frozen_parameters


class SmallBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(93, 29)
        self.calls = 0

    def action_and_reference_latent(self, history, ref):
        self.calls += 1
        return self.output(history[:, -1]), ref[:, :1]


def tiny():
    torch.manual_seed(19)
    cfg = RSSMConfig(memory_dim=24, latent_dim=8, forecast_steps=3)
    return SensorRSSM(cfg), RSSMPolicy(SmallBase(), cfg)


@pytest.mark.parametrize("chunk,limit", [(True, .1), (True, 0.), (False, 0.)])
def test_export_reloads_independent_history_and_rejects_wrong_lineage(tmp_path, monkeypatch, chunk, limit):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.perceptive_sonic.export_triview import example, export, load_controller

    with pytest.raises(ValueError, match="TriView-RSSM"):
        load_controller({'metadata': {'runner_version': 19}}, tmp_path/'no_base.pt')
    cfg = RSSMConfig(memory_dim=24, latent_dim=8, forecast_steps=5 if chunk else 2, action_chunk=chunk)
    sensor, policy = SensorRSSM(cfg), RSSMPolicy(SmallBase(), cfg, residual_limit=limit)
    nn.init.normal_(policy.actor.film[-1].weight, std=.02)
    controller = SensorController(sensor, policy).requires_grad_(False).eval()
    path = tmp_path/'controller.pt2'
    export(controller, path)
    program = torch.export.load(path)
    assert not any('privileged' in name or 'solver' in name for name in program.state_dict)
    inputs = example(controller)
    torch.testing.assert_close(controller(*inputs), program.module()(*inputs))


def test_balanced_kl_pulls_all_three_estimates_and_has_expected_gradient_split():
    torch.manual_seed(42)
    def gaussian():
        return Gaussian(torch.randn(4, 8).requires_grad_(), (.3+torch.rand(4, 8)).requires_grad_())
    oracle, sensor, prior = gaussian(), gaussian(), gaussian()
    expect = sum(kl_divergence(Normal(*q), Normal(*prior)).sum(-1) for q in (oracle, sensor))*.5
    actual = shared_kl(oracle, sensor, prior, .75, 0.)
    torch.testing.assert_close(expect, actual)
    variables = (*oracle, *sensor, *prior)
    raw = torch.autograd.grad(expect.sum(), variables)
    grads = torch.autograd.grad(actual.sum(), variables)
    for i, (g, ref) in enumerate(zip(grads, raw)):
        assert g.isfinite().all() and g.norm() > 0
        torch.testing.assert_close(g, (.25 if i < 4 else .75)*ref)
    torch.testing.assert_close(gaussian_kl(prior, prior), torch.zeros(4))
    assert shared_kl(prior, prior, prior, free_nats=.7).eq(.7).all()


def test_single_causal_correction_and_executed_action_commit():
    sensor, policy = tiny()
    history, depth, reference = torch.randn(3, 10, 93), torch.rand(3, 144), torch.randn(3, 10, 64)
    initial = sensor.initial(history)
    belief = sensor.observe(initial, history[:, -1], depth)
    previous = tuple(x.clone() for x in belief)
    policy.feedback = False
    pre = policy(history, reference, sensor, belief)
    policy.feedback = True
    post = policy(history, reference, sensor, belief)
    assert policy.base.calls == 2  # one call per outer decision
    torch.testing.assert_close(pre.action, post.action, rtol=0., atol=0.)
    same = sensor.counterfactual(belief, pre.action, pre.action)
    torch.testing.assert_close(same.chunk(2, -1)[1], torch.zeros_like(same.chunk(2, -1)[1]))
    sensor.counterfactual(belief, pre.action+50., pre.action-50.)
    for before, after in zip(previous, belief):
        torch.testing.assert_close(after, before, rtol=0., atol=0.)
    reset = torch.tensor([False, True, False])
    executed = post.action.detach()+.5
    committed = sensor.commit(belief, executed, reset)
    assert committed[1].eq(0.).all()
    assert not torch.allclose(committed[0], sensor.advance(belief, post.action)[0])
    torch.testing.assert_close(committed[~reset], sensor.advance(belief, executed)[~reset])
    controller = SensorController(sensor, policy)
    observation = torch.randn(3, 64)
    action, memory, latent, updated = controller(*belief, history, executed, reset, observation, depth, reference)
    torch.testing.assert_close(updated[1], updated[1, -1].expand(10, -1))
    assert updated[1, :, 61:90].eq(0.).all()
    torch.testing.assert_close(updated[~reset, -1, 61:90], executed[~reset])
    expected = sensor.observe(committed, updated[:, -1], depth)
    torch.testing.assert_close(memory, expected.memory)
    torch.testing.assert_close(latent, expected.latent)
    torch.testing.assert_close(action, policy(updated, reference, sensor, expected).action)
    assert not any(t in name for name in controller.state_dict() for t in ('privileged', 'solver', 'critic'))


def test_pure_prior_rollout_uses_no_observations_and_keeps_action_gradient():
    sensor, _ = tiny()
    belief = Belief(torch.randn(3, 24), torch.randn(3, 8))
    proposal = torch.randn(3, 29, requires_grad=True)
    base = torch.zeros_like(proposal)
    def forbidden(*_):
        raise AssertionError("counterfactual rollout read a posterior")
    sensor.posterior_head.register_forward_hook(forbidden)
    with frozen_parameters(sensor):
        effect = sensor.counterfactual(belief, base, proposal)
        assert effect.shape == (3, 2*3*12)
        effect[:, -12:].square().sum().backward()
        assert proposal.grad.isfinite().all() and proposal.grad.norm() > 0.
        assert all(p.grad is None for p in sensor.parameters())


def test_film_gets_gradients_without_updating_frozen_models():
    sensor, policy = tiny()
    history, reference = torch.randn(3, 10, 93), torch.randn(3, 10, 64)
    belief = Belief(torch.randn(3, 24), torch.randn(3, 8))
    with frozen_parameters(sensor):
        policy(history, reference, sensor, belief).action.square().mean().backward()
        for block in (policy.actor.film[-1], policy.actor.trunk[0], policy.actor.output):
            assert block.weight.grad.isfinite().all() and block.weight.grad.norm() > 0.
    assert all(p.grad is None for module in (sensor, policy.base) for p in module.parameters())
    assert set(sensor.parameters()).isdisjoint(policy.parameters())


def test_history_padding_and_unused_last_control():
    sensor, _ = tiny()
    frames, control = torch.randn(2, 5, SENSOR_DIM), torch.randn(2, 5, 29)
    steps = torch.tensor([[0, 0, 0, 1, 2], [8, 9, 10, 11, 12]])
    h = sensor.burn_in(frames, control, steps)
    other = control.clone()
    other[:, -1] += 100.
    other[0, :2] = -50.
    changed = frames.clone()
    changed[:, -1] = -90.
    changed[0, :2] = 90.
    torch.testing.assert_close(sensor.burn_in(changed, other, steps), h)
    h_short = sensor.burn_in(frames[:1, 2:], control[:1, 2:], steps[:1, 2:])
    torch.testing.assert_close(h_short[0], h[0])
    other[0, -2] += 1.
    assert not torch.allclose(sensor.burn_in(changed, other, steps)[0], h[0])


def test_replay_filters_discontinuities_and_wraps_without_legacy_sensor_fallback():
    cfg = CompactReplayConfig(14, 1, (16, 16), 5, 493, ('a',), 10**7,
                              contact_impulse=True, recompute_geometry=True, side_contact=True)
    replay = RSSMReplay(cfg, schema_id='tri')
    assert 'sensor' not in CompactReplay.field_spec(cfg)
    for i in range(20):
        data = {k: torch.zeros(1, *shape, dtype=dtype) for k, (shape, dtype) in replay.spec.items()}
        data['episode_step'].fill_(i)
        data['valid'].fill_(i != 11)
        data['continuation'].fill_(i != 14)
        data['sensor'].fill_(i if i != 11 else float('nan'))
        data['action'].fill_(i)
        replay.add(data, schema_id='tri')
    torch.manual_seed(333)
    batch = replay.sample_dynamics_batch(128, 2, 'cpu')
    sensor, action, steps = batch.prefix
    assert sensor.isfinite().all()
    start = batch.sensor[:, 0, 0]
    assert (start == 18).any()
    for first, earlier in [(6, []), (12, []), (13, [12]), (15, []), (18, [15, 16, 17])]:
        use = (start == first).nonzero()[0, 0]
        valid = steps[use, 1:] > steps[use, :-1]
        assert sensor[use, :-1, 0][valid].tolist() == earlier
        assert action[use, :-1, 0][valid].tolist() == earlier
    assert not batch.mask()[start == 14, 1].any()


def _frame(b=2, points=4):
    feet = torch.zeros(b, 2, 3)
    orientation = torch.eye(3).expand(b, 2, 3, 3)
    origin = torch.zeros(b, 29, 3)
    axes = torch.zeros_like(origin)
    axes[..., 1] = 1.
    frames = ContactFrames(feet, orientation, axes, origin, feet, feet)
    p = torch.zeros(b, 2, points, 3)
    p[..., 0] = .08
    n = torch.zeros_like(p)
    n[..., 2] = 1.
    valid = torch.ones_like(n[..., 0], dtype=torch.bool)
    valid[..., 1::2] = False
    c = ContactSet(torch.zeros_like(p[..., 0]), n, p, torch.zeros_like(p), valid)
    return MeshFrame(frames, None, c, torch.ones(b, dtype=torch.bool))


def test_force_cone_moment_and_invariance_to_duplicate_contacts():
    frame = _frame()
    params = torch.randn(2, 2, 4, 2, 7, requires_grad=True)
    mu = torch.tensor([0., .7])
    load = project_loads(frame, params, mu)
    assert load.force.shape == (2, 2, 4, 3) and load.touch.shape == (2, 2, 4)
    assert (load.force[..., :2].norm(dim=-1) <= mu[:, None, None]*load.force[..., 2]+1.e-5).all()
    assert (load.force[..., 2] >= 0.).all()
    torch.testing.assert_close(load.moment[..., 1], -.08*load.force[..., 2])
    duplicate = project_loads(_frame(points=8), params, mu)
    torch.testing.assert_close(duplicate.force, load.force)
    mask = torch.zeros(2, 29)
    mask[0, 1] = 1.
    state = PhysicalState(torch.zeros(2, 3), None, None, None, None, None)
    projected = generalized_contact(state, frame.frames, load, mask)
    torch.testing.assert_close(projected[..., 7], load.moment[:, 0, :, 1])
    assert projected[..., 8:].eq(0.).all()
    load.force.square().mean().backward()
    assert params.grad.isfinite().all() and params.grad.norm() > 0.


def test_flight_is_a_valid_empty_manifold_and_switch_guard_detects_near_impact():
    frame = _frame()
    c = frame.contacts
    gap = torch.full_like(c.gap, .0014715)
    gap[1] = .1
    assert switch_risk(c._replace(gap=gap)).tolist() == [True, False]
    empty = frame._replace(contacts=c._replace(valid=torch.zeros_like(c.valid)))
    load = project_loads(empty, torch.randn(2, 2, 4, 2, 7), torch.ones(2))
    assert all(value.eq(0.).all() for value in load)
    assert contact_features(empty).shape == (2, 56)
    assert contact_features(empty).eq(0.).all()
    assert not switch_risk(empty.contacts).any()


def test_sensor_range_and_schema_validation():
    raw = torch.tensor([float('nan'), -1., 0., .02, .6, 6.]).repeat(2, 24)
    parsed = pack_sensor(torch.zeros(2, 93), raw)
    torch.testing.assert_close(parsed[0, 93:99], torch.tensor([2.5, 2.5, 2.5, .1, .6, 2.5]))
    with pytest.raises(ValueError):
        pack_sensor(parsed[:, :93], raw[:, :-1])
    for bad in [dict(memory_dim=0), dict(physics_dim=32), dict(kl_weight=-1.), dict(event_touchdown=False)]:
        with pytest.raises(ValueError):
            replace(RSSMConfig(), **bad)


@pytest.fixture(scope='module')
def geometry():
    wp = pytest.importorskip("warp")
    module = ModuleType("triview_native_test")
    module.__path__ = [str(Path(__file__).resolve().parents[2] /
                           "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic")]
    sys.modules[module.__name__] = module
    query = import_module(".triview_mesh", module.__name__)
    wp.init()
    def make(points, indices):
        return query.MeshQueries(wp.Mesh(points=wp.array(points, dtype=wp.vec3, device='cpu'),
            indices=wp.array(indices, dtype=wp.int32, device='cpu')))
    return query, make


def test_subcentimetre_ledge_between_grid_samples_and_missed_rays(geometry):
    _, make = geometry
    mesh = make([[.016, -.1, .03], [.024, -.1, .03], [.024, .1, .03], [.016, .1, .03]],
                [0, 1, 2, 0, 2, 3])
    h = mesh.height(torch.tensor([[0., 0.], [.02, 0.], [.04, 0.]]))
    assert h.isinf().tolist() == [True, False, True]
    assert abs(h[1]-.03) < 1.e-6
    x = torch.tensor([[-.04, .01, .04]], requires_grad=True)
    gap, n, hit, valid = mesh.segments(x, x+torch.tensor([.13, 0., 0.]), torch.tensor(.003))
    assert valid.tolist() == [[True, False]]
    assert .01599 <= hit[0, 0, 0] <= .02401  # interior of the capsule axis
    torch.testing.assert_close(gap[0, 0], torch.tensor(.007))
    gap.sum().backward()
    torch.testing.assert_close(x.grad.norm(), torch.tensor(1.))


def test_separate_tread_and_riser_even_when_tread_is_nearer(geometry):
    _, make = geometry
    mesh = make([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.],
                 [0., -.3, 0.], [0., 0., .4], [0., .3, 0.]], [0, 1, 2, 3, 4, 5])
    x = torch.tensor([[-.017, .01, .012]], requires_grad=True)
    y = x+torch.tensor([-.01, 0., .01])
    gap, normal, point, valid = mesh.segments(x, y, torch.tensor(.01))
    assert valid.all()
    torch.testing.assert_close(gap, torch.tensor([[.002, .007]]))
    for j in range(2):
        g = torch.autograd.grad(gap[0, j], x, retain_graph=True)[0]
        torch.testing.assert_close(g, normal[:, j])
    _, _, _, behind = mesh.segments(x+.05, y+.05, torch.tensor(.01))
    assert not behind[..., 1].any()


def test_unique_witness_distance_and_height_match_finite_difference(geometry):
    _, make = geometry
    mesh = make([[-1., -1., -.5], [1., -1., .5], [0., 1., 0.]], [0, 1, 2])
    x = torch.tensor([[.04, 0., .06]], requires_grad=True)
    def gap(p):
        return mesh.segments(p, p+torch.tensor([.01, .01, .02]), torch.tensor(.01))[0][0, 0]
    grad = torch.autograd.grad(gap(x), x)[0]
    torch.testing.assert_close(grad.norm(), torch.tensor(1.))
    e = torch.eye(3)*.0005
    fd = torch.stack([(gap(x+v)-gap(x-v))/.001 for v in e])
    torch.testing.assert_close(grad[0], fd, atol=2.e-4, rtol=.001)
    h = mesh.height(x[:, :2])
    torch.testing.assert_close(h, torch.tensor([.02]))
    torch.testing.assert_close(torch.autograd.grad(h.sum(), x)[0], torch.tensor([[.5, 0., 0.]]))


def test_rendered_depth_has_no_geometry_gradient(geometry):
    query, make = geometry
    mesh = make([[-10., -10., 0.], [10., -10., 0.], [0., 10., 0.]], [0, 1, 2])
    camera = query.TorsoDepth(mesh)
    pos = torch.tensor([[0., 0., .5]], requires_grad=True)
    depth = camera(pos, torch.eye(3)[None])
    assert depth.shape == (1, 144) and not depth.requires_grad
    assert (.1 <= depth).all() and (depth <= 2.5).all() and depth.std() > 0.


def test_guard_stops_only_the_unreliable_transition_and_preserves_reward_values():
    from rsl_rl.triview_rssm.mechanics import guard_transition
    values = [torch.randn(2, *shape, requires_grad=True) for shape in
              ((3,), (3, 3), (3,), (3,), (29,), (29,))]
    before = PhysicalState(*values)
    after = guard_transition(before, torch.tensor([False, True]))
    torch.testing.assert_close(after, before, rtol=0., atol=0.)
    direct = torch.randn(2, requires_grad=True)
    (sum(x.sum() for x in after)+direct.sum()).backward()
    assert direct.grad.eq(1.).all()
    assert all(x.grad[0].eq(1.).all() and x.grad[1].eq(0.).all() for x in values)


def test_contact_adjoint_releases_in_flight_and_damps_only_covered_axes():
    from rsl_rl.triview_rssm.mechanics import contact_adjoint, contact_jacobian
    frame = _frame()
    c = frame.contacts
    valid = c.valid.clone()
    valid[0] = False
    frame = frame._replace(contacts=c._replace(valid=valid))
    state = PhysicalState(torch.zeros(2, 3), None, None, None, None, None)
    jac = contact_jacobian(state, frame.frames, torch.zeros(2, 29))
    mass = torch.eye(35).repeat(2, 1, 1)
    correction = contact_adjoint(mass, jac, frame, torch.zeros(2), 32.)
    assert correction[0].eq(0.).all()
    assert correction[1, 0].eq(0.).all()  # zero friction
    assert -1. < correction[1, 2, 2] < -.9
    contraction = correction[1]+torch.eye(35)
    assert torch.linalg.matrix_norm(contraction, ord=2) < 1.0001


def test_feedback_stage_freezes_only_modulation_parameters():
    sensor, policy = tiny()
    policy.set_feedback(False)
    assert not any(p.requires_grad for p in policy.actor.film.parameters())
    assert all(p.requires_grad for p in policy.actor.trunk.parameters())
    policy.set_feedback(True)
    assert all(p.requires_grad for p in policy.actor.parameters())
    assert not any(p.requires_grad for p in policy.base.parameters())


def test_controller_reset_clears_implicit_and_explicit_history():
    sensor, policy = tiny()
    m = SensorController(sensor, policy)
    cache = m.initial(2)
    reset = torch.ones(2, dtype=torch.bool)
    inputs = (reset, torch.randn(2, 64), torch.rand(2, 144), torch.randn(2, 10, 64))
    expected = m(*cache, torch.zeros(2, 29), *inputs)
    other = m(*(x+50 for x in cache), torch.randn(2, 29), *inputs)
    torch.testing.assert_close(other, expected)


def test_future_sensors_change_filter_but_cannot_change_open_loop_load_forecasts():
    from types import SimpleNamespace as NS
    from rsl_rl.triview_rssm.model import ContactRSSM
    from rsl_rl.world_model_teacher.compact_contract import CompactLayout
    torch.manual_seed(107)
    model = ContactRSSM(RSSMConfig(memory_dim=24, latent_dim=8), nn.Identity())
    b, horizon = 3, 4
    layout = CompactLayout(('fake',))
    task = NS(layout=layout, physics=NS(normalize=lambda x: x), mesh_frame=lambda *args: _frame(b*horizon))
    zero = torch.zeros(b, horizon, 3)
    joints = torch.zeros(b, horizon, 29)
    state = PhysicalState(zero, torch.eye(3).expand(b, horizon, 3, 3), zero, zero, joints, joints)
    mask = torch.tensor([[True]*4, [True, True, False, False], [True, False, False, False]])
    batch = NS(state=state, next_state=state, alignment_contact=None, physics=torch.randn(b, horizon, 33),
               memory=torch.zeros(b, horizon, layout.memory_dim), episode_end=~mask,
               action=torch.randn_like(joints), sensor=torch.randn(b, horizon, SENSOR_DIM))
    seed = torch.zeros(b, 24)
    hidden = torch.zeros(b, horizon, 24)
    force = torch.zeros(b, horizon, 2, 3)
    def evaluate():
        torch.manual_seed(561)
        return model.sequence_losses(task, batch, mask, seed, hidden, force, force)
    baseline, diagnostics = evaluate()
    assert diagnostics['rssm/observed_pairs'].item() == 4
    batch.alignment_contact = contact_features(_frame(b*horizon)).reshape(b, horizon, 56)
    task.mesh_frame = None  # cached real alignment never needs a second BVH call
    cached, _ = evaluate()
    for name, error in cached.items():
        torch.testing.assert_close(error[mask], baseline[name][mask])
    batch.sensor[~mask] = float('nan')
    batch.action[~mask] = float('nan')
    masked, _ = evaluate()
    torch.testing.assert_close(masked, cached)
    batch.sensor[:, 1:] += 2.
    changed, _ = evaluate()
    torch.testing.assert_close(changed['prior_load'], baseline['prior_load'], rtol=0., atol=0.)
    torch.testing.assert_close(changed['filter_load'][:, 0], baseline['filter_load'][:, 0])
    assert not torch.allclose(changed['filter_load'][0, 1:], baseline['filter_load'][0, 1:])


def test_triview_schedule_after_resume_and_architecture_boundaries():
    from dataclasses import asdict
    module = ModuleType("triview_native_schedule_test")
    module.__path__ = [str(Path(__file__).resolve().parents[2] /
                           "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic")]
    sys.modules[module.__name__] = module
    runner = import_module(".world_model_runner", module.__name__)
    baseline = runner.TeacherFTrainingConfig()
    cfg = runner.TriViewTrainingConfig(wm_only_iters=3, film_delay=2)
    assert 'film_delay' not in asdict(baseline)
    assert cfg.wm_graph and cfg.actor_graph and not cfg.compile and not cfg.tf32
    assert cfg.action_chunk and cfg.forecast_steps == 5 and cfg.chunk_consistency == .05
    assert cfg.flat_identity_coef == .03 and cfg.upper_waist_coef == .01
    impact = replace(cfg, direct_wrench=True, surface_normals=True, foot_pair=True, local_side=True, side_amplitude=12.)
    assert impact.for_num_envs(1024, 2).side_amplitude == 12.
    with pytest.raises(ValueError):
        replace(impact, wrench_coef=0.)
    assert cfg.view_kl == .1 and cfg.stumble_coef == 2. and baseline.stumble_coef == .5
    assert not cfg.feedback_enabled(4) and cfg.feedback_enabled(5)
    assert cfg.for_num_envs(32, 2).feedback_enabled(5)
    for bad in [dict(event_touchdown=False), dict(forecast_steps=9), dict(film_delay=-1),
                dict(local_side=True), dict(foot_pair=True), dict(side_amplitude=-1.), dict(side_amplitude=float('nan')),
                dict(view_kl=-.1), dict(view_kl=float("nan")), dict(compile=True),
                dict(real_residual_coef=-.01), dict(residual_limit=-.01), dict(residual_limit=float("nan")),
                dict(chunk_consistency=-.1), dict(chunk_consistency=float("nan"))]:
        with pytest.raises(ValueError):
            replace(cfg, **bad)


def test_real_runner_uses_applied_command_and_resets_only_interrupted_lanes():
    from types import SimpleNamespace as NS
    from rsl_rl.world_model_teacher.compact_contract import CompactLayout
    from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider

    module = ModuleType('triview_native_collect_test')
    module.__path__ = [str(Path(__file__).resolve().parents[2] /
                           "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic")]
    sys.modules[module.__name__] = module
    native = import_module('.world_model_runner', module.__name__)
    runner = native.TeacherFWorldModelRunner.__new__(native.TeacherFWorldModelRunner)
    sensor, policy = tiny()
    runner.rssm = True
    runner.iteration = 501
    runner.config = native.TriViewTrainingConfig()
    runner.model, runner.policy = NS(sensor=sensor), policy
    runner.layout = CompactLayout(('a',))
    runner.schedule = NS(sim_steps=0)
    runner.history = torch.randn(2, 10, 93)
    old_history = runner.history.clone()
    runner.sensor_memory = torch.randn(2, 24)
    depth = torch.rand(2, 144)
    belief = sensor.observe(runner.sensor_memory, old_history[:, -1], depth)
    data = NS(body_link_pos_w=torch.zeros(2, 1, 3), body_link_quat_w=torch.tensor([1., 0., 0., 0.]).expand(2, 1, 4))
    runner.env = NS(num_envs=2, scene={'robot': NS(data=data)})
    runner.task = NS(grounded_terrain=NS(torso=0, camera=lambda *_: depth),
                     mesh_frame=lambda *_: _frame())
    runner.provider = NS(motion_reference=lambda *_: torch.zeros(2, 10, 64),
                         proprio=lambda state, prev, **kw: torch.cat((torch.zeros(2, 61), prev, torch.zeros(2, 3)), 1),
                         append_history=CompactInputProvider.append_history)
    runner.replay = NS(size=0)
    runner._observe_real_transition = lambda *_: None
    state = torch.zeros(2, 71)
    state[:, 3] = 1.
    applied = torch.full((2, 29), -2.)
    def snapshot(action):
        memory = torch.zeros(2, runner.layout.memory_dim)
        memory[:, :29] = action
        return NS(memory=memory, physics=torch.zeros(2, 33), valid=torch.ones(2, dtype=torch.bool),
                  state=state, context=torch.zeros(2, 887), height=torch.zeros(2, 16, 16))
    before = snapshot(torch.zeros_like(applied))
    after = snapshot(applied)
    following = snapshot(applied)
    following.memory[1] = 0.
    reads = iter((before,))
    runner.adapter = NS(read=lambda: next(reads), audit_transition=lambda *_: None)
    def collect(action, residual, **obs):
        assert obs['before'] is before
        runner.collector.last_following = following
        torch.testing.assert_close(obs['sensor'], pack_sensor(old_history[:, -1], depth))
        torch.testing.assert_close(obs['alignment_contact'], contact_features(_frame()))
        assert not torch.allclose(action, applied)
        done = torch.tensor([False, True])
        runner.adapter.capture = after, None, done, ~done & False, None
        return None, torch.ones(2), done, ~done & False
    runner.collector = NS(collect=collect, last_continuation=torch.tensor([True, False]))
    assert runner.collect(1) == 1.
    torch.testing.assert_close(runner.sensor_memory, sensor.commit(belief, applied, torch.tensor([False, True])))
    torch.testing.assert_close(runner.history[0, :-1], old_history[0, 1:])
    assert runner.history[0, -1, 61:90].eq(-2.).all() and runner.history[1].eq(0.).all()


def test_three_kl_edges_are_balanced_independently():
    torch.manual_seed(9)
    star, q, p = [Gaussian(torch.randn(3, 8, dtype=torch.float64, requires_grad=True),
                           (.2 + torch.rand(3, 8, dtype=torch.float64)).requires_grad_()) for _ in range(3)]
    variables = (*star, *q, *p)
    base = shared_kl(star, q, p, balance=.8, free_nats=0.)
    for weight in (.1, .5, 1.):
        triangular = shared_kl(star, q, p, balance=.8, free_nats=0., view_kl=weight)
        direct = (triangular * (2. + weight) - 2.*base) / weight
        expected = kl_divergence(Normal(*star), Normal(*q)).sum(-1)
        torch.testing.assert_close(direct, expected, rtol=1e-5, atol=1e-4)
        actual = torch.autograd.grad(direct.sum(), variables, retain_graph=True)
        reference = torch.autograd.grad(expected.sum(), (*star, *q))
        for i, g in enumerate(actual):
            target = (.2 if i < 2 else .8)*reference[i] if i < 4 else torch.zeros_like(g)
            torch.testing.assert_close(g, target, rtol=2e-5, atol=5e-5)
    torch.testing.assert_close(shared_kl(q, q, q, view_kl=.5), q.mean.new_full((3,), .5))


def test_lateral_envelope_sweeps_closing_wall_but_ignores_floor_and_misses():
    from rsl_rl.triview_rssm.mechanics import side_envelope
    frame = _frame()
    c = frame.contacts
    rotation = frame.frames.rotation
    assert not side_envelope(c, rotation).any()
    c.normal[..., 0, :] = torch.tensor([1., 0., 0.])
    c.gap[..., 0] = .023
    c.velocity[0, ..., 0, 0] = -1.
    c.velocity[1, ..., 0, 0] = 1.
    c.gap.requires_grad_()
    e = side_envelope(c, rotation).view(2, 2, 2, 4)
    assert e[0, 0, 1, 0] > e[0, 0, 0, 0] > e[1, 0, 1, 0]
    assert not e[..., 1:].any()
    assert torch.autograd.grad(e.sum(), c.gap)[0][..., 0].lt(0.).all()
    duplicate = ContactSet(*(torch.cat((x, x), dim=2) for x in c))
    torch.testing.assert_close(e.flatten(1), side_envelope(duplicate, rotation))
    assert not side_envelope(c._replace(valid=torch.zeros_like(c.valid)), rotation).any()
    assert contact_features(frame).shape == (2, 56)


def test_five_step_rollout_and_replanning_with_tail_feedback():
    torch.manual_seed(199)
    cfg = RSSMConfig(memory_dim=24, latent_dim=8)
    sensor = SensorRSSM(cfg).requires_grad_(False)
    policy = RSSMPolicy(SmallBase(), cfg)
    nn.init.normal_(policy.actor.film[-1].weight, std=.1)
    history, ref = torch.randn(3, 10, 93), torch.randn(3, 10, 64)
    belief = Belief(torch.randn(3, 24), torch.randn(3, 8))
    actions, base = torch.randn(3, 5, 29), torch.randn(3, 29)
    baseline = sensor.counterfactual(belief, base, actions).reshape(3, 2, 5, 12)
    changed = actions.clone()
    changed[:, -1] += 1.
    effect = sensor.counterfactual(belief, base, changed).reshape_as(baseline)
    torch.testing.assert_close(baseline[:, :, :-1], effect[:, :, :-1], atol=0., rtol=0.)
    assert (baseline[:, :, -1]-effect[:, :, -1]).abs().max() > 1e-4
    # Roll out the proposed branch manually, assimilating no future observations.
    state = belief
    for k in range(5):
        h = sensor.advance(state, actions[:, k])
        torch.testing.assert_close(baseline[:, 0, k], sensor.forecast(h))
        state = Belief(h, sensor.prior(h).mean)
    with pytest.raises(ValueError):
        sensor.counterfactual(belief, base, actions[:, :4])
    result = policy(history, ref, sensor, belief)
    assert result.residual_chunk.shape == (3, 5, 29)
    assert policy.base.calls == 1
    torch.testing.assert_close(result.action, result.base_action+result.residual_chunk[:, 0])
    # No consistency loss here. Every tail row must influence the command via FiLM alone.
    result.action.square().sum().backward()
    grad = policy.actor.output.weight.grad.reshape(5, -1)
    assert grad.isfinite().all() and grad.norm(dim=1).gt(0.).all()
    assert all(p.grad is None for p in sensor.parameters())
    with torch.no_grad():
        policy.actor.output.bias[-29:] += 1.
        after = policy(history, ref, sensor, belief)
        assert (result.action-after.action).abs().max() > 1.e-7
    policy.set_feedback(False)
    first = policy(history, ref, sensor, belief)
    with torch.no_grad():
        policy.actor.output.bias[-29:] += 1.
    torch.testing.assert_close(first.action, policy(history, ref, sensor, belief).action)
    hold = RSSMPolicy(SmallBase(), replace(cfg, action_chunk=False, forecast_steps=2))
    assert hold(history, ref, SensorRSSM(replace(cfg, forecast_steps=2)), belief).residual_chunk.shape == (3, 1, 29)


def test_chunk_consistency_stops_at_cut_and_detaches_future_commands():
    from rsl_rl.triview_rssm.policy import chunk_consistency_loss
    chunks = torch.randn(7, 3, 5, 29, requires_grad=True)
    valid = torch.ones(7, 3, dtype=torch.bool)
    valid[2:, 1] = False
    cuts = torch.zeros_like(valid)
    cuts[3, 0] = True
    loss = chunk_consistency_loss(chunks, valid, cuts)
    loss.backward()
    grad = chunks.grad
    assert loss.isfinite() and not grad[:, :, 0].any()
    assert grad[0, 0, 3].norm() > 0. and not grad[0, 0, 4].any()
    assert not grad[3:, 0].any() and not grad[1:, 1].any()
    assert not grad[-1].any() and grad[0, 2, 4].norm() > 0.
    assert chunk_consistency_loss(chunks, ~torch.ones_like(valid), cuts) == 0.
    assert chunk_consistency_loss(chunks[:, :, :1], valid, cuts) == 0.


def test_residual_limit_applies_before_forecast_and_after_film():
    torch.manual_seed(31)
    cfg = RSSMConfig(memory_dim=24, latent_dim=8)
    sensor = SensorRSSM(cfg).requires_grad_(False)
    policy = RSSMPolicy(SmallBase(), cfg, residual_limit=.1)
    history, ref = torch.randn(4, 10, 93), torch.randn(4, 10, 64)
    belief = Belief(torch.randn(4, 24), torch.randn(4, 8))
    nn.init.normal_(policy.actor.film[-1].weight, std=.05)
    with torch.no_grad():
        policy.actor.output.bias[::29] = 9.
        policy.actor.output.bias[1::29] = -9.
    chunks = []
    handle = policy.actor.output.register_forward_hook(lambda m, x, y: chunks.append(y))
    out = policy(history, ref, sensor, belief)
    handle.remove()
    assert len(chunks) == 2
    for chunk in chunks:
        assert chunk.abs().max() <= .1
        assert (chunk[:, ::29] > .099).all() and (chunk[:, 1::29] < -.099).all()
    torch.testing.assert_close(out.action, out.base_action + chunks[1][:, :29])
    out.action.square().sum().backward()
    assert torch.all(policy.actor.output.weight.grad.view(5, -1).norm(dim=1) > 0)
    assert policy.actor.film[-1].weight.grad.norm() > 0
    legacy = RSSMPolicy(SmallBase(), cfg, residual_limit=0.)
    legacy.load_state_dict(policy.state_dict(), strict=True)
    legacy.set_feedback(False)
    policy.set_feedback(False)
    unbounded = legacy(history, ref, sensor, belief).residual_chunk
    torch.testing.assert_close(policy(history, ref, sensor, belief).residual_chunk, .1*unbounded.tanh())


def test_real_residual_energy_is_per_start_and_excludes_invalid_lanes():
    from rsl_rl.world_model_teacher.compact_trainer import real_residual_energy
    from rsl_rl.world_model_teacher.trainer import ImaginedUpdateConfig
    for value in (-1., float('inf'), float('nan')):
        with pytest.raises(ValueError):
            ImaginedUpdateConfig(real_residual_coef=value)
    x = torch.tensor([[.3, .4], [float('nan'), 5.], [0., 0.]], requires_grad=True)
    keep = torch.tensor([True, False, True])
    loss = real_residual_energy(x, keep)
    torch.testing.assert_close(loss, torch.tensor(.125))
    loss.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[.3, .4], [0., 0.], [0., 0.]]))
    assert real_residual_energy(x, torch.zeros_like(keep)) == 0


def test_detach_sonic_preserves_actions_and_actor_and_belief_paths():
    sensor, policy = tiny()
    history = torch.randn(3, 10, 93, requires_grad=True)
    reference = torch.randn(3, 10, 64, requires_grad=True)
    belief = Belief(torch.randn(3, 24, requires_grad=True), torch.randn(3, 8, requires_grad=True))
    with frozen_parameters(sensor):
        old = policy(history, reference, sensor, belief)
        assert old.base_action.requires_grad
        policy.detach_sonic = True
        new = policy(history, reference, sensor, belief)
        for x, y in zip(new, old, strict=True):
            torch.testing.assert_close(x, y, rtol=0., atol=0.)
        assert not new.base_action.requires_grad
        new.action.square().sum().backward()
        # SmallBase is the only consumer of the reference. History and the
        # posterior also feed the residual branch directly.
        assert reference.grad is None
        for x in (history, *belief, policy.actor.output.weight, policy.actor.film[-1].weight):
            assert torch.isfinite(x.grad).all() and x.grad.norm() > 0.
        assert all(p.grad is None for m in (policy.base, sensor) for p in m.parameters())
