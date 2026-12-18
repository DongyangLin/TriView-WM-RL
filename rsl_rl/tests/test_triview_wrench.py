"""Analytic checks independent of Isaac Lab and GPUs."""
import importlib.util
from pathlib import Path

import pytest
import torch

from rsl_rl.triview_rssm.mechanics import ContactSet, direct_loads


def test_solver_wrench_shift_and_sign():
    wp = pytest.importorskip("warp")
    path = Path(__file__).resolve().parents[2] / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/world_model_wrench.py"
    spec = importlib.util.spec_from_file_location("wrench_labels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from types import SimpleNamespace

    # Shape IDs are scene-global. Clones of one link and multiple collision
    # shapes on it must share a bit; unrelated static objects are not terrain.
    scene = SimpleNamespace(body_label=['env_0/R', 'env_0/L', 'env_1/R', 'env_1/L'],
                            shape_body=torch.tensor([1, 0, -1, 0, 2, 3, -1]),
                            shape_label=['a', 'b', '/ground/mesh', 'c', 'd', 'e', '/fixture'])
    assert mod.contact_objects(scene, '/ground/mesh') == (['terrain', 'L', 'R'], [1, 2, 0, 2, 2, 1, -1])
    with pytest.raises(ValueError, match="terrain mesh"):
        mod.contact_objects(scene, '/missing')

    def arr(data, dtype=wp.int32):
        return wp.array(data, dtype=dtype, device="cpu")
    out = wp.zeros((1, 2, 4, 9), dtype=float, device="cpu")
    inputs = [arr([1]), arr([0]), arr([1]), arr([[0, 0, 1]], wp.vec3),
              arr([[2, 0, 10, 1, 2, 3]], wp.spatial_vector), arr([[3, 2, 0]], wp.vec3),
              arr([0]), arr([[0, 1]], wp.vec2i), arr([0, 1]),
              arr([[[2, 2, 0], [3, 1, 0]]], wp.vec3), arr([0, 1]), 2, out, None, None, None, None]
    wp.launch(mod._sum_contacts, dim=2, inputs=inputs, device="cpu")
    expected = torch.zeros(1, 2, 4, 9)
    expected[0, :, 2] = torch.Tensor([[2, 0, 10, 1, -8, 3, 0, 0, 10],
                                      [-2, 0, -10, -11, -2, -1, 0, 0, -10]])
    torch.testing.assert_close(wp.to_torch(out), expected)

    # Four simultaneous contacts, including one in the opposite shape order.
    # The negative sentinel must be ignored instead of indexing the last link.
    split = wp.zeros((1, 2, 4, 27), dtype=float, device="cpu")
    bits = wp.zeros((1, 2, 4), dtype=wp.uint64, device="cpu")
    errors = wp.zeros(1, dtype=int, device="cpu")
    out.zero_()
    inputs = [arr([5]), arr([0, 2, 0, 0, -1]), arr([1, 0, 3, 4, 0]),
              arr([[1, 0, 0]]*5, wp.vec3),
              arr([[v, 0, 0, 0, 0, 0] for v in (100, -200, 20, 5, 50)], wp.spatial_vector),
              arr([[0, 1, 0]]*5, wp.vec3), arr([0]*5), arr([[0, 1]]*5, wp.vec2i),
              arr([0, 1]), arr([[[0, 0, 0], [0, 0, 0]]], wp.vec3),
              arr([0, 1, -1, -1, -1]), 3, out, arr([1, 2, 0, 3, 40]), bits, split, errors]
    wp.launch(mod._sum_contacts, dim=6, inputs=inputs, device="cpu")
    groups = wp.to_torch(split).unflatten(-1, (3, 9))
    torch.testing.assert_close(groups.sum(-2), wp.to_torch(out))
    assert groups[0, 0, 3, :, 0].tolist() == [200., 100., 25.]
    assert groups[0, 1, 3, :, 6].tolist() == [0., -100., 0.]
    assert groups[0, 0, 3, :, 5].tolist() == [-200., -100., -25.]
    assert wp.to_torch(bits)[0, :, 3].tolist() == [1 | 4 | 8 | (1 << 40), 2]
    assert not wp.to_torch(errors).item()
    inputs[-4] = arr([1, 2, 0, 3, -1])
    wp.launch(mod._sum_contacts, dim=6, inputs=inputs, device="cpu")
    assert wp.to_torch(errors).item() == 1


def test_direct_airborne_and_rotation():
    gap = torch.zeros(2, 2, 6)
    v = torch.zeros(2, 2, 6, 3)
    valid = gap.bool()
    valid[0] = True
    c = ContactSet(gap, v, v, v, valid)
    yaw = torch.Tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).expand(2, -1, -1)
    raw = torch.ones(2, 72, requires_grad=True)
    load = direct_loads(c, yaw, raw, .02)
    assert all(not value[1].count_nonzero() for value in load)
    assert (load.force[0, ..., 0] < 0).all()
    assert (load.moment[0, ..., 1] > 0).all()
    sum(v.sum() for v in load).backward()
    assert raw.grad.isfinite().all() and raw.grad[0].count_nonzero() == 72


def test_mujoco_contact_wrench_matches_external_body_load():
    """Independent solver check with four contacts, off-centre COM and torsional friction."""
    mj = pytest.importorskip("mujoco")
    import numpy as np

    model = mj.MjModel.from_xml_string("""
    <mujoco><option cone="elliptic"/>
      <worldbody>
        <geom type="plane" size="1 1 .1" condim="6"/>
        <body pos="0 0 .048"><freejoint/>
          <geom type="box" pos=".04 0 0" size=".12 .05 .05" mass="2" condim="6"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mj.MjData(model)
    data.qvel[:] = [.2, 0., -.05, 0., 0., 2.]
    mj.mj_forward(model, data)
    mj.mj_rnePostConstraint(model, data)
    assert data.ncon == 4
    force, moment, intrinsic = np.zeros((3, 3))
    for i, contact in enumerate(data.contact):
        value = np.empty(6)
        mj.mj_contactForce(model, data, i, value)
        f, m = value.reshape(2, 3) @ contact.frame.reshape(3, 3)
        assert model.geom_bodyid[contact.geom[1]] == 1
        force += f
        moment += m + np.cross(contact.pos - data.xpos[1], f)
        intrinsic += m
    assert np.linalg.norm(intrinsic) > 1.e-6
    torque_com, net = data.cfrc_ext[1].reshape(2, 3)
    np.testing.assert_allclose(force, net, atol=1.e-8)
    np.testing.assert_allclose(moment, torque_com + np.cross(data.subtree_com[1] - data.xpos[1], net), atol=1.e-8)


@pytest.mark.parametrize("split", [False, True])
def test_wrench_label_stays_synchronized_through_ring_wrap(split):
    from rsl_rl.triview_rssm.replay import ContactSourceReplay, WrenchReplay
    from rsl_rl.world_model_teacher.compact_replay import CompactReplayConfig
    cfg = CompactReplayConfig(12, 1, (16, 16), 5, 493, ('a',), 10**7,
                              contact_impulse=True, recompute_geometry=True, side_contact=True)
    cls = ContactSourceReplay if split else WrenchReplay
    replay = cls(cfg, schema_id='labels')
    for i in range(15):
        data = {k: torch.zeros(1, *shape, dtype=dtype) for k, (shape, dtype) in replay.spec.items()}
        for k in ('action', 'wrench', 'episode_step'):
            data[k].fill_(i)
        if split:
            data['wrench_by_source'][..., 1, :].fill_(i)
            data['contact_object_bits'].fill_(1 << (i + 32))
        data['valid'].fill_(True)
        data['continuation'].fill_(True)
        replay.add(data, schema_id='labels')
    loaded = cls(cfg, schema_id='labels')
    loaded.load_state_dict(replay.state_dict())
    starts, envs = torch.tensor([0, 7]), torch.tensor([0, 0])
    batch = loaded.dynamics_windows(starts, envs, 5, 'cpu')
    assert batch.wrench.shape == (2, 5, 2, 4, 9)
    assert torch.equal(batch.wrench[..., 0, 0, 3], batch.action[..., 0])
    assert 'wrench' not in replay.history_fields and 'wrench' not in replay.imagination_fields
    if split:
        truth = loaded.contact_windows(starts, envs, 5)
        assert torch.equal(truth['wrench_by_source'].sum(-2), batch.wrench)
        assert torch.equal(truth['contact_object_bits'][..., 0, 0], 1 << (batch.action[..., 0].long() + 32))
        for name in ('wrench_by_source', 'contact_object_bits'):
            assert name not in replay.history_fields and name not in replay.imagination_fields


def test_direct_surface_uses_wall_only_when_present():
    gap = torch.zeros(2, 2, 6)
    v = torch.zeros(2, 2, 6, 3)
    n = v.clone()
    n[..., ::2, 2] = 1.
    n[..., 1::2, 0] = -1.
    valid = torch.ones_like(gap, dtype=torch.bool)
    valid[0, :, 1::2] = False
    c = ContactSet(gap, n, v, v, valid)
    raw = torch.zeros(2, 64, requires_grad=True)
    load = direct_loads(c, torch.eye(3).expand(2, -1, -1), raw, .02, surface_normals=True)
    assert not load.normal[0, ..., 0].count_nonzero()
    assert (load.normal[1, ..., 0] < 0).all()
    assert (load.normal[..., 2] > 0).all()
    load.normal.sum().backward()
    assert raw.grad.isfinite().all()


def test_pair_geometry_and_shared_internal_force():
    from types import SimpleNamespace as NS
    from rsl_rl.triview_rssm.foot_pair import FootPairLoad, pair_geometry

    # Two parallel 20 cm segments. The left foot approaches at 1 m/s.
    samples = torch.tensor([[[-.1, 0., 0.], [0., 0., 0.], [.1, 0., 0.]]]).repeat(2,1,1)
    radii = torch.full((2,3), .01)
    pos = torch.tensor([[[0., .035, 0.], [0., 0., 0.]], [[0., 1., 0.], [0., 0., 0.]]], requires_grad=True)
    velocity = torch.zeros_like(pos)
    velocity[:, 0, 1] = -1.
    frames = NS(position=pos, rotation=torch.eye(3).expand(2,2,3,3), linear_velocity=velocity,
                angular_velocity=torch.zeros_like(pos))
    gap, n, vn, point = pair_geometry(frames, samples, radii, .02)
    torch.testing.assert_close(gap[0], torch.tensor([.015, .010, .005, .0]))
    torch.testing.assert_close(n[..., 1], torch.ones_like(gap))
    torch.testing.assert_close(vn, -torch.ones_like(gap))
    torch.testing.assert_close(point[0, -1, 1], torch.tensor(.01))
    layer = FootPairLoad()
    terrain = NS(side_samples=samples, side_radii=radii)
    force, center = layer(frames, terrain, .02)
    torch.testing.assert_close(force.sum(1), torch.zeros_like(force[:, 0]))
    torque = torch.cross(center[:, None]-pos[:, :, None], force, dim=-1)
    origin_moment = torque + torch.cross(pos[:, :, None].expand_as(force), force, dim=-1)
    torch.testing.assert_close(origin_moment.sum(1), torch.zeros_like(torque[:, 0]))
    assert force[0,0,-1,1] > 0. and force[1].count_nonzero()==0
    force[0,0,-1,1].backward()
    assert pos.grad.isfinite().all() and pos.grad[0].norm()>0
    assert all(p.grad.isfinite().all() for p in layer.parameters())


def test_side_amplitude_substeps_conditional_gradient_and_outliers():
    from rsl_rl.world_model_teacher.compact_loss import side_amplitude_loss
    pred = torch.zeros(2,3,2,4,3)
    pred[..., 0] = 100.
    pred.requires_grad_()
    true = torch.zeros_like(pred)
    true[:, :, 0, 0, 0] = 5000.
    true[:, :, 0, 1, 0] = 2000.
    true[:, :, 1, 2, 0] = 30.
    true[:, :, 1, 3, 0] = 100.
    true[:, :, 1, 3, 2] = 100.
    loss = side_amplitude_loss(pred, true, torch.full((2,3,1), 3.), 1.)
    assert loss.shape == (2,3) and loss.isfinite().all()
    loss.sum().backward()
    grad = pred.grad
    assert (grad[:,:,0,0,0]<0).all() and (grad[:,:,1,2,0]>0).all()
    torch.testing.assert_close(grad[:,:,0,0],grad[:,:,0,1])
    assert grad[:,:,1,3].count_nonzero()==0 and grad[:,:,0,2:].count_nonzero()==0


def test_solver_input_times_and_steep_load_scale():
    gap = torch.full((1,2,2), .015)
    n = torch.zeros(1,2,2,3)
    n[...,0,2] = n[...,1,0] = 1.
    c = ContactSet(gap, n, torch.zeros_like(n), -n, torch.ones_like(gap, dtype=torch.bool))
    raw = torch.zeros(1,64,requires_grad=True)
    head = torch.nn.Linear(4,1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    load = direct_loads(c, torch.eye(3)[None], raw, .02, surface_normals=True, local_side=head)
    expected = 200.*torch.log(torch.tensor(2.))*torch.sigmoid((.004-.015+torch.arange(4)*.005)/.005)
    torch.testing.assert_close(load.normal[0,0,:,0], expected)
    load.normal.sum().backward()
    assert head.weight.grad.norm()>0 and raw.grad.isfinite().all()


def test_source_audit_mixed_hit_and_hidden_pair():
    path = Path(__file__).resolve().parents[2] / 'scripts/perceptive_sonic/audit_triview_sources.py'
    spec = importlib.util.spec_from_file_location('audit_sources', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sources = torch.zeros(1, 2, 2, 4, 3, 9)
    bits = torch.zeros(1, 2, 2, 4, dtype=torch.long)
    # A vertical load suppresses the aggregate stumble of the planted foot only.
    sources[0, 0, :, 3, 1, 0] = torch.tensor([120., -120.])
    sources[0, 0, 1, 3, 0, 2] = 400.
    bits[0, 0, :, 3] = torch.tensor([4, 1 | 2])
    # Opposing normal forces can also come from unrelated objects.
    sources[0, 1, 0, 3, 0, 0] = 80.
    sources[0, 1, 1, 3, 2, 0] = -80.
    bits[0, 1, :, 3] = torch.tensor([1, 8])
    sources[..., 6:] = sources[..., :3]
    data = dict(iteration=0, seed=42, feedback=False, action_noise=0., scene_fingerprint='test', audit={},
                contact_sources=dict(version=1, groups=['terrain', 'foot_pair', 'other_body'],
                                     object_bits=['terrain', 'L', 'R', 'knee'], feet=['L', 'R']),
                ratio=torch.full((1, 2, 1), 3.), minimum=1., terrain_names=[],
                wrench=sources.sum(-2), wrench_by_source=sources, contact_object_bits=bits,
                valid=torch.ones(1, 2, dtype=torch.bool))
    result = mod.summarize(data, data['wrench'][..., -1, 6:])
    assert result['final_hits'] == result['correct_hits'] == 3
    assert result['groups']['foot_pair']['independent_hidden'] == 1
    assert result['groups']['foot_pair']['dominant'] == 1
    assert result['other_partners'] == {'L': {}, 'R': {'knee': 1}}
    assert result['opposing']['precision'] == pytest.approx(1/3)
    bits[0, 0, 0, 3] = 0
    with pytest.raises(ValueError, match="Asymmetric"):
        mod.summarize(data)


def test_crossed_shank_reaction_and_gradients():
    from types import SimpleNamespace as NS
    from rsl_rl.triview_rssm.foot_pair import FootShankLoad, wrench_at
    from rsl_rl.triview_rssm.mechanics import contact_jacobian
    from rsl_rl.world_model_teacher.kinematics import ContactFrames, BodyState

    # The left foot grazes only the right shank. Its COM has a nonzero
    # velocity while the origin is stationary under rotation about world Z.
    foot_pos = torch.tensor([[[.02, .059, -.1], [.1, -1., -.1]]], requires_grad=True)
    R = torch.eye(3).expand(1, 2, 3, 3)
    axis = torch.tensor([[[0., 0., 1.], [0., 1., 0.]]])
    zero = torch.zeros_like(foot_pos)
    feet = ContactFrames(foot_pos, R, axis, zero, zero, zero)
    pos = torch.tensor([[[0., 2., 0.], [0., 0., 0.]]], requires_grad=True)
    spin = torch.tensor([[[0., 0., 0.], [0., 0., 2.]]])
    com = torch.full_like(pos, .01)
    bodies = BodyState(pos, R, torch.cross(spin, com, dim=-1), spin)
    terrain = NS(shank_ids=torch.tensor([1, 0]),
                 side_samples=torch.tensor([[[-.1, 0., 0.], [0., 0., 0.], [.1, 0., 0.]]]).repeat(2,1,1),
                 side_radii=torch.full((2,3), .01),
                 shank_samples=torch.tensor([[[.02,0.,-.2], [.02,0.,-.1], [.02,0.,0.]]]).repeat(2,1,1),
                 shank_radii=torch.full((2,3), .05))
    head = FootShankLoad()
    f, point, other = head(NS(frames=feet, bodies=bodies), terrain, com, .02)
    torch.testing.assert_close(other.linear_velocity, zero)
    assert (f[0, 0, :, 1] > 0).all() and f[0, 1].count_nonzero() == 0
    state = NS(position=torch.tensor([[.02, .7, .8]]))
    mask = torch.eye(2)
    q = wrench_at(f, point, feet.position)[..., :6] @ contact_jacobian(state, feet, mask)
    reaction = wrench_at(-f, point, other.position)[..., :6] @ contact_jacobian(state, other, mask.flip(0))
    net = (q + reaction).sum(1)
    torch.testing.assert_close(net[..., :6], torch.zeros_like(net[..., :6]), atol=4.e-5, rtol=0.)
    assert net[..., 6:].abs().max() > 0.
    f.sum().backward()
    for x in (foot_pos, pos, *head.parameters()):
        assert torch.isfinite(x.grad).all() and x.grad.count_nonzero()


def test_source_loss_isolated_masks_and_no_cross_training():
    from types import SimpleNamespace as NS
    from rsl_rl.world_model_teacher.compact_loss import source_wrench_losses
    cfg = NS(wrench_coef=1., side_amplitude=12.)
    pred = torch.zeros(1, 2, 2, 4, 3, 9)
    pred[..., 1, 6] = 20.
    pred.requires_grad_()
    real = torch.zeros_like(pred)
    real[..., 1, 6] = 300.
    # A simultaneous terrain load hides a collision in the net force.
    real[..., 0, 8] = 500.
    real[..., 2, 6] = 70.
    keep = torch.tensor([[True, False]])
    batch = NS(wrench_by_source=real, shank_valid=torch.zeros(1,2,2,4,dtype=torch.bool))
    losses = source_wrench_losses(pred, batch, keep, cfg, torch.full((1,2,1), 3.), 1.)
    assert losses['amplitude_foot_pair'][0,0] > 0 and losses['amplitude_terrain'].sum() == 0
    assert losses['wrench_foot_shank'].sum() == losses['amplitude_foot_shank'].sum() == 0
    (losses['amplitude_foot_pair'] + losses['wrench_foot_pair']).sum().backward()
    assert pred.grad[0, 0, ..., 1, 6].max() < 0
    assert pred.grad[..., 0, :].count_nonzero() == pred.grad[:, 1].count_nonzero() == 0


def test_source_replay_rejects_unrelated_body_for_shank_supervision():
    from rsl_rl.triview_rssm.replay import ContactSourceReplay
    from rsl_rl.world_model_teacher.compact_replay import CompactReplayConfig
    cfg = CompactReplayConfig(12, 1, (16, 16), 5, 493, ('a',), 10**7,
                              contact_impulse=True, recompute_geometry=True, side_contact=True)
    bank = ContactSourceReplay(cfg, schema_id="split")
    names = ["terrain", "left_ankle_roll_link", "right_ankle_roll_link",
             "left_knee_link", "right_knee_link", "elbow"]
    bank.enable_source_supervision(dict(version=1, groups=["terrain", "foot_pair", "other_body"],
                                        feet=names[1:3], object_bits=names))
    row = {k: torch.zeros(1, *shape, dtype=dtype) for k, (shape, dtype) in bank.spec.items()}
    row["valid"].fill_(True)
    row["contact_object_bits"][0] = torch.tensor([[0, 1 | 4 | 16, 8, 16 | 32], [1, 2 | 8, 16, 32]])
    row["wrench_by_source"].fill_(5.)
    bank.add(row, schema_id="split")
    batch = bank.dynamics_windows(torch.tensor([0]), torch.tensor([0]), 1, "cpu")
    assert batch.shank_valid.tolist() == [[[[True, True, False, False]] * 2]]
    assert torch.equal(batch.wrench_by_source[:, 0], row["wrench_by_source"])


def test_rollout_timing_compares_adjacent_physics_steps_and_stops_at_reset():
    from rsl_rl.world_model_teacher.compact_loss import contact_timing_loss

    p = torch.zeros(1, 3, 2, 4, 3)
    target = torch.zeros_like(p)
    # Onset one solver step too late, straddling a control step boundary.
    target[0, 0, 0, 3, 2] = 15.
    p[0, 1, 0, 0, 2] = 15.
    p.requires_grad_()
    valid = torch.tensor([[True, True, False]])
    err = contact_timing_loss(p, target, valid)
    # Envelope errors in the two samples are -.5 and +.5. The boundary jump is 1.
    torch.testing.assert_close(err, torch.tensor([[.5/8, 1.5/8, 0.]]))
    assert contact_timing_loss(target, target, valid).count_nonzero() == 0
    err.sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad[0, 1, 0, 0, 2] > 0
    assert p.grad[0, 2].count_nonzero() == 0


def test_impact_onsets_exclude_left_boundary_resets_and_double_matches(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.perceptive_sonic.summarize_triview_impacts import onset_counts
    truth = torch.tensor([[[1], [0], [1], [0], [1], [0], [1], [0]]], dtype=torch.bool)
    pred = torch.tensor([[[0], [0], [0], [1], [0], [0], [1], [0]]], dtype=torch.bool)
    valid = torch.ones(1,8,dtype=torch.bool)
    counts = onset_counts(pred, truth, valid)
    assert counts == dict(actual=3, predicted=2, exact=1, early=1, late=0)
    valid[:,3] = False
    assert onset_counts(pred, truth, valid) == dict(actual=2, predicted=1, exact=1, early=0, late=0)


def test_impact_pressure_is_causal_compressive_bounded_and_differentiable():
    from rsl_rl.triview_rssm.mechanics import impact_profile
    gap = torch.tensor([[.02, .0, -.002, -.006]], requires_grad=True)
    speed = torch.full_like(gap, -2., requires_grad=True)
    response = impact_profile(gap, speed, .002)
    static = impact_profile(gap, torch.zeros_like(gap), .002)
    assert (static[:, 1:] > static[:, :-1]).all()
    assert response[0, 1] > static[0, 1] and response[0, 0] < .001
    assert (impact_profile(gap - 10., speed * 100., .002) < 11.).all()
    response[0, 1].backward()
    assert gap.grad[0, 1] < 0 and speed.grad[0, 1] < 0
    assert not gap.grad[0, 2:].count_nonzero() and not speed.grad[0, 2:].count_nonzero()
    # Once fully compressed, zero velocity can still carry sustained force.
    hold = impact_profile(torch.full_like(gap, -.012), torch.zeros_like(gap), .002)
    assert hold.min() > 3.0


def test_impact_response_zero_in_air_and_legacy_state():
    from rsl_rl.triview_rssm.model import RSSMConfig, ContactRSSM
    cfg = RSSMConfig(split_wrench=True, direct_wrench=True, surface_normals=True, foot_pair=True,
                     local_side=True, wrench_coef=1., side_amplitude=12.)
    net = ContactRSSM(cfg, torch.nn.Identity())
    legacy = net.get_extra_state()
    del legacy["impact_timing"]
    net.set_extra_state(legacy)
    with pytest.raises(ValueError, match="Impact timing"):
        RSSMConfig(impact_timing=True)
    positions = torch.zeros(2, 2, 4, 3)
    axes = torch.zeros_like(positions)
    axes[..., 0::2, 2] = 1.
    axes[..., 1::2, 0] = 1.
    gap = torch.full((2, 2, 4), -.002)
    valid = torch.zeros_like(gap, dtype=torch.bool)
    valid[1] = True
    contacts = ContactSet(gap, axes, positions, positions, valid)
    raw = torch.zeros(2, 64, requires_grad=True)
    load = direct_loads(contacts, torch.eye(3).expand(2,3,3), raw, .02, surface_normals=True,
                        local_side=net.local_side, impact_timing=True)
    assert all(v[0].count_nonzero() == 0 for v in load)
    assert load.normal[1, ..., 0].min() > 0
    load.normal.sum().backward()
    assert raw.grad.isfinite().all() and raw.grad[1].count_nonzero()


def test_carry_gate_suppresses_only_repeated_boundary_impact():
    from rsl_rl.triview_rssm.mechanics import impact_profile

    gap = torch.full((3, 2, 4), -.002)
    speed = torch.full_like(gap, -2.)
    last = torch.zeros_like(gap[..., 0])
    last[:, 0] = 1.
    initial = impact_profile(gap, speed, .002)
    held = impact_profile(gap, speed, .002, last)
    torch.testing.assert_close(initial[..., 1:], held[..., 1:])
    torch.testing.assert_close(initial[:, 1], held[:, 1])
    assert (initial[:, 0, 0] > held[:, 0, 0]).all()
    torch.testing.assert_close(held[:, 0, 0], held[:, 0, 1])
    torch.testing.assert_close(initial, impact_profile(gap, speed, .002, torch.zeros_like(last)))


def test_actor_return_split_matches_original_lambda_one_recursion():
    from rsl_rl.world_model_teacher.compact_trainer import actor_prefix_stats, valid_prefix_returns

    torch.manual_seed(78)
    rewards = torch.randn(6, 5, requires_grad=True)
    terminals = torch.rand(6, 5)
    valid = torch.arange(6)[:, None] < torch.tensor([6, 0, 6, 2, 5])
    cut = torch.zeros_like(valid)
    cut[0, 0] = cut[2, 2] = True
    values = torch.randn(7, 5)
    def value(v):
        return valid_prefix_returns(rewards, terminals, v, valid, cut, .99, 1.)[0][valid[0]].mean()
    total = value(values)
    expected = value(torch.zeros_like(values))
    stats = actor_prefix_stats(rewards, terminals, valid, cut, .99, total)
    torch.testing.assert_close(stats['actor_wm_return'], expected)
    torch.testing.assert_close(stats['actor_bootstrap_return'], total - expected)
    assert stats['actor_effective_horizon'] == (1 + 3 + 2 + 5) / 4
    assert not any(t.requires_grad for t in stats.values())
    zero = actor_prefix_stats(rewards, terminals, torch.zeros_like(valid), cut, .99, total * 0.)
    assert all(t == 0 for t in zero.values())
