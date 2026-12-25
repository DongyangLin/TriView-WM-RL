"""Final-interval scalar labels, region registration and response gradient contracts."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from triview.rssm.contact_decoder import (
    GroupDecoder,
    GroupPrediction,
    LAYOUT,
    decode_impulse,
    encode_impulse,
    pool_witnesses,
    replace_normal,
    validate_layout,
)
from triview.rssm.contact_geometry import register_regions
from triview.rssm.decoders import V1Config
from triview.training.group_loss import impulse_response, supervised_impulse
from triview.training.kinematics import BodyState, CONTACT_FOOT_LINKS
from triview.training.state import unflatten_state


@pytest.mark.parametrize(
    "xy, z, measured_xy, expected_grad",
    [
        (0.0, 0.0, 0.0, 0.0),  # no force
        (0.043, 0.0, 0.0, 0.0),  # weak lateral load
        (1.0, 0.0, 0.0, 0.0),  # exactly at the floor
        (2.0, 1.0, 0.0, 0.0),  # below the terrain-dependent bound
        (4.0, 1.0, 0.0, 1.0 / 5.0),  # false positive
        (0.25, 0.0, 5.0, -4.0 / 1.25),  # missed positive
    ],
)
def test_stumble_hinge_boundary(xy, z, measured_xy, expected_grad):
    from triview.training.compact_loss import stumble_supervision

    pred = torch.tensor([[[xy, 0.0, z]]], requires_grad=True)
    measured = torch.tensor([[[measured_xy, 0.0, 0.0]]])
    args = pred, measured, 3.0, 1.0
    loss = stumble_supervision(*args, boundary_only=True)
    grad = torch.autograd.grad(loss.sum(), pred)[0]
    assert grad[0, 0, 0].item() == pytest.approx(expected_grad)
    if expected_grad == 0.0:
        assert loss.item() == 0.0 and not grad.any()
    legacy = stumble_supervision(*args)
    if measured_xy > 0.0:
        torch.testing.assert_close(loss, legacy)
        torch.testing.assert_close(grad, torch.autograd.grad(legacy.sum(), pred)[0])
    elif xy == 0.043:
        assert legacy.item() > 0.0 and torch.autograd.grad(legacy.sum(), pred)[0][0, 0, 0] > 0.0


def test_physical_inverse_and_surrogate_are_separate_from_direct_loss():
    x = torch.tensor([0.0, 1.0, 5.0, 50.0, 1.0e6])
    visible = torch.ones_like(x, dtype=torch.bool)
    torch.testing.assert_close(decode_impulse(encode_impulse(x), visible), x)
    raw = torch.tensor([-92.0, -0.01, -0.005, 0.0, 1000.0], requires_grad=True)
    impulse = decode_impulse(raw, visible)
    impulse.sum().backward()
    torch.testing.assert_close(raw.grad, torch.tensor([0.0, 0.0, 0.5, 1.0, 6.0]))
    assert impulse.isfinite().all() and not impulse[:4].any()
    loss = F.smooth_l1_loss(raw[0], encode_impulse(x[1]))
    assert torch.autograd.grad(loss, raw)[0][0] == -1
    assert not torch.autograd.grad(decode_impulse(raw, ~visible).sum(), raw)[0].any()


def test_pool_uses_metric_distances_and_closing_speed_with_finite_empty_groups():
    gap = torch.full((1, 30), 0.04, dtype=torch.double)
    gap[0, 0] = 0.0
    mask = torch.arange(2).view(1, 2, 1).expand(1, 2, 30) == 0
    score = torch.zeros_like(gap)
    points = torch.eye(30, dtype=gap.dtype)[None]
    features, weights, seen = pool_witnesses(points, score, gap, score, mask)
    assert weights[0, 0, 0].item() == pytest.approx(0.990365, abs=1.0e-6)
    assert seen.tolist() == [[True, False]] and not features[:, 1].any()
    speed = torch.ones_like(gap)
    speed[0, 1] += 4.0
    _, w, _ = pool_witnesses(points, score, gap, speed, mask)
    torch.testing.assert_close(w[0, 0, 0], w[0, 0, 1])
    assert torch.autograd.gradcheck(
        lambda d, s: pool_witnesses(points, score, d, s, mask)[1],
        (gap.requires_grad_(), speed.requires_grad_()),
    )


def fixture(active=CONTACT_FOOT_LINKS):
    from triview.sim.backend.impulse import group_table

    names = (*CONTACT_FOOT_LINKS, "left_knee_link", "right_knee_link", "left_wrist_yaw_link")
    shapes = [(i, i, 0.02, [0.0, 0.0, 0.0], [0.0, 0.0, 0.01]) for i in range(len(names))]
    shapes.append((5, 0, 0.01, [0.0, 0.0, 0.03], [0.0, 0.0, 0.04]))
    table = group_table(names, shapes)
    cfg = V1Config(
        names,
        (0, 1),
        (),
        4,
        physics_dt=0.005,
        substeps=4,
        student_depth=True,
        action_value=True,
        contact_spec=register_regions(table, active, names),
        **LAYOUT,
    )
    return cfg, table


def test_portable_schema_and_shared_geometry_with_more_active_regions():
    cfg, table = fixture()
    meta = dict(dynamics_config=vars(cfg), group_table=table, group_hash=table["hash"], **LAYOUT)
    validate_layout(meta)
    with pytest.raises(ValueError):
        validate_layout(dict(meta, contact_layout="old"))
    with pytest.raises(ValueError):
        validate_layout(dict(meta, group_table=dict(table, dt=0.02)))
    with pytest.raises(ValueError):
        register_regions(table, ("unknown",), cfg.regions)
    from triview.rssm.contact_decoder import table_hash

    mixed = dict(table, keys=[*table["keys"], (cfg.regions[0], cfg.regions[1])])
    mixed["hash"] = table_hash(mixed)
    spec = dict(cfg.contact_spec, group_hash=mixed["hash"])
    old = dict(
        meta, group_table=mixed, group_hash=mixed["hash"], dynamics_config=dict(vars(cfg), contact_spec=spec)
    )
    with pytest.raises(ValueError):
        validate_layout(old)
    old["contact_layout"] = old["dynamics_config"]["contact_layout"] = "last_group_impulse_v1"
    validate_layout(old, controller_only=True)
    with pytest.raises(ValueError):
        validate_layout(old)
    small = GroupDecoder(cfg)
    assert small.geometry.group_ids.tolist() == [0, 1, 2, 3]
    large = GroupDecoder(fixture(cfg.regions)[0])
    large.load_state_dict(small.state_dict())
    assert large.geometry.group_ids.unique().numel() == len(table["keys"])
    assert large.geometry.strata.tolist() == [0, 1] * len(cfg.regions)
    assert large.geometry.coverage.all()
    assert [l.in_features for l in large.loads if isinstance(l, torch.nn.Linear)] == [67, 64, 32]
    initial = torch.randn(3, len(cfg.regions), 15)
    result = replace_normal(
        initial, small.geometry.regions, torch.randn(3, 2, 3), torch.eye(3).expand(3, 3, 3)
    )
    assert torch.equal(result[:, 2:], initial[:, 2:])
    assert torch.equal(result[..., :7], initial[..., :7]) and torch.equal(result[..., 10:], initial[..., 10:])


def test_grouped_forward_and_gradients():
    cfg, table = fixture()
    decoder = GroupDecoder(cfg)
    b = 4
    state = torch.zeros(b, 71)
    state[:, 3] = 1.0
    state = unflatten_state(state)
    com = torch.zeros(b, len(cfg.regions), 3)
    position = com.clone()
    position[:, :, 0] = torch.arange(len(cfg.regions)) * 0.03
    bodies = BodyState(position, torch.eye(3).expand(b, len(cfg.regions), 3, 3), com, com)

    def contacts(frames, samples, radii):
        gap = torch.rand(b, len(samples), 8) * 0.01
        point = torch.rand(*gap.shape, 3)
        return SimpleNamespace(
            gap=gap, point=point, normal=F.normalize(point, dim=-1), velocity=point, valid=gap >= 0
        )

    task = SimpleNamespace(
        grounded_terrain=SimpleNamespace(mesh=SimpleNamespace(contacts=contacts)),
        analytic=SimpleNamespace(kinematics=lambda s, c: bodies),
        physics=SimpleNamespace(com=lambda _: com),
        contact_friction=lambda x: x[:, 0],
    )
    x = torch.rand(b, 1024, requires_grad=True)
    pred, valid = decoder(task, state, state, x, x, torch.rand(b, 35))
    assert pred.raw.shape == (b, 4) and valid.all()
    truth = torch.ones(2, 2, len(table["keys"]))
    loss, _ = supervised_impulse(pred, truth, valid.reshape(2, 2))
    pairs = dict(impulses=truth, normal_xy=torch.zeros(2, 2, 2, 2), impulse_valid=valid[:2])
    paired, count, _ = impulse_response(pred, pairs, valid[:2])
    assert count == 2
    grad = torch.autograd.grad(paired, (decoder.score.weight, decoder.loads[-1].weight), retain_graph=True)
    assert all(v.isfinite().all() and v.norm() > 0 for v in grad)
    assert torch.autograd.grad(loss, x)[0].norm() > 0


def test_group_balancing_empty_prefix_and_one_sided_response():
    raw = torch.tensor([[1.0, 1.0, 3.0], [1.0, 0.0, 0.0]], requires_grad=True)
    visible = raw.detach() > 0
    pred = GroupPrediction(
        raw,
        raw,
        visible,
        torch.zeros(2, 1, 3),
        torch.tensor([0]),
        torch.tensor([0, 1, 2]),
        torch.tensor([True]),
        torch.tensor([0, 0, 1]),
    )
    truth = torch.zeros(1, 2, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    assert supervised_impulse(pred, truth, mask)[0] == 1.5
    empty, _ = supervised_impulse(pred, truth, ~mask)
    assert empty == 0 and not torch.autograd.grad(empty, raw)[0].any()
    with pytest.raises(ValueError):
        supervised_impulse(pred, None, mask)
    truth[0, 0, 1] = 1.0
    truth[0, 1, 2] = 5.0  # True impact missed in the negative branch.
    keep = mask[:, 0]
    pairs = dict(impulses=truth, normal_xy=torch.zeros(1, 2, 1, 2), impulse_valid=keep)
    loss, count, metrics = impulse_response(pred, pairs, keep)
    assert count == 1 and metrics["missing"] == 1 and metrics["appeared"] == 1
    grad = torch.autograd.grad(loss, raw)[0]
    assert grad[0, 1] and not grad[:, 2].any() and not grad[1].any()
    swapped = pred._replace(raw=raw.flip(0), visible=visible.flip(0), impulse=raw.flip(0))
    reverse = impulse_response(swapped, dict(pairs, impulses=truth.flip(1)), keep)
    torch.testing.assert_close(reverse[0], loss)
    assert reverse[2]["disappeared"] == 1


def test_history_actor_uses_all_ten_frames_and_starts_at_sonic():
    from triview.rssm.controller import HistoryActor

    cfg, _ = fixture()
    actor = HistoryActor(cfg, None)
    assert sum(p.numel() for p in actor.parameters()) == 6286493
    history = torch.randn(2, 10, 93, requires_grad=True)
    args = (
        SimpleNamespace(scale=torch.ones(93)),
        (torch.randn(2, 336),),
        history,
        torch.randn(2, 10, 64),
        torch.randn(2, 29),
    )
    base, residual = actor(*args)
    assert torch.equal(base[:, 0], args[-1]) and not residual.any()
    torch.nn.init.normal_(actor.output.weight)
    actor(*args)[1].sum().backward()
    assert history.grad.norm(dim=-1).gt(0).all()


def test_external_contacts_split_before_reduction_and_reset():
    import warp as wp
    from triview.sim.backend.impulse import ExternalContactData, _accumulate, group_table
    from triview.rssm.contact import contact_targets

    assert len(group_table(tuple(range(14)), [])["keys"]) == 28
    wp.init()

    def arr(data, dtype=wp.int32):
        return wp.array(data, dtype=dtype, device="cpu")

    # Support and side on one foot, a much stronger self hit on both feet,
    # a second external object, a cross-world pair, unknown shape and bad normal.
    args = [
        arr([7]),
        arr([1, 0, 1, 2, 1, 1, 1]),
        arr([0, 1, 2, 3, 4, 5, 0]),
        arr(
            [[0, 0, 1], [1, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [float("nan"), 0, 0]], wp.vec3
        ),
        arr(
            [[0, 0, 200, 0, 0, 0], [-40, 0, 0, 0, 0, 0], [900, 0, 0, 0, 0, 0], [0, 30, 0, 0, 0, 0]]
            + [[0] * 6] * 3,
            wp.spatial_vector,
        ),
        arr([[1, 0, 0]] * 7, wp.vec3),
        arr([0] * 7),
        arr([[0, 1]] * 7, wp.vec2i),
        arr([0, 1]),
        arr([[[0, 0, 0]] * 2] * 2, wp.vec3),
        arr([-2, 0, 1, -2, 2, -1]),
    ]
    wrench = torch.zeros(2, 2, 4, 9)
    impulse = torch.zeros(2, 4)
    support = torch.zeros(2, 2, 3)
    bits = torch.zeros(2, 2, 4, dtype=torch.long)
    internal = torch.zeros(2, 2, 6)
    stats = torch.zeros(2)
    errors = torch.zeros(1, dtype=torch.int32)
    outputs = [wp.from_torch(x) for x in (wrench, impulse, support)] + [
        wp.from_torch(bits, dtype=wp.uint64),
        wp.from_torch(internal),
        wp.from_torch(stats),
        wp.from_torch(errors),
    ]
    wp.launch(_accumulate, dim=7, inputs=[*args, 3, *outputs], device="cpu")
    torch.testing.assert_close(impulse[0], torch.tensor([1.0, 0.2, 0.0, 0.15]))
    torch.testing.assert_close(
        wrench[0, 0, 3], torch.tensor([40.0, 0.0, 200.0, 0.0, -200.0, 0.0, 40.0, 0.0, 200.0])
    )
    assert support[0, 0].tolist() == [0.0, 0.0, 200.0] and not support[0, 1].any()
    assert stats.tolist() == [1.0, 900.0] and internal[0, :, 0].tolist() == [900.0, -900.0]
    assert errors.item() == 3 and not wrench[1].any()
    assert bits.sum() == 2
    # Isolated self contact never affects any of the 15 channels or source bits.
    args[0] = arr([3])
    args[1] = arr([-1, -1, 1])
    wp.launch(_accumulate, dim=3, inputs=[*args, 2, *outputs], device="cpu")
    assert not wrench[:, :, 2].any() and not bits[:, :, 2].any()
    target = contact_targets(wrench, torch.eye(3).expand(2, 3, 3))
    assert target[0, 0, 11:].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert target[0, 1, 10] == 30
    data = ExternalContactData(wrench, 3, torch.tensor([2, 0]))
    data.update(wrench, support)
    assert data.net_forces_w[0, 2].tolist() == [40.0, 0.0, 200.0]
    assert data.net_forces_w_history[0, :, 0, 1].tolist() == [30.0, 0.0, 0.0]
    assert data.current_contact_time[0, 2].item() == pytest.approx(0.005)
    assert data.current_air_time[1, 2].item() == pytest.approx(0.02)
    data.reset(torch.tensor([0]))
    assert not data.history[0].any() and not data.clocks[0].any() and not data.support_forces_w[0].any()
    assert data.clocks[1].any() and wrench[0].any()


def test_same_trunk_motion_and_control_endpoints_on_1024_transitions():
    from dataclasses import replace
    from triview.rssm.decoders import ExplicitDynamics
    from triview.training.state import integrate_velocity

    cfg, _ = fixture()
    default = ExplicitDynamics(replace(cfg, contact_layout=None, contact_spec=None))
    current = ExplicitDynamics(cfg)
    for key in ("trunk", "increment"):
        getattr(current, key).load_state_dict(getattr(default, key).state_dict())
    x = torch.randn(1024, default.trunk[0].in_features)
    state = torch.zeros(1024, 71)
    state[:, 3] = 1.0
    state = unflatten_state(state)

    def run(model):
        delta = model.increment(model.trunk(x))
        return delta, integrate_velocity(state, delta, cfg.substeps, cfg.physics_dt)

    torch.testing.assert_close(run(default), run(current), rtol=0, atol=0)


def _distributed_impulses(rank, rendezvous):
    import torch.distributed as dist
    from triview.training.distributed import average_gradients, weight_branch_gradients
    from triview.training.response import _merge

    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        # Local means are balanced separately even when all positive examples are on rank one.
        p = torch.nn.Parameter(torch.tensor(0.25))
        visible = torch.ones(3, 1, dtype=torch.bool)
        pred = GroupPrediction(
            p.expand(3, 1),
            p.expand(3, 1),
            visible,
            torch.zeros(3, 1, 3),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([True]),
            torch.tensor([0]),
        )
        labels = torch.zeros(3, 1, 1)
        labels[0] = float(rank)
        mask = torch.arange(3)[:, None] <= 2 * rank
        loss = supervised_impulse(pred, labels, mask)[0]
        loss.backward()
        weight_branch_gradients(((p,),), mask.sum()[None])
        main = (0.25 + 3 * (0.25 - torch.log(torch.tensor(2.0)) / 2)) / 4
        for valid in (rank, 0):
            before = p.grad.clone()
            numerator = 2 * p * valid
            totals = torch.stack((numerator.detach(), p.new_tensor(valid)))
            dist.all_reduce(totals)
            metrics = _merge(
                (p,), torch.autograd.grad(numerator, p), totals, {}, 0.1, 2, True, "impulse_response/"
            )
            average_gradients((p,))
            torch.testing.assert_close(p.grad, main + 0.2 * totals[1])
            assert metrics["impulse_response/global_valid"] == totals[1]
            p.grad = before
    finally:
        dist.destroy_process_group()


def test_two_rank_local_strata_and_global_response_denominators(tmp_path):
    torch.multiprocessing.spawn(_distributed_impulses, args=(str(tmp_path / "impulses"),), nprocs=2)


def test_large_actor_rejects_unsafe_second_graph_on_resume(monkeypatch):
    from contextlib import nullcontext
    from triview.rssm.actor_graph import ActorGraph

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for free, accepted in ((7.684, False), (9.5, True)):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (int(free * 2**30), 24 * 2**30))
        graph = ActorGraph()
        graph.captures = 1
        graph.prepare_second("cuda", full_history=True)
        assert (graph.second is not None) == accepted


def test_version_and_inspection_schedule():
    from scripts.diagnostics.contact_v14 import due
    from triview.sim.runner import TriViewTrainingConfig

    cfg = TriViewTrainingConfig(architecture="v1", v14=True)
    assert cfg.bounded_critic and cfg.action_value and cfg.v10 and cfg.critic_huber_delta == 0
    assert cfg.active_contact_regions == CONTACT_FOOT_LINKS
    assert [i for i in range(1001) if due(i)] == [0, 33, 99, 499, 999]
    with pytest.raises(ValueError):
        TriViewTrainingConfig(architecture="v1", v13=True, v14=True)


def test_side_only_hit_is_not_support_for_real_or_imagined_slip():
    from triview.sim.rewards.terrain import foot_slip_penalty, foot_stumble_penalty
    from triview.sim.rewards.grounded_physics import PhysicsRewardModel

    forces = torch.tensor([[[40.0, 0.0, 0.0]], [[0.0, 0.0, 40.0]]])
    support = forces.clone()
    support[0] = 0.0
    velocity = torch.full_like(forces, 0.1)
    data = SimpleNamespace(net_forces_w=forces, support_forces_w=support)

    class Scene(dict):
        sensors = {"contact_forces": SimpleNamespace(data=data)}

    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(body_lin_vel_w=velocity))))
    sensor = SimpleNamespace(name="contact_forces", body_ids=[0])
    asset = SimpleNamespace(name="robot", body_ids=[0])
    slip = foot_slip_penalty(env, sensor, asset)
    stumble = foot_stumble_penalty(env, sensor)
    assert slip[0] == 0 and slip[1] > 0
    assert stumble.tolist() == [1.0, 0.0]

    params = dict(
        undesired_contacts=dict(threshold=20.0),
        feet_acc=dict(cost_atten_alpha=0.0),
        foot_stumble=dict(ratio=3.0, min_xy_force=1.0),
        foot_slip=dict(force_threshold=15.0, sigma_s=0.25, max_penalty=1.0),
    )
    manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(params=params[name], weight=1.0))
    rewards = PhysicsRewardModel(manager, 0.02, ())
    zeros = torch.zeros(2, 1)
    result = rewards(
        SimpleNamespace(linear_velocity=velocity),
        [0],
        forces,
        zeros,
        zeros,
        zeros,
        smooth=False,
        support_norm=support.norm(dim=-1),
    )
    torch.testing.assert_close(result[:, 2:], 0.02 * torch.stack((stumble, slip), -1))
