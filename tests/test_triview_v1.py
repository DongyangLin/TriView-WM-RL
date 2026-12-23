"""V1 sensor boundary, reconstruction, trajectory constraints and first-order gradients."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from triview.rssm.command import shifted_command
from triview.rssm.contact import contact_targets
from triview.rssm.controller import Controller, TrajectoryPolicy
from triview.rssm.decoders import SensorModel, V1Config
from triview.rssm.reconstruction import DT, horizontal_speed, proprio_truth, reconstruct
from triview.rssm.trajectory import Trajectory, TrajectoryConfig, TrajectoryExploration
from triview.training.reward_contract import REWARD_DEPENDENCIES
from triview.training.reward_groups import grouped_rewards, smoothness
from triview.training.rotations import so3_exp
from triview.training.state import PhysicalState


class Base(nn.Module):
    calls = 0

    def forward(self, history, reference):
        self.calls += 1
        return history[:, -1, 3:32] + reference[:, 0, :29]


def controller(steps=3, head="absolute"):
    torch.manual_seed(61)
    cfg = V1Config(("L", "R"), (0, 1), (), 4, forecast_steps=steps, memory_dim=16, latent_dim=5)
    return Controller(
        SensorModel(cfg), TrajectoryPolicy(Base(), cfg, TrajectoryConfig(steps), residual_head=head)
    )


@pytest.mark.parametrize("steps", [1, 2, 5, 8])
def test_absolute_residual_chunk_independent_of_anchor_and_unprojected(steps):
    from triview.rssm.model import Belief

    c = controller(steps)
    actor = c.policy.actor
    assert actor.output.out_features == steps * 29 and actor.trajectory is None
    anchor = torch.full((2, 29), .7)
    h, z, history, _, _ = c.initial(2)
    args = (history, torch.randn(2, 10, 64), c.sensor, Belief(h, z), anchor, anchor)
    zero = c.policy(*args)
    torch.testing.assert_close(zero.action, zero.base_action)
    assert not zero.residual_chunk.any()
    values = torch.tensor([.1, -.1, .2, .05, -.03, .8, -.6, .4])[:steps, None].expand(-1, 29)
    actor.output.bias.copy_(values.flatten()).requires_grad_()
    d = c.policy(*args)
    torch.testing.assert_close(d.residual_chunk, values.expand(2, -1, -1))
    torch.testing.assert_close(d.action, (d.nominal_chunk + d.residual_chunk)[:, 0])
    grad, = torch.autograd.grad(d.action.sum(), actor.output.bias)
    torch.testing.assert_close(grad[:29], torch.full((29,), 2.))
    assert not grad[29:].any()


def test_absolute_actor_drops_residual_history_but_keeps_previous_action():
    from triview.rssm.model import Belief

    c = controller(5)
    actor = c.policy.actor
    assert actor.trunk[0].in_features == 93 + 29 + 64 + 16 + 5
    actor.output.weight.normal_()
    actor.nominal.weight.normal_()
    h, z, history, _, _ = c.initial(2)
    reference = torch.randn(2, 10, 64)
    args = (history, reference, c.sensor, Belief(h, z))
    a = torch.randn(2, 29)
    original = c.policy(*args, a, a)
    invalid = torch.full_like(a, float("nan"))
    torch.testing.assert_close(c.policy(*args, invalid, invalid), original)
    history[:, -1, 61:90] = a
    assert not torch.equal(c.policy(*args, a, a).residual_chunk, original.residual_chunk)


def test_discounted_energy_uses_valid_replans_only():
    from triview.training.compact_trainer import discounted_residual_energy

    chunks = torch.full((3, 2, 5, 29), 100.)
    chunks[:, :, 0] = torch.tensor([[1., 2.], [3., float("nan")], [4., float("nan")]])[..., None]
    chunks.requires_grad_()
    valid = torch.tensor([[True, True], [True, False], [True, False]])
    energy = discounted_residual_energy(chunks[:, :, 0], valid, .5)
    torch.testing.assert_close(energy, torch.tensor(29 * (1 + 4 + .5 * 9 + .25 * 16) / 2.75))
    energy.backward()
    assert not chunks.grad[:, :, 1:].any() and not chunks.grad[~valid].any()
    assert (chunks.grad[:, :, 0][valid] > 0).all()
    assert discounted_residual_energy(chunks[:, :, 0], torch.zeros_like(valid), .99) == 0
    for h in (1, 32):
        torch.testing.assert_close(
            discounted_residual_energy(torch.ones(h, 3, 29), torch.ones(h, 3, dtype=torch.bool), .99),
            torch.tensor(29.),
        )


def test_action_consistency_compensates_forecast_error_without_training_nominal():
    from triview.rssm.policy import chunk_consistency_loss

    residual = torch.zeros(6, 2, 5, 29, requires_grad=True)
    nominal = torch.arange(6.).view(6, 1, 1, 1).expand_as(residual).requires_grad_()
    valid = torch.ones(6, 2, dtype=torch.bool)
    valid[4:, 1] = False
    cut = torch.zeros_like(valid)
    cut[2, 1] = True
    assert chunk_consistency_loss(residual, valid, cut) == 0.
    loss = chunk_consistency_loss(residual, valid, cut, nominal=nominal)
    loss.backward()
    assert nominal.grad is None and not residual.grad[:, :, 0].any()
    assert (residual.grad[0, 0, 1:] < 0).all()
    assert not residual.grad[0, 1, 3:].any() and not residual.grad[2:, 1].any()
    corrected = residual.detach() + torch.arange(5.)[None, None, :, None]
    assert chunk_consistency_loss(corrected, valid, cut, nominal=nominal) == 0.


def test_truth_integration_uses_pelvis_frame_and_randomized_defaults():
    omega = torch.tensor([[0.0, 0.0, 2.0]])
    defaults = torch.randn(1, 2, 29)
    v = torch.tensor([[1.0, 2.0, 3.0]])
    state = PhysicalState(torch.zeros_like(v), so3_exp(omega), v, omega, *defaults.unbind(1))
    target = state._replace(
        rotation=so3_exp(omega * (1 + DT)), position=DT * v, joint_velocity=defaults[:, 1] + 2.0
    )
    prop = proprio_truth(target, defaults)
    assert prop.shape == (1, 67)
    torch.testing.assert_close(prop[:, 6:35], torch.zeros(1, 29))
    torch.testing.assert_close(reconstruct(state, prop, defaults), target)
    torch.testing.assert_close(horizontal_speed(prop[:, :3], prop[:, -3:]), v[:, :2].norm(dim=-1))


def test_contact_units_frame_and_last_three_history():
    steps = torch.zeros(1, 2, 4, 9)
    steps[:, 0, :, 0] = torch.tensor([4.0, 0.0, 2.0, 2.0])
    steps[:, 0, :, 5] = 3.0
    steps[:, 0, :, 8] = torch.tensor([20.0, 4.0, 1.0, 2.0])
    targets = contact_targets(steps, so3_exp(torch.tensor([[0.0, 0.0, torch.pi / 2]])))
    torch.testing.assert_close(
        targets[0, 0],
        torch.tensor([1.0, 0.0, -2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0, 1.0, 1.0]),
    )
    assert not targets[0, 1].any()


def test_rewards_partition_and_smoothness():
    names = tuple(reversed(REWARD_DEPENDENCIES))
    x = torch.randn(5, len(names))
    torch.testing.assert_close(grouped_rewards(x, names).sum(-1), x.sum(-1))
    for bad in (names[:-1], names[:-1] + ("unknown",), names[:-1] + names[:1]):
        with pytest.raises(ValueError):
            grouped_rewards(x, bad)
    a = torch.ones(2, 29)
    actual = smoothness(a, 2 * a, 0 * a, a, torch.tensor([False, True]), (-0.001, -0.06))
    torch.testing.assert_close(actual, torch.tensor([-0.029, -1.769]))


@pytest.mark.parametrize("steps", [1, 5, 8])
def test_feasible_quadratics_even_after_saturation(steps):
    curve = Trajectory(TrajectoryConfig(steps))
    anchor = torch.randn(100, 29) * 0.3
    raw = torch.randn(100, 2, 29)
    projected = curve.project(raw, anchor)
    torch.testing.assert_close(projected, curve.project(projected, anchor), rtol=1e-4, atol=1e-6)
    path = torch.cat((curve.anchor(anchor)[:, None], curve(projected, anchor)), 1)
    assert path.abs().max() <= 0.200001
    assert path.diff(dim=1).abs().max() <= 0.080001
    torch.testing.assert_close(raw[:, 0] * projected[:, 1], raw[:, 1] * projected[:, 0])


@pytest.mark.parametrize("step", [.08, None])
def test_no_amplitude_clamp_or_anchor_recovery(step):
    curve = Trajectory(TrajectoryConfig(limit=None, step_limit=step))
    anchor = torch.full((3, 29), .7)
    raw = torch.ones(3, 2, 29, requires_grad=True)
    projected = curve.project(raw, anchor)
    path = curve(projected, anchor)
    assert (path > .7).all()
    if step is None:
        assert projected is raw
        torch.testing.assert_close(path[:, -1], anchor + 2)
        gradient, = torch.autograd.grad(path[:, 0].sum(), raw)
        torch.testing.assert_close(gradient, curve.phi[0, :, None].expand_as(raw))
    else:
        assert torch.diff(path, dim=1, prepend=anchor[:, None]).abs().max() <= .080001
    assert torch.isfinite(curve.constrain_execution(path[:, -1], anchor)).all()


@pytest.mark.parametrize("steps", [1, 5, 8])
def test_exploration_telescopes_and_resets_lanes(steps):
    torch.manual_seed(91)
    curve = Trajectory(TrajectoryConfig(steps, limit=None, step_limit=None))
    anchor = torch.zeros(256, 29)
    noise = TrajectoryExploration(anchor, .1, .95)
    raw = torch.zeros(256, 2, 29)
    for _ in range(150):
        previous = anchor
        anchor = noise.sample(curve, raw, anchor)
    torch.testing.assert_close(anchor, noise.offset)
    assert anchor.std().item() == pytest.approx(.1, abs=.004)
    assert (anchor - previous).std().item() == pytest.approx(.03162, abs=.002)
    noise.reset(torch.arange(256) % 2 == 0)
    assert not noise.offset[::2].any()
    torch.testing.assert_close(noise.offset[1::2], anchor[1::2])
    assert not raw.any()


def test_noise_is_injected_before_projection(monkeypatch):
    curve = Trajectory(TrajectoryConfig(limit=None))
    anchor = torch.full((1, 29), .4)
    raw = torch.ones(1, 2, 29)
    noise = TrajectoryExploration(anchor, .2, 0.)
    monkeypatch.setattr(torch, "randn_like", lambda x: -torch.ones_like(x))
    # Offset cancels the raw velocity exactly, leaving only the acceleration.
    expected = raw.clone()
    expected[:, 0] = 0
    actual = noise.sample(curve, raw, anchor)
    torch.testing.assert_close(actual, curve(curve.project(expected, anchor), anchor)[:, 0])
    assert (actual - anchor).abs().max() <= .080001


def test_residual_quantiles_pool_valid_joints_and_omit_empty_groups():
    from triview.sim.logging.v1 import residual_statistics

    data = torch.tensor([[[1., 3.], [2., 4.]], [[9., 9.], [5., 5.]], [[100., 100.], [7., 7.]]])
    flat = torch.tensor([True, False, True])
    valid = torch.tensor([True, True, False])
    stats = residual_statistics([(data, flat, valid)])
    assert stats["Residual/FlatMean"] == 2 and stats["Proposal/RoughMean"] == 5
    assert stats["Residual/FlatP99"] == pytest.approx(2.98)
    assert stats["Residual/RoughP95"] == 9
    assert "Residual/RoughMean" not in residual_statistics([(data, flat, valid & flat)])


def test_gradient_fd_batch_invariance_and_no_second_derivative():
    curve = Trajectory(TrajectoryConfig()).double()
    proposal = (torch.randn(2, 2, 29, dtype=torch.double) * 0.001).requires_grad_()
    anchor = proposal[:, 0].detach()

    def score(d):
        return -(d - 0.002).square().sum((1, 2))

    corrected = curve.correct(proposal, anchor, score)
    single = curve.correct(proposal[:1], anchor[:1], score)
    torch.testing.assert_close(corrected.gradient[:1], single.gradient)
    eps = 1.0e-6
    basis = torch.eye(58, dtype=proposal.dtype).reshape(-1, 2, 29)
    fd = [(score(curve(proposal[:1] + s * eps * basis, anchor[:1]))) for s in (1, -1)]
    torch.testing.assert_close((fd[0] - fd[1]) / (2 * eps), single.gradient.flatten())
    assert not corrected.gradient.requires_grad
    corrected.coefficients.sum().backward()
    torch.testing.assert_close(proposal.grad, torch.ones_like(proposal))


def test_ascent_cap_and_lane_local_fallback():
    curve = Trajectory(TrajectoryConfig())
    p = torch.zeros(2, 2, 29)
    a = torch.zeros(2, 29)
    c = curve.correct(p, a, lambda d: d.sum((1, 2)) * torch.tensor([10.0, float("nan")]))
    assert c.fallback.tolist() == [False, True]
    assert not c.coefficients[1].any()
    torch.testing.assert_close(curve(c.coefficients, a)[0].amax(), torch.tensor(0.02))


def test_command_shifts_term_major_without_new_samples():
    command = torch.zeros(1, 10, 64)
    command[:, :, :58] = torch.arange(580.0).reshape(10, 58)
    actual = shifted_command(command, torch.eye(3)[None], 5, 5)
    for seq in actual[..., :58].reshape(2, 10, 29):
        torch.testing.assert_close(seq[-1], seq[-2])
    assert actual[0, 0, 0] == 29 and actual[0, 5, 0] == 319


def test_feedback_commit_reset_and_single_base_call():
    c = controller(1)
    cache = c.initial(2)
    obs = torch.randn(2, 64)
    inputs = (obs, torch.ones(2, 144), torch.zeros(2, 10, 64))
    out = c(*cache, torch.ones(2, 29), torch.ones(2, dtype=torch.bool), *inputs)
    assert c.policy.base.calls == 1 and c.policy.actor.nominal is None
    torch.testing.assert_close(out[0], obs[:, 3:32])
    executed = out[0] + 0.35
    nxt = c(*out[1:6], executed, torch.tensor([True, False]), *inputs)
    assert not nxt[5][0].any()
    torch.testing.assert_close(nxt[5][1], torch.full((29,), 0.35))
    torch.testing.assert_close(nxt[3][1, -1, 61:90], executed[1])
    torch.testing.assert_close(nxt[0][1], nxt[4][1])
    for i in range(len(nxt)):
        torch.testing.assert_close(nxt[i][0], out[i][0])


@pytest.mark.parametrize("head,limit,step", [
    ("quadratic", .2, .08), ("quadratic", None, .08), ("quadratic", None, None), ("absolute", None, None),
])
def test_actor_only_export(tmp_path, head, limit, step):
    from scripts.export import example, export

    c = controller(head=head)
    if head == "quadratic":
        c.policy.actor.trajectory = Trajectory(TrajectoryConfig(3, limit=limit, step_limit=step))
    c.policy.actor.output.bias.fill_(0.1)
    inputs = example(c)
    assert len(inputs) == 10
    with torch.inference_mode():
        expected = c(*inputs)
        assert len(expected) == 6 and (expected[0] - expected[4]).norm() > 0
        c.sensor.reward = nn.Identity()  # Fails if a reward prediction is requested.
        torch.testing.assert_close(c(*inputs), expected)
    path = tmp_path / "actor.pt2"
    export(c, path)
    program = torch.export.load(path)
    assert not any("reward" in k or "nominal" in k for k in program.state_dict)
    torch.testing.assert_close(program.module()(*inputs), expected)


def test_correction_fork_checks_only_declared_metadata_changes():
    from triview.sim.runner import v1_resume_metadata, v1_phases

    target = dict(config=dict(train_correction="none", horizon=32), phases=v1_phases("none"),
                  deployment="actor_only", sonic_sha256="expected")
    old = dict(config=dict(horizon=32), phases=v1_phases("physical"), deployment_speed="wm_horizontal",
               sonic_sha256="expected")
    assert v1_resume_metadata(target, old, True) == old
    assert v1_resume_metadata(target, target, False) == target
    physical = dict(target, config=dict(train_correction="physical", horizon=32), phases=v1_phases("physical"))
    assert v1_resume_metadata(physical, old, False) == old
    assert v1_resume_metadata(target, physical, True) == physical
    with pytest.raises(ValueError):
        v1_resume_metadata(target, old, False)
    with pytest.raises(ValueError):
        v1_resume_metadata(target, target, True)
    old["config"]["horizon"] = 8
    assert v1_resume_metadata(target, old, True) != old
    assert target["config"]["horizon"] == 32


def test_physical_graph_reuses_one_inner_window_across_collection_and_rollout(monkeypatch):
    from triview.rssm.actor_graph import ActorGraph
    from triview.rssm.model import Belief
    from triview.training import physical_rollout

    captures = []

    def capture(fn, sample, **kwargs):
        captures.append(sample)
        return fn

    def score(model, task, belief, state, memory, xi, contexts, actions, residuals, cfg, guard):
        assert not any(x.requires_grad for x in (*belief, *state, memory, xi, contexts))
        return (actions * contexts + residuals.square()).sum((1, 2))

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    monkeypatch.setattr(physical_rollout, "physical_return", score)
    graph = ActorGraph()
    curve = Trajectory(TrajectoryConfig())
    model, task = object(), object()
    anchor = torch.zeros(2, 29)
    proposal = torch.zeros(2, 2, 29, requires_grad=True)
    x = torch.ones(2, 3, requires_grad=True)
    belief = Belief(x, x)
    state = PhysicalState(x, torch.eye(3).expand(2, 3, 3), x, x, anchor, anchor)
    outputs = []
    for t in range(33):
        refs = torch.full((2, 5, 29), t * 1.e-4)

        def objective(d):
            return graph.physical_score(model, task, belief, state, x, x, refs, d + 1, d, curve.config, True)

        with torch.set_grad_enabled(t > 0):
            result = curve.correct(proposal, anchor, objective)
        torch.testing.assert_close(result.gradient, curve.phi.T @ refs)
        outputs.append(result.coefficients)
    assert len(captures) == graph.captures == 1
    torch.stack(outputs).sum().backward()
    torch.testing.assert_close(proposal.grad, torch.full_like(proposal, 32))


@pytest.mark.parametrize("head,feedback", [("absolute", False), ("quadratic", False), ("quadratic", True)])
def test_physical_objective_isolated_from_reward_head_and_frozen(head, feedback):
    from triview.rssm.decoders import KinematicRSSM
    from triview.training.compact_contract import CompactLayout
    from triview.training.compact_provider import CompactInputProvider
    from triview.training.compact_trainer import CompactStart, valid_prefix_returns
    from triview.training.physical_rollout import actor_rollout
    from triview.training.trainer import ImaginedUpdateConfig

    cfg = V1Config(("L", "R"), (0, 1), (2,), 4, forecast_steps=2, memory_dim=16, latent_dim=5)
    model = KinematicRSSM(cfg).requires_grad_(False)
    policy = TrajectoryPolicy(Base(), cfg, TrajectoryConfig(2), residual_head=head)
    policy.set_feedback(feedback)
    if policy.actor.absolute:
        with torch.no_grad():
            policy.actor.nominal.bias.fill_(.3)
            policy.actor.output.bias[:29].fill_(.05)
            policy.actor.output.bias[29:].fill_(.7)
    b = 3
    xyz, q = torch.zeros(b, 3), torch.zeros(b, 29)
    state = PhysicalState(xyz, torch.eye(3).expand(b, 3, 3), xyz, xyz, q, q)
    layout = CompactLayout(("joint_limit", "anti_shake_ang_vel"))
    memory = torch.zeros(b, layout.memory_dim)
    physics = SimpleNamespace(
        default_position=q[0], default_velocity=q[0], defaults=lambda _: torch.stack((q, q), 1)
    )
    provider = CompactInputProvider(layout, physics, q)
    sensor = torch.zeros(b, 10, 237)
    start = CompactStart(
        state,
        torch.zeros(b, 1, 16, 16),
        memory,
        sensor[..., :93],
        q,
        sensor_prefix=(sensor, q[:, None].expand(-1, 10, -1), torch.zeros(b, 10)),
        residual_velocity=q,
    )

    def step(model, p, context, m, xi, action, residual, *, bodies, source_rotation):
        total = p.state.joint_position.mean(-1) - 0.01 * action.square().sum(-1)
        flags = torch.zeros_like(total, dtype=torch.bool)
        next_memory = torch.cat((action, residual, m[:, 58:]), -1)
        return SimpleNamespace(
            total=total,
            next_memory=next_memory,
            failure=flags.float(),
            timeout=flags,
            clip_end=flags,
            bodies=bodies,
            analytic_components=torch.stack((total, total), 1),
        )

    task = SimpleNamespace(
        layout=layout,
        physics=physics,
        step=step,
        analytic_names=layout.reward_names,
        grounded_terrain=SimpleNamespace(torso=0, camera=lambda *_: sensor[:, 0, 93:]),
        bodies=lambda s, _: PhysicalState(*(x[:, None] for x in s)),
        terrain_observation=lambda *_: (start.geometry, torch.ones(b, dtype=torch.bool)),
        critic_features=lambda s, *_args, **kwargs: s.joint_position,
    )

    def run(check_energy=True, control=0.):
        horizon = 32 if policy.actor.absolute else 2
        before = policy.base.calls
        output = actor_rollout(
            model,
            task,
            policy,
            lambda x: x.mean(-1),
            provider,
            start,
            torch.zeros(horizon + policy.actor.chunk_size, b, layout.context_dim),
            ImaginedUpdateConfig(real_residual_coef=0. if control else .25, control_cost_coef=control),
            q,
            0.0,
        )
        assert policy.base.calls - before == horizon
        _, features, rewards, terminals, valid, bootstrap = output[7:13]
        targets = valid_prefix_returns(
            rewards, terminals, torch.cat((q[None], features)).mean(-1), valid, bootstrap, 0.99, 0.95
        )
        if control:
            assert output[-1] == 0
            cost = output[18][..., 13]
            torch.testing.assert_close(cost, torch.full_like(cost, control * 29 * .05**2))
            torch.testing.assert_close(rewards, output[15][..., 0] - cost)
        elif policy.actor.absolute and check_energy:
            torch.testing.assert_close(output[-1], torch.tensor(.25 * 29 * .05**2))
        if policy.actor.nominal is None:
            assert output[3] == 0 and not output[3].requires_grad
        elif policy.actor.absolute:
            tail, nominal = torch.autograd.grad(
                output[3], (policy.actor.output.weight, policy.actor.nominal.weight),
                allow_unused=True, retain_graph=True,
            )
            assert tail[29:].norm() > 0 and nominal is None
        gradient, trunk = torch.autograd.grad(output[0], (policy.actor.output.weight, policy.actor.trunk[0].weight))
        if policy.actor.absolute:
            assert not gradient[29:].any()
        assert gradient.norm() > 0
        assert bool(output[18][..., 10].sum() > 0) == feedback
        return output[0], targets, gradient[:29], features, trunk, valid

    first = run()
    model.sensor.reward = nn.Identity()  # Any call with the reward signature would fail.
    torch.testing.assert_close(first, run(), atol=0.0, rtol=0.0)
    assert all(p.grad is None for p in model.parameters())
    if policy.actor.absolute:
        from dataclasses import replace

        controlled = run(control=.01)
        cost = .01 * 29 * .05**2
        expected = first[0] - .25 * 29 * .05**2 + cost * sum(.99**t for t in range(32))
        torch.testing.assert_close(controlled[0], expected)
        torch.testing.assert_close(controlled[1][-1], first[1][-1] - cost)
        torch.testing.assert_close(controlled[1][0], first[1][0] - cost * sum((.99 * .95)**t for t in range(32)))
        old = policy.actor
        with torch.no_grad():
            old.output.weight[:29].normal_(std=.001)
        first = run(check_energy=False)
        assert first[4].norm() > 0
        policy = TrajectoryPolicy(Base(), replace(cfg, forecast_steps=1), TrajectoryConfig(1))
        assert policy.actor.nominal is None
        policy.actor.trunk.load_state_dict(old.trunk.state_dict())
        policy.actor.command.load_state_dict(old.command.state_dict())
        with torch.no_grad():
            policy.actor.output.weight.copy_(old.output.weight[:29])
            policy.actor.output.bias.copy_(old.output.bias[:29])
        torch.testing.assert_close(first, run(check_energy=False), atol=1.e-6, rtol=1.e-6)


def test_nominal_stops_at_terminal_and_ignores_later_frames():
    from triview.training.compact_contract import CompactLayout
    from triview.training.v1_loss import nominal_loss

    c = controller()
    layout = CompactLayout(())
    actions = torch.zeros(1, 3, 29)
    frames = torch.zeros(1, 3, 237)
    actions[:, 1] = 1.0
    actions[:, 2] = 100.0
    batch = SimpleNamespace(
        prefix=(frames, actions, torch.zeros(1, 3)),
        sensor=frames,
        base_action=actions,
        task_command=torch.zeros(1, 3, 10, 64),
        memory=torch.zeros(1, 3, layout.memory_dim),
        residual_velocity=torch.zeros_like(actions),
        mask=lambda: torch.tensor([[True, True, False]]),
    )
    loss, count, _ = nominal_loss(c.policy.actor, c.sensor, batch, layout)
    assert count == 1 and loss == 1.0


def wm_example(recursive, steps=3):
    from triview.rssm.decoders import KinematicRSSM
    from triview.rssm.mechanics import CONTACT_DIM
    from triview.training.compact_contract import CompactLayout
    from triview.training.compact_loss import CompactBatch
    from triview.training.state import unflatten_state

    torch.manual_seed(7)
    cfg = V1Config(("L", "R"), (0, 1), (2,), 4, forecast_steps=2, memory_dim=16, latent_dim=5,
                   wm_recursive_coef=recursive)
    model = KinematicRSSM(cfg)
    layout = CompactLayout(tuple(REWARD_DEPENDENCIES))
    task = SimpleNamespace(
        layout=layout,
        undesired_contact_count=1,
        physics=SimpleNamespace(defaults=lambda xi: xi.new_zeros(*xi.shape[:-1], 2, 29),
                                normalize=lambda x: x, default_position=torch.zeros(29), default_velocity=None),
        grounded_terrain=SimpleNamespace(torso=0, camera=lambda pos, rot: pos[:, :1].expand(-1, 144) + 1.),
        analytic=SimpleNamespace(foot_indices=(0,)),
        bodies=lambda s, _: PhysicalState(*(x[:, None] for x in s)),
    )
    state = torch.zeros(2, steps, 71)
    state[..., 3] = 1
    state = unflatten_state(state)
    action = torch.randn(2, steps, 29)
    sensor = torch.randn(2, steps, 237)
    flags = torch.zeros(2, steps, dtype=torch.bool)
    batch = CompactBatch(
        state,
        state,
        None,
        None,
        action,
        action,
        torch.zeros(2, steps, 33),
        None,
        torch.zeros(2, steps, layout.memory_dim),
        torch.zeros(2, steps, len(layout.reward_names)),
        layout.reward_names,
        torch.zeros(2, steps, 31),
        flags,
        flags,
        ~flags,
        sensor=sensor,
        prefix=(sensor[:, :1], action[:, :1], flags[:, :1].long()),
        alignment_contact=torch.zeros(2, steps, CONTACT_DIM),
        body_contact=torch.zeros(2, steps, 2, 15),
        task_command=torch.randn(2, steps, 10, 64),
        next_depth=torch.rand(2, steps, 144),
    )
    return model, task, batch


@pytest.mark.parametrize("recursive", [0., .25])
def test_wm_prior_cannot_see_later_sensors_or_commands(recursive):
    from triview.training.compact_loss import compact_multistep_loss

    model, task, batch = wm_example(recursive)
    state = batch.state
    losses = compact_multistep_loss(model, task, batch)
    losses["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    batch.sensor[:, 1:].normal_(10.0)
    batch.task_command[:, 1:].normal_(10.0)
    batch.alignment_contact.normal_(10.0)
    changed = compact_multistep_loss(model, task, batch)
    for key in losses:
        if key.startswith(("prior/", "recursive")):
            torch.testing.assert_close(losses[key], changed[key], atol=0, rtol=0)
    assert losses["kl"] != changed["kl"]
    if recursive:
        from triview.training.v1_loss import recursive_rollout, at

        assert losses["recursive/valid_transitions"] == 4
        assert losses["recursive_loss"] > 0
        first = torch.randn(2, 16, requires_grad=True)
        def run():
            return recursive_rollout(model, task, at(state, 0), batch.physics[:, 0],
                                     batch.action, batch.mask(), first)[0]
        model.zero_grad(set_to_none=True)
        hidden = run()
        hidden[:, -1].square().sum().backward()
        for tensor in (first, model.sensor.transition.weight_hh, model.sensor.posterior_head[0].weight,
                       model.sensor.proprio_head[-1].weight):
            assert tensor.grad.isfinite().all() and tensor.grad.norm() > 0
        assert all(p.grad is None for p in model.sensor.reward.parameters())
        batch.action[:, 2] += 1
        shifted = run()
        torch.testing.assert_close(hidden[:, :2], shifted[:, :2])
        assert not torch.equal(hidden[:, 2], shifted[:, 2])
        batch.episode_end[:, 0] = True
        stopped = compact_multistep_loss(model, task, batch)
        assert stopped["recursive_loss"] == stopped["recursive/valid_transitions"] == 0
        gradients = torch.autograd.grad(stopped["loss"], tuple(model.parameters()))
        batch.action[:, 1:] += 100
        changed = compact_multistep_loss(model, task, batch)
        torch.testing.assert_close(changed["loss"], stopped["loss"])
        torch.testing.assert_close(torch.autograd.grad(changed["loss"], tuple(model.parameters())), gradients)


def test_execution_and_replay_mask_after_discontinuity():
    from triview.rssm.replay import V1Replay
    from triview.training.compact_replay import CompactReplayConfig

    curve = Trajectory(TrajectoryConfig())
    result = curve.constrain_execution(torch.ones(3), torch.tensor([0.1, 0.25, -0.4]))
    torch.testing.assert_close(result, torch.tensor([0.18, 0.2, -0.12]))
    cfg = CompactReplayConfig(4, 1, (16, 16), 1, 1, ("a",), 1000000, region_count=2)
    replay = V1Replay(cfg, schema_id="v1")
    for t in range(4):
        row = {key: torch.zeros(1, *shape, dtype=dtype) for key, (shape, dtype) in replay.spec.items()}
        row["episode_step"].fill_(t)
        row["valid"].fill_(t != 2)
        row["episode_end"].fill_(t == 1)
        row["continuation"].fill_(t != 1)
        row["body_contact"].fill_(float("nan") if t == 2 else t)
        replay.add(row, schema_id="v1")
    index = torch.tensor([0])
    batch = replay.dynamics_windows(index, index, 4, "cpu")
    assert batch.mask().tolist() == [[True, True, False, False]]
    assert batch.body_contact[:, 1].eq(1.0).all() and not batch.body_contact[:, 2:].any()


def test_episode_memory_wrap_reset_padding_and_truncated_gradients():
    from triview.rssm.replay import V1Replay
    from triview.training.compact_replay import CompactReplayConfig

    c = controller(1)
    sensor = c.sensor
    cfg = CompactReplayConfig(40, 2, (16, 16), 1, 1, ("a",), 2000000, rssm_dim=16)
    replay = V1Replay(cfg, schema_id="episode")
    c.policy.actor.output.weight.normal_()
    h = torch.zeros(2, 16)
    with torch.no_grad():
        for t in range(64):
            row = {k: torch.zeros(2, *shape, dtype=dtype) for k, (shape, dtype) in replay.spec.items()}
            row["sensor"].normal_()
            row["sensor"][:, 93:].uniform_(.1, 2.5)
            row["action"].normal_()
            row["valid"].fill_(True)
            row["episode_id"][1] = int(t >= 60)
            row["episode_step"][:] = torch.tensor([t, t if t < 60 else t - 60])
            row["episode_end"][1] = t == 59
            row["continuation"] = ~row["episode_end"]
            row["wm_update_id"].fill_(t // 8)
            row["rssm_h_in"] = h
            replay.add(row, schema_id="episode")
            obs = row["sensor"]
            belief = sensor.observe(h, obs[:, :93], obs[:, 93:])
            h = sensor.commit(belief, row["action"], row["episode_end"])
    ids = torch.arange(2)
    starts = torch.full_like(ids, 39)
    for k in (0, 9, 32, 64):
        prefix, update = replay.filter_prefix(starts, ids, "cpu", k)
        lengths = prefix[2][:, -1]
        assert lengths.tolist() == [min(k, 39), min(k, 3)]
        torch.testing.assert_close(update, (63 - lengths) // 8)
        restored = sensor.observe(sensor.burn_in(*prefix), obs[:, :93], obs[:, 93:])
        torch.testing.assert_close(restored, belief, rtol=0, atol=0)
        args = (obs[:, :93], row["task_command"], row["base_action"])
        torch.testing.assert_close(c.policy.actor(sensor, restored, *args), c.policy.actor(sensor, belief, *args))
    batch = replay.dynamics_windows(starts, ids, 1, "cpu")
    obs, actions, steps, initial = batch.prefix
    sensor.burn_in(obs.requires_grad_(), actions, steps, initial.requires_grad_()).sum().backward()
    assert initial.grad is None and not obs.grad[:, :23].any() and not obs.grad[:, -1].any()
    assert obs.grad[0, 23:-1].norm() > 0 and not obs.grad[1, :29].any()
    replay.data["continuation"][(replay.ptr - 3) % cfg.steps, 0] = False
    prefix, _ = replay.filter_prefix(starts, ids, "cpu")
    assert prefix[2][:, -1].tolist() == [1, 3]
    torch.testing.assert_close(sensor.burn_in(*prefix), belief.memory)
    _, history, _ = replay.sample_imagination(8, 32)
    assert history["sensor"].shape[1] == 10
    assert replay.imagination_prefix(history, "cpu")[0].shape[1] == 33


@pytest.mark.parametrize("fault", ["joint", "gyro", "hidden", "depth"])
def test_recursive_failure_cuts_only_the_affected_lane(monkeypatch, fault):
    from triview.training.v1_loss import at, recursive_loss

    model, task, batch = wm_example(.25, steps=5)
    mask = batch.mask()
    first = torch.randn(2, 16, requires_grad=True)
    truth = proprio_truth(batch.next_state, task.physics.defaults(batch.physics))
    prior = [at(batch.next_state, t) for t in range(5)]

    def evaluate(use):
        loss, stats = recursive_loss(model, task, batch, use, first, truth, prior, batch.body_contact)
        grad, = torch.autograd.grad(loss, first)
        return loss.detach(), stats, grad

    # The reference ends lane 0 after its first transition. Lane 1 runs all five steps.
    stopped = mask.clone()
    stopped[0, 1:] = False
    expected, reference, expected_grad = evaluate(stopped)
    sensor = model.sensor
    target, method, call, channel, value = {
        "joint": (sensor, "proprio", 2, 6, 2.e4),
        "gyro": (sensor, "proprio", 2, 3, float("nan")),
        "hidden": (sensor, "advance", 1, 0, float("inf")),
        "depth": (task.grounded_terrain, "camera", 1, 0, float("nan")),
    }[fault]
    original = getattr(target, method)
    calls = 0

    def inject(*args):
        nonlocal calls
        calls += 1
        out = original(*args)
        if calls == call:
            out = out.clone()
            out[0, channel] = value
        return out

    monkeypatch.setattr(target, method, inject)
    actual, stats, grad = evaluate(mask)
    assert stats["recursive/nonfinite_or_invalid"] == int(fault != "depth")
    assert stats["recursive/invalid_depth"] == int(fault == "depth")
    assert stats["recursive/valid_transitions"] == stats["recursive/dropped_transitions"] == 4
    assert stats["prior/samples_5"] == 2
    assert stats["recursive/samples_2"] == stats["recursive/samples_5"] == 1
    for key in ("proprio_mae_2", "linvel_mae_5", "root_position_error_5", "foot_position_error_5"):
        torch.testing.assert_close(stats["recursive/" + key], reference["recursive/" + key])
    # Even after a prediction fault, DDP still weights the loss by real replay transitions.
    ratio = stopped.sum() / mask.sum()
    torch.testing.assert_close(actual, expected * ratio)
    torch.testing.assert_close(grad, expected_grad * ratio)
    assert not grad[0].any() and grad[1].norm() > 0


@pytest.mark.parametrize("size,start", [(32, 0), (50, 18), (74, 32), (200, 84)])
def test_prediction_audit_pairs_beliefs_and_noise(monkeypatch, size, start):
    from scripts.diagnostics.audit_v1 import audit_indices, prediction_audit
    from triview.rssm.replay import V1Replay
    from triview.training import v1_loss
    from triview.training.compact_replay import CompactReplayConfig

    cfg = CompactReplayConfig(size, 2, (16, 16), 1, 1, ("a",), 10000000, rssm_dim=16)
    replay = V1Replay(cfg, schema_id="episode")
    replay.size, replay.ptr = size, 17
    for tensor in replay.data.values():
        tensor.zero_()
    rows = (torch.arange(size) + replay.ptr) % size
    replay.data["episode_step"][rows] = torch.arange(size)[:, None] + 1
    replay.data["rssm_h_in"][rows] = torch.arange(size)[:, None, None] + 1.
    replay.data["valid"].fill_(True)
    replay.data["continuation"].fill_(True)
    replay.data["valid"][rows[start], 1] = False
    starts, envs = audit_indices(replay, 32)
    assert starts.tolist() == [start] and envs.tolist() == [0]
    batch = replay.dynamics_windows(starts, envs, 32, "cpu")
    runner = SimpleNamespace(replay=replay, model=None, task=None, device="cpu", wm_update_id=5)

    def probe(model, task, sample, mask):
        assert sample.action is batch.action
        return {"prior/anchor": sample.prefix[3][0, 0], "recursive/noise": torch.rand(())}

    monkeypatch.setattr(v1_loss, "sequence_loss", probe)
    before = torch.get_rng_state()
    report = prediction_audit(runner, starts, envs, batch)
    assert torch.equal(torch.get_rng_state(), before)
    cold, warm = report["cold_start"], report["refiltered"]
    assert cold["history_length"] == 0 and warm["history_length"] == min(32, start)
    assert cold["prior/anchor"] == start + 1
    assert warm["prior/anchor"] == start + 1 - min(32, start)
    assert warm["recursive/noise"] == cold["recursive/noise"]


def test_v8_schedule_and_cost():
    from triview.sim.runner import TriViewTrainingConfig
    from triview.training.trainer import ImaginedUpdateConfig

    cfg = TriViewTrainingConfig(architecture="v1", legacy_v8=True)
    assert (cfg.wm_only_iters, cfg.real_residual_coef, cfg.wm_window, cfg.horizon) == (1000, .01, 8, 32)
    assert [i for i in range(2000) if cfg.sonic_audit_due(i + 1)] == [999, 1499, 1999]
    old = TriViewTrainingConfig(architecture="v1", legacy_v7=True)
    assert old.episode_replay and not old.v8
    assert (old.wm_only_iters, old.real_residual_coef) == (300, .25)
    with pytest.raises(ValueError):
        ImaginedUpdateConfig(real_residual_coef=.25, control_cost_coef=.01)


def test_v8_stratified_wm_replay_and_unrestricted_actor_starts():
    from triview.rssm.replay import V1Replay
    from triview.training.compact_replay import CompactReplayConfig

    torch.manual_seed(42)
    cfg = CompactReplayConfig(12, 16, (16, 16), 1, 1, ("a",), 10000000, rssm_dim=16, sonic_stride=4)
    replay = V1Replay(cfg, schema_id="v8")
    replay.size = cfg.steps
    for tensor in replay.data.values():
        tensor.zero_()
    replay.data["valid"].fill_(True)
    replay.data["continuation"].fill_(True)
    replay.data["episode_step"][:] = torch.arange(12)[:, None]
    replay.data["action"][:, :, 0] = torch.arange(16)
    for _ in range(3):
        batch = replay.sample_dynamics_batch(128, 8, "cpu")
        assert batch.sonic_only.sum() == 32
        torch.testing.assert_close(batch.sonic_only, batch.action[:, 0, 0] % 4 == 0)
    _, _, ids = replay.sample_imagination(128, 32)
    assert (ids % 4 == 0).any() and (ids % 4 != 0).any()


def test_v8_sonic_comparison_keeps_early_failures_but_excludes_broken_windows():
    from scripts.diagnostics.audit_v1 import sonic_comparison

    # Full, Newton fall, predicted fall, timeout, external reset, invalid prediction.
    mask = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 0], [1, 0], [1, 1]], dtype=torch.bool)
    ends = torch.zeros_like(mask)
    ends[[1, 3], 0] = True
    terminated = ends.clone()
    terminated[3] = False
    failed = torch.arange(6) == 2
    rejected = torch.arange(6) == 5
    predicted = torch.tensor([2., 2., 1., 1., 99., 99.])
    actual = torch.tensor([2., 1., 3., 1., 0., 0.])
    row, endpoint = sonic_comparison(mask, ends, terminated, ~(failed | rejected), rejected, failed,
                                     predicted, actual)
    assert row["samples"] == 4 and row["incomplete"] == row["rejected"] == 1
    assert row["endpoints"] == 1 and endpoint[0]
    assert row["predicted_termination_rate"] == row["newton_termination_rate"] == .25
    assert row["return_mae"] == .75 and row["return_bias"] == -.25
    assert row["predicted_return"] == 1.5 and row["newton_return"] == 1.75


def test_v9_schedule_resume_and_legacy_defaults():
    from triview.sim.runner import TriViewTrainingConfig
    from triview.training.schedule import TrainingSchedule

    cfg = TriViewTrainingConfig(architecture="v1").for_num_envs(2048, 2)
    assert cfg.v9 and (cfg.warmup_steps, cfg.wm_only_iters, cfg.wm_updates, cfg.pi_batch) == (9, 0, 10, 2048)
    assert [i for i in range(1001) if cfg.sonic_audit_due(i)] == [500, 1000]
    schedule = TrainingSchedule(cfg.utd, cfg.wm_only_iters)
    assert schedule.actor_enabled(0)
    assert [schedule.collect_steps(cfg.warmup_steps) for _ in range(2)] == [9, 2]
    resumed = TrainingSchedule(cfg.utd, cfg.wm_only_iters)
    resumed.load_state_dict(schedule.state_dict())
    assert [resumed.collect_steps(cfg.warmup_steps) for _ in range(2)] == [3, 2]
    TriViewTrainingConfig(architecture="v1", warmup_steps=8)
    for kwargs in (dict(warmup_steps=7), dict(warmup_steps=9, legacy_v8=True), dict(buffer_steps=32)):
        with pytest.raises(ValueError):
            TriViewTrainingConfig(architecture="v1", **kwargs)


def test_v9_world_frame_substeps_and_bryson_loss():
    from triview.training.state import integrate_velocity, velocity_increment
    from triview.training.v1_loss import state_error

    p, q = torch.zeros(1, 3), torch.zeros(1, 29)
    rotation = so3_exp(torch.tensor([[0., 0., torch.pi / 2]]))
    start = PhysicalState(p, rotation, p + 1, p, q, q + .5)
    delta = torch.zeros(1, 35)
    drift = integrate_velocity(start, delta, 4, .005)
    torch.testing.assert_close(drift.position, p + .02)
    torch.testing.assert_close(drift.joint_position, q + .01)
    delta[0, [0, 3]] = 1.
    delta[:, 6:] = 2.
    delta.requires_grad_()
    end = integrate_velocity(start, delta, 4, .005)
    torch.testing.assert_close(end.position, torch.tensor([[.02, .0325, .02]]))
    torch.testing.assert_close(end.rotation, so3_exp(torch.tensor([[0., .0125, 0.]])) @ rotation)
    torch.testing.assert_close(end.joint_position, q + .035)
    torch.testing.assert_close(velocity_increment(start, end, rotation), delta)
    expected = end._replace(position=end.position + .01, joint_position=end.joint_position + .1,
                            joint_velocity=end.joint_velocity + 3.14, linear_velocity=p, angular_velocity=p)
    torch.testing.assert_close(state_error(end, expected), torch.tensor([61. / 70]))
    state_error(end, start).sum().backward()
    assert delta.grad.isfinite().all() and delta.grad.norm() > 0


def test_v9_dynamics_is_causal_and_does_not_write_belief():
    from dataclasses import replace
    from triview.rssm.decoders import KinematicRSSM
    from triview.rssm.mechanics import ContactSet, MeshFrame
    from triview.training.v1_loss import dynamics_loss

    old, task, batch = wm_example(.25)
    model = KinematicRSSM(replace(old.config, substeps=4, physics_dt=.005))
    assert old.dynamics is None and model.dynamics.trunk[0].in_features == 474
    b = 2
    xyz = torch.zeros(b, 2, 2, 3)
    frames = SimpleNamespace(position=xyz[:, :, 0], rotation=torch.eye(3).expand(b, 2, 3, 3))
    contacts = ContactSet(xyz[..., 0], xyz, xyz, xyz, xyz[..., 0].bool())
    frame = MeshFrame(frames, None, contacts, torch.ones(b, dtype=torch.bool))
    observations = []
    def geometry(state, xi):
        observations.append(state)
        valid = torch.tensor([len(observations) != 2, True])
        return None, xi.new_zeros(b, 1, 16, 16), valid, frame
    task.terrain_contact_observation = geometry
    batch.action.requires_grad_()
    batch.episode_end[1, 1] = True
    loss, info = dynamics_loss(model, task, batch, batch.mask())
    assert info["dynamics/valid"] == 3 and info["dynamics/dropped"] == 2
    loss.backward()
    assert batch.action.grad[0, 0].norm() > 0 and not batch.action.grad[0, 1:].any()
    assert not batch.action.grad[1, 2].any()
    assert all(p.grad is None for p in model.sensor.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.dynamics.parameters())
    first = observations.copy()
    observations.clear()
    changed = replace(batch, next_state=batch.next_state._replace(position=batch.next_state.position + 10.),
                      body_contact=batch.body_contact + .5, sensor=batch.sensor + 1., memory=batch.memory.clone())
    changed.memory[:, 1:] += 20.
    other, _ = dynamics_loss(model, task, changed, changed.mask())
    assert other > loss
    torch.testing.assert_close(first, observations)


def test_v9_paired_returns_exclude_invalid_and_ties():
    from scripts.diagnostics.eval_v1 import paired_gains

    valid = torch.tensor([True, True, True, False])
    base = dict(valid=valid, wm_return=torch.zeros(4), newton_return=torch.zeros(4))
    policy = dict(valid=~torch.zeros_like(valid), wm_return=torch.tensor([2., -2., .0001, 100.]),
                  newton_return=torch.tensor([1., 1., 2., 200.]))
    result = paired_gains({0.: base, 1.: policy}, torch.ones_like(valid))
    assert result["valid"] == 3 and result["x1"]["near_zero"] == 1
    assert result["x1"]["sign_agreement"] == .5
    assert result["x1"]["mean_near_zero"] == 1 and "mean_sign_agreement" not in result["x1"]
    assert result["x1"]["newton_gain"] == pytest.approx(4/3)


def test_v9_subbatch_replay_matches_global_means_and_gradients():
    from triview.training.compact_trainer import CompactStart, actor_batch

    batch = 2048
    indices = torch.arange(batch)
    x = (indices / batch).unsqueeze(-1)
    start = CompactStart(PhysicalState(*(x for _ in range(6))), x, x, x, x,
                         sensor_prefix=(x,), residual_velocity=x)
    weight = nn.Parameter(torch.tensor(.7))
    noise = []

    def rollout(model, task, policy, critic, provider, local, refs, cfg, kernels, upper, flat, delta):
        torch.testing.assert_close(provider.physics, local.physics)
        torch.testing.assert_close(refs[0], local.history)
        start = local.history[:, 0]
        draw = torch.rand_like(start)
        noise.append(draw)
        out = (start * weight + delta[:, 0] + draw).square()
        use = start > .125
        active = start > .25
        flat = start > .75
        def mean(mask):
            return (out * mask).sum() / mask.sum().clamp_min(1)

        return (mean(use), mean(active), mean(flat), out.new_zeros(()), flat.sum() / active.sum(),
                active.sum(), use.sum(), start, *(start[None] for _ in range(5)), use,
                *(start[None] for _ in range(5)), out.new_zeros(()))

    delta = torch.zeros_like(x, requires_grad=True)
    args = (None, None, None, SimpleNamespace(physics=x), start, x[None], None, None, .01, .03, delta)
    torch.manual_seed(128)
    reference = actor_batch(rollout, SimpleNamespace(dynamics=None), *args)
    sum(reference[:3]).backward()
    expected = weight.grad.clone(), delta.grad.clone()
    weight.grad = delta.grad = None
    torch.manual_seed(128)
    result = actor_batch(rollout, SimpleNamespace(dynamics=True), *args)
    sum(result[:3]).backward()
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close((weight.grad, delta.grad), expected)
    torch.testing.assert_close(noise[1], noise[-1])
    torch.testing.assert_close(noise[2], noise[-2])


def test_v9_feedback_uses_only_sensor_memory_and_advances_once():
    from triview.training.physical_rollout import physical_step
    from triview.training.v1_loss import at

    model, task, batch = wm_example(.25)
    state = at(batch.state, 0)
    valid = torch.ones(2, dtype=torch.bool)
    action = batch.action[:, 0]
    batch.memory[:, 0, :29] = 2.
    calls = []

    def transition(source, previous, current, xi, task, *, observation):
        calls.append("dynamics")
        torch.testing.assert_close(previous, action.new_full(action.shape, 2.))
        torch.testing.assert_close(current, action)
        return SimpleNamespace(state=source, valid=valid, contact=batch.body_contact[:, 0],
                               ankle=action[:, :4], hidden=torch.ones(2, 1024))

    def advance(belief, current):
        calls.append("advance")
        torch.testing.assert_close(current, action)
        return belief + 1.

    model.dynamics = nn.Identity()
    model.dynamics_step = transition
    model.sensor.advance = advance
    task.terrain_contact_observation = lambda s, xi: (
        task.bodies(s, xi), xi.new_zeros(2, 1, 16, 16), valid, SimpleNamespace(valid=valid)
    )
    task.step = lambda *args, **kwargs: SimpleNamespace(
        total=action[:, 0], next_memory=batch.memory[:, 0], analytic_components=action, timeout=~valid,
        failure=(~valid).float(), clip_end=~valid,
    )
    belief = torch.randn(2, 16)
    prediction, *_ = physical_step(model, task, belief, state, batch.memory[:, 0], batch.physics[:, 0],
                                   None, action, action, valid, False)
    assert calls == ["dynamics", "advance"]
    torch.testing.assert_close(prediction.hidden, belief + 1.)
