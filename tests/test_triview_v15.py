"""Contracts for isolated privileged supervision and the replaceable online adapter."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from triview.evaluation.value_step import safety_derivative
from triview.rssm import vision
from triview.rssm.contact_decoder import V15_LAYOUT, validate_layout
from triview.rssm.controller import TrajectoryPolicy
from triview.rssm.decoders import KinematicRSSM, VisualBelief
from triview.rssm.model import Belief
from triview.rssm.safety import Adapter
from triview.rssm.trajectory import TrajectoryConfig
from triview.sim.runner import TriViewTrainingConfig
from triview.training.action_value import Costs
from triview.training.compact_loss import stumble_supervision
from triview.training.dynamics_graph import wm_branches, wm_parameters
from triview.training.group_loss import impulse_response, supervised_impulse
from triview.training.kinematics import BodyState
from triview.training.reward_groups import GROUPS, safety_return, safety_reward
from triview.training.state import unflatten_state
from test_triview_v14 import fixture


class Base(torch.nn.Module):
    def forward(self, history, command):
        return history[:, -1, :29] * .15


class SmoothPreview:
    differentiable = True

    def __init__(self, records, detach=False):
        self.records, self.detach = records, detach

    def fork(self):
        self.records.append([])
        return SmoothPreview(self.records, self.detach)

    def step(self, frame, k):
        assert len(self.records[-1]) == k - 1
        self.records[-1].append(frame)
        base = .2 * frame[:, 3:32] + .4 * frame[:, 61:90]
        return base.detach() if self.detach else base


def modules():
    torch.manual_seed(15)
    old, _ = fixture()
    cfg = replace(old, **V15_LAYOUT)
    return KinematicRSSM(cfg), TrajectoryPolicy(Base(), cfg, TrajectoryConfig(steps=1))


def test_layout_and_schedule():
    cfg = TriViewTrainingConfig(architecture="v1", v15=True)
    assert cfg.bounded_critic and cfg.external_contact and not cfg.v14 and cfg.actor_lr_scale == .5
    assert (cfg.wm_batch, cfg.wm_updates, cfg.pi_batch, cfg.horizon) == (512, 10, 2048, 32)
    with pytest.raises(ValueError):
        replace(cfg, v14=True)
    model, policy = modules()
    assert not policy.full_history and policy.command_free
    assert sum(p.numel() for p in policy.actor.parameters()) == 2188829
    assert len([m for m in policy.actor.modules() if isinstance(m, torch.nn.LayerNorm)]) == 4
    assert model.sensor.value.net[0].in_features == 509
    assert all("command" not in k for m in (model.sensor, policy.actor) for k in m.state_dict())
    flat = sum(wm_branches(model), ())
    assert len(flat) == len(set(flat)) and set(flat) == set(wm_parameters(model))
    assert not set(model.sensor.value.parameters()).intersection(flat)
    _, table = fixture()
    meta = dict(runner_version=15, config=dict(v15=True, actor_lr_scale=.5), actor_lr_scale=.5,
                action_value=dict(layout="safety_q_closed_loop4", horizon=32, gamma=.99, bootstrap=False,
                                  groups=("interaction", "stability")),
                dynamics_config=vars(model.config), group_table=table, group_hash=table["hash"], **V15_LAYOUT)
    validate_layout(meta)
    for key, wrong in (("runner_version", 14), ("actor_lr_scale", 1.), ("value_layout", "legacy"),
                       ("online_rollout_steps", 1), ("isolate_contact", False)):
        with pytest.raises(ValueError):
            validate_layout(dict(meta, **{key: wrong}), controller_only=True)


def test_safety_grouping_and_complete_windows():
    names = sum(GROUPS.values(), ())[::-1]
    selected = safety_reward(torch.eye(len(names)), names)
    assert selected.sum() == 14
    assert {name for name, use in zip(names, selected) if use} == set(GROUPS["interaction"] + GROUPS["stability"])
    assert len(GROUPS["tracking"]) == 12
    r = torch.ones(6, 32)
    r[0].zero_()
    r[0, 3] = 1.
    valid = torch.arange(32) < torch.tensor([32, 1, 4, 5, 32, 32])[:, None]
    valid[4, 8] = False
    terminal = torch.zeros_like(valid)
    terminal[1, 0] = terminal[2, 3] = True
    r[2, 4:] = float("nan")
    g, ok = safety_return(r, valid, terminal)
    assert ok.tolist() == [True, True, True, False, False, True]
    torch.testing.assert_close(g, torch.tensor([.99**3, 1., sum(.99**i for i in range(4)), 0., 0.,
                                                sum(.99**i for i in range(32))]))


def test_closed_loop_feedback_and_snapshot():
    model, policy = modules()
    adapter = Adapter(model.sensor, policy.actor, model.depth, Costs((-.001, -.06), .1, .01))
    adapter.requires_grad_(False).double()
    sensor = adapter.sensor
    h, z, last, frames = adapter.initial(2)
    executed, base = torch.randn(2, 2, 29, dtype=h.dtype)
    reset = torch.tensor([False, True])
    fresh = torch.tensor([False, True])
    obs = torch.randn(2, 64, dtype=h.dtype)
    depth = torch.rand(2, 36, 64, dtype=h.dtype)
    delay = torch.tensor([0., .5], dtype=h.dtype)
    args = h, z, last, frames, executed, reset, obs, depth, base, fresh, delay
    snap, cache = adapter(*args)
    torch.testing.assert_close(snap.action, base)
    assert not cache[0][1].any() and not snap.previous[1].any()
    assert torch.equal(cache[0][0], sensor.commit(Belief(h, z), executed, reset)[0])
    torch.nn.init.normal_(adapter.actor.output.weight, std=.01)
    snap, cache = adapter(*args)
    records = []
    preview = SmoothPreview(records)
    q, pred, grad = safety_derivative(adapter, snap, preview)
    assert pred.proprio.shape == (2, 4, 67) and pred.actions.shape == (2, 4, 29)
    b, visual = Belief(*snap.belief[:2]), snap.belief.visual
    images, phase, delay = snap.camera
    for i, a in enumerate(pred.actions.unbind(1)):
        memory = sensor.advance(b, a)
        b = Belief(memory, sensor.prior(memory).mean)
        prop = sensor.proprio(memory)
        torch.testing.assert_close(pred.proprio[:, i], prop)
        if i == 3:
            break
        frame = torch.cat((prop[:, 3:64], a, prop[:, 64:]), -1)
        torch.testing.assert_close(records[0][i], frame)
        images = vision.push(images, model.depth(memory).view(-1, 18, 32), phase.bool(), reset & False)
        visual = torch.where(phase[:, None].bool(), sensor.encode(vision.visible(images, delay)), visual)
        phase = 1 - phase
        u = .2 * frame[:, 3:32] + .4 * a
        expected = u + adapter.actor(sensor, VisualBelief(*b, visual), frame, u)
        torch.testing.assert_close(pred.actions[:, i + 1], expected)
    direction = torch.randn_like(base)
    # The RSSM normal distribution stores its mean in float32.
    delta = 1.e-3 * direction
    plus, minus = (adapter.score(snap, preview, snap.action + d) for d in (delta, -delta))
    torch.testing.assert_close((plus[0] - minus[0]) / 2.e-3, (grad * direction).sum(-1), rtol=1.e-5, atol=5.e-7)
    assert ((plus[1].actions - minus[1].actions).abs().sum((0, 2)) > 0).all()
    cut = safety_derivative(adapter, snap, SmoothPreview([], True))[2]
    assert not torch.allclose(grad, cut)
    from triview.evaluation.value_step import calibrate_adapter

    p90 = calibrate_adapter(adapter, [(snap, preview)])
    assert p90 == pytest.approx(float(grad[0].square().mean().sqrt()), rel=1.e-5)
    records.clear()
    action, score, path, metrics = adapter.select(snap, preview, .001)
    assert len(records) == 2 and all(len(branch) == 3 for branch in records)
    assert torch.equal(action, path.actions[:, 0]) and torch.equal(action[1], snap.action[1])
    assert metrics[0, 0] and score[0] > q[0] and metrics[:, 2].max() <= .01000001
    torch.testing.assert_close((snap, cache), adapter(*args))
    with torch.inference_mode():
        snapshot, _ = adapter(*args)
        torch.testing.assert_close(adapter.select(snapshot, preview, .001)[0], action)
    for bad in (0., float("nan")):
        torch.testing.assert_close(adapter.select(snap, preview, bad)[0], snap.action)
    with pytest.raises(ValueError):
        adapter.select(snap, None)
    with pytest.raises(ValueError):
        adapter.select(snap, None, .01)
    assert all(p.grad is None for p in adapter.parameters())


def test_no_private_inputs_and_safety_head_only():
    model, policy = modules()
    torch.nn.init.normal_(policy.actor.output.weight, std=.01)
    history, command = torch.randn(3, 10, 93), torch.randn(3, 10, 64)
    b = model.sensor.observe(torch.randn(3, 192), history[:, -1], torch.rand(3, 10, 18, 32))
    out = policy(history, command, model.sensor, b, None, None)
    history[:, :-1].normal_()
    other = policy(history, -command, model.sensor, b, None, None)
    torch.testing.assert_close(out, other)
    from triview.training.action_value import safety_endpoint
    runner = NS(model=model, policy=policy)
    prefix = (history, None, torch.arange(10).expand(3, -1), None, torch.rand(3, 32, 18, 32),
              torch.tensor([0, 1, 0]), torch.rand(3))
    with torch.no_grad():
        obs = VisualBelief(*(x.detach() for x in b))
        a = out.action.detach()
    ends = [safety_endpoint(runner, obs, prefix, cmd, a) for cmd in (command, -command)]
    torch.testing.assert_close(*ends)
    model.sensor.value(Belief(*obs[:2]), a, ends[0]).sum().backward()
    assert all((p.grad is not None) == key.startswith("sensor.value.") for key, p in model.named_parameters())
    assert all(p.grad is None for p in policy.parameters())


@pytest.mark.parametrize("parallel", [False, True])
def test_eight_step_contact_has_no_motion_or_rotation_bypass(parallel):
    from triview.training.v1_loss import dynamics_sequence

    model, _ = modules()
    d = model.dynamics
    torch.nn.init.constant_(d.impulses.loads[-1].bias, .02)
    # Both support and horizontal witnesses at every step, with live pose and velocity derivatives.
    def contacts(frames, samples, radii):
        shape = (*frames.position.shape[:2], radii.shape[1] // 3 * 4)
        gap = frames.position[..., 2, None].expand(shape) * .01
        normal = torch.eye(3)[[0, 2]].repeat(shape[-1] // 2, 1).expand(*shape, 3)
        return NS(gap=gap, point=frames.position[:, :, None].expand_as(normal), normal=normal,
                  velocity=frames.linear_velocity[:, :, None].expand_as(normal), valid=torch.ones_like(gap).bool())

    def bodies(state, com):
        return BodyState(*(x[:, None].expand(-1, len(model.config.regions), *x.shape[1:]) for x in state[:4]))

    task = NS(analytic=NS(kinematics=bodies), contact_friction=lambda x: x[:, 0],
              grounded_terrain=NS(mesh=NS(contacts=contacts)),
              physics=NS(com=lambda x: x.new_zeros(len(x), len(model.config.regions), 3)),
              layout=NS(memory=lambda x: {"previous_action": x}))
    state = torch.zeros(2, 8, 71)
    state[..., 3] = 1
    batch = NS(state=unflatten_state(state), physics=torch.ones(2, 8, 33), memory=torch.zeros(2, 8, 29),
               action=torch.randn(2, 8, 29, requires_grad=True))
    mask = torch.ones(2, 8, dtype=torch.bool)
    early = []

    def increment(s, previous, action, xi, task, observation=None):
        x = torch.cat((action, s.joint_velocity), -1)
        hidden = d.trunk(torch.nn.functional.pad(x, (0, d.trunk[0].in_features - x.shape[-1])))
        dv = d.increment(hidden)
        early.append(dv)
        return hidden, dv, mask[:, 0]

    model.predict_increment = increment
    details = []
    result = dynamics_sequence(model, task, batch, mask, parallel=parallel, details=details, isolate_contact=True)
    end, _, contact, ankle, valid = result
    old = dynamics_sequence(model, task, batch, mask, parallel=parallel)
    torch.testing.assert_close(result, old, rtol=0, atol=0)
    motion = tuple(d.trunk.parameters()) + tuple(d.increment.parameters())
    normal = contact[:, -1, :2, 7:10]
    measured = torch.zeros_like(normal)
    measured[..., 0] = 10.
    hinge = stumble_supervision(normal, measured, 2., 1., boundary_only=True).mean()
    assert hinge > 0 and valid.all()
    groups = details[-1]
    assert groups.visible.all()
    n = len(groups.raw)
    labels = torch.ones(n, 1, 2 * len(model.config.regions))
    direct, _ = supervised_impulse(groups, labels, valid.new_ones(n, 1))
    paired, _, _ = impulse_response(groups, dict(impulses=torch.cat((labels[:n//2], labels[:n//2] * 0), 1),
                                    normal_xy=torch.zeros(n//2, 2, 2, 2), impulse_valid=valid.new_ones(n//2)),
                                    valid.new_ones(n//2))
    for loss, module in ((contact[..., :7].square().mean(), d.contact_projection), (normal.sum(), d.impulses),
                         (hinge, d.impulses), (direct, d.impulses), (paired, d.impulses)):
        blocked = motion + (early[0], end.rotation, batch.action)
        grads = torch.autograd.grad(loss, blocked + tuple(module.parameters()), allow_unused=True, retain_graph=True)
        assert all(g is None or not g.any() for g in grads[:len(blocked)])
        assert any(g is not None and g.norm() > 0 for g in grads[len(blocked):])
    for loss in (end.position[:, -1].sum(), ankle[:, -1].sum()):
        assert torch.autograd.grad(loss, early[0], retain_graph=True)[0].norm() > 0
    # The same decoder in the unisolated policy path retains action derivatives.
    assert torch.autograd.grad(old[2][:, -1, :2, 7:10].sum(), batch.action)[0][:, 0].norm() > 0


def test_portable_package_and_base_specific_calibration(tmp_path):
    from scripts.export import export_adapter, load_adapter
    from triview.evaluation.value_step import SafetyController

    model, policy = modules()
    torch.nn.init.normal_(policy.actor.output.weight, std=.003)
    adapter = Adapter(model.sensor, policy.actor, model.depth, Costs((-.01, -.06), .1, .01))
    controller = SafetyController(adapter, policy)
    controller.reference = .005
    path = tmp_path / "adapter.pt"
    export_adapter(controller, path, "test-base")
    package = torch.load(path, weights_only=True)
    assert all(k.startswith(("actor.", "sensor.", "depth.")) and "command" not in k for k in package["weights"])
    assert load_adapter(path, base_id="test-base")[1] == .005
    assert load_adapter(path, base_id="another-base")[1] is None
    package["calibration"]["method"] = "legacy"
    torch.save(package, path)
    with pytest.raises(ValueError):
        load_adapter(path, base_id="test-base")


def test_safety_optimizer_ignores_task_return_and_preserves_two_scales(monkeypatch):
    from triview.training import action_value

    model, policy = modules()
    b = 4
    prefix = (torch.randn(b, 10, 93), torch.randn(b, 10, 29), torch.arange(10).expand(b, -1),
              torch.randn(b, 192), torch.rand(b, 37, 18, 32), torch.arange(b) % 2, torch.rand(b))
    data = {k: torch.randn(b, 29) for k in ("action", "control", "corrected_residual", "residual_velocity")}
    data.update(base_action=data["action"] - data["control"], task_command=torch.randn(b, 10, 64),
                memory=torch.randn(b, 58), wm_update_id=torch.arange(b), episode_step=torch.arange(b))
    for key in ("state", "physics", "reference_id", "reference_origin", "context"):
        data[key] = torch.zeros(b)
    replay = NS(data=data, _index=lambda t, e: t, filter_prefix=lambda *args: (prefix, None))
    layout = NS(memory=lambda x: dict(previous_action=x[:, :29], previous_residual=x[:, 29:]))
    opt = torch.optim.Adam(model.sensor.value.parameters(), lr=.0002)
    meta = dict(smoothness_weights=(-.001, -.06), slow_threshold=.1, control_cost_coef=.01)
    runner = NS(model=model, policy=policy, metadata=meta, wm_update_id=4, replay=replay, layout=layout,
                optimizers={"action_value": opt})
    trainer = action_value.ValueTraining()
    ids = torch.arange(b)
    valid = torch.ones(b, dtype=torch.bool)
    samples = dict(starts=ids, envs=ids, slow=valid, safety=(torch.full((b,), -2.), valid))
    pairs = ids, data["task_command"], data["base_action"], data["action"], torch.full((b, 29), .01)
    monkeypatch.setattr(action_value, "pair_labels", lambda *args: (*pairs, torch.full((b,), .5), valid))
    # Poison both the task tail and task validity. Neither belongs to the safety objective.
    metrics = trainer.update(runner, (None, torch.full((b,), float("nan")), ~valid), samples, True)
    assert metrics["action_value/scale"] == 2. and metrics["action_value/delta_scale"] == .5
    assert set(opt.state) == set(model.sensor.value.parameters())
    assert all(p.grad is None for p in (*model.parameters(), *policy.parameters()))
    other = action_value.ValueTraining()
    other.load_state_dict(trainer.state_dict())
    assert other.state_dict() == trainer.state_dict()
