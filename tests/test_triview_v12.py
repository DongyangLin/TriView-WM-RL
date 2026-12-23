"""v1.12 full adjoint, adaptive coordinates and witness load contracts."""

from copy import deepcopy

import pytest
import torch

from triview.rssm.contact_decoder import distribute, combine, replace_normal, last_input
from triview.rssm.decoders import KinematicRSSM, V1Config
from triview.rssm.model import Belief
from triview.sim.logging.v1 import episode_totals
from triview.sim.runner import TriViewTrainingConfig
from triview.training.action_value import Costs, LabelScale, paired_return, score
from triview.training.critic import ValueCritic, migrate_statistics
from triview.training.dynamics_graph import wm_parameters
from triview.training.segmented import ActionClip, actor_sum
from triview.training.state import PhysicalState
from triview.training.rotations import so3_exp


def test_version_and_episode_snapshots():
    cfg = TriViewTrainingConfig(architecture="v1", v12=True)
    assert cfg.calibrated and cfg.v10 and not cfg.v11 and cfg.pi_batch == 2048
    with pytest.raises(ValueError):
        TriViewTrainingConfig(architecture="v1", v12=True, v11=True)
    acc = torch.zeros(3)
    first = episode_totals(
        acc,
        torch.tensor([1.0, 2.0, 4.0]),
        torch.ones(3, dtype=torch.bool),
        torch.tensor([True, False, False]),
    )
    second = episode_totals(
        acc,
        torch.tensor([3.0, -1.0, float("nan")]),
        torch.tensor([True, True, False]),
        torch.ones(3, dtype=torch.bool),
    )
    assert first.tolist() == [1.0, 2.0, 4.0] and second.tolist() == [3.0, 1.0, 4.0] and not acc.any()


def test_full_horizon_clip_and_rejected_prefix():
    a = torch.ones(32, 5, requires_grad=True)
    r = a.cumsum(0) * torch.arange(32).eq(31)[:, None]
    valid = torch.arange(32)[:, None] < torch.tensor([32, 8, 16, 23, 0])
    done = torch.zeros_like(r)
    done[7, 1] = 1
    timeout = torch.zeros_like(valid)
    timeout[15, 2] = True
    v = torch.full((33, 5), 2.0)
    ret, keep = paired_return((r, done, v, valid, timeout))
    assert keep.tolist() == [True, True, True, False, False]
    torch.testing.assert_close(
        ret[:4], torch.tensor([0.99**31 * 32 + 2 * 0.99**32, 0.0, 2 * 0.99**16, 2 * 0.99**23])
    )
    loss, n = actor_sum(ret[:4].mean(), 0.0, 0.0, valid, valid.sum(), torch.tensor(0.25), 0)
    assert n == 4
    loss.backward()
    assert a.grad[0, 0] == pytest.approx(0.99**31) and not a.grad[:, 1:].any()
    clip = ActionClip(32, 5, "cpu", fixed=True)
    clip.advance(0.0)
    for i in range(100):
        clip.advance(i + 1.0)
    assert clip.frozen and clip.cap == 50.5
    other = ActionClip(32, 5, "cpu", fixed=True)
    other.load_state_dict(clip.state_dict())
    other.advance(1.0e7)
    assert other.state_dict() == clip.state_dict()
    with pytest.raises(ValueError):
        other.load_state_dict(ActionClip(32, 5, "cpu").state_dict())


def test_norm_migration_preserves_both_functions_and_gradients():
    torch.manual_seed(4)
    online, target = ValueCritic(7), ValueCritic(7)
    x = torch.randn(20, 7, requires_grad=True)

    def predict(m):
        y = m(x)
        return y.detach(), torch.autograd.grad(y.sum(), x)[0]

    migrate_statistics(online, target, x, initialize=True)
    online.norm.count.fill_(3.0e8)
    old = [predict(m) for m in (online, target)]
    shift = x.detach() + 12.0
    migrate_statistics(online, target, shift)
    torch.testing.assert_close(online.norm.mean, x.mean(0) + 0.12)
    torch.testing.assert_close(online.norm.var, x.var(0, unbiased=False) + 0.0099 * 144)
    for m, ref in zip((online, target), old):
        torch.testing.assert_close(predict(m), ref, atol=1.0e-6, rtol=1.0e-5)
    assert not migrate_statistics(online, target, x[:0])


def test_load_units_empty_groups_pair_and_rotation():
    load = torch.full((1, 2, 4), torch.log(torch.expm1(torch.tensor(1.0))))
    normal = torch.eye(3)[[2, 2, 0, 1]][None, None].expand(1, 2, -1, -1)
    mask = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    mask[0, 0, 0, :2] = True
    mask[0, 0, 1, 2] = True
    mask[0, 0, 3, 3] = True
    f = combine(distribute(load, torch.zeros(1, 2, 4), normal, mask, 0.005))
    torch.testing.assert_close(f, torch.tensor([[[200.0, 200.0, 200.0], [0.0, -200.0, 0.0]]]))
    assert not distribute(load, torch.zeros(1, 2, 4), normal, mask & False, 0.005).any()
    c = torch.randn(1, 5, 15)
    yaw = so3_exp(torch.tensor([[0.0, 0.0, 0.6]]))
    out = replace_normal(c, torch.tensor([1, 4]), f @ yaw.transpose(-1, -2), yaw)
    torch.testing.assert_close(out[:, [1, 4], 7:10], f, atol=2e-5, rtol=1e-5)
    out[:, [1, 4], 7:10] = c[:, [1, 4], 7:10]
    torch.testing.assert_close(out, c)


def test_sensor_value_gradients_cost_and_parameter_isolation():
    torch.manual_seed(42)
    model = KinematicRSSM(
        V1Config(
            ("a", "b"), (0, 1), (), 4, student_depth=True, action_value=True, physics_dt=0.005, substeps=4
        )
    )
    sensor = model.sensor
    assert not set(sensor.value.parameters()).intersection(wm_parameters(model))
    b = Belief(torch.randn(3, 192), torch.randn(3, 48))
    cmd = torch.randn(3, 10, 64)
    costs = Costs((-0.001, -0.06), 0.1, 0.01)
    a = torch.randn(3, 29, requires_grad=True)
    base, prev, anchor = (torch.randn_like(a) for _ in range(3))
    slow = torch.tensor([True, False, True])
    hist = (base, prev, anchor, slow)
    analytic = costs.analytic(a, *hist)
    torch.testing.assert_close(
        torch.autograd.grad(analytic.sum(), a)[0],
        -0.002 * (a - prev) - 0.12 * slow[:, None] * (a - base - anchor) - 0.02 * (a - base),
    )
    target = torch.randn(3)
    torch.testing.assert_close(target - analytic + analytic, target)

    def q(x):
        return score(sensor, b, cmd, x, costs, hist)

    d = torch.randn_like(a)
    fd = (q(a + 0.01 * d) - q(a - 0.01 * d)) / 0.02
    torch.testing.assert_close(
        (torch.autograd.grad(q(a).sum(), a)[0] * d).sum(1), fd, atol=0.0002, rtol=0.001
    )
    scale = LabelScale()
    assert scale.update(target, ~torch.ones_like(slow)) is None
    for i in range(100):
        scale.update(torch.ones_like(target), slow)
    assert scale.update(target * 100, slow) == 1.0


def test_bounded_step_under_inference_mode_and_feedback():
    from types import SimpleNamespace
    from triview.evaluation.value_step import ValueController, proposed_delta
    from triview.rssm.controller import DepthController, TrajectoryPolicy
    from triview.rssm.decoders import SensorModel

    class Base(torch.nn.Module):
        def forward(self, h, c):
            return h.new_zeros(len(h), 29)

    g = torch.tensor([0.1, 2.0, 0.0, float("nan")])[:, None].expand(-1, 29)
    expected = torch.tensor([0.001, 0.01, 0.0, 0.0])
    torch.testing.assert_close(proposed_delta(g, 1.0)[:, 0], expected)
    assert not proposed_delta(g, float("nan")).any()
    cfg = V1Config(("a", "b"), (0, 1), (), 4, student_depth=True, action_value=True)
    native = DepthController(SensorModel(cfg), TrajectoryPolicy(Base(), cfg, SimpleNamespace(steps=1)))
    costs = Costs((-0.001, -0.06), 0.1, 0.01)
    wrapper = ValueController(native, costs, 1.0)
    cache = native.initial(2)
    with torch.inference_mode():
        for i in range(4):
            args = (
                torch.full((2, 29), i * 0.1),
                torch.tensor([i in (0, 2), i == 0]),
                torch.zeros(2, 64),
                torch.full((2, 36, 64), 1.0),
                torch.zeros(2, 10, 64),
                torch.full((2,), i % 2 == 0),
                torch.tensor([0.0, 0.7]),
            )
            action, *after = native(*cache, *args)
            candidate, *cache = wrapper(*cache, *args)
            torch.testing.assert_close(after, cache)
            torch.testing.assert_close(action[args[1]], candidate[args[1]])
            assert wrapper.metrics[:, 2].max() <= 0.010001
            if i == 1:
                assert wrapper.metrics[:, 0].all() and (wrapper.metrics[:, 1] > 0).all()
    assert all(p.grad is None for p in wrapper.parameters())


def test_rejected_candidate_returns_original(monkeypatch):
    import triview.evaluation.value_step as step

    action = torch.zeros(3, 29)
    monkeypatch.setattr(step, "derivative", lambda *a: (torch.zeros(3), torch.ones_like(action)))
    monkeypatch.setattr(step, "score", lambda *a: torch.tensor([-0.3, 0.0, float("nan")]))
    candidate, metrics = step.improve(
        None, None, None, action, None, None, torch.zeros(3, dtype=torch.bool), 1.0
    )
    assert not candidate.any() and not metrics.any()


def test_last_substep_prediction_and_force_gradient(monkeypatch):
    import triview.rssm.contact_decoder as decoder

    seed = torch.zeros(2, 3)
    q = torch.zeros(2, 29)
    initial = PhysicalState(seed, torch.eye(3).expand(2, 3, 3), seed, seed, q, q)
    end = PhysicalState(seed + 0.02, initial.rotation, seed + 1, seed, q + 0.04, q + 2)
    pose = last_input(initial, end, 0.005, 4)
    torch.testing.assert_close(pose.position, seed + 0.015)
    torch.testing.assert_close(pose.joint_position, q + 0.03)
    torch.testing.assert_close(pose.linear_velocity, seed + 0.75)
    cfg = V1Config(
        ("l", "r"), (0, 1), (), 4, student_depth=True, action_value=True, physics_dt=0.005, substeps=4
    )
    d = KinematicRSSM(cfg).dynamics.double()

    class Task:
        def contact_friction(self, x):
            return x[:, 0]

    def fixed(task, pose, xi, allowed):
        valid = torch.ones(2, 2, 2, dtype=torch.bool)
        normal = torch.eye(3, dtype=torch.double)[[2, 0]].expand(2, 2, 2, 3)
        velocity = pose.linear_velocity[:, None, None].expand_as(normal)
        return decoder.Candidates(
            pose.position[:, 2, None, None].expand_as(valid),
            normal,
            normal * 0.1,
            velocity,
            torch.arange(2).expand_as(valid),
            valid,
        )

    monkeypatch.setattr(decoder, "candidates", fixed)
    x = torch.randn(2, 1024, dtype=torch.double)
    inc = d.increment(x)
    start = PhysicalState(*(x.double() for x in initial))

    def force(delta):
        from triview.training.state import integrate_velocity

        following = integrate_velocity(start, delta, 4, 0.005)
        return d.impulses(
            Task(), start, following, torch.ones(2, 1, dtype=torch.double), x, delta, torch.arange(2)
        )

    f, valid = force(inc)
    grad, weight = torch.autograd.grad(f.sum(), (inc, d.increment.weight))
    assert valid.all() and weight.norm() > 0
    u = torch.randn_like(inc)
    fd = (force(inc + u * 1.0e-5)[0] - force(inc - u * 1.0e-5)[0]).sum() / 2.0e-5
    torch.testing.assert_close(fd, (grad * u).sum(), atol=1e-6, rtol=1e-6)
    assert not force(inc * float("nan"))[1].any()


def _partition_update(rank, init):
    import torch.distributed as dist
    from triview.training.action_value import regression
    from triview.training.distributed import average_gradients

    dist.init_process_group("gloo", init_method=init, world_size=2, rank=rank)
    try:
        samples = torch.linspace(-0.7, 0.9, 128).reshape(32, 4)
        part = slice(2 * rank, 2 * rank + 2)
        for lengths in ([32, 3, 0, 10], [32, 8, 0, 0], [0] * 4):
            valid = torch.arange(32)[:, None] < torch.tensor(lengths)
            flat = valid & torch.tensor([False, True, False, False])
            w = torch.nn.Parameter(torch.tensor(0.75))

            def mean(x, m):
                return torch.where(m, x, 0.0).sum() / m.sum().clamp_min(1)

            def terms(p):
                x = w * samples[:, p]
                return (
                    mean(x[0], valid[0, p]),
                    0.01 * mean(x.square(), valid[:, p]),
                    0.03 * mean(x, flat[:, p]),
                )

            joined = sum(terms(slice(None)))
            expected = torch.autograd.grad(joined, w)[0]
            mask = valid[:, part]
            steps = mask.sum()
            local, count = actor_sum(*terms(part), mask, steps, flat[:, part].sum() / steps.clamp_min(1), 0)
            assert count == valid[0].sum()
            local.backward()
            average_gradients([w])
            torch.testing.assert_close(2 * w.grad / count.clamp_min(1), expected)
            w.grad = None
            scale = LabelScale().update(samples[:, part], mask)
            if not valid.any():
                assert scale is None
                continue
            assert scale == pytest.approx(samples[valid].square().mean().sqrt().item())
            ref = torch.nn.functional.smooth_l1_loss(
                w * samples[valid] / scale, torch.zeros_like(samples[valid])
            )
            regression(w * samples[:, part], mask, scale).backward()
            average_gradients([w])
            torch.testing.assert_close(w.grad, torch.autograd.grad(ref, w)[0])
            online = ValueCritic(1)
            target = deepcopy(online)
            migrate_statistics(online, target, samples[:, part][mask].reshape(-1, 1), initialize=True)
            torch.testing.assert_close(target.norm.mean, samples[valid].mean().reshape(1))
            torch.testing.assert_close(online.norm.var, samples[valid].var(unbiased=False).reshape(1))
    finally:
        dist.destroy_process_group()


def test_partition_independent_actor_critic_and_value(tmp_path):
    torch.multiprocessing.spawn(_partition_update, args=((tmp_path / "v12group").as_uri(),), nprocs=2)


@pytest.mark.parametrize("retain_both", [False, True])
def test_checkpointed_full_adjoint_matches_unpartitioned(retain_both):
    from types import SimpleNamespace
    from triview.training.compact_trainer import CompactStart, actor_batch

    x = torch.linspace(0.1, 0.9, 1024)[:, None]
    start = CompactStart(
        PhysicalState(*(x for _ in range(6))), x, x, x, x, sensor_prefix=(x,), residual_velocity=x
    )
    weight = torch.nn.Parameter(torch.tensor(0.95))
    cfg = SimpleNamespace(action_clip=ActionClip(32, len(x), "cpu", fixed=True), segment_steps=0)

    visits = []

    def rollout(model, task, policy, critic, provider, local, refs, config, kernels, upper, flat, d):
        visits.append(float(local.history[0, 0]))
        state = d + local.history
        for t in range(32):
            state = state * weight
            config.action_clip.watch(state, t)
        valid = (local.history[:, 0] < 0.6).expand(32, -1)
        n = valid[0].sum()
        loss = state[:, 0].square().masked_fill(~valid[0], 0.0).sum() / n.clamp_min(1)
        z = state.new_zeros(())
        return (
            loss,
            z,
            z,
            z,
            z,
            valid.sum(),
            n,
            state,
            state[None],
            state[None],
            state[None],
            valid,
            state[None],
            state,
            *(state[None] for _ in range(5)),
            z,
        )

    if retain_both:
        rollout.second = rollout
    delta = torch.zeros_like(x, requires_grad=True)
    model = SimpleNamespace(dynamics=True, config=SimpleNamespace(action_value=True))
    out = actor_batch(
        rollout, model, None, None, None, SimpleNamespace(), start, x[None], cfg, None, 0.0, 0.0, delta
    )
    (out[0] * out[6]).backward()
    assert visits == [float(x[i, 0]) for i in ((0, 512) if retain_both else (0, 512, 0))]
    expected = ((delta + x) * weight**32).square().masked_fill(x >= 0.6, 0.0).sum()
    grads = torch.autograd.grad(expected, (weight, delta))
    torch.testing.assert_close((weight.grad, delta.grad), grads)
    torch.testing.assert_close(cfg.action_clip.norms[0, :, 0], grads[1][:, 0] / weight)
    assert not cfg.action_clip.norms[:, x[:, 0] >= 0.6].any()


def test_isolated_value_update_and_exact_optimizer_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from triview.training import action_value
    from triview.training.checkpoint import load_checkpoint, save_checkpoint

    torch.manual_seed(37)
    n = 5
    cfg = V1Config(("a", "b"), (0, 1), (), 4, student_depth=True, action_value=True)
    model = KinematicRSSM(cfg)
    metadata = dict(smoothness_weights=(-0.001, -0.06), slow_threshold=0.1, control_cost_coef=0.01)
    obs = Belief(torch.randn(n, 192), torch.randn(n, 48))
    monkeypatch.setattr(action_value, "initial_belief", lambda sensor, prefix: obs)
    keys = ("state", "physics", "reference_id", "reference_origin", "context", "episode_step", "wm_update_id")
    data = dict.fromkeys(keys, torch.zeros(n, dtype=torch.long))
    data.update(task_command=torch.randn(n, 10, 64), memory=torch.randn(n, 58))
    for k in ("action", "control", "corrected_residual", "residual_velocity"):
        data[k] = torch.randn(n, 29)
    data["base_action"] = data["action"] - data["control"]
    data["action"][-1, 0] = float("nan")
    valid = torch.arange(n) < n - 1
    samples = dict(starts=torch.arange(n), envs=torch.arange(n), slow=valid)
    real = (None, torch.randn(n), valid)
    prefix = (None, None, torch.ones(n, 1))
    replay = SimpleNamespace(data=data, _index=lambda t, e: t, filter_prefix=lambda *args: (prefix, None))
    layout = SimpleNamespace(memory=lambda x: dict(previous_action=x[:, :29], previous_residual=x[:, 29:]))

    def paired(runner, batch, history, belief, eligible):
        ids = eligible.nonzero().flatten()
        action = batch["action"][ids]
        return (ids, batch["task_command"][ids], batch["base_action"][ids], action,
                0.01 * torch.randn_like(action), torch.randn(len(ids)), eligible[ids])

    monkeypatch.setattr(action_value, "pair_labels", paired)
    opt = dict(action_value=torch.optim.Adam(model.sensor.value.parameters(), lr=2e-4))
    runner = SimpleNamespace(model=model, metadata=metadata, layout=layout, wm_update_id=10,
                             replay=replay, optimizers=opt)
    tracker = action_value.ValueTraining()
    before = {k: v.clone() for k, v in model.named_parameters()}
    metrics = tracker.update(runner, real, samples, True)
    assert metrics["action_value/pair_count"] == n - 1
    assert metrics["action_value/base_error"] == 0
    assert all(p.grad is None for p in model.parameters())
    changed = {k for k, v in model.named_parameters() if not torch.equal(before[k], v)}
    assert changed and all(name.startswith("sensor.value.") for name in changed)

    path = tmp_path / "model.pt"
    modules = dict(model=model)
    save_checkpoint(path, modules, opt, metadata=metadata, iteration=1, runner_state=tracker.state_dict())
    expected = tracker.update(runner, real, samples, True)
    reference = deepcopy(model.sensor.value.state_dict())
    state = {}
    load_checkpoint(path, modules, opt, metadata=metadata, runner_state=state)
    resumed = action_value.ValueTraining()
    resumed.load_state_dict(state)
    assert resumed.update(runner, real, samples, True) == expected
    torch.testing.assert_close(reference, model.sensor.value.state_dict(), atol=0, rtol=0)
    assert resumed.state_dict() == tracker.state_dict()


def test_value_eval_report_excludes_reset_frames_from_float_step_counts(tmp_path, monkeypatch):
    import json
    from scripts import evaluate

    monkeypatch.setattr(evaluate, "aggregate", lambda rows: {"overall": {"success_rate": 1.0}})
    rows = [
        dict(episode_id="a", steps="32.0", value_accepted_sum="15.0",
             value_predicted_gain_sum="1.5", value_rms_sum="0.15"),
        dict(episode_id="b", steps="1.0", value_accepted_sum="0.0",
             value_predicted_gain_sum="0.0", value_rms_sum="0.0"),
    ]
    evaluate.report(tmp_path, rows, rows, {"policy_action": "sensor_value_ascent"}, smoke=True)
    stats = json.loads((tmp_path / "smoke/summary.json").read_text())
    assert stats["value_eligible_steps"] == 31
    assert stats["value_accepted"] == pytest.approx(15 / 31)
    assert stats["value_rms"] == pytest.approx(0.15 / 31)


def test_clamped_final_reference_keeps_terminal_reward_only():
    from types import SimpleNamespace
    from triview.training.calibration import newton_prefix, reference_mask

    ids = torch.zeros(5, 5, 3, dtype=torch.long)
    ids[..., 2] = torch.tensor([2, 3, 4, 4, 0])
    ids[1, 3, 0] = 1  # stale generation
    ids[2, 3, 1] = 1  # different clip
    ids[3, :, 2] = torch.tensor([1, 2, 3, 3, 0])  # duplicate before the last frame
    clip = torch.zeros(5, 5, dtype=torch.bool)
    clip[:4, 3] = True
    entries = {0: SimpleNamespace(offsets=torch.tensor([0, 5, 10]))}
    valid = reference_mask(ids, entries, clip_end=clip)
    assert valid[:, 3].tolist() == [True, False, False, False, False]
    assert not reference_mask(ids, entries)[:, 3].any()
    window = dict(valid=valid, episode_end=clip, terminated=torch.zeros_like(clip),
                  reward=torch.ones(5, 5), control=torch.zeros(5, 5, 29))
    window["reward"][:, 3] = 2.0
    window["reward"][:, 4] = 100.0
    net, keep, tail, _ = newton_prefix(window, clip, 1., 0.01)
    assert keep.tolist() == [True, False, False, False, False]
    assert not tail[0] and net[0] == 5
