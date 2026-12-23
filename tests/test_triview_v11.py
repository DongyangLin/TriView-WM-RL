"""v1.11 adjoint boundaries, force gating, replay calibration and gradient units."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from triview.sim.rewards.grounded_physics import stumble_score
from triview.training.calibration import newton_prefix, reference_mask, update_target
from triview.training.compact_trainer import valid_prefix_returns
from triview.training.critic import ValueCritic
from triview.training.segmented import (
    ActionClip,
    actor_sum,
    boundary,
    clip_action,
    histogram,
    quantiles,
    segment_returns,
)


@pytest.mark.parametrize("step", [1, 8, 9, 32])
@pytest.mark.parametrize("event", ["terminal", "timeout", "reject"])
def test_segment_edges_and_full_critic_targets(step, event):
    rewards = torch.ones(32, 2)
    valid = torch.arange(32)[:, None].expand_as(rewards) < step - (event == "reject")
    valid[:, 1] = False
    done, timeout = torch.zeros_like(rewards), torch.zeros_like(valid)
    done[step - 1] = float(event == "terminal")
    timeout[step - 1] = event == "timeout"
    values = torch.arange(33.0)[:, None].expand(-1, 2) * 2 + 1
    ret = segment_returns(rewards, done, values, valid, timeout, 0.99)
    for j, start in enumerate(range(0, 32, 8)):
        n = int(valid[start : start + 8, 0].sum())
        expect = sum(0.99**t for t in range(n))
        if n and not done[start + n - 1, 0]:
            expect += 0.99**n * values[start + n, 0]
        assert ret[j, 0] == pytest.approx(float(expect))
    assert not ret[:, 1].any()
    targets = valid_prefix_returns(rewards, done, values, valid, timeout, 0.99, 0.95)
    if step > 9:
        assert targets[7, 0] == pytest.approx(float(1 + 0.99 * (0.05 * values[8, 0] + 0.95 * targets[8, 0])))


def test_boundary_preserves_values_and_last_state_derivative():
    x = torch.randn(32, 2, requires_grad=True)
    states = [x.new_zeros(2)]
    for t, action in enumerate(x):
        state = states[-1]
        if t and not t % 8:
            ((state,), data) = boundary((state,), {"nested": [state]})
            assert not data["nested"][0].requires_grad
        states.append(state + action)
    values = torch.stack(states)
    torch.testing.assert_close(values[1:], x.cumsum(0))
    v = torch.ones_like(x, dtype=torch.bool)
    q = segment_returns(x * 0, x * 0, values, v, ~v, 0.99)
    first = torch.autograd.grad(q[0].sum(), x, retain_graph=True)[0]
    second = torch.autograd.grad(q[1].sum(), x)[0]
    torch.testing.assert_close(first[:8], torch.full_like(x[:8], 0.99**8))
    assert not second[:8].any() and second[8:16].count_nonzero() == 16


def test_stumble_gate_keeps_force_derivative_and_leaves_measured_events_alone():
    f = torch.tensor(
        [[[4.0, 0.0, 1.0], [2.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [3.0, 0.0, 1.0]]], requires_grad=True
    )
    w = torch.tensor([[0.25, 0.75], [1.0, 1.0]], requires_grad=True)
    ratio = torch.full((2, 1), 3.0)

    def score(weight, smooth=True):
        return stumble_score(f, ratio, 1.0, smooth=smooth, weight=weight)

    torch.testing.assert_close(score(None), torch.tensor([2.0, 0.0]))
    torch.testing.assert_close(score(w), torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(score(w, False), score(w))
    torch.testing.assert_close(score(torch.ones_like(w)), score(None))
    assert not score(torch.zeros_like(w)).any()
    score(w).sum().backward()
    assert w.grad is None and f.grad[0, 0, 0] > 0

    def proxy(x):
        return (w.detach() * ((x - 3 * f[..., 2].abs()) / 5).sigmoid() * ((x - 1) / 5).sigmoid()).sum()

    d = torch.zeros_like(w)
    d[0, 0] = 0.01
    x = f[..., 0].detach()
    torch.testing.assert_close(f.grad[0, 0, 0], (proxy(x + d) - proxy(x - d)) / 0.02, atol=1e-5, rtol=1e-4)


def test_newton_prefix_masks_padding_and_excludes_timeout():
    shape = (6, 33)
    flags = torch.zeros(shape, dtype=torch.bool)
    w = dict(
        valid=~flags,
        episode_end=flags.clone(),
        terminated=flags.clone(),
        reward=torch.ones(shape),
        control=torch.full((*shape, 29), 2.0),
    )
    w["episode_end"][1:4, 2] = True
    w["valid"][1:4, 3:] = False
    w["terminated"][1, 2] = True
    w["reward"][1:4, 3:] = float("nan")
    w["valid"][4, 9] = False
    w["control"][5, 2, 0] = float("nan")
    clip = flags.clone()
    clip[2, 2] = True
    value, keep, tail, timeout = newton_prefix(w, clip, 0.99, 0.01)
    assert keep.tolist() == [True, True, True, False, False, False]
    assert timeout.sum() == 1 and timeout[3]
    assert tail[0] and not tail[1:4].any()
    labels = value + 0.99**32 * tail * keep * 2
    assert labels[0] == pytest.approx(-0.16 * sum(0.99**i for i in range(32)) + 0.99**32 * 2, abs=1e-5)
    assert labels[1] == labels[2] == pytest.approx(-0.16 * (1 + 0.99 + 0.99**2))
    assert labels.isfinite().all()
    ids = torch.zeros(3, 33, 3, dtype=torch.long)
    ids[..., 2] = torch.arange(33)
    ids[1, 10:, 0] = 1
    ids[2, 3, 2] = 99
    valid = reference_mask(ids, {0: SimpleNamespace(offsets=torch.tensor([0, 33]))})
    assert valid.all(1).tolist() == [True, False, False]


def test_target_critic_frozen_parameters_input_derivative_and_norm():
    online = ValueCritic(3)
    target = deepcopy(online).requires_grad_(False)
    old = next(target.parameters()).clone()
    with torch.no_grad():
        next(online.parameters()).add_(1)
        online.norm.update(torch.randn(20, 3))
    update_target(online, target)
    torch.testing.assert_close(next(target.parameters()), old + 0.01)
    torch.testing.assert_close(target.norm.state_dict(), online.norm.state_dict())
    x = torch.randn(4, 3, requires_grad=True)
    target(x).sum().backward()
    assert x.grad.norm() > 0 and all(p.grad is None for p in target.parameters())


def test_gradient_calibration_outlier_replay_and_histogram():
    g = torch.randn(64, 29)
    g[2] *= 1.0e4
    clipped, pre, post = clip_action(g, torch.tensor(20.0))
    assert pre[2] > 100 and post[2] == pytest.approx(20.0)
    torch.testing.assert_close(clipped[:2], g[:2])
    torch.testing.assert_close(clipped[2], g[2] / g[2].norm() * 20)
    clip = ActionClip(1, 64, "cpu")
    for _ in range(99):
        clip.advance(20.0)
    restored = ActionClip(1, 64, "cpu")
    restored.load_state_dict(clip.state_dict())
    restored.advance(20.0)
    x = torch.zeros_like(g, requires_grad=True)
    restored.watch(x, 0)
    (x * g).sum().backward()
    torch.testing.assert_close(x.grad, clipped)
    mask = torch.ones(1, len(g), dtype=torch.bool)
    metrics = restored.finish(mask, verify=True)
    assert metrics["action_grad/fraction"] == pytest.approx(1 / 64)
    assert metrics["action_grad/p99_relative_error"] < 0.012
    assert restored.updates == 100
    restored.advance(float(metrics["action_grad/before_p99"]))
    values = torch.logspace(-5, 4, 4096)
    q, _ = quantiles(histogram(values, values > 0))
    torch.testing.assert_close(
        q, torch.quantile(values, torch.tensor([0.5, 0.95, 0.99])), rtol=0.012, atol=0.0
    )
    for _ in range(99):
        restored.advance(30.0)
    assert restored.cap.item() == pytest.approx(21.0)


def _distributed_actor(rank, init):
    import torch.distributed as dist
    from triview.training.distributed import average_gradients

    dist.init_process_group("gloo", init_method=init, world_size=2, rank=rank)
    try:
        for lengths in ([32, 3, 0, 10], [32, 1, 0, 0], [0] * 4):
            valid = torch.arange(32)[:, None] < torch.tensor(lengths)[None]
            flat = valid & (torch.arange(4) == 0)
            data = torch.arange(128).view(32, 4).float() + 1
            w = torch.nn.Parameter(torch.tensor(0.7))

            def components(index):
                sel = valid[:, index]
                x = w * data[:, index]

                def mean(x, mask):
                    return (x * mask).sum() / mask.sum().clamp_min(1)

                return mean(x[::8], sel[::8]), 0.01 * mean(x, sel), 0.03 * mean(x, flat[:, index])

            expected = torch.autograd.grad(sum(components(slice(None))), w)[0]
            idx = slice(rank * 2, rank * 2 + 2)
            mask = valid[:, idx]
            steps = mask.sum()
            loss, n = actor_sum(*components(idx), mask, steps, flat[:, idx].sum() / steps.clamp_min(1))
            assert n == valid[::8].sum()
            loss.backward()
            average_gradients([w])
            torch.testing.assert_close(w.grad * 2 / n.clamp_min(1), expected)
            q, _ = quantiles(histogram(data[:, idx], mask))
            if valid.any():
                torch.testing.assert_close(
                    q, torch.quantile(data[valid], torch.tensor([0.5, 0.95, 0.99])), rtol=0.012, atol=0.0
                )
            else:
                assert not q.any()
    finally:
        dist.destroy_process_group()


def test_partition_independent_gradient_units(tmp_path):
    torch.multiprocessing.spawn(_distributed_actor, args=((tmp_path / "group").as_uri(),), nprocs=2)


def test_recomputed_subbatch_keeps_all_action_norms():
    from triview.training.compact_trainer import CompactStart, actor_batch
    from triview.training.state import PhysicalState

    x = torch.linspace(0.01, 2.0, 2048)[:, None]
    start = CompactStart(
        PhysicalState(*(x for _ in range(6))), x, x, x, x, sensor_prefix=(x,), residual_velocity=x
    )
    delta = torch.zeros_like(x, requires_grad=True)
    clip = ActionClip(16, len(x), "cpu")
    clip.cap.fill_(1.0)
    cfg = SimpleNamespace(action_clip=clip, segment_steps=8)

    def rollout(model, task, policy, critic, provider, local, refs, cfg, kernels, upper, flat, d):
        a = d + local.history
        use = torch.ones(16, len(a), dtype=torch.bool)
        use[8:] = local.history[:, 0] > 0.5
        # The second segment has no dependency on the first action.
        b = local.history * weight
        clip.watch(a, 0)
        clip.watch(b, 8)
        loss = (a.square().sum() + (b[:, 0].square() * use[8]).sum()) / use[::8].sum()
        z = a.new_zeros(())
        return (
            loss,
            z,
            z,
            z,
            z,
            use.sum(),
            use[0].sum(),
            a,
            a[None],
            a[None],
            a[None],
            use,
            a[None],
            a,
            *(a[None] for _ in range(5)),
            z,
        )

    weight = torch.nn.Parameter(torch.tensor(1.0))
    out = actor_batch(
        rollout,
        SimpleNamespace(dynamics=True),
        None,
        None,
        None,
        SimpleNamespace(),
        start,
        x[None],
        cfg,
        None,
        0.0,
        0.0,
        delta,
    )
    (out[0] * out[11][::8].sum()).backward()
    torch.testing.assert_close(clip.norms[0, :, 0], 2 * x[:, 0])
    torch.testing.assert_close(clip.norms[8, :, 0], 2 * x[:, 0] * (x[:, 0] > 0.5))
    torch.testing.assert_close(delta.grad, (2 * x).clamp_max(1.0))
    assert clip.updates == 0


def test_paired_clusters_and_missing_positives():
    from scripts.diagnostics.compare_newton import comparison
    from scripts.diagnostics.stumble_v11 import classification

    t = torch.zeros(2, dtype=torch.bool)
    assert classification(t, ~t)["recall"] is None

    def row(motion, success):
        return dict(
            schedule=(motion, "0", "seen", "flat", 0, 0, 42, 500, 0.0, 0.0),
            success=success,
            hard=1 - success,
            progress=False,
            stall=False,
            mpjpe=20.0,
            frames=10,
            rate=1.0,
        )

    left = {0: row("a", 1), 1: row("a", 1), 2: row("b", 0)}
    right = {0: row("a", 0), 1: row("a", 0), 2: row("b", 1)}
    report = comparison(left, right, 1000)
    assert report["overall"]["motions"] == 2
    assert report["quota500"]["wins"] == 2 and report["overall"]["losses"] == 1
    assert report["overall"]["delta"] == pytest.approx(1 / 3)
    assert report["overall"]["delta_ci95"] == [-1.0, 1.0]
    right[0] = row("other", 0)
    with pytest.raises(ValueError, match="Unpaired"):
        comparison(left, right)


def test_sensor_response_uses_both_views_and_only_deployment_inputs():
    from triview.rssm.decoders import SensorModel, V1Config
    from triview.training.v1_loss import sensor_response_prediction, response_errors

    sensor = SensorModel(V1Config(("a", "b"), (0, 1), (), 4, student_depth=True))
    pairs = dict(
        valid=torch.tensor([True, True, False]),
        sensor_h=torch.randn(3, 192),
        sensor_frame=torch.randn(3, 93),
        sensor_depth=torch.rand(3, 10, 18, 32),
        plus=torch.randn(3, 29),
        minus=torch.randn(3, 29),
        target=torch.randn(3, 35),
    )
    pairs["sensor_frame"][1, 0] = float("nan")
    for x in pairs.values():
        if x.is_floating_point():
            x.requires_grad_()
    result = sensor_response_prediction(sensor, pairs)
    pred, truth, keep = result
    assert pred.shape == (3, 2, 35) and keep.tolist() == [True, False, False]
    assert torch.isfinite(pred).all() and not pred[1:].any()
    reverse = sensor_response_prediction(sensor, dict(pairs, plus=pairs["minus"], minus=pairs["plus"]))[0]
    torch.testing.assert_close(reverse, -pred, atol=2.0e-6, rtol=1.0e-5)
    loss, n, m = response_errors(*result, pairs, torch.ones(3))
    assert n == 1
    torch.testing.assert_close(loss, (m["posterior_loss"] + m["prior_loss"]) / 2)
    loss.backward()
    assert all(x.grad is None for x in pairs.values())
    assert all(p.grad is None for p in sensor.reward.parameters())
    for module in (
        sensor.visual,
        sensor.posterior_head,
        sensor.prior_head,
        sensor.proprio_head,
        sensor.transition,
    ):
        assert sum(p.grad.norm() for p in module.parameters()) > 0


def test_sensor_response_matches_start_frame_newton_difference():
    from triview.rssm.decoders import SensorModel, V1Config
    from triview.rssm.model import Belief
    from triview.rssm.reconstruction import reconstruct
    from triview.training.state import PhysicalState, velocity_increment
    from triview.training.v1_loss import sensor_velocities
    from triview.training.rotations import so3_exp

    sensor = SensorModel(V1Config(("a", "b"), (0, 1), (), 4, student_depth=True)).double()

    def sample(*size):
        return torch.randn(*size, dtype=torch.float64)

    h, frame, depth = sample(4, 192), sample(4, 93), sample(4, 10, 18, 32)
    actions = sample(2, 4, 29)
    rotation = so3_exp(sample(4, 3))
    gyro = (rotation @ frame[:, :3, None]).squeeze(-1)
    state = PhysicalState(sample(4, 3), rotation, sample(4, 3), gyro, sample(4, 29), sample(4, 29))
    defaults = sample(4, 2, 29)
    plus, minus = sensor_velocities(sensor, h, frame, depth, actions)
    for i, z in enumerate((sensor.observe(h, frame, depth).latent, sensor.prior(h).mean)):

        def increment(a):
            prop = sensor.proprio(sensor.advance(Belief(h, z), a))
            return velocity_increment(state, reconstruct(state, prop, defaults), rotation)

        torch.testing.assert_close(
            plus[:, i] - minus[:, i],
            increment(actions[0]) - increment(actions[1]),
            atol=1.0e-12,
            rtol=1.0e-10,
        )


def test_pair_resume_and_sensor_gradient_merge(monkeypatch):
    from triview.rssm.decoders import SensorModel, V1Config
    from triview.training import response
    from triview.training.v1_loss import response_errors, sensor_response_prediction

    batch = 12
    pairs = dict(
        valid=torch.ones(batch, dtype=torch.bool),
        sonic=torch.arange(batch) % 4 == 0,
        sensor_h=torch.randn(batch, 192),
        sensor_frame=torch.randn(batch, 93),
        sensor_depth=torch.rand(batch, 10, 18, 32),
        plus=torch.randn(batch, 29),
        minus=torch.randn(batch, 29),
        target=torch.randn(batch, 35),
    )
    replay = response.PairReplay("cpu", 123, capacity=batch)
    replay.add(pairs)
    replay.add(pairs)
    restored = response.PairReplay("cpu", 456, capacity=batch)
    restored.load_state_dict(replay.state_dict())
    expected = replay.sample()
    x = restored.sample()
    torch.testing.assert_close(expected, x)
    assert x["sonic"].sum() == 2 and x["valid"].sum() == 8

    # Give the privileged branch no valid samples. It cannot change
    # the denominator, gradient or RNG used by the sensor branch.
    sensor = SensorModel(V1Config(("a", "b"), (0, 1), (), 4, student_depth=True))
    model = SimpleNamespace(
        sensor=sensor, dynamics=SimpleNamespace(trunk=torch.nn.Linear(2, 2), increment=torch.nn.Linear(2, 2))
    )

    def no_labels(model, task, pairs, scales):
        zero = sum(
            p.sum() * 0
            for layer in (model.dynamics.trunk, model.dynamics.increment)
            for p in layer.parameters()
        )
        return zero, torch.tensor(0), {}

    monkeypatch.setattr(response, "response_loss", no_labels)
    for module in (sensor, model.dynamics.trunk, model.dynamics.increment):
        for p in module.parameters():
            p.grad = torch.ones_like(p)
    scales = torch.tensor([0.02, 0.03, 0.08])
    objective, count, _ = response_errors(*sensor_response_prediction(sensor, x), x, scales)
    params = tuple(sensor.parameters())
    reference = torch.autograd.grad(objective, params, allow_unused=True)
    metrics = response.merge_gradients(model, None, x, scales, 0.1, audit=True)
    assert metrics["response/global_valid"] == 0
    assert metrics["sensor_response/global_valid"] == 8
    for p, grad in zip(params, reference):
        torch.testing.assert_close(p.grad, torch.ones_like(p) if grad is None else 1 + (0.1 / count) * grad)
