"""Numerical and scheduling invariants for the v1.13 performance paths."""

from types import SimpleNamespace

import pytest
import torch

from triview.training.compact_trainer import valid_prefix_returns
from triview.training.physical_rollout import advance_camera, prefix_return


def test_second_actor_graph_needs_headroom_and_can_be_released(monkeypatch):
    from contextlib import nullcontext
    from triview.rssm.actor_graph import ActorGraph

    free = [7]
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free[0] * 2**30, 24 * 2**30))
    graph = ActorGraph(pool=object())
    graph.prepare_second("cuda")
    assert not graph.checked
    graph.captures = 1
    graph.prepare_second("cuda")
    assert graph.checked and graph.second is None
    free[0] = 8
    graph.release_second(retry=True)
    graph.prepare_second("cuda")
    assert graph.second.secondary and graph.second.pool is None
    graph.second.captures = 1
    assert graph.capture_count == 2
    graph.release_second()
    graph.prepare_second("cuda")
    assert graph.second is None


def test_critic_normalization_reuse_preserves_adam_updates():
    from copy import deepcopy
    from triview.training.critic import ValueCritic, migrate_statistics

    torch.manual_seed(51)
    critic = ValueCritic(13, (16,), v_max=20.)
    inputs, labels = torch.randn(128, 13), torch.randn(128)
    migrate_statistics(critic, None, inputs)
    cached = deepcopy(critic)
    normalized = cached.norm(inputs)
    optimizers = [torch.optim.Adam(c.parameters()) for c in (critic, cached)]
    for _ in range(5):
        for ids in torch.randperm(len(inputs)).chunk(4):
            for opt, values in zip(optimizers, (critic(inputs[ids]), cached.from_normalized(normalized[ids]))):
                opt.zero_grad()
                (values - labels[ids]).square().mean().backward()
                opt.step()
    torch.testing.assert_close(critic.state_dict(), cached.state_dict(), rtol=0, atol=0)


def test_tail_only_prefix_preserves_terminal_surrogate_and_invalid_suffix():
    valid = torch.arange(5)[:, None] < torch.tensor([0, 1, 2, 3, 4, 5])
    timeout = torch.zeros_like(valid)
    timeout[1, 2] = True
    terminal = torch.zeros_like(valid, dtype=torch.float32)
    terminal[0, 1] = terminal[3, 4] = 1.0
    reward = torch.randn(5, 6, requires_grad=True)
    values = torch.randn(6, 6, requires_grad=True)
    inputs = reward, terminal.requires_grad_(), values
    full = valid_prefix_returns(*inputs, valid, timeout, 0.99, 1.0)[0]
    tail = values[valid.sum(0), torch.arange(6)]
    fast = prefix_return(reward, terminal, valid, tail, 0.99)
    torch.testing.assert_close(fast, full)
    expected = torch.autograd.grad(full.sum(), inputs)
    assert expected[1][0, 1].abs() > 0
    torch.testing.assert_close(torch.autograd.grad(fast.sum(), inputs), expected)


@pytest.mark.parametrize("phase", [[0, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 0]])
def test_camera_reuse_matches_dense_with_delay_and_stale_gradients(phase):
    from triview.rssm.vision import Vision

    frames = torch.randn(4, 32, 18, 32, requires_grad=True)
    view = Vision(frames, torch.tensor(phase), torch.tensor([0.0, 0.99, 0.33, 0.0]))
    sensor = SimpleNamespace(encode=lambda x: x.mean((-1, -2)))
    terrain = SimpleNamespace(student=SimpleNamespace(capture=lambda *args: torch.ones(4, 36, 64)))
    bodies = SimpleNamespace(position=None, rotation=None)
    previous = torch.randn(4, 10, requires_grad=True)
    rows = view.phase.argsort()
    capacity = max(sum(phase), 4 - sum(phase), 3)

    def run(compact):
        state, y = view, previous
        outputs = []
        for i in range(4):
            subset = rows[:capacity] if i % 2 else rows[-capacity:]
            state, y = advance_camera(terrain, bodies, state, sensor, y, rows=subset if compact else None)
            outputs.append(y)
        stack = torch.stack(outputs)
        return stack, torch.autograd.grad(stack.square().sum(), (frames, previous))

    torch.testing.assert_close(run(True), run(False))


def test_contact_time_batch_rejects_suffix_and_matches_sequential_gradients():
    from test_triview_v1 import wm_example
    from triview.training.v1_loss import dynamics_sequence

    _, task, batch = wm_example(0.25)
    b, t = batch.action.shape[:2]
    assert (b, t) == (2, 3)
    actions = batch.action.requires_grad_()
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[1, 2] = False
    calls = []
    # Force a contact-only rejection in the middle of the first prefix.
    actions = actions.detach().clone()
    actions[:, :, 0] = torch.arange(6).view(b, t)
    batch.action = actions.requires_grad_()

    def predict(state, previous, action, xi, task):
        return action, action, torch.ones(len(action), dtype=torch.bool)

    def integrate(state, delta, ok):
        return state._replace(joint_position=state.joint_position + delta), ok

    def decode(task, state, new, xi, hidden, delta, ok):
        calls.append(len(hidden))
        ok = ok & (hidden[:, 0] != 1)
        return hidden[:, None], new.joint_position[:, :4], ok

    def step(state, previous, action, xi, task):
        h, d, ok = predict(state, previous, action, xi, task)
        new, ok = integrate(state, d, ok)
        return new, d, *decode(task, state, new, xi, h, d, ok)

    model = SimpleNamespace(
        predict_increment=predict, integrate=integrate, decode_dynamics=decode, dynamics_step=step
    )

    def run(parallel):
        state, _, contact, ankle, valid = dynamics_sequence(model, task, batch, mask, parallel=parallel)
        loss = state.joint_position[valid].sum() + contact[valid].sum() + ankle[valid].sum()
        return valid, loss, torch.autograd.grad(loss, actions)[0]

    slow, fast = run(False), run(True)
    assert calls == [2, 2, 2, 6]
    torch.testing.assert_close(slow, fast)
    assert fast[0].tolist() == [[True, False, False], [True, True, False]]
    assert not fast[2][~fast[0]].any()


def test_step_timer_accumulates_stages_without_charging_gaps(monkeypatch):
    from triview.training import timing

    stamps = iter([1.0, 2.0, 3.0, 7.0, 10.0])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(stamps))
    timer = timing.StepTimer("cpu")
    timer.mark("wm")
    timer.mark()
    timer.mark("actor")
    timer.mark("wm")
    assert timer.seconds() == {"time/wm": 4.0, "time/actor": 4.0}


@pytest.mark.parametrize("n", [0, 5, 32, 47])
def test_pair_graph_preserves_common_random_numbers_and_owns_outputs(monkeypatch, n):
    from triview.training import action_value as av
    from triview.rssm.decoders import VisualBelief

    sample = dict(
        state=torch.zeros(n, 71),
        physics=torch.zeros(n, 33),
        reference_id=torch.zeros(n, 3),
        reference_origin=torch.zeros(n, 3),
        context=torch.zeros(n, 4),
        residual_velocity=torch.zeros(n, 29),
        memory=torch.zeros(n, 60),
    )
    belief = VisualBelief(*(torch.randn(n, 1) for _ in range(3)))
    prefix = (torch.randn(n, 10, 93), torch.randn(n, 10, 29), torch.full((n, 10), 9))
    draws, calls = [], []
    storage = torch.empty(32)

    def evaluate(runner, kind, *args):
        delta = args[-1]
        random = torch.rand(len(delta))
        draws.append(random)
        return random + delta[:, 0], torch.ones_like(random, dtype=torch.bool), random, random, random

    def graph(f, *args):
        calls.append(len(args[-1]))
        score, *rest = f(*args)
        return storage.copy_(score), *rest

    monkeypatch.setattr(av, "paired_rollout", evaluate)
    cache = SimpleNamespace(contexts=lambda layout, ids, *_: ids[None])
    runner = SimpleNamespace(
        layout=None,
        adapter=SimpleNamespace(reference_cache=cache, foot_ref_ids=None),
        value_rng=torch.Generator().manual_seed(1222),
        value_training=SimpleNamespace(graph=graph),
    )
    before = torch.random.get_rng_state()
    result = av.pair_labels(runner, sample, prefix, belief, torch.ones(n, dtype=torch.bool))
    assert torch.equal(before, torch.random.get_rng_state())
    if not n:
        assert result is None and not draws
        return
    ids, cmd, base, action, delta, diff, ok = result
    assert len(ids) == min(n, 32) and ok.all()
    assert calls == ([32, 32] if n >= 32 else [])
    assert torch.equal(draws[0], draws[1])
    torch.testing.assert_close(diff, 2 * delta[:, 0])


def test_audit_gpu_must_be_spare(monkeypatch, tmp_path):
    from scripts.diagnostics.async_audit import PairedAudit

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    with pytest.raises(ValueError, match="separate"):
        PairedAudit(SimpleNamespace(paired_audit_gpus=[9]), 0, tmp_path)
    worker = PairedAudit(SimpleNamespace(paired_audit_gpus=[7]), 0, tmp_path)
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "3276")
    assert not worker.submit(tmp_path / "unavailable.pt", 1)
    assert worker.job is None


def test_audit_launch_failure_preserves_checkpoint_and_falls_back(monkeypatch, tmp_path):
    from scripts.diagnostics.async_audit import PairedAudit

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "68")

    def fail(*args, **kwargs):
        raise OSError("worker unavailable")

    monkeypatch.setattr("subprocess.Popen", fail)
    args = SimpleNamespace(
        paired_audit_gpus=[7],
        full_terrain=True,
        num_envs=16,
        max_motions=32,
        seed=42,
        sonic_root=".",
        sonic_base="base.pt",
        native_asset_cache=".",
        buffer_steps=200,
        event_touchdown=False,
    )
    worker = PairedAudit(args, 0, tmp_path)
    checkpoint = tmp_path / "model_9.pt"
    checkpoint.touch()
    assert not worker.submit(checkpoint, 9)
    link = tmp_path / "paired_workers/9/checkpoint.pt"
    assert checkpoint.exists() and not link.exists()
    link.touch()
    assert not worker.submit(checkpoint, 9)
    assert link.exists() and worker.job is None


def test_timing_report_separates_steady_steps_from_wall_time():
    from scripts.diagnostics.training_speed import summarize

    rows = [
        {
            "iteration": i,
            "previous_iteration_wall_s": 5,
            "seconds": i + 1,
            "pytorch_peak_allocated_bytes": 1,
            "pytorch_peak_reserved_bytes": 2,
            "actor_updated": True,
            "wm_updates_applied": 10,
            "numerical_resets": 0,
            "wm_loss": 1,
            "actor_loss": 2,
            "critic_loss": 3,
            "wm_recursive/nonfinite_or_invalid": 0,
            "wm_recursive/invalid_depth": 0,
        }
        for i in range(6)
    ]
    rows[2]["action_value/pair_count"] = 32
    rows[2]["actor_second_graph"] = True
    rows[2]["wm_update_time"] = 1.
    rows[2]["actor_critic_time"] = 1.2
    rows[3]["checkpoint"] = "model_3.pt"
    rows[4]["motion_reloaded"] = True
    rows[5]["time/audit"] = 2
    summary = summarize(rows, 1)
    assert summary["wall_s"] == 31
    assert summary["steady"]["seconds"] == 2.5
    assert summary["ordinary"]["seconds"] == 2
    assert summary["paired"]["seconds"] == 3
    assert summary["steady"]["wall_per_iteration_s"] == 5
    assert summary["steady"]["wall_samples"] == 2
    assert summary["paired"]["second_graph_steps"] == 1
    assert summary["paired"]["wm_s"] == 1.
    assert summary["paired"]["actor_critic_s"] == 1.2
    with pytest.raises(ValueError, match="continuous"):
        summarize(rows[1:], 1)
    rows[2]["memory/before_collect_free_gib"] = 3.0
    rows[3]["memory/before_collect_free_gib"] = 2.5
    resumed = summarize(rows[1:], 0, start=1)
    assert resumed["min_free_gib"]["memory/before_collect_free_gib"] == 2.5
    del rows[2]["previous_iteration_wall_s"]
    with pytest.raises(ValueError, match="restart"):
        summarize(rows, 1)


def test_rollout_camera_wrap_preserves_history_and_gradient_inputs():
    from triview.rssm.vision import RolloutCamera, Vision, push

    history = torch.randn(5, 32, 18, 32)
    phase = torch.tensor([0, 1, 1, 0, 1])
    view = Vision(history.clone(), phase, torch.tensor([0.0, 0.75, 0.01, 0.59, 1.0]))
    ring = RolloutCamera(view)
    saved = []
    for i in range(75):
        image = torch.randn(5, 18, 32)
        frames = push(view.history, image, view.phase.bool(), torch.zeros(5, dtype=torch.bool))
        view = Vision(frames, 1 - view.phase, view.delay)
        rows = torch.tensor([4, 1, 0]) if i % 3 else None
        stack = ring.push(image, rows)
        expected = view.stack() if rows is None else view.stack()[rows]
        saved.append((stack, expected))
    # The backward pass can retain any intermediate CNN input until the final step.
    for value, expected in saved:
        assert torch.equal(value, expected)
    assert torch.equal(phase, torch.tensor([0, 1, 1, 0, 1]))


def test_reference_reload_keeps_original_indices_full_checkpoint_and_long_queries():
    from triview.sim.bridge.reference_cache import ReferenceCache
    from triview.training.compact_contract import CompactLayout
    from triview.training.reference_context import ReferenceFrames

    layout = CompactLayout(("reward",))
    offsets = torch.tensor([0, 200, 420, 454, 655, 660])
    data = dict(
        offsets=offsets,
        bodies=torch.randn(660, 14, 13),
        joints=torch.randn(660, 58),
        contact=torch.randn(660, 2, 2),
    )
    original = ReferenceFrames(**data)

    def bank(data, generation):
        p, q, v, w = data["bodies"].split((3, 4, 3, 3), -1)
        a, b = data["joints"].chunk(2, -1)
        lib = SimpleNamespace(
            body_pos_w=p,
            body_quat_w=q,
            body_lin_vel_w=v,
            body_ang_vel_w=w,
            dof_pos=a,
            dof_vel=b,
            length_starts=offsets[:-1],
        )
        return SimpleNamespace(lib=lib, generation=generation)

    c = SimpleNamespace(
        frame_skips=5,
        reference_contact_events=SimpleNamespace(
            contact_mask=data["contact"][..., 0], contact_confidence=data["contact"][..., 1]
        ),
    )
    env = SimpleNamespace(device="cpu", reference=c, motion_bank=bank(data, 4))
    cache = ReferenceCache(env)
    assert cache.register_current() == 4
    assert cache.entries[4].bodies[0] is env.motion_bank.lib.body_pos_w
    ids = torch.tensor([[4, 3, 58], [4, 1, 59], [4, 3, 61], [4, 2, 34], [4, 4, -2]])
    replay = SimpleNamespace(size=1, data={"reference_id": ids[None]})
    origin, seed, feet = torch.randn(len(ids), 3), torch.randn(len(ids), 65), (6, 12)

    def compare(horizon):
        expected = original.contexts(layout, ids[:, 1], ids[:, 2], origin, seed, horizon, 5, feet)
        actual = cache.contexts(layout, ids, origin, seed, horizon, feet)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    compare(32)
    cache.retire(replay, 32)
    assert len(cache.entries[4].frames.bodies) < 200
    assert torch.equal(cache.entries[4].offsets, offsets)
    compare(0)
    compare(32)
    compare(96)
    torch.testing.assert_close(cache.state_dict()[4], data, atol=0, rtol=0)
    env.motion_bank = bank(dict(data, bodies=data["bodies"] + 1), 5)
    cache.register_current()
    mixed = ids.clone()
    mixed[1::2, 0] = 5
    expected = cache.contexts(layout, mixed, origin, seed, 32, feet)
    other = ReferenceCache(env)
    other.load_state_dict(
        cache.state_dict(), replay=SimpleNamespace(size=1, data={"reference_id": mixed[None]})
    )
    assert env.motion_bank.generation == 6
    torch.testing.assert_close(
        other.contexts(layout, mixed, origin, seed, 32, feet), expected, rtol=0, atol=0
    )
    other.prune([5])
    assert set(other.entries) == {5, 6}
    with pytest.raises(RuntimeError, match="Missing replay"):
        other.contexts(layout, mixed, origin, seed, 32, feet)


def test_allocator_guard_reports_real_release_and_skips_pinned_blocks(monkeypatch):
    from contextlib import nullcontext
    from triview.training.memory import DeviceMemory, GIB

    guard = DeviceMemory("cuda:0")
    reserved = [14 * GIB]
    trims = []

    def trim():
        trims.append(True)
        reserved[0] = 13 * GIB

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 * GIB - reserved[0], 24 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved[0])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 10 * GIB)
    monkeypatch.setattr(torch.cuda, "empty_cache", trim)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    guard.sample("before_collect", guard=True)
    row = guard.drain()
    assert row["memory/released_gib"] == 1 and row["memory/torch_unused_gib"] == 3
    assert row["memory/device_free_gib"] == 2 and row["memory/non_torch_used_gib"] == 9
    reserved[0] += 128 * 2**20
    guard.sample("before_collect", guard=True)
    assert guard.drain()["memory/trim_count"] == 0
    guard.sample("audit", boundary=True)
    assert len(trims) == 2
