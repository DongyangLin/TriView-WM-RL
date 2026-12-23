"""Sensor-only inference gradients, state feedback and paired Newton comparisons."""

from types import SimpleNamespace

import torch
from torch import nn

from scripts.diagnostics.reward_direction import Probe, agreement, paired_mask
from triview.evaluation.reward_step import CorrectedController, ascent, prediction
from triview.rssm.decoders import SensorModel, V1Config
from triview.rssm.model import Belief


def sensor():
    cfg = V1Config(("a", "b"), (0, 1), (), 4, student_depth=True)
    return SensorModel(cfg).eval().requires_grad_(False)


@torch.no_grad()
def test_reward_gradient_through_future_belief_and_local_enable_grad():
    torch.manual_seed(42)
    model = sensor().double()
    a = torch.randn(4, 29, dtype=torch.double)
    b = Belief(torch.randn(4, 192, dtype=torch.double), torch.randn(4, 48, dtype=torch.double))
    command = torch.randn(4, 10, 64, dtype=torch.double)
    direction, grad, groups = ascent(model, b, command, a)
    torch.testing.assert_close(
        direction.square().mean(-1).sqrt(), torch.ones(4, dtype=a.dtype), rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(groups, prediction(model, b, command, a))
    u = torch.randn_like(a)
    # The Gaussian head casts the location to float32 even in a double model.
    # Use a displacement well above its quantization scale.
    eps = 0.01
    fd = (prediction(model, b, command, a + eps * u) - prediction(model, b, command, a - eps * u)).sum(-1) / (
        2 * eps
    )
    torch.testing.assert_close((grad * u).sum(-1), fd, atol=2.0e-7, rtol=1.0e-4)
    assert (prediction(model, b, command, a + 0.01 * direction).sum(-1) > groups.sum(-1)).all()
    assert not any(p.grad is not None for p in model.parameters())


class MockController(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor = sensor()

    def forward(self, h, z, history, base, last, frames, executed, reset, *args):
        h = self.sensor.commit(Belief(h, z), executed, reset)
        return base + last, h, z, history, base, last, frames


def test_one_update_then_commit_executed_not_hypothetical_action():
    n = 3
    c = MockController()
    wrap = CorrectedController(c, 0.03)
    old = (
        torch.randn(n, 192),
        torch.randn(n, 48),
        torch.randn(n, 10, 93),
        torch.randn(n, 29),
        torch.randn(n, 29),
        torch.zeros(n, 32, 18, 32),
    )
    action = torch.randn(n, 29)
    reset = torch.tensor([False, True, False])
    extra = (reset, None, None, torch.randn(n, 10, 64), None, None)
    a, *cache = c(*old, action, *extra)
    corrected, *next_cache = wrap(*old, action, *extra)
    torch.testing.assert_close(cache, next_cache)
    torch.testing.assert_close((corrected - a).square().mean(-1).sqrt(), torch.full((n,), 0.03))
    executed = corrected + 0.2
    _, *actual = wrap(*next_cache, executed, *extra)
    torch.testing.assert_close(actual[0], c.sensor.commit(Belief(*cache[:2]), executed, reset))
    for p in c.sensor.reward.parameters():
        p.zero_()
    fallback, *_ = wrap(*old, action, *extra)
    torch.testing.assert_close(a, fallback)


def test_paired_mask_excludes_drift_invalid_and_reset():
    x = dict(
        start=torch.zeros(5, 3),
        reference=torch.zeros(5, 3),
        live=torch.ones(5, dtype=torch.bool),
        invalid=torch.zeros(5, dtype=torch.bool),
    )
    left = SimpleNamespace(**x)
    right = SimpleNamespace(**{k: v.clone() for k, v in x.items()})
    right.start[1, 1] = 0.001
    right.reference[2, 0] = 1
    right.live[3] = False
    right.invalid[4] = True
    assert paired_mask(left, right).tolist() == [True, False, False, False, False]
    probe = Probe(0)
    probe.rows = [torch.ones(5, 6), torch.ones(5, 6) * 2]
    torch.testing.assert_close(probe.returns()[0, :, 0], torch.tensor([1.0, 2.98, 2.98, 2.98]))
    result = agreement(torch.ones(3), torch.tensor([1.0, 0.0, -1.0]), torch.ones(3, dtype=torch.bool), 1e-5)
    assert result["decisive"] == 2 and result["agreement"] == 0.5


def test_newton_fork_rewinds_mutable_buffers_controller_and_history(monkeypatch):
    from scripts.diagnostics.reward_direction import NewtonFork

    fork = NewtonFork()
    progress = SimpleNamespace(history_index=4)
    env = SimpleNamespace(
        device="cuda",
        termination_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=progress)),
    )
    state = torch.ones(2, 7)
    monkeypatch.setattr(fork, "buffers", lambda _: iter([state]))
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: 42)
    restored = []
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda rng, device: restored.append(rng))
    resets = torch.zeros(2, dtype=torch.bool)
    inputs = ([torch.ones(2, 3)], resets, ~resets, resets, torch.zeros(2))
    cache, _, _, invalid, _ = fork.branch(env, *inputs)
    cache[0].zero_()
    invalid.fill_(True)
    state.zero_()
    progress.history_index = 8
    cache, _, _, invalid, _ = fork.branch(env, *inputs)
    assert restored == [42] and progress.history_index == 4
    assert state.eq(1).all() and cache[0].eq(1).all() and not invalid.any()
