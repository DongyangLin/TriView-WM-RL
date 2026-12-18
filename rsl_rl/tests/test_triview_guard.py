"""Regression tests for physical outliers, TD truncation and paired diagnostics."""

from types import SimpleNamespace as NS

import pytest
import torch

from rsl_rl.world_model_teacher.compact_trainer import (
    critic_regression,
    imagination_health,
    valid_prefix_returns,
)
from rsl_rl.world_model_teacher.trainer import ImaginedUpdateConfig


def test_alarm_is_local_and_detects_cancelled_rewards_and_nonfinite_values():
    joint = torch.zeros(8, 29)
    joint[1, 5] = -101.0
    joint[7, 4] = 3000.0
    angular = torch.zeros(8, 3, 3)
    angular[2, 1] = torch.tensor([60.0, 81.0, 0.0])
    terms = torch.zeros(8, 5)
    terms[0, 2] = -0.6  # Real fall penalty must survive.
    terms[3] = -0.6
    terms[4, :2] = torch.tensor([-1.26, 1.26])
    terms[5, 1] = float('nan')
    terms[6, 0] = float('inf')
    mask = torch.arange(8) < 7
    ok, trace = imagination_health(
        NS(joint_velocity=joint), NS(angular_velocity=angular), terms.sum(1), terms, mask
    )
    assert torch.equal(ok, torch.arange(8) == 0)
    assert trace.isfinite().all() and trace[-1].count_nonzero() == 0
    assert trace[:, 4].sum() == 2 and trace[:, 5].sum() == 4


def test_guard_uses_last_safe_bootstrap_for_actor_and_critic():
    rewards = torch.tensor([1.0, -1000.0, 999.0], requires_grad=True)
    values = torch.tensor([3.0, 4.0, 900.0, 555.0], requires_grad=True)
    valid = torch.tensor([True, False, False])
    for lam in (1.0, 0.95):
        target = valid_prefix_returns(rewards, torch.zeros(3), values, valid, ~valid, 0.99, lam)
        dr, dv = torch.autograd.grad(target[0], (rewards, values))
        torch.testing.assert_close(target[0], torch.tensor(4.96))
        torch.testing.assert_close(dr, torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(dv, torch.tensor([0.0, 0.99, 0.0, 0.0]))


def test_critic_huber_keeps_local_scale_and_bounds_tail_gradient():
    error = torch.tensor([-45000.0, -2.0, -0.1, 0.0, 0.3, 2.0, 45000.0], requires_grad=True)
    torch.testing.assert_close(critic_regression(error, 0.0), error.square())
    robust = critic_regression(error, 2.0)
    torch.testing.assert_close(robust[1:-1], error[1:-1].square())
    robust.sum().backward()
    torch.testing.assert_close(error.grad, 2.0 * error.detach().clamp(-2.0, 2.0))
    for v in (-1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            ImaginedUpdateConfig(critic_huber_delta=v)


def test_paired_returns_never_include_rewards_after_reset(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.perceptive_sonic.summarize_triview_fd import discounted
    from scripts.perceptive_sonic.audit_triview_fd import prefix_mask

    data = dict(
        reward=torch.tensor([[1.0, 2.0], [-0.6, 3.0], [100.0, 5.0]]),
        ended=torch.tensor([[False, False], [True, False], [False, False]]),
    )
    result = discounted(data, torch.tensor([0, 1]), torch.tensor([3, 2]))
    torch.testing.assert_close(result.float(), torch.tensor([1.0 - 0.99 * 0.6, 3.0 + 0.99 * 5.0]))
    after = discounted(data, 2, 1)
    assert after.tolist() == [0.0, 5.0]
    valid = torch.ones_like(data['ended'])
    assert prefix_mask(valid, data['ended']).tolist() == [[True, True], [True, True], [False, True]]


def test_impact_margin_is_gated_per_foot_and_has_finite_surrogate(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.perceptive_sonic.audit_triview_impact_fd import scores

    force = torch.tensor(
        [[[3.0, 4.0, 2.0], [3.0, 4.0, -1.0]], [[0.5, 0.0, 0.0], [6.0, 0.0, 2.0]]], requires_grad=True
    )
    result = scores(force, torch.tensor([[3.0], [3.0]]), 1.0)
    assert result[:, 0].tolist() == [-1.0, 0.0]
    result[:, 1].sum().backward()
    assert torch.isfinite(force.grad).all() and force.grad[1, 1, 0] < 0.0


def test_cluster_interval_preserves_count_weighting(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.perceptive_sonic.summarize_triview_fd import grouped_interval

    mask = torch.tensor([[True, False, True], [True, False, False]])
    value = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    result = grouped_interval(value, mask)
    assert result['n'] == 3 and result['lanes'] == 2 and result['mean'] == pytest.approx(2 / 3)
    assert grouped_interval(value, torch.zeros_like(mask)) is None
