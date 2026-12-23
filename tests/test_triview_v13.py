"""v1.13 bounded online bootstrap and the two local stop-gradients."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_training_compact import setup
from test_training_hybrid_reward import fixture
from triview.sim.runner import TriViewTrainingConfig
from triview.training.calibration import newton_value_errors
from triview.training.compact_provider import CompactInputProvider
from triview.training.compact_trainer import (
    compact_actor_critic_update,
    critic_bound_metrics,
    critic_targets,
    valid_prefix_returns,
)
from triview.training.critic import ValueCritic, value_upper_bound
from triview.training.trainer import ImaginedUpdateConfig


def test_online_critic_version_contract():
    cfg = TriViewTrainingConfig(architecture="v1", v13=True)
    assert cfg.dual_response and cfg.action_value and not cfg.calibrated
    assert cfg.horizon == 32 and cfg.critic_huber_delta == cfg.real_value_coef == 0
    assert TriViewTrainingConfig(architecture="v1", v12=True).critic_huber_delta == 2
    for bad in (dict(critic_huber_delta=2), dict(v12=True), dict(real_value_coef=0.5), dict(horizon=8)):
        with pytest.raises(ValueError):
            TriViewTrainingConfig(architecture="v1", v13=True, **bad)


def test_bound_tracks_only_active_positive_weights():
    weights = dict(tracking=8.0, stance=2.0, clearance=2.0, gate=1.0e-6, failure=-30.0, inactive=10.0)
    manager = SimpleNamespace(
        active_terms=list(weights)[:-1], get_term_cfg=lambda k: SimpleNamespace(weight=weights[k])
    )
    assert value_upper_bound(manager, 0.02, 0.99) == pytest.approx(24.000002)
    manager.active_terms.remove("stance")
    assert value_upper_bound(manager, 0.01, 0.9) == pytest.approx(1.0000001)
    with pytest.raises(ValueError):
        value_upper_bound(manager, 0.01, 1.0)


def test_only_the_bootstrap_readout_detaches_history(fixture):
    task, state, xi, context, memory = setup(fixture)
    provider = CompactInputProvider(task.layout, task.physics, xi)
    memory.requires_grad_()
    state = state._replace(linear_velocity=state.linear_velocity.detach().requires_grad_())
    height = torch.randn(3, 1, 16, 16, requires_grad=True)
    args = state, height, context, memory, xi, provider
    raw = task.critic_features(*args)
    masked = task.critic_features(*args, detach_history=True)
    torch.testing.assert_close(raw, masked, rtol=0, atol=0)
    critic = ValueCritic(raw.size(-1), v_max=24.0).requires_grad_(False)
    actions, velocity, terrain = torch.autograd.grad(
        critic.bootstrap(masked).sum(), (memory, state.linear_velocity, height)
    )
    assert not actions[:, :58].any()
    assert actions[:, 58:].norm() and velocity.norm() and terrain.norm()
    full = torch.autograd.grad(critic(raw).sum(), memory)[0]
    assert full[:, :29].norm() and full[:, 29:58].norm()
    torch.testing.assert_close(actions[:, 58:], full[:, 58:])
    # The reward's reference to this same history must still carry a gradient.
    assert torch.autograd.grad(task.layout.memory(memory)["previous_residual"].sum(), memory)[0].sum() == 87


def test_bounded_lambda_labels_and_actual_bootstrap_masks():
    cfg = ImaginedUpdateConfig()
    rewards = torch.zeros(3, 5, requires_grad=True)
    valid = torch.arange(3)[:, None] < torch.tensor([3, 1, 2, 1, 0])
    done = torch.zeros_like(rewards)
    done[0, 1] = 1
    timeout = torch.zeros_like(valid)
    timeout[1, 2] = True
    raw = torch.full((4, 5), 50.0, requires_grad=True)
    with torch.no_grad():
        raw[1, 3] = -120.0
        rewards[0, 1] = -36.0
        rewards[0, 0] = 20.0
    values, targets = critic_targets(rewards, done, raw, valid, timeout, cfg, 24.0)
    assert not targets.requires_grad and not values.requires_grad
    assert targets[0, 0] == 24 and targets[0, 1] == -36
    assert targets[1, 2] == pytest.approx(0.99 * 24)
    assert targets[0, 3] == pytest.approx(0.99 * -120)
    stats = critic_bound_metrics(raw.detach(), valid, done, timeout, 24.0)
    assert stats["critic/bootstrap_samples"] == 3
    assert stats["critic/bootstrap_clamp_fraction"] == pytest.approx(2 / 3)
    assert stats["critic/raw_p99"] == 50
    old, legacy = critic_targets(rewards, done, raw, valid, timeout, cfg, None)
    assert old is raw
    torch.testing.assert_close(legacy, valid_prefix_returns(rewards, done, raw, valid, timeout, 0.99, 0.95))


def test_online_mse_corrects_raw_overshoot_and_freezes_targets():
    model = nn.Module()
    model.config = SimpleNamespace(action_value=True)
    policy = nn.Linear(29, 1)
    critic = ValueCritic(3, (8,), v_max=24.0)
    with torch.no_grad():
        for param in critic.parameters():
            param.zero_()
        critic.net[-1].bias.fill_(40.0)
    outputs = []
    opt = torch.optim.SGD(critic.parameters(), lr=0.1)
    opt.register_step_post_hook(lambda *_: outputs.append(critic.net[-1].bias.item()))

    def rollout(model, task, policy, online, provider, start, contexts, config, kernels, upper, flat, delta):
        assert online is critic and not any(p.requires_grad for p in online.parameters())
        x = start.geometry
        assert (online.bootstrap(x) == 24).all()
        objective = policy(delta).mean()
        zero = x.new_zeros(())
        reward = x.new_full((32, len(x)), 0.24)
        valid = torch.ones_like(reward, dtype=torch.bool)
        flags = ~valid
        return (
            objective,
            zero,
            zero,
            zero,
            zero,
            valid.sum(),
            valid[0].sum(),
            x,
            x.expand(32, -1, -1),
            reward,
            torch.zeros_like(reward),
            valid,
            flags,
            valid[-1],
            flags,
            None,
            flags,
            flags,
            None,
            zero,
        )

    start = SimpleNamespace(geometry=torch.randn(8, 3), initial_contact=None)
    args = (
        model,
        SimpleNamespace(analytic_names=()),
        policy,
        critic,
        None,
        start,
        None,
        torch.optim.SGD(policy.parameters(), lr=0.01),
        opt,
    )
    result = compact_actor_critic_update(*args, actor_graph=rollout)
    assert result["critic/updates"] == len(outputs) == 20
    assert result["critic/bootstrap_clamp_fraction"] == 1.0
    assert result["critic/raw_p50"] == 40.0
    # All 20 MSE steps must still correct the overshoot despite the saturated bootstrap.
    assert outputs == pytest.approx([40.0 - 0.1 * i for i in range(1, 21)])
    assert critic.norm.count == 8 * 33
    assert "norm/target_max_scale" not in result
    with pytest.raises(ValueError, match="imagination-only"):
        compact_actor_critic_update(*args, actor_graph=rollout, real_values=(None, None, None))


def test_newton_audit_distinguishes_complete_and_bootstrapped_returns():
    predicted = torch.tensor([40.0, 5.0, 3.0, torch.nan], requires_grad=True)
    labels = torch.tensor([10.0, 7.0, 5.0, torch.nan])
    valid = torch.tensor([True, True, True, False])
    tail = torch.tensor([False, True, True, False])
    stats = newton_value_errors(predicted, labels, valid, tail)
    assert stats["critic_real_samples"] == 3
    assert stats["critic_newton/terminal_bias"] == 30.0
    assert stats["critic_newton/continuing_bias"] == -2.0
    assert stats["critic_real_mae"] == pytest.approx(34.0 / 3)
    assert not any(v.requires_grad for v in stats.values())
    empty = newton_value_errors(predicted, labels, valid & tail, tail)
    assert empty["critic_newton/terminal_samples"] == 0
    assert all(torch.isfinite(v) for v in empty.values())
