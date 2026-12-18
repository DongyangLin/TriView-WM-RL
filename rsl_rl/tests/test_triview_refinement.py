"""Counterexamples for the mixed real/imagined TriView objectives."""

from types import SimpleNamespace

import pytest
import torch

from rsl_rl.triview_rssm.refinement import (
    contact_uncertainty,
    preimpact_risk,
    replay_target,
    scale_gradient,
    value_gain,
)
from rsl_rl.world_model_teacher.trainer import ImaginedUpdateConfig


def test_real_returns_stop_at_first_end_and_never_train_on_missing_bootstrap():
    reward = torch.ones(7, 33, requires_grad=True)
    valid = torch.ones_like(reward, dtype=torch.bool)
    end = torch.zeros_like(valid)
    clip, fail = end.clone(), end.clone()
    fail[1, 1] = clip[2, 1] = fail[6, 31] = True
    end |= fail | clip
    end[1:4, 3] = True  # Timeout after prior failure/completion does not disqualify either.
    valid[1:3, 2:] = False
    valid[4, 5] = False  # Motion reload or invalid sample, no legitimate termination.
    valid[5:, -1] = False
    tail = torch.full((7,), 3.0, requires_grad=True)
    y, keep = replay_target(reward, valid, end, fail, clip, tail, 0.99)
    assert not y.requires_grad
    assert keep.tolist() == [True, True, True, False, False, False, True]
    returns = sum(0.99**t for t in range(32))
    torch.testing.assert_close(y, torch.tensor([returns + 0.99**32 * 3, 1.99, 1.99, 0.0, 0.0, 0.0, returns]))


def test_gain_preserves_values_and_reliable_long_horizon():
    u = torch.zeros(32, 4, requires_grad=True)
    with torch.no_grad():
        u[:, 1] = 0.8
    cut = torch.zeros_like(u, dtype=torch.bool)
    switch = cut.clone()
    cut[-1, 2], switch[-1, 3] = True, True
    w = value_gain(u, cut, switch)
    v = torch.randn_like(w, requires_grad=True)
    scaled = scale_gradient(v, w)
    assert torch.equal(v, scaled)
    scaled[-1].sum().backward()
    assert u.grad is None
    assert v.grad[-1, 0] == 1 and 0 < v.grad[-1, 1] < 0.3
    assert v.grad[-1, 2] == pytest.approx(0.2) and v.grad[-1, 3] == 0


def test_side_approach_only_and_correct_gradient_signs():
    gap = torch.full((6, 2, 2), 0.03)
    normal = torch.zeros(6, 2, 2, 3)
    normal[..., 0, 2] = 1.0
    normal[..., 1, 0] = 1.0
    speed = torch.full_like(normal, -0.6)
    valid = torch.ones_like(gap, dtype=torch.bool)
    speed[1] *= -1
    gap[2] = -0.01
    normal[3, :, 1] = normal[3, :, 0]
    valid[4, :, 1] = False
    gap[5] = 0.06
    c = SimpleNamespace(gap=gap.requires_grad_(), normal=normal, velocity=speed.requires_grad_(), valid=valid)
    cost = preimpact_risk(c)
    assert cost[0] > cost[5] > 0 and not cost[1:5].any()
    reward = torch.ones_like(cost)
    shaped = reward - 0.04 * (cost - cost.detach())
    assert torch.equal(reward, shaped)
    shaped.sum().backward()
    assert (gap.grad[0, :, 1] > 0).all() and (speed.grad[0, :, 1, 0] > 0).all()
    assert not gap.grad[1:5].any() and not speed.grad[1:5].any()
    assert not speed.grad[..., 0, :].any() and not gap.grad[..., 0].any()
    p = torch.zeros(6, 2)
    p[1] = 1.0
    p[5] = 0.5
    u = contact_uncertainty(c, p)
    assert not u.requires_grad and u[0] < 0.01 and u[1] > 0.99 and u[5] == 1.0


@pytest.mark.parametrize('bad', [-1.0, float('inf'), float('nan')])
def test_refinement_weights(bad):
    with pytest.raises(ValueError):
        ImaginedUpdateConfig(preimpact_coef=bad)
    with pytest.raises(ValueError):
        ImaginedUpdateConfig(real_value_coef=bad)


def test_replay_ring_reconstructs_two_endpoints_and_does_not_advance_actor_rng():
    from rsl_rl.triview_rssm.refinement import sample_real_values
    from rsl_rl.world_model_teacher.compact_contract import CompactLayout
    from rsl_rl.world_model_teacher.compact_replay import CompactReplayConfig, CompactReplay

    layout = CompactLayout(("r",))
    cfg = CompactReplayConfig(40, 2, (16, 16), layout.context_dim, 1, ("r",), 10**7, compact_context=True)
    replay = CompactReplay(cfg, schema_id="wrapped")
    replay.ptr, replay.size = 23, 40
    data = replay.data
    for v in data.values():
        v.zero_()
    ages = (torch.arange(40) - replay.ptr) % 40
    data["episode_step"][:] = ages[:, None]
    data["state"][..., 3] = 1.0
    data["state"][..., 0] = ages[:, None].float()
    data["valid"].fill_(True)
    data["continuation"].fill_(True)
    data["reward"][:] = ages[:, None].float()
    data["reference_id"][..., 2] = ages[:, None]
    data["continuation"][replay.ptr + 1] = False
    replay.context_resolver = lambda identity, origin, seed: identity[:, 2:3].float()

    def features(state, z, context, *args, **kwargs):
        torch.testing.assert_close(state.position[:, :1], context)
        return context

    task = SimpleNamespace(
        layout=layout, bodies=lambda *_: None, terrain_height=lambda *_: None, critic_features=features
    )
    runner = SimpleNamespace(
        task=task,
        replay=replay,
        device="cpu",
        iteration=12,
        world_size=2,
        rank=1,
        critic=lambda x: x[:, 0],
        _provider=lambda **kw: None,
    )
    before = torch.get_rng_state()
    x, y, keep = sample_real_values(runner, 128, 1.0)
    assert torch.equal(torch.get_rng_state(), before)
    assert x.min() == 0 and x.max() == 7
    assert torch.equal(keep, x[:, 0] > 1)
    torch.testing.assert_close(y[keep], (x[keep, 0] + 16) * 33)


def test_state_gain_filters_overconfident_outliers_without_changing_value():
    from rsl_rl.triview_rssm.refinement import state_confidence

    features = torch.tensor([[[1., 1.], [3., -3.]]], requires_grad=True)
    g = state_confidence(torch.nn.Identity(), features, 1.5)
    assert not g.requires_grad
    torch.testing.assert_close(g, torch.tensor([[1., .25]]))
    v = features.sum(-1)
    scaled = scale_gradient(v, g)
    torch.testing.assert_close(v, scaled)
    scaled.sum().backward()
    torch.testing.assert_close(features.grad, g[...,None].expand_as(features))
    with pytest.raises(ValueError):
        ImaginedUpdateConfig(value_state_rms=1.5)
