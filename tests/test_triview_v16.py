"""v1.16 online identification, delayed credit and version isolation."""
from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch

from scripts.rsl_rl.train import stratify_terrain
from triview.sim.runner import TriViewTrainingConfig
from triview.training.compact_contract import CompactLayout
from triview.training.landing import progress_deficit, settle, sole_coverage, support_gate
from triview.training.response import identify_mobility, identify_relaxation


def test_strata_with_fixed_columns_and_no_rng():
    terrain = SimpleNamespace(terrain_origins=torch.randn(12, 17, 3),
        terrain_types=torch.randperm(1024) % 17, terrain_levels=torch.zeros(1024, dtype=torch.int32),
        env_origins=torch.zeros(1024, 3))
    before = torch.random.get_rng_state()
    columns = terrain.terrain_types.clone()
    ids = torch.arange(1024) % 4 != 0
    stratify_terrain(terrain, 4, 1)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(columns, terrain.terrain_types)
    assert not terrain.env_origins[~ids].any()
    assert (terrain.terrain_levels[ids].bincount() == 64).all()
    for col in range(17):
        counts = terrain.terrain_levels[ids & (columns == col)].bincount(minlength=12)
        assert counts.max() - counts.min() <= 1
    torch.testing.assert_close(terrain.env_origins[ids], terrain.terrain_origins[terrain.terrain_levels[ids], columns[ids]])


def test_version_and_replay_contract():
    cfg = TriViewTrainingConfig(architecture="v1", v16=True)
    assert cfg.external_contact and cfg.single_frame and not cfg.v15 and cfg.actor_lr_scale == .5
    with pytest.raises(ValueError):
        replace(cfg, v15=True)
    old = CompactLayout(())
    layout = CompactLayout((), "triview_v16_landing")
    assert old.memory_dim == 493 and layout.memory_dim == 509
    x = torch.randn(3, layout.memory_dim)
    torch.testing.assert_close(layout.pack_memory(layout.memory(x)), x)
    with pytest.raises(ValueError):
        old.memory(x)


def test_identification_and_frozen_action_derivative():
    from triview.rssm.decoders import ExplicitDynamics
    from triview.rssm.contact_decoder import V15_LAYOUT
    from test_triview_v14 import fixture
    n = 128
    a = torch.randn(n, 29)
    vel = torch.randn(n, 29)
    pairs = dict(plus=a, minus=-a, previous_action=torch.zeros_like(a),
                 state=vel, next_dq=.8*vel, valid=torch.arange(n) != 0,
                 target=torch.cat((torch.zeros(n, 6), 4*a), -1))
    pairs["target"][0] = float("nan")
    k = identify_mobility(pairs)
    d = identify_relaxation(pairs, k)
    torch.testing.assert_close(k[:, 6:], 2*torch.eye(29))
    torch.testing.assert_close(d, torch.tensor(.2))
    cfg, _ = fixture()
    net = ExplicitDynamics(replace(cfg, **V15_LAYOUT, response_prior=True))
    net.mobility.copy_(k)
    net.joint_decay.copy_(d)
    x = torch.randn(2, 129, requires_grad=True)
    y = net.velocity(torch.zeros(2, 1024), x)
    grad, = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(grad[:, 100:], torch.full_like(grad[:, 100:], 6.))
    torch.testing.assert_close(grad[:, 42:71], torch.full_like(grad[:, 42:71], -1.6))


def test_shortfall_rotates_and_only_fires_while_falling_behind():
    x = torch.tensor([[0., 0.]], requires_grad=True)
    ref = torch.tensor([[.16, 0.]])
    v = torch.tensor([[-.4, .1]], requires_grad=True)
    ok = torch.tensor([True])
    z = torch.zeros_like(ref)
    p = progress_deficit(ref, x, z, v, ok)
    assert 0 < p < .1
    dx, dv = torch.autograd.grad(-p.sum(), (x, v))
    assert dx[0,0] > 0 and dv[0,0] > 0
    rot = torch.tensor([[0., 1.], [-1., 0.]])
    torch.testing.assert_close(p, progress_deficit(ref@rot+3, x@rot+3, z+3, v@rot, ok))
    assert not progress_deficit(ref, x, z, v, ~ok).any()
    assert not progress_deficit(ref, x, z, -v, ok).any()
    assert not progress_deficit(ref, ref+1, z, v, ok).any()
    assert not progress_deficit(ref, x, ref, v, ok).any()


def test_support_coverage_edge_and_gradient():
    class Tread:
        def height(self, xy):
            return torch.where(xy[..., 0] < .115, 0., torch.inf)
    p = torch.tensor([[[.005, 0., .035], [-.1, 0., .035]]], requires_grad=True)
    rot = torch.eye(3).expand(1, 2, 3, 3)
    hard = sole_coverage(p, rot, Tread(), smooth=False)
    soft = sole_coverage(p, rot, Tread(), smooth=True)
    torch.testing.assert_close(hard, torch.tensor([[6/9, 1.]]))
    torch.testing.assert_close(soft, hard)
    grad, = torch.autograd.grad(soft.sum(), p)
    assert grad.isfinite().all() and grad[0,0,0] < 0.
    assert support_gate(torch.zeros(1)).item() == 0.


def test_landing_causal_both_feet_and_early_termination():
    history = torch.zeros(1, 2, 8)
    quality = torch.tensor([[[1., 0.], [1., 0.], [0., .9], [.45, .9], [.6, 0.], [0., 0.]]], requires_grad=True)
    for i in range(6):
        event = torch.full((1,2),float(i==0))
        cost, history = settle(history, event, quality[:,i], torch.tensor([False]))
        if i < 5:
            assert cost.item() == 0.
    torch.testing.assert_close(cost, torch.tensor([.5]))
    cost.sum().backward()
    assert quality.grad[0,3,0] < 0 and quality.grad[0,:2].abs().sum() == 0.
    assert not history[..., :5].any()
    x = torch.zeros_like(history)
    x[..., 2] = 1.
    cost, _ = settle(x, torch.zeros(1,2), torch.ones(1,2), torch.tensor([True]))
    assert cost.item() == 2.
