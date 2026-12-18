"""Substep load supervision, open mesh contact and impulse bookkeeping."""

from dataclasses import replace

import pytest
import torch

from rsl_rl.triview_rssm.unified_contact import Manifold, coupled_solver, foot_correction, front_faces
from rsl_rl.triview_rssm.mechanics import ContactSet
from rsl_rl.triview_rssm.model import ContactRSSM, RSSMConfig
from rsl_rl.world_model_teacher.compact_loss import terrain_impulse_losses


def manifold():
    eye = torch.eye(3)
    return Manifold(
        eye.expand(3, 4, 3, 3),
        eye[2].expand(3, 4, 3),
        torch.zeros(3, 4),
        torch.tensor([[True, False, False, False], [True, False, False, True], [False] * 4]),
        torch.full((3, 1), 0.5),
        eye[0].expand(3, 4, 3),
        torch.full((3, 4, 4), 0.1),
        torch.zeros(3, 4, 4),
    )


def test_shared_response_and_no_ghost_contact():
    c = manifold()
    dt = 0.005
    # A 2 kg point mass has one, two coincident, or no active contacts.
    solve = coupled_solver(c, torch.eye(3).expand(3, 3, 3) * dt / 2, dt)
    v = torch.tensor([[3.0, 0.0, -1.0]] * 3)
    u, g, j = solve(v, c.gap, 0)
    torch.testing.assert_close(u, v + j.sum(1) / 2)
    torch.testing.assert_close(u[:2], torch.tensor([[2.5, 0.0, 0.0]] * 2))
    assert j[2].eq(0.0).all()
    assert (j[..., 2] >= 0.0).all()
    assert (j[..., :2].norm(dim=-1) <= 0.5 * j[..., 2]).all()
    assert solve(-v, c.gap, 0)[2].eq(0.0).all()
    assert solve(v, c.gap + 0.01, 0)[2].eq(0.0).all()
    # An existing nominal wrench which stopped the normal motion needs no extra impulse.
    assert solve(v * 0.0, c.gap, 0)[2].eq(0.0).all()
    assert g[:2].abs().max() < 1.0e-6


def test_neural_response_gradient_and_wrench_sensor():
    c = manifold()
    c = c._replace(compliance=(c.compliance + 0.2).requires_grad_(), recovery=c.recovery.requires_grad_())
    v = torch.tensor([[1.0, 0.0, -1.0]] * 3)
    dt = 0.005
    solve = coupled_solver(c, torch.eye(3).expand(3, 3, 3) * dt / 2, dt)
    u, _, j = solve(v, c.gap - 0.001, 1)
    u[0, 2].backward()
    assert c.recovery.grad[0, 0, 1] > 0 and c.compliance.grad[0, 0, 1] < 0
    assert c.compliance.grad[:, :, 0].eq(0.0).all()
    correction = foot_correction(c, j.unsqueeze(2), torch.zeros(3, 2, 3), dt)
    force, moment, normal = correction.split(3, -1)
    torch.testing.assert_close(force[:, :, 0] * dt, j[:, :2])
    torch.testing.assert_close(moment[..., 1], -force[..., 2])
    assert normal[..., :2].eq(0.0).all()
    assert j[1, 3].abs().sum() > 0 and force[1, 1].eq(0.0).all()


def test_capsule_crossing_and_riser_independence():
    d = torch.tensor([[[-0.01, 0.0, -0.005, 0.0], [-0.012, 0.0, 0.005, 0.0]]])
    x = ContactSet(d, None, None, None, torch.ones_like(d, dtype=torch.bool))
    radius = torch.full((2, 3), 0.01)
    prior = front_faces(x, radius, crossing=True)
    assert prior.valid[0, 0, 0] and not prior.valid[0, 1, 0]
    solve = front_faces(x, radius)
    assert not solve.valid[..., 0].any()
    assert solve.valid[..., 1:].all()


def test_arrival_vs_impulse_and_mask():
    f = torch.zeros(2, 1, 2, 4, 3)
    f[..., 0, 2] = 100.0
    y = f.roll(1, 3)
    m = torch.tensor([[True], [False]])
    y[1] = float("nan")
    p = f.requires_grad_()
    impulse, arrival = terrain_impulse_losses(p, y, m, 0.02)
    assert impulse.eq(0.0).all()
    assert arrival[0] > 0.2 and arrival[1] == 0.0
    arrival.sum().backward()
    assert p.grad.isfinite().all() and p.grad[1].eq(0.0).all()
    penalty, _ = terrain_impulse_losses(p.detach(), torch.zeros_like(f), m, 0.02)
    assert penalty[0] > 0 and penalty[1] == 0.0
    with pytest.raises(ValueError):
        terrain_impulse_losses(p[..., :2, :], y, m, 0.02)


def test_checkpoint_contract_is_explicit():
    cfg = RSSMConfig(
        shank_support=True,
        split_wrench=True,
        foot_pair=True,
        direct_wrench=True,
        surface_normals=True,
        wrench_coef=1.0,
    )
    old = ContactRSSM(cfg, torch.nn.Identity())
    assert "unified_contact" not in old.get_extra_state()
    new = ContactRSSM(replace(cfg, unified_contact=True), torch.nn.Identity())
    assert new.get_extra_state()['unified_contact']
    with pytest.raises(ValueError):
        old.load_state_dict(new.state_dict())
    with pytest.raises(ValueError):
        new.load_state_dict(old.state_dict())
    with pytest.raises(ValueError):
        replace(cfg, shank_support=False, unified_contact=True)


def test_response_is_substep_specific_and_respects_opposite_shank_order():
    from rsl_rl.triview_rssm.unified_contact import response_parameters

    raw = torch.zeros(1, 2, 4, 8, requires_grad=True)
    beta, alpha = response_parameters(raw)
    assert beta.shape == alpha.shape == (1, 4, 4)
    assert (beta > 0).all() and (beta < 1).all() and (alpha > 0).all()
    (beta[0, 3, 1] + alpha[0, 0, 2]).backward()
    assert raw.grad[0, 0, 1, 6] > 0
    assert raw.grad[0, 0, 2, 2] < 0
    assert raw.grad.count_nonzero() == 2
