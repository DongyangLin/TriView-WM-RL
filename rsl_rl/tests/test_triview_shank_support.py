"""Independent checks for the unilateral shank / terrain response."""

from types import SimpleNamespace

import pytest
import torch

from rsl_rl.triview_rssm.shank_support import Support, shank_support, support_solver
from rsl_rl.triview_rssm.model import RSSMConfig
from rsl_rl.triview_rssm.mechanics import contact_adjoint


def toy():
    eye = torch.eye(3)
    jac = eye.expand(4, 2, 3, 3)
    gap = torch.tensor([[0.0, 1.0], [0.02, 1.0], [0.0, 0.0], [0.0, 1.0]])
    active = torch.tensor([[True, False], [True, False], [True, True], [False, False]])
    return Support(jac, eye[2].expand(4, 2, 3), gap, active, torch.full((4, 1), 0.5))


def test_flight_shared_support_friction_and_backward():
    c = toy()
    # A 2 kg point mass, including two coincident witnesses in lane 2.
    f = support_solver(c, torch.eye(3).repeat(4, 1, 1) * 0.0025, 0.005)
    v = torch.tensor([[3.0, 0.0, -1.0]] * 4, requires_grad=True)
    after, gap, j = f(v, c.gap)
    torch.testing.assert_close(after[[0, 2]], torch.tensor([[2.5, 0.0, 0.0]] * 2))
    torch.testing.assert_close(after[[1, 3]], v[[1, 3]])
    assert (j[..., 2] >= 0.0).all() and (j[..., :2].norm(dim=-1) <= 0.5 * j[..., 2]).all()
    torch.testing.assert_close(after, v + j.sum(1) / 2)
    assert f(-v, c.gap)[2].eq(0.0).all()
    (after.square().sum() + gap.sum()).backward()
    assert v.grad.isfinite().all()


def test_riser_cannot_become_support_and_jacobian_has_lever_arm():
    n = torch.eye(3)
    contacts = SimpleNamespace(
        normal=n[[0, 2, 2, 0]].expand(1, 2, 4, 3),
        point=n[0].expand(1, 2, 4, 3),
        gap=torch.tensor([[[-0.1, 1.0, 0.004, 1.0]] * 2]),
        valid=torch.tensor([[[True, False, True, False], [True, False, False, False]]]),
    )
    terrain = SimpleNamespace(
        mesh=SimpleNamespace(contacts=lambda *args: contacts), shank_samples=None, shank_radii=None
    )
    link = SimpleNamespace(position=torch.zeros(1, 2, 3))
    c = shank_support(terrain, link, torch.eye(6).expand(1, 2, 6, 6), torch.ones(1))
    assert c.active.tolist() == [[True, False]]
    assert c.gap[0, 0].item() == pytest.approx(0.004)
    torch.testing.assert_close(c.jacobian[0, 0, 2], torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0, 0.0]))


def test_adjoint_preserves_flight_and_sliding():
    c = toy()
    zero = torch.zeros(4, 2, 1, 3)
    contacts = SimpleNamespace(
        point=zero, valid=torch.zeros(4, 2, 1, dtype=torch.bool), gap=zero[..., 0], normal=zero, velocity=zero
    )
    frame = SimpleNamespace(contacts=contacts, frames=SimpleNamespace(position=zero.squeeze(2)))
    m = torch.eye(3).repeat(4, 1, 1)
    a = contact_adjoint(m, torch.zeros(4, 2, 6, 3), frame, torch.zeros(4), 2.0, c)
    assert a[[1, 3]].eq(0.0).all()
    assert a[:, :2].eq(0.0).all()
    torch.testing.assert_close(a[[0, 2], 2, 2], torch.tensor([-2 / 3, -4 / 5]))


def test_shank_needs_capsules():
    with pytest.raises(ValueError, match='split-wrench'):
        RSSMConfig(shank_support=True)


def test_no_silent_change_to_checkpoint_dynamics():
    from dataclasses import replace
    from rsl_rl.triview_rssm.model import ContactRSSM

    cfg = RSSMConfig(split_wrench=True, direct_wrench=True, surface_normals=True, foot_pair=True, wrench_coef=1.0)
    old = ContactRSSM(cfg, torch.nn.Identity())
    new = ContactRSSM(replace(cfg, shank_support=True), torch.nn.Identity())
    assert 'shank_support' not in old.get_extra_state()
    assert new.get_extra_state()['shank_support']
    assert sum(p.numel() for p in old.parameters()) == sum(p.numel() for p in new.parameters())
    new.load_state_dict(new.state_dict())
    with pytest.raises(ValueError, match="contract"):
        new.load_state_dict(old.state_dict())
    with pytest.raises(ValueError, match="contract"):
        old.load_state_dict(new.state_dict())


def test_descent_is_not_a_height_prediction_error():
    from scripts.perceptive_sonic.summarize_triview_physics import local_errors

    state = dict(raw=torch.tensor([[0.0, 0.0, 0.75], [1.0, 0.0, 0.55]]), floor=torch.tensor([[0.0], [-0.2]]))
    assert all(x.eq(0.0).all() for x in local_errors(state, state))
    other = dict(raw=torch.tensor([[0.0, 0.0, 0.75], [1.1, 0.0, 0.45]]), floor=torch.tensor([[0.0], [-0.3]]))
    world, ground, relative = local_errors(other, state)
    torch.testing.assert_close(world, ground)
    torch.testing.assert_close(relative, torch.zeros_like(relative))
