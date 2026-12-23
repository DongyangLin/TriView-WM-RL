import torch

from triview.training.contact_impulse import ContactGeometry, ContactPatch, solve_contact_impulse
from triview.training.kinematics import CONTACT_FOOT_LINKS, DifferentiableKinematics
from triview.training.rotations import so3_exp
from triview.training.state import PhysicalState


def _state():
    position = torch.tensor([[0.3, -0.2, 0.9]], dtype=torch.float64)
    rotation = so3_exp(position.new_tensor([[0.2, 0.1, 0.6]]))
    linear = torch.zeros_like(position)
    joint = position.new_zeros((1, 29))
    return PhysicalState(position, rotation, linear, linear, joint, joint)


def test_contact_site_jacobian_uses_ancestors_in_explicit_joint_order(tmp_path):
    left, right = CONTACT_FOOT_LINKS
    # Include a rotated fixed link and two left hinges. Keep the supplied
    # canonical order different from the URDF's link and joint traversal order.
    data = [
        ("left_upstream", "pelvis", "left_upstream_link", "0.05 0.08 -0.1", "0 0 1"),
        ("left_ankle", "left_bracket", left, "0.03 0.04 -0.32", "0 1 0"),
        ("right_ankle", "pelvis", right, "0.02 -0.12 -0.3", "1 0 0"),
        *((f"joint{i}", "pelvis", f"body{i}", "0 0 0", "0 0 1") for i in range(26)),
    ]
    links = ["pelvis", "left_bracket", *(child for _, _, child, _, _ in data)]
    joints = [
        f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{offset}"/><axis xyz="{axis}"/></joint>'
        for name, parent, child, offset, axis in data
    ]
    joints.append('<joint name="fixed" type="fixed"><parent link="left_upstream_link"/>'
                  '<child link="left_bracket"/><origin xyz="0.03 0.07 -0.11" rpy=".1 .2 .3"/></joint>')
    asset = tmp_path / "g1.urdf"
    asset.write_text('<robot name="g1">' + ''.join(f'<link name="{name}"/>' for name in links)
                     + ''.join(joints) + '</robot>')
    names = tuple(name for name, *_ in reversed(data))
    kinematics = DifferentiableKinematics(str(asset), names, CONTACT_FOOT_LINKS).double()
    state = _state()
    joint_position = torch.linspace(-0.3, 0.4, 29, dtype=torch.float64).unsqueeze(0)
    state = state._replace(joint_position=joint_position)
    frames = kinematics.contact_frames(state)
    bodies = kinematics(state, joint_position.new_zeros((1, 2, 3)))
    pose = kinematics.body_pose(state._replace(joint_velocity=torch.full_like(joint_position, torch.nan)))
    assert torch.equal(pose.position, bodies.position)
    assert torch.equal(pose.rotation, bodies.rotation)
    offset = joint_position.new_tensor([0.04, 0.0, -0.037])
    torch.testing.assert_close(frames.position, bodies.position + (bodies.rotation @ offset))
    torch.testing.assert_close(frames.rotation, bodies.rotation)
    assert kinematics.contact_joint_mask[0].nonzero().flatten().tolist() == [27, 28]
    assert kinematics.contact_joint_mask[1].nonzero().flatten().tolist() == [26]

    def sites(joint):
        return kinematics.contact_frames(state._replace(joint_position=joint)).position

    velocity = torch.linspace(0.8, -0.3, 29, dtype=torch.float64).unsqueeze(0)
    _, actual = torch.func.jvp(sites, (joint_position,), (velocity,))
    lever = frames.position.unsqueeze(-2) - frames.hinge_origin.unsqueeze(-3)
    linear_columns = torch.cross(frames.hinge_axis.unsqueeze(-3).expand_as(lever), lever, dim=-1)
    expected = (linear_columns * (kinematics.contact_joint_mask * velocity.unsqueeze(-2)).unsqueeze(-1)).sum(-2)
    torch.testing.assert_close(actual, expected)


def test_contact_wrench_drives_only_masked_generalized_coordinates():
    state = _state()
    constant = state.position.new_tensor
    state = state._replace(position=constant([[0.0, 0.0, 0.0]]), rotation=torch.eye(3, dtype=torch.float64)[None])
    point = constant([[[0.0, 0.2, 0.0], [0.0, -0.2, 0.0]]])
    gap = constant([[0.04, 0.5]]).requires_grad_()
    parameters = constant([[[0.0, 1.0, 10.0, 0.0, 0.5, -0.3, 0.2], [0.0] * 7]]).requires_grad_()
    transforms = state.rotation.unsqueeze(-3).expand(1, 2, 3, 3)
    axis = constant([1., 0., 0.]).expand(1, 29, 3)
    origin = torch.zeros_like(axis)
    geometry = ContactGeometry(gap, constant([0., 0., 1.]).expand_as(point), point, transforms, axis, origin)
    mask = constant([[1.] + [0.] * 28, [0.] * 29])
    # Read the generalized force directly in the first 35 outputs, with zero
    # response in the rest of the state increment.
    response = torch.eye(70, 35, dtype=torch.float64)[None].requires_grad_()
    result = solve_contact_impulse(state, geometry, constant([[0.] * 70]), parameters, response, mask)
    normal_force = torch.nn.functional.softplus(constant(1.0)) * 25
    torch.testing.assert_close(result.load_probability[0, 0], constant(0.25))
    torch.testing.assert_close(result.contact_logits.sigmoid()[0, 0], constant(0.25))
    torch.testing.assert_close(result.force[0, 0], normal_force * constant([1., 0., 1.]))
    assert result.force[0, 1].norm() < 1e-16
    projected_moment = normal_force * (0.2 + 0.04 * torch.tanh(constant(0.5)))
    torch.testing.assert_close(result.normalized_increment[0, 3], projected_moment / 100)
    torch.testing.assert_close(result.normalized_increment[0, 6], projected_moment / 50)
    assert torch.count_nonzero(result.normalized_increment[0, 7:]) == 0
    gradients = torch.autograd.grad(result.normalized_increment.square().sum(), (gap, parameters, response))
    assert all(torch.isfinite(gradient).all() and gradient.abs().sum() > 0 for gradient in gradients)
    assert gradients[0][0, 0] < 0


def test_support_and_side_share_the_wrench_but_keep_last_normal_and_support():
    state = _state()
    const = state.position.new_tensor
    state = state._replace(position=torch.zeros_like(state.position), rotation=torch.eye(3, dtype=torch.float64)[None])
    points = const([[[0., .2, 0.], [0., -.2, 0.]]])
    wall_points = points.unsqueeze(-2) + const([.1, 0., .03])
    gap = const([[[.005, .005, .005, .005], [.05, .05, .05, .05]]]).requires_grad_()
    wall_gap = const([[[.03, .03, .03, .003], [.003, .05, .05, .003]]]).requires_grad_()
    site = points.unsqueeze(-2).expand(1, 2, 4, 3)
    support_normal = const([0., 0., 1.]).expand_as(site)
    side_normal = const([-1., 0., 0.]).expand_as(site)
    support = ContactPatch(gap, support_normal, site, torch.tensor([[[True] * 4, [False] * 4]]))
    side = ContactPatch(wall_gap, side_normal, wall_points.expand_as(site), torch.tensor([[[False] * 3 + [True], [True] * 4]]))
    hinge = const([0., 1., 0.]).expand(1, 29, 3)
    geom = ContactGeometry(gap[..., 0], support_normal[..., 0, :], points,
                           state.rotation.unsqueeze(-3).expand(1, 2, 3, 3), hinge, torch.zeros_like(hinge),
                           support=support, side=side)
    # Left foot slides on the floor and hits a riser at the last substep. Right foot only strikes the riser.
    support_params = const([[[1., 0., 1.0, 0., 0., 0., 0.], [0.] * 7]])
    side_params = const([[[1., 1., 0., .3], [1., 0., 0., .3]]]).requires_grad_()
    response = torch.eye(70, 35, dtype=torch.float64)[None]
    mask = const([[1.] + [0.] * 28, [0.] * 29])
    free = const([[0.] * 70])
    result = solve_contact_impulse(state, geom, free, support_params, response, mask, side_params)
    flat = solve_contact_impulse(state, geom, free, support_params, response, mask)
    assert flat.force[0, 0, 0] > 0. and flat.normal_force[0, 0, 0] == 0.
    assert result.normal_force[0, 0, 0] < 0. and result.normal_force[0, 0, 2] > 0.
    assert result.normal_force[0, 1, 0] < 0. and result.normal_force[0, 1, 2] == 0.
    assert result.force[0, 1, 2] > 0.  # Vertical friction on the wall is tangential.
    assert result.load_probability[0, 1] == 0. and result.any_contact_logits[0, 1].sigmoid() > 0.
    torch.testing.assert_close(result.force[0, 0, 0] - flat.force[0, 0, 0], result.normal_force[0, 0, 0] / 4.)
    assert result.normalized_increment[0, 6] != flat.normalized_increment[0, 6]
    low_mu = solve_contact_impulse(state, geom, free, support_params, response, mask, side_params,
                                  friction_coefficient=const([.3]))
    torch.testing.assert_close(low_mu.normal_force, result.normal_force)
    torch.testing.assert_close(low_mu.force[0, 1, 2], .3 * result.force[0, 1, 2])

    # The actual straight-through reward uses the same normal force, including terrain overrides.
    from types import SimpleNamespace
    from triview.sim.rewards.grounded_physics import PhysicsRewardModel as rewards_cls
    terms = dict(undesired_contacts={"threshold": 20.}, feet_acc={"cost_atten_alpha": .75},
                 foot_stumble={"ratio": 3., "min_xy_force": 1., "terrain_ratio_overrides": {"pyramid_stairs": .5}},
                 foot_slip={"force_threshold": 15., "sigma_s": .25, "max_penalty": 1.})
    manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(params=terms[name], weight=-15.))
    reward = rewards_cls(manager, .02, ("pyramid_stairs",))
    bodies = SimpleNamespace(linear_velocity=torch.zeros_like(points))
    zero = const([[0.]])
    terrain = const([[0., 1.]])
    stumble = reward(bodies, (0, 1), result.normal_force, zero, zero, terrain, smooth=True)[0, 2]
    flat_stumble = reward(bodies, (0, 1), flat.normal_force, zero, zero, terrain, smooth=True)[0, 2]
    torch.testing.assert_close(stumble, const(-.6))
    assert flat_stumble == 0.
    gap_grad, side_grad = torch.autograd.grad(stumble, (wall_gap, side_params))
    assert gap_grad[0, 0, -1] > 0. and side_grad.abs().sum() > 0.
    assert gap_grad[..., :-1].eq(0.).all()
