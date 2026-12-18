"""Rasterized scene geometry at Teacher F sensor and contact footprints."""

from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch


base = Path(__file__).resolve().parents[2] / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic"
package = ModuleType("teacher_grounding_test")
package.__path__ = [str(base)]
sys.modules[package.__name__] = package
grounding = import_module(f"{package.__name__}.grounded_teacher_rewards")


def test_heightfield_bilinear_and_nearest_geometry_gradients():
    grid = grounding.TerrainHeightfield(torch.tensor([[0., 2.], [1., 3.]]), (-2., 4.), 1.)
    xy = torch.tensor([[-1.75, 4.25], [-1.25, 4.75], [-3., 4.25]], requires_grad=True)
    smooth = grid.query(xy)
    nearest = grid.query(xy, nearest=True)

    torch.testing.assert_close(smooth, torch.tensor([.75, 2.25, float("inf")]))
    torch.testing.assert_close(nearest, torch.tensor([0., 3., float("inf")]))
    expected = torch.tensor([[1., 2.], [1., 2.], [0., 0.]])
    for value in (smooth, nearest):
        gradient = torch.autograd.grad(torch.where(torch.isfinite(value), value, 0.).sum(), xy)[0]
        torch.testing.assert_close(gradient, expected)


def test_heightfield_handles_raster_misses_and_actual_mesh_bounds():
    grid = grounding.TerrainHeightfield(
        torch.tensor([[0., 2.], [1., float("inf")]]), (-2., 4.), 1.,
        bounds=((-1.9, 4.), (-1., 5.)),
    )
    xy = torch.tensor([[-1.75, 4.25], [-1.1, 4.9], [-1.95, 4.5]], requires_grad=True)
    heights = grid.query(xy)

    torch.testing.assert_close(heights, torch.tensor([.5625, float("inf"), float("inf")]))
    torch.where(torch.isfinite(heights), heights, 0.).sum().backward()
    assert torch.isfinite(xy.grad).all()
    torch.testing.assert_close(xy.grad[1:], torch.zeros_like(xy.grad[1:]))


def test_warp_rasterizes_a_sloped_mesh_in_world_space():
    import warp as wp

    corners = [[-1., 2., 4.], [1., 2., 6.], [1., 4., 10.], [-1., 4., 8.]]
    points = wp.array(corners, dtype=wp.vec3, device="cpu")
    indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device="cpu")
    field = grounding.TerrainHeightfield.from_warp_mesh(wp.Mesh(points, indices))

    assert field.resolution == .04
    assert field.bounds == ((-1., 2.), (1., 4.))
    xy = torch.tensor([[-.7, 2.5], [.2, 3.2], [-1.01, 3.]], requires_grad=True)
    heights = field.query(xy)
    torch.testing.assert_close(heights, torch.tensor([5.3, 7.6, float("inf")]), atol=2.e-6, rtol=0.)
    heights[:2].sum().backward()
    torch.testing.assert_close(xy.grad, torch.tensor([[1., 2.], [1., 2.], [0., 0.]]), atol=4.e-5, rtol=0.)


def test_scanner_grid_rotates_with_imagined_heading():
    terrain = grounding.GroundedTeacherTerrain.__new__(grounding.GroundedTeacherTerrain)
    terrain.heightfield = grounding.TerrainHeightfield(
        torch.arange(5.)[:, None].expand(5, 5), (0., 0.), 1.,
    )
    position = torch.tensor([[1., 2., 3.]])
    rotation = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    rays = torch.tensor([[.25, .1, 20.], [.25, -.1, 20.]])
    heights = terrain._scan(position, rotation, (rays, 50.))

    torch.testing.assert_close(heights, torch.tensor([[.9, 1.1]]))


def test_vertical_forward_has_finite_heading_gradients():
    vertical = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]], requires_grad=True)
    yaw = grounding._yaw(vertical)
    torch.testing.assert_close(yaw, torch.tensor(0.))
    yaw.backward()
    assert torch.isfinite(vertical.grad).all()


def test_tgi_contact_footprint_uses_sole_sites_and_heading():
    terrain = grounding.GroundedTeacherTerrain.__new__(grounding.GroundedTeacherTerrain)
    terrain.heightfield = grounding.TerrainHeightfield(
        torch.arange(-1., 2.)[:, None].expand(3, 3), (-1., -1.), 1.,
    )
    x, y = torch.meshgrid(torch.linspace(-.1, .1, 5), torch.linspace(-.04, .04, 3), indexing="ij")
    terrain.contact_grid = torch.stack((x.flatten(), y.flatten()), -1)
    positions = torch.tensor([[[.1, 0., .3], [.2, 0., .4]]], requires_grad=True)
    rotations = torch.eye(3).repeat(1, 2, 1, 1)
    rotations[0, 0] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

    geometry = terrain.contact_geometry(positions, rotations)

    torch.testing.assert_close(geometry["phi"], torch.tensor([[.16, .1]]))
    torch.testing.assert_close(geometry["n"], torch.tensor([[[0., 0., 1.], [0., 0., 1.]]]))
    torch.testing.assert_close(geometry["x"], positions)
    torch.testing.assert_close(geometry["foot_R"], rotations)
    geometry["phi"].sum().backward()
    torch.testing.assert_close(positions.grad, torch.tensor([[[-1., 0., 1.], [-1., 0., 1.]]]))


def test_teacher_contact_force_view_uses_native_normal_force():
    views = import_module(f"{package.__name__}.world_model_native_views")
    normal = torch.tensor([[[0., 0., 10.]]])
    total = torch.tensor([[[3., 0., 10.]]])
    native = SimpleNamespace(net_normal_forces_w=normal, net_normal_forces_w_history=normal[:, None],
                             net_forces_w=total, net_forces_w_history=total[:, None])
    view = views.TeacherSensorDataView(native)

    torch.testing.assert_close(view.net_forces_w, normal)
    torch.testing.assert_close(view.net_forces_w_history, normal[:, None])


def test_tgi_soft_support_increases_toward_the_gap_and_has_xy_gradient():
    grid = torch.zeros(21, 21)
    grid[10:] = -.4
    terrain = grounding.GroundedTeacherTerrain.__new__(grounding.GroundedTeacherTerrain)
    terrain.heightfield = grounding.TerrainHeightfield(grid, (-.4, -.4), .04)
    terrain.support_field = terrain.heightfield.support_field()
    x, y = torch.meshgrid(torch.linspace(-.1, .1, 5), torch.linspace(-.04, .04, 3), indexing='ij')
    terrain.contact_grid = torch.stack((x.flatten(), y.flatten()), dim=-1)
    position = torch.tensor([[[-.19, 0., 0.], [-.05, 0., 0.]]], requires_grad=True)
    rotation = torch.eye(3).expand(1, 2, 3, 3)

    unsupported, deficit = terrain.unsupported_sole(position, rotation)

    assert unsupported[0, 1] > unsupported[0, 0]
    assert deficit[0, 1] > deficit[0, 0]
    (unsupported + deficit).sum().backward()
    assert torch.isfinite(position.grad).all()
    assert position.grad[0, 1, 0] > 0


def test_tgi_actor_bootstraps_at_first_unsupported_touchdown():
    from rsl_rl.world_model_teacher.compact_trainer import event_actor_return, touchdown_cut

    contacts = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]]], requires_grad=True)
    real_contact = torch.tensor([[0., 0.], [1., 0.]])
    cut = touchdown_cut(contacts, real_contact, torch.ones_like(contacts))
    assert torch.equal(cut, torch.tensor([[True, False], [False, False]]))
    assert not cut.requires_grad

    rewards = torch.tensor([[2., 2.], [4., 4.]], requires_grad=True)
    next_values = torch.tensor([[10., 10.], [20., 20.]], requires_grad=True)
    result = event_actor_return(rewards, torch.zeros_like(rewards), next_values, cut, .5)
    torch.testing.assert_close(result, torch.tensor([7., 9.]))
    result.sum().backward()
    torch.testing.assert_close(rewards.grad, torch.tensor([[1., 1.], [0., .5]]))
    torch.testing.assert_close(next_values.grad, torch.tensor([[.5, 0.], [0., .25]]))


def test_side_faces_query_stairs_and_ground_separately_with_horizontal_gradient():
    import warp as wp

    side_faces = import_module(f"{package.__name__}.terrain_side_faces")
    # Horizontal floor plus a step with a vertical, outward-facing -X normal.
    corners = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.],
               [0., -1., 0.], [0., 1., 0.], [0., 1., .12], [0., -1., .12]]
    vertices = wp.array(corners, dtype=wp.vec3, device="cpu")
    indices = wp.array([0, 1, 2, 0, 2, 3, 4, 7, 6, 4, 6, 5], dtype=wp.int32, device="cpu")
    wall = side_faces.TerrainSideFaces.from_warp_mesh(wp.Mesh(vertices, indices))
    positions = torch.tensor([[[[-.015, .1, .05]], [[-.02, .1, .01]], [[-.015, .1, .16]], [[-.25, .1, .01]]]],
                             requires_grad=True)
    gap, normal, point, valid = wall.query(positions, torch.tensor([.01]))
    torch.testing.assert_close(gap[0, :2], torch.tensor([.005, .01]), atol=1e-6, rtol=0.)
    torch.testing.assert_close(normal[0, :2], torch.tensor([[-1., 0., 0.], [-1., 0., 0.]]))
    torch.testing.assert_close(point[0, :2, 0], torch.zeros(2))
    assert gap[0, 2] > gap[0, 0] and not valid[0, 3]
    gap.sum().backward()
    torch.testing.assert_close(positions.grad[0, 0, 0], torch.tensor([-1., 0., 0.]), atol=1e-5, rtol=0.)
    assert positions.grad[0, 2, 0, 2] > 0.
    assert positions.grad[0, 3].eq(0.).all()

    # A capsule above the tread and behind the wall is clear of the riser.
    above = torch.tensor([[[[.020, .1, .125]]]], requires_grad=True)
    above_gap, _, _, _ = wall.query(above, torch.tensor([.01]))
    torch.testing.assert_close(above_gap, torch.tensor([[.020**2 + .005**2]]).sqrt() - .01)
    above_gap.sum().backward()
    assert torch.isfinite(above.grad).all() and above.grad[0, 0, 0, 2] > 0.

    floor = side_faces.TerrainSideFaces.from_warp_mesh(wp.Mesh(
        vertices, wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device="cpu"),
    ))
    flat_gap, flat_normal, _, flat_valid = floor.query(positions, torch.tensor([.01]))
    assert not flat_valid.any()
    assert flat_normal.eq(0.).all() and flat_gap.isfinite().all()


def test_swept_contact_keeps_a_support_and_capsule_side_candidate(tmp_path):
    import warp as wp

    from rsl_rl.world_model_teacher.kinematics import ContactFrames

    feet = ("left_ankle_roll_link", "right_ankle_roll_link")
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot>" + "".join(
        f'<link name="{name}"><collision><origin xyz=".04 0 -.027" rpy="0 1.57079632679 0"/>'
        '<geometry><cylinder radius=".01" length=".186"/></geometry></collision></link>' for name in feet
    ) + "</robot>")
    samples, radii = grounding._foot_capsule_samples(urdf, "cpu")
    torch.testing.assert_close(samples.abs().amax(1)[:, 0], torch.tensor([.093, .093]))

    corners = [[0., -1., 0.], [0., -1., .12], [0., 1., .12], [0., 1., 0.],
               [-1., -1., 0.], [-1., 1., 0.], [1., -1., .12], [1., 1., .12]]
    vertices = wp.array(corners, dtype=wp.vec3, device="cpu")
    faces = [0, 1, 2, 0, 2, 3, 4, 0, 3, 4, 3, 5, 1, 6, 7, 1, 7, 2]
    indices = wp.array(faces, dtype=wp.int32, device="cpu")
    mesh = wp.Mesh(vertices, indices)
    terrain = grounding.GroundedTeacherTerrain.__new__(grounding.GroundedTeacherTerrain)
    terrain.support_faces = grounding.TerrainSupportFaces(mesh)
    terrain.side_faces = grounding.TerrainSideFaces.from_warp_mesh(mesh)
    terrain.side_samples, terrain.side_radii = samples, radii
    terrain.substep_times = torch.tensor([.005, .010, .015, .020])
    x, y = torch.meshgrid(torch.linspace(-.1, .1, 5), torch.linspace(-.04, .04, 3), indexing="ij")
    terrain.contact_grid = torch.stack((x.flatten(), y.flatten()), -1)
    position = torch.tensor([[[-.125, .3, .002], [-.50, -.30, .08]]], requires_grad=True)
    velocity = torch.tensor([[[1., 0., 0.], [0., 0., 0.]]])
    rotation = torch.eye(3).expand(1, 2, 3, 3)
    hinges = torch.zeros(1, 29, 3)
    frames = ContactFrames(position, rotation, hinges, hinges, velocity, torch.zeros_like(velocity))
    support, side, features = terrain.swept_contact_patches(frames)
    torch.testing.assert_close(support.gap[0, 0], torch.full((4,), .002))
    torch.testing.assert_close(side.gap[0, 0], torch.tensor([.017, .012, .007, .002]), rtol=0., atol=2e-6)
    assert features.shape == (1, 8) and not side.valid[0, 1].any()
    side.gap[0, 0, -1].backward()
    torch.testing.assert_close(position.grad[0, 0], torch.tensor([-1., 0., 0.]))


def test_inclined_step_produces_a_horizontal_normal_and_stumble_gradient():
    import warp as wp

    from rsl_rl.world_model_teacher.contact_impulse import ContactGeometry, solve_contact_impulse
    from rsl_rl.world_model_teacher.kinematics import ContactFrames
    from rsl_rl.world_model_teacher.state import PhysicalState

    # A 0.6 rise/run stair riser and a separate flat patch. Neither is a steep wall.
    corners = [[-.2, -.25, 0.], [.2, -.25, .24], [.2, .25, .24], [-.2, .25, 0.],
               [.4, -.25, 0.], [.8, -.25, 0.], [.8, .25, 0.], [.4, .25, 0.]]
    vertices = wp.array(corners, dtype=wp.vec3, device="cpu")
    faces = wp.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], dtype=wp.int32, device="cpu")
    mesh = wp.Mesh(vertices, faces)
    terrain = grounding.GroundedTeacherTerrain.__new__(grounding.GroundedTeacherTerrain)
    terrain.support_faces = grounding.TerrainSupportFaces(mesh)
    terrain.side_faces = grounding.TerrainSideFaces.from_warp_mesh(mesh)
    terrain.side_samples = torch.zeros(2, 1, 3)
    terrain.side_radii = torch.full((2, 1), .010)
    terrain.substep_times = torch.tensor([.005, .010, .015, .020])
    x, y = torch.meshgrid(torch.linspace(-.1, .1, 5), torch.linspace(-.04, .04, 3), indexing="ij")
    terrain.contact_grid = torch.stack((x.flatten(), y.flatten()), -1)

    position = torch.tensor([[[-.1, 0., .125], [.6, 0., .005]]], requires_grad=True)
    rotation = torch.eye(3).expand(1, 2, 3, 3)
    hinges = torch.zeros(1, 29, 3)
    frames = ContactFrames(position, rotation, hinges, hinges, torch.zeros_like(position), torch.zeros_like(position))
    support, side, _ = terrain.swept_contact_patches(frames)
    expected = torch.nn.functional.normalize(torch.tensor([-.6, 0., 1.]), dim=0)
    torch.testing.assert_close(support.normal[0, 0, -1], expected)
    torch.testing.assert_close(support.normal[0, 1, -1], torch.tensor([0., 0., 1.]))
    assert support.valid.all() and not side.valid.any()
    grad = torch.autograd.grad(support.gap[0, 0, -1], position, retain_graph=True)[0]
    torch.testing.assert_close(grad[0, 0], expected)

    zero = torch.zeros(1, 3)
    joint = torch.zeros(1, 29)
    state = PhysicalState(zero, torch.eye(3)[None], zero, zero, joint, joint)
    geometry = ContactGeometry(support.gap[..., 0], support.normal[..., 0, :], position,
                               rotation, hinges, hinges, support=support, side=side)
    prediction = solve_contact_impulse(state, geometry, torch.zeros(1, 70), torch.zeros(1, 2, 7),
                                       torch.zeros(1, 70, 35), torch.ones(2, 29), torch.zeros(1, 2, 4))
    from teacher_grounding_test.mdp.reward_math import feet_stumble_loss

    forces = prediction.normal_force
    torch.testing.assert_close(forces[0, 0, :2].norm() / forces[0, 0, 2], torch.tensor(.6))
    assert feet_stumble_loss(forces, ratio=.5).item() == 1.
    assert feet_stumble_loss(forces, ratio=3.).item() == 0.
    action_direction = torch.autograd.grad(forces[0, 0, :2].norm(), position)[0]
    assert torch.isfinite(action_direction).all() and action_direction[0, 0, 0] > 0.


def test_valid_returns_distinguish_fall_timeout_and_invalid_destination():
    from rsl_rl.world_model_teacher.compact_trainer import valid_prefix_returns

    rewards = torch.tensor([[1., 1., 1.], [2., 2., 2.], [100., 100., 100.]], requires_grad=True)
    valid = torch.tensor([[True, True, True], [True, True, False], [False, False, False]])
    terminals = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    timeout = torch.tensor([[False, False, False], [False, True, False], [False, False, False]])
    values = torch.tensor([[0., 0., 0.], [4., 4., 4.], [8., 8., 8.], [16., 16., 16.]])
    result = valid_prefix_returns(rewards, terminals, values, valid, timeout, .5, 1.)
    torch.testing.assert_close(result[0], torch.tensor([2., 4., 3.]))
    result[0].sum().backward()
    torch.testing.assert_close(rewards.grad, torch.tensor([[1., 1., 1.], [.5, .5, 0.], [0., 0., 0.]]))


def test_newton_terrain_contact_filter_preserves_front_faces_and_step_creases():
    import warp as wp

    contact_filter = import_module(f"{package.__name__}.world_model_contact_filter")

    def array(values, dtype=wp.int32):
        return wp.array(values, dtype=dtype, device="cpu")

    # The floor faces +Z and the riser faces -X. They share the line x=z=0.
    vertices = array(
        [(-1., -1., 0.), (0., -1., 0.), (0., 1., 0.), (-1., 1., 0.),
         (0., -1., .12), (0., 1., .12)], wp.vec3,
    )
    mesh = wp.Mesh(vertices, array([0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2]))
    terrain_path = "/World/ground/terrain/mesh"
    model = SimpleNamespace(
        body_label=["/World/robot/left_ankle_roll_link", "/World/robot/shin"],
        shape_body=array([-1, 0, 1, -1]),
        shape_label=[terrain_path, "/World/robot/foot_capsule", "/World/robot/shin_capsule", "/World/other/mesh"],
    )
    filter_ = contact_filter.TerrainContactFilter(model, mesh, terrain_path)
    cases = [
        ("floor support", 0, 1, (-.4, .2, 0.), (0., 0., 1.), True),
        ("reversed floor", 0, 1, (-.4, .2, 0.), (0., 0., -1.), False),
        ("near horizontal on flat support", 0, 1, (-.4, .2, 0.), (-.995, 0., .1), False),
        ("riser front", 0, 1, (0., .2, .065), (-1., 0., 0.), True),
        # The closest triangle is the floor, but the reported normal agrees with the nearby riser.
        ("riser near crease", 0, 1, (-.005, .2, .001), (-.976, 0., -.218), True),
        ("near horizontal at riser crease", 0, 1, (-.005, .2, .001), (-.995, 0., .1), True),
        ("reversed floor near crease", 0, 1, (-.005, .2, .001), (0., 0., -1.), False),
        ("terrain and nonfoot", 0, 2, (-.4, .2, 0.), (0., 0., -1.), True),
        ("unrelated static and foot", 3, 1, (-.4, .2, 0.), (0., 0., -1.), True),
    ]
    # The synthetic robot-side point is in its own body frame. Only the static point is usable.
    local = (4., 3., 2.)
    contacts = []
    for name, ground, robot, witness, normal, retain in cases:
        contacts.append((name, ground, robot, witness, local, normal, retain))
        contacts.append((name, robot, ground, local, witness, tuple(-x for x in normal), retain))
    _, shape0, shape1, point0, point1, normals, _ = zip(*contacts, strict=True)
    batch = SimpleNamespace(
        rigid_contact_max=len(contacts),
        rigid_contact_count=array([len(contacts)]),
        rigid_contact_shape0=array(shape0),
        rigid_contact_shape1=array(shape1),
        rigid_contact_point0=array(point0, wp.vec3),
        rigid_contact_point1=array(point1, wp.vec3),
        rigid_contact_normal=array(normals, wp.vec3),
    )

    filter_.apply(batch)

    pairs = zip(batch.rigid_contact_shape0.numpy(), batch.rigid_contact_shape1.numpy(), strict=True)
    for (name, a, b, _, _, _, retain), pair in zip(contacts, pairs, strict=True):
        assert pair == ((a, b) if retain else (-1, -1)), (name, a, b)
    assert batch.rigid_contact_count.numpy().tolist() == [len(contacts)]
