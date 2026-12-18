"""Regression tests for Teacher F's moving reference and residual constraints."""
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import torch

from rsl_rl.world_model_teacher.compact_trainer import teacher_actor_costs
from rsl_rl.world_model_teacher.hybrid_reward import aligned_body_rotations
from rsl_rl.world_model_teacher.rotations import quat_to_mat, so3_exp, mat_to_quat
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
    G1_29DOF_JOINT_ORDER, resolve_upper_waist_active_indices,
)


def test_command_and_imagination_track_each_frame(monkeypatch):
    base = Path(__file__).resolve().parents[2] / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic"
    package = ModuleType("wm_v18_reference")
    package.__path__ = [str(base)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    ref = importlib.import_module(".world_model_native_reference", package.__name__)
    ops = importlib.import_module(".teacher_legacy_math", package.__name__)
    torch.manual_seed(11)
    motions = mat_to_quat(so3_exp(torch.randn(5, 2, 14, 3, dtype=torch.double)*.5))
    robot = so3_exp(torch.randn(2, 3, dtype=torch.double)*.4).requires_grad_()

    class Command(ref.TeacherFReferenceState):
        def raw_absolute_frame(self):
            return self.time_steps

        @property
        def body_quat_w(self):
            return motions[self.time_steps, torch.arange(2)]

        @property
        def robot_anchor_quat_w(self):
            return mat_to_quat(robot)

    cmd = Command.__new__(Command)
    cmd._ops = SimpleNamespace(quat_mul=ops.quat_mul, quat_inv=ops.quat_inv,
        get_heading_q=lambda q: torch.nn.functional.normalize(q * q.new_tensor([1., 0., 0., 1.]), dim=-1))
    cmd.motion_num_steps = torch.tensor([2, 5])
    cmd.time_steps = cmd.motion_start_time_steps = torch.zeros(2, dtype=torch.long)
    cmd.body_quat_relative_w = torch.zeros_like(motions[0])
    for t in range(1, 4):
        with torch.no_grad():
            cmd.advance_reference()
        target = aligned_body_rotations(robot, quat_to_mat(cmd.body_quat_w))
        torch.testing.assert_close(target, quat_to_mat(cmd.body_quat_relative_w))
        assert cmd.motion_completed.tolist() == [t >= 2, False]
        if t > 1:
            assert not torch.allclose(target[1], previous[1])
        previous = target
    grad, = torch.autograd.grad(target[..., 0, 0].sum(), robot)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_auxiliary_cost_excludes_legs_dead_lanes_and_post_cut_steps():
    ids = torch.tensor(resolve_upper_waist_active_indices(G1_29DOF_JOINT_ORDER))
    assert len(ids) == 17
    residual = torch.ones(3, 2, 29, requires_grad=True)
    valid = torch.tensor([[True, True], [True, True], [True, False]])
    bootstrap = torch.tensor([[True, False], [False, False], [False, False]])
    from rsl_rl.modules.perceptive_sonic_teacher.losses import (
        flat_identity_loss, upper_waist_residual_magnitude_loss,
    )
    heights = torch.zeros(3, 2, 1, 16, 16, requires_grad=True)
    with torch.no_grad():
        heights[0, 1, ..., :8] = .1
    upper, identity, fraction, count = teacher_actor_costs(residual, heights, ids, valid, bootstrap)
    assert count == 3
    torch.testing.assert_close(fraction, torch.tensor(2/3))
    active = torch.stack([residual[0, 0], residual[0, 1], residual[1, 1]])
    torch.testing.assert_close(identity, flat_identity_loss(active, torch.tensor([1., 0., 1.])))
    torch.testing.assert_close(upper, upper_waist_residual_magnitude_loss(active, ids))
    grad, = torch.autograd.grad(identity, residual, retain_graph=True)
    assert grad[0, 0].count_nonzero() == grad[1, 1].count_nonzero() == 29
    assert grad.count_nonzero() == 58 and heights.grad is None
    upper.backward()
    assert residual.grad[1:, 0].count_nonzero() == residual.grad[2, 1].count_nonzero() == 0
    assert residual.grad[0, 0].count_nonzero() == 17
    assert residual.grad[..., G1_29DOF_JOINT_ORDER.index("left_knee_joint")].count_nonzero() == 0


def test_calibration_uses_physical_force_and_pushes_threshold_errors_back():
    from rsl_rl.world_model_teacher.compact_loss import teacher_force_calibration
    measured = torch.tensor([[[0., 0., 0.], [400., 0., 0.]]])
    predicted = torch.tensor([[[0., 0., 25.], [100., 0., 0.]]], requires_grad=True)
    assert teacher_force_calibration(measured, measured).item() == 0.
    teacher_force_calibration(predicted, measured).sum().backward()
    assert predicted.grad[0, 0, 2] > 0
    assert predicted.grad[0, 1, 0] < 0
    assert torch.isfinite(predicted.grad).all()


def test_contact_hinge_only_penalizes_incorrect_load_class():
    from rsl_rl.world_model_teacher.compact_loss import teacher_force_calibration
    true = torch.tensor([[[0., 0., 14.], [0., 0., 16.]]])
    swapped = true.flip(1).requires_grad_()
    loss = teacher_force_calibration(swapped, true)
    # Vertical forces have zero XY term. Both errors are in the quadratic Huber region.
    expected_huber = .25 * torch.log(torch.tensor(31. / 29.)).square()
    expected_hinge = .5 * torch.log(torch.tensor(17. / 15.))
    torch.testing.assert_close(loss[0], expected_huber + expected_hinge)
    loss.backward()
    assert swapped.grad[0, 0, 2] > 0 and swapped.grad[0, 1, 2] < 0
    torch.testing.assert_close(teacher_force_calibration(swapped.detach()+10*torch.tensor([0., 0., 1.]),
                                                        true+10*torch.tensor([0., 0., 1.]))[0],
                               .25 * torch.log(torch.tensor(41. / 39.)).square())


def test_teacher_auxiliary_empty_prefix_has_zero_gradient():
    ids = torch.tensor(resolve_upper_waist_active_indices(G1_29DOF_JOINT_ORDER))
    residual = torch.ones(2, 1, 29, requires_grad=True)
    valid = torch.zeros(2, 1, dtype=torch.bool)
    upper, identity, fraction, count = teacher_actor_costs(
        residual, torch.zeros(2, 1, 1, 16, 16), ids, valid, valid)
    assert count == 0 and fraction == 0 and upper == 0 and identity == 0
    (upper + identity).backward()
    assert residual.grad.count_nonzero() == 0
