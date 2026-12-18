"""Original tracking geometry used by the numeric parity test."""
from __future__ import annotations
def body_pos_relative_robot_anchored(command: TrackingCommand) -> torch.Tensor:
    """Reference body positions anchored at the **robot** root (xy+z).

    Differs from ``command.body_pos_relative_w``, which replaces only XY with the
    robot root and keeps the motion's absolute Z (floats when terrains mismatch).
    """
    n_bodies = len(command.cfg.body_names)
    robot_anchor = command.robot_anchor_pos_w[:, None, :].repeat(1, n_bodies, 1)
    ref_anchor = command.anchor_pos_w[:, None, :].repeat(1, n_bodies, 1)
    robot_quat = command.robot_anchor_quat_w[:, None, :].repeat(1, n_bodies, 1)
    ref_quat = command.anchor_quat_w[:, None, :].repeat(1, n_bodies, 1)
    delta_ori_w = get_heading_q(quat_mul(robot_quat, quat_inv(ref_quat)))
    return robot_anchor + quat_apply(delta_ori_w, command.body_pos_w - ref_anchor)
