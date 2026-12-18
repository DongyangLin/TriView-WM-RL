"""Joint-space contract for swapping a blind base policy under Perceptive SONIC.

Physical joint targets are the interchange format.  The inverse mapping is
applied *after* action scale, default offset, and any physical-target clip.
Names, rather than an assumed 29-vector order, determine the permutation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
    G1_29DOF_ACTION_TO_SDK_INDEX,
    G1_29DOF_JOINT_ORDER,
)


def sonic_joint_indices(source_joint_names: Sequence[str]) -> tuple[int, ...]:
    """Map a named source action axis into SONIC's Isaac articulation axis."""
    names = tuple(str(name) for name in source_joint_names)
    if len(names) != len(G1_29DOF_JOINT_ORDER) or len(set(names)) != len(names):
        raise ValueError("Expected 29 distinct named G1 joints")
    if set(names) != set(G1_29DOF_JOINT_ORDER):
        missing = sorted(set(G1_29DOF_JOINT_ORDER) - set(names))
        extra = sorted(set(names) - set(G1_29DOF_JOINT_ORDER))
        raise ValueError(f"G1 action joint names differ: missing={missing}, extra={extra}")
    return tuple(names.index(name) for name in G1_29DOF_JOINT_ORDER)


def sdk_joint_ids_map(sdk_joint_names: Sequence[str]) -> tuple[int, ...]:
    """Return the SONIC-action-index to Unitree-SDK-index map, with validation."""
    indices = sonic_joint_indices(sdk_joint_names)
    if indices != G1_29DOF_ACTION_TO_SDK_INDEX:
        raise ValueError("SDK joint order no longer matches the verified G1 joint_ids_map")
    return indices


def physical_target_to_sonic_action(
    joint_target: torch.Tensor,
    source_joint_names: Sequence[str],
    sonic_default_joint_pos: torch.Tensor,
    sonic_action_scale: torch.Tensor,
) -> torch.Tensor:
    """Reorder the final PD target, then invert SONIC's scale and offset.

    ``joint_target`` is the post-clip position target in physical radians.
    ``sonic_default_joint_pos`` and ``sonic_action_scale`` are already in the
    canonical SONIC action order and may have a leading batch dimension.
    """
    if joint_target.shape[-1] != len(G1_29DOF_JOINT_ORDER):
        raise ValueError(f"Expected 29 target joints, got {joint_target.shape[-1]}")
    indices = sonic_joint_indices(source_joint_names)
    ordered = joint_target[..., list(indices)]
    offset = torch.as_tensor(sonic_default_joint_pos, device=ordered.device, dtype=ordered.dtype)
    scale = torch.as_tensor(sonic_action_scale, device=ordered.device, dtype=ordered.dtype)
    if offset.shape[-1] != 29 or scale.shape[-1] != 29:
        raise ValueError("SONIC scale and offset must each have 29 joints")
    if not torch.isfinite(scale).all() or torch.any(scale == 0):
        raise ValueError("SONIC action scale must be finite and nonzero")
    return (ordered - offset) / scale


def last_joint_target_as_sonic_action(env, action_name: str = "JointPositionAction") -> torch.Tensor:
    """Observe the last *applied* PD target in SONIC action coordinates.

    Isaac's JointPositionAction ``processed_actions`` is scale+offset and then
    physical-target clip; unlike ``raw_actions`` it therefore captures the
    command that actually reached the PD controller.  Reset frames use zero,
    matching the action manager's reset convention rather than a stale target.
    """
    term = env.action_manager.get_term(action_name)
    robot = env.scene["robot"]
    action = physical_target_to_sonic_action(
        term.processed_actions,
        term._joint_names,
        robot.data.default_joint_pos,
        term._scale,
    )
    if hasattr(env, "episode_length_buf"):
        reset = env.episode_length_buf == 0
        action = torch.where(reset.unsqueeze(-1), torch.zeros_like(action), action)
    return action
