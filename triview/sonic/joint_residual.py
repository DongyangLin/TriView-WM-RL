"""G1 joint order and waist / upper-body regularization indices."""

from __future__ import annotations

from collections.abc import Sequence


# Unitree SDK / MuJoCo order, used only as the source naming table.
G1_29DOF_SDK_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# Isaac articulation index -> SDK index (GEAR-SONIC
# ``G1_MUJOCO_TO_ISAACLAB_DOF`` used as ``isaac = mujoco[..., mapping]``).
G1_29DOF_ACTION_TO_SDK_INDEX: tuple[int, ...] = (
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
)

# Canonical order for policy outputs, env actions and Δa dimensions.
G1_29DOF_JOINT_ORDER: tuple[str, ...] = tuple(
    G1_29DOF_SDK_JOINT_ORDER[i] for i in G1_29DOF_ACTION_TO_SDK_INDEX
)

_ARM_TOKENS = ("shoulder", "elbow", "wrist")


def is_leg_joint(name: str) -> bool:
    return any(tok in name for tok in ("hip", "knee", "ankle"))


def is_waist_joint(name: str) -> bool:
    return "waist" in name


def is_arm_joint(name: str) -> bool:
    return any(tok in name for tok in _ARM_TOKENS)


def is_upper_waist_joint(name: str) -> bool:
    """Waist ∪ shoulder/elbow/wrist (excludes hip/knee/ankle)."""
    return is_waist_joint(name) or is_arm_joint(name)


def resolve_upper_waist_active_indices(
    active_joint_names: Sequence[str],
) -> list[int]:
    """Indices into *active* Δa dims for waist + upper-body joints.

    ``active_joint_names`` must already be the policy residual axis (same order
    as ``last["delta_h"]`` / ``delta_a_active_joint_names``), which is
    canonicalized to Isaac articulation ``G1_29DOF_JOINT_ORDER`` — not SDK order.
    """
    return [
        i
        for i, name in enumerate(active_joint_names)
        if is_upper_waist_joint(str(name))
    ]
