"""Phase A helpers: packed-Δa overwrite, policy-σ interventions, SVD, SNR.

No Isaac / env imports. Packed layout matches ``assemble_predictor_input``.
"""

from __future__ import annotations
from collections.abc import Sequence
from .contact_predictor_math import (
    FOOT_SCAN_DIM,
    HEIGHT_MAP_DIM,
    JOINT_DIM,
    PRED_ACTION_FRAMES,
    PRED_PROP_FRAMES,
    PRED_PROP_TERM_DIMS,
    PROP_FRAME_DIM,
)

PROP_FLAT = PRED_PROP_FRAMES * PROP_FRAME_DIM
A_SONIC_FLAT = PRED_ACTION_FRAMES * JOINT_DIM
DELTA_A_FLAT_START = PROP_FLAT + A_SONIC_FLAT
LAST_FRAME_DELTA_A_START = DELTA_A_FLAT_START + (PRED_ACTION_FRAMES - 1) * JOINT_DIM
LAST_FRAME_DELTA_A_END = LAST_FRAME_DELTA_A_START + JOINT_DIM
_LAST_ACTION_IN_FRAME = int(sum(PRED_PROP_TERM_DIMS[:4]))
LAST_FRAME_LAST_ACTION_START = (PRED_PROP_FRAMES - 1) * PROP_FRAME_DIM + _LAST_ACTION_IN_FRAME
LAST_FRAME_LAST_ACTION_END = LAST_FRAME_LAST_ACTION_START + JOINT_DIM
PACKED_CONTACT_START = PROP_FLAT + A_SONIC_FLAT + A_SONIC_FLAT + HEIGHT_MAP_DIM + FOOT_SCAN_DIM
LEFT_LEG_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
)
RIGHT_LEG_JOINT_ORDER: tuple[str, ...] = (
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
ALL_LEG_JOINT_ORDER: tuple[str, ...] = LEFT_LEG_JOINT_ORDER + RIGHT_LEG_JOINT_ORDER
SIGMA_KS: tuple[float, ...] = (0.5, 1.0, 2.0)
SNR_BANDS: tuple[tuple[float, float, str], ...] = (
    (0.0, 0.2, "unidentifiable"),
    (0.2, 0.5, "weak"),
    (0.5, 1.0, "noisy"),
    (1.0, float("inf"), "above_pred_error"),
)


def leg_joint_indices(joint_names: Sequence[str], side: str) -> list[int]:
    """Resolve 6 ipsilateral (or 12 all-leg) indices from Isaac joint names."""
    if side == "left":
        wanted = LEFT_LEG_JOINT_ORDER
    elif side == "right":
        wanted = RIGHT_LEG_JOINT_ORDER
    elif side == "all":
        wanted = ALL_LEG_JOINT_ORDER
    else:
        raise ValueError(f"side must be left|right|all, got {side!r}")
    name_to_i = {str(n): i for i, n in enumerate(joint_names)}
    missing = [n for n in wanted if n not in name_to_i]
    if missing:
        raise ValueError(f"missing joint names: {missing}")
    return [name_to_i[n] for n in wanted]


def ipsilateral_indices(joint_names: Sequence[str], foot: int) -> list[int]:
    return leg_joint_indices(joint_names, "left" if int(foot) == 0 else "right")
