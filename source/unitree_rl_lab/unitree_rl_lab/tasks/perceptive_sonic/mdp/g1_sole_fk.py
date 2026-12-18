"""Batched G1 sole FK (pelvis → ankle → sole) without PhysX.

Local transforms are taken from ``main_nodex.urdf`` (same asset as perceptive
SONIC).  Both feet share sole offset ``(0.035, 0, -0.035)`` in ankle_roll frame.
"""

from __future__ import annotations

_LEFT_CHAIN: tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    ...,
] = (
    ("left_hip_pitch_joint", (0.0, 0.064452, -0.1027), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("left_hip_roll_joint", (0.0, 0.052, -0.030465), (0.0, -0.1749, 0.0), (1.0, 0.0, 0.0)),
    ("left_hip_yaw_joint", (0.025001, 0.0, -0.12412), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("left_knee_joint", (-0.078273, 0.0021489, -0.17734), (0.0, 0.1749, 0.0), (0.0, 1.0, 0.0)),
    ("left_ankle_pitch_joint", (0.0, -9.4445e-05, -0.30001), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("left_ankle_roll_joint", (0.0, 0.0, -0.017558), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
_RIGHT_CHAIN: tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    ...,
] = (
    ("right_hip_pitch_joint", (0.0, -0.064452, -0.1027), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("right_hip_roll_joint", (0.0, -0.052, -0.030465), (0.0, -0.1749, 0.0), (1.0, 0.0, 0.0)),
    ("right_hip_yaw_joint", (0.025001, 0.0, -0.12412), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("right_knee_joint", (-0.078273, -0.0021489, -0.17734), (0.0, 0.1749, 0.0), (0.0, 1.0, 0.0)),
    ("right_ankle_pitch_joint", (0.0, 9.4445e-05, -0.30001), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("right_ankle_roll_joint", (0.0, 0.0, -0.017558), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
SOLE_OFFSET_LOCAL = (0.035, 0.0, -0.035)
_LEG_JOINT_NAMES: tuple[str, ...] = tuple((n for n, *_ in _LEFT_CHAIN)) + tuple(
    (n for n, *_ in _RIGHT_CHAIN)
)
