# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Disjoint partition of the unchanged PaperBaseline1 weighted rewards."""

from .reward_contract import PAPER_REWARD_DEPENDENCIES

ANALYTIC_REWARD_TERMS = tuple(name for name in PAPER_REWARD_DEPENDENCIES if name.startswith("track_sonic_")) + (
    "action_rate_l2", "residual_rate_low_ref_vel_xy", "joint_limit", "anti_shake_ang_vel", "foot_ref_stance_gate",
)
LEARNED_REWARD_TERMS = tuple(name for name in PAPER_REWARD_DEPENDENCIES if name not in ANALYTIC_REWARD_TERMS)


def component_indices(available: tuple[str, ...], selected: tuple[str, ...]) -> list[int]:
    if len(set(available)) != len(available) or len(set(selected)) != len(selected):
        raise ValueError("Duplicate reward component names")
    missing = set(selected) - set(available)
    if missing:
        raise ValueError(f"Missing reward component targets: {sorted(missing)}")
    return [available.index(name) for name in selected]
