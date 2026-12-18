# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Root placement for reference starts and standing poses, in world coordinates."""

def rebase_rsi_xy(root_xy, motion_xy_at_start, origins_xy, *, evaluating=False):
    result = root_xy - motion_xy_at_start
    return origins_xy.clone() if evaluating else result


def reference_root_z(terrain_z, reference_anchor_z, reference_foot_z, clearance_offset=.02):
    clearance = (reference_anchor_z-reference_foot_z.amin(dim=-1)).clamp(min=.35, max=1.2)
    return terrain_z + clearance + float(clearance_offset)


def standing_root_z(root_z, terrain_z, robot_foot_z, clearance_offset=.06):
    # Standing resets may lower or raise the root to reach the target clearance.
    return root_z + (terrain_z + float(clearance_offset) - robot_foot_z.amin(dim=-1))
