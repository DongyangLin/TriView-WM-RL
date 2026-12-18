"""Bridge to GRAIL ``gear_sonic`` TrackingCommand / motion_lib / tokenizer obs.

Resolves ``gear_sonic`` from (in order):
1. Already-importable package (``pip install -e …/gear_sonic``)
2. ``GEAR_SONIC_ROOT`` pointing at the package root that contains ``gear_sonic/``
3. Default ``~/humanoid/GRAIL/imports/SONIC``
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _ensure_gear_sonic_on_path() -> Path:
    try:
        import gear_sonic  # noqa: F401

        return Path(gear_sonic.__file__).resolve().parent
    except ModuleNotFoundError:
        pass

    candidates: list[Path] = []
    env_root = os.environ.get("GEAR_SONIC_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    candidates.append(Path.home() / "humanoid" / "GRAIL" / "imports" / "SONIC")

    for root in candidates:
        pkg = root / "gear_sonic"
        if pkg.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        if pkg.is_dir():
            import gear_sonic  # noqa: F401

            return Path(gear_sonic.__file__).resolve().parent

    raise ModuleNotFoundError(
        "Cannot import gear_sonic. Install with "
        "`pip install -e ~/humanoid/GRAIL/imports/SONIC/gear_sonic` "
        "or set GEAR_SONIC_ROOT to the directory that contains the gear_sonic package."
    )


GEAR_SONIC_PKG_DIR = _ensure_gear_sonic_on_path()
GEAR_SONIC_MJCF_DIR = GEAR_SONIC_PKG_DIR / "data" / "assets" / "robot_description" / "mjcf"

from gear_sonic.envs.manager_env.mdp.commands import TrackingCommandCfg  # noqa: E402
from gear_sonic.envs.manager_env.mdp.observations import (  # noqa: E402
    command_multi_future,
    gravity_dir,
    joint_pos_multi_future_select_joints_for_smpl,
    motion_anchor_ori_b,
    motion_anchor_ori_b_mf,
    motion_anchor_ori_heading,
    motion_anchor_ori_heading_mf,
    motion_anchor_pos_b,
    robot_body_ori_b,
    robot_body_pos_b,
    smpl_joints_multi_future_local,
    smpl_root_ori_b_mf,
    smpl_root_ori_heading_mf,
)
from gear_sonic.envs.manager_env.robots.g1 import (  # noqa: E402
    G1_CYLINDER_MODEL_12_CFG,
    G1_MODEL_12_ACTION_SCALE,
)
from gear_sonic.envs.manager_env.mdp.rewards import (  # noqa: E402
    anti_shake_ang_vel_l2,
    tracking_anchor_ori_error,
    tracking_anchor_pos_error,
    tracking_body_angvel_error,
    tracking_body_linvel_error,
    tracking_local_vr_5point_error,
    tracking_relative_body_ori_error,
    tracking_relative_body_pos_error,
)

from .motion_encoder_mode import (  # noqa: E402
    resolve_motion_encoder_mode,
    resolve_smpl_motion_lib_roots,
)
from .motion_lib_roots import (  # noqa: E402
    default_motion_lib_sources,
    resolve_motion_lib_roots,
)
from .g1_isaaclab_mujoco_mapping import G1_ISAACLAB_TO_MUJOCO_MAPPING  # noqa: E402

__all__ = [
    "GEAR_SONIC_MJCF_DIR",
    "GEAR_SONIC_PKG_DIR",
    "G1_CYLINDER_MODEL_12_CFG",
    "G1_ISAACLAB_TO_MUJOCO_MAPPING",
    "G1_MODEL_12_ACTION_SCALE",
    "TrackingCommandCfg",
    "anti_shake_ang_vel_l2",
    "command_multi_future",
    "default_motion_lib_sources",
    "gravity_dir",
    "joint_pos_multi_future_select_joints_for_smpl",
    "motion_anchor_ori_b",
    "motion_anchor_ori_b_mf",
    "motion_anchor_ori_heading",
    "motion_anchor_ori_heading_mf",
    "motion_anchor_pos_b",
    "resolve_motion_encoder_mode",
    "resolve_motion_lib_roots",
    "resolve_smpl_motion_lib_roots",
    "robot_body_ori_b",
    "robot_body_pos_b",
    "smpl_joints_multi_future_local",
    "smpl_root_ori_b_mf",
    "smpl_root_ori_heading_mf",
    "tracking_anchor_ori_error",
    "tracking_anchor_pos_error",
    "tracking_body_angvel_error",
    "tracking_body_linvel_error",
    "tracking_local_vr_5point_error",
    "tracking_relative_body_ori_error",
    "tracking_relative_body_pos_error",
]
