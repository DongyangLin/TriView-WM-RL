"""Small, framework-agnostic helpers for distributed PosTrack training.

The SONIC motion library already understands ``motion_shard_rank`` and
``motion_shard_world_size``.  This module only injects those values into the
command configuration before the environment constructs its MotionLib.
"""

from __future__ import annotations
from typing import Any


def configure_rank_sharded_motion_library(
    motion_command_cfg: Any, *, rank: int, world_size: int
) -> dict[str, int] | None:
    """Configure a disjoint catalog shard for one distributed training rank.

    This intentionally does *not* touch per-episode sampling, Hard-pair, or
    family quotas.  Once the MotionLib has been restricted to the rank's shard,
    its normal ``max_num_load_motions`` reload path still selects (for example)
    2048 motions locally.

    The caller must invoke this before ``gym.make``.  Existing explicit shard
    settings are rejected rather than silently overwritten: a launcher should
    have one unambiguous global-rank contract.
    """
    rank = int(rank)
    world_size = int(world_size)
    if world_size <= 1:
        return None
    if not 0 <= rank < world_size:
        raise ValueError(f"Invalid distributed rank {rank}/{world_size}.")
    raw_cfg = getattr(motion_command_cfg, "motion_lib_cfg", None)
    if not isinstance(raw_cfg, dict):
        raise TypeError("commands.motion.motion_lib_cfg must be a dict for distributed sharding.")
    cfg = dict(raw_cfg)
    configured_rank = cfg.get("motion_shard_rank")
    configured_world_size = cfg.get("motion_shard_world_size")
    if configured_rank is not None or configured_world_size not in (None, 1):
        if (
            configured_rank is not None
            and int(configured_rank) == rank
            and (int(configured_world_size or 1) == world_size)
        ):
            return {"rank": rank, "world_size": world_size}
        raise ValueError(
            f"motion_lib_cfg already specifies a conflicting motion shard: rank={configured_rank}, world_size={configured_world_size}; launcher requested rank={rank}, world_size={world_size}."
        )
    cfg["motion_shard_rank"] = rank
    cfg["motion_shard_world_size"] = world_size
    motion_command_cfg.motion_lib_cfg = cfg
    return {"rank": rank, "world_size": world_size}
