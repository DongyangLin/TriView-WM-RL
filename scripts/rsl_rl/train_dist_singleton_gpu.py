#!/usr/bin/env python3
"""torchrun entry: expose one physical GPU per rank (Kit-safe).

Isaac / Omniverse Kit often ignores parent ``CUDA_VISIBLE_DEVICES=a,b`` when
resolving ``active_gpu=LOCAL_RANK``, and can fall back onto busy physical
GPU0/1.  This entry remaps each rank to a singleton visible device and forces
``LOCAL_RANK=0`` so AppLauncher sets ``active_gpu=0`` on that card only.

Usage (do **not** export a multi-GPU ``CUDA_VISIBLE_DEVICES`` in the parent)::

    export PECP_PHYSICAL_GPUS=4,5
    python -u -m torch.distributed.run --nproc_per_node=2 --master_port=29721 \\
      scripts/rsl_rl/train_dist_singleton_gpu.py \\
      --distributed --distributed_motion_shard ...

``RANK`` / ``WORLD_SIZE`` are left unchanged for NCCL and motion sharding.
"""

from __future__ import annotations

import os
import sys


def remap_singleton_gpu() -> None:
    raw = os.environ.get("PECP_PHYSICAL_GPUS", "").strip()
    if not raw:
        raise SystemExit(
            "[PECP] PECP_PHYSICAL_GPUS is required (e.g. export PECP_PHYSICAL_GPUS=4,5)."
        )
    gpus = [g.strip() for g in raw.split(",") if g.strip()]
    if not gpus:
        raise SystemExit("[PECP] PECP_PHYSICAL_GPUS is empty after parsing.")

    # torchrun sets LOCAL_RANK before we clobber it; RANK is the global index.
    idx = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    if idx < 0 or idx >= len(gpus):
        raise SystemExit(
            f"[PECP] rank index {idx} out of range for PECP_PHYSICAL_GPUS={gpus}."
        )

    phys = gpus[idx]
    os.environ["CUDA_VISIBLE_DEVICES"] = phys
    os.environ["LOCAL_RANK"] = "0"
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    print(
        f"[PECP] singleton-gpu bind: RANK={os.environ.get('RANK')} "
        f"WORLD_SIZE={os.environ.get('WORLD_SIZE')} "
        f"-> CUDA_VISIBLE_DEVICES={phys} LOCAL_RANK=0",
        flush=True,
    )


def main() -> None:
    remap_singleton_gpu()
    here = os.path.dirname(os.path.abspath(__file__))
    train_py = os.path.join(here, "train.py")
    os.execv(sys.executable, [sys.executable, "-u", train_py, *sys.argv[1:]])


if __name__ == "__main__":
    main()
