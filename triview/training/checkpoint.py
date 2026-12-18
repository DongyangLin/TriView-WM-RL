# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Atomic algorithm checkpoint with explicit schema/RNG and optional raw replay.

No claim of restoring simulator state. A production resume must reset/rebuild
its live collector, reference sampler and per-env history explicitly.
"""

import os
from pathlib import Path
import random

import numpy as np
import torch


def save_checkpoint(path, modules, optimizers, *, metadata, iteration, replay=None, runner_state=None):
    numpy_state = np.random.get_state()
    payload = {
        "metadata": metadata, "iteration": int(iteration), "runner_state": runner_state,
        "modules": {name: module.state_dict() for name, module in modules.items()},
        "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "numpy_rng": (numpy_state[0], torch.tensor(numpy_state[1].astype(np.int64)), *numpy_state[2:]),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "replay": replay.state_dict() if replay is not None else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, modules, optimizers, *, metadata, replay=None, restore_rng=True, runner_state=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["metadata"] != metadata or set(state["modules"]) != set(modules) or set(state["optimizers"]) != set(optimizers):
        raise ValueError("Training checkpoint schema/module/optimizer metadata differs")
    if runner_state is not None:
        if not isinstance(state.get("runner_state"), dict):
            raise ValueError("Checkpoint has no runner state")
        runner_state.clear()
        runner_state.update(state["runner_state"])
    for name, module in modules.items():
        module.load_state_dict(state["modules"][name], strict=True)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(state["optimizers"][name])
    if replay is not None:
        if state["replay"] is None:
            raise ValueError("Checkpoint did not include raw replay")
        replay.load_state_dict(state["replay"])
    if restore_rng:
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        n = state["numpy_rng"]
        np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["iteration"]
