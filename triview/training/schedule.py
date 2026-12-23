# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# Collection accumulator, WM-only warmup and cosine LR adapted from
# supermimic_vibed a1508d42 train.py; see SUPERMIMIC_LICENSE.
"""Persistent update/collection schedule, independent of simulation backends."""
from dataclasses import dataclass, asdict
import math


@dataclass
class TrainingSchedule:
    utd: float = .4
    wm_only_iters: int = 300
    lr: float = 2e-4
    lr_decay_iters: int = 100000
    step_accumulator: float = 0.
    sim_steps: int = 0
    motion_reloads: int = 0
    warmup_complete: bool = False

    def __post_init__(self):
        if not math.isfinite(self.utd) or self.utd <= 0 or self.wm_only_iters < 0 or self.lr <= 0 or self.lr_decay_iters < 1:
            raise ValueError("Invalid world-model training schedule")

    def collect_steps(self, initial_steps=None):
        if initial_steps is not None and not self.warmup_complete:
            self.warmup_complete = True
            return initial_steps
        self.step_accumulator += 1./self.utd
        steps = int(self.step_accumulator)
        self.step_accumulator -= steps
        return steps

    def actor_enabled(self, iteration):
        return iteration >= self.wm_only_iters

    def learning_rate(self, iteration):
        phase = min(iteration/self.lr_decay_iters, 1.)
        return self.lr*(.1+.9*.5*(1+math.cos(math.pi*phase)))

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        for name in ("utd", "wm_only_iters", "lr", "lr_decay_iters"):
            if state[name] != getattr(self, name):
                raise ValueError(f"Resume schedule differs: {name}")
        if not 0 <= state["step_accumulator"] < 1 or min(state["sim_steps"], state["motion_reloads"]) < 0:
            raise ValueError("Invalid checkpoint schedule counters")
        for name in ("step_accumulator", "sim_steps", "motion_reloads", "warmup_complete"):
            setattr(self, name, state[name])
