# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

# Frozen original PersistentPathNoProgress for regression.
"""Sliding-window path-progress terminations for Perceptive SONIC.

``PersistentPathNoProgress`` kills an episode when the robot fails to keep up
with the reference *along the reference path* over a recent wall-clock window.
Unlike endpoint displacement along the net ``r_t - r_{t-W}`` chord, this term
integrates stepwise path length / projected progress:

.. math::

    D_{\\mathrm{ref}} = \\sum_{k=t-W+1}^{t} \\|r_k - r_{k-1}\\|

    D_{\\mathrm{robot}} = \\sum_{k=t-W+1}^{t}
        (p_k - p_{k-1})^{\\top}
        \\frac{r_k - r_{k-1}}{\\|r_k - r_{k-1}\\|}

    \\rho = D_{\\mathrm{robot}} / D_{\\mathrm{ref}}

Only the recent window matters: preparation phases and earlier progress cannot
mask a later stall.  Enabled by default in ``PerceptiveSonicTerminationsCfg``
(disable with Hydra ``env.terminations.persistent_path_no_progress=null``).
"""

from __future__ import annotations
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class PersistentPathNoProgress(ManagerTermBase):
    """Terminate when recent path-progress ratio falls far behind the reference.

    Positions are the motion-command **anchor** XY (``anchor_pos_w`` /
    ``robot_anchor_pos_w``), matching the rest of PECP tracking — not the
    free-floating articulation root, which can diverge from the tracked body.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        window_seconds = float(cfg.params.get("window_seconds", 2.0))
        if window_seconds <= 0.0:
            raise ValueError(f"window_seconds must be positive, got {window_seconds}.")
        step_dt = float(getattr(env, "step_dt", 0.02) or 0.02)
        self.window_steps = max(1, int(round(window_seconds / step_dt)))
        self.history_length = self.window_steps + 1
        self.robot_xy_history = torch.zeros(self.history_length, env.num_envs, 2, device=env.device)
        self.reference_xy_history = torch.zeros_like(self.robot_xy_history)
        self.valid_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
        self.persistence_counter = torch.zeros_like(self.valid_steps)
        self.history_index = 0
        self._window_offsets = torch.arange(
            self.history_length, device=env.device, dtype=torch.long
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "motion",
        window_seconds: float = 2.0,
        window_progress_threshold: float = 0.2,
        persistence_seconds: float = 0.75,
        min_window_reference_displacement: float = 0.2,
        eps: float = 1e-06,
    ) -> torch.Tensor:
        del window_seconds
        if window_progress_threshold < 0.0:
            raise ValueError(
                f"window_progress_threshold must be non-negative, got {window_progress_threshold}."
            )
        if persistence_seconds <= 0.0:
            raise ValueError(f"persistence_seconds must be positive, got {persistence_seconds}.")
        if min_window_reference_displacement < 0.0:
            raise ValueError(
                f"min_window_reference_displacement must be non-negative, got {min_window_reference_displacement}."
            )
        command = env.command_manager.get_term(command_name)
        robot_xy = command.robot_anchor_pos_w[:, :2]
        reference_xy = command.anchor_pos_w[:, :2]
        self.robot_xy_history[self.history_index].copy_(robot_xy)
        self.reference_xy_history[self.history_index].copy_(reference_xy)
        hist_len = int(self.history_length)
        idx = (self.history_index - self.window_steps + self._window_offsets) % hist_len
        robot_win = self.robot_xy_history[idx].permute(1, 0, 2)
        ref_win = self.reference_xy_history[idx].permute(1, 0, 2)
        self.history_index = (self.history_index + 1) % hist_len
        self.valid_steps.add_(1).clamp_(max=self.history_length)
        robot_delta = robot_win[:, 1:, :] - robot_win[:, :-1, :]
        ref_delta = ref_win[:, 1:, :] - ref_win[:, :-1, :]
        ref_len = torch.linalg.vector_norm(ref_delta, dim=-1)
        moving = ref_len > float(eps)
        unit = ref_delta / ref_len.clamp_min(float(eps)).unsqueeze(-1)
        d_ref = torch.where(moving, ref_len, torch.zeros_like(ref_len)).sum(dim=-1)
        step_progress = (robot_delta * unit).sum(dim=-1)
        d_robot = torch.where(moving, step_progress, torch.zeros_like(step_progress)).sum(dim=-1)
        rho = d_robot / d_ref.clamp_min(float(eps))
        window_ready = self.valid_steps >= self.history_length
        window_stall = (
            window_ready
            & torch.isfinite(rho)
            & (d_ref >= float(min_window_reference_displacement))
            & (rho < float(window_progress_threshold))
        )
        self.persistence_counter = torch.where(
            window_stall, self.persistence_counter + 1, torch.zeros_like(self.persistence_counter)
        )
        step_dt = float(getattr(env, "step_dt", 0.02) or 0.02)
        required_steps = max(1, int(math.ceil(float(persistence_seconds) / step_dt)))
        return self.persistence_counter >= required_steps

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.valid_steps[ids] = 0
        self.persistence_counter[ids] = 0
