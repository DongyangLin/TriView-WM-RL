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
from ..teacher_termination_state import TeacherPathNoProgressState

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class PersistentPathNoProgress(TeacherPathNoProgressState, ManagerTermBase):
    """Original manager term using the shared, unchanged tensor state machine."""
    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        ManagerTermBase.__init__(self, cfg, env)
        TeacherPathNoProgressState.__init__(self, cfg, env)
