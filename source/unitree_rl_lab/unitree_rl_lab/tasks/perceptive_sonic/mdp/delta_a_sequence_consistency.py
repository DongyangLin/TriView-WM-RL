"""Δa sequence consistency over one contact→flight→TD event.

No Isaac / env imports. Cosine lags, task-space command path, and
``R_coherence = ||∑ Δp|| / (∑ ||Δp|| + ε)``.
"""

from __future__ import annotations

CONTROL_DT_S = 0.02
LAGS: tuple[int, ...] = (1, 2, 3, 5)
EPS = 1e-08
UNSAFE_Z_MEAN = 0.5
