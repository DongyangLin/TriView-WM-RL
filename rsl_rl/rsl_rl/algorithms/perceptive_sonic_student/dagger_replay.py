"""Bounded RAM replay + DAgger priority sampling for Student BC.

Priority (doc / DAgger V0+):

    P_i ∝ (1 + α e_ST) · (1 + c_t · terrain) · (1 + c_r · |μ_T|) · (1 + c_rec · recovery)

where
    e_ST = ‖Δa_S − μ_Δa^T‖  (Student–Teacher disagreement),
    terrain ∈ [0, 1]         (normalized curriculum row),
    |μ_T|                     mean abs Teacher residual,
    recovery ∈ {0, 1}         Teacher/Student survived corridor (timeout flush / mod-dev KEEP).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DAggerReplayCfg:
    """Bounded priority replay knobs (Runner/Agent cfg → StudentBC)."""

    enabled: bool = True
    capacity: int = 200_000
    # Fraction of each mini-batch drawn from replay (rest = fresh rollout).
    replay_frac: float = 0.4
    # P ∝ (1 + α e_ST) × …
    alpha_e_st: float = 2.0
    coef_terrain: float = 1.0
    coef_residual: float = 1.0
    coef_recovery: float = 2.0
    # Soft floor so easy flat identity samples are not zero-prob.
    priority_eps: float = 1.0e-3
    # fp16 storage for obs / μ to cut RAM (compute still float32 for loss).
    store_fp16: bool = True


def compute_sample_priority(
    e_st: torch.Tensor,
    terrain_norm: torch.Tensor,
    residual_mag: torch.Tensor,
    recovery: torch.Tensor,
    *,
    alpha_e_st: float = 2.0,
    coef_terrain: float = 1.0,
    coef_residual: float = 1.0,
    coef_recovery: float = 2.0,
    eps: float = 1.0e-3,
) -> torch.Tensor:
    """Vectorized priority scores (same length as inputs, ≥ eps)."""
    e = e_st.view(-1).float().clamp(min=0.0)
    t = terrain_norm.view(-1).float().clamp(0.0, 1.0)
    r = residual_mag.view(-1).float().clamp(min=0.0)
    rec = recovery.view(-1).float().clamp(0.0, 1.0)
    p = (
        (1.0 + float(alpha_e_st) * e)
        * (1.0 + float(coef_terrain) * t)
        * (1.0 + float(coef_residual) * r)
        * (1.0 + float(coef_recovery) * rec)
    )
    return p.clamp(min=float(eps))


class BoundedPriorityReplayBuffer:
    """Fixed-cap ring of (obs, teacher_μ, priority). Sample ∝ priority."""

    def __init__(
        self,
        capacity: int,
        *,
        device: torch.device | str,
        store_fp16: bool = True,
    ):
        self.capacity = int(max(1, capacity))
        self.device = torch.device(device)
        self.store_fp16 = bool(store_fp16)
        self._obs: torch.Tensor | None = None
        self._mu: torch.Tensor | None = None
        self._prio: torch.Tensor | None = None
        self._size = 0
        self._cursor = 0

    @property
    def size(self) -> int:
        return int(self._size)

    def _ensure(self, obs: torch.Tensor, mu: torch.Tensor) -> None:
        if self._obs is not None:
            return
        obs_dim = int(obs.shape[-1])
        mu_dim = int(mu.shape[-1])
        dtype = torch.float16 if self.store_fp16 else obs.dtype
        C = self.capacity
        self._obs = torch.zeros(C, obs_dim, device=self.device, dtype=dtype)
        self._mu = torch.zeros(C, mu_dim, device=self.device, dtype=dtype)
        self._prio = torch.zeros(C, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def add(
        self,
        obs: torch.Tensor,
        mu: torch.Tensor,
        priority: torch.Tensor,
    ) -> None:
        if obs.numel() == 0:
            return
        obs = obs.detach()
        mu = mu.detach()
        priority = priority.detach().view(-1).float()
        n = int(obs.shape[0])
        if priority.numel() != n:
            raise ValueError(f"priority length {priority.numel()} != batch {n}")
        self._ensure(obs, mu)
        assert self._obs is not None and self._mu is not None and self._prio is not None

        C = self.capacity
        if n > C:
            obs = obs[-C:]
            mu = mu[-C:]
            priority = priority[-C:]
            n = C

        if self.store_fp16:
            obs_s = obs.to(dtype=torch.float16, device=self.device)
            mu_s = mu.to(dtype=torch.float16, device=self.device)
        else:
            obs_s = obs.to(device=self.device)
            mu_s = mu.to(device=self.device)
        prio_s = priority.to(device=self.device)

        # Write in at most two slices (wrap around).
        start = int(self._cursor)
        first = min(n, C - start)
        self._obs[start : start + first] = obs_s[:first]
        self._mu[start : start + first] = mu_s[:first]
        self._prio[start : start + first] = prio_s[:first]
        remain = n - first
        if remain > 0:
            self._obs[0:remain] = obs_s[first : first + remain]
            self._mu[0:remain] = mu_s[first : first + remain]
            self._prio[0:remain] = prio_s[first : first + remain]
            self._cursor = remain % C
        else:
            self._cursor = (start + first) % C
        self._size = min(C, self._size + n)

    @torch.no_grad()
    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return ``(obs, teacher_mu)`` float32, or None if empty / n<=0."""
        n = int(n)
        if n <= 0 or self._size <= 0 or self._obs is None:
            return None
        assert self._mu is not None and self._prio is not None
        sz = int(self._size)
        prio = self._prio[:sz].clamp(min=1.0e-8)
        # Multinomial needs CPU/GPU probs summing to 1; allow replacement if n>sz.
        idx = torch.multinomial(prio, num_samples=n, replacement=(n > sz))
        obs = self._obs[idx].float()
        mu = self._mu[idx].float()
        return obs, mu

    def clear(self) -> None:
        self._size = 0
        self._cursor = 0
        if self._prio is not None:
            self._prio.zero_()
