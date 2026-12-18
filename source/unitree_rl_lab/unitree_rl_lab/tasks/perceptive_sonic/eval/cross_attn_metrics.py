"""Cross-attention diagnostics for Perceptive SONIC Teacher (Isaac-free).

All ``α`` below are **post-softmax** attention weights (already normalized).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import torch


PHASE_NAMES = (
    "double_support",
    "left_stance",
    "left_swing",
    "right_stance",
    "right_swing",
    "flight",
)


def normalized_attn_entropy(alpha: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Normalized entropy ``H = -∑αlogα / log N`` → ``(B,)`` in ≈[0, 1].

    ``alpha`` is ``(B, N)`` or ``(B, N_q, N)`` (mean over queries first).
    """
    if alpha.ndim == 3:
        alpha = alpha.mean(dim=1)
    if alpha.ndim != 2:
        raise ValueError(f"Expected alpha (B,N) or (B,Nq,N), got {tuple(alpha.shape)}")
    n = alpha.shape[-1]
    a = alpha.clamp_min(eps)
    a = a / a.sum(dim=-1, keepdim=True).clamp_min(eps)
    h = -(a * a.log()).sum(dim=-1)
    return h / math.log(float(n))


def attn_spatial_centroid(
    alpha: torch.Tensor,
    token_xy: torch.Tensor,
) -> torch.Tensor:
    """Attention mass centroid ``∑ α_i p_i`` → ``(B, 2)``.

    ``token_xy`` is ``(N, 2)`` robot/torso-yaw metres.
    """
    if alpha.ndim == 3:
        alpha = alpha.mean(dim=1)
    if token_xy.ndim != 2 or token_xy.shape[-1] != 2:
        raise ValueError(f"token_xy must be (N,2), got {tuple(token_xy.shape)}")
    if alpha.shape[-1] != token_xy.shape[0]:
        raise ValueError(
            f"alpha N={alpha.shape[-1]} != token_xy N={token_xy.shape[0]}"
        )
    a = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
    return torch.matmul(a, token_xy.to(dtype=a.dtype, device=a.device))


def current_foot_roi_mask(
    token_xy: torch.Tensor,
    foot_xy: torch.Tensor,
    *,
    half_x: float = 0.3,
    half_y: float = 0.2,
) -> torch.Tensor:
    """Boolean ``(B, N)``: tokens inside axis-aligned box around foot XY."""
    # foot_xy: (B, 2)
    dx = (token_xy[None, :, 0] - foot_xy[:, None, 0]).abs()
    dy = (token_xy[None, :, 1] - foot_xy[:, None, 1]).abs()
    return (dx < float(half_x)) & (dy < float(half_y))


def forward_foot_roi_mask(
    token_xy: torch.Tensor,
    foot_xy: torch.Tensor,
    *,
    forward: float = 0.4,
    half_y: float = 0.2,
) -> torch.Tensor:
    """Boolean ``(B, N)``: tokens in foot-forward strip ``x∈[x_f, x_f+forward]``."""
    x = token_xy[None, :, 0]
    y = token_xy[None, :, 1]
    fx = foot_xy[:, None, 0]
    fy = foot_xy[:, None, 1]
    return (x >= fx) & (x <= fx + float(forward)) & ((y - fy).abs() < float(half_y))


def roi_attention_mass(alpha: torch.Tensor, roi_mask: torch.Tensor) -> torch.Tensor:
    """``∑_{i∈ROI} α_i`` → ``(B,)``. ``alpha`` is ``(B,N)`` or ``(B,Nq,N)``."""
    if alpha.ndim == 3:
        alpha = alpha.mean(dim=1)
    a = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
    return (a * roi_mask.to(dtype=a.dtype)).sum(dim=-1)


def classify_gait_phase(contact_lr: torch.Tensor) -> dict[str, torch.Tensor]:
    """Mutually exclusive gait masks from binary contact ``(B, 2)`` [L, R].

    Aliases match the eval tables the user requested:

    - ``left_stance`` / ``right_swing`` = single support on left
    - ``right_stance`` / ``left_swing`` = single support on right
    """
    c = contact_lr.bool()
    left, right = c[:, 0], c[:, 1]
    ds = left & right
    single_l = left & (~right)
    single_r = (~left) & right
    flight = (~left) & (~right)
    return {
        "double_support": ds,
        "left_stance": single_l,
        "right_swing": single_l,
        "right_stance": single_r,
        "left_swing": single_r,
        "flight": flight,
    }


def aggregate_attn_buckets(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean tables over flat step records with ``phase`` / ``terrain`` keys."""
    by_phase: dict[str, list[dict]] = defaultdict(list)
    by_terrain: dict[str, list[dict]] = defaultdict(list)
    by_phase_terrain: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_phase[str(r.get("phase", "unknown"))].append(r)
        by_terrain[str(r.get("terrain", "unknown"))].append(r)
        key = f"{r.get('terrain', 'unknown')}|{r.get('phase', 'unknown')}"
        by_phase_terrain[key].append(r)

    def _mean_table(groups: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, rows in sorted(groups.items()):
            if not rows:
                continue
            n = len(rows)

            def m(field: str) -> float:
                vals = [float(r[field]) for r in rows if field in r and r[field] is not None]
                return sum(vals) / len(vals) if vals else float("nan")

            out[name] = {
                "n_steps": float(n),
                "H_attn": m("H_attn"),
                "centroid_x": m("centroid_x"),
                "centroid_y": m("centroid_y"),
                "attn_mass_current_foot_roi": m("attn_mass_current_foot_roi"),
                "attn_mass_forward_foot_roi": m("attn_mass_forward_foot_roi"),
                "delta_a_norm": m("delta_a_norm"),
            }
        return out

    return {
        "by_phase": _mean_table(by_phase),
        "by_terrain": _mean_table(by_terrain),
        "by_terrain_phase": _mean_table(by_phase_terrain),
        "n_steps_total": float(len(records)),
    }


class CrossAttnStepAccumulator:
    """Online per-step CrossAttn stats (device tensors → CPU records)."""

    def __init__(
        self,
        *,
        token_xy: torch.Tensor,
        half_x: float = 0.3,
        half_y: float = 0.2,
        forward: float = 0.4,
    ):
        self.token_xy = token_xy.detach().float().cpu()
        self.half_x = float(half_x)
        self.half_y = float(half_y)
        self.forward = float(forward)
        self.records: list[dict[str, Any]] = []

    @torch.no_grad()
    def observe(
        self,
        *,
        alpha: torch.Tensor,
        foot_xy: torch.Tensor,
        contact_lr: torch.Tensor,
        terrain_names: list[str],
        active: torch.Tensor,
        delta_a_norm: torch.Tensor | None = None,
        relevant_foot: str = "swing",
    ) -> None:
        """Append one control step for active envs.

        ``foot_xy``: ``(B, 4)`` = ``[Lx,Ly,Rx,Ry]`` in robot/torso-yaw metres.
        ``relevant_foot``: ``swing`` uses the swing foot for ROI; ``stance`` the stance foot;
        ``mean`` averages L/R ROI masses.
        """
        mask = active.view(-1).bool().cpu()
        if not bool(mask.any()):
            return
        alpha_c = alpha.detach().float().cpu()
        if alpha_c.ndim == 3:
            alpha_mean = alpha_c.mean(dim=1)
            alpha_l = alpha_c[:, 0] if alpha_c.shape[1] >= 1 else alpha_mean
            alpha_r = alpha_c[:, 1] if alpha_c.shape[1] >= 2 else alpha_mean
        else:
            alpha_mean = alpha_c
            alpha_l = alpha_mean
            alpha_r = alpha_mean
        foot = foot_xy.detach().float().cpu().reshape(-1, 4)
        contact = contact_lr.detach().bool().cpu().reshape(-1, 2)
        phases = classify_gait_phase(contact)
        h = normalized_attn_entropy(alpha_mean)
        cen = attn_spatial_centroid(alpha_mean, self.token_xy)
        left_xy = foot[:, 0:2]
        right_xy = foot[:, 2:4]
        cur_l = roi_attention_mass(
            alpha_l, current_foot_roi_mask(self.token_xy, left_xy, half_x=self.half_x, half_y=self.half_y)
        )
        cur_r = roi_attention_mass(
            alpha_r, current_foot_roi_mask(self.token_xy, right_xy, half_x=self.half_x, half_y=self.half_y)
        )
        fwd_l = roi_attention_mass(
            alpha_l,
            forward_foot_roi_mask(self.token_xy, left_xy, forward=self.forward, half_y=self.half_y),
        )
        fwd_r = roi_attention_mass(
            alpha_r,
            forward_foot_roi_mask(self.token_xy, right_xy, forward=self.forward, half_y=self.half_y),
        )
        da = None
        if torch.is_tensor(delta_a_norm):
            da = delta_a_norm.detach().float().cpu().view(-1)

        n = int(mask.numel())
        for i in range(n):
            if not bool(mask[i]):
                continue
            # Exclusive labels for by_phase. Single support → swing-foot ROI
            # (left_swing ≡ right_stance; right_swing ≡ left_stance).
            if bool(phases["double_support"][i]):
                cur = 0.5 * (float(cur_l[i]) + float(cur_r[i]))
                fwd = 0.5 * (float(fwd_l[i]) + float(fwd_r[i]))
                phase = "double_support"
            elif bool(phases["left_swing"][i]):
                cur, fwd, phase = float(cur_l[i]), float(fwd_l[i]), "left_swing"
            elif bool(phases["right_swing"][i]):
                cur, fwd, phase = float(cur_r[i]), float(fwd_r[i]), "right_swing"
            else:
                cur = 0.5 * (float(cur_l[i]) + float(cur_r[i]))
                fwd = 0.5 * (float(fwd_l[i]) + float(fwd_r[i]))
                phase = "flight"
            if relevant_foot == "mean":
                cur = 0.5 * (float(cur_l[i]) + float(cur_r[i]))
                fwd = 0.5 * (float(fwd_l[i]) + float(fwd_r[i]))
            terrain = terrain_names[i] if i < len(terrain_names) else "unknown"
            rec = {
                "phase": phase,
                "terrain": terrain,
                "H_attn": float(h[i]),
                "centroid_x": float(cen[i, 0]),
                "centroid_y": float(cen[i, 1]),
                "attn_mass_current_foot_roi": cur,
                "attn_mass_forward_foot_roi": fwd,
            }
            if da is not None:
                rec["delta_a_norm"] = float(da[i])
            self.records.append(rec)

    def summarize(self) -> dict[str, Any]:
        return aggregate_attn_buckets(self.records)
