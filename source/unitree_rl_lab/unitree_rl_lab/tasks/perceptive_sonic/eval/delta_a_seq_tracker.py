"""Vectorized per-episode Δa sequence consistency for Teacher eval.

Tracks complete contact→flight→TD events and reduces them to episode means.
No Isaac imports.
"""

from __future__ import annotations

from typing import Any

import torch

from unitree_rl_lab.tasks.perceptive_sonic.mdp.contact_predictor_math import (
    RHO_UNSAFE_THRESHOLD,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.delta_a_sequence_consistency import (
    EPS,
    UNSAFE_Z_MEAN,
)

MIN_EVENT_STEPS = 4
MIN_AIR_S = 0.08


def _nanmean_acc(sum_v: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.full_like(sum_v, float("nan"))
    ok = count > 0
    out[ok] = sum_v[ok] / count[ok].to(dtype=sum_v.dtype)
    return out


class DeltaASeqTracker:
    """Running flight stats per (env, foot), folded into episode means at TD."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        *,
        ipsi_left: list[int],
        ipsi_right: list[int],
        min_steps: int = MIN_EVENT_STEPS,
        min_air_s: float = MIN_AIR_S,
    ) -> None:
        self.n = int(num_envs)
        self.device = device
        self.min_steps = int(min_steps)
        self.min_air_s = float(min_air_s)
        self.left = torch.tensor(ipsi_left, device=device, dtype=torch.long)
        self.right = torch.tensor(ipsi_right, device=device, dtype=torch.long)

        def z(*shape, val=0.0, dtype=torch.float32):
            return torch.full(shape, val, device=device, dtype=dtype)

        def b(*shape):
            return torch.zeros(*shape, device=device, dtype=torch.bool)

        self.open = b(self.n, 2)
        self.T = z(self.n, 2, dtype=torch.long)
        self.sum_dp = z(self.n, 2, 3)
        self.sum_abs_dp = z(self.n, 2)
        self.sum_abs_dp_xy = z(self.n, 2)
        self.sum_dp_xy = z(self.n, 2, 2)
        self.last_da = z(self.n, 2, 6)
        self.has_last_da = b(self.n, 2)
        self.sum_c1 = z(self.n, 2)
        self.n_c1 = z(self.n, 2)
        self.n_c1_neg = z(self.n, 2)
        self.last_dpx = z(self.n, 2)
        self.has_last_dpx = b(self.n, 2)
        self.n_xflip = z(self.n, 2)
        self.n_xpair = z(self.n, 2)
        self.n_dpx_pos = z(self.n, 2)
        self.n_dpx_nz = z(self.n, 2)
        self.n_dpz_pos = z(self.n, 2)
        self.n_dpz_nz = z(self.n, 2)
        self.sum_da_norm = z(self.n, 2)
        self.sum_rho = z(self.n, 2)
        self.sum_zsig = z(self.n, 2)
        self.p_sonic_last = z(self.n, 2, 3)

        self.n_events = z(self.n, dtype=torch.long)
        self.n_unsafe = z(self.n, dtype=torch.long)
        self.ep_sum_c1 = z(self.n)
        self.ep_sum_c1_neg = z(self.n)
        self.ep_sum_r = z(self.n)
        self.ep_sum_r_xy = z(self.n)
        self.ep_sum_xflip = z(self.n)
        self.ep_sum_dpx_pos = z(self.n)
        self.ep_sum_dpz_pos = z(self.n)
        self.ep_sum_da = z(self.n)
        self.ep_sum_cos_gap = z(self.n)
        self.ep_n_cos_gap = z(self.n)

    def _ipsi(self, da29: torch.Tensor) -> torch.Tensor:
        left = da29.index_select(-1, self.left)
        right = da29.index_select(-1, self.right)
        return torch.stack((left, right), dim=1)

    def _reset_open(self, mask: torch.Tensor) -> None:
        self.T[mask] = 0
        self.sum_dp[mask] = 0.0
        self.sum_abs_dp[mask] = 0.0
        self.sum_abs_dp_xy[mask] = 0.0
        self.sum_dp_xy[mask] = 0.0
        self.last_da[mask] = 0.0
        self.has_last_da[mask] = False
        self.sum_c1[mask] = 0.0
        self.n_c1[mask] = 0.0
        self.n_c1_neg[mask] = 0.0
        self.last_dpx[mask] = 0.0
        self.has_last_dpx[mask] = False
        self.n_xflip[mask] = 0.0
        self.n_xpair[mask] = 0.0
        self.n_dpx_pos[mask] = 0.0
        self.n_dpx_nz[mask] = 0.0
        self.n_dpz_pos[mask] = 0.0
        self.n_dpz_nz[mask] = 0.0
        self.sum_da_norm[mask] = 0.0
        self.sum_rho[mask] = 0.0
        self.sum_zsig[mask] = 0.0
        self.p_sonic_last[mask] = 0.0

    def observe_command(
        self,
        *,
        da29: torch.Tensor,
        dp_cmd: torch.Tensor,
        p_sonic: torch.Tensor,
        contact: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        """Call before ``env.step`` with pre-step contact."""
        air = (~contact) & active[:, None]
        start = air & (~self.open)
        if bool(start.any()):
            self._reset_open(start)
        self.open = self.open | start
        use = air & self.open
        if not bool(use.any()):
            return
        da = self._ipsi(da29)
        da_n = torch.linalg.vector_norm(da, dim=-1)
        prev = self.last_da
        has = self.has_last_da & use
        if bool(has.any()):
            c = (prev * da).sum(dim=-1) / (torch.linalg.vector_norm(prev, dim=-1) * da_n).clamp_min(
                EPS
            )
            finite = (
                has
                & torch.isfinite(c)
                & (da_n > EPS)
                & (torch.linalg.vector_norm(prev, dim=-1) > EPS)
            )
            self.sum_c1 = torch.where(finite, self.sum_c1 + c, self.sum_c1)
            self.n_c1 = torch.where(finite, self.n_c1 + 1.0, self.n_c1)
            self.n_c1_neg = torch.where(finite & (c < 0.0), self.n_c1_neg + 1.0, self.n_c1_neg)
        self.last_da = torch.where(use.unsqueeze(-1), da, self.last_da)
        self.has_last_da = self.has_last_da | use

        dpx = dp_cmd[..., 0]
        dpz = dp_cmd[..., 2]
        if bool((self.has_last_dpx & use).any()):
            both = use & self.has_last_dpx & (self.last_dpx.abs() > EPS) & (dpx.abs() > EPS)
            flip = both & ((self.last_dpx * dpx) < 0.0)
            self.n_xflip = torch.where(flip, self.n_xflip + 1.0, self.n_xflip)
            self.n_xpair = torch.where(both, self.n_xpair + 1.0, self.n_xpair)
        self.last_dpx = torch.where(use, dpx, self.last_dpx)
        self.has_last_dpx = self.has_last_dpx | use
        nz_x = use & (dpx.abs() > EPS)
        self.n_dpx_nz = torch.where(nz_x, self.n_dpx_nz + 1.0, self.n_dpx_nz)
        self.n_dpx_pos = torch.where(nz_x & (dpx > 0.0), self.n_dpx_pos + 1.0, self.n_dpx_pos)
        nz_z = use & (dpz.abs() > EPS)
        self.n_dpz_nz = torch.where(nz_z, self.n_dpz_nz + 1.0, self.n_dpz_nz)
        self.n_dpz_pos = torch.where(nz_z & (dpz > 0.0), self.n_dpz_pos + 1.0, self.n_dpz_pos)

        self.sum_dp = torch.where(use.unsqueeze(-1), self.sum_dp + dp_cmd, self.sum_dp)
        self.sum_dp_xy = torch.where(
            use.unsqueeze(-1), self.sum_dp_xy + dp_cmd[..., :2], self.sum_dp_xy
        )
        self.sum_abs_dp = torch.where(
            use, self.sum_abs_dp + torch.linalg.vector_norm(dp_cmd, dim=-1), self.sum_abs_dp
        )
        self.sum_abs_dp_xy = torch.where(
            use,
            self.sum_abs_dp_xy + torch.linalg.vector_norm(dp_cmd[..., :2], dim=-1),
            self.sum_abs_dp_xy,
        )
        self.sum_da_norm = torch.where(use, self.sum_da_norm + da_n, self.sum_da_norm)
        self.p_sonic_last = torch.where(use.unsqueeze(-1), p_sonic, self.p_sonic_last)
        self.T = torch.where(use, self.T + 1, self.T)

    def after_step(
        self,
        *,
        contact: torch.Tensor,
        last_air: torch.Tensor,
        rho: torch.Tensor,
        z_unsafe: torch.Tensor,
        p_actual: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        """Call after physics. ``contact`` is post-step."""
        use = self.open & active[:, None]
        if bool(use.any()):
            self.sum_rho = torch.where(use, self.sum_rho + rho, self.sum_rho)
            zsig = torch.sigmoid(z_unsafe)
            self.sum_zsig = torch.where(use, self.sum_zsig + zsig, self.sum_zsig)
        td = self.open & contact & active[:, None]
        long_ok = self.T >= int(self.min_steps)
        air_ok = last_air >= float(self.min_air_s)
        valid = td & long_ok & air_ok
        if bool(valid.any()):
            t = self.T.to(dtype=torch.float32).clamp_min(1.0)
            r = torch.linalg.vector_norm(self.sum_dp, dim=-1) / (self.sum_abs_dp + EPS)
            r_xy = torch.linalg.vector_norm(self.sum_dp_xy, dim=-1) / (self.sum_abs_dp_xy + EPS)
            c1 = _nanmean_acc(self.sum_c1, self.n_c1)
            c1_neg = _nanmean_acc(self.n_c1_neg, self.n_c1)
            xflip = _nanmean_acc(self.n_xflip, self.n_xpair)
            dpxp = _nanmean_acc(self.n_dpx_pos, self.n_dpx_nz)
            dpzp = _nanmean_acc(self.n_dpz_pos, self.n_dpz_nz)
            da_m = self.sum_da_norm / t
            rho_m = self.sum_rho / t
            z_m = self.sum_zsig / t
            unsafe = (rho_m >= float(RHO_UNSAFE_THRESHOLD)) | (z_m >= float(UNSAFE_Z_MEAN))
            gap = p_actual - self.p_sonic_last
            gap_xy = gap[..., :2]
            i_xy = self.sum_dp_xy
            cos_g = (i_xy * gap_xy).sum(-1) / (
                torch.linalg.vector_norm(i_xy, dim=-1)
                * torch.linalg.vector_norm(gap_xy, dim=-1)
            ).clamp_min(EPS)
            cos_ok = (
                torch.isfinite(cos_g)
                & (torch.linalg.vector_norm(i_xy, dim=-1) > EPS)
                & (torch.linalg.vector_norm(gap_xy, dim=-1) > EPS)
            )

            for foot in (0, 1):
                m = valid[:, foot]
                if not bool(m.any()):
                    continue
                self.n_events[m] += 1
                self.n_unsafe[m] += unsafe[m, foot].to(dtype=torch.long)
                self.ep_sum_c1[m] += torch.nan_to_num(c1[m, foot], nan=0.0)
                self.ep_sum_c1_neg[m] += torch.nan_to_num(c1_neg[m, foot], nan=0.0)
                self.ep_sum_r[m] += r[m, foot]
                self.ep_sum_r_xy[m] += r_xy[m, foot]
                self.ep_sum_xflip[m] += torch.nan_to_num(xflip[m, foot], nan=0.0)
                self.ep_sum_dpx_pos[m] += torch.nan_to_num(dpxp[m, foot], nan=0.0)
                self.ep_sum_dpz_pos[m] += torch.nan_to_num(dpzp[m, foot], nan=0.0)
                self.ep_sum_da[m] += da_m[m, foot]
                gok = m & cos_ok[:, foot]
                self.ep_sum_cos_gap[gok] += cos_g[gok, foot]
                self.ep_n_cos_gap[gok] += 1.0
            self._reset_open(valid)
        self.open = self.open & (~contact) & active[:, None]

    def episode_fields(self, env_i: int) -> dict[str, Any]:
        i = int(env_i)
        n = int(self.n_events[i].item())
        nf = float(max(n, 1))

        def _m(acc: torch.Tensor) -> float:
            if n <= 0:
                return float("nan")
            return float(acc[i].item()) / nf

        n_gap = float(self.ep_n_cos_gap[i].item())
        return {
            "seq_n_events": n,
            "seq_n_unsafe": int(self.n_unsafe[i].item()),
            "seq_unsafe_frac": float(self.n_unsafe[i].item()) / nf if n else float("nan"),
            "seq_mean_C1_ipsi": _m(self.ep_sum_c1),
            "seq_mean_C1_neg_frac": _m(self.ep_sum_c1_neg),
            "seq_mean_R_coherence": _m(self.ep_sum_r),
            "seq_mean_R_coherence_xy": _m(self.ep_sum_r_xy),
            "seq_mean_x_sign_flip": _m(self.ep_sum_xflip),
            "seq_mean_frac_dpx_pos": _m(self.ep_sum_dpx_pos),
            "seq_mean_frac_dpz_pos": _m(self.ep_sum_dpz_pos),
            "seq_mean_abs_da_ipsi": _m(self.ep_sum_da),
            "seq_mean_cos_I_gap_xy": float(self.ep_sum_cos_gap[i].item()) / n_gap
            if n_gap > 0.0
            else float("nan"),
        }
