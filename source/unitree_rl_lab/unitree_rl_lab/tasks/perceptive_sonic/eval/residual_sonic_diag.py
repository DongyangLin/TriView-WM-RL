"""Teacher residual / SONIC-offset diagnostics for eval episodes.

``mean_delta_a_norm`` must not depend on ``control_intent`` being present in the
flattened actor obs. PosTrack Teacher dumps omit ``control_intent`` from
``perceptive_obs_groups``, so the older intent-gated audit always wrote zeros
on flat / slow / formal batched schedules alike.
"""

from __future__ import annotations

from typing import Sequence

import torch


# G1-29 Isaac articulation / JointPositionAction order (left, right).
_HIP_PITCH = ("left_hip_pitch_joint", "right_hip_pitch_joint")
_KNEE = ("left_knee_joint", "right_knee_joint")
_ANKLE_PITCH = ("left_ankle_pitch_joint", "right_ankle_pitch_joint")


def _indices(joint_names: Sequence[str], wanted: Sequence[str]) -> list[int]:
    name_to_i = {str(n): i for i, n in enumerate(joint_names)}
    missing = [n for n in wanted if n not in name_to_i]
    if missing:
        raise KeyError(f"joint names missing from action order: {missing}")
    return [name_to_i[n] for n in wanted]


class ResidualSonicDiagAccumulator:
    """Per-episode residual magnitude + Teacher−SONIC joint / sole offsets."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        *,
        joint_names: Sequence[str] | None = None,
    ):
        self.n = torch.zeros(num_envs, device=device)
        self.sum_delta_a = torch.zeros(num_envs, device=device)
        self.sum_delta_a2 = torch.zeros(num_envs, device=device)
        self.sum_joint_l2 = torch.zeros(num_envs, device=device)
        self.sum_abs_hip_pitch = torch.zeros(num_envs, device=device)
        self.sum_abs_knee = torch.zeros(num_envs, device=device)
        self.sum_abs_ankle_pitch = torch.zeros(num_envs, device=device)
        self.sum_abs_sole_z = torch.zeros(num_envs, device=device)
        self.sum_abs_sole_xy = torch.zeros(num_envs, device=device)
        self.sole_n = torch.zeros(num_envs, device=device)
        self._hip_idx: list[int] | None = None
        self._knee_idx: list[int] | None = None
        self._ankle_idx: list[int] | None = None
        if joint_names is not None:
            self.set_joint_names(joint_names)

    def set_joint_names(self, joint_names: Sequence[str]) -> None:
        self._hip_idx = _indices(joint_names, _HIP_PITCH)
        self._knee_idx = _indices(joint_names, _KNEE)
        self._ankle_idx = _indices(joint_names, _ANKLE_PITCH)

    @torch.no_grad()
    def observe(
        self,
        *,
        residual: torch.Tensor | None,
        a_sonic: torch.Tensor | None,
        a_teacher: torch.Tensor | None,
        active: torch.Tensor,
        sole_sonic: torch.Tensor | None = None,
        sole_teacher: torch.Tensor | None = None,
    ) -> None:
        """Accumulate one control step.

        ``residual`` is policy Δa (active dims or full). ``a_sonic`` / ``a_teacher``
        are joint-space commands (same dim). Optional sole tensors are
        root-local ``(N, 2, 3)`` from FK.
        """
        mask = active.to(dtype=torch.bool)
        if not bool(mask.any()):
            return
        self.n += mask.to(self.n.dtype)

        if torch.is_tensor(residual) and residual.ndim == 2:
            y = torch.linalg.vector_norm(residual, dim=-1)
            self.sum_delta_a += torch.where(mask, y, torch.zeros_like(y))
            self.sum_delta_a2 += torch.where(mask, y.square(), torch.zeros_like(y))

        if (
            torch.is_tensor(a_sonic)
            and torch.is_tensor(a_teacher)
            and a_sonic.ndim == 2
            and a_teacher.shape == a_sonic.shape
        ):
            dq = a_teacher - a_sonic
            jl2 = torch.linalg.vector_norm(dq, dim=-1)
            self.sum_joint_l2 += torch.where(mask, jl2, torch.zeros_like(jl2))
            if self._hip_idx is not None:
                hip = dq[:, self._hip_idx].abs().mean(dim=-1)
                knee = dq[:, self._knee_idx].abs().mean(dim=-1)
                ankle = dq[:, self._ankle_idx].abs().mean(dim=-1)
                self.sum_abs_hip_pitch += torch.where(mask, hip, torch.zeros_like(hip))
                self.sum_abs_knee += torch.where(mask, knee, torch.zeros_like(knee))
                self.sum_abs_ankle_pitch += torch.where(
                    mask, ankle, torch.zeros_like(ankle)
                )

        if (
            torch.is_tensor(sole_sonic)
            and torch.is_tensor(sole_teacher)
            and sole_sonic.ndim == 3
            and sole_teacher.shape == sole_sonic.shape
        ):
            d = sole_teacher - sole_sonic
            dz = d[..., 2].abs().mean(dim=-1)
            dxy = torch.linalg.vector_norm(d[..., :2], dim=-1).mean(dim=-1)
            self.sole_n += mask.to(self.sole_n.dtype)
            self.sum_abs_sole_z += torch.where(mask, dz, torch.zeros_like(dz))
            self.sum_abs_sole_xy += torch.where(mask, dxy, torch.zeros_like(dxy))

    def episode_fields(self, env_id: int) -> dict[str, float]:
        n = self.n[env_id]
        n_safe = n.clamp_min(1.0)
        mean_da = self.sum_delta_a[env_id] / n_safe
        var_da = (self.sum_delta_a2[env_id] / n_safe - mean_da.square()).clamp_min(0.0)
        sn = self.sole_n[env_id]
        sn_safe = sn.clamp_min(1.0)
        # Emit NaN when never observed so aggregate ignores empty audits.
        if float(n.item()) <= 0.0:
            nan = float("nan")
            return {
                "mean_delta_a_norm": nan,
                "std_delta_a_norm": nan,
                "mean_joint_offset_from_sonic_l2": nan,
                "mean_abs_hip_pitch_offset_from_sonic": nan,
                "mean_abs_knee_offset_from_sonic": nan,
                "mean_abs_ankle_pitch_offset_from_sonic": nan,
                "mean_abs_sole_z_offset_from_sonic": nan,
                "mean_abs_sole_xy_offset_from_sonic": nan,
                "residual_diag_steps": 0.0,
                "sonic_sole_diag_steps": 0.0,
            }
        sole_nan = float(sn.item()) <= 0.0
        joint_named = self._hip_idx is not None
        named_nan = float("nan")
        return {
            "mean_delta_a_norm": float(mean_da.item()),
            "std_delta_a_norm": float(var_da.sqrt().item()),
            "mean_joint_offset_from_sonic_l2": float(
                (self.sum_joint_l2[env_id] / n_safe).item()
            ),
            "mean_abs_hip_pitch_offset_from_sonic": (
                named_nan
                if not joint_named
                else float((self.sum_abs_hip_pitch[env_id] / n_safe).item())
            ),
            "mean_abs_knee_offset_from_sonic": (
                named_nan
                if not joint_named
                else float((self.sum_abs_knee[env_id] / n_safe).item())
            ),
            "mean_abs_ankle_pitch_offset_from_sonic": (
                named_nan
                if not joint_named
                else float((self.sum_abs_ankle_pitch[env_id] / n_safe).item())
            ),
            "mean_abs_sole_z_offset_from_sonic": (
                float("nan")
                if sole_nan
                else float((self.sum_abs_sole_z[env_id] / sn_safe).item())
            ),
            "mean_abs_sole_xy_offset_from_sonic": (
                float("nan")
                if sole_nan
                else float((self.sum_abs_sole_xy[env_id] / sn_safe).item())
            ),
            "residual_diag_steps": float(n.item()),
            "sonic_sole_diag_steps": float(sn.item()),
        }
