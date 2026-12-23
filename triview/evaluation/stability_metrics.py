"""Bounded-memory reference-relative anchor stability diagnostics (no simulator imports)."""

from __future__ import annotations

import json
import math

import torch


def _rpy(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            torch.asin((2 * (w * y - z * x)).clamp(-1, 1)),
            torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ),
        -1,
    )


class AnchorStabilityAccumulator:
    """Episode moments + nonoverlapping, contiguous two-second angular-error spectra.

    Angular error is robot minus reference, rotated into instantaneous reference
    yaw axes (not Euler angle rates). Roll/pitch errors are wrapped differences
    of world ZYX Euler angles, not Euler angles of the relative quaternion.
    """

    def __init__(self, num_envs, device, dt):
        self.dt = float(dt)
        if not math.isfinite(self.dt) or self.dt <= 0 or self.dt >= 0.025:
            raise ValueError("Stability bands require a finite dt with Nyquist >20Hz")
        self.window = round(2 / self.dt)
        if not math.isclose(self.window * self.dt, 2.0, abs_tol=1e-8):
            raise ValueError("Stability spectrum requires an integral two-second window")
        self.protocol = json.dumps(
            {
                "version": "anchor_stability_v1",
                "dt_s": self.dt,
                "attitude": "wrapped robot-minus-reference world ZYX roll/pitch (rad); Euler singularities possible",
                "angular_velocity": "robot-minus-reference world omega rotated into instantaneous reference-yaw axes (rad/s); not Euler rates",
                "spectrum": "2s contiguous nonoverlapping rectangular windows; per-axis demean; one-sided rFFT Parseval mean-square; no padding",
                "bands_hz_half_open": [[0.5, 3.0], [5.0, 20.0]],
                "mask": "frame0 and valid failed prefixes included; terminal auto-reset states excluded; invalid/inactive samples break windows; partial windows discarded",
                "aggregation": "frame pooled moments; centered attitude variance within each episode (bias retained separately); spectral power pooled by complete-window count",
            },
            sort_keys=True,
        )

        def zeros(*shape):
            return torch.zeros((num_envs, *shape), device=device, dtype=torch.float64)

        self.n = zeros()
        self.invalid = zeros()
        self.rp_sum, self.rp_sq = zeros(2), zeros(2)
        self.omega_abs, self.omega_sq = zeros(3), zeros(3)
        self.windows = zeros()
        self.power = zeros(2, 3)
        self.buffer = torch.zeros(num_envs, self.window, 3, device=device)
        self.cursor = torch.zeros(num_envs, device=device, dtype=torch.long)

    @torch.no_grad()
    def observe_command(self, cmd, active):
        self.observe(
            cmd.robot_anchor_quat_w,
            cmd.anchor_quat_w,
            cmd.robot_anchor_ang_vel_w,
            cmd.anchor_ang_vel_w,
            active,
        )

    @torch.no_grad()
    def observe(self, robot_q, ref_q, robot_omega, ref_omega, active):
        active = active.bool()
        finite = (
            torch.isfinite(robot_q).all(-1)
            & torch.isfinite(ref_q).all(-1)
            & torch.isfinite(robot_omega).all(-1)
            & torch.isfinite(ref_omega).all(-1)
            & (robot_q.norm(dim=-1) > 1e-8)
            & (ref_q.norm(dim=-1) > 1e-8)
        )
        valid = active & finite
        self.invalid += (active & ~finite).double()
        self.cursor[~valid] = 0  # Never bridge a gap/reset with a spectrum window.
        ids = valid.nonzero().flatten()
        if ids.numel() == 0:
            return
        rq = robot_q[ids].double()
        fq = ref_q[ids].double()
        rq = rq / rq.norm(dim=-1, keepdim=True)
        fq = fq / fq.norm(dim=-1, keepdim=True)
        rpy, ref = _rpy(rq), _rpy(fq)
        delta = rpy[:, :2] - ref[:, :2]
        rp = torch.atan2(delta.sin(), delta.cos())
        dw = (robot_omega[ids] - ref_omega[ids]).double()
        c, s = ref[:, 2].cos(), ref[:, 2].sin()
        omega = torch.stack((c * dw[:, 0] + s * dw[:, 1], -s * dw[:, 0] + c * dw[:, 1], dw[:, 2]), -1)
        self.n[ids] += 1
        self.rp_sum[ids] += rp
        self.rp_sq[ids] += rp.square()
        self.omega_abs[ids] += omega.abs()
        self.omega_sq[ids] += omega.square()
        self.buffer[ids, self.cursor[ids]] = omega.float()
        self.cursor[ids] += 1
        ready = ids[self.cursor[ids] == self.window]
        if ready.numel():
            signal = self.buffer[ready].double()
            signal -= signal.mean(1, keepdim=True)
            power = torch.fft.rfft(signal, dim=1).abs().square() / self.window**2
            weights = torch.full((power.shape[1],), 2.0, device=power.device)
            weights[0] = 1
            if self.window % 2 == 0:
                weights[-1] = 1
            power *= weights[None, :, None]
            freq = torch.fft.rfftfreq(self.window, self.dt, device=power.device)
            for b, (lo, hi) in enumerate(((0.5, 3.0), (5.0, 20.0))):
                self.power[ready, b] += power[:, (freq >= lo) & (freq < hi)].sum(1)
            self.windows[ready] += 1
            self.cursor[ready] = 0

    def row(self, i):
        n, windows = int(self.n[i]), int(self.windows[i])
        row = {
            "stability_protocol": self.protocol,
            "stability_samples": n,
            "stability_invalid_frames": int(self.invalid[i]),
            "stability_spectral_windows": windows,
            "stability_spectral_samples": windows * self.window,
        }
        for j, axis in enumerate(("roll", "pitch")):
            total, sq = float(self.rp_sum[i, j]), float(self.rp_sq[i, j])
            row[f"stability_{axis}_sum_rad"] = total
            row[f"stability_{axis}_sq_sum_rad2"] = sq
            row[f"stability_{axis}_centered_ss_rad2"] = max(0.0, sq - total**2 / n) if n else 0.0
            row[f"stability_{axis}_centered_rms_deg"] = (
                math.sqrt(row[f"stability_{axis}_centered_ss_rad2"] / n) * 180 / math.pi
                if n
                else float("nan")
            )
        for j, axis in enumerate(("x", "y", "z")):
            row[f"stability_omega_{axis}_abs_sum"] = float(self.omega_abs[i, j])
            row[f"stability_omega_{axis}_sq_sum"] = float(self.omega_sq[i, j])
            row[f"stability_omega_{axis}_mae_rad_s"] = float(self.omega_abs[i, j]) / n if n else float("nan")
            row[f"stability_omega_{axis}_rms_rad_s"] = (
                math.sqrt(float(self.omega_sq[i, j]) / n) if n else float("nan")
            )
            for b, name in enumerate(("0p5_3", "5_20")):
                total = float(self.power[i, b, j])
                row[f"stability_omega_{axis}_band_{name}_power_sum"] = total
                row[f"stability_omega_{axis}_band_{name}_mean_square_rad2_s2"] = (
                    total / windows if windows else float("nan")
                )
        return row
