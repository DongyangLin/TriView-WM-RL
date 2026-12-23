"""Streaming SONIC Table 4 tracking diagnostics (torch only; no simulator imports).

Matches the position math in SONIC's im_eval_callback / SMPLSim
compute_metrics_lite: MPJPE-L subtracts each trajectory's pelvis position,
without rotation/Procrustes alignment; velocity and acceleration distances
are first/second differences of WORLD positions, not joint-angle velocities.
The finite differences are per control frame, without division by dt.

Only continuous tracking diagnostics are reported. Success remains this
project's terrain-success criterion; no paper SR proxy is computed.
"""

from __future__ import annotations

import math

import torch


PROTOCOL = "sonic_table4_tracking_v2"
BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
GROUPS = {"": tuple(range(14)), "_upper": tuple(range(7, 14)), "_legs": tuple(range(1, 7))}


class SonicTrackingAccumulator:
    """One independent stream per env; invalid/inactive frames break differences."""

    def __init__(self, num_envs: int, device, dt: float):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("SONIC metric dt must be finite and positive")
        self.dt = float(dt)
        self.counts = torch.zeros(num_envs, 3, device=device, dtype=torch.long)
        self.sums = {
            f"sonic_{metric}{group}_{unit}": torch.zeros(num_envs, device=device, dtype=torch.float64)
            for group in GROUPS
            for metric, unit in (
                ("mpjpe_l", "mm"),
                ("vel_dist", "mm_per_frame"),
                ("accel_dist", "mm_per_frame2"),
            )
        }
        # Local differences supplement the paper's world-space dynamics metrics.
        for metric, unit in (("local_vel_dist", "mm_per_frame"), ("local_accel_dist", "mm_per_frame2")):
            self.sums[f"sonic_{metric}_{unit}"] = torch.zeros(num_envs, device=device, dtype=torch.float64)
        self.prev_error = torch.zeros(num_envs, 14, 3, device=device)
        self.prev_delta = torch.zeros_like(self.prev_error)
        self.prev_valid = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.prev_pair_valid = torch.zeros_like(self.prev_valid)
        self.invalid_frames = torch.zeros(num_envs, device=device, dtype=torch.long)
        self._body_ids = None

    @torch.no_grad()
    def observe_command(self, cmd, active: torch.Tensor) -> None:
        if self._body_ids is None:
            names = list(cmd.cfg.body_names)
            missing = set(BODY_NAMES) - set(names)
            if missing:
                raise ValueError(
                    f"SONIC Table 4 metrics require all 14 tracked bodies; missing {sorted(missing)}"
                )
            self._body_ids = [names.index(name) for name in BODY_NAMES]
        ids = self._body_ids
        # Raw reference with fixed episode placement (RSI/heading), not a
        # per-step robot-anchored or terrain-repaired reference.
        self.observe(
            cmd.robot_body_pos_w[:, ids],
            cmd.body_pos_w[:, ids],
            active,
        )

    @torch.no_grad()
    def observe(self, actual, reference, active) -> None:
        if actual.shape != self.prev_error.shape or reference.shape != actual.shape:
            raise ValueError("Expected actual/reference positions [num_envs, 14, 3]")
        active = active.bool()
        finite = torch.isfinite(actual).all(dim=(1, 2)) & torch.isfinite(reference).all(dim=(1, 2))
        valid = active & finite
        self.invalid_frames += (active & ~finite).long()
        pair = valid & self.prev_valid
        triple = pair & self.prev_pair_valid
        error = torch.nan_to_num(actual - reference)
        local_error = error - error[:, :1]
        delta = error - self.prev_error
        delta2 = delta - self.prev_delta
        for group, ids in GROUPS.items():
            for metric, unit, values, mask in (
                ("mpjpe_l", "mm", local_error, valid),
                ("vel_dist", "mm_per_frame", delta, pair),
                ("accel_dist", "mm_per_frame2", delta2, triple),
            ):
                value = values[:, ids].norm(dim=-1).mean(-1) * 1000.0
                self.sums[f"sonic_{metric}{group}_{unit}"] += torch.where(mask, value, 0.0).double()
        for metric, unit, values, mask in (
            ("local_vel_dist", "mm_per_frame", delta, pair),
            ("local_accel_dist", "mm_per_frame2", delta2, triple),
        ):
            value = (values - values[:, :1]).norm(dim=-1).mean(-1) * 1000.0
            self.sums[f"sonic_{metric}_{unit}"] += torch.where(mask, value, 0.0).double()
        self.counts += torch.stack((valid, pair, triple), dim=-1).long()

        self.prev_error.copy_(error)
        self.prev_delta.copy_(delta)
        self.prev_valid.copy_(valid)
        self.prev_pair_valid.copy_(pair)

    def row(self, env_id: int) -> dict:
        i = int(env_id)
        counts = self.counts[i].tolist()
        result = {
            "sonic_tracking_protocol": PROTOCOL,
            "sonic_frame_dt_s": self.dt,
            "sonic_position_samples": counts[0],
            "sonic_velocity_samples": counts[1],
            "sonic_acceleration_samples": counts[2],
            "sonic_invalid_frames": int(self.invalid_frames[i]),
        }
        for name, total in self.sums.items():
            count = counts[2 if "accel_dist" in name else 1 if "vel_dist" in name else 0]
            # SONIC im_eval_callback micro-averages all metric sums over T
            # position frames, including dynamics (whose sums have T-1/T-2
            # terms). Also expose the conventional valid-difference mean.
            result[name] = float(total[i]) / counts[0] if count else float("nan")
            if "dist" in name:
                result[name + "_valid_difference_mean"] = float(total[i]) / count if count else float("nan")
        return result
