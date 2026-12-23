"""Landing-force diagnostic, including raw event records for post-hoc calibration."""

import json

import torch


class LandingAccumulator:
    def __init__(self, n, device, dt):
        self.dt = float(dt)
        self.protocol = json.dumps(
            {
                "version": "soft_landing_observed_v1",
                "dt_s": self.dt,
                "bodies": ["left_ankle_roll_link", "right_ankle_roll_link"],
                "event": "ContactSensor.compute_first_contact(step_dt); current net_forces_w; no extra 15N/min-air gate",
                "cost": "sum_feet(norm(force)*first_contact); positive, unweighted, no command gate; RewardManager would multiply weight*dt",
                "force": "world net link contact force in N, not sole pressure or physics-first-frame/peak force",
                "mask": "post-step valid active states only; terminal auto-reset states and nonfinite frames excluded",
            },
            sort_keys=True,
        )
        self.n = torch.zeros(n, device=device, dtype=torch.long)
        self.invalid = torch.zeros_like(self.n)
        self.steps = torch.zeros_like(self.n)
        self.cost_sum = torch.zeros(n, device=device, dtype=torch.float64)
        self.cost_sq = torch.zeros_like(self.cost_sum)
        self.cost_peak = torch.zeros_like(self.cost_sum)
        self.events = []
        self._rows = None

    @torch.no_grad()
    def observe(self, forces, first_contact, active, cost_fn):
        finite = torch.isfinite(forces).all(dim=(-1, -2))
        valid = active.bool() & finite
        self.invalid += (active.bool() & ~finite).long()
        self.n += valid.long()
        self.steps += active.long()
        cost = cost_fn(forces, first_contact, valid).double()
        self.cost_sum += cost
        self.cost_sq += cost.square()
        self.cost_peak = torch.maximum(self.cost_peak, cost)
        ids, feet = (first_contact.bool() & valid[:, None]).nonzero(as_tuple=True)
        if ids.numel():
            # One packed GPU→CPU transfer on finalization, not per-step/per-foot logging.
            self.events.append(
                torch.cat(
                    (
                        ids[:, None].double(),
                        feet[:, None].double(),
                        self.steps[ids, None].double() * self.dt,
                        forces[ids, feet].double(),
                    ),
                    dim=-1,
                )
            )
            self._rows = None

    def row(self, i):
        if self._rows is None:
            self._rows = [[] for _ in range(len(self.n))]
            if self.events:
                for env_id, foot, time_s, fx, fy, fz in torch.cat(self.events).cpu().tolist():
                    self._rows[int(env_id)].append([int(foot), time_s, fx, fy, fz])
        n = int(self.n[i])
        return {
            "landing_protocol": self.protocol,
            "landing_valid_frames": n,
            "landing_invalid_frames": int(self.invalid[i]),
            "landing_raw_cost_sum": float(self.cost_sum[i]),
            "landing_raw_cost_sq_sum": float(self.cost_sq[i]),
            "landing_raw_cost_peak": float(self.cost_peak[i]),
            "landing_raw_cost_mean": float(self.cost_sum[i]) / n if n else float("nan"),
            "landing_raw_cost_dt_integral": float(self.cost_sum[i]) * self.dt,
            "landing_first_contact_forces_json": json.dumps(self._rows[i]),
            "landing_first_contact_count": len(self._rows[i]),
        }
