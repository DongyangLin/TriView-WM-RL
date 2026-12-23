"""Contact-before-correction diagnostics. Pure torch, no simulator dependencies.

An encounter is a per-foot, spatially anchored approach window, NOT a mesh
object ID. It may span multiple swings/kicks. Missing data and unfinished
approaches are censored, never counted as successful obstacle traversals.
"""

from __future__ import annotations

import json
import math

import torch


PROTOCOL = {
    "version": "precontact_behavior_v1",
    "future_frames": 4,
    "obstacle_rise_m": 0.02,
    "approach_min_m": 0.05,
    "approach_max_m": 1.5,
    "target_change_m": 0.40,
    "target_change_height_m": 0.04,
    "pass_lateral_m": 0.20,
    "pass_height_tolerance_m": 0.02,
    "lift_height_m": 0.02,
    "lift_vz_m_s": 0.02,
    "contact_force_n": 15.0,
    "contact_target_radius_m": 0.25,
    "kick_lateral_to_vertical": 0.5,
    "kick_release_s": 0.10,
    "risk_release_s": 0.50,
    "blocked_actual_speed_m_s": 0.05,
    "blocked_reference_speed_m_s": 0.05,
    "tilt_deg": 45.0,
    "tilt_duration_s": 0.20,
    "long_horizon_s": 20.0,
    "support_grid": "3x3 sole patch x=[-.08,0,.08], y=[-.04,0,.04] m",
    "sole_offset_m": [0.035, 0.0, -0.035],
    "support_height_tolerance_m": 0.02,
    "support_fraction_min": 0.5,
    "slip_speed_m_s": 0.10,
}


class BehaviorAccumulator:
    def __init__(self, num_envs, device, dt, requested_horizon_s, future_dt_s):
        self.dt = float(dt)
        if self.dt <= 0 or not math.isfinite(self.dt):
            raise ValueError("Behavior dt must be positive and finite")
        self.protocol = dict(PROTOCOL, control_dt_s=self.dt, future_dt_s=float(future_dt_s))
        self.requested_horizon = requested_horizon_s
        self.events = [[] for _ in range(num_envs)]
        shape = (num_envs, 2)
        self.open = torch.zeros(shape, device=device, dtype=torch.bool)
        self.target = torch.zeros((*shape, 3), device=device)
        self.direction = torch.zeros((*shape, 2), device=device)
        self.start = torch.zeros(shape, device=device)
        self.first_contact = torch.full(shape, float("nan"), device=device)
        self.first_contact_clearance = torch.full_like(self.first_contact, float("nan"))
        self.lift = torch.full_like(self.first_contact, float("nan"))
        self.event_lift = torch.full_like(self.lift, float("nan"))
        self.base_z = torch.zeros(shape, device=device)
        self.base_valid = torch.zeros_like(self.open)
        self.previous_valid = torch.zeros_like(self.open)
        self.previous_contact = torch.zeros_like(self.open)
        self.kick_latched = torch.zeros_like(self.open)
        self.kick_quiet = torch.zeros(shape, device=device)
        self.kicks = torch.zeros(shape, device=device)
        self.risk_quiet = torch.zeros(shape, device=device)
        self.blocked = torch.zeros(shape, device=device)
        self.last_time = torch.zeros(shape, device=device)
        self.counts = {
            key: torch.zeros(num_envs, device=device)
            for key in (
                "valid_frames",
                "invalid_frames",
                "kick_events",
                "nonfoot_contact_frames",
                "touchdowns",
                "supported_touchdowns",
                "support_sum",
                "stance_samples",
                "slip_speed_sum",
                "slip_samples",
                "slip_frames",
                "tilt_sum_deg",
                "tilt_peak_deg",
                "tilt_exceed_frames",
                "blocked_time_s",
                "blocked_max_s",
            )
        }
        self.blocked_run = torch.zeros(num_envs, device=device)
        self.tilt_run = torch.zeros(num_envs, device=device)
        self.unstable = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def _close(self, mask, time, reason):
        # Transfer only closed encounters, not the entire rollout to CPU.
        indices = mask.nonzero().tolist()
        for env_id, foot in indices:
            contact = float(self.first_contact[env_id, foot])
            lift = float(self.event_lift[env_id, foot])
            kicks = int(self.kicks[env_id, foot])
            self.events[env_id].append(
                {
                    "event_index": len(self.events[env_id]),
                    "foot": "left" if foot == 0 else "right",
                    "target_xyz_w": self.target[env_id, foot].tolist(),
                    "start_s": float(self.start[env_id, foot]),
                    "end_s": float(time[env_id, foot]),
                    "end_reason": reason,
                    "passed": int(reason == "passed"),
                    "censored": int(reason != "passed"),
                    "kick_count": kicks,
                    "repeat_kick_count": max(kicks - 1, 0),
                    "first_contact_s": contact if math.isfinite(contact) else None,
                    "lift_onset_s": lift if math.isfinite(lift) else None,
                    "lift_before_contact_s": (
                        contact - lift if math.isfinite(contact) and math.isfinite(lift) else None
                    ),
                    "clearance_at_first_contact_m": (
                        float(self.first_contact_clearance[env_id, foot]) if math.isfinite(contact) else None
                    ),
                    "blocked_time_s": float(self.blocked[env_id, foot]),
                }
            )
        self.open &= ~mask

    @torch.no_grad()
    def observe(
        self,
        *,
        time_s,
        active,
        sole,
        foot_velocity,
        forces,
        candidate,
        obstacle_rise,
        support,
        tilt_deg,
        nonfoot_contact,
        root_speed,
        reference_speed,
        seed=False,
    ):
        """Inputs use fixed left/right order; candidate and sole are world XYZ."""
        p = self.protocol
        time = time_s[:, None].expand_as(self.start)
        finite = (
            torch.isfinite(sole).all(-1)
            & torch.isfinite(foot_velocity).all(-1)
            & torch.isfinite(forces).all(-1)
            & torch.isfinite(candidate).all(-1)
            & torch.isfinite(obstacle_rise)
            & torch.isfinite(support)
        )
        env_finite = (
            finite.all(-1)
            & torch.isfinite(tilt_deg)
            & torch.isfinite(root_speed)
            & torch.isfinite(reference_speed)
            & torch.isfinite(nonfoot_contact.float())
        )
        valid_env = active & env_finite
        valid = valid_env[:, None].expand_as(self.open)
        self._close(self.open & ~valid, self.last_time, "invalid_or_inactive")
        fz = forces[..., 2].abs()
        lateral = forces[..., :2].norm(dim=-1)
        kick = (lateral > p["contact_force_n"]) & (lateral > p["kick_lateral_to_vertical"] * fz) & valid
        contact = (fz > p["contact_force_n"]) & valid
        # Require sustained release, so one persistent scrape is one event.
        self.kick_quiet = torch.where(valid & ~kick, self.kick_quiet + self.dt, 0.0)
        self.kick_latched &= valid & (self.kick_quiet < p["kick_release_s"])
        onset = kick & ~self.kick_latched & self.previous_valid
        self.kick_latched |= kick

        supported = contact & ~kick & (support >= p["support_fraction_min"])
        self.base_z = torch.where(supported, sole[..., 2], self.base_z)
        self.base_valid = (self.base_valid | supported) & valid
        self.lift = torch.where(supported | ~valid, float("nan"), self.lift)
        lift_now = (
            valid
            & self.base_valid
            & torch.isnan(self.lift)
            & (sole[..., 2] - self.base_z >= p["lift_height_m"])
            & (foot_velocity[..., 2] > p["lift_vz_m_s"])
        )
        self.lift = torch.where(lift_now, time, self.lift)

        distance = (candidate[..., :2] - sole[..., :2]).norm(dim=-1)
        risk = (
            valid
            & (obstacle_rise > p["obstacle_rise_m"])
            & (distance >= p["approach_min_m"])
            & (distance <= p["approach_max_m"])
        )
        if seed:
            # No impact/touchdown counted for contacts already present at reset.
            self.previous_contact = contact
            self.previous_valid = valid
            self.last_time = time.clone()
            return

        # A materially different target closes an unfinished encounter as censored.
        changed = (
            risk
            & self.open
            & (
                ((candidate[..., :2] - self.target[..., :2]).norm(dim=-1) > p["target_change_m"])
                | ((candidate[..., 2] - self.target[..., 2]).abs() > p["target_change_height_m"])
            )
        )
        self._close(changed, time, "target_changed")
        begin = risk & ~self.open
        self.target = torch.where(begin[..., None], candidate, self.target)
        direction = (candidate[..., :2] - sole[..., :2]) / distance.clamp_min(1e-6)[..., None]
        self.direction = torch.where(begin[..., None], direction, self.direction)
        self.start = torch.where(begin, time, self.start)
        for name in ("first_contact", "first_contact_clearance", "event_lift"):
            setattr(self, name, torch.where(begin, float("nan"), getattr(self, name)))
        for name in ("kicks", "blocked", "risk_quiet"):
            setattr(self, name, torch.where(begin, 0.0, getattr(self, name)))
        self.open |= begin
        self.event_lift = torch.where(
            self.open & torch.isnan(self.event_lift) & torch.isfinite(self.lift), self.lift, self.event_lift
        )
        touchdown = contact & ~self.previous_contact & self.previous_valid
        # First obstacle contact also includes a clean landing on the target,
        # not just a lateral impact; otherwise anticipation is failure-only.
        target_touchdown = (
            touchdown
            & ((sole[..., :2] - self.target[..., :2]).norm(dim=-1) <= p["contact_target_radius_m"])
            & (sole[..., 2] >= self.target[..., 2] - p["pass_height_tolerance_m"])
        )
        first = self.open & (onset | target_touchdown) & torch.isnan(self.first_contact)
        self.first_contact = torch.where(first, time, self.first_contact)
        self.first_contact_clearance = torch.where(
            first, sole[..., 2] - self.target[..., 2], self.first_contact_clearance
        )
        self.kicks += (self.open & onset).float()
        blocked_env = (
            valid_env
            & self.open.any(-1)
            & (root_speed < p["blocked_actual_speed_m_s"])
            & (reference_speed > p["blocked_reference_speed_m_s"])
        )
        self.blocked += (self.open & blocked_env[:, None]).float() * self.dt
        self.blocked_run = torch.where(blocked_env, self.blocked_run + self.dt, 0.0)
        self.counts["blocked_max_s"] = torch.maximum(self.counts["blocked_max_s"], self.blocked_run)
        self.counts["blocked_time_s"] += blocked_env.float() * self.dt

        relative = sole[..., :2] - self.target[..., :2]
        along = (relative * self.direction).sum(-1)
        across = (relative - along[..., None] * self.direction).norm(dim=-1)
        passed = (
            self.open
            & valid
            & (along >= 0.0)
            & (across <= p["pass_lateral_m"])
            & (sole[..., 2] >= self.target[..., 2] - p["pass_height_tolerance_m"])
        )
        self._close(passed, time, "passed")
        self.risk_quiet = torch.where(self.open & ~risk, self.risk_quiet + self.dt, 0.0)
        self._close(self.open & (self.risk_quiet >= p["risk_release_s"]), time, "risk_lost")

        slip = foot_velocity[..., :2].norm(dim=-1)
        tilt_high = valid_env & (tilt_deg > p["tilt_deg"])
        self.tilt_run = torch.where(tilt_high, self.tilt_run + self.dt, 0.0)
        self.unstable |= self.tilt_run >= p["tilt_duration_s"]
        values = {
            "valid_frames": valid_env.float(),
            "invalid_frames": (active & ~env_finite).float(),
            "kick_events": onset.sum(-1),
            "nonfoot_contact_frames": (valid_env & nonfoot_contact.bool()).float(),
            "touchdowns": touchdown.sum(-1),
            "supported_touchdowns": (touchdown & (support >= p["support_fraction_min"])).sum(-1),
            "stance_samples": contact.sum(-1),
            "support_sum": torch.where(contact, support, 0.0).sum(-1),
            "slip_speed_sum": torch.where(contact, slip, 0.0).sum(-1),
            "slip_samples": contact.sum(-1),
            "slip_frames": (contact & (slip > p["slip_speed_m_s"])).sum(-1),
            "tilt_sum_deg": torch.where(valid_env, tilt_deg, 0.0),
            "tilt_exceed_frames": tilt_high.float(),
        }
        for key, value in values.items():
            self.counts[key] += value
        self.counts["tilt_peak_deg"] = torch.maximum(
            self.counts["tilt_peak_deg"], torch.where(valid_env, tilt_deg, 0.0)
        )
        self.previous_valid = valid
        self.previous_contact = contact
        self.last_time = torch.where(valid, time, self.last_time)

    def finish(self):
        self._close(self.open.clone(), self.last_time, "episode_end")

    def row(self, env_id, *, terrain_success, term_names, episode_steps):
        i = int(env_id)
        counts = {k: float(v[i]) for k, v in self.counts.items()}
        events = self.events[i]
        contacted = [e for e in events if e["first_contact_s"] is not None]
        paired = [e for e in contacted if e["lift_before_contact_s"] is not None]
        positive = [e for e in paired if e["lift_before_contact_s"] > 0]
        passed = [e for e in events if e["passed"]]
        # Do not label every hard termination as a fall (e.g. joint limits).
        unstable_term = any(
            n in {"bad_orientation", "anchor_ori", "base_height", "root_height", "fall"} or "fallen" in n
            for n in term_names
        )
        unstable = bool(self.unstable[i]) or unstable_term
        valid = counts["valid_frames"] > 0
        complete = valid and counts["invalid_frames"] == 0

        def ratio(a, b):
            return a / b if b > 0 else float("nan")

        row = {
            "behavior_protocol": json.dumps(self.protocol, sort_keys=True),
            "behavior_valid": int(valid),
            "behavior_complete": int(complete),
            "behavior_requested_horizon_s": float(self.requested_horizon[i]),
            "behavior_exposure_s": counts["valid_frames"] * self.dt,
            "behavior_excluded_steps": max(0, int(episode_steps - counts["valid_frames"])),
            "behavior_events_json": json.dumps(events, allow_nan=False),
        }
        row.update({"behavior_" + k: v for k, v in counts.items()})
        row.update(
            {
                "behavior_collision_free_success": (
                    int(
                        terrain_success
                        and counts["kick_events"] == 0
                        and counts["nonfoot_contact_frames"] == 0
                    )
                    if complete
                    else float("nan")
                ),
                "behavior_encounters": len(events),
                "behavior_passed_encounters": len(passed),
                "behavior_censored_encounters": sum(e["censored"] for e in events),
                "behavior_collision_free_passed_encounters": sum(e["kick_count"] == 0 for e in passed),
                "behavior_contacted_encounters": len(contacted),
                "behavior_paired_lift_contacts": len(paired),
                "behavior_precontact_lift_count": len(positive),
                "behavior_lift_lead_sum_s": sum(e["lift_before_contact_s"] for e in paired),
                "behavior_lift_lead_mean_s": ratio(
                    sum(e["lift_before_contact_s"] for e in paired), len(paired)
                ),
                "behavior_repeat_kicks": sum(e["repeat_kick_count"] for e in events),
                "behavior_touchdown_support_ratio": ratio(
                    counts["supported_touchdowns"], counts["touchdowns"]
                ),
                "behavior_slip_mean_m_s": ratio(counts["slip_speed_sum"], counts["slip_samples"]),
                "behavior_tilt_mean_deg": ratio(counts["tilt_sum_deg"], counts["valid_frames"]),
                "behavior_instability_proxy": int(unstable) if valid or unstable_term else float("nan"),
                "behavior_instability_termination": int(unstable_term),
                "behavior_long_horizon_eligible": int(
                    float(self.requested_horizon[i]) >= PROTOCOL["long_horizon_s"] - 1e-6
                ),
            }
        )
        return row
