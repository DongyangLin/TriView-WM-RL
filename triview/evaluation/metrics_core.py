"""Per-step metric accumulation for fixed Newton episodes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from triview.sim.backend.rotations import quat_apply, quat_inv

from .schedule import motion_category
from .sonic_metrics import SonicTrackingAccumulator
from .stability_metrics import AnchorStabilityAccumulator
from .landing_metrics import LandingAccumulator
from .contact_event_metrics import ContactEventAccumulator
from triview.sim.motion.path import body_pos_relative_robot_anchored
from triview.sim.rewards import tracking_errors as alr
from triview.sim.rewards.kernels import gated_sum


def soft_landing_cost(
    forces: torch.Tensor, first_contact: torch.Tensor, active: torch.Tensor | None = None
) -> torch.Tensor:
    """Sum force norms over selected first-contact bodies; no dt/weight/normalization.

    Nonfinite contact forces are excluded, not multiplied by a zero mask.
    Diagnostic callers must separately report invalid-frame coverage.
    """
    valid = torch.isfinite(forces).all(-1) & first_contact.bool()
    if active is not None:
        valid &= active.bool().unsqueeze(-1)
    safe = torch.where(valid.unsqueeze(-1), forces, torch.zeros_like(forces))
    return safe.norm(dim=-1).sum(-1)


_FOOT = ["left_ankle_roll_link", "right_ankle_roll_link"]
_UPPER = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "right_hip_roll_link",
    "right_knee_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]
_VR_UPPER = ["torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]


@dataclass
class EpisodeMetricAccumulator:
    """Vectorized running stats for a batch of parallel episodes."""

    num_envs: int
    device: torch.device
    dt: float
    # Success thresholds (user-facing defaults).
    progress_success: float = 0.75
    stall_speed_eps: float = 0.05  # m/s root XY
    stall_ref_speed_min: float = 0.15  # m/s ref arc-speed
    stall_max_s: float = 1.0
    clearance_safe: float = 0.05
    clearance_severe: float = 0.02
    min_ref_travel: float = 0.25

    # Internal state
    steps: torch.Tensor = field(init=False)
    alive: torch.Tensor = field(init=False)
    hard_fail: torch.Tensor = field(init=False)
    timeout: torch.Tensor = field(init=False)
    term_anchor_ori: torch.Tensor = field(init=False)
    term_other: torch.Tensor = field(init=False)
    term_hits: dict[str, torch.Tensor] = field(init=False)

    stall_mask_now: torch.Tensor = field(init=False)
    stall_run: torch.Tensor = field(init=False)
    stall_max_run: torch.Tensor = field(init=False)
    stall_steps: torch.Tensor = field(init=False)
    stall_ever: torch.Tensor = field(init=False)
    time_to_first_stall: torch.Tensor = field(init=False)

    # Path
    s_proj: torch.Tensor = field(init=False)
    s_target: torch.Tensor = field(init=False)
    d_lat: torch.Tensor = field(init=False)
    lag_sum: torch.Tensor = field(init=False)
    along_error_sum: torch.Tensor = field(init=False)
    lag_max: torch.Tensor = field(init=False)
    d_lat_sum: torch.Tensor = field(init=False)
    ds_proj_sum: torch.Tensor = field(init=False)
    ds_ref_sum: torch.Tensor = field(init=False)
    path_len_ref: torch.Tensor = field(init=False)
    completion_step: torch.Tensor = field(init=False)
    prev_s_proj: torch.Tensor = field(init=False)
    prev_s_target: torch.Tensor = field(init=False)

    # Tracking sums
    track_n: torch.Tensor = field(init=False)
    sum_anchor_xy: torch.Tensor = field(init=False)
    sum_anchor_ori: torch.Tensor = field(init=False)
    sum_anchor_yaw: torch.Tensor = field(init=False)
    sum_root_linvel: torch.Tensor = field(init=False)
    sum_root_angvel: torch.Tensor = field(init=False)
    sum_upper_pos: torch.Tensor = field(init=False)
    sum_upper_ori: torch.Tensor = field(init=False)
    sum_vr_upper: torch.Tensor = field(init=False)
    sum_body_linvel: torch.Tensor = field(init=False)
    sum_body_angvel: torch.Tensor = field(init=False)
    sum_foot_xy: torch.Tensor = field(init=False)
    sum_foot_z: torch.Tensor = field(init=False)
    sum_foot_ori: torch.Tensor = field(init=False)
    tracking_valid: torch.Tensor = field(init=False)

    # Terrain adaptation
    sum_support: torch.Tensor = field(init=False)
    sum_clear_under: torch.Tensor = field(init=False)
    sum_clear_severe: torch.Tensor = field(init=False)
    sum_slip: torch.Tensor = field(init=False)
    sum_impact: torch.Tensor = field(init=False)
    sum_undesired: torch.Tensor = field(init=False)
    contact_force_peak: torch.Tensor = field(init=False)
    contact_impulse: torch.Tensor = field(init=False)
    adaptation_valid: torch.Tensor = field(init=False)
    support_samples: torch.Tensor = field(init=False)
    touchdown_samples: torch.Tensor = field(init=False)
    touchdown_supported: torch.Tensor = field(init=False)
    single_support_steps: torch.Tensor = field(init=False)
    double_support_steps: torch.Tensor = field(init=False)
    edge_contact_samples: torch.Tensor = field(init=False)
    edge_margin_touchdown_events: torch.Tensor = field(init=False)
    edge_margin_metrics_available: bool = field(init=False, default=False)
    swing_samples: torch.Tensor = field(init=False)
    swing_collision_count: torch.Tensor = field(init=False)
    min_swing_clearance: torch.Tensor = field(init=False)
    slip_speed_sum: torch.Tensor = field(init=False)
    slip_samples: torch.Tensor = field(init=False)
    slip_event_count: torch.Tensor = field(init=False)
    touchdown_vz_sum: torch.Tensor = field(init=False)
    sonic: SonicTrackingAccumulator = field(init=False)
    stability: AnchorStabilityAccumulator = field(init=False)
    landing: LandingAccumulator = field(init=False)
    contact_events: ContactEventAccumulator = field(init=False)

    def __post_init__(self) -> None:
        n, d = self.num_envs, self.device
        z = lambda: torch.zeros(n, device=d)
        b = lambda: torch.zeros(n, device=d, dtype=torch.bool)
        self.steps = z()
        self.alive = torch.ones(n, device=d, dtype=torch.bool)
        self.hard_fail = b()
        self.timeout = b()
        self.term_anchor_ori = b()
        self.term_other = b()
        self.term_hits = {}
        self.stall_mask_now = b()
        self.stall_run = z()
        self.stall_max_run = z()
        self.stall_steps = z()
        self.stall_ever = b()
        self.time_to_first_stall = torch.full((n,), float("nan"), device=d)
        self.s_proj = z()
        self.s_target = z()
        self.d_lat = z()
        self.lag_sum = z()
        self.along_error_sum = z()
        self.lag_max = z()
        self.d_lat_sum = z()
        self.ds_proj_sum = z()
        self.ds_ref_sum = z()
        self.path_len_ref = z()
        self.completion_step = torch.full((n,), float("nan"), device=d)
        self.prev_s_proj = z()
        self.prev_s_target = z()
        self.track_n = z()
        self.sum_anchor_xy = z()
        self.sum_anchor_ori = z()
        self.sum_anchor_yaw = z()
        self.sum_root_linvel = z()
        self.sum_root_angvel = z()
        self.sum_upper_pos = z()
        self.sum_upper_ori = z()
        self.sum_vr_upper = z()
        self.sum_body_linvel = z()
        self.sum_body_angvel = z()
        self.sum_foot_xy = z()
        self.sum_foot_z = z()
        self.sum_foot_ori = z()
        self.tracking_valid = b()
        self.sum_support = z()
        self.sum_clear_under = z()
        self.sum_clear_severe = z()
        self.sum_slip = z()
        self.sum_impact = z()
        self.sum_undesired = z()
        self.contact_force_peak = z()
        self.contact_impulse = z()
        self.adaptation_valid = b()
        self.support_samples = z()
        self.touchdown_samples = z()
        self.touchdown_supported = z()
        self.single_support_steps = z()
        self.double_support_steps = z()
        self.edge_contact_samples = z()
        self.edge_margin_touchdown_events = z()
        self.swing_samples = z()
        self.swing_collision_count = z()
        self.min_swing_clearance = torch.full((n,), float("inf"), device=d)
        self.slip_speed_sum = z()
        self.slip_samples = z()
        self.slip_event_count = z()
        self.touchdown_vz_sum = z()
        self.sonic = SonicTrackingAccumulator(n, d, self.dt)
        self.stability = AnchorStabilityAccumulator(n, d, self.dt)
        self.landing = LandingAccumulator(n, d, self.dt)
        self.contact_events = ContactEventAccumulator(self.dt)

    @torch.no_grad()
    def initialize_path_state(self, cmd, *, active: torch.Tensor, quotas: torch.Tensor) -> None:
        """Seed evaluator-owned progress state and horizon-specific path lengths."""
        cmd.ensure_traj_buffers()
        robot_xy = cmd.robot_anchor_pos_w[:, :2]
        s_target = cmd.ref_path_target_arclength()
        s_proj, d_lat = cmd.project_robot_onto_ref_path(
            robot_xy,
            center_s=s_target,
            band_s=0.75,
        )

        rel = cmd.traj_ref_rel_idx.contiguous()
        q = quotas.to(device=self.device, dtype=torch.long).view(-1, 1).contiguous()
        idx = torch.searchsorted(rel, q, right=True).squeeze(1) - 1
        idx = idx.clamp(min=0, max=rel.shape[1] - 1)
        idx = torch.minimum(idx, (cmd.traj_ref_n_pts - 1).clamp(min=0))
        horizon_len = cmd.traj_ref_cumlen.gather(1, idx.unsqueeze(1)).squeeze(1)

        self.prev_s_proj = torch.where(active, s_proj, self.prev_s_proj)
        self.prev_s_target = torch.where(active, s_target, self.prev_s_target)
        self.s_proj = torch.where(active, s_proj, self.s_proj)
        self.s_target = torch.where(active, s_target, self.s_target)
        self.d_lat = torch.where(active, d_lat, self.d_lat)
        self.path_len_ref = torch.where(active, horizon_len, self.path_len_ref)
        # Seed t=0 so the first valid transition contributes a velocity sample.
        self.sonic.observe_command(cmd, active & (quotas > 0))
        self.stability.observe_command(cmd, active & (quotas > 0))

    @torch.no_grad()
    def update(
        self,
        env,
        cmd,
        *,
        dones: torch.Tensor,
        timeouts: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        """Exclude terminal states while counting failure steps in the denominator."""
        base = env
        tm = base.termination_manager
        asset = env.scene["robot"]
        act = active & self.alive
        dones_b = dones.bool().view(-1)
        timeouts_b = timeouts.bool().view(-1)
        state_act = act & (~dones_b)
        self.sonic.observe_command(cmd, state_act)
        self.stability.observe_command(cmd, state_act)
        # Pure diagnostic: never enter RewardManager or alter the executed action.
        cs = base.scene.sensors["contact_forces"]
        contact_ids = [cs.body_names.index(name) for name in _FOOT]
        foot_ids = [asset.body_names.index(name) for name in _FOOT]
        contact_time = cs.data.current_contact_time[:, contact_ids]
        first = (contact_time > 0) & (contact_time < self.dt + 1e-8)
        foot_force = cs.data.net_forces_w[:, contact_ids]
        self.landing.observe(foot_force, first, state_act, soft_landing_cost)
        self.contact_events.observe_environment(base, cmd, state_act)

        # --- path projection ---
        cmd.ensure_traj_buffers()
        robot_xy = asset.data.root_pos_w[:, :2]
        s_target = cmd.ref_path_target_arclength()
        s_proj, d_lat = cmd.project_robot_onto_ref_path(
            robot_xy,
            center_s=s_target,
            band_s=0.75,
        )
        ds_proj = (s_proj - self.prev_s_proj).clamp(min=-0.5, max=0.5)
        ds_ref = (s_target - self.prev_s_target).clamp(min=0.0, max=0.5)
        self.prev_s_proj = torch.where(state_act, s_proj, self.prev_s_proj)
        self.prev_s_target = torch.where(state_act, s_target, self.prev_s_target)

        lag = torch.relu(s_target - s_proj)
        along_error = s_proj - s_target
        self.s_proj = torch.where(state_act, s_proj, self.s_proj)
        self.s_target = torch.where(state_act, s_target, self.s_target)
        self.d_lat = torch.where(state_act, d_lat, self.d_lat)
        self.lag_sum = torch.where(state_act, self.lag_sum + lag, self.lag_sum)
        self.along_error_sum = torch.where(
            state_act, self.along_error_sum + along_error, self.along_error_sum
        )
        self.lag_max = torch.where(state_act, torch.maximum(self.lag_max, lag), self.lag_max)
        self.d_lat_sum = torch.where(state_act, self.d_lat_sum + d_lat, self.d_lat_sum)
        self.ds_proj_sum = torch.where(state_act, self.ds_proj_sum + ds_proj.clamp(min=0.0), self.ds_proj_sum)
        self.ds_ref_sum = torch.where(state_act, self.ds_ref_sum + ds_ref, self.ds_ref_sum)

        # completion time: first step progress_ratio >= threshold
        prog = s_proj / (self.path_len_ref + 1.0e-3)
        newly_done_path = state_act & torch.isnan(self.completion_step) & (prog >= self.progress_success)
        self.completion_step = torch.where(newly_done_path, self.steps + 1.0, self.completion_step)

        # --- stall ---
        root_speed = torch.linalg.norm(asset.data.root_lin_vel_w[:, :2], dim=-1)
        ref_speed = ds_ref / max(self.dt, 1.0e-6)
        stall_now = (root_speed < self.stall_speed_eps) & (ref_speed > self.stall_ref_speed_min)
        stall_now = stall_now & state_act
        self.stall_mask_now = stall_now
        prev_stall_run = self.stall_run.clone()
        self.stall_run = torch.where(stall_now, self.stall_run + self.dt, torch.zeros_like(self.stall_run))
        self.stall_max_run = torch.maximum(self.stall_max_run, self.stall_run)
        self.stall_steps = torch.where(stall_now, self.stall_steps + 1.0, self.stall_steps)
        first_stall = (
            stall_now
            & (prev_stall_run < self.stall_max_s)
            & (self.stall_run >= self.stall_max_s)
            & (~self.stall_ever)
        )
        self.time_to_first_stall = torch.where(
            first_stall,
            (self.steps * self.dt - self.stall_max_s + self.dt).clamp(min=0.0),
            self.time_to_first_stall,
        )
        self.stall_ever = self.stall_ever | first_stall

        # --- tracking errors (raw) ---
        e_axy = alr.track_error_anchor_pos_xy(base, "motion")
        e_aori = alr.track_error_anchor_ori(base, "motion")

        def _yaw(q: torch.Tensor) -> torch.Tensor:
            w, x, y, z = q.unbind(dim=-1)
            return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        yaw_delta = _yaw(cmd.anchor_quat_w) - _yaw(cmd.robot_anchor_quat_w)
        e_ayaw = torch.atan2(torch.sin(yaw_delta), torch.cos(yaw_delta)).abs()
        e_root_lin = torch.linalg.norm(cmd.anchor_lin_vel_w - cmd.robot_anchor_lin_vel_w, dim=-1)
        e_root_ang = torch.linalg.norm(cmd.anchor_ang_vel_w - cmd.robot_anchor_ang_vel_w, dim=-1)
        e_up = alr.track_error_relative_body_pos(base, "motion", body_names=_UPPER)
        e_uo = alr.track_error_relative_body_ori(base, "motion", body_names=_UPPER)
        point_ids = [cmd.cfg.body_names.index(name) for name in _VR_UPPER]
        offsets = cmd.anchor_pos_w.new_tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        offsets = offsets.expand(self.num_envs, -1, -1)
        ref_pts = cmd.body_pos_w[:, point_ids] + quat_apply(cmd.body_quat_w[:, point_ids], offsets)
        robot_pts = cmd.robot_body_pos_w[:, point_ids] + quat_apply(
            cmd.robot_body_quat_w[:, point_ids], offsets
        )
        n_points = len(point_ids)
        ref_q = cmd.anchor_quat_w[:, None, :].expand(-1, n_points, -1)
        robot_q = cmd.robot_anchor_quat_w[:, None, :].expand(-1, n_points, -1)
        ref_local = quat_apply(quat_inv(ref_q), ref_pts - cmd.anchor_pos_w[:, None, :])
        robot_local = quat_apply(quat_inv(robot_q), robot_pts - cmd.robot_anchor_pos_w[:, None, :])
        # Mean squared point distance; sqrt is applied after temporal averaging.
        e_vr_sq = (robot_local - ref_local).square().sum(dim=-1).mean(dim=-1)
        e_vl = alr.track_error_body_linvel(base, "motion", body_names=_UPPER)
        e_va = alr.track_error_body_angvel(base, "motion", body_names=_UPPER)
        tracked = [i for i, name in enumerate(cmd.cfg.body_names) if name in _FOOT]
        if len(tracked) != 2:
            raise RuntimeError(f"Expected two tracked feet, resolved indices={tracked}")
        ref_pos = body_pos_relative_robot_anchored(cmd)
        diff = ref_pos[:, tracked] - cmd.robot_body_pos_w[:, tracked]
        e_fxy = torch.linalg.norm(diff[..., :2], dim=-1).mean(dim=-1)
        e_fz = diff[..., 2].abs().mean(dim=-1)
        e_fo = alr.track_error_relative_body_ori(base, "motion", body_names=_FOOT)

        self.sum_anchor_xy = torch.where(state_act, self.sum_anchor_xy + e_axy.square(), self.sum_anchor_xy)
        self.sum_anchor_ori = torch.where(state_act, self.sum_anchor_ori + e_aori, self.sum_anchor_ori)
        self.sum_anchor_yaw = torch.where(state_act, self.sum_anchor_yaw + e_ayaw, self.sum_anchor_yaw)
        self.sum_root_linvel = torch.where(state_act, self.sum_root_linvel + e_root_lin, self.sum_root_linvel)
        self.sum_root_angvel = torch.where(state_act, self.sum_root_angvel + e_root_ang, self.sum_root_angvel)
        self.sum_upper_pos = torch.where(state_act, self.sum_upper_pos + e_up, self.sum_upper_pos)
        self.sum_upper_ori = torch.where(state_act, self.sum_upper_ori + e_uo, self.sum_upper_ori)
        self.sum_vr_upper = torch.where(state_act, self.sum_vr_upper + e_vr_sq, self.sum_vr_upper)
        self.sum_body_linvel = torch.where(state_act, self.sum_body_linvel + e_vl, self.sum_body_linvel)
        self.sum_body_angvel = torch.where(state_act, self.sum_body_angvel + e_va, self.sum_body_angvel)
        self.sum_foot_xy = torch.where(state_act, self.sum_foot_xy + e_fxy, self.sum_foot_xy)
        self.sum_foot_z = torch.where(state_act, self.sum_foot_z + e_fz, self.sum_foot_z)
        self.sum_foot_ori = torch.where(state_act, self.sum_foot_ori + e_fo, self.sum_foot_ori)
        self.track_n = torch.where(state_act, self.track_n + 1.0, self.track_n)
        self.tracking_valid |= state_act

        # Foot scanners and contacts are resolved independently, in left/right order.
        from triview.sim.rewards.terrain import _foot_gaps

        forces = foot_force.norm(dim=-1)
        support = getattr(cs.data, "support_forces_w", None)
        contact = (forces if support is None else support[:, contact_ids].norm(dim=-1)) > 15.0
        swing = ~contact
        scanners = [base.scene.sensors[side + "_height_scanner"] for side in ("left", "right")]
        gaps = torch.stack(
            [
                _foot_gaps(asset, body, scanner, -0.035)
                for body, scanner in zip(foot_ids, scanners, strict=True)
            ],
            dim=1,
        )
        support_frac = (gaps.abs() < 0.02).float().mean(dim=-1)
        d_min = gaps.min(dim=-1).values
        mask_f = state_act.float().unsqueeze(1)
        contact_f = contact.float() * mask_f
        swing_f = swing.float() * mask_f

        self.sum_support += (support_frac * contact_f).sum(dim=-1)
        self.support_samples += contact_f.sum(dim=-1)
        self.sum_clear_under += ((d_min < self.clearance_safe).float() * swing_f).sum(dim=-1)
        self.sum_clear_severe += ((d_min < self.clearance_severe).float() * swing_f).sum(dim=-1)
        self.swing_samples += swing_f.sum(dim=-1)
        self.swing_collision_count += ((d_min < 0.0).float() * swing_f).sum(dim=-1)
        swing_clear = torch.where(swing & state_act.unsqueeze(1), d_min, torch.full_like(d_min, float("inf")))
        self.min_swing_clearance = torch.minimum(self.min_swing_clearance, swing_clear.min(dim=-1).values)

        contact_count = contact.sum(dim=-1)
        self.single_support_steps += (state_act & (contact_count == 1)).float()
        self.double_support_steps += (state_act & (contact_count == 2)).float()
        self.edge_contact_samples += (((support_frac > 0.0) & (support_frac < 0.5)).float() * contact_f).sum(
            dim=-1
        )

        first_contact = first & contact
        touchdown_f = first_contact.float() * mask_f
        self.touchdown_samples += touchdown_f.sum(dim=-1)
        self.touchdown_supported += ((support_frac >= 0.5).float() * touchdown_f).sum(dim=-1)

        foot_vel = asset.data.body_lin_vel_w[:, foot_ids]
        slip_speed = torch.linalg.norm(foot_vel[..., :2], dim=-1)
        self.slip_speed_sum += (slip_speed * contact_f).sum(dim=-1)
        self.slip_samples += contact_f.sum(dim=-1)
        self.slip_event_count += ((slip_speed > 0.10).float() * contact_f).sum(dim=-1)
        downward_vz = (-foot_vel[..., 2]).clamp(min=0.0)
        self.touchdown_vz_sum += (downward_vz * touchdown_f).sum(dim=-1)

        slip = gated_sum(0.5 * (slip_speed / 0.25).square(), contact.float(), max_penalty=1.0)
        impact_event = first_contact & (cs.data.last_air_time[:, contact_ids] > 0.08)
        impact = gated_sum(0.5 * (torch.relu(downward_vz - 0.5) / 0.5).square(), impact_event.float())
        self.sum_slip = torch.where(state_act, self.sum_slip + slip, self.sum_slip)
        self.sum_impact = torch.where(state_act, self.sum_impact + impact, self.sum_impact)

        peak = forces.max(dim=-1).values
        self.contact_force_peak = torch.where(
            state_act, torch.maximum(self.contact_force_peak, peak), self.contact_force_peak
        )
        self.contact_impulse = torch.where(
            state_act,
            self.contact_impulse + forces.sum(dim=-1) * self.dt,
            self.contact_impulse,
        )
        self.adaptation_valid |= state_act
        term = base.reward_manager.get_term_cfg("undesired_contacts")
        raw = term.func(base, **term.params)
        self.sum_undesired += torch.where(state_act, raw.abs(), 0.0)

        self.steps = torch.where(act, self.steps + 1.0, self.steps)

        # terminations
        hard = dones_b & (~timeouts_b) & act
        self.hard_fail = self.hard_fail | hard
        self.timeout = self.timeout | (dones_b & timeouts_b & act)
        # term name breakdown
        any_named_hard = torch.zeros_like(hard)
        other_named_hard = torch.zeros_like(hard)
        for name, value in tm.last_terms.items():
            hit = value & act
            if name not in self.term_hits:
                self.term_hits[name] = torch.zeros_like(hit)
            self.term_hits[name] |= hit
            if not bool(tm.terms[name].time_out):
                any_named_hard |= hit
                if name != "anchor_ori":
                    other_named_hard |= hit
        if "anchor_ori" in self.term_hits:
            self.term_anchor_ori |= self.term_hits["anchor_ori"]
        self.term_other |= other_named_hard | (hard & (~any_named_hard))

        self.alive = self.alive & (~dones_b)


def finalize_episode_row(
    acc: EpisodeMetricAccumulator,
    env_id: int,
    *,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Convert one env's accumulator state into a flat CSV/JSON row."""
    i = int(env_id)
    steps = float(acc.steps[i].item())
    dt = float(acc.dt)
    ep_time = max(steps * dt, 1.0e-6)
    path_len = float(acc.path_len_ref[i].item())
    s_proj = float(acc.s_proj[i].item())
    ref_moving = path_len >= float(acc.min_ref_travel)
    progress_ratio = s_proj / (path_len + 1.0e-3) if ref_moving else 1.0
    valid_steps = max(float(acc.track_n[i].item()), 1.0)
    mean_lag = float(acc.lag_sum[i].item()) / valid_steps
    mean_dlat = float(acc.d_lat_sum[i].item()) / valid_steps
    ds_p = float(acc.ds_proj_sum[i].item())
    ds_r = float(acc.ds_ref_sum[i].item())
    vel_ratio = ds_p / (ds_r + 1.0e-3) if ref_moving else float("nan")
    max_stall = float(acc.stall_max_run[i].item())
    stall_ever = bool(acc.stall_ever[i].item())
    hard_fail = bool(acc.hard_fail[i].item())
    timeout = bool(acc.timeout[i].item())
    success = (
        (not hard_fail)
        and (progress_ratio > float(acc.progress_success))
        and (max_stall < float(acc.stall_max_s))
    )
    tracking_valid = bool(acc.tracking_valid[i].item())
    adaptation_valid = bool(acc.adaptation_valid[i].item())
    tn = valid_steps
    term_names = sorted(name for name, hit in acc.term_hits.items() if bool(hit[i].item()))
    fall_names = [n for n in term_names if "fall" in n or "height" in n]
    undesired_names = [n for n in term_names if "undesired" in n and "contact" in n]
    joint_limit_names = [n for n in term_names if "joint" in n and "limit" in n]

    def _track(value: float) -> float:
        return value if tracking_valid else float("nan")

    def _adapt(value: float) -> float:
        return value if adaptation_valid else float("nan")

    def _ratio(num: torch.Tensor, den: torch.Tensor) -> float:
        d = float(den[i].item())
        if (not adaptation_valid) or d <= 0.0:
            return float("nan")
        return float(num[i].item()) / d

    row = {
        **meta,
        "motion_category": motion_category(str(meta.get("motion_key", ""))),
        "success": int(success),
        "hard_fail": int(hard_fail),
        "timeout": int(timeout),
        "term_anchor_ori": int(bool(acc.term_anchor_ori[i].item())),
        "term_orientation": int(bool(acc.term_anchor_ori[i].item())),
        "term_other": int(bool(acc.term_other[i].item())),
        "termination_reasons": json.dumps(term_names, ensure_ascii=False),
        "term_fall_height": int(bool(fall_names)),
        "term_undesired_contact": int(bool(undesired_names)),
        "term_joint_limit": int(bool(joint_limit_names)),
        "term_stall": int(max_stall >= float(acc.stall_max_s) and (not hard_fail)),
        "steps": steps,
        "episode_time_s": ep_time,
        "progress_ratio": progress_ratio,
        "final_s_proj": s_proj,
        "path_len_ref": path_len,
        "mean_progress_lag": mean_lag,
        "max_progress_lag": float(acc.lag_max[i].item()),
        "mean_signed_along_track_error": float(acc.along_error_sum[i].item()) / valid_steps,
        "mean_cross_track": mean_dlat,
        "progress_velocity_ratio": vel_ratio,
        "motion_completion_time_s": (
            float(acc.completion_step[i].item()) * dt
            if not torch.isnan(acc.completion_step[i])
            else float("nan")
        ),
        "stall_episode": int(stall_ever),
        "stall_time_fraction": float(acc.stall_steps[i].item()) / max(steps, 1.0),
        "max_stall_duration_s": max_stall,
        "time_to_first_stall_s": (
            float(acc.time_to_first_stall[i].item())
            if not torch.isnan(acc.time_to_first_stall[i])
            else float("nan")
        ),
        "tracking_metrics_valid": int(tracking_valid),
        "anchor_xy_rmse": _track((float(acc.sum_anchor_xy[i].item()) / tn) ** 0.5),
        "anchor_yaw_error": _track(float(acc.sum_anchor_yaw[i].item()) / tn),
        "anchor_ori_error": _track(float(acc.sum_anchor_ori[i].item()) / tn),
        "root_orientation_geodesic_error": _track(float(acc.sum_anchor_ori[i].item()) / tn),
        "root_linvel_error": _track(float(acc.sum_root_linvel[i].item()) / tn),
        "root_angvel_error": _track(float(acc.sum_root_angvel[i].item()) / tn),
        "upper_pos_mpjpe": _track(float(acc.sum_upper_pos[i].item()) / tn),
        "upper_ori_error": _track(float(acc.sum_upper_ori[i].item()) / tn),
        "vr_upper_rmse": _track((float(acc.sum_vr_upper[i].item()) / tn) ** 0.5),
        "body_linvel_error": _track(float(acc.sum_body_linvel[i].item()) / tn),
        "body_angvel_error": _track(float(acc.sum_body_angvel[i].item()) / tn),
        "foot_xy_error": _track(float(acc.sum_foot_xy[i].item()) / tn),
        "foot_z_error": _track(float(acc.sum_foot_z[i].item()) / tn),
        "foot_ori_error": _track(float(acc.sum_foot_ori[i].item()) / tn),
        "ankle_orientation_error": _track(float(acc.sum_foot_ori[i].item()) / tn),
        "adaptation_metrics_valid": int(adaptation_valid),
        "stance_support_ratio": _ratio(acc.sum_support, acc.support_samples),
        "touchdown_support_ratio": _ratio(acc.touchdown_supported, acc.touchdown_samples),
        "unsupported_touchdown_rate": (
            1.0 - _ratio(acc.touchdown_supported, acc.touchdown_samples)
            if float(acc.touchdown_samples[i].item()) > 0.0 and adaptation_valid
            else float("nan")
        ),
        "single_support_time_ratio": _adapt(float(acc.single_support_steps[i].item()) / valid_steps),
        "double_support_time_ratio": _adapt(float(acc.double_support_steps[i].item()) / valid_steps),
        "edge_contact_rate": _ratio(acc.edge_contact_samples, acc.support_samples),
        "edge_margin_touchdown_rate": (
            _ratio(acc.edge_margin_touchdown_events, acc.touchdown_samples)
            if acc.edge_margin_metrics_available
            else float("nan")
        ),
        "minimum_swing_clearance": (
            _adapt(float(acc.min_swing_clearance[i].item()))
            if not bool(torch.isinf(acc.min_swing_clearance[i]).item())
            else float("nan")
        ),
        "clearance_violation_rate": _ratio(acc.sum_clear_under, acc.swing_samples),
        "severe_underclearance_rate": _ratio(acc.sum_clear_severe, acc.swing_samples),
        "swing_terrain_collision_count": _adapt(float(acc.swing_collision_count[i].item())),
        "mean_foot_slip_velocity": _ratio(acc.slip_speed_sum, acc.slip_samples),
        "slip_event_rate": _ratio(acc.slip_event_count, acc.slip_samples),
        "mean_touchdown_vertical_velocity": _ratio(acc.touchdown_vz_sum, acc.touchdown_samples),
        "mean_slip_loss": _adapt(float(acc.sum_slip[i].item()) / valid_steps),
        "mean_impact_loss": _adapt(float(acc.sum_impact[i].item()) / valid_steps),
        "peak_contact_force": _adapt(float(acc.contact_force_peak[i].item())),
        "contact_force_impulse": _adapt(float(acc.contact_impulse[i].item())),
        "undesired_contact_mean": _adapt(float(acc.sum_undesired[i].item()) / valid_steps),
    }
    row.update(acc.sonic.row(i))
    row.update(acc.stability.row(i))
    row.update(acc.landing.row(i))
    row.update(acc.contact_events.row(i))
    row["sonic_terminal_frames_excluded"] = int(steps - float(acc.track_n[i]))
    return row
