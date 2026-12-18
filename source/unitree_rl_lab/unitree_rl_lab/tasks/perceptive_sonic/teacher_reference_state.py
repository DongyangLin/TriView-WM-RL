# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Teacher F reference/path state shared with the original tracking_z command.

Methods below are moved without numerical changes from tracking_z.py. Backend
adapters provide the same tensor/getter protocol; no simulator imports here.
"""
from __future__ import annotations
import torch

_TRAJ_MAX_PATH_PTS = 512
_TRAJ_HIST_MAX = 32


def tracked_body_indexes(command, body_names):
    """Original GEAR TrackingCommand body selection, without importing its cfg."""
    return [i for i, name in enumerate(command.cfg.body_names) if body_names is None or name in body_names]


def body_pos_relative_robot_anchored(command):
    """Original tracking_z robot-root XYZ anchoring, explicitly in wxyz."""
    from gear_sonic.trl.utils.torch_transform import get_heading_q
    from .teacher_legacy_math import quat_mul, quat_inv, quat_apply
    count = len(command.cfg.body_names)
    robot_anchor = command.robot_anchor_pos_w[:, None, :].repeat(1, count, 1)
    ref_anchor = command.anchor_pos_w[:, None, :].repeat(1, count, 1)
    robot_quat = command.robot_anchor_quat_w[:, None, :].repeat(1, count, 1)
    ref_quat = command.anchor_quat_w[:, None, :].repeat(1, count, 1)
    heading = get_heading_q(quat_mul(robot_quat, quat_inv(ref_quat)))
    return robot_anchor+quat_apply(heading, command.body_pos_w-ref_anchor)

def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate XY by yaw. ``xy`` [..., 2], ``yaw`` broadcastable to ``xy[..., 0]``."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    return torch.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1)


class TeacherPathReferenceState:
    def ensure_traj_buffers(self) -> None:
        if self._traj_buf_ready:
            return
        n = self.num_envs
        device = self.device
        self.traj_ref_xy = torch.zeros(n, _TRAJ_MAX_PATH_PTS, 2, device=device)
        self.traj_ref_cumlen = torch.zeros(n, _TRAJ_MAX_PATH_PTS, device=device)
        self.traj_ref_n_pts = torch.zeros(n, device=device, dtype=torch.long)
        self.traj_ref_rel_idx = torch.zeros(n, _TRAJ_MAX_PATH_PTS, device=device, dtype=torch.long)
        self.traj_robot_xy_hist = torch.zeros(n, _TRAJ_HIST_MAX, 2, device=device)
        self.traj_robot_hist_len = torch.zeros(n, device=device, dtype=torch.long)
        self.traj_s_proj_prev = torch.zeros(n, device=device)
        self.traj_s_target_prev = torch.zeros(n, device=device)
        self._traj_buf_ready = True


    def _reset_robot_hist(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.traj_robot_xy_hist[env_ids] = 0.0
        self.traj_robot_hist_len[env_ids] = 0


    def commit_path_progress_state(self, s_proj: torch.Tensor, s_target: torch.Tensor) -> None:
        """Store arc lengths for next-step Δs (idempotent within one env step)."""
        self.ensure_traj_buffers()
        counter = getattr(self._env, "common_step_counter", None)
        tag = int(counter) if counter is not None else int(self.time_steps.sum().item())
        if tag == self._path_prog_commit_step:
            return
        self._path_prog_commit_step = tag
        self.traj_s_proj_prev[:] = s_proj
        self.traj_s_target_prev[:] = s_target


    def _rebuild_aligned_ref_paths(self, env_ids: torch.Tensor) -> None:
        """Fetch ref anchor XY, translate+yaw-align onto robot pose at episode start."""
        if env_ids.numel() == 0:
            return
        self.ensure_traj_buffers()
        n = env_ids.numel()
        mids = self.motion_ids[env_ids]
        starts = self.motion_start_time_steps[env_ids]
        totals = self.motion_lib.get_time_step_total(mids)
        remaining = (totals - starts).clamp(min=1)
        n_pts = remaining.clamp(max=_TRAJ_MAX_PATH_PTS)
        rel = torch.zeros(n, _TRAJ_MAX_PATH_PTS, device=self.device, dtype=torch.long)
        short = remaining <= _TRAJ_MAX_PATH_PTS
        if bool(short.any()):
            ar = torch.arange(_TRAJ_MAX_PATH_PTS, device=self.device, dtype=torch.long)
            rel[short] = ar.unsqueeze(0).expand(int(short.sum().item()), -1)
        long = ~short
        if bool(long.any()):
            rem_long = remaining[long].float()
            u = torch.linspace(0.0, 1.0, _TRAJ_MAX_PATH_PTS, device=self.device)
            rel[long] = (u.unsqueeze(0) * (rem_long - 1.0).unsqueeze(1)).round().long()
        abs_steps = starts.unsqueeze(1) + rel
        max_abs = (totals - 1).unsqueeze(1).clamp(min=0)
        abs_steps = torch.minimum(abs_steps, max_abs)
        flat_ids = mids.unsqueeze(1).expand(-1, _TRAJ_MAX_PATH_PTS).reshape(-1)
        flat_steps = abs_steps.reshape(-1)
        pos = self.motion_lib.get_body_pos_w(flat_ids, flat_steps)[
            :, self.motion_anchor_body_index, :2
        ].view(n, _TRAJ_MAX_PATH_PTS, 2)
        pos = pos + self._env.scene.env_origins[env_ids, :2].unsqueeze(1)
        if self._rsi_xy_rebase_active and self._rsi_xy_rebase_enabled():
            pos = pos - self.rsi_xy_anchor[env_ids].unsqueeze(1)
        robot_xy0 = self.robot_anchor_pos_w[env_ids, :2]
        robot_yaw = _yaw_from_quat_wxyz(self.robot_anchor_quat_w[env_ids])
        ref0 = pos[:, 0, :]
        look_i = (n_pts - 1).clamp(min=0, max=5)
        ref1 = pos[torch.arange(n, device=self.device), look_i]
        seg = ref1 - ref0
        seg_len = torch.linalg.norm(seg, dim=-1)
        ref_yaw = torch.atan2(seg[:, 1], seg[:, 0])
        dyaw = torch.where(seg_len > 0.05, robot_yaw - ref_yaw, torch.zeros_like(robot_yaw))
        centered = pos - ref0.unsqueeze(1)
        aligned = _rotate_xy(centered, dyaw.view(n, 1)) + robot_xy0.unsqueeze(1)
        idx_all = torch.arange(_TRAJ_MAX_PATH_PTS, device=self.device).unsqueeze(0)
        last_pt = aligned[torch.arange(n, device=self.device), (n_pts - 1).clamp(min=0)].unsqueeze(
            1
        )
        aligned = torch.where((idx_all < n_pts.unsqueeze(1)).unsqueeze(-1), aligned, last_pt)
        d = torch.linalg.norm(aligned[:, 1:] - aligned[:, :-1], dim=-1)
        cum = torch.zeros(n, _TRAJ_MAX_PATH_PTS, device=self.device, dtype=aligned.dtype)
        cum[:, 1:] = torch.cumsum(d, dim=-1)
        last_c = cum[torch.arange(n, device=self.device), (n_pts - 1).clamp(min=0)].unsqueeze(1)
        cum = torch.where(idx_all < n_pts.unsqueeze(1), cum, last_c.expand_as(cum))
        self.traj_ref_xy[env_ids] = aligned
        self.traj_ref_cumlen[env_ids] = cum
        self.traj_ref_n_pts[env_ids] = n_pts
        self.traj_ref_rel_idx[env_ids] = rel


    def sync_traj_robot_history(self) -> None:
        """Append current robot XY once per physics step."""
        self.ensure_traj_buffers()
        counter = getattr(self._env, "common_step_counter", None)
        tag = int(counter) if counter is not None else int(self.time_steps.sum().item())
        if tag == self._traj_sync_step:
            return
        self._traj_sync_step = tag
        xy = self.robot_anchor_pos_w[:, :2]
        full = self.traj_robot_hist_len >= _TRAJ_HIST_MAX
        if bool(full.any()):
            self.traj_robot_xy_hist[full, :-1] = self.traj_robot_xy_hist[full, 1:].clone()
            self.traj_robot_xy_hist[full, -1] = xy[full]
        not_full = ~full
        if bool(not_full.any()):
            envs = torch.where(not_full)[0]
            idx = self.traj_robot_hist_len[not_full]
            self.traj_robot_xy_hist[envs, idx] = xy[not_full]
            self.traj_robot_hist_len[not_full] = idx + 1


    def project_robot_onto_ref_path(
        self,
        robot_xy: torch.Tensor,
        *,
        center_s: torch.Tensor | None = None,
        band_s: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(s_proj, d_lat)`` for each env onto its aligned polyline.

        By default the projection considers the whole polyline.  For looping,
        self-crossing, or backtracking motions, callers can pass an arclength
        band centered at the reference time target.  This prevents a robot near
        a spatially repeated point from snapping to a wrong future/past segment.
        """
        self.ensure_traj_buffers()
        path = self.traj_ref_xy
        n_pts = self.traj_ref_n_pts
        cum = self.traj_ref_cumlen
        t_max = path.shape[1]
        p0 = path[:, :-1, :]
        p1 = path[:, 1:, :]
        seg = p1 - p0
        seg_len2 = (seg * seg).sum(dim=-1).clamp(min=1e-08)
        ap = robot_xy.unsqueeze(1) - p0
        t = (ap * seg).sum(dim=-1) / seg_len2
        t_clamped = t.clamp(0.0, 1.0)
        closest = p0 + t_clamped.unsqueeze(-1) * seg
        dist = torch.linalg.norm(robot_xy.unsqueeze(1) - closest, dim=-1)
        seg_idx = torch.arange(t_max - 1, device=path.device).unsqueeze(0)
        valid = seg_idx < (n_pts.unsqueeze(1) - 1).clamp(min=0)
        if center_s is not None and band_s is not None:
            center = center_s.to(device=path.device, dtype=path.dtype).reshape(-1, 1)
            band = torch.as_tensor(band_s, device=path.device, dtype=path.dtype)
            if band.ndim == 0:
                band = band.expand(path.shape[0]).reshape(-1, 1)
            else:
                band = band.to(device=path.device, dtype=path.dtype).reshape(-1, 1)
            band = band.clamp(min=0.0)
            s0_all = cum[:, :-1]
            s1_all = cum[:, 1:]
            band_valid = (s1_all >= center - band) & (s0_all <= center + band)
            has_band = (valid & band_valid).any(dim=-1, keepdim=True)
            valid = torch.where(has_band, valid & band_valid, valid)
        dist = torch.where(valid, dist, torch.full_like(dist, 1000000.0))
        best = dist.argmin(dim=-1)
        d_lat = dist.gather(1, best.unsqueeze(1)).squeeze(1)
        t_best = t_clamped.gather(1, best.unsqueeze(1)).squeeze(1)
        s0 = cum[:, :-1].gather(1, best.unsqueeze(1)).squeeze(1)
        seg_len = torch.linalg.norm(seg, dim=-1).gather(1, best.unsqueeze(1)).squeeze(1)
        s_proj = s0 + t_best * seg_len
        single = n_pts <= 1
        if bool(single.any()):
            d_lat = torch.where(single, torch.linalg.norm(robot_xy - path[:, 0, :], dim=-1), d_lat)
            s_proj = torch.where(single, torch.zeros_like(s_proj), s_proj)
        return (s_proj, d_lat)


    def ref_path_target_arclength(self) -> torch.Tensor:
        """Arc length the reference should have covered by current ``time_steps``."""
        self.ensure_traj_buffers()
        t = self.time_steps
        n_pts = self.traj_ref_n_pts
        rel = self.traj_ref_rel_idx
        idx = torch.searchsorted(rel.contiguous(), t.unsqueeze(1).contiguous()).squeeze(1)
        idx = idx.clamp(min=0, max=_TRAJ_MAX_PATH_PTS - 1)
        too_far = rel.gather(1, idx.unsqueeze(1)).squeeze(1) > t
        idx = torch.where(too_far, (idx - 1).clamp(min=0), idx)
        idx = torch.minimum(idx, (n_pts - 1).clamp(min=0))
        return self.traj_ref_cumlen.gather(1, idx.unsqueeze(1)).squeeze(1)


    def raw_absolute_frame(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """TrackingCommand absolute motion frame (start + time_steps)."""
        if env_ids is None:
            return self.motion_start_time_steps.to(dtype=torch.long) + self.time_steps.to(
                dtype=torch.long
            )
        return self.motion_start_time_steps[env_ids].to(dtype=torch.long) + self.time_steps[
            env_ids
        ].to(dtype=torch.long)


    def reference_contact_mask(self) -> torch.Tensor:
        """Raw motion-sidecar contact labels for the current absolute frame.

        This intentionally does not allocate TCRS buffers or run Phase-A.  It
        is the original motion's two-foot contact timing after the same
        full-clip/RSI frame selection used by the frozen SONIC command.
        """
        cache = getattr(self, "reference_contact_events", None)
        if cache is None or not hasattr(cache, "contact_mask"):
            raise RuntimeError(
                "reference contact sidecar is unavailable; set reference_contact_events_manifest='auto' for this task"
            )
        motion_ids = self.motion_ids.to(device=self.device, dtype=torch.long)
        frames = self.raw_absolute_frame().to(device=self.device, dtype=torch.long)
        lengths = cache.frame_offsets[motion_ids + 1] - cache.frame_offsets[motion_ids]
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        index = cache.frame_offsets[motion_ids] + frames
        return cache.contact_mask[index].float()


    def reference_contact_confidence(self) -> torch.Tensor:
        """Per-foot confidence paired with :meth:`reference_contact_mask`."""
        cache = getattr(self, "reference_contact_events", None)
        if cache is None or not hasattr(cache, "contact_confidence"):
            raise RuntimeError(
                "reference contact sidecar confidence is unavailable; set reference_contact_events_manifest='auto' for this task"
            )
        motion_ids = self.motion_ids.to(device=self.device, dtype=torch.long)
        frames = self.raw_absolute_frame().to(device=self.device, dtype=torch.long)
        lengths = cache.frame_offsets[motion_ids + 1] - cache.frame_offsets[motion_ids]
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        index = cache.frame_offsets[motion_ids] + frames
        return cache.contact_confidence[index].clamp(0.0, 1.0)


def refresh_relative_body_buffers(self, env_ids: torch.Tensor, *, quat_mul, quat_inv, get_heading_q, quat_apply) -> None:
    """Recompute GEAR ``body_pos_relative_w`` after robot XY rebase.

    Parent ``_resample_command`` fills these buffers *before* our rebase,
    using the mid-tile robot pose. Refresh so relative tracking / snapshots
    stay consistent with the origin-aligned robot and rebased ``body_pos_w``.
    """
    if env_ids.numel() == 0:
        return
    n_bodies = len(self.cfg.body_names)
    anchor_pos = self.anchor_pos_w[env_ids, None, :].repeat(1, n_bodies, 1)
    anchor_quat = self.anchor_quat_w[env_ids, None, :].repeat(1, n_bodies, 1)
    robot_anchor = self.robot_anchor_pos_w[env_ids, None, :].repeat(1, n_bodies, 1)
    robot_quat = self.robot_anchor_quat_w[env_ids, None, :].repeat(1, n_bodies, 1)
    delta_pos = robot_anchor.clone()
    delta_pos[..., 2] = anchor_pos[..., 2]
    delta_ori = get_heading_q(quat_mul(robot_quat, quat_inv(anchor_quat)))
    self.body_quat_relative_w[env_ids] = quat_mul(delta_ori, self.body_quat_w[env_ids])
    self.body_pos_relative_w[env_ids] = delta_pos + quat_apply(
        delta_ori, self.body_pos_w[env_ids] - anchor_pos
    )
