"""Path progress and per-episode motion-tracking metrics."""

from __future__ import annotations
import torch
from isaaclab.envs import ManagerBasedRLEnv

_BUF_NAMES = (
    "kb_sum_pelvis_err",
    "kb_sum_foot_xy_err",
    "kb_sum_under_clear",
    "kb_sum_swing_feet",
    "kb_sum_contact_mismatch",
    "kb_sum_steps",
    "kb_sum_pelvis_kernel",
    "kb_sum_foot3d_kernel",
    "kb_path_s_max",
    "kb_path_s_end",
)


def ensure_kb_metric_buffers(cmd, *, num_envs: int, device: torch.device) -> None:
    if getattr(cmd, "_kb_metric_ready", False):
        n = int(num_envs)
        for name in _BUF_NAMES:
            buf = getattr(cmd, name, None)
            if not torch.is_tensor(buf) or buf.numel() != n:
                setattr(cmd, name, torch.zeros(n, device=device, dtype=torch.float32))
        return
    n = int(num_envs)
    for name in _BUF_NAMES:
        setattr(cmd, name, torch.zeros(n, device=device, dtype=torch.float32))
    cmd._kb_metric_ready = True


def reset_kb_metric_buffers(cmd, env_ids: torch.Tensor | None = None) -> None:
    if not getattr(cmd, "_kb_metric_ready", False):
        return
    if env_ids is None:
        for name in _BUF_NAMES:
            getattr(cmd, name).zero_()
        return
    ids = torch.as_tensor(env_ids, device=getattr(cmd, "device", "cpu"), dtype=torch.long)
    if ids.numel() == 0:
        return
    for name in _BUF_NAMES:
        getattr(cmd, name)[ids] = 0.0


def init_kb_path_segment(
    cmd, env: ManagerBasedRLEnv, env_ids: torch.Tensor, *, projection_band_s: float = 0.75
) -> None:
    """Set planned episode path end arclength after RSI-aligned traj rebuild.

    ``traj_ref_cumlen`` already starts at 0 on the sampled ``motion_start`` frame,
    so ``s_start = 0``. ``s_end`` is the cumlen at the last polyline point whose
    relative frame is within ``min(remaining, max_episode_length)`` — the spatial
    length this episode is expected to cover (not the full catalog clip).
    """
    del projection_band_s
    if env_ids.numel() == 0:
        return
    ensure_kb_metric_buffers(cmd, num_envs=env.num_envs, device=env.device)
    cmd.ensure_traj_buffers()
    ids = torch.as_tensor(env_ids, device=cmd.device, dtype=torch.long)
    horizon = max(int(getattr(env, "max_episode_length", 1)) - 1, 0)
    rel = cmd.traj_ref_rel_idx[ids]
    n_pts = cmd.traj_ref_n_pts[ids]
    cum = cmd.traj_ref_cumlen[ids]
    m = int(ids.numel())
    t_max = int(rel.shape[1])
    ar = torch.arange(t_max, device=cmd.device, dtype=torch.long).unsqueeze(0).expand(m, -1)
    last_idx = (n_pts - 1).clamp(min=0)
    last_rel = rel.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    target_rel = torch.minimum(
        torch.full((m,), horizon, device=cmd.device, dtype=rel.dtype), last_rel
    )
    ok = (ar < n_pts.unsqueeze(1)) & (rel <= target_rel.unsqueeze(1))
    j = ok.long().sum(dim=1).clamp(min=1) - 1
    s_end = cum.gather(1, j.unsqueeze(1)).squeeze(1)
    cmd.kb_path_s_end[ids] = s_end
    cmd.kb_path_s_max[ids] = 0.0
