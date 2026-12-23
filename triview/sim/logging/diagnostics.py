# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Log reward diagnostics for the current batch."""
import torch

_EVENT_TB_KEEP = frozenset(
    {
        "correction_active_mask",
        "xy_correction_achieved_ratio",
        "touchdown_target_error",
        "touchdown_support_advantage",
        "target_correction_norm",
        "flight_duration_ref",
        "flight_duration_actual",
        "touchdown_time_error",
        "reference_confidence",
        "target_need",
        "cmd_residual_xy_norm",
        "correction_error_2d",
        "contact_pred_rho_expected",
        "contact_pred_unsafe_actual",
    }
)

def log_reward_diagnostics(writer, base, it):
    diagnostics = getattr(base, '_reward_diagnostics', None)
    if writer is None or not diagnostics:
        return
    def align_env_group_mask(mask: torch.Tensor, env_mask: torch.Tensor) -> torch.Tensor | None:
        """Skip Family/Terrain reduce when diagnostic N != num_envs."""
        if mask.shape[0] != env_mask.shape[0]:
            return None
        return mask * env_mask.to(device=mask.device, dtype=mask.dtype).view(
            (-1,) + (1,) * (mask.ndim - 1)
        )

    # Copy all scalar reductions together instead of waiting on CUDA twice per tag.
    pending = {}

    def queue_mean(tag, value, mask):
        value = value.float()
        mask = mask.to(device=value.device, dtype=value.dtype).clamp(min=0.0)
        finite = torch.isfinite(value) & torch.isfinite(mask)
        mask = torch.where(finite, mask, torch.zeros_like(mask))
        value = torch.where(finite, value, torch.zeros_like(value))
        denom = mask.sum()
        mean = (value * mask).sum().div(torch.where(denom > 0, denom, 1.0))
        pending.setdefault(value.device, []).append((tag, denom, mean))

    def emit():
        for group in pending.values():
            tags, masses, means = zip(*group)
            rows = torch.stack((torch.stack(masses), torch.stack(means)), -1).tolist()
            for tag, (mass, mean) in zip(tags, rows, strict=True):
                if mass > 1e-06:
                    writer.add_scalar(tag, mean, it)

    for name, (value, mask) in diagnostics.items():
        is_event = name.startswith("event/")
        metric = name.removeprefix("event/")
        if is_event and (metric.startswith("auth/") or metric not in _EVENT_TB_KEEP):
            continue
        prefix = "Event" if is_event else "Reward"
        queue_mean(f"{prefix}/{metric}", value, mask)
    terrain = getattr(getattr(base, "scene", None), "terrain", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    origins = getattr(terrain, "terrain_origins", None)
    generator_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    sub_terrains = getattr(generator_cfg, "sub_terrains", None)
    if terrain_types is None or origins is None or (not sub_terrains):
        emit()
        return
    num_cols = int(origins.shape[1])
    names = list(sub_terrains.keys())
    proportions = [float(sub_terrains[name].proportion) for name in names]
    total = max(sum(proportions), 1e-12)
    cumulative, running = ([], 0.0)
    for proportion in proportions:
        running += proportion / total
        cumulative.append(running)
    column_names: list[str] = []
    for col in range(num_cols):
        fraction = col / num_cols + 0.001
        index = next(
            (i for i, edge in enumerate(cumulative) if fraction < edge), len(names) - 1
        )
        column_names.append(names[index])
    for terrain_name in names:
        columns = [i for i, name in enumerate(column_names) if name == terrain_name]
        if not columns:
            continue
        env_mask = torch.zeros_like(terrain_types, dtype=torch.bool)
        for col in columns:
            env_mask |= terrain_types == col
        for metric_name, (value, mask) in diagnostics.items():
            if metric_name.startswith("event/"):
                continue
            group_mask = align_env_group_mask(mask, env_mask)
            if group_mask is None:
                continue
            queue_mean(f"Reward/Terrain/{terrain_name}/{metric_name}", value, group_mask)
    emit()
