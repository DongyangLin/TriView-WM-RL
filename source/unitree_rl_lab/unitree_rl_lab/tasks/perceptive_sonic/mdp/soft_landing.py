"""First-observed-contact force cost. Positive raw cost; use a negative reward weight."""

from __future__ import annotations
import torch

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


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


def _cached_foot_body_ids(sensor, body_names) -> list[int]:
    """Resolve foot body indices once per sensor (avoid per-step find_bodies)."""
    key = tuple(body_names)
    cache = getattr(sensor, "_soft_landing_body_ids", None)
    if cache is not None and cache.get("key") == key:
        return cache["ids"]
    ids, names = sensor.find_bodies(list(body_names), preserve_order=True)
    if len(ids) != len(body_names):
        raise ValueError(f"soft_landing bodies missing: expected {body_names}, found {names}")
    sensor._soft_landing_body_ids = {"key": key, "ids": list(ids)}
    return sensor._soft_landing_body_ids["ids"]


def soft_landing(
    env,
    sensor_name: str = "contact_forces",
    command_name: str | None = None,
    command_threshold: float = 0.05,
    body_names=FOOT_BODIES,
) -> torch.Tensor:
    """IsaacLab adaptation of the supplied soft_landing term (feet only by default).

    Uses net_forces_w and compute_first_contact(step_dt). This is the force read
    at the first *observed control step*, not the first physics-substep peak.
    track_air_time=True is required. Optional command must be [vx, vy, yaw_rate],
    never a SONIC motion embedding. command_name=None is the correct default
    for motion tracking. RewardManager applies weight and dt outside this term.
    """
    sensor = env.scene.sensors[sensor_name]
    if not sensor.cfg.track_air_time:
        raise RuntimeError("soft_landing requires contact sensor track_air_time=True")
    ids = _cached_foot_body_ids(sensor, body_names)
    forces = sensor.data.net_forces_w[:, ids]
    first = sensor.compute_first_contact(dt=env.step_dt)[:, ids]
    active = None
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is None or command.ndim != 2 or command.shape[1] != 3:
            raise ValueError("soft_landing command gate requires [B,3] velocity commands")
        active = command[:, :2].norm(dim=-1) + command[:, 2].abs() > command_threshold
    cost = soft_landing_cost(forces, first, active)
    valid = first & torch.isfinite(forces).all(-1)
    if active is not None:
        valid &= active[:, None]
    mean = cost.sum() / valid.sum().clamp(min=1)
    env._soft_landing_force_mean = mean.detach()
    env.extras.setdefault("log", {})["Metrics/landing_force_mean"] = mean
    return cost
