"""Policy-side hooks for CrossAttn eval (ablation + weight recording)."""

from __future__ import annotations

from typing import Any

import torch


VALID_ATTN_ABLATIONS = (
    "normal",
    "top_mask",
    "random_mask",
    "uniform_attn",
    "no_terrain",
)

_FOOT_CONTACT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def get_intent_adaptor(policy) -> Any | None:
    module = getattr(policy, "actor_module", None) or getattr(policy, "student_module", None)
    if module is None:
        return None
    return getattr(module, "adaptor", None)


def configure_cross_attn_eval(
    policy,
    *,
    ablation_mode: str = "normal",
    topk: int = 4,
    seed: int = 0,
    record_weights: bool = True,
) -> str:
    """Configure IntentAdaptor for CrossAttn diagnostics / closed-loop ablation.

    Returns the resolved ``cross_attn_query`` string (or ``\"unknown\"``).
    """
    mode = str(ablation_mode or "normal").strip().lower()
    if mode not in VALID_ATTN_ABLATIONS:
        raise ValueError(
            f"attn_ablation_mode={ablation_mode!r} not in {VALID_ATTN_ABLATIONS}"
        )
    adaptor = get_intent_adaptor(policy)
    if adaptor is None:
        raise RuntimeError(
            "CrossAttn eval requires a Teacher/Student Intent adaptor on the policy."
        )
    adaptor.attn_ablation_mode = mode
    adaptor.attn_mask_topk = int(topk)
    adaptor.attn_ablation_seed = int(seed)
    adaptor.record_attn_weights = bool(record_weights) or mode != "normal"
    return str(getattr(adaptor, "cross_attn_query", "unknown"))


def read_attn_weights(policy):
    """Return last softmax weights ``(B, N_q, N_k)`` or ``None``."""
    adaptor = get_intent_adaptor(policy)
    if adaptor is None:
        return None
    w = getattr(adaptor, "last_attn_weights", None)
    return w if torch.is_tensor(w) else None


def resolve_foot_contact_body_ids(env) -> torch.Tensor:
    """Left/right ankle indices into ``contact_forces`` sensor body axis."""
    sensor = env.scene.sensors["contact_forces"]
    names = [str(n) for n in sensor.body_names]
    ids = []
    for name in _FOOT_CONTACT_BODIES:
        if name not in names:
            raise KeyError(
                f"contact_forces missing foot body {name!r}; have {names[:12]}…"
            )
        ids.append(names.index(name))
    return torch.tensor(ids, device=env.device, dtype=torch.long)


def foot_contact_lr_from_forces(
    env,
    body_ids: torch.Tensor,
    *,
    force_threshold: float = 15.0,
) -> torch.Tensor:
    """Physical L/R foot contact ``(N, 2)`` bool from net contact force.

    Prefer this for CrossAttn gait-phase ROI tables.  ``tcrs_contact_mask`` is a
    *reference* label and is often all-zero when Phase-A buffers are invalid /
    unused — which incorrectly collapses every step into ``flight``.
    """
    sensor = env.scene.sensors["contact_forces"]
    forces = sensor.data.net_forces_w[:, body_ids, :]
    mag = torch.linalg.norm(forces, dim=-1)
    return mag > float(force_threshold)
