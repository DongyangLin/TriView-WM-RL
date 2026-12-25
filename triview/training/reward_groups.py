"""Partition already weighted, dt-scaled Newton terms. Order is a checkpoint contract."""

import torch

from .reward_contract import REWARD_DEPENDENCIES

GROUPS = {
    "tracking": tuple(
        f"track_sonic_{part}_{quantity}"
        for part in ("anchor", "upper", "lower")
        for quantity in (
            ("pos_xy", "rel_z", "lin_vel_xy", "ori")
            if part == "anchor"
            else ("pos", "ori", "lin_vel", "ang_vel")
        )
    ),
    "interaction": (
        "foot_stance_support",
        "foot_slip",
        "foot_stumble",
        "unsupported_touchdown",
        "illegal_out_of_window",
        "contact_duration_shortfall",
        "extra_contact_rising_edge",
        "foot_ref_stance_gate",
        "foot_swept_clearance_gaussian",
    ),
    "stability": ("joint_limit", "undesired_contacts", "anti_shake_ang_vel", "feet_acc", "is_terminated"),
    "smoothness": ("action_rate_l2", "residual_rate_low_ref_vel_xy"),
}


def grouped_rewards(components, names):
    expected = sorted(REWARD_DEPENDENCIES)
    if (
        sorted(names) != expected
        or sorted(sum(GROUPS.values(), ())) != expected
        or components.shape[-1] != len(names)
    ):
        raise ValueError("Missing, duplicate or unknown V1 reward terms")
    return torch.stack([sum(components[..., names.index(k)] for k in group) for group in GROUPS.values()], -1)


def smoothness(action, residual, previous, anchor, slow, weights):
    return (
        weights[0] * (action - previous).square().sum(-1)
        + weights[1] * (residual - anchor).square().sum(-1) * slow
    )


def safety_reward(components, names):
    groups = grouped_rewards(components, names)
    return groups[..., 1] + groups[..., 2]


def safety_return(rewards, valid, terminal, gamma=.99):
    """Batch-major 32-step window, inclusive terminal, no tail or pure-timeout bootstrap."""
    if rewards.shape[-1] != 32:
        raise ValueError("Safety targets require a 32-step window")
    live = (~terminal[:, :-1]).cumprod(1).bool()
    used = torch.cat((torch.ones_like(valid[:, :1]), live), 1)
    keep = (~used | (valid & torch.isfinite(rewards))).all(1)
    weights = gamma ** torch.arange(32, device=rewards.device)
    total = (torch.where(used & keep[:, None], rewards, 0.) * weights).sum(1)
    return total, keep & torch.isfinite(total)
