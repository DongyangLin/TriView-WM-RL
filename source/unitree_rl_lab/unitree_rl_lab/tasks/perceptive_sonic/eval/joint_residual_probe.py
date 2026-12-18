"""Explicit eval-only residual intervention; never modify policy parameters."""

import torch


def zero_joint_residuals(actions, a_sonic, residual, joint_order, names):
    """Restore selected normalized actions to SONIC, retaining other actions.

    ``joint_order`` is the policy output order, not articulation body order.
    Empty names are an exact no-op, including tensor identity.
    """
    if not names:
        return actions, residual
    if len(set(names)) != len(names):
        raise ValueError("Duplicate residual-probe joint names")
    if len(set(joint_order)) != len(joint_order):
        raise ValueError("Ambiguous policy joint order")
    missing = set(names) - set(joint_order)
    if missing:
        raise ValueError(f"Unknown residual-probe joints: {sorted(missing)}")
    if not all(torch.is_tensor(x) for x in (actions, a_sonic, residual)):
        raise ValueError("Residual probe needs actions, a_sonic and expanded delta_a")
    if actions.ndim != 2 or actions.shape[-1] != len(joint_order):
        raise ValueError("Residual probe action width does not match policy joint order")
    if a_sonic.shape != actions.shape or residual.shape != actions.shape:
        raise ValueError("Residual probe requires matching full-joint tensor shapes")
    indices = [joint_order.index(name) for name in names]
    if not torch.isfinite(a_sonic[:, indices]).all():
        raise ValueError("Nonfinite SONIC targets in residual probe")
    out, delta = actions.clone(), residual.clone()
    out[:, indices] = a_sonic[:, indices]
    delta[:, indices] = 0
    return out, delta
