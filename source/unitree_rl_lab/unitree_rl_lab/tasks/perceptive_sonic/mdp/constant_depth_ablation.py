"""Constant placeholder observations: never read a camera or terrain state."""

import torch


def constant_zero_depth(env, num_frames=10, height=18, width=32):
    """Capacity-matched blind input, or full-outage input for a visual policy.

    Both use [B,T,H,W] zeros, but the former is trained from scratch on this
    input and the latter is an explicitly marked evaluation intervention.
    Teacher privileged observations are not touched.
    """
    shape = (env.num_envs, int(num_frames), int(height), int(width))
    value = getattr(env, "_paper_constant_depth", None)
    if value is None or tuple(value.shape) != shape or value.device != torch.device(env.device):
        value = torch.zeros(shape, device=env.device)
        env._paper_constant_depth = value
    return value
