"""Public SONIC command. Never index a subsequent observation or reference window."""

import torch
from torch import nn


def encoder():
    return nn.Sequential(nn.Flatten(1), nn.Linear(640, 256), nn.SiLU(), nn.Linear(256, 64))


def shifted_command(command, rotation, step, frame_skip):
    """Interpolate within the visible window, holding the last sample at the edge.

    The 580 joint channels are term-major (all positions then all velocities).
    rotation maps the current predicted body frame into the decision frame.
    """
    if step == 0:
        return command
    offset, remainder = divmod(step, frame_skip)

    def shift(x):
        def hold(n):
            return torch.cat((x[:, n:], x[:, -1:].expand(-1, min(n, 10), -1)), 1)

        return torch.lerp(hold(offset), hold(offset + 1), remainder / frame_skip)

    q, v = command[..., :58].flatten(1).chunk(2, -1)
    joints = torch.cat([shift(x.reshape(-1, 10, 29)).flatten(1) for x in (q, v)], -1)
    axes = shift(command[..., 58:]).reshape(-1, 10, 3, 2)
    relative = rotation.transpose(-1, -2)[:, None] @ axes
    return torch.cat((joints.reshape(-1, 10, 58), relative.flatten(-2)), -1)
