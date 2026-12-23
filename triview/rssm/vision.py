"""Depth Student clock and image format. No simulator dependencies in the controller."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

HISTORY = 32
FEATURES = 96
CONTRACT = dict(
    raw_hw=(36, 64),
    crop=(18, 36, 16, 48),
    depth_m=2.5,
    history=HISTORY,
    frame_ages=tuple(range(27, -1, -3)),
    delay="uniform_0_1_before_index_truncation",
    period_s=1 / 30,
    control_steps=2,
    noise="student_dagger_v1",
    geometry="g1_visual_mesh",
)


def normalize(raw):
    """Metric optical Z. Missing pixels (including zero) remain missing."""
    return raw[..., 18:36, 16:48].nan_to_num().clamp(0.0, 2.5) / 2.5


def indices(delay):
    # InstinctLab casts the final floating point index, not the delay.
    offset = torch.arange(27, -1, -3, device=delay.device)
    return (HISTORY - offset - delay[..., None] - 1).long()


def visible(history, delay):
    return history.gather(1, indices(delay)[:, :, None, None].expand(-1, -1, 18, 32))


def push(history, image, fresh, reset):
    updated = torch.cat((history[:, 1:], image[:, None]), 1)
    return torch.where(
        reset[:, None, None, None], image[:, None], torch.where(fresh[:, None, None, None], updated, history)
    )


class Vision(NamedTuple):
    history: torch.Tensor
    phase: torch.Tensor
    delay: torch.Tensor

    def stack(self):
        return visible(self.history, self.delay)


def start_vision(prefix):
    return Vision(prefix[4][:, -HISTORY:], prefix[5], prefix[6]) if len(prefix) > 4 else None


def encoder():
    # Keep a spatial grid until the projection to the common feature vector.
    return nn.Sequential(
        nn.Conv2d(10, 16, 5, stride=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(24 * 3 * 4, FEATURES),
        nn.LayerNorm(FEATURES),
        nn.SiLU(),
    )


def blur(image):
    # Separable 3x3 Gaussian, sigma=1, reflection padding (torchvision).
    edge = 0.274068619061197
    x = F.pad(image[:, None], (1, 1, 1, 1), mode="reflect")[:, 0]
    x = edge * (x[:, :, :-2] + x[:, :, 2:]) + (1 - 2 * edge) * x[:, :, 1:-1]
    return edge * (x[:, :-2] + x[:, 2:]) + (1 - 2 * edge) * x[:, 1:-1]


def stereo(raw, far, near, sparks, block, value):
    close = raw < 0.12
    vertical = close.sum(-2, keepdim=True) > 0.6 * raw.shape[-2]
    regular = raw + torch.where(raw > 2.0, far * 0.08, near * 0.02)
    return torch.where(close, torch.where(vertical, value * block, (sparks < 0.02).float() * 3000.0), regular)


class RolloutCamera:
    """Private image ring for no-grad camera measurements in imagined trajectories."""

    def __init__(self, view):
        self.history = view.history.clone(memory_format=torch.contiguous_format)
        self.phase = view.phase
        self.delay = view.delay
        self.env = torch.arange(len(self.phase), device=self.phase.device)
        self.head = torch.zeros_like(self.phase, dtype=torch.long)
        self.indices = indices(self.delay)

    def push(self, image, rows=None):
        # Every training camera image is detached. CNN inputs below are owned
        # gathers, so later overwrites cannot disturb backward or graph replay.
        slot = self.env, self.head
        self.history[slot] = torch.where(self.phase.bool()[:, None, None], image, self.history[slot])
        self.head = (self.head + self.phase.long()) % HISTORY
        self.phase = 1 - self.phase
        env = self.env if rows is None else rows
        columns = (self.indices + self.head[:, None]) % HISTORY
        return self.history[env[:, None], columns if rows is None else columns[rows]]
