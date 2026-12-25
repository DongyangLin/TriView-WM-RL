"""Command-free online adapter and functional closed-loop RSSM predictions."""

from typing import NamedTuple, Protocol

import torch
from torch import nn

from . import vision
from .decoders import VisualBelief
from .model import Belief


class Preview(Protocol):
    """A base snapshot forks a private, differentiable branch for each candidate."""

    differentiable: bool

    def fork(self) -> "Preview": ...
    def step(self, frame: torch.Tensor, k: int) -> torch.Tensor: ...


class Snapshot(NamedTuple):
    belief: VisualBelief
    camera: vision.Vision
    action: torch.Tensor
    base: torch.Tensor
    previous: torch.Tensor
    anchor: torch.Tensor
    reset: torch.Tensor


class Prediction(NamedTuple):
    memory: torch.Tensor
    latent: torch.Tensor
    proprio: torch.Tensor
    actions: torch.Tensor
    bases: torch.Tensor
    visual: torch.Tensor

    def endpoint(self):
        return Belief(self.memory[:, -1], self.latent[:, -1])


def closed_loop(sensor, actor, depth, belief, camera, preview: Preview, action):
    """Four prior transitions, three new decisions. No commit or posterior update."""
    if not callable(getattr(preview, "fork", None)):
        raise ValueError("Four-step safety scoring requires a forkable base preview")
    branch = preview.fork()
    if not callable(getattr(branch, "step", None)):
        raise ValueError("Base preview must implement step(frame, k)")
    b = Belief(*belief[:2])
    frames, phase, delay = camera
    visual = belief.visual
    memory, latent, props, actions, bases, features = [], [], [], [], [], []
    for k in range(1, 5):
        actions.append(action)
        h = sensor.advance(b, action)
        b = Belief(h, sensor.prior(h).mean)
        prop = sensor.proprio(h)
        memory.append(h)
        latent.append(b.latent)
        props.append(prop)
        if k == 4:
            break
        frame = torch.cat((prop[:, 3:64], action, prop[:, 64:]), -1)
        fresh = phase.bool()
        image = depth(h).reshape(-1, 18, 32)
        frames = vision.push(frames, image, fresh, torch.zeros_like(fresh))
        visual = torch.where(fresh[:, None], sensor.encode(vision.visible(frames, delay)), visual)
        features.append(visual)
        phase = 1 - phase
        base = branch.step(frame, k)
        bases.append(base)
        action = base + actor(sensor, VisualBelief(*b, visual), frame, base)
    return Prediction(*(torch.stack(xs, 1) for xs in (memory, latent, props, actions, bases, features)))


def replay_history(prefix):
    """Pad from the first actual frame, respecting the current episode boundary."""
    frames, _, steps = prefix[:3]
    back = torch.arange(9, -1, -1, device=frames.device)
    index = frames.shape[1] - 1 - torch.minimum(back, steps[:, -1, None])
    return frames.gather(1, index[..., None].expand(-1, -1, 93))


def current_frame(executed, reset, observation):
    previous = torch.where(reset[:, None], 0., executed)
    return torch.cat((observation[:, :61], previous, observation[:, 61:]), -1)


class Adapter(nn.Module):
    """Standalone adapter. Call forward once per real frame, then optionally select."""

    def __init__(self, sensor, actor, depth, costs):
        super().__init__()
        self.sensor, self.actor, self.depth, self.costs = sensor, actor, depth, costs

    def initial(self, n):
        zeros = self.sensor.scale.new_zeros
        return tuple(zeros((n, *shape)) for shape in ((192,), (48,), (29,), (vision.HISTORY, 18, 32)))

    def forward(self, h, z, last_base, frames, executed, reset, observation, depth, base_action, fresh, delay):
        frame = current_frame(executed, reset, observation)
        previous = frame[:, 61:90]
        anchor = torch.where(reset[:, None], 0., previous - last_base)
        frames = vision.push(frames, vision.normalize(depth), fresh, reset)
        camera = vision.Vision(frames, (~fresh).long(), delay)
        memory = self.sensor.commit(Belief(h, z), previous, reset)
        belief = self.sensor.observe(memory, frame, camera.stack())
        action = base_action + self.actor(self.sensor, belief, frame, base_action)
        snapshot = Snapshot(belief, camera, action, base_action, previous, anchor, reset)
        return snapshot, (memory, belief.latent, base_action, frames)

    def forecast(self, snapshot, preview, action):
        return closed_loop(self.sensor, self.actor, self.depth, snapshot.belief, snapshot.camera, preview, action)

    def score(self, snapshot, preview, action):
        prediction = self.forecast(snapshot, preview, action)
        before = Belief(*snapshot.belief[:2])
        q = self.sensor.value(before, action, prediction.endpoint())
        cost = self.costs.analytic(action, snapshot.base, snapshot.previous, snapshot.anchor,
                                   self.costs.gate(self.sensor, before))
        return q + cost, prediction

    def select(self, snapshot, preview, p90=None):
        from triview.evaluation.value_step import select_branch
        return select_branch(self, snapshot, preview, p90)
