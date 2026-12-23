"""Frozen v1.11 counterfactuals. Only the proposed action is a differentiation variable."""

import torch
from torch import nn

from triview.rssm.model import Belief


def prediction(sensor, belief, command, action):
    """Match the posterior branch trained in sequence_loss, without detaching the successor."""
    h = sensor.advance(belief, action)
    following = Belief(h, sensor.prior(h).mean)
    return sensor.reward(belief, action, following, command)


@torch.enable_grad()
def ascent(sensor, belief, command, action):
    current = Belief(belief.memory.detach(), belief.latent.detach())
    a = action.detach().requires_grad_()
    groups = prediction(sensor, current, command.detach(), a)
    grad = torch.autograd.grad(groups.sum(), a)[0]
    rms = grad.float().square().mean(-1, keepdim=True).sqrt()
    valid = torch.isfinite(rms) & (rms > 1.0e-8) & torch.isfinite(groups).all(-1, keepdim=True)
    direction = torch.where(valid, grad / rms.clamp_min(1.0e-8), 0.0)
    return direction, grad, groups.detach()


class CorrectedController(nn.Module):
    """Discard the candidate memory. The next observation commits the actual executed action."""

    def __init__(self, controller, step):
        super().__init__()
        self.controller = controller
        self.step = step

    @property
    def sensor(self):
        return self.controller.sensor

    def initial(self, batch_size):
        return self.controller.initial(batch_size)

    @torch.no_grad()
    def forward(
        self, h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay
    ):
        action, *cache = self.controller(
            h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay
        )
        direction, _, _ = ascent(self.sensor, Belief(*cache[:2]), reference, action)
        return (action + self.step * direction, *cache)
