"""Single-step residual diffusion conditioned on the Student's visual context."""

from __future__ import annotations

import math
import torch
from torch import nn


class ResidualDiffusion(nn.Module):
    def __init__(self, condition_dim=1024, action_dim=29, hidden_dims=(1536, 1024, 1024),
                 time_dim=64, train_steps=100, inference_steps=8):
        super().__init__()
        if time_dim < 4 or time_dim % 2 or not 1 <= inference_steps <= train_steps:
            raise ValueError("Expected even time_dim >= 4 and 1 <= inference_steps <= train_steps")
        self.train_steps = int(train_steps)
        self.inference_steps = int(inference_steps)
        self.action_dim = int(action_dim)
        self.time_dim = int(time_dim)
        self.time_encoder = nn.Sequential(nn.Linear(time_dim, 128), nn.SiLU(), nn.Linear(128, time_dim))
        layers = []
        width = condition_dim + action_dim + time_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(width, hidden), nn.SiLU()])
            width = hidden
        layers.append(nn.Linear(width, action_dim))
        self.denoiser = nn.Sequential(*layers)
        nn.init.zeros_(self.denoiser[-1].weight)
        nn.init.zeros_(self.denoiser[-1].bias)
        times = torch.linspace(0, 1, train_steps + 1, dtype=torch.float64)
        alpha = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
        alpha = alpha / alpha[0]
        beta = (1 - alpha[1:] / alpha[:-1]).clamp(max=0.999)
        self.register_buffer("alpha_bar", (1 - beta).cumprod(0).float())
        self.register_buffer("target_mean", torch.zeros(action_dim))
        self.register_buffer("target_scale", torch.ones(action_dim))
        self.register_buffer("calibrated", torch.tensor(False))

    @torch.no_grad()
    def calibrate(self, targets):
        """Freeze per-joint statistics from the first globally shared DAgger rollout."""
        if self.calibrated.item():
            return
        values = targets.detach().float()
        moments = torch.cat([values.sum(0), values.square().sum(0), values.new_tensor([len(values)])])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(moments)
        count = moments[-1].clamp_min(1)
        mean = moments[:self.action_dim] / count
        variance = (moments[self.action_dim:-1] / count - mean.square()).clamp_min(0)
        self.target_mean.copy_(mean)
        self.target_scale.copy_(variance.sqrt().clamp_min(0.05))
        self.calibrated.fill_(True)

    def forward(self, noisy, steps, condition):
        half = self.time_dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=noisy.device) / (half - 1))
        phases = steps.float()[:, None] * frequencies[None]
        time = self.time_encoder(torch.cat([phases.sin(), phases.cos()], -1).to(condition.dtype))
        return self.denoiser(torch.cat([noisy, condition, time], -1))

    def training_prediction(self, condition, target):
        if not self.calibrated.item():
            raise RuntimeError("Calibrate residual targets before diffusion training")
        clean = (target.detach() - self.target_mean) / self.target_scale
        steps = torch.randint(self.train_steps, (len(target),), device=target.device)
        alpha = self.alpha_bar[steps, None]
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * torch.randn_like(clean)
        prediction = self(noisy, steps, condition)
        return prediction * self.target_scale + self.target_mean, (prediction - clean).square().mean()

    def sample(self, condition, noise=None):
        """DDIM with eta=0; each control step starts from a fresh Gaussian sample."""
        if not self.calibrated.item():
            return condition.new_zeros((len(condition), self.action_dim))
        sample = (torch.randn((len(condition), self.action_dim), device=condition.device, dtype=condition.dtype)
                  if noise is None else noise)
        schedule = torch.linspace(self.train_steps - 1, 0, self.inference_steps, device=condition.device).round().long()
        for i, step in enumerate(schedule):
            steps = step.expand(len(condition))
            clean = self(sample, steps, condition)
            if i == len(schedule) - 1:
                sample = clean
            else:
                alpha = self.alpha_bar[step]
                previous_alpha = self.alpha_bar[schedule[i + 1]]
                epsilon = (sample - alpha.sqrt() * clean) / (1 - alpha).sqrt()
                sample = previous_alpha.sqrt() * clean + (1 - previous_alpha).sqrt() * epsilon
        return sample * self.target_scale + self.target_mean
