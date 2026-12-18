# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
"""Graph the differentiable rollout only. NCCL, clipping, Adam and critic updates remain eager."""
from copy import copy
import gc

import torch
from torch import nn

from triview.training.compact_trainer import CompactStart, _actor_rollout
from triview.training.state import PhysicalState


class ActorGraph:
    """One fixed-shape pair of CUDA graphs, recaptured when FiLM becomes active."""

    def __init__(self):
        self.run = None
        self.signature = None
        self.captures = 0

    def __call__(
        self,
        model,
        task,
        policy,
        critic,
        provider,
        start,
        contexts,
        config,
        kernels,
        upper_waist_coef,
        flat_identity_coef,
        first_delta,
    ):
        if start.sensor_prefix is None or start.initial_contact is None or not contexts.is_cuda:
            raise ValueError('Actor graph needs CUDA TriView replay with sensor history')
        args = (
            *start.state,
            start.geometry,
            start.memory,
            start.history,
            start.physics,
            start.initial_contact,
            *start.sensor_prefix,
            contexts,
            first_delta,
        )
        trainable = {name: p for name, p in policy.named_parameters() if p.requires_grad}
        signature = (
            policy.feedback,
            config,
            upper_waist_coef,
            flat_identity_coef,
            tuple((k, id(v)) for k, v in trainable.items()),
            id(model),
            id(task),
            id(policy),
            id(critic),
            id(provider.noise),
            tuple((v.shape, v.dtype, v.device, v.requires_grad) for v in args),
        )
        if self.signature != signature:
            if self.run is not None:
                self.run = None
                gc.collect()
                torch.cuda.empty_cache()
            static_provider = copy(provider)

            class LocalObjective(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.policy = policy

                def forward(self, *inputs):
                    geometry, memory, history, xi, contact = inputs[6:11]
                    start = CompactStart(
                        PhysicalState(*inputs[:6]),
                        geometry,
                        memory,
                        history,
                        xi,
                        None,
                        contact,
                        inputs[11:14],
                    )
                    static_provider.physics = xi
                    return _actor_rollout(
                        model,
                        task,
                        self.policy,
                        critic,
                        static_provider,
                        start,
                        inputs[14],
                        config,
                        kernels,
                        upper_waist_coef,
                        flat_identity_coef,
                        inputs[15],
                    )

            # The static inputs must never alias replay, its history, or each
            # other. In particular the next replay may select different envs.
            sample = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in args)
            # The optimizer and the capture use distinct autograd leaves on
            # their respective streams, sharing the actual parameter storage.
            sample += tuple(p.detach().requires_grad_() for p in trainable.values())
            local = LocalObjective()
            count = len(args)
            keys = tuple('policy.' + k for k in trainable)

            def objective(*inputs):
                weights = dict(zip(keys, inputs[count:], strict=True))
                return torch.func.functional_call(local, weights, inputs[:count])

            def warmup():
                # Keep the warmup autograd graph local. Holding even one output
                # alive during capture can retain leaves from the warmup stream.
                outputs = tuple(v for v in objective(*sample)[:4] if v.requires_grad)
                leaves = tuple(v for v in sample if v.requires_grad)
                torch.autograd.grad(outputs, leaves, tuple(torch.ones_like(x) for x in outputs))

            with torch.random.fork_rng(devices=[contexts.device]):
                stream = torch.cuda.Stream(device=contexts.device)
                stream.wait_stream(torch.cuda.current_stream(contexts.device))
                with torch.cuda.stream(stream):
                    warmup()
                torch.cuda.current_stream(contexts.device).wait_stream(stream)
                self.run = torch.cuda.make_graphed_callables(objective, sample, num_warmup_iters=0)
            self.signature = signature
            self.captures += 1
        # Only the four objectives feed the optimizer. The remaining outputs
        # are diagnostics or detached critic training data.
        out = self.run(*args, *trainable.values())
        return (*out[:4], *(v.detach() for v in out[4:]))
