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
    """Capture the rollout before correction and the reusable inner objective afterwards."""

    def __init__(self, pool=None, *, secondary=False):
        self.pool = pool
        self.run = None
        self.signature = None
        self.captures = 0
        self.secondary = secondary
        self.second = None
        self.checked = False
        self.admission_free_gib = None

    @property
    def capture_count(self):
        return self.captures + (self.second.captures if self.second else 0)

    def prepare_second(self, device, *, full_history=False):
        """Decide once after the main graph and optimizer have reached steady state."""
        if self.checked or not self.captures:
            return
        self.checked = True
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(device)
        # 512 x 32 on RTX 4090: ~3.6 GiB for the pool and ~1.8 GiB outside
        # PyTorch. Allow room for Newton and the next update's temporary data.
        self.admission_free_gib = free / 2**30
        # Resuming the ten-frame actor consumed 7.39 GiB during capture alone.
        # Preserve the training stream's 2 GiB headroom for Newton and paired updates.
        required_gib = 9.5 if full_history else 7.25
        if self.admission_free_gib >= required_gib:
            self.second = ActorGraph(secondary=True)

    def release_second(self, *, retry=False):
        self.checked = not retry
        if retry:
            self.admission_free_gib = None
        if self.second is not None:
            self.second = None
            gc.collect()
            torch.cuda.empty_cache()

    def physical_score(self, model, task, belief, state, memory, xi, contexts, actions, residuals, cfg, guard):
        # The inner backward finishes before the next decision. Reuse one graph
        # instead of capturing H copies of the N-step objective and its backward.
        from triview.rssm.model import Belief
        from triview.training.physical_rollout import physical_return

        fixed = (*belief, *state, memory, xi, contexts)
        args = (*(x.detach() for x in fixed), actions, residuals)
        signature = ("physical", id(model), id(task), cfg, guard,
                     tuple((x.shape, x.device, x.dtype, x.requires_grad) for x in args))
        if signature != self.signature:
            self.run = None
            gc.collect()
            torch.cuda.empty_cache()

            def objective(h, z, *inputs):
                initial = PhysicalState(*inputs[:-5])
                m, physics, refs, action, residual = inputs[-5:]
                return physical_return(model, task, Belief(h, z), initial, m, physics, refs,
                                       action, residual, cfg, guard)

            sample = tuple(x.detach().contiguous().clone().requires_grad_(x.requires_grad) for x in args)
            self.run = torch.cuda.make_graphed_callables(objective, sample, num_warmup_iters=1)
            self.signature = signature
            self.captures += 1
        # The score is checked for finiteness after backward releases its pool.
        return self.run(*args).clone()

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
        v1 = getattr(model, "v1", False)
        if v1 and policy.feedback:
            from triview.training.physical_rollout import actor_rollout

            return actor_rollout(model, task, policy, critic, provider, start, contexts, config,
                                 first_delta, flat_identity_coef, score_fn=self.physical_score)
        auxiliary = start.residual_velocity if v1 else start.initial_contact
        if start.sensor_prefix is None or auxiliary is None or not contexts.is_cuda:
            raise ValueError('Actor graph needs CUDA TriView replay with sensor history')
        args = (
            *start.state,
            start.geometry,
            start.memory,
            start.history,
            start.physics,
            auxiliary,
            *start.sensor_prefix,
            contexts,
            first_delta,
        )
        # Nominal forecasts are detached in the rollout. Their supervised
        # gradient is added outside this graph on a separate real replay batch.
        trainable = {
            name: p for name, p in policy.named_parameters()
            if p.requires_grad and not name.startswith("actor.nominal.")
        }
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
            getattr(provider, "camera_capacity", None),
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
                    geometry, memory, history, xi, extra = inputs[6:11]
                    start = CompactStart(
                        PhysicalState(*inputs[:6]),
                        geometry,
                        memory,
                        history,
                        xi,
                        initial_contact=None if v1 else extra,
                        sensor_prefix=inputs[11:-2],
                        residual_velocity=extra if v1 else None,
                    )
                    static_provider.physics = xi
                    return _actor_rollout(
                        model,
                        task,
                        self.policy,
                        critic,
                        static_provider,
                        start,
                        inputs[-2],
                        config,
                        kernels,
                        upper_waist_coef,
                        flat_identity_coef,
                        inputs[-1],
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
                if self.secondary:
                    # Capture cannot reclaim the eager warmup's cached workspace.
                    torch.cuda.empty_cache()
                self.run = torch.cuda.make_graphed_callables(objective, sample, num_warmup_iters=0, pool=self.pool)
            self.signature = signature
            self.captures += 1
        # V6 also needs the energy gradient separately for cross-rank weighting.
        if getattr(model, "dynamics", None) is not None:
            # Each replay overwrites the same gradient buffers. Keep AccumulateGrad
            # from adopting them as parameter.grad across checkpointed sub-batches.
            def owned_grad(x):
                if not x.requires_grad:
                    return x
                view = x.view_as(x)
                view.register_hook(torch.clone)
                return view

            out = self.run(*args[:-1], owned_grad(args[-1]), *(owned_grad(p) for p in trainable.values()))
        else:
            out = self.run(*args, *trainable.values())
        return (*out[:4], *(v.detach() for v in out[4:-1]), out[-1])
