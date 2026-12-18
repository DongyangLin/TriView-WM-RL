"""Fixed-shape CUDA graph for the local WM forward and backward only."""
from dataclasses import fields
from copy import deepcopy

import torch

from .compact_loss import compact_multistep_loss
from .state import PhysicalState


class DynamicsGraph:
    """No optimizer, clipping, replay sampling or DDP collectives inside capture.

    Replays own their batch storage. Gradients are copied out because all-reduce
    and clipping mutate them, and the next replay reuses all graph allocations.
    RSSM reparameterization uses the graph-aware default CUDA generator.
    """

    def __init__(self, model, task):
        self.model = model
        self.task = task
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.graph = None

    def _evaluate(self):
        losses = compact_multistep_loss(self.view, self.task, self.batch)
        grads = torch.autograd.grad(losses["loss"], self.view.parameters())
        return {key: value.detach() for key, value in losses.items()}, grads

    def _capture(self, batch):
        device = batch.action.device
        if device.type != "cuda":
            raise ValueError("WM graph replay requires CUDA batches")
        def clone(value):
            if isinstance(value, PhysicalState):
                return PhysicalState(*(clone(x) for x in value))
            if isinstance(value, tuple) and all(torch.is_tensor(x) for x in value):
                return tuple(clone(x) for x in value)
            return value.detach().clone() if torch.is_tensor(value) else value
        self.batch = type(batch)(**{f.name: clone(getattr(batch, f.name)) for f in fields(batch)})
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            # Fresh autograd leaves on the capture stream. The original
            # parameters may already have AccumulateGrad on the default stream.
            # Share storage so Adam and real-data normalizers stay visible.
            self.view = deepcopy(self.model)
            for name, value in self.model.named_parameters():
                owner, _, key = name.rpartition(".")
                setattr(self.view.get_submodule(owner), key, torch.nn.Parameter(value.detach()))
            for name, value in self.model.named_buffers():
                owner, _, key = name.rpartition(".")
                setattr(self.view.get_submodule(owner), key, value)
            with torch.random.fork_rng(devices=[device]):
                for _ in range(3):
                    self._evaluate()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.losses, self.gradients = self._evaluate()

    def backward(self, batch):
        if self.graph is None:
            self._capture(batch)
        else:
            for field in fields(batch):
                old = getattr(self.batch, field.name)
                new = getattr(batch, field.name)
                tensor_tuple = isinstance(old, tuple) and all(torch.is_tensor(x) for x in old)
                if not isinstance(old, torch.Tensor) and not tensor_tuple:
                    if old != new:
                        raise ValueError(f"Changed static field {field.name}")
                    continue
                if isinstance(old, torch.Tensor):
                    old, new = (old,), (new,)
                for dst, src in zip(old, new, strict=True):
                    if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                        raise ValueError(f"Changed tensor signature for {field.name}")
                    dst.copy_(src)
        self.graph.replay()
        for p, grad in zip(self.parameters, self.gradients, strict=True):
            p.grad = grad.clone()
        return {key: value.clone() for key, value in self.losses.items()}
