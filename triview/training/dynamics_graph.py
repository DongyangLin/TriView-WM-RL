"""Fixed-shape CUDA graph for the local WM forward and backward only."""
from dataclasses import fields
from copy import deepcopy

import torch

from .compact_loss import compact_multistep_loss
from .state import PhysicalState


def wm_parameters(model):
    return tuple(p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("sensor.value."))


def wm_branches(model):
    """Separate reduction and clipping views without reordering the optimizer or graph."""
    d = model.dynamics
    sensor = tuple(p for name, p in model.named_parameters()
                   if p.requires_grad and not name.startswith(("dynamics.", "sensor.value.")))
    if not model.config.isolate_contact:
        return sensor, tuple(d.parameters())

    def params(*modules):
        return tuple(p for module in modules for p in module.parameters() if p.requires_grad)

    groups = sensor, params(d.trunk, d.increment, d.ankle), params(d.contact_projection, d.contact, d.impulses)
    flat = sum(groups, ())
    if len(set(flat)) != len(flat) or set(flat) != set(wm_parameters(model)):
        raise RuntimeError("WM clipping groups must partition the optimizer parameters")
    return groups


def capture_view(model):
    """Fresh autograd leaves sharing the live parameters and normalizers."""
    view = deepcopy(model)
    for name, value in model.named_parameters():
        owner, _, key = name.rpartition(".")
        setattr(view.get_submodule(owner), key, torch.nn.Parameter(value.detach(), value.requires_grad))
    for name, value in model.named_buffers():
        owner, _, key = name.rpartition(".")
        setattr(view.get_submodule(owner), key, value)
    return view


class LocalGraph:
    """Fixed tensor inputs. Outputs alias graph storage until the next replay."""

    def __init__(self, pool=None):
        self.pool = pool
        self.graph = None

    def __call__(self, evaluate, *inputs):
        if not inputs[0].is_cuda:
            return evaluate(*inputs)
        if self.graph is None:
            self.inputs = tuple(x.detach().contiguous().clone() for x in inputs)
            device = inputs[0].device
            self.graph = torch.cuda.CUDAGraph()
            capture = torch.cuda.graph(self.graph, pool=self.pool)
            stream = capture.capture_stream
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), torch.random.fork_rng(devices=[device]):
                evaluate(*self.inputs)
            torch.cuda.current_stream(device).wait_stream(stream)
            with capture:
                self.result = evaluate(*self.inputs)
        else:
            for dst, src in zip(self.inputs, inputs, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                    raise ValueError("Changed local CUDA graph input signature")
                dst.copy_(src)
        self.graph.replay()
        return self.result


class DynamicsGraph:
    """No optimizer, clipping, replay sampling or DDP collectives inside capture.

    Replays own their batch storage. Gradients are copied out because all-reduce
    and clipping mutate them, and the next replay reuses all graph allocations.
    RSSM reparameterization uses the graph-aware default CUDA generator.
    """

    def __init__(self, model, task, pool=None):
        self.pool = pool
        self.model = model
        self.task = task
        self.parameters = wm_parameters(model)
        self.graph = None
        self.flat_grad = None

    def _copy_gradients(self):
        """Use one mutable buffer in parameter order, ready for the DDP all-reduce."""
        if self.flat_grad is None:
            sizes = [p.numel() for p in self.parameters]
            self.flat_grad = self.parameters[0].new_empty(sum(sizes))
            self.views = [x.view_as(p) for x, p in zip(self.flat_grad.split(sizes), self.parameters, strict=True)]
        torch._foreach_copy_(self.views, self.gradients)
        for p, view in zip(self.parameters, self.views, strict=True):
            p.grad = view

    def _evaluate(self):
        losses = compact_multistep_loss(self.view, self.task, self.batch)
        grads = torch.autograd.grad(losses["loss"], wm_parameters(self.view))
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
        self.graph = torch.cuda.CUDAGraph()
        capture = torch.cuda.graph(self.graph, pool=self.pool)
        stream = capture.capture_stream
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            # Fresh autograd leaves on the capture stream. The original
            # parameters may already have AccumulateGrad on the default stream.
            # Share storage so Adam and real-data normalizers stay visible.
            self.view = capture_view(self.model)
            with torch.random.fork_rng(devices=[device]):
                for _ in range(3):
                    self._evaluate()
        torch.cuda.current_stream(device).wait_stream(stream)
        with capture:
            self.losses, self.gradients = self._evaluate()

    def backward(self, batch, *, reuse_metrics=False):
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
        # The training loop consumes every scalar before the next replay.
        # Diagnostics retaining older results still get independent snapshots.
        if reuse_metrics:
            self._copy_gradients()
            return self.losses.copy()
        for p, grad in zip(self.parameters, self.gradients, strict=True):
            p.grad = grad.clone()
        return {key: value.clone() for key, value in self.losses.items()}
