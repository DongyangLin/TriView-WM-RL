"""Immutable task constants reused in eager rollouts and CUDA graph capture."""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _constant(device, dtype, values):
    with torch.inference_mode(False):
        return torch.tensor(values, dtype=dtype, device=device)


def values_like(x, values):
    if torch.compiler.is_compiling():
        return x.new_tensor(values)
    return _constant(x.device, x.dtype, tuple(values))


def indices_like(x, indices):
    if torch.compiler.is_compiling():
        return indices
    return _constant(x.device, torch.long, tuple(indices))
