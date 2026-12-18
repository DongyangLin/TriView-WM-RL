# Modifications Copyright (c) 2026 OPPO.

# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
# Ring/window sampling adapted from supermimic_vibed a1508d42 buffer.py;
# see SUPERMIMIC_LICENSE. Added raw-height storage and episode/step identity.
"""Budgeted vector transition ring; latents are always regenerated on sampling."""

from dataclasses import asdict, dataclass
from math import prod

import torch

from .geometry import GeometryAutoencoder
from .state import unflatten_state
from .world_model_loss import WorldModelBatch


@dataclass(frozen=True)
class ReplayConfig:
    steps: int
    num_envs: int
    height_shape: tuple[int, int]
    context_dim: int
    memory_dim: int
    reward_term_names: tuple[str, ...]
    max_bytes: int  # Explicit: raw privileged replay can be very large.
    device: str = "cpu"

    @property
    def reward_terms(self):
        return len(self.reward_term_names)


class WorldModelReplay:
    def __init__(self, config: ReplayConfig, *, schema_id: str):
        if min(config.steps, config.num_envs, config.max_bytes, config.context_dim, config.memory_dim, config.reward_terms) <= 0:
            raise ValueError("Replay sizes/budget must be positive")
        if len(set(config.reward_term_names)) != config.reward_terms:
            raise ValueError("Replay reward component names must be unique")
        self.config, self.schema_id = config, schema_id
        self.spec = self.field_spec(config)
        self.allocated_bytes = config.steps * config.num_envs * sum(
            prod(shape) * torch.empty((), dtype=dtype).element_size() for shape, dtype in self.spec.values())
        if self.allocated_bytes > config.max_bytes:
            raise ValueError(f"Replay needs {self.allocated_bytes} bytes, budget is {config.max_bytes}")
        self.data = {name: torch.empty(config.steps, config.num_envs, *shape, dtype=dtype, device=config.device)
                     for name, (shape, dtype) in self.spec.items()}
        self.ptr, self.size = 0, 0

    @staticmethod
    def field_spec(config):
        return {
            "state": ((71,), torch.float32), "next_state": ((71,), torch.float32),
            "height": (config.height_shape, torch.float32), "next_height": (config.height_shape, torch.float32),
            "context": ((config.context_dim,), torch.float32),
            "memory": ((config.memory_dim,), torch.float32), "next_memory": ((config.memory_dim,), torch.float32),
            "action": ((29,), torch.float32), "control": ((29,), torch.float32),
            "reward": ((), torch.float32), "reward_components": ((config.reward_terms,), torch.float32),
            "terminated": ((), torch.bool), "episode_end": ((), torch.bool), "valid": ((), torch.bool),
            "episode_id": ((), torch.int64), "episode_step": ((), torch.int64),
            "continuation": ((), torch.bool),
        }

    @torch.no_grad()
    def add(self, transition: dict[str, torch.Tensor], *, schema_id: str):
        if schema_id != self.schema_id or set(transition) != self.spec.keys():
            raise ValueError("Replay schema/fields mismatch")
        for name, (shape, dtype) in self.spec.items():
            value = transition[name]
            if value.shape != (self.config.num_envs, *shape) or value.dtype != dtype:
                raise ValueError(f"Replay field {name} shape/dtype mismatch")
        # Do not compact each field with a CUDA boolean index. Check all invariants
        # in one synchronization before overwriting any part of the ring row.
        valid = transition["valid"]
        checks = {"Termination must end episode": (transition["terminated"] & ~transition["episode_end"]).any()}
        for name, (_, dtype) in self.spec.items():
            if dtype.is_floating_point:
                finite = torch.isfinite(transition[name]).reshape(self.config.num_envs, -1).all(1)
                checks[f"Nonfinite valid replay field {name}"] = (valid & ~finite).any()
        match = torch.isclose(transition["reward_components"].sum(-1), transition["reward"], atol=1e-5, rtol=1e-4)
        checks["Weighted reward components do not sum to environment reward"] = (valid & ~match).any()
        failed = torch.stack(tuple(checks.values()))
        if failed.any():
            raise ValueError(tuple(checks)[failed.tolist().index(True)])
        for name, value in transition.items():
            self.data[name][self.ptr].copy_(value.to(self.data[name].device))
        self.ptr = (self.ptr + 1) % self.config.steps
        self.size = min(self.size + 1, self.config.steps)

    def windows(self, starts: torch.Tensor, envs: torch.Tensor, horizon: int, *, fields=None) -> dict[str, torch.Tensor]:
        """Deterministic oldest-relative sample indices, used by random sampling too."""
        if horizon < 1 or starts.ndim != 1 or envs.shape != starts.shape or not starts.numel():
            raise ValueError("Invalid window indices/horizon")
        if ((starts < 0) | (starts + horizon > self.size) | (envs < 0) | (envs >= self.config.num_envs)).any():
            raise ValueError("Window indices outside filled replay")
        device = self.data["reward"].device
        ages = starts.to(device)[:, None] + torch.arange(horizon, device=device)
        rows = (self.ptr - self.size + ages) % self.config.steps
        indices = envs.to(device)[:, None].expand_as(rows)
        metadata = {"valid", "episode_id", "episode_step", "episode_end", "continuation"}
        requested = set(self.data) if fields is None else set(fields) | metadata
        if requested-set(self.data):
            raise ValueError("Unknown replay window field")
        # Tensor advanced indexing already owns its output; another clone
        # doubles multi-GB CPU traffic without improving isolation.
        out = {name: value[rows, indices] for name, value in self.data.items() if name in requested}
        # Never cross an episode, missing step, source intervention, or invalid row.
        continuous = ((out["episode_id"][:, 1:] == out["episode_id"][:, :-1])
                      & (out["episode_step"][:, 1:] == out["episode_step"][:, :-1] + 1)
                      & out["continuation"][:, :-1])
        out["valid"][:, 1:] &= continuous
        return out

    def sample_windows(self, batch_size: int, horizon: int, *, fields=None) -> dict[str, torch.Tensor]:
        if batch_size < 1 or horizon < 1 or horizon > self.size:
            raise ValueError("Not enough replay rows for requested window")
        device = self.data["reward"].device
        return self.windows(torch.randint(self.size - horizon + 1, (batch_size,), device=device),
                            torch.randint(self.config.num_envs, (batch_size,), device=device), horizon, fields=fields)

    def history(self, starts: torch.Tensor, envs: torch.Tensor, length=10):
        """Original SuperMimic start-history lookup, with explicit continuity checks.

        Fill missing pre-episode history with that episode's first real frame.
        Reject overwritten/missing same-episode history instead of inventing it.
        """
        self.windows(starts, envs, 1, fields=())
        device = self.data["reward"].device
        starts, envs = starts.to(device), envs.to(device)
        rows0 = (self.ptr-self.size+starts) % self.config.steps
        episode_step = self.data["episode_step"][rows0, envs]
        back = torch.arange(length-1, -1, -1, device=device)[None, :]
        back = torch.minimum(back, episode_step[:, None])
        if (back > starts[:, None]).any():
            raise ValueError("Replay no longer contains complete policy history")
        rows = (self.ptr-self.size+starts[:, None]-back) % self.config.steps
        ids = envs[:, None].expand_as(rows)
        expected = episode_step[:, None]-back
        if not (self.data["episode_id"][rows, ids] == self.data["episode_id"][rows0, envs][:, None]).all():
            raise ValueError("Policy history crosses an episode boundary")
        if not (self.data["episode_step"][rows, ids] == expected).all():
            raise ValueError("Policy history contains missing steps")
        return {name: self.data[name][rows, ids] for name in getattr(self,"history_fields",("state", "memory", "context", "valid"))}

    def sample_imagination(self, batch_size, horizon, history_length=10, max_attempts=8):
        """Sample complete real histories and H+1 exogenous context schedules.

        Reject missing/overwritten history, episode boundaries and post-reward
        interventions. Endogenous future states are never rollout inputs.
        """
        if min(batch_size, horizon, history_length, max_attempts) < 1 or self.size <= horizon:
            raise ValueError("Insufficient replay for imagined starts")
        device = self.data["reward"].device
        for _ in range(max_attempts):
            count = max(batch_size*2, 32)
            starts = torch.randint(self.size-horizon, (count,), device=device)
            envs = torch.randint(self.config.num_envs, (count,), device=device)
            window = self.windows(starts, envs, horizon+1, fields=())
            good = window["valid"].all(-1) & ~window["episode_end"][:, :horizon].any(-1) & window["continuation"][:, :horizon].all(-1)
            steps = window["episode_step"][:, 0]
            back = torch.minimum(torch.arange(history_length-1, -1, -1, device=device)[None], steps[:, None])
            rows = (self.ptr-self.size+starts[:, None]-back) % self.config.steps
            indices = envs[:, None].expand_as(rows)
            good &= (back <= starts[:, None]).all(-1)
            good &= (self.data["episode_id"][rows, indices] == window["episode_id"][:, :1]).all(-1)
            good &= (self.data["episode_step"][rows, indices] == steps[:, None]-back).all(-1)
            good &= self.data["valid"][rows, indices].all(-1)
            eligible = good.nonzero(as_tuple=True)[0]
            if eligible.numel():
                choice = eligible[torch.randint(eligible.numel(), (batch_size,), device=device)]
                starts, envs = starts[choice], envs[choice]
                return self.windows(starts, envs, horizon+1, fields=getattr(self,"imagination_fields",("state","height","memory","context"))), self.history(starts, envs, history_length), envs
        raise ValueError("No continuous real history/context schedule for imagined starts")

    def state_dict(self):
        # Chronological CPU snapshot without allocating another full replay on
        # CUDA. Synchronous copies own their storage even for CPU replay.
        start=(self.ptr-self.size)%self.config.steps;first=min(self.size,self.config.steps-start)
        data={}
        for name,value in self.data.items():
            out=torch.empty((self.size,*value.shape[1:]),dtype=value.dtype,device='cpu')
            out[:first].copy_(value[start:start+first].detach())
            out[first:].copy_(value[:self.size-first].detach())
            data[name]=out
        return {"config": asdict(self.config), "schema_id": self.schema_id, "size": self.size,"data":data}

    @torch.no_grad()
    def load_state_dict(self, state):
        expected, actual = asdict(self.config), dict(state["config"])
        expected.pop("device"); actual.pop("device")
        if expected != actual or self.schema_id != state["schema_id"]:
            raise ValueError("Replay checkpoint schema/config differs")
        size = int(state["size"])
        if not 0 <= size <= self.config.steps or set(state["data"]) != set(self.data):
            raise ValueError("Invalid replay checkpoint size/fields")
        for name, value in state["data"].items():
            if value.shape != self.data[name][:size].shape or value.dtype != self.data[name].dtype:
                raise ValueError(f"Invalid replay checkpoint field {name}")
        for name, value in state["data"].items():
            self.data[name][:size].copy_(value)
        self.size, self.ptr = size, size % self.config.steps

    @torch.no_grad()
    def to_world_model_batch(self, window: dict[str, torch.Tensor], geometry: GeometryAutoencoder) -> WorldModelBatch:
        """AFTER AE update: encode only finite valid prefixes, never cache latents."""
        valid = window["valid"].clone()
        prefix = torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1] & ~window["episode_end"][:, :-1]), 1)
        valid &= prefix.long().cumprod(1).bool()
        if not valid.any():
            raise ValueError("Window has no valid transitions")
        device = next(geometry.parameters()).device
        # Invalid inputs may contain NaNs: do not even send those rows through AE.
        z = torch.zeros(*valid.shape, *geometry.latent_shape, device=device)
        z1 = torch.zeros_like(z)
        mask = valid.to(device)
        z[mask], z1[mask] = geometry.reencode_transitions(window["height"][valid].to(device), window["next_height"][valid].to(device))
        get = lambda name: window[name].to(device)
        return WorldModelBatch(unflatten_state(get("state")), unflatten_state(get("next_state")), z, z1,
                               get("action"), get("context"), get("reward"), get("terminated"), get("episode_end"),
                               mask, get("memory"), get("next_memory"), get("control"),
                               get("reward_components"), self.config.reward_term_names)
