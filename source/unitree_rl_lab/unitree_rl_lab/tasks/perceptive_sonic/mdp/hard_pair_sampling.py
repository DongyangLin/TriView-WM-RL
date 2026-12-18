"""Hard-pair difficulty buffer + rank-based replay sampling (PosTrack).

Pair identity: ``(motion_key, window_bin, terrain_type, terrain_level)``.
``window_bin = floor(t0 / bin_s)`` (default 5 s) so long-clip horizon starts
do not collapse into one priority. Priority ``S`` is an EMA of difficulty
``D = 1 - Q_anchor``, where ``Q_anchor`` is the weight-normalized
``track_sonic_anchor_pos_xy`` episode sum over the **reset-frozen**
``T_target = min(episode_length_s, T_clip - t0)`` (see curriculum
``_hard_pair_anchor_xy_difficulty``). Sampling uses rank weights
``rank^{-alpha}``.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
import torch

DEFAULT_EMA_ETA = 0.15
DEFAULT_RANK_ALPHA = 0.25
DEFAULT_BUFFER_CAPACITY = 20000
DEFAULT_INSERT_THRESHOLD = 0.25
DEFAULT_HARD_PROB = 0.5
DEFAULT_BATCH_PIN_FRAC = 0.0
DEFAULT_WINDOW_BIN_S = 5.0


@dataclass(frozen=True)
class HardPairKey:
    motion_key: str
    window_bin: int
    terrain_type: int
    terrain_level: int

    def as_tuple(self) -> tuple[str, int, int, int]:
        return (
            self.motion_key,
            int(self.window_bin),
            int(self.terrain_type),
            int(self.terrain_level),
        )


def window_bin_from_start_frame(
    start_frame: int | float, *, fps: float = 50.0, bin_s: float = DEFAULT_WINDOW_BIN_S
) -> int:
    """``floor(t0_s / bin_s)`` with ``t0_s = start_frame / fps``."""
    fps_f = max(float(fps), 1e-06)
    bin_f = max(float(bin_s), 1e-06)
    return int(float(start_frame) / (fps_f * bin_f))


def sample_start_frame_in_window_bin(
    total_frames: int,
    horizon_frames: int,
    window_bin: int,
    *,
    fps: float = 50.0,
    bin_s: float = DEFAULT_WINDOW_BIN_S,
    generator: torch.Generator | None = None,
) -> int:
    """Uniform start in the bin interval, clamped so ``[t0, t0+H]`` fits the clip."""
    t = max(int(total_frames), 1)
    h = max(int(horizon_frames), 1)
    max_start = max(0, t - h)
    bin_frames = max(int(round(float(bin_s) * float(fps))), 1)
    lo = max(0, int(window_bin) * bin_frames)
    hi = max(lo + 1, (int(window_bin) + 1) * bin_frames)
    lo = min(lo, max_start)
    hi = min(hi, max_start + 1)
    if hi <= lo:
        return int(lo)
    if hi - lo == 1:
        return int(lo)
    return int(torch.randint(lo, hi, (1,), generator=generator).item())


def rank_sampling_weights(
    n: int,
    alpha: float = DEFAULT_RANK_ALPHA,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``w_i = rank_i^{-alpha}`` for ranks ``1..n`` (already sorted hardest-first)."""
    if n <= 0:
        return torch.zeros(0, device=device, dtype=dtype)
    ranks = torch.arange(1, n + 1, device=device, dtype=dtype)
    return ranks.pow(-float(alpha))


def rank_sampling_probabilities(
    n: int,
    alpha: float = DEFAULT_RANK_ALPHA,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    weights = rank_sampling_weights(n, alpha, device=device, dtype=dtype)
    total = weights.sum()
    if float(total) <= 0.0:
        return torch.full((n,), 1.0 / max(n, 1), device=device, dtype=dtype)
    return weights / total


def ema_update(s: torch.Tensor, d: torch.Tensor, eta: float) -> torch.Tensor:
    """``S ← (1-η)S + η D``."""
    e = float(eta)
    return (1.0 - e) * s + e * d


def _as_key_tuple(key: HardPairKey | tuple) -> tuple[str, int, int, int]:
    if isinstance(key, HardPairKey):
        return key.as_tuple()
    if len(key) == 4:
        return (str(key[0]), int(key[1]), int(key[2]), int(key[3]))
    if len(key) == 3:
        return (str(key[0]), 0, int(key[1]), int(key[2]))
    raise ValueError(f"hard-pair key must have 3 or 4 fields, got {key!r}")


class HardPairBuffer:
    """Bounded ``(motion, window_bin, terrain_type, level)`` priority buffer."""

    def __init__(
        self,
        capacity: int = DEFAULT_BUFFER_CAPACITY,
        *,
        eta: float = DEFAULT_EMA_ETA,
        rank_alpha: float = DEFAULT_RANK_ALPHA,
        insert_threshold: float = DEFAULT_INSERT_THRESHOLD,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity = max(int(capacity), 1)
        self.eta = float(eta)
        self.rank_alpha = float(rank_alpha)
        self.insert_threshold = float(insert_threshold)
        self.device = torch.device(device)
        self._key_to_idx: dict[tuple[str, int, int, int], int] = {}
        self.motion_keys: list[str] = []
        self.window_bins = torch.zeros(0, device=self.device, dtype=torch.long)
        self.terrain_types = torch.zeros(0, device=self.device, dtype=torch.long)
        self.terrain_levels = torch.zeros(0, device=self.device, dtype=torch.long)
        self.priority = torch.zeros(0, device=self.device, dtype=torch.float32)
        self.n_updates = torch.zeros(0, device=self.device, dtype=torch.long)
        self.last_d = torch.zeros(0, device=self.device, dtype=torch.float32)
        self.stats = {
            "inserts": 0,
            "updates": 0,
            "evictions": 0,
            "rejected_inserts": 0,
            "hard_miss_updates": 0,
            "clears": 0,
        }

    def __len__(self) -> int:
        return len(self.motion_keys)

    def clear(self) -> int:
        """Drop all pairs (e.g. on GPU motion-batch reload). Returns prior size."""
        n = len(self)
        self._key_to_idx.clear()
        self.motion_keys = []
        self.window_bins = torch.zeros(0, device=self.device, dtype=torch.long)
        self.terrain_types = torch.zeros(0, device=self.device, dtype=torch.long)
        self.terrain_levels = torch.zeros(0, device=self.device, dtype=torch.long)
        self.priority = torch.zeros(0, device=self.device, dtype=torch.float32)
        self.n_updates = torch.zeros(0, device=self.device, dtype=torch.long)
        self.last_d = torch.zeros(0, device=self.device, dtype=torch.float32)
        self.clear_stats()
        self.stats["clears"] = int(self.stats.get("clears", 0)) + 1
        return n

    def clear_stats(self) -> None:
        for key in self.stats:
            if key == "clears":
                continue
            self.stats[key] = 0

    def _append_slot(
        self,
        motion_key: str,
        window_bin: int,
        terrain_type: int,
        terrain_level: int,
        priority: float,
        d: float,
    ) -> None:
        idx = len(self.motion_keys)
        self._key_to_idx[motion_key, int(window_bin), int(terrain_type), int(terrain_level)] = idx
        self.motion_keys.append(str(motion_key))
        self.window_bins = torch.cat(
            [
                self.window_bins,
                torch.tensor([int(window_bin)], device=self.device, dtype=torch.long),
            ]
        )
        self.terrain_types = torch.cat(
            [
                self.terrain_types,
                torch.tensor([int(terrain_type)], device=self.device, dtype=torch.long),
            ]
        )
        self.terrain_levels = torch.cat(
            [
                self.terrain_levels,
                torch.tensor([int(terrain_level)], device=self.device, dtype=torch.long),
            ]
        )
        self.priority = torch.cat(
            [
                self.priority,
                torch.tensor([float(priority)], device=self.device, dtype=torch.float32),
            ]
        )
        self.n_updates = torch.cat(
            [self.n_updates, torch.tensor([1], device=self.device, dtype=torch.long)]
        )
        self.last_d = torch.cat(
            [self.last_d, torch.tensor([float(d)], device=self.device, dtype=torch.float32)]
        )

    def _overwrite_slot(
        self,
        idx: int,
        motion_key: str,
        window_bin: int,
        terrain_type: int,
        terrain_level: int,
        priority: float,
        d: float,
    ) -> None:
        old_key = (
            self.motion_keys[idx],
            int(self.window_bins[idx].item()),
            int(self.terrain_types[idx].item()),
            int(self.terrain_levels[idx].item()),
        )
        self._key_to_idx.pop(old_key, None)
        new_key = (str(motion_key), int(window_bin), int(terrain_type), int(terrain_level))
        self._key_to_idx[new_key] = idx
        self.motion_keys[idx] = str(motion_key)
        self.window_bins[idx] = int(window_bin)
        self.terrain_types[idx] = int(terrain_type)
        self.terrain_levels[idx] = int(terrain_level)
        self.priority[idx] = float(priority)
        self.n_updates[idx] = 1
        self.last_d[idx] = float(d)

    def update_existing(self, key: HardPairKey | tuple, d: float) -> bool:
        """Hard-episode path: EMA-update only if the pair is already buffered."""
        tup = _as_key_tuple(key)
        idx = self._key_to_idx.get(tup)
        if idx is None:
            self.stats["hard_miss_updates"] += 1
            return False
        old = self.priority[idx]
        self.priority[idx] = ema_update(old, torch.tensor(float(d), device=self.device), self.eta)
        self.n_updates[idx] += 1
        self.last_d[idx] = float(d)
        self.stats["updates"] += 1
        return True

    def insert_or_update(self, key: HardPairKey | tuple, d: float) -> str:
        """Base-episode discovery: update existing or insert if hard enough."""
        tup = _as_key_tuple(key)
        motion_key, window_bin, terrain_type, terrain_level = tup
        d = float(d)
        idx = self._key_to_idx.get(tup)
        if idx is not None:
            old = self.priority[idx]
            self.priority[idx] = ema_update(old, torch.tensor(d, device=self.device), self.eta)
            self.n_updates[idx] += 1
            self.last_d[idx] = d
            self.stats["updates"] += 1
            return "update"
        if len(self) < self.capacity:
            self._append_slot(motion_key, window_bin, terrain_type, terrain_level, d, d)
            self.stats["inserts"] += 1
            return "insert"
        if d < self.insert_threshold:
            self.stats["rejected_inserts"] += 1
            return "reject"
        min_idx = int(torch.argmin(self.priority).item())
        min_s = float(self.priority[min_idx].item())
        if d <= min_s:
            self.stats["rejected_inserts"] += 1
            return "reject"
        self._overwrite_slot(min_idx, motion_key, window_bin, terrain_type, terrain_level, d, d)
        self.stats["evictions"] += 1
        self.stats["inserts"] += 1
        return "replace"

    def eligible_indices(
        self,
        max_level: int | torch.Tensor,
        loaded_motion_keys: Iterable[str] | Mapping[str, int] | set[str],
    ) -> torch.Tensor:
        """Indices with ``terrain_level <= max_level`` and motion currently loaded."""
        if len(self) == 0:
            return torch.zeros(0, device=self.device, dtype=torch.long)
        if isinstance(loaded_motion_keys, Mapping):
            loaded = set(loaded_motion_keys.keys())
        else:
            loaded = set(loaded_motion_keys)
        loaded_mask = torch.tensor(
            [k in loaded for k in self.motion_keys], device=self.device, dtype=torch.bool
        )
        if torch.is_tensor(max_level):
            level_cap = (
                int(max_level.item()) if max_level.numel() == 1 else int(max_level.max().item())
            )
        else:
            level_cap = int(max_level)
        level_mask = self.terrain_levels <= level_cap
        return torch.where(loaded_mask & level_mask)[0]

    def sample(
        self,
        n: int,
        *,
        max_levels: torch.Tensor,
        loaded_motion_keys: Mapping[str, int] | Sequence[str] | set[str],
        generator: torch.Generator | None = None,
    ) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rank-sample ``n`` pairs under per-env level caps.

        Returns
        ``(motion_keys, window_bins, terrain_types, terrain_levels, valid)``.
        """
        n = int(n)
        device = max_levels.device
        out_keys = [""] * n
        out_bins = torch.full((n,), -1, device=device, dtype=torch.long)
        out_types = torch.full((n,), -1, device=device, dtype=torch.long)
        out_levels = torch.full((n,), -1, device=device, dtype=torch.long)
        valid = torch.zeros(n, device=device, dtype=torch.bool)
        if n <= 0 or len(self) == 0:
            return (out_keys, out_bins, out_types, out_levels, valid)
        if isinstance(loaded_motion_keys, Mapping):
            loaded_set = set(loaded_motion_keys.keys())
        else:
            loaded_set = set(loaded_motion_keys)
        loaded_mask = torch.tensor(
            [k in loaded_set for k in self.motion_keys], device=self.device, dtype=torch.bool
        )
        if not bool(loaded_mask.any()):
            return (out_keys, out_bins, out_types, out_levels, valid)
        caps = max_levels.detach().to(device="cpu", dtype=torch.long)
        unique_caps = torch.unique(caps)
        cache: dict[int, torch.Tensor] = {}
        for cap in unique_caps.tolist():
            cap_i = int(cap)
            elig = torch.where(loaded_mask & (self.terrain_levels <= cap_i))[0]
            if elig.numel() == 0:
                cache[cap_i] = elig
                continue
            order = torch.argsort(self.priority[elig], descending=True)
            cache[cap_i] = elig[order]
        for i in range(n):
            cap_i = int(caps[i].item())
            ordered = cache.get(cap_i)
            if ordered is None or ordered.numel() == 0:
                continue
            probs = rank_sampling_probabilities(
                int(ordered.numel()), self.rank_alpha, device=self.device
            )
            choice = torch.multinomial(probs, 1, generator=generator).item()
            idx = int(ordered[choice].item())
            out_keys[i] = self.motion_keys[idx]
            out_bins[i] = int(self.window_bins[idx].item())
            out_types[i] = int(self.terrain_types[idx].item())
            out_levels[i] = int(self.terrain_levels[idx].item())
            valid[i] = True
        return (out_keys, out_bins, out_types, out_levels, valid)

    def top_motion_keys(self, n: int) -> list[str]:
        """Distinct motion keys with highest pair priority (legacy pin helper)."""
        if len(self) == 0 or n <= 0:
            return []
        order = torch.argsort(self.priority, descending=True)
        seen: set[str] = set()
        out: list[str] = []
        for idx in order.tolist():
            key = self.motion_keys[int(idx)]
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
            if len(out) >= int(n):
                break
        return out

    def summary_scalars(self, device: torch.device | str | None = None) -> dict[str, torch.Tensor]:
        """Scalar tensors for TensorBoard / curriculum extras."""
        dev = torch.device(device) if device is not None else self.device
        n = len(self)
        if n == 0:
            zeros = {
                "buffer_size": torch.zeros((), device=dev),
                "mean_S": torch.zeros((), device=dev),
                "p90_S": torch.zeros((), device=dev),
                "max_S": torch.zeros((), device=dev),
                "min_S": torch.zeros((), device=dev),
            }
        else:
            s = self.priority.float()
            zeros = {
                "buffer_size": torch.tensor(float(n), device=dev),
                "mean_S": s.mean().to(device=dev),
                "p90_S": torch.quantile(s, 0.9).to(device=dev),
                "max_S": s.max().to(device=dev),
                "min_S": s.min().to(device=dev),
            }
        for name, value in self.stats.items():
            zeros[f"stat_{name}"] = torch.tensor(float(value), device=dev)
        return zeros

    def state_dict(self) -> dict:
        """CPU checkpoint payload for strict resume."""
        return {
            "capacity": int(self.capacity),
            "eta": float(self.eta),
            "rank_alpha": float(self.rank_alpha),
            "insert_threshold": float(self.insert_threshold),
            "motion_keys": list(self.motion_keys),
            "window_bins": self.window_bins.detach().cpu().clone(),
            "terrain_types": self.terrain_types.detach().cpu().clone(),
            "terrain_levels": self.terrain_levels.detach().cpu().clone(),
            "priority": self.priority.detach().cpu().clone(),
            "n_updates": self.n_updates.detach().cpu().clone(),
            "last_d": self.last_d.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict | None) -> None:
        if not state:
            return
        self.capacity = max(int(state.get("capacity", self.capacity)), 1)
        self.eta = float(state.get("eta", self.eta))
        self.rank_alpha = float(state.get("rank_alpha", self.rank_alpha))
        self.insert_threshold = float(state.get("insert_threshold", self.insert_threshold))
        keys = [str(k) for k in state.get("motion_keys", [])]
        n = len(keys)
        self.motion_keys = keys
        bins = state.get("window_bins", None)
        if bins is None:
            self.window_bins = torch.zeros(n, device=self.device, dtype=torch.long)
        else:
            self.window_bins = torch.as_tensor(bins, device=self.device, dtype=torch.long).reshape(
                n
            )
        self.terrain_types = torch.as_tensor(
            state.get("terrain_types", []), device=self.device, dtype=torch.long
        ).reshape(n)
        self.terrain_levels = torch.as_tensor(
            state.get("terrain_levels", []), device=self.device, dtype=torch.long
        ).reshape(n)
        self.priority = torch.as_tensor(
            state.get("priority", []), device=self.device, dtype=torch.float32
        ).reshape(n)
        self.n_updates = torch.as_tensor(
            state.get("n_updates", []), device=self.device, dtype=torch.long
        ).reshape(n)
        self.last_d = torch.as_tensor(
            state.get("last_d", []), device=self.device, dtype=torch.float32
        ).reshape(n)
        self._key_to_idx = {
            (
                self.motion_keys[i],
                int(self.window_bins[i].item()),
                int(self.terrain_types[i].item()),
                int(self.terrain_levels[i].item()),
            ): i
            for i in range(n)
        }
        self.clear_stats()
