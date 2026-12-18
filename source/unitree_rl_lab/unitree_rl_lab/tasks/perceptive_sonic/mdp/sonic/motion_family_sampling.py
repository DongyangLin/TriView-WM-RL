"""Exact-quota motion-family sampling shared by environment and runners."""

from __future__ import annotations
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any
import torch

DEFAULT_FAMILY_PROPORTIONS = {
    "normal_walk_jog_run": 0.3091,
    "turning_curved": 0.1299,
    "sideways_backward": 0.1001,
    "speed_stride_variation": 0.0801,
    "low_crouched": 0.0503,
    "asymmetric_injured": 0.0503,
    "obstacle_stair": 0.0801,
    "simple_jump_hop_leap": 0.0503,
    "grail_terrain": 0.1498,
}
DEFAULT_ADAPTIVE_UNIFORM_MIX = 0.2
DEFAULT_FAILURE_TEMPERATURE = 2.0


def enforce_minimum_remaining_frames(
    sampled_time_steps: torch.Tensor, total_time_steps: torch.Tensor, *, min_remaining_frames: int
) -> torch.Tensor:
    """Move adaptive starts earlier so long clips retain a minimum horizon.

    Clips shorter than ``min_remaining_frames`` start at frame zero and are
    played in full.  For longer clips the selected failure bin is preserved in
    the subsequent reference; only a too-late episode start is shifted earlier.
    """
    sampled = sampled_time_steps.long()
    totals = total_time_steps.to(device=sampled.device, dtype=torch.long)
    if sampled.shape != totals.shape:
        raise ValueError("sampled/total time-step shapes must match")
    minimum = int(min_remaining_frames)
    if minimum < 0:
        raise ValueError("min_remaining_frames must be non-negative")
    if bool((totals <= 0).any()):
        raise ValueError("motion frame counts must be positive")
    invalid = (sampled < 0) | (sampled >= totals)
    if bool(invalid.any()):
        raise ValueError("adaptive sampler returned a frame outside its motion")
    latest_start = (totals - minimum).clamp_min(0)
    return torch.minimum(sampled, latest_start).to(dtype=sampled_time_steps.dtype)


def exact_family_quotas(proportions: dict[str, float], batch_size: int) -> dict[str, int]:
    if batch_size <= 0 or not proportions:
        raise ValueError("batch_size must be positive and proportions non-empty")
    clean = {str(k): float(v) for k, v in proportions.items()}
    if any((v < 0 for v in clean.values())) or sum(clean.values()) <= 0:
        raise ValueError("family proportions must be non-negative with positive sum")
    total = sum(clean.values())
    raw = {k: v / total * batch_size for k, v in clean.items()}
    quotas = {k: int(v) for k, v in raw.items()}
    order = sorted(raw, key=lambda k: (-(raw[k] - quotas[k]), k))
    for key in order[: batch_size - sum(quotas.values())]:
        quotas[key] += 1
    if sum(quotas.values()) != batch_size:
        raise RuntimeError("family quota allocation did not preserve batch size")
    return quotas


def resolve_family_manifest_path(motion_lib: Any, configured: str | None) -> Path | None:
    value = os.environ.get("PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST") or configured
    if value and str(value).strip().lower() in {"off", "none", "disabled"}:
        return None
    if value and str(value).strip().lower() != "auto":
        return Path(str(value)).expanduser().resolve()
    motion_file = getattr(getattr(motion_lib, "m_cfg", None), "motion_file", None)
    if isinstance(motion_file, (str, os.PathLike)):
        root = Path(motion_file).expanduser().resolve()
        if root.is_dir():
            return root / "motion_family_manifest.json"
    return None


def uniform_tempered_failure_probabilities(
    failure_scores: torch.Tensor, *, uniform_mix: float, temperature: float, eps: float = 1e-12
) -> torch.Tensor:
    """Return ``alpha * Uniform + (1-alpha) * TemperedFailure``.

    ``uniform_mix`` must be strictly positive: pure failure sampling is deliberately
    not supported.  ``temperature >= 1`` means the failure distribution is unchanged
    at 1 and progressively flattened above 1.
    """
    alpha = float(uniform_mix)
    temp = float(temperature)
    if not 0.0 < alpha <= 1.0:
        raise ValueError(
            "adaptive_uniform_mix must be in (0, 1]; pure failure sampling is forbidden"
        )
    if temp < 1.0:
        raise ValueError("failure_temperature must be >= 1.0")
    scores = torch.nan_to_num(
        failure_scores.detach().float().cpu().reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    if scores.numel() == 0:
        raise ValueError("failure score vector must be non-empty")
    uniform = torch.full_like(scores, 1.0 / scores.numel())
    if float(scores.sum()) <= 0.0:
        failure_prob = uniform
    else:
        tempered = (scores + float(eps)).pow(1.0 / temp)
        failure_prob = tempered / tempered.sum()
    result = alpha * uniform + (1.0 - alpha) * failure_prob
    return result / result.sum()


def aggregate_motion_failure_scores(motion_lib: Any) -> torch.Tensor | None:
    """Aggregate raw adaptive time-bin failure rates into per-motion scores.

    The aggregation retains SONIC's failure clipping and bin weights, but excludes
    SONIC's global uniform mixture.  The family sampler applies its own explicit
    family-local uniform mixture after slicing these scores by family.
    """
    required = ("adp_samp_failure_rate", "adp_samp_bins", "adp_samp_bin_weights")
    if not bool(getattr(motion_lib, "use_adaptive_sampling", False)) or any(
        (not hasattr(motion_lib, name) for name in required)
    ):
        return None
    failure = torch.nan_to_num(
        motion_lib.adp_samp_failure_rate.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    if failure.numel() == 0:
        return None
    max_over_mean = float(getattr(motion_lib, "adp_samp_failure_rate_max_over_mean", 200.0))
    failure = failure.clamp(max=float(failure.mean()) * max(max_over_mean, 0.0))
    bin_weights = torch.nan_to_num(
        motion_lib.adp_samp_bin_weights.detach().to(failure).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0.0)
    motion_ids = motion_lib.adp_samp_bins[:, 0].detach().long().to(failure.device)
    if failure.numel() != bin_weights.numel() or failure.numel() != motion_ids.numel():
        raise ValueError("adaptive failure/bin tensor size mismatch")
    num_motions = int(motion_lib._num_unique_motions)
    scores = torch.zeros(num_motions, device=failure.device, dtype=failure.dtype)
    weight_sums = torch.zeros_like(scores)
    scores.scatter_add_(0, motion_ids, failure * bin_weights)
    weight_sums.scatter_add_(0, motion_ids, bin_weights)
    return torch.where(weight_sums > 0.0, scores / weight_sums.clamp_min(1e-12), 0.0)


def resolve_speed_manifest_path(
    motion_lib: Any, configured: str | None, family_manifest: Path | None
) -> Path | None:
    """Locate ``quality_filter_manifest.jsonl`` for mean_speed lookups."""
    value = configured
    if value and str(value).strip().lower() in {"off", "none", "disabled"}:
        return None
    if value and str(value).strip().lower() != "auto":
        return Path(str(value)).expanduser().resolve()
    candidates: list[Path] = []
    motion_file = getattr(getattr(motion_lib, "m_cfg", None), "motion_file", None)
    if isinstance(motion_file, (str, os.PathLike)):
        root = Path(motion_file).expanduser().resolve()
        if root.is_dir():
            candidates.append(root / "quality_filter_manifest.jsonl")
            candidates.append(root.parent / "quality_filter_manifest.jsonl")
    if family_manifest is not None:
        candidates.append(family_manifest.parent / "quality_filter_manifest.jsonl")
        candidates.append(family_manifest.parent.parent / "quality_filter_manifest.jsonl")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _resolve_slow_walk_families(raw) -> set[str]:
    """Parse ``slow_walk_boost.families``.

    - missing / ``None`` → legacy default ``{normal_walk_jog_run}``
    - ``"*"`` / ``"all"`` / ``["*"]`` / empty list → no family filter (any
      ``selected`` / yaw-aligned clip in the speed window)
    - otherwise → explicit family whitelist
    """
    if raw is None:
        return {"normal_walk_jog_run"}
    if isinstance(raw, str):
        if raw.strip().lower() in {"*", "all"}:
            return set()
        return {raw}
    if isinstance(raw, (list, tuple, set)):
        tokens = [str(x) for x in raw]
        if not tokens or (len(tokens) == 1 and tokens[0].strip().lower() in {"*", "all"}):
            return set()
        return set(tokens)
    return {str(raw)}


def load_slow_walk_indices(
    catalog_keys: list[str],
    speed_manifest: Path,
    *,
    speed_min: float,
    speed_max: float,
    families: set[str],
) -> list[int]:
    """Catalog indices with loco mean speed in [speed_min, speed_max].

    Prefers ``mean_speed_loco`` (mean root-XY speed after dropping frames
    slower than 0.1 m/s) when present; falls back to ``mean_speed``.

    ``families`` empty ⇒ no family whitelist (any quality-filter ``selected``
    key).  Non-empty ⇒ require ``rec['family']`` ∈ set.
    """
    key_to_idx = {str(k): i for i, k in enumerate(catalog_keys)}
    selected: list[int] = []
    with speed_manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("selected", True):
                continue
            key = str(rec.get("catalog_key") or rec.get("key") or "")
            if key not in key_to_idx:
                continue
            fam = str(rec.get("family") or "")
            if families and fam not in families:
                continue
            try:
                if "mean_speed_loco" in rec and rec["mean_speed_loco"] is not None:
                    speed = float(rec["mean_speed_loco"])
                else:
                    speed = float(rec["mean_speed"])
            except (KeyError, TypeError, ValueError):
                continue
            if float(speed_min) <= speed <= float(speed_max):
                selected.append(key_to_idx[key])
    return selected


class MotionFamilyBatchSampler:
    """Sample family quotas or catalog-uniform motion batches.

    ``base_sampling='catalog_uniform'`` is deliberately a different contract
    from a family quota table: every catalog motion has equal probability in
    the non-slow draw role, so family frequencies follow the catalog itself.
    It is used by v8 PosTrack where the 25% slow-walk role is the only
    deliberate reweighting.
    """

    def __init__(
        self,
        catalog_keys,
        manifest_path,
        *,
        proportions=None,
        seed=42,
        rank=0,
        adaptive_uniform_mix=DEFAULT_ADAPTIVE_UNIFORM_MIX,
        failure_temperature=DEFAULT_FAILURE_TEMPERATURE,
        slow_walk_boost=None,
        speed_manifest_path=None,
        base_sampling="family_quota",
    ):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if int(payload.get("format_version", 0)) != 1 or not isinstance(
            payload.get("records"), dict
        ):
            raise ValueError(f"Invalid family manifest: {self.manifest_path}")
        records = payload["records"]
        self.base_sampling = str(base_sampling or "family_quota").strip().lower()
        if self.base_sampling not in {"family_quota", "catalog_uniform"}:
            raise ValueError("base_sampling must be 'family_quota' or 'catalog_uniform'")
        self.proportions = dict(proportions or DEFAULT_FAMILY_PROPORTIONS)
        self.adaptive_uniform_mix = float(adaptive_uniform_mix)
        self.failure_temperature = float(failure_temperature)
        uniform_tempered_failure_probabilities(
            torch.ones(1),
            uniform_mix=self.adaptive_uniform_mix,
            temperature=self.failure_temperature,
        )
        pools = {family: [] for family in self.proportions}
        self.family_by_catalog_index: list[str] = []
        missing = []
        for index, key in enumerate(catalog_keys):
            record = records.get(str(key))
            if record is None:
                missing.append(str(key))
                self.family_by_catalog_index.append("unclassified")
                continue
            family = str(record.get("family") or "unclassified")
            self.family_by_catalog_index.append(family)
            if family in pools:
                pools[family].append(index)
        if missing:
            raise ValueError(f"Family manifest misses {len(missing)} catalog keys: {missing[:5]}")
        if self.base_sampling == "family_quota":
            empty = [k for k, v in pools.items() if not v]
            if empty:
                raise ValueError(f"Empty target family pools: {empty}")
        self.catalog_size = len(catalog_keys)
        self.pools = {k: torch.tensor(v, dtype=torch.long) for k, v in pools.items()}
        self.catalog_pool = torch.arange(self.catalog_size, dtype=torch.long)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003 * int(rank))
        self.batch_index = 0
        self.last_histogram: dict[str, int] = {}
        self._last_sampled_indices: torch.Tensor | None = None
        self._last_slow_draw_mask: torch.Tensor | None = None
        boost = dict(slow_walk_boost or {})
        self.slow_walk_boost_enabled = bool(boost.get("enabled", False))
        self.slow_walk_fraction = float(boost.get("fraction", 0.0))
        self.slow_walk_pool: torch.Tensor | None = None
        if self.slow_walk_boost_enabled:
            if not 0.0 < self.slow_walk_fraction < 1.0:
                raise ValueError("slow_walk_boost.fraction must be in (0, 1) when enabled")
            if speed_manifest_path is None or not Path(speed_manifest_path).is_file():
                raise ValueError(
                    "slow_walk_boost requires a readable quality_filter_manifest.jsonl"
                )
            families = _resolve_slow_walk_families(
                boost["families"] if "families" in boost else None
            )
            indices = load_slow_walk_indices(
                [str(k) for k in catalog_keys],
                Path(speed_manifest_path),
                speed_min=float(boost.get("speed_min", 0.2)),
                speed_max=float(boost.get("speed_max", 0.6)),
                families=families,
            )
            if not indices:
                raise ValueError(
                    f"slow_walk_boost enabled but no catalog motions match the speed/family filters ({speed_manifest_path})"
                )
            self.slow_walk_pool = torch.tensor(indices, dtype=torch.long)

    @classmethod
    def from_motion_lib(cls, motion_lib, cfg, *, rank=0):
        raw = dict(cfg or {})
        if not bool(raw.get("enabled", False)):
            return None
        path = resolve_family_manifest_path(motion_lib, raw.get("manifest", "auto"))
        if path is None or not path.is_file():
            print(f"[INFO] Motion family sampling inactive: manifest not found ({path}).")
            return None
        boost = dict(raw.get("slow_walk_boost") or {})
        speed_path = None
        if bool(boost.get("enabled", False)):
            speed_path = resolve_speed_manifest_path(
                motion_lib, boost.get("speed_manifest", "auto"), path
            )
        sampler = cls(
            [str(k) for k in motion_lib._motion_data_keys],
            path,
            proportions=raw.get("proportions"),
            seed=raw.get("seed", 42),
            rank=rank,
            adaptive_uniform_mix=raw.get("adaptive_uniform_mix", DEFAULT_ADAPTIVE_UNIFORM_MIX),
            failure_temperature=raw.get("failure_temperature", DEFAULT_FAILURE_TEMPERATURE),
            slow_walk_boost=boost if boost else None,
            speed_manifest_path=speed_path,
            base_sampling=raw.get("base_sampling", "family_quota"),
        )
        boost_msg = ""
        if sampler.slow_walk_boost_enabled and sampler.slow_walk_pool is not None:
            boost_msg = f" slow_walk={sampler.slow_walk_fraction:.0%} pool={int(sampler.slow_walk_pool.numel())}"
        print(
            f"[INFO] Motion family sampling active: {path} catalog={sampler.catalog_size} base={sampler.base_sampling} within_family={sampler.adaptive_uniform_mix:.3f}*uniform + {1.0 - sampler.adaptive_uniform_mix:.3f}*failure^(1/{sampler.failure_temperature:g}){boost_msg}"
        )
        return sampler

    def _sample_from_pool(self, pool: torch.Tensor, quota: int, scores: torch.Tensor):
        pool_weights = uniform_tempered_failure_probabilities(
            scores[pool],
            uniform_mix=self.adaptive_uniform_mix,
            temperature=self.failure_temperature,
        )
        local = torch.multinomial(
            pool_weights, quota, replacement=quota > pool.numel(), generator=self.generator
        )
        return pool[local]

    def _sample_uniform_from_pool(self, pool: torch.Tensor, quota: int):
        """Uniform, role-local draw without adaptive-failure reweighting."""
        local = torch.randint(int(pool.numel()), (int(quota),), generator=self.generator)
        return pool[local]

    def sample_indices(self, batch_size, *, failure_scores=None):
        batch_size = int(batch_size)
        if failure_scores is None:
            scores = torch.zeros(self.catalog_size)
        else:
            scores = torch.nan_to_num(
                failure_scores.detach().float().cpu().reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp_min(0.0)
            if scores.numel() != self.catalog_size:
                raise ValueError("failure score/catalog size mismatch")
        selected = []
        slow_draw_parts = []
        hist = Counter()
        n_slow = 0
        if (
            self.slow_walk_boost_enabled
            and self.slow_walk_pool is not None
            and (self.slow_walk_fraction > 0.0)
        ):
            n_slow = int(round(self.slow_walk_fraction * batch_size))
            n_slow = max(0, min(batch_size, n_slow))
            if n_slow > 0:
                if self.base_sampling == "catalog_uniform":
                    slow_ids = self._sample_uniform_from_pool(self.slow_walk_pool, n_slow)
                else:
                    slow_ids = self._sample_from_pool(self.slow_walk_pool, n_slow, scores)
                selected.append(slow_ids)
                slow_draw_parts.append(torch.ones(n_slow, dtype=torch.bool))
                hist["slow_walk_boost"] += n_slow
        n_family = batch_size - n_slow
        if n_family > 0:
            if self.base_sampling == "catalog_uniform":
                selected.append(self._sample_uniform_from_pool(self.catalog_pool, n_family))
                slow_draw_parts.append(torch.zeros(n_family, dtype=torch.bool))
                hist["catalog_uniform"] += n_family
            else:
                quotas = exact_family_quotas(self.proportions, n_family)
                for family, quota in quotas.items():
                    if quota <= 0:
                        continue
                    fam_ids = self._sample_from_pool(self.pools[family], quota, scores)
                    selected.append(fam_ids)
                    slow_draw_parts.append(torch.zeros(quota, dtype=torch.bool))
                    hist[family] += quota
        result = torch.cat(selected) if selected else torch.empty(0, dtype=torch.long)
        slow_draw_mask = (
            torch.cat(slow_draw_parts) if slow_draw_parts else torch.zeros(0, dtype=torch.bool)
        )
        order = torch.randperm(result.numel(), generator=self.generator)
        result = result[order]
        slow_draw_mask = slow_draw_mask[order]
        if result.numel() != batch_size:
            raise RuntimeError("family batch size mismatch")
        self.batch_index += 1
        self.last_histogram = dict(hist)
        self._last_sampled_indices = result.clone()
        self._last_slow_draw_mask = slow_draw_mask.clone()
        return result

    def active_batch_slow_draw_mask(self, dataset_motion_ids) -> torch.Tensor | None:
        """Return the recorded boost-role mask when active order is identical.

        ``MotionLib.load_motions(..., _override_sample_idxes=...)`` preserves
        the supplied order.  The explicit equality check makes this fail closed
        if a future loader reorders/deduplicates motions or a replay path pins
        extra clips: then callers keep the legacy family-only contract rather
        than assigning a boost role to the wrong local motion id.
        """
        sampled = self._last_sampled_indices
        mask = self._last_slow_draw_mask
        if sampled is None or mask is None:
            return None
        active = torch.as_tensor(dataset_motion_ids, dtype=torch.long, device="cpu").reshape(-1)
        if active.shape != sampled.shape or not torch.equal(active, sampled.cpu()):
            return None
        return mask.clone()

    def active_batch_motion_probabilities(
        self, dataset_motion_ids, *, failure_scores=None, slow_draw_mask=None
    ):
        """Return active-batch probabilities with exact family mass.

        The returned vector is ordered like ``dataset_motion_ids``.  Every target
        family's total probability equals its configured proportion, while motion
        probabilities inside that family use the same mandatory
        uniform+tempered-failure mixture as catalog batch selection.
        """
        if torch.is_tensor(dataset_motion_ids):
            ids = dataset_motion_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        else:
            ids = torch.as_tensor(dataset_motion_ids, dtype=torch.long, device="cpu").reshape(-1)
        if ids.numel() == 0:
            raise ValueError("active motion batch must be non-empty")
        if bool(((ids < 0) | (ids >= self.catalog_size)).any()):
            raise ValueError("active dataset motion id is outside the catalog")
        if failure_scores is None:
            scores = torch.zeros(self.catalog_size)
        else:
            scores = torch.nan_to_num(
                failure_scores.detach().float().cpu().reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp_min(0.0)
            if scores.numel() != self.catalog_size:
                raise ValueError("failure score/catalog size mismatch")
        boost_mask = None
        if slow_draw_mask is not None:
            boost_mask = torch.as_tensor(slow_draw_mask, dtype=torch.bool, device="cpu").reshape(-1)
            if boost_mask.shape != ids.shape:
                raise ValueError("slow draw mask / active batch shape mismatch")
        boost_mass = 0.0
        if boost_mask is not None and bool(boost_mask.any()):
            boost_mass = float(boost_mask.float().mean())
        family_mass = 1.0 - boost_mass
        family_total = sum((float(v) for v in self.proportions.values()))
        result = torch.zeros(ids.numel(), dtype=torch.float32)
        covered = torch.zeros(ids.numel(), dtype=torch.bool)
        if boost_mass > 0.0:
            boost_ids = ids[boost_mask]
            if self.base_sampling == "catalog_uniform":
                result[boost_mask] = boost_mass / float(boost_ids.numel())
            else:
                result[boost_mask] = boost_mass * uniform_tempered_failure_probabilities(
                    scores[boost_ids],
                    uniform_mix=self.adaptive_uniform_mix,
                    temperature=self.failure_temperature,
                )
            covered |= boost_mask
        if self.base_sampling == "catalog_uniform":
            base_mask = (
                ~boost_mask if boost_mask is not None else torch.ones_like(ids, dtype=torch.bool)
            )
            if not bool(base_mask.any()):
                raise ValueError("active motion batch has no non-slow catalog-uniform members")
            result[base_mask] = family_mass / float(base_mask.sum())
            covered |= base_mask
            return result / result.sum()
        for family, family_weight in self.proportions.items():
            in_family = torch.isin(ids, self.pools[family])
            if boost_mask is not None:
                in_family &= ~boost_mask
            if not bool(in_family.any()):
                raise ValueError(f"active motion batch has no member of family {family!r}")
            local_ids = ids[in_family]
            local_prob = uniform_tempered_failure_probabilities(
                scores[local_ids],
                uniform_mix=self.adaptive_uniform_mix,
                temperature=self.failure_temperature,
            )
            result[in_family] = family_mass * float(family_weight) / family_total * local_prob
            covered |= in_family
        if not bool(covered.all()):
            raise ValueError("active motion batch contains motions outside target families")
        return result / result.sum()

    def summary(self):
        return (
            f"batch={self.batch_index} ["
            + ", ".join((f"{k}={v}" for k, v in self.last_histogram.items()))
            + "]"
        )
