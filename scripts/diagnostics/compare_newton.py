"""Paired 500-step Newton evaluation with motion-cluster confidence intervals."""

import argparse
import ast
import csv
import json
import math
from pathlib import Path

import numpy as np

SCHEDULE = (
    "motion_key",
    "motion_start_step",
    "split",
    "terrain_name",
    "terrain_level",
    "terrain_variant",
    "seed",
    "executed_step_quota",
)
REFERENCE = Path(__file__).resolve().parents[3] / "Perceptive-SONIC-private/logs/evals/newton_v8n8_500_1221"


def read(path):
    csv.field_size_limit(16 << 20)
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["episode_id"]
            hard = bool(int(row["hard_fail"]))
            progress = float(row["progress_ratio"])
            duration = float(row["max_stall_duration_s"])
            if not math.isfinite(progress) or not math.isfinite(duration):
                raise ValueError(f"{path} nonfinite success criterion at {key}")
            short = progress <= 0.75
            stall = duration >= 1.0
            success = int(row["success"])
            if key in rows or success != int(not (hard or short or stall)):
                raise ValueError(f"{path} invalid result or duplicate episode {key}")
            if int(row.get("max_steps", 500)) != 500 or int(row["seed"]) != 42:
                raise ValueError(f"{path} wrong evaluation protocol at {key}")
            signature = tuple(row[k] for k in SCHEDULE) + tuple(ast.literal_eval(row["spawn_offset_xy"]))
            rows[key] = dict(
                schedule=signature,
                success=success,
                hard=hard,
                progress=short and not hard,
                stall=stall and not hard,
                mpjpe=float(row["sonic_mpjpe_l_mm"] or "nan"),
                frames=int(row["sonic_position_samples"]),
                rate=float(row.get("mean_action_rate_l2") or "nan"),
            )
    if not rows:
        raise ValueError(f"{path} contains no results")
    return rows


def summary(rows):
    wins = sum(r["success"] for r in rows)
    measured = [r for r in rows if math.isfinite(r["mpjpe"])]
    n = sum(r["frames"] for r in measured)
    rates = [r["rate"] for r in rows if math.isfinite(r["rate"])]
    return dict(
        episodes=len(rows),
        success=wins,
        rate=wins / len(rows),
        hard=sum(r["hard"] for r in rows),
        insufficient=sum(r["progress"] for r in rows),
        stalled=sum(r["stall"] for r in rows),
        mpjpe_l_mm=sum(r["mpjpe"] * r["frames"] for r in measured) / n if n else None,
        mean_action_rate_l2=sum(rates) / len(rates) if rates else None,
    )


def comparison(candidate, reference, draws=10000, seed=42):
    if candidate.keys() != reference.keys():
        raise ValueError("Different episode IDs")
    groups = {"overall": []}
    for key, row in candidate.items():
        if row["schedule"] != reference[key]["schedule"]:
            raise ValueError(f"Unpaired schedule at {key}")
        _, _, split, terrain, _, _, _, quota, *_ = row["schedule"]
        groups["overall"].append(key)
        groups.setdefault("split/" + split, []).append(key)
        groups.setdefault("terrain/" + terrain, []).append(key)
        if int(quota) >= 500:
            groups.setdefault("quota500", []).append(key)
    report = {}
    for name, keys in groups.items():
        left, right = [candidate[k] for k in keys], [reference[k] for k in keys]
        diff = np.array([a["success"] - b["success"] for a, b in zip(left, right)])
        row = report[name] = dict(
            candidate=summary(left),
            reference=summary(right),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            delta=float(diff.mean()),
        )
        if name == "overall":
            # Resample whole motions. Keep the original episode weighting within each draw.
            _, cluster = np.unique([r["schedule"][0] for r in left], return_inverse=True)
            counts = np.bincount(cluster)
            gains = np.bincount(cluster, weights=diff)
            rng = np.random.default_rng(seed)
            samples = np.empty(draws)
            for i in range(0, draws, 128):
                ids = rng.integers(len(counts), size=(min(draws - i, 128), len(counts)))
                samples[i : i + 128] = gains[ids].sum(1) / counts[ids].sum(1)
            row.update(
                motions=len(counts),
                draws=draws,
                seed=seed,
                delta_ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--reference", action="append", type=Path, help="Repeat to override default Teacher and Student CSVs"
    )
    args = parser.parse_args()
    candidate = read(args.candidate)
    if len(candidate) != 20758 or len({r["schedule"][0] for r in candidate.values()}) != 2048:
        parser.error("Expected the full 20,758-episode, 2,048-motion schedule")
    paths = args.reference or [REFERENCE / key / "episodes.csv" for key in ("teacher", "student")]
    report = {str(path): comparison(candidate, read(path)) for path in paths}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
