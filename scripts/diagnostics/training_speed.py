"""Summarize complete rank-local TriView timing records without loading any checkpoints."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import time


def summarize(rows, warmup, start=0):
    """Wall time includes warmup, checkpointing and audits; steady timings do not."""
    if not rows or [r["iteration"] for r in rows] != list(range(start, start + len(rows))):
        raise ValueError(f"Expected a continuous measurement from iteration {start}")
    if any("previous_iteration_wall_s" not in row for row in rows[1:]):
        raise ValueError("Timing window crosses a process restart. Select a single launch.")
    wall = sum(r["previous_iteration_wall_s"] for r in rows[1:]) + rows[-1]["seconds"]
    stable = [
        r
        for r in rows[warmup:]
        if not (
            r.get("checkpoint")
            or r.get("motion_reloaded")
            or "time/audit" in r
            or "time/contact_audit" in r
            or r.get("actor_graph_capture")
        )
    ]
    if not stable:
        raise ValueError("No steady-state iterations in the selected interval")

    # The next row contains the actual interval including logging and flush.
    elapsed = {r["iteration"] - 1: r["previous_iteration_wall_s"] for r in rows[1:]}

    def group(sample):
        if not sample:
            return {"count": 0}
        intervals = [elapsed[r["iteration"]] for r in sample if r["iteration"] in elapsed]
        return dict(
            count=len(sample),
            seconds=mean(r["seconds"] for r in sample),
            wall_samples=len(intervals),
            wall_per_iteration_s=mean(intervals) if intervals else None,
            second_graph_steps=sum(bool(r.get("actor_second_graph")) for r in sample),
            wm_s=mean(r.get("wm_update_time", 0.0) for r in sample),
            actor_critic_s=mean(r.get("actor_critic_time", 0.0) for r in sample),
            action_value_s=mean(r.get("time/action_value", 0.0) for r in sample),
        )

    free = {}
    for row in rows:
        for name, value in row.items():
            if name.startswith("memory/") and name.endswith("_free_gib"):
                free[name] = min(value, free.get(name, value))
    return dict(
        start=start,
        iterations=len(rows),
        min_free_gib=free,
        peak_reference_gib=max((r.get("memory/reference_cache_gib", 0.0) for r in rows), default=0.0),
        allocator_trims=sum(r.get("memory/trim_count", 0) for r in rows),
        motion_reload_s=sum(r.get("motion_reload_time", 0.0) for r in rows),
        wall_s=wall,
        wall_per_iteration_s=wall / len(rows),
        steady=group(stable),
        ordinary=group([r for r in stable if "action_value/pair_count" not in r]),
        paired=group([r for r in stable if "action_value/pair_count" in r]),
        stage_s={
            name: mean(r.get(name, 0.0) for r in stable)
            for name in (
                "collection_without_reload_time",
                "wm_update_time",
                "actor_critic_time",
                "time/wm_sample",
                "time/wm_graph",
                "time/wm_weight",
                "time/wm_response",
                "time/wm_optimizer",
                "time/actor_forward",
                "time/actor_backward",
                "time/critic_features_and_targets",
                "time/critic_updates",
                "time/action_value",
                "time/actor_probe",
            )
        },
        peak_allocated_gib=max(r["pytorch_peak_allocated_bytes"] for r in rows) / 2**30,
        peak_reserved_gib=max(r["pytorch_peak_reserved_bytes"] for r in rows) / 2**30,
        audit_s=sum(r.get("time/audit", 0.0) for r in rows),
        contact_audit_s=sum(r.get("time/contact_audit", 0.0) for r in rows),
        checkpoint_s=sum(r.get("time/checkpoint", 0.0) for r in rows),
        audits={r["iteration"]: r["audit/ok"] for r in rows if "audit/ok" in r},
        actor_updates=sum(r["actor_updated"] for r in rows),
        wm_updates=sum(r["wm_updates_applied"] for r in rows),
        critic_updates=sum(r.get("critic/updates", 0) for r in rows),
        numerical_resets=rows[-1]["numerical_resets"],
        nonfinite_losses=sum(
            not math.isfinite(r[k]) for r in rows for k in ("wm_loss", "actor_loss", "critic_loss")
        ),
        invalid_wm=sum(r["wm_recursive/nonfinite_or_invalid"] for r in rows),
        invalid_depth=sum(r["wm_recursive/invalid_depth"] for r in rows),
    )


def report(directory, steps, warmup=17, start=0):
    if not 0 <= warmup < steps:
        raise ValueError("Expected 0 <= warmup < iterations")
    ranks = sorted(directory.glob("rank_*/iterations.jsonl")) or [directory / "iterations.jsonl"]
    results = {}
    for file in ranks:
        with file.open() as stream:
            first = json.loads(next(stream))
            while first["iteration"] < start:
                first = json.loads(next(stream))
            rows = [first] + [json.loads(next(stream)) for _ in range(steps - 1)]
        if len(ranks) != rows[0]["world_size"]:
            raise ValueError("Missing rank data")
        results[file.parent.name] = summarize(rows, warmup, start)
    return dict(
        run=directory.name, wall_s=max(r["wall_s"] for r in results.values()), warmup=warmup, ranks=results
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=17)
    parser.add_argument("--start", type=int, default=0, help="First iteration of a continuous timing window")
    parser.add_argument("--wait", type=int, default=0, help="Wait up to this many seconds for all ranks")
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    while True:
        try:
            result = report(args.directory, args.iterations, args.warmup, args.start)
            break
        except (StopIteration, json.JSONDecodeError, FileNotFoundError):
            if time.monotonic() >= deadline:
                raise SystemExit("Timing records incomplete")
            time.sleep(10)
    suffix = f"{args.start}_" if args.start else ""
    target = args.directory / f"speed_{suffix}{args.iterations}.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(target)
