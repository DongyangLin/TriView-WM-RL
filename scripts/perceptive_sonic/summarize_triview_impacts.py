"""Pool contact diagnostics from disjoint environment subsets of fixed-rollout tests."""

import argparse
import json
from pathlib import Path


def onset_counts(predicted, actual, valid):
    """Match rising edges within a foot and a continuous rollout. Don't count the unknown first edge."""

    def transitions(x):
        return x[:, 1:] & ~x[:, :-1] & valid[:, 1:, None] & valid[:, :-1, None]

    p, t = transitions(predicted), transitions(actual)
    exact = p & t
    p, t = p & ~exact, t & ~exact
    # One-to-one, exact matches first. Never reuse a prediction for two edges.
    early = p[:, :-1] & t[:, 1:]
    p[:, :-1] &= ~early
    t[:, 1:] &= ~early
    late = p[:, 1:] & t[:, :-1]
    return dict(
        actual=int(transitions(actual).sum()),
        predicted=int(transitions(predicted).sum()),
        exact=int(exact.sum()),
        early=int(early.sum()),
        late=int(late.sum()),
    )


def rates(tp, predicted, actual):
    return dict(
        tp=tp,
        predicted=predicted,
        actual=actual,
        precision=tp / max(predicted, 1),
        recall=tp / max(actual, 1),
        f1=2 * tp / max(predicted + actual, 1),
    )


def summarize(records):
    def binary(items):
        tp = sum(x["tp"] for x in items)
        return rates(tp, tp + sum(x["fp"] for x in items), tp + sum(x["fn"] for x in items))

    def edge(key):
        counts = {
            k: sum(row[key][k] for row in records) for k in ("actual", "predicted", "exact", "late", "early")
        }
        n, p = counts["actual"], counts["predicted"]
        matched = counts["early"] + counts["exact"] + counts["late"]
        return dict(**counts, f1=rates(counts["exact"], p, n)["f1"], within_one_f1=rates(matched, p, n)["f1"])

    def force(key):
        rows = [x[key] for x in records if key in x]
        total = sum(x["n"] for x in rows)
        means = {
            k: sum(x[k] * x["n"] for x in rows) / total
            for k in ("target", "predicted", "amplitude_mae", "vector_mae")
            if total
        }
        return dict(n=total, detected=sum(x["detected"] for x in rows), **means)

    metrics = {"events": binary([x["events"] for x in records]), "invalid": sum(x["invalid"] for x in records)}
    for key in ("hits", "matched", "missed", "false", "terrain", "foot_pair", "other_body", "gt300"):
        metrics[key] = force(key)
    for key in ("substep_onset", "side_onset", "touch_onset"):
        if key in records[0]:
            metrics[key] = edge(key)
    for key in ("position_mm", "total_mae", "moment_mae", "normal_mae", "joint_mae"):
        metrics[key + "_macro"] = sum(x[key] for x in records) / len(records)
    if "by_step" in records[0]:
        metrics["by_step"] = [binary(group) for group in zip(*(x["by_step"] for x in records), strict=True)]
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    all_results = {}
    for path in args.reports:
        run = json.loads(path.read_text())
        rows = run.pop("test")
        for horizon in (1, 8):
            run[f"h{horizon}"] = summarize([rows[f"{step}_h{horizon}"] for step in (499, 1499, 2499)])
        all_results[path.stem] = run
    args.output.write_text(json.dumps(all_results, indent=2, allow_nan=False) + "\n")
