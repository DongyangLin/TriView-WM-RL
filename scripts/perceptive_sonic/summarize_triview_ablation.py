"""Paired single-factor TriView contrasts. Verify input identity before any resampling."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.summarize_triview_refinement import (
    ValueCritic,
    calibration,
    discounted,
    measurements,
    noisy,
    read,
    reliability,
    starts_equal,
    summarize,
    training,
)


def noisy_metrics(data):
    if "replay" in data:
        return noisy(data)
    if data["reward"].shape != (400, 1024) or data["components"].shape[:2] != data["reward"].shape:
        raise ValueError("Incomplete noisy cohort")
    hits = data["hits"]
    result = dict(
        reward=data["reward"].double().mean(0),
        failure_per_k=data["terminated"].double().mean(0) * 1000,
        hits_per_k=hits.sum(-1).double().mean(0) * 1000,
    )
    for i, name in enumerate(data["names"]):
        result[name] = data["components"][..., i].double().mean(0)
    for i, name in enumerate(("terrain", "pair", "shank")):
        result[name + "_hits_per_k"] = (hits & (data["partner"] == i)).sum(-1).double().mean(0) * 1000
    torch.testing.assert_close(result["hits_per_k"] * -0.3 / 1000, result["foot_stumble"])
    return result


def paired(a, b):
    """Percentile paired bootstrap on lane vectors. Same indices for every outcome."""
    if set(a) != set(b):
        raise ValueError("Outcome names differ")
    delta = torch.stack([a[k].double() - b[k].double() for k in a], 1).numpy()
    n = len(delta)
    if not n or not np.isfinite(delta).all():
        raise ValueError("Invalid paired outcomes")
    weights = np.random.default_rng(41).multinomial(n, np.full(n, 1.0 / n), size=3000)
    lo, hi = np.quantile(weights @ delta / n, [0.025, 0.975], axis=0)
    return {k: dict(mean=float(delta[:, i].mean()), ci95=[float(lo[i]), float(hi[i])]) for i, k in enumerate(a)}


def average(pairs):
    a, b = pairs
    if set(a) != set(b):
        raise ValueError("Inconsistent reset cohorts")
    return {key: {k: (a[key][k] + b[key][k]) / 2 for k in v} for key, v in a.items()}


def start(data):
    if 'start' in data:
        return data['start']
    return {k: v[0] for k, v in data['replay']['data'].items()}


def common_cohort(batch, key, clean):
    """Check all observable starting conditions, including camera and motion reference."""
    base = batch["guard"]
    expected_seed = dict(noise=None, repeat=303, fd=101, fd_202=202)[key]
    for label, d in batch.items():
        if d.get("reset_seed") != expected_seed or d["seed"] != 42:
            raise ValueError(f"Wrong cohort {label} {key}")
        if d["scene_from"] != base["scene_from"]:
            raise ValueError("Different scene snapshot")
        if clean:
            if d["reward"].shape != (512, 1024) or d["probe"] != "base" or d["scale"] != 0:
                raise ValueError("Invalid clean probe")
        elif d["action_noise"] != 0.1 or not d["feedback"] or d["scene_fingerprint"] != base["scene_fingerprint"]:
            raise ValueError("Noisy policies must have matching exploration, feedback and terrain")
        try:
            starts_equal(start(base), start(d))
        except AssertionError as e:
            raise ValueError(f"Unmatched initial state {label} {key}: {e}") from e


def summarize_policy(args, paths, contrasts, clean):
    report = {}
    pairs = []
    prefix = ("fd", "fd_202") if clean else ("noise", "repeat")
    for key in prefix:

        def path(name):
            if name not in ("guard", "weak"):
                return args.eval / f"tvab_{name}_1218" / f"{key}.pt"
            tag = "g" if name == "guard" else "r"
            group = "clean" if clean else key
            return args.prior / f"tvr_{group}_{tag}_1218" / (key + ".pt" if clean else "contact_labels.pt")

        batch = {k: read(path(k)) for k in paths}
        common_cohort(batch, key, clean)
        for k, d in batch.items():
            if Path(d['checkpoint']).resolve() != paths[k].resolve():
                raise ValueError(f"Incorrect policy {k}")
        series = {k: (measurements(d) if clean else noisy_metrics(d)) for k, d in batch.items()}
        report[key] = dict(
            means=summarize(series), paired={a + "-" + b: paired(series[a], series[b]) for a, b in contrasts}
        )
        if clean:
            report[key]['calibration'] = {k: calibration(d) for k, d in batch.items()}
            report[key]['reliability'] = {k: reliability(d) for k, d in batch.items()}
            report[key]['first_action_error'] = {k: float(d["first_action_error"]) for k, d in batch.items()}
        pairs.append(series)
    series = average(pairs)
    report["pooled"] = dict(
        means=summarize(series), paired={a + "-" + b: paired(series[a], series[b]) for a, b in contrasts}
    )
    return report


@torch.no_grad()
def fixed(args, paths, contrasts):
    """No new rollouts here. Score every Critic on identical 1499 features and future rewards."""
    report = {}
    critics = {}
    for name, path in paths.items():
        weights = read(path)["modules"]["critic"]
        critics[name] = ValueCritic(weights['norm.mean'].numel()).eval()
        critics[name].load_state_dict(weights)
    for cohort in ("a", "b"):
        x = read(args.fd / f"tvfd_suite{cohort}" / "fd.pt")
        duration = x["duration"]
        alive = torch.cat((torch.ones_like(x["ended"][:1]), (~x["ended"]).cumprod(0).bool()))
        keep = x["alive"] & alive[duration, torch.arange(len(duration))]
        returns = discounted(x, duration, 448)
        full = keep & (duration == 32) & ~x["switch"] & ~x["touchdown"]
        for feature in ("real", "predicted"):
            errors = {k: model(x[feature + "_features"]) - returns for k, model in critics.items()}
            for mask, group in ((keep, "all"), (full, "h32")):
                series = {k: dict(bias=e[mask], mae=e[mask].abs()) for k, e in errors.items()}
                report[f"{cohort}_{feature}_{group}"] = dict(
                    n=int(mask.sum()),
                    means=summarize(series),
                    paired={a + "-" + b: paired(series[a], series[b]) for a, b in contrasts},
                )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "fixed", "clean", "noisy"])
    p.add_argument("--runs", type=Path, default=Path("logs/rsl_rl/triview_rssm/teacher_f"))
    p.add_argument("--eval", type=Path, default=Path("logs/runtime_checks/triview_ab_1218"))
    p.add_argument("--prior", type=Path, default=Path("logs/runtime_checks/triview_refine_1218"))
    p.add_argument("--fd", type=Path, default=Path("logs/runtime_checks/triview_fd_1218"))
    p.add_argument("--groups", nargs="+", default=["real", "contact", "state", "strong"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    folders = dict(guard="triview_guard_gpu67_1599_1218", weak="triview_refine_gpu89_1599_1218")
    folders.update({key: f"triview_ab_{key}_1599_1218" for key in args.groups})
    paths = {k: args.runs / v / "rank_0/model_1599.pt" for k, v in folders.items()}
    tests = [
        ("real", "guard"),
        ("contact", "real"),
        ("state", "contact"),
        ("state", "real"),
        ("state", "guard"),
        ("weak", "contact"),
        ("strong", "contact"),
        ("strong", "weak"),
        ("strong", "guard"),
        ("replica", "guard"),
        ("side", "guard"),
    ]
    contrasts = [(a, b) for a, b in tests if a in paths and b in paths]
    if args.mode == "train":
        result = {k: training(path.parents[1]) for k, path in paths.items()}
    elif args.mode == "fixed":
        result = fixed(args, paths, contrasts)
    else:
        result = summarize_policy(args, paths, contrasts, args.mode == "clean")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
