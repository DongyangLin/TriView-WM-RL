"""Compare aligned, frozen Newton cohorts, real-replay Critic forks and pre-impact probes."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.perceptive_sonic.summarize_triview_fd import (
    TERMS,
    calibration,
    discounted,
    grouped_interval,
    interval,
)
from rsl_rl.world_model_teacher.critic import ValueCritic


def read(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def preimpact(data):
    results = {}
    for lead in (1, 2):
        mask = data["valid"] & (data["lead"] == lead)
        for subset, use in (
            ("all", mask),
            ("terrain", mask & data["terrain"]),
            ("other", mask & ~data["terrain"]),
            ("terrain_active", mask & data["terrain"] & (data["norm"] > 1.0e-6)),
        ):
            if not use.any():
                continue
            result = dict(
                n=int(use.sum()),
                lanes=int(use.any(0).sum()),
                switch=int((use & data["switch"]).sum()),
                early_active=int((use & (data["norm"] > 1.0e-6)).sum()),
                legacy_active=int((use & (data["legacy_norm"] > 1.0e-6)).sum()),
                reproduced=float((data["null"][..., 0, 0][use] < 0.0).float().mean()),
            )
            for key in ("null", "random", "legacy", "early"):
                # scores() negates contact counts, hence positive deltas are improvements.
                delta = data[key][..., 0, :] - data[key][..., 1, :]
                result[key] = dict(
                    better=int((delta[..., 0][use] > 0).sum()),
                    worse=int((delta[..., 0][use] < 0).sum()),
                    hard=grouped_interval(delta[..., 0], use),
                    soft=grouped_interval(delta[..., 1], use),
                )
            old = data["legacy"][..., 0, 0] - data["legacy"][..., 1, 0]
            new = data["early"][..., 0, 0] - data["early"][..., 1, 0]
            result["paired_early_minus_legacy"] = grouped_interval(new - old, use)
            results[f"lead{lead}_{subset}"] = result
    return results


def starts_equal(a, b):
    for key in ("state", "physics", "reference_id", "reference_origin", "context", "memory", "sensor"):
        torch.testing.assert_close(a[key], b[key], rtol=0.0, atol=0.0, msg=lambda msg: key + " " + msg)


def measurements(data):
    return dict(
        reward=data["reward"].double().mean(0),
        discounted448=discounted(data, 0, 448),
        discounted128=discounted(data, 0, 128),
        failure_per_k=data["terminated"].double().mean(0) * 1000,
        hits_per_k=(data["terms"][..., 2] / -0.3).double().mean(0) * 1000,
        **{name: data["terms"][..., i].double().mean(0) for i, name in enumerate(TERMS)},
    )


def noisy(source):
    data = source["replay"]["data"]
    if not data["valid"].all():
        raise ValueError("Invalid real transitions")
    names = source["replay"]["config"]["reward_term_names"]
    result = dict(reward=data["reward"].double().mean(0), failure_per_k=data["terminated"].double().mean(0) * 1000)
    result.update({name: data["reward_components"][..., i].double().mean(0) for i, name in enumerate(names)})
    force = data["wrench"][..., -1, 6:]
    hit = force[..., :2].norm(dim=-1) > (force[..., 2].abs() * source["ratio"]).clamp_min(source["minimum"])
    dominant = data["wrench_by_source"][..., -1, :, 6:8].norm(dim=-1).argmax(-1)
    result["hits_per_k"] = hit.sum(-1).double().mean(0) * 1000
    torch.testing.assert_close(result["hits_per_k"] * source["stumble_weight_dt"] / 1000, result["foot_stumble"])
    for i, kind in enumerate(("terrain", "pair", "shank")):
        result[kind + "_hits_per_k"] = (hit & (dominant == i)).sum(-1).double().mean(0) * 1000
    return result


def summarize(series):
    return {name: {k: float(v.mean()) for k, v in metrics.items()} for name, metrics in series.items()}


def differences(series):
    return {
        name: {k: interval(value - series[name][k]) for k, value in series["refine"].items()}
        for name in series
        if name != "refine"
    }


def noisy_cohort(paths):
    batch = {k: read(v) for k, v in paths.items()}
    baseline = batch.get("original", batch["guard"])
    for b in batch.values():
        if b.get("reset_seed") != baseline.get("reset_seed"):
            raise ValueError("Noisy cohort contains different reset seeds")
        for key in ("seed", "scene_from", "action_noise", "scene_fingerprint", "feedback"):
            if b[key] != baseline[key]:
                raise ValueError(key)
        first = lambda r: {k: v[0] for k, v in r["replay"]["data"].items()}
        starts_equal(first(baseline), first(b))
    series = {k: noisy(v) for k, v in batch.items()}
    return dict(means=summarize(series), paired=differences(series))


def reliability(data):
    """The gain is useful as a confidence estimate only if high-gain states are reliable."""
    if data.get('value_gain') is None:
        return {}
    d, gain = data['duration'], data['value_gain'].double()
    survived = torch.cat((torch.ones_like(data['ended'][:1]), (~data['ended']).cumprod(0).bool()))
    usable = data['alive'] & survived[d, torch.arange(len(d))] & ~data['switch']
    error = (data['predicted_value'] - discounted(data, d, 448)).abs()
    result = {}
    for key, keep in (('unswitched', usable), ('h32', usable & (d == 32) & ~data['touchdown'])):
        scores = gain[keep]
        if len(scores) < 4:
            continue
        order = scores.argsort()
        subsets = []
        for part in order.tensor_split(2):
            subsets.append(dict(gain=float(scores[part].mean()), error=interval(error[keep][part])))
        result[key] = dict(
            count=len(scores),
            lower=subsets[0],
            upper=subsets[1],
            correlation=(
                float(torch.corrcoef(torch.stack((scores, error[keep])))[0, 1])
                if scores.std() > 0 and error[keep].std() > 0
                else None
            ),
        )
    return result


@torch.no_grad()
def offline_state_gain(data):
    from rsl_rl.triview_rssm.refinement import state_confidence
    model = ValueCritic(data["predicted_features"].shape[-1])
    model.load_state_dict(read(data["checkpoint"])["modules"]["critic"])
    weight = state_confidence(model.norm, data["predicted_features"], 1.5)
    return reliability(dict(data, value_gain=data["value_gain"] * weight))


def clean_cohort(paths):
    batch = {k: read(v) for k, v in paths.items()}
    baseline = batch["original"]
    for b in batch.values():
        for key in ("seed", "reset_seed", "probe", "scale"):
            if b[key] != baseline[key]:
                raise ValueError(key)
        if len(b["reward"]) != 512 or b["probe"] != "base" or b["scale"] != 0:
            raise ValueError("Expect 512 uninterrupted collection steps at zero intervention")
        starts_equal(baseline["start"], b["start"])
    series = {k: measurements(v) for k, v in batch.items()}
    return (
        dict(
            means=summarize(series),
            paired=differences(series),
            calibration={k: calibration(v) for k, v in batch.items()},
            reliability=reliability(batch["refine"]),
            offline_state_gain=offline_state_gain(batch["refine"]),
        ),
        series,
    )


@torch.no_grad()
def fixed_values(probes, checkpoints):
    """Feed identical stored 1499 features and outcomes to each critic, no refit."""
    result = {}
    for seed, data in probes.items():
        d = data["duration"]
        alive = torch.cat((torch.ones_like(data["ended"][:1]), (~data["ended"]).cumprod(0).bool()))
        keep = data["alive"] & alive[d, torch.arange(len(d))]
        returns = discounted(data, d, 448)
        for kind in ("real", "predicted"):
            x = data[kind + "_features"]
            errors = {}
            for name, path in checkpoints.items():
                critic = ValueCritic(x.shape[1])
                critic.load_state_dict(read(path)["modules"]["critic"])
                errors[name] = critic.eval()(x) - returns
            for group, mask in (("all", keep), ("h32", keep & (d == 32) & ~data["switch"] & ~data["touchdown"])):
                subset = {k: dict(bias=v[mask], mae=v[mask].abs()) for k, v in errors.items()}
                result[f"{seed}_{kind}_{group}"] = dict(means=summarize(subset), paired=differences(subset))
    return result


def training(folder):
    result = []
    for rank in (0, 1):
        rows = [json.loads(line) for line in (folder / f"rank_{rank}/iterations.jsonl").read_text().splitlines()]
        if [r["iteration"] for r in rows] != list(range(1500, 1600)):
            raise ValueError(f"Incomplete training {folder}")
        keys = (
            "actor_grad_norm",
            "actor_value_handoffs",
            "actor_value_gain",
            "actor_preimpact_active",
            "actor_preimpact_mean",
            "actor_effective_horizon",
            "critic_real_samples",
            "critic_real_mae",
            "critic_real_bias",
            "critic_td_peak_before",
            "critic_loss",
            "critic_td_mse_before",
            "real_reward",
            "actor_return",
            "wm_loss",
            "previous_iteration_wall_s",
            "guard/rejected",
            "numerical_resets",
            "seconds",
        )
        item = dict(
            actor_updates=sum(r["actor_updated"] for r in rows),
            graph_captures=sum(r["actor_graph_capture"] for r in rows),
            rejections=sum(r["guard/rejected"] for r in rows),
        )
        for key in keys:
            if key not in rows[-1]:
                continue
            values = torch.tensor(
                (
                    [r[key] for r in rows[2:-1] if key in r]
                    if key in ("seconds", "previous_iteration_wall_s")
                    else [r[key] for r in rows]
                ),
                dtype=torch.float64,
            )
            if not values.isfinite().all():
                raise ValueError(f"Nonfinite {key}")
            item[key] = dict(
                mean=float(values.mean()),
                median=float(values.median()),
                peak=float(values.max()),
                first20=float(values[:20].mean()),
                last20=float(values[-20:].mean()),
            )
        result.append(item)
    return result


def transfer(folder):
    base = read(folder / "fd.pt")
    directions = json.loads((folder / "transfer.json").read_text())
    effects = {}
    for name in ("full", "adaptive", "both"):
        plus, minus = (read(folder / f"{name}_{tag}.pt") for tag in ("p", "m"))
        for outcome in (plus, minus):
            starts_equal(base["start"], outcome["start"])
            for key in ("checkpoint", "seed", "reset_seed"):
                if base[key] != outcome[key]:
                    raise ValueError(key)
        if not (plus["scale"] == 0.03 and minus["scale"] == -0.03):
            raise ValueError("Unexpected step")
        p, m, original = (discounted(experiment, 0, 224) for experiment in (plus, minus, base))
        effects[name] = dict(plus_minus=p - m, plus_base=p - original)
    return dict(
        directions=directions,
        effects={k: {s: interval(v) for s, v in pair.items()} for k, pair in effects.items()},
        versus_full={
            k: interval(pair["plus_minus"] - effects["full"]["plus_minus"])
            for k, pair in effects.items()
            if k != "full"
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["training", "fixed", "clean", "noisy", "early", "transfer", "repeat"])
    for arg in ("old", "guard", "refine", "fd", "noisy", "eval", "report"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    paths = dict(
        original=args.old / "rank_0/model_1499.pt",
        guard=args.guard / "rank_0/model_1599.pt",
        refine=args.refine / "rank_0/model_1599.pt",
    )
    if args.mode == "transfer":
        result = transfer(args.eval / "tvr_gradient_1218")
    elif args.mode == "early":
        result = preimpact(read(args.eval / "tvr_early_1218/preimpact.pt"))
    elif args.mode == "training":
        result = {k: training(folder) for k, folder in (("guard", args.guard), ("refine", args.refine))}
    elif args.mode == "fixed":
        result = fixed_values({s: read(args.fd / f"tvfd_suite{s}/fd.pt") for s in "ab"}, paths)
    elif args.mode == "repeat":
        result = noisy_cohort(dict(guard=args.eval / "tvr_repeat_g_1218/contact_labels.pt",
                                   refine=args.eval / "tvr_repeat_r_1218/contact_labels.pt"))
        pooled = {}
        for group, tag in (("refine", "r"), ("guard", "g")):
            rows = [noisy(read(args.eval / f"tvr_{name}_{tag}_1218/contact_labels.pt"))
                    for name in ("noise", "repeat")]
            pooled[group] = {k:(v+rows[1][k])/2 for k,v in rows[0].items()}
        result["pooled"] = dict(means=summarize(pooled), paired=differences(pooled))
    elif args.mode == "noisy":
        result = noisy_cohort(
            dict(
                original=args.noisy / "tvdiag_split_1499_1218/contact_labels.pt",
                previous=args.noisy / "tvdiag_split_1599_1218/contact_labels.pt",
                guard=args.eval / "tvr_noise_g_1218/contact_labels.pt",
                refine=args.eval / "tvr_noise_r_1218/contact_labels.pt",
            )
        )
    else:
        result, combined = {}, {}
        for seed, file in (("a", "fd.pt"), ("b", "fd_202.pt")):
            result[seed], series = clean_cohort(
                dict(
                    original=args.fd / f"tvfd_suite{seed}/fd.pt",
                    guard=args.eval / f"tvr_clean_g_1218/{file}",
                    refine=args.eval / f"tvr_clean_r_1218/{file}",
                )
            )
            # Preserve lane pairing across reset seeds on the same terrain and physics.
            for k, metrics in series.items():
                group = combined.setdefault(k, {})
                for name, values in metrics.items():
                    group[name] = group.get(name, 0.0) + values / 2
        result["combined"] = dict(means=summarize(combined), paired=differences(combined))
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
