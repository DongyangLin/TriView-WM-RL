"""Measure side-force sparsity and decoder coverage on disjoint TriView replay windows."""

import argparse
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_wrench import (
    build,
    configure_execution,
    dataset,
    fixed_batches,
    PhysicalState,
    seed_fields,
    to_device,
)
from rsl_rl.triview_rssm.model import ContactRSSM, RSSMConfig


def distribution(x):
    if not x.numel():
        return dict(n=0)
    return dict(
        n=x.numel(),
        mean=float(x.mean()),
        std=float(x.std(unbiased=False)),
        p10_25_50_75_90_95_99=torch.quantile(x, x.new_tensor([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])).tolist(),
        peak=float(x.max()),
    )


def summarize(rows):
    truth, pred, ratio, minimum, gap, axes, raw, v = map(torch.cat, zip(*rows))
    xy = truth[..., :2].norm(dim=-1)
    force = xy[..., -1]
    hit = force > (ratio * truth[..., -1, 2].abs()).clamp_min(minimum)
    forecast = pred[..., :2].norm(dim=-1)
    positive = forecast > (ratio * pred[..., 2].abs()).clamp_min(minimum)
    gate = torch.sigmoid((0.004 - gap) / 0.005)
    lateral = axes[..., :2].norm(dim=-1)
    fraction = lambda x: float(x.float().mean())
    target = truth[..., -1, :2] / force.clamp_min(1.0e-6)[..., None]
    cosine = (axes[..., :2] * target[..., None, :]).sum(-1) / lateral.clamp_min(1.0e-6)
    accessible = ((gate * lateral > 0.1) & (cosine > 0.7)).any(-1)
    sub_hit = xy > (ratio[..., None] * truth[..., 2].abs()).clamp_min(minimum[..., None])
    return dict(
        foot_steps=force.numel(),
        zero=fraction(force == 0),
        below_1N=fraction(force < 1.0),
        above_100=fraction(force > 100.0),
        above_1000=fraction(force > 1000.0),
        xy_nonzero=distribution(force[force > 0]),
        fraction_hit=fraction(hit),
        substep_hits_hist=torch.bincount(sub_hit.sum(-1).flatten(), minlength=5).tolist(),
        substep_hit_fraction=fraction(sub_hit),
        positives=distribution(force[hit]),
        positive_log=distribution(force[hit].log()),
        predicted_on_hits=distribution(forecast[hit]),
        predicted_on_negatives=distribution(forecast[~hit]),
        recall=fraction(positive[hit]),
        precision=fraction(hit[positive]) if positive.any() else None,
        matches=int((positive & hit).sum()),
        false_alarms=int((positive & ~hit).sum()),
        aligned_near_axis_on_hits=fraction(accessible[hit]),
        steep_gate_on_hits=distribution(gate[..., 1][hit]),
        steep_logit_on_hits=distribution(raw[..., 1][hit]),
        tread_logit_on_hits=distribution(raw[..., 0][hit]),
        steep_gate_gt_half=fraction(gate[..., 1][hit] > 0.5),
        steep_vn=distribution(v[..., 1][hit]),
        strong_recall=fraction(positive[hit & (force > 300)]),
    )


@torch.no_grad()
def audit(task, model, replay, batch_size=4096):
    rows = []
    for b in fixed_batches(replay, batch_size, 1):
        state = PhysicalState(*(x[:, 0] for x in b.state))
        xi = b.physics[:, 0]
        frame = task.mesh_frame(state, xi)
        prev = task.layout.memory(b.memory)["previous_action"][:, 0]
        y = model(model.start_memory(b), state, prev, b.action[:, 0], xi, frame, task)
        c = frame.contacts
        vn = (c.velocity * c.normal).sum(-1)
        swept = torch.where(c.valid, c.gap + model.solver.dt * vn, 1.0)
        gap, idx = swept.unflatten(-1, (-1, 2)).min(-2, keepdim=True)
        axes = c.normal.unflatten(-2, (-1, 2)).gather(-3, idx[..., None].expand(*idx.shape, 3))
        v = vn.unflatten(-1, (-1, 2)).gather(-2, idx)
        raw = model.sensor.load_head(y.hidden).reshape(-1, 2, 4, 8)[:, :, -1, 6:]
        terrain = seed_fields(task.layout, b.context[:, 0])["terrain"]
        ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
        valid = b.mask()[:, 0]
        rows.append(
            tuple(
                x[valid]
                for x in (
                    b.wrench[:, 0, ..., 6:],
                    y.normal_contact_force,
                    ratio,
                    torch.full_like(ratio, minimum),
                    gap.squeeze(-2),
                    axes.squeeze(-3),
                    raw,
                    v.squeeze(-2),
                )
            )
        )
    return summarize(rows)


def main(args):
    configure_execution("none", False)
    wp.init()
    device = torch.device("cuda:0")
    report = {}
    for step in args.steps:
        snap = torch.load(
            args.run / f"rank_{args.rank}" / f"model_{step}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if not report:
            task, initial, _ = build(snap, args)
            task = to_device(task, device)
            fingerprint = snap["metadata"]["scene_fingerprint"]
            print(task.physics_rewards.terrain_names, task.physics_rewards.terms[2].params, flush=True)
        if fingerprint != snap["metadata"]["scene_fingerprint"]:
            raise ValueError("Different scene")
        model = ContactRSSM(RSSMConfig(**snap["metadata"]["dynamics_config"]), initial.solver)
        model.load_state_dict(snap["modules"]["world_model"])
        report[step] = audit(task, model.to(device).eval(), dataset(snap, device))
        args.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        print(step, report[step]["positives"], report[step]["recall"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, nargs="+", default=[499, 999, 1499, 1999, 2499])
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/world_model_native_scene")
    p.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    p.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/world_model_training/sonic_release_g1.pt")
    p.add_argument("--mesh", type=Path)
    p.add_argument("--report", type=Path, required=True)
    main(p.parse_args())
