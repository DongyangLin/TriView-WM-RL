"""Matched fixed-replay RSSM ablations. No policy updates or simulator steps."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.summarize_triview_impacts import onset_counts
from scripts.perceptive_sonic.audit_triview_wrench import (
    build,
    configure_execution,
    dataset,
    fixed_batches,
    to_device,
    DynamicsGraph,
    update_compact_normalizers,
    rollout,
    scores,
    stair_mask,
)
from rsl_rl.triview_rssm.model import ContactRSSM, RSSMConfig
from rsl_rl.world_model_teacher.compact_loss import compact_multistep_loss


@torch.no_grad()
def evaluate(net, task, data, horizon):
    net.eval()
    records = [rollout(net, task, b) for b in fixed_batches(data, 4096 if horizon == 1 else 1024, horizon)]
    pred, truth, err, mask, terrain, ok, *_ = [torch.cat(v) for v in zip(*records)]
    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)

    def margin(f):
        return f[..., :2].norm(dim=-1) - (ratio * f[..., 2].abs()).clamp_min(minimum)

    t, p = (v[..., -1, 6:] for v in (truth, pred))
    labels, score = margin(t), margin(p)
    xy, hat = (v[..., :2].norm(dim=-1) for v in (t, p))
    pair = t[..., :2].sum(-2).norm(dim=-1, keepdim=True) < 0.05 * xy
    hit = (labels > 0) & mask[..., None]
    r = dict(
        events=scores(score, labels, mask),
        stairs=scores(score, labels, mask & stair_mask(task, terrain)),
        normal_mae=float((p - t)[mask].norm(dim=-1).mean()),
        total_mae=float((pred - truth)[mask][..., :3].norm(dim=-1).mean()),
        position_mm=float(err[:, -1, :3][mask[:, -1]].norm(dim=-1).mean() * 1000),
        joint_mae=float(err[:, -1, 12:41][mask[:, -1]].abs().mean()),
        invalid=int((mask & ~ok).sum()),
    )
    if horizon > 1:
        r["side_onset"] = onset_counts(score > 0, labels > 0, mask)
        r["touch_onset"] = onset_counts(p.norm(dim=-1)>15., t.norm(dim=-1)>15., mask)
        r["by_step"] = [scores(score[:, j], labels[:, j], mask[:, j]) for j in range(horizon)]
    # Solver-time alignment within each 20 ms interval, including across control boundaries.
    def solver_side(load):
        n = load[..., 6:]
        side = n[..., :2].norm(dim=-1) > (ratio[..., None] * n[..., 2].abs()).clamp_min(minimum)
        return side.transpose(2, 3).flatten(1, 2)
    r["substep_onset"] = onset_counts(solver_side(pred), solver_side(truth), mask.repeat_interleave(4, 1))
    masks = [
        ("hits", hit),
        ("matched", hit & (score > 0)),
        ("missed", hit & (score <= 0)),
        ("false", (score > 0) & ~hit & mask[..., None]),
        ("opposed", hit & pair),
        ("other", hit & ~pair),
        ("gt300", hit & (xy > 300.0)),
        ("negative", mask[..., None] & ~hit),
    ]
    if "wrench_by_source" in data.data:
        # fixed_batches enumerates windows in start-major, then environment order.
        rows = data.size - data.size % horizon
        real = data.data["wrench_by_source"][:rows, ..., -1, :, 6:8]
        dominant = real.norm(dim=-1).argmax(-1).unflatten(0, (-1, horizon)).transpose(1, 2).reshape_as(hit)
        for i, name in enumerate(("terrain", "foot_pair", "other_body")):
            masks.append((name, hit & (dominant == i)))
        r["endpoint"] = scores(score[:, -1], labels[:, -1], mask[:, -1])
        r["moment_mae"] = float((pred - truth)[mask][..., 3:6].norm(dim=-1).mean())
    for key, select in masks:
        if select.any():
            diff = (p - t)[select][..., :2].norm(dim=-1)
            r[key] = dict(
                n=len(diff),
                target=float(xy[select].mean()),
                predicted=float(hat[select].mean()),
                detected=int((score[select] > 0).sum()),
                vector_mae=float(diff.mean()),
                amplitude_mae=float((hat - xy)[select].abs().mean()),
                median_abs=float((hat - xy)[select].abs().median()),
            )
    return r


def main(args):
    configure_execution("none", False)
    wp.init()
    device = torch.device(args.device)

    def read(step, rank):
        return torch.load(
            args.run / f"rank_{rank}" / f"model_{step}.pt", weights_only=True, mmap=True, map_location="cpu"
        )

    raw = read(args.steps[0], 0)
    task, initial, _ = build(raw, args)
    task = to_device(task, device)

    def replay(step, rank):
        if args.sources_root:
            group = args.test_group if rank else "c"
            path = args.sources_root / f"tvcheck_source{step}{group}_1217/contact_labels.pt"
            labels = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            if (labels["iteration"] != step or labels["scene_fingerprint"] != raw["metadata"]["scene_fingerprint"]
                    or labels["replay"]["schema_id"] != raw["metadata"]["schema_id"]):
                raise ValueError("Mismatched frozen replay")
            # Same disjoint environment halves across checkpoints, including resets.
            buf = labels["replay"]
            buf["data"] = {key: x[:, rank::2] for key, x in buf["data"].items()}
            buf["config"]["num_envs"] = buf["data"]["valid"].shape[1]
            bank = dataset(labels, device)
            if cfg.split_wrench:
                bank.enable_source_supervision(labels["contact_sources"])
            return bank
        snap = read(step, rank)
        assert snap["metadata"]["scene_fingerprint"] == raw["metadata"]["scene_fingerprint"]
        return dataset(snap, device)

    cfg = RSSMConfig(**raw["metadata"]["dynamics_config"])
    if args.options:
        cfg = replace(cfg, **json.loads(args.options))
    train = [replay(i, 0) for i in args.steps]
    torch.manual_seed(args.seed)
    model = ContactRSSM(cfg, initial.solver).to(device)
    for bank in train:
        for b in fixed_batches(bank, 2048, 8):
            update_compact_normalizers(model, task, b)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    graph = DynamicsGraph(model, task) if device.type == "cuda" else None
    torch.manual_seed(args.seed + 1)
    start = time.monotonic()
    for i in range(args.updates):
        b = train[i % len(train)].sample_dynamics_batch(args.batch, 8, device)
        opt.zero_grad(set_to_none=True)
        if graph is not None:
            loss = graph.backward(b)
        else:
            loss = compact_multistep_loss(model, task, b)
            loss["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 100 == 0 or i in (0, 9):
            print(i + 1, float(loss["log_loss"]), round(time.monotonic() - start, 2), flush=True)
        if args.save_fit and (i + 1 == args.updates or (i + 1) % 300 == 0):
            torch.save(dict(weights=model.state_dict(), seed=args.seed, steps=args.steps,
                            updates=i+1, batch=args.batch, options=args.options, lr=args.lr,
                            scene=raw["metadata"]["scene_fingerprint"], device=str(device)),
                       args.save_fit / f"fit_{i+1}.pt")
    report = dict(
        seed=args.seed,
        lr=args.lr,
        steps=args.steps,
        batch=args.batch,
        updates=args.updates,
        options=args.options,
        test_group=args.test_group,
        sources_root=str(args.sources_root) if args.sources_root else None,
        fit_seconds=time.monotonic()-start,
        test={},
    )
    del graph, opt, train
    if args.fit_only:
        return
    for step in args.test:
        data = replay(step, 1)
        for h in args.horizons:
            row = evaluate(model, task, data, h)
            report["test"][f"{step}_h{h}"] = row
            args.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
            print(step, h, row["events"], row["hits"], flush=True)
        del data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda:0", choices=["cuda:0", "cpu"])
    p.add_argument("--save-fit", type=Path, help="Directory for offline WM weights, no optimizer or policy")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--sources-root", type=Path, help="Use paired Newton replays with disjoint env halves")
    p.add_argument("--test-group", choices=["b","c"], default="c")
    p.add_argument("--options", help="JSON of RSSMConfig overrides")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, nargs="+", default=[499, 2499])
    p.add_argument("--test", type=int, nargs="+", default=[499, 2499])
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 8])
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/world_model_native_scene")
    p.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    p.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/world_model_training/sonic_release_g1.pt")
    p.add_argument("--mesh", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.fit_only and not args.save_fit:
        p.error("--fit-only needs --save-fit")
    if args.save_fit:
        args.save_fit.mkdir(exist_ok=True, parents=True)
    main(args)
