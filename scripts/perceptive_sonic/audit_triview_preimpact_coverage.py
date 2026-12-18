"""Check whether each foot's pre-impact signal identifies upcoming real Newton events.

Uses all continuous decision windows, not just positive examples. The event at
an executed action t is excluded. Predict the first subsequent event at t+1
or t+2, before an episode boundary. The realized pose variant is a diagnostic.
"""

import argparse
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_fit import fixed_batches
from scripts.perceptive_sonic.audit_triview_guard import (
    build,
    read,
    to_device,
    configure_execution,
    dataset,
    ContactRSSM,
    RSSMConfig,
)
from rsl_rl.triview_rssm.refinement import preimpact_risk
from rsl_rl.triview_rssm.mechanics import ContactSet, switch_risk
from rsl_rl.world_model_teacher.state import PhysicalState


def per_foot(contacts, dt):
    flat = ContactSet(*(v.flatten(0, 1).unsqueeze(1) for v in contacts))
    return preimpact_risk(flat, dt).reshape(contacts.gap.shape[:2])


def upcoming(d, hit):
    """Mask examples before scoring. Never count an opportunity across a reset."""
    eligible = (
        d["valid"][:-2] & d["continuation"][:-2] & d["valid"][1:-1] & d["continuation"][1:-1] & d["valid"][2:]
    )
    eligible = eligible[..., None] & ~hit[:-2]
    first = eligible & hit[1:-1]
    second = eligible & ~first & hit[2:]
    return eligible, first, second


def quality(scores, hit, d, cut):
    eligible, first, second = upcoming(d, hit)
    positives = first | second
    result = dict(
        windows=int(eligible.sum()),
        cases=int(positives.sum()),
        one=int(first.sum()),
        two=int(second.sum()),
        rate=float(positives.sum() / eligible.sum()),
        blocked=int((positives & cut[:-2, :, None]).sum()),
    )
    for name, signal in scores.items():
        score = signal[:-2]
        rows = {}
        for threshold in (0.01, 0.05, 0.1, 0.2, 0.4):
            pred = eligible & (score > threshold)
            tp = pred & positives
            rows[str(threshold)] = dict(
                alerts=int(pred.sum()),
                correct=int(tp.sum()),
                precision=float(tp.sum() / pred.sum().clamp_min(1)),
                recall=float(tp.sum() / positives.sum().clamp_min(1)),
                recall_one=float((pred & first).sum() / first.sum().clamp_min(1)),
                recall_two=float((pred & second).sum() / second.sum().clamp_min(1)),
            )
        result[name] = rows
    return result


@torch.no_grad()
def measure(args):
    ck = read(args.checkpoint)
    source = read(args.replay)
    if Path(source["checkpoint"]).resolve() != args.checkpoint.resolve():
        raise ValueError("The frozen audit and the predictor checkpoint differ")
    task, initial, _ = build(ck, args)
    device = torch.device(args.device)
    task = to_device(task, device)
    model = ContactRSSM(RSSMConfig(**ck["metadata"]["dynamics_config"]), initial.solver)
    model.load_state_dict(ck["modules"]["world_model"])
    model.eval().to(device)
    replay = dataset(source, device)
    d = source["replay"]["data"]
    results = []
    for i, batch in enumerate(fixed_batches(replay, args.batch, 1)):
        state, real = (PhysicalState(*(v[:, 0] for v in group)) for group in (batch.state, batch.next_state))
        xi = batch.physics[:, 0]
        prev = task.layout.memory(batch.memory)["previous_action"][:, 0]
        frame = task.mesh_frame(state, xi)
        out = model(model.start_memory(batch), state, prev, batch.action[:, 0], xi, frame, task, actor=True)
        dt = model.solver.dt
        cut = switch_risk(frame.contacts, dt)
        estimate = per_foot(task.mesh_frame(out.state, xi).contacts, dt)
        actual = per_foot(task.mesh_frame(real, xi).contacts, dt)
        results.append(torch.cat((estimate, actual, cut[:, None]), -1).cpu())
        if i % 20 == 0:
            print("scored batch", i, flush=True)
    both = torch.cat(results).view(*d["valid"].shape, 5)
    estimate, actual, cut = both[..., :2], both[..., 2:4], both[..., 4].bool()
    force = d["wrench"][..., -1, 6:]
    hit = force[..., :2].norm(dim=-1) > (force[..., 2].abs() * source["ratio"]).clamp_min(source["minimum"])
    label = d["reward_components"][..., replay.config.reward_term_names.index("foot_stumble")]
    torch.testing.assert_close(hit.float().sum(-1) * source["stumble_weight_dt"], label)
    unblocked = (~cut).unsqueeze(-1)
    return quality(
        dict(
            predicted=estimate,
            after_switch_guard=estimate * unblocked,
            realized=actual,
            realized_after_guard=actual * unblocked,
        ),
        hit,
        d,
        cut,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/world_model_native_scene")
    p.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    p.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/world_model_training/sonic_release_g1.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    wp.init()
    configure_execution('none', False)
    args.report.write_text(json.dumps(measure(args), indent=2, allow_nan=False) + "\n")
