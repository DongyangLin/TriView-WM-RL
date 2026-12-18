"""Open-loop height and terrain load error under exactly recorded actions.

This is a replay diagnostic. It never cuts the model on a switch, so the
surviving no-switch subset is reported separately from the full population.
"""

import argparse
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_guard import (
    build,
    read,
    to_device,
    configure_execution,
    dataset,
    ContactRSSM,
    RSSMConfig,
    unflatten_state,
)
from rsl_rl.triview_rssm.mechanics import switch_risk
from rsl_rl.world_model_teacher.state import state_is_valid, PhysicalState, select_lanes


def buried(task, frame):
    feet = frame.frames.position
    z = task.grounded_terrain.mesh.height(feet[..., :2])
    return (z.isfinite() & (feet[..., 2] < z - 0.10)).all(-1)


def stats(rows):
    table = []
    final = torch.cat(rows[-1], 0)
    # Compare the same lanes across time, even as the eligible population changes.
    full = final[:, 0].bool() & final[:, 1].bool()
    for i, group in enumerate(rows):
        x = torch.cat(group, 0)
        row = dict(step=i + 1)
        for name, mask in (
            ("all", x[:, 0].bool()),
            ("no_switch", x[:, 0].bool() & x[:, 1].bool()),
            ("fixed_h32", full),
        ):
            d = x[mask]
            if not len(d):
                continue
            row[name] = dict(
                n=len(d),
                z_bias=float(d[:, 2].mean()),
                z_mae=float(d[:, 2].abs().mean()),
                low_30cm=float((d[:, 2] < -0.30).float().mean()),
                terrain_force_z_pred=float(d[:, 3].mean()),
                terrain_force_z_real=float(d[:, 4].mean()),
                missing_load=float(((d[:, 3] < 15.0) & (d[:, 4] > 150.0)).float().mean()),
                below_pred=float(d[:, 5].mean()),
                below_real=float(d[:, 6].mean()),
            )
        table.append(row)
    return table


@torch.no_grad()
def measure(args):
    saved = read(args.checkpoint)
    source = read(args.replay)
    if Path(source["checkpoint"]).resolve() != args.checkpoint.resolve():
        raise ValueError("Replay was not collected with the anchor checkpoint")
    if source["scene_fingerprint"] != saved["metadata"]["scene_fingerprint"]:
        raise ValueError("Terrain differs")
    device = torch.device("cuda:0")
    task, initial, _ = build(saved, args)
    task = to_device(task, device)
    replay = dataset(source, device)
    data = replay.data
    lanes = torch.arange(replay.config.num_envs, device=device)
    results = {}
    for ckpt in [args.checkpoint, *args.more]:
        ck = read(ckpt)
        for k in ("layout", "dynamics_config", "scene_fingerprint", "physics_constants_hash"):
            if ck['metadata'][k] != saved['metadata'][k]:
                raise ValueError(k)
        model = ContactRSSM(RSSMConfig(**ck["metadata"]["dynamics_config"]), initial.solver)
        model.load_state_dict(ck["modules"]["world_model"])
        model.eval().to(device)
        groups = {name: [[] for _ in range(32)] for name in ("reset", "in_motion")}
        for t in (0, 80, 160, 240, 320):
            batch = replay.dynamics_windows(torch.full_like(lanes, t), lanes, 1, device)
            xi = data["physics"][t]
            state = unflatten_state(data['state'][t])
            frame = task.mesh_frame(state, xi)
            hidden = model.start_memory(batch)
            valid = data["valid"][t].clone()
            if t:
                valid &= data["continuation"][t - 1]
            uncut = torch.ones_like(valid)
            for i in range(32):
                j = t + i
                if i:
                    valid &= data["continuation"][j - 1] & data["valid"][j]
                prev = task.layout.memory(data["memory"][j])["previous_action"]
                uncut &= ~switch_risk(frame.contacts, model.solver.dt)
                pred = model(hidden, state, prev, data["action"][j], xi, frame, task)
                valid &= state_is_valid(pred.state) & pred.wrench_by_source.flatten(1).isfinite().all(-1)
                state = PhysicalState(
                    *(select_lanes(valid, v, old) for v, old in zip(pred.state, state, strict=True))
                )
                hidden = select_lanes(valid, pred.hidden, hidden)
                frame = task.mesh_frame(state, xi)
                measured = unflatten_state(data['next_state'][j])
                real_frame = task.mesh_frame(measured, xi)
                pred_z = pred.wrench_by_source[..., 0, 2].mean(-1).sum(-1)
                true_z = data["wrench_by_source"][j, ..., 0, 2].mean(-1).sum(-1)
                row = torch.stack(
                    (
                        valid,
                        uncut,
                        state.position[:, 2] - measured.position[:, 2],
                        pred_z,
                        true_z,
                        buried(task, frame),
                        buried(task, real_frame),
                    ),
                    dim=-1,
                )
                groups["reset" if not t else "in_motion"][i].append(row.cpu())
        result = {k: stats(v) for k, v in groups.items()}
        results[str(ckpt)] = result
        args.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(ckpt, result['reset'][-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("--more", type=Path, nargs="*", default=[])
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/world_model_native_scene")
    p.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    p.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/world_model_training/sonic_release_g1.pt")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    wp.init()
    configure_execution('none', False)
    measure(args)
