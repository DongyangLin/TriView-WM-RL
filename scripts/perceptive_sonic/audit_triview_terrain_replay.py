"""Paired motion / local surface diagnostics. No optimizer, no rollout resets."""

import argparse
from unittest.mock import patch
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
from rsl_rl.triview_rssm.shank_support import support_solver
from rsl_rl.triview_rssm.mechanics import AppliedContact, switch_risk, contact_jacobian
from rsl_rl.world_model_teacher.state import state_is_valid, PhysicalState, select_lanes, flatten_state


def observe(task, state, frame):
    mesh = task.grounded_terrain.mesh
    c = frame.contacts
    feet = frame.frames.position
    # Downward ray through the actual root and each sole, not through the origin.
    points = torch.cat((state.position[:, None], feet), 1)
    floor = mesh.height(points[..., :2])
    gap = torch.where(c.valid, c.gap, 1.0)[..., ::2].amin(-1)
    return dict(
        raw=flatten_state(state),
        feet=feet,
        floor=floor,
        gap=gap,
        candidates=torch.where(c.valid, c.gap, 1.0)[..., ::2],
        vn=(c.velocity * c.normal).sum(-1)[..., ::2],
        tread=c.valid[..., ::2].any(-1),
        any_face=c.valid.any(-1),
        switch=switch_risk(c),
        spin=frame.bodies.angular_velocity.norm(dim=-1).amax(-1),
    )


def measured_step(task, model, state, frame, xi, action, wrench, external=None):
    # Newton records moments at ankle link origins, solver uses sole sites.
    arm = (frame.frames.rotation @ task.analytic.kinematics.contact_site_offset).unsqueeze(-2)
    force = wrench[..., :3]
    moment = wrench[..., 3:6] - torch.cross(arm, force, dim=-1)
    load = AppliedContact(force, moment, wrench[..., 6:9], None, None)
    extra = None
    if external is not None:
        ids = task.grounded_terrain.shank_ids
        shank = frame.frames._replace(position=frame.bodies.position.index_select(1, ids))
        jac = contact_jacobian(state, shank, model.solver.ancestor.index_select(0, ids))
        extra = (external @ jac).sum(1)
    return model.solver(
        state,
        frame,
        task.physics.com(xi),
        task.actuator_target(action, xi),
        load,
        force.new_zeros(len(force), 35),
        reaction=extra,
    )


def stack(rows):
    return {k: torch.stack([r[k] for r in rows]).cpu() for k in rows[0]}


@torch.no_grad()
def rollout(task, model, replay, t, mode, horizon, external=None):
    d = replay.data
    xi = d['physics'][t]
    lanes = torch.arange(len(xi), device=xi.device)
    batch = replay.dynamics_windows(torch.full_like(lanes, t), lanes, 1, xi.device)
    hidden = model.start_memory(batch)
    state = unflatten_state(d['state'][t])
    frame = task.mesh_frame(state, xi)
    rows = [observe(task, state, frame)]
    forces = []
    substeps = []
    valid = []
    keep = d['valid'][t].clone()
    if t:
        keep &= d['continuation'][t - 1]
    for j in range(t, t + horizon):
        if j > t:
            keep &= d['valid'][j] & d['continuation'][j - 1]
        action = d['action'][j]
        prev = task.layout.memory(d['memory'][j])['previous_action']
        if mode == 'real':
            nxt = unflatten_state(d['next_state'][j])
            force = d["wrench_by_source"][j, ..., 0, :3]
        elif mode in ('wrench', 'measured_legs', 'measured_feet'):
            if mode == 'wrench':
                wrench, other = d["wrench"][j], None
            else:
                wrench = external[j - t, :, :2]
                other = external[j - t, :, 2:] if mode == 'measured_legs' else None
            nxt = measured_step(task, model, state, frame, xi, action, wrench, other)
            force = d["wrench_by_source"][j, ..., 0, :3]
        else:
            inputs = frame
            if mode == 'geometry':
                # Supply the actual contact descriptors and gaps only. Shift the
                # witness to preserve its relative lever arm on the imagined foot.
                real = task.mesh_frame(unflatten_state(d['state'][j]), xi)
                shift = frame.frames.position - real.frames.position
                inputs = frame._replace(
                    contacts=real.contacts._replace(point=real.contacts.point + shift.unsqueeze(-2))
                )
            pred = model(hidden, state, prev, action, xi, inputs, task)
            hidden = pred.hidden
            nxt = pred.state
            force = pred.wrench_by_source[..., 0, :3]
        keep &= state_is_valid(nxt) & force.flatten(1).isfinite().all(-1)
        state = PhysicalState(*(select_lanes(keep, v, old) for v, old in zip(nxt, state, strict=True)))
        frame = task.mesh_frame(state, xi)
        rows.append(observe(task, state, frame))
        substeps.append(force[..., 2])
        forces.append(force.mean(-2))
        valid.append(keep.clone())
    return dict(
        **stack(rows),
        substeps=torch.stack(substeps).cpu(),
        force=torch.stack(forces).cpu(),
        valid=torch.stack(valid).cpu(),
    )


@torch.no_grad()
def measure(args):
    saved, src = read(args.checkpoint), read(args.replay)
    if src['scene_fingerprint'] != saved['metadata']['scene_fingerprint']:
        raise ValueError("Terrain differs")
    device = torch.device('cuda:0')
    task, initial, _ = build(saved, args)
    task = to_device(task, device)
    replay = dataset(src, device)
    model = ContactRSSM(RSSMConfig(**saved["metadata"]["dynamics_config"]), initial.solver)
    model.load_state_dict(saved["modules"]["world_model"])
    if args.shank_support or args.unified_contact:
        from dataclasses import replace

        model.config = replace(model.config, shank_support=True, unified_contact=args.unified_contact)
    model.eval().to(device)
    result = dict(
        checkpoint=str(args.checkpoint),
        source=str(args.replay),
        runs={},
        radii=task.grounded_terrain.side_radii.cpu(),
    )
    if args.newton:
        sim = read(args.newton)
        if Path(sim["source"]).resolve() != args.replay.resolve() or sim["mesh"] != src["scene_fingerprint"]:
            raise ValueError("Newton baseline differs")
        links = [
            sim["links"].index(n)
            for n in ("left_ankle_roll_link", "right_ankle_roll_link", "right_knee_link", "left_knee_link")
        ]
    for t in args.starts:
        external = sim["branches"][f"{t}_32"]["external"][:, :, links].to(device) if args.newton else None
        runs = result["runs"][t] = {}
        for mode in args.modes:
            # Record contact impulses in this offline process only. Keep the
            # training graph and model return signature unchanged.
            impulses = []

            def instrument(contact, response, dt):
                from rsl_rl.triview_rssm.unified_contact import coupled_solver

                solve = (coupled_solver if model.config.unified_contact else support_solver)(contact, response, dt)

                def record(speed, distance, *step):
                    result = solve(speed, distance, *step)
                    impulses.append(result[-1][:, -2:] / dt)
                    return result

                return record

            fn = "mechanics.coupled_solver" if model.config.unified_contact else "shank_support.support_solver"
            with patch("rsl_rl.triview_rssm." + fn, instrument):
                y = rollout(task, model, replay, t, mode, args.horizon, external)
            if impulses:
                y["shank_force"] = torch.stack(impulses).unflatten(0, (args.horizon, -1)).mean(1).cpu()
            runs[mode] = y
            dz = y['raw'][-1, :, 2] - src['replay']['data']['next_state'][t + args.horizon - 1, :, 2]
            print(t, mode, int(y['valid'][-1].sum()), float(dz[y['valid'][-1]].mean()), flush=True)
        torch.save(result, args.report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('replay', type=Path)
    p.add_argument('--starts', type=int, nargs='+', default=[0, 80, 160, 240, 320])
    p.add_argument('--unified-contact', action='store_true')
    p.add_argument('--shank-support', action='store_true')
    p.add_argument('--newton', type=Path)
    p.add_argument(
        '--modes',
        nargs='+',
        choices=['measured_legs', 'measured_feet', 'real', 'model', 'geometry', 'wrench'],
        default=['real', 'model', 'wrench', 'geometry'],
    )
    p.add_argument('--horizon', type=int, default=32)
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=ROOT / '.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT / '.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT / '.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    wp.init()
    configure_execution('none', False)
    measure(args)
