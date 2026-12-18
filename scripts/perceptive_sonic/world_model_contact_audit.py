"""Paired, isolated dynamics updates and open-loop Teacher F reward checks."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import torch

from rsl_rl.world_model_teacher.compact_replay import CompactReplay
from rsl_rl.world_model_teacher.dynamics_graph import DynamicsGraph
from rsl_rl.world_model_teacher.rotations import yaw_mat
from rsl_rl.world_model_teacher.state import PhysicalState, state_is_valid


def binary_counts(predicted, actual, mask):
    return dict(tp=int((mask & predicted & actual).sum()), fp=int((mask & predicted & ~actual).sum()),
                fn=int((mask & ~predicted & actual).sum()))


@torch.no_grad()
def _predict(model, task, batch):
    """Use only the initial sensor clocks, then feed back imagined clock state."""
    state = PhysicalState(*(x[:, 0] for x in batch.state))
    valid = batch.mask()
    live = valid[:, 0]
    memory = batch.memory[:, 0]
    rows = []
    for t in range(valid.shape[1]):
        xi = batch.physics[:, t]
        _, height, inside, geometry = task.terrain_contact_observation(state, xi)
        previous = task.layout.memory(memory)["previous_action"]
        pred = model(state, height, task.actuator_target(batch.action[:, t], xi), task.physics.normalize(xi),
                     task.actuator_target(previous, xi), geometry, friction=task.contact_friction(xi))
        live = live & valid[:, t] & inside & geometry.valid & state_is_valid(pred.state)
        out = task.step(model, pred, batch.context[:, t], memory, xi, batch.action[:, t],
                        batch.control[:, t], source_rotation=state.rotation)
        memory, state = out.next_memory, pred.state
        rows.append(dict(valid=live, root=state.position, reward=out.analytic_components,
                         force=pred.normal_contact_force, timers=out.timers.unflatten(-1, (2, 4)),
                         speed=out.bodies.linear_velocity[:, task.analytic.foot_indices, :2].norm(dim=-1)))
    return SimpleNamespace(**{k: torch.stack([r[k] for r in rows], 1) for k in rows[0]})


@torch.no_grad()
def _measure(task, batch, outputs):
    eligible = torch.stack([x.valid for x in outputs.values()]).all(0) & ~batch.episode_end
    actual = batch.reward_components
    terms = {k: batch.reward_names.index(k) for k in ('foot_slip', 'foot_stumble', 'unsupported_touchdown')}
    timers = batch.auxiliary_target[..., 2:10].unflatten(-1, (2, 4))
    local = batch.auxiliary_target[..., 10:16].unflatten(-1, (2, 3))
    force = (yaw_mat(batch.next_state.rotation).unsqueeze(-3) @ local.unsqueeze(-1)).squeeze(-1)
    speed = task.bodies(batch.next_state, batch.physics).linear_velocity[..., task.analytic.foot_indices, :2].norm(dim=-1)
    terrain = task.layout.context(batch.context)['terrain']
    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
    stairs = torch.stack([terrain[..., i+1] for i, name in enumerate(task.physics_rewards.terrain_names)
                          if 'stair' in name], -1).amax(-1) > .5
    def hit(f):
        xy = f[..., :2].norm(dim=-1)
        return (xy > minimum) & (xy > ratio * f[..., 2].abs())
    def landing(f, clock):
        p = task.grounded_terrain.touchdown
        return ((f.norm(dim=-1) > p['force_threshold']) & (clock[..., 0] > 0.) &
                (clock[..., 0] <= task.failure_config.dt * 1.01) & (clock[..., 3] >= p['min_air_time']))
    # Validate the pulse independently of the learned trajectory. Supply the
    # measured clocks and force, then recompute support from the actual pose.
    measured = []
    for i in range(eligible.shape[1]):
        state = PhysicalState(*(v[:, i] for v in batch.next_state))
        terrain_cost = task.grounded_terrain(
            state, task.bodies(state, batch.physics[:, i]), task.layout.context(batch.context[:, i]),
            force[:, i], timers[:, i], landing_probability=landing(force[:, i], timers[:, i]).float())
        measured.append(terrain_cost[:, task.grounded_terrain.names.index('unsupported_touchdown')])
    measured = torch.stack(measured, 1)
    actual_td = actual[..., terms['unsupported_touchdown']]
    result = {'measured_inputs': dict(n=int(eligible.sum()),
                  mae=float((measured - actual_td)[eligible].abs().mean()),
                  penalties=binary_counts(measured < 0., actual_td < 0., eligible))}
    for name, x in outputs.items():
        result[name] = {}
        for start, end in ((0, 1), (0, 8), (8, 32), (0, 32)):
            sel = eligible[:, start:end]
            def mean(value):
                return float(value[:, start:end][sel].mean())
            def conditional(value, mask):
                values = value[:, start:end][mask[:, start:end] & sel[..., None]]
                return float(values.float().mean()) if values.numel() else None
            use = torch.zeros_like(eligible)
            use[:, start:end] = sel
            loaded = force.norm(dim=-1) > 15.
            pred_loaded = x.force.norm(dim=-1) > 15.
            td = terms['unsupported_touchdown']
            err = x.reward - actual
            row = dict(n=int(sel.sum()), root_mm=mean((x.root - batch.next_state.position).norm(dim=-1))*1000,
                       total_mae=mean(err.sum(-1).abs()), loaded_speed_mae=conditional((x.speed-speed).abs(), loaded),
                       low_fp=conditional(pred_loaded, ~loaded), high_fn=conditional(~pred_loaded, loaded),
                       sensor_phase_error=mean(((x.timers[..., 0] > 0.) != (timers[..., 0] > 0.)).float()),
                       stair_hits=binary_counts(hit(x.force), hit(force), (use & stairs)[..., None]),
                       landing_events=binary_counts(landing(x.force, x.timers), landing(force, timers), use[..., None]),
                       real_td=mean(actual[..., td]), predicted_td=mean(x.reward[..., td]),
                       real_td_count=int(((actual[..., td] < 0.) & use).sum()),
                       predicted_td_count=int(((x.reward[..., td] < 0.) & use).sum()))
            if name != 'v18':
                row["landing_penalties"] = binary_counts(x.reward[..., td] < 0., actual[..., td] < 0., use)
            row.update({k+'_mae': mean(err[..., i].abs()) for k, i in terms.items()})
            result[name][f'{start+1}-{end}'] = row
        print('[contact validation]', name, result[name]['1-32'], flush=True)
    return result


def compare_contact(model, task, replay, saved, adapter, args, weights):
    """Identical start, Adam state and batches for every variant. No checkpoint writes."""
    device = next(model.parameters()).device
    meta = saved["metadata"]
    cfg = meta['config']
    other = torch.load(args.compare_contact, map_location="cpu", weights_only=True, mmap=True)
    for k in ("schema_id", "scene_fingerprint", "physics_constants_hash", "rank"):
        if meta[k] != other["metadata"][k]:
            raise ValueError(f'Validation replay differs in {k}')
    if args.contact_updates < 1 or meta["runner_version"] != 18:
        raise ValueError("Use a v18 source and a positive number of local updates")
    if other["iteration"] <= saved["iteration"] or other["metadata"]["runner_version"] != 18:
        raise ValueError("Contact validation requires a later v18 checkpoint")
    held = CompactReplay(replay.config, schema_id=replay.schema_id)
    held.load_state_dict(other['replay'])
    adapter.reference_cache.load_state_dict(other["runner_state"]["reference_cache"])
    held.context_resolver = replay.context_resolver
    torch.manual_seed(args.seed + 1)
    validation = held.to_world_model_batch(held.sample_windows(4096, 32), device)
    vel, phase, side = weights
    variants = {'baseline': (0., 0., 0.), 'velocity': (vel, 0., 0.),
                'velocity_phase': (vel, phase, 0.), 'all': (vel, phase, side)}
    outputs = {}
    for name, (v, p, s) in variants.items():
        candidate = deepcopy(model)
        candidate.config = replace(model.config, event_touchdown=True, foot_velocity_coef=v,
                                   contact_phase_coef=p, stumble_coef=s)
        opt = torch.optim.Adam(candidate.parameters(), lr=cfg['lr'])
        opt.load_state_dict(deepcopy(saved['optimizers']['world_model']))
        graph = DynamicsGraph(candidate, task)
        torch.manual_seed(args.seed + 2)
        for _ in range(args.contact_updates):
            batch = replay.sample_dynamics_batch(cfg['wm_batch'], cfg['wm_window'], device)
            graph.backward(batch)
            torch.nn.utils.clip_grad_norm_(graph.parameters, 1., error_if_nonfinite=True)
            opt.step()
        print('[contact updates]', name, args.contact_updates, flush=True)
        if name == 'baseline':
            candidate.config = replace(candidate.config, event_touchdown=False)
            outputs['v18'] = _predict(candidate, task, validation)
            candidate.config = replace(candidate.config, event_touchdown=True)
        outputs['event_only' if name == 'baseline' else name] = _predict(candidate, task, validation)
        del graph, opt, candidate
    return dict(source=str(args.checkpoint), validation=str(args.compare_contact), seed=args.seed,
                source_iteration=saved['iteration'], validation_iteration=other['iteration'],
                terrain=meta['scene_fingerprint'], rank=meta['rank'],
                updates=args.contact_updates, batch=cfg['wm_batch'], window=cfg['wm_window'],
                weights=variants, windows=4096, results=_measure(task, validation, outputs))
