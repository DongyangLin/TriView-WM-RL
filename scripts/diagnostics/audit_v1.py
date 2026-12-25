"""Paired V1 diagnostics on Newton replay with the original terrain and task."""

import json
from dataclasses import replace

import torch

from triview.rssm.model import Belief
from triview.rssm.reconstruction import DT, proprio_truth, reconstruct
from triview.training.compact_model import CompactPrediction
from triview.training.compact_task import SENSOR_CONTACT_THRESHOLD
from triview.training.physical_rollout import advance_camera, initial_belief, physical_return
from triview.training.reward_groups import GROUPS, grouped_rewards
from triview.training.rotations import so3_log, yaw_mat
from triview.training.state import integrate_velocity, unflatten_state, velocity_increment
from triview.training.trainer import frozen_parameters


@torch.no_grad()
def reconstruction(runner, data, contexts, batch):
    task, model = runner.task, runner.model
    xi = data["physics"][:, 0]
    defaults = task.physics.defaults(xi)
    state = unflatten_state(data["state"][:, 0])
    m = data["memory"][:, 0]
    names = task.layout.reward_names
    real = grouped_rewards(data["reward_components"], names)
    valid = batch.mask()
    ankle_ids = [i for i, name in enumerate(task.analytic.kinematics.joint_names) if "ankle" in name]
    if len(ankle_ids) != model.config.ankle_dim:
        raise ValueError("Ankle acceleration labels differ from the G1 feet_acc selection")
    acceleration = (batch.next_state.joint_velocity - batch.state.joint_velocity)[..., ankle_ids] / DT
    aux = batch.auxiliary_target
    foot_contact = batch.body_contact.index_select(2, model.feet)
    report = {
        "reward_sum_max_error": float((real.sum(-1) - data["reward"]).abs()[valid].max()),
        "ankle_fd_mae_rad_s2": float(
            (acceleration - aux[..., -10 - len(ankle_ids) : -10])[valid].abs().mean()
        ),
        "foot_normal_max_error_N": float(
            (foot_contact[..., 7:10].flatten(-2) - aux[..., 10:16])[valid].abs().max()
        ),
        "foot_event_disagreement": float((foot_contact[..., -1] != aux[..., -4:-2])[valid].float().mean()),
    }
    feet = task.analytic.foot_indices
    sensor = model.sensor
    belief = initial_belief(sensor, batch.prefix)
    predicted = state
    for t in range(32):
        truth = unflatten_state(data["next_state"][:, t])
        prop = proprio_truth(truth, defaults)
        h = sensor.advance(belief, data["action"][:, t])
        predicted = reconstruct(predicted, sensor.proprio(h), defaults)
        belief = Belief(h, sensor.prior(h).mean)
        source = state.rotation
        state = reconstruct(state, prop, defaults)
        aux = data["auxiliary_target"][:, t]
        local = aux[:, 10:16].reshape(-1, 2, 3)
        normal = (yaw_mat(truth.rotation)[:, None] @ local[..., None]).squeeze(-1)
        events = foot_contact[:, t, :, 11:]
        p = CompactPrediction(
            state,
            aux[:, 16 : 10 + runner.adapter.sensor_dim],
            state.position,
            normal_contact_force=normal,
            support_norm=data["last_support_norm"][:, t] if "last_support_norm" in data else None,
            substep_contact=events,
        )
        r = task.step(
            model,
            p,
            contexts[t],
            m,
            xi,
            data["action"][:, t],
            data["control"][:, t],
            source_rotation=source,
            smooth=False,
        )
        m = r.next_memory
        if t + 1 not in (1, 5, 8, 32):
            continue
        use = valid[:, t]
        if not use.any():
            report[t + 1] = dict(samples=0)
            continue
        body = task.bodies(truth, xi)

        def drift(estimate, bodies):
            foot = (bodies.position[:, feet] - body.position[:, feet]).norm(dim=-1)
            angle = so3_log(estimate.rotation.transpose(-1, -2) @ truth.rotation).norm(dim=-1)
            return dict(
                root_m=float((estimate.position - truth.position)[use].norm(dim=-1).mean()),
                rotation_rad=float(angle[use].mean()),
                foot_m=float(foot[use].mean()),
            )

        error = grouped_rewards(r.analytic_components, names) - real[:, t]
        report[t + 1] = dict(
            samples=int(use.sum()),
            **drift(state, r.bodies),
            prior=drift(predicted, task.bodies(predicted, xi)),
            reward_mae=dict(zip(GROUPS, error[use].abs().mean(0).tolist())),
            failure_disagreement=float((r.failure.bool() != data["terminated"][:, t])[use].float().mean()),
        )
    return report


@torch.no_grad()
def gradients(runner, batch, contexts):
    model, task, actor = runner.model, runner.task, runner.policy.actor
    sensor, curve = model.sensor, actor.trajectory
    cfg = curve.config
    frame = batch.sensor[:, 0]
    belief = initial_belief(sensor, batch.prefix)
    state = type(batch.state)(*(x[:, 0] for x in batch.state))
    m, xi = batch.memory[:, 0], batch.physics[:, 0]
    anchor = task.layout.memory(m)["previous_residual"]
    reference = batch.task_command[:, 0]
    nominal, proposal = actor(
        sensor,
        belief,
        frame[:, :93],
        reference,
        batch.base_action[:, 0],
        anchor,
        batch.residual_velocity[:, 0],
    )
    proposal = curve.project(proposal, anchor)

    def physical(d, trace=None):
        def record(p, r, valid, live):
            contact = torch.cat(
                (p.substep_contact.flatten(1) > SENSOR_CONTACT_THRESHOLD, r.contact_logits > 0), 1
            )
            trace.append((contact & valid[:, None], live))

        return physical_return(
            model,
            task,
            belief,
            state,
            m,
            xi,
            contexts,
            nominal + d,
            d,
            cfg,
            runner.config.imagination_guard,
            trace=record if trace is not None else None,
        )

    correction = curve.correct(proposal, anchor, physical)
    original = curve(proposal, anchor)
    baseline = physical(original)
    direction = torch.randn_like(proposal)
    direction = direction / direction.norm(dim=(1, 2), keepdim=True)
    eps = 0.002
    perturbations = [curve(proposal + sign * eps * direction, anchor) for sign in (1, -1)]
    probes = torch.stack(perturbations)
    changes = torch.diff(probes, dim=2, prepend=curve.anchor(anchor)[None, :, None].expand(2, -1, -1, -1))
    saturated = curve.binding(probes, changes).any((0, 2, 3))
    traces = ([], [])
    plus, minus = (physical(d, trace) for d, trace in zip(perturbations, traces))
    switched = torch.stack([a[0] != b[0] for a, b in zip(*traces)]).any((0, 2))
    boundary = ~torch.stack([mask for trace in traces for _, mask in trace]).all(0)
    fd = (plus - minus) / (2 * eps)
    ad = (direction * correction.gradient).sum((1, 2))
    updated = curve(correction.coefficients, anchor)
    gain = physical(updated) - baseline
    use = torch.isfinite(gain) & torch.isfinite(fd) & ~correction.fallback
    result = dict(
        fd_abs_mean=float(fd[use].abs().mean()) if use.any() else None,
        ad_abs_mean=float(ad[use].abs().mean()) if use.any() else None,
        fd_relative_l1=float((fd-ad)[use].abs().sum() / fd[use].abs().sum().clamp_min(1.e-8)) if use.any() else None,
        samples=int(use.sum()),
        physical_gain=float(gain[use].mean()) if use.any() else None,
        improved=float((gain[use] > 0).float().mean()) if use.any() else None,
        clip_fraction=float(correction.clipped.mean()),
        fallback=int(correction.fallback.sum()),
        update_max=float((updated - original).abs().max()),
        directional_fd_mae=float((fd - ad)[use].abs().mean()) if use.any() else None,
    )
    buckets = {
        "contact_switch": switched,
        "mask_boundary": boundary,
        "saturated": saturated,
        "interior": ~(switched | boundary | saturated),
    }
    result["fd_buckets"] = {
        key: dict(
            samples=int((use & flag).sum()),
            mae=float((fd - ad)[use & flag].abs().mean()) if (use & flag).any() else None,
        )
        for key, flag in buckets.items()
    }
    return result


@torch.no_grad()
def memory_recovery(runner):
    """Compare cached/refiltered beliefs to the longest available same-episode refilter."""
    replay, sensor = runner.replay, runner.model.sensor
    data = replay.data
    device = data["valid"].device
    envs = torch.arange(min(64, replay.config.num_envs), device=device)
    ages = torch.arange(replay.size, device=device)
    rows = (replay.ptr - replay.size + ages) % replay.config.steps
    valid = data["valid"][rows[:, None], envs]
    steps = data["episode_step"][rows[:, None], envs]
    groups = {"middle": valid & (steps >= 32) & (ages[:, None] >= 32),
              "near_reset": valid & (steps < 10)}
    report = {}
    for name, eligible in groups.items():
        # One deterministic sample per eligible environment, nearest the middle of the ring.
        distance = (ages - replay.size // 2).abs()
        full_history = getattr(runner.policy, "full_history", False)
        if full_history:
            eligible &= ages[:, None] >= steps.clamp_max(9)
        use = eligible.any(0)
        ids = envs[use]
        group = report[name] = {"samples": len(ids)}
        if not len(ids):
            continue
        starts = torch.where(eligible[:, use], distance[:, None], replay.size).argmin(0)
        index = (rows[starts], ids)
        base, command = (data[key][index].to(runner.device) for key in ("base_action", "task_command"))

        if full_history:
            history = replay.history(starts, ids)["sensor"][..., :93].to(runner.device)

        def recover(length):
            prefix, update = replay.filter_prefix(starts, ids, runner.device, length)
            obs = prefix[0][:, -1]
            belief = initial_belief(sensor, prefix)
            if getattr(runner.policy, "command_free", False):
                residual = runner.policy.actor(sensor, belief, obs[:, :93], base)
            else:
                _, chunk = runner.policy.actor(sensor, belief, history if full_history else obs[:, :93], command, base)
                residual = chunk[:, 0]
            return (belief.memory, belief.latent, residual), prefix[2][:, -1], runner.wm_update_id - update

        reference, available, _ = recover(replay.size - 1)
        group["available_history"] = float(available.float().mean())
        for k in (0, 9, 32):
            recovered, length, age = recover(k)
            stats = group[f"k{k}"] = dict(history_length=float(length.float().mean()),
                                         anchor_age=float(age.float().mean()))
            for key, x, y in zip(("hidden", "posterior", "action"), recovered, reference):
                stats[key + "_recovery_mae"] = float((x - y).abs().mean())
    return report


def audit_indices(replay, width):
    """Prefer the middle window, reserving a full refilter prefix even in short rings."""
    last = replay.size - width
    if last < 0:
        raise ValueError(f"WM audit needs at least {width} replay rows")
    start = min(last, max(replay.refilter_steps, last // 2)) if replay.config.rssm_dim else 0
    row = (replay.ptr - replay.size + start) % replay.config.steps
    valid = replay.data["valid"][row]
    if replay.config.sonic_stride:
        # Spread both groups across the terrain columns, even when columns are contiguous.
        def sample(ids):
            available = ids[valid[ids]]
            if len(available) <= 64:
                return available
            return available[torch.arange(64, device=ids.device) * len(available) // 64]

        envs = torch.cat([sample(ids) for ids in replay.group_ids])
    else:
        envs = valid.nonzero(as_tuple=True)[0][:64]
    if not len(envs):
        raise ValueError(f"No valid starts in replay row {start}")
    return torch.full_like(envs, start), envs


@torch.no_grad()
def prediction_audit(runner, starts, envs, batch):
    """Pair cached and refiltered predictions under the same actions, labels and sensor noise."""
    from triview.training.v1_loss import sequence_loss

    replay = runner.replay
    prefix, update = replay.filter_prefix(starts, envs, runner.device, length=0)
    cold = replace(batch, prefix=prefix, anchor_update=update)
    mask = batch.mask()
    device = batch.action.device
    report = {"start": int(starts[0]), "samples": len(envs)}
    for name, sample in (("cold_start", cold), ("refiltered", batch)):
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            losses = sequence_loss(runner.model, runner.task, sample, mask)
        length = sample.prefix[2][:, -1]
        report[name] = {
            "history_length": float(length.float().mean()),
            "full_history_samples": int((length == replay.refilter_steps).sum()),
            "anchor_age": float((runner.wm_update_id - sample.anchor_update).float().mean()),
            **{key: float(value) for key, value in losses.items()
               if key.startswith(("recursive/", "prior/", "sonic/", "train/"))},
        }
    return report


def sonic_comparison(mask, ends, terminated, valid, rejected, failed, predicted, actual):
    """Keep early episode ends in returns, but compare pose only at matched endpoints."""
    complete = mask[:, -1] | (mask & ends).any(1)
    paired = complete & ~rejected
    endpoint = paired & mask[:, -1] & valid
    row = dict(samples=int(paired.sum()), endpoints=int(endpoint.sum()),
               rejected=int(rejected.sum()), incomplete=int((~complete).sum()))
    if paired.any():
        delta = (predicted - actual)[paired]
        real_failure = (mask & terminated).any(1)
        row.update(predicted_return=float(predicted[paired].mean()), newton_return=float(actual[paired].mean()),
                   return_mae=float(delta.abs().mean()), return_bias=float(delta.mean()),
                   predicted_termination_rate=float(failed[paired].float().mean()),
                   newton_termination_rate=float(real_failure[paired].float().mean()),
                   termination_disagreement=float((failed ^ real_failure)[paired].float().mean()),
                   false_termination=float((failed & ~real_failure)[paired].float().mean()),
                   missed_termination=float((~failed & real_failure)[paired].float().mean()))
    return row, endpoint


@torch.no_grad()
def integration_audit(model, batch, flat):
    """Integrate Newton velocity differences on two independent, never re-anchored paths."""
    from triview.training.v1_loss import at

    cfg = model.config
    states = dict(substep=at(batch.state, 0), trapezoid=at(batch.state, 0))
    result = {"substeps": cfg.substeps, "dt": cfg.substeps * cfg.physics_dt,
              "coefficient": (cfg.substeps + 1) / (2 * cfg.substeps)}
    mask = batch.mask()
    feet = batch.body_contact.index_select(2, model.feet)[..., 11:] > .5
    events = feet.transpose(1, 2).flatten(2)
    for t in range(32):
        before, truth = at(batch.state, t), at(batch.next_state, t)
        for method, state in states.items():
            delta = velocity_increment(before, truth, state.rotation)
            prediction = integrate_velocity(state, delta, cfg.substeps, cfg.physics_dt, trapezoid=method == "trapezoid")
            states[method] = prediction
            if t + 1 not in (1, 8, 16, 32):
                continue
            errors = {
                "root_m": (prediction.position - truth.position).norm(dim=-1),
                "rotation_rad": so3_log(prediction.rotation.transpose(-1, -2) @ truth.rotation).norm(dim=-1),
                "joint_rad": (prediction.joint_position - truth.joint_position).abs().mean(-1),
            }
            window = events[..., :4 * (t + 1)]
            switch = (window[..., 1:] != window[..., :-1]).flatten(1).any(1)
            groups = result.setdefault(method, {}).setdefault(f"h{t+1}", {})
            for group, lanes in (("flat", flat), ("obstacle", ~flat), ("contact_switch", switch)):
                use = mask[:, t] & lanes
                row = groups[group] = {"samples": int(use.sum())}
                if row["samples"]:
                    for name, value in errors.items():
                        row[name + "_mean"] = float(value[use].mean())
                        row[name + "_p95"] = float(value[use].quantile(.95))
    return result


@torch.no_grad()
def rollout_audit(runner, batch, data, contexts, lanes, *, fixed=False):
    """Compare recorded actions or closed-loop SONIC with matched Newton transitions."""
    from triview.training.compact_provider import CompactInputProvider
    from triview.training.physical_rollout import physical_step, predicted_observation
    from triview.training.state import PhysicalState, select_lanes
    from triview.training.trainer import ImaginedUpdateConfig

    model, task = runner.model, runner.task
    required = data["episode_step"][:, 0].clamp_max(9)
    use = lanes if fixed else lanes & (batch.prefix[2][:, -1] >= required)
    ids = use.nonzero(as_tuple=True)[0]
    report = {"samples": len(ids), "missing_history": int((lanes & ~use).sum())}
    if not len(ids):
        return report
    prefix = tuple(x[ids] for x in batch.prefix)
    # Repeat the first episode observation for SONIC's left padding, as in collection.
    back = torch.arange(9, -1, -1, device=ids.device).minimum(prefix[2][:, -1, None])
    history = prefix[0][..., :93].gather(1, (prefix[0].shape[1] - 1 - back)[..., None].expand(-1, -1, 93))
    sensor = model.sensor
    from triview.rssm.vision import start_vision
    view = start_vision(prefix)
    belief = initial_belief(sensor, prefix)
    state = unflatten_state(data["state"][ids, 0])
    xi, memory = batch.physics[ids, 0], batch.memory[ids, 0]
    provider = CompactInputProvider(task.layout, task.physics, xi, task.observation_noise)
    refs = contexts[:, ids]
    mask, ends = batch.mask()[ids], batch.episode_end[ids]
    terminated = batch.terminated[ids]
    measured = data["reward"][ids]
    live = torch.ones_like(mask[:, 0])
    rejected = torch.zeros_like(live)
    failed = torch.zeros_like(live)
    predicted = measured.new_zeros(len(ids))
    actual = torch.zeros_like(predicted)
    gamma = ImaginedUpdateConfig().gamma
    observation = None
    for t in range(32):
        if fixed:
            # A recorded control sequence ends with the last real transition.
            live &= mask[:, t]
            action, residual = batch.action[ids, t], data["control"][ids, t]
        else:
            reference = batch.task_command[ids, 0] if t == 0 else provider.motion_reference(state, refs[t])
            action = runner.policy.base(history, reference)
            residual = torch.zeros_like(action)
            if t == 0:
                report["first_action_mae"] = float((action - batch.action[ids, 0]).abs().mean())
        p, r, valid, following, _, _, _, observation = physical_step(
            model, task, belief, state, memory, xi, refs[t], action, residual,
            live, runner.config.imagination_guard, observation,
        )
        rejected |= live & ~valid
        failed |= valid & (r.failure > .5)
        predicted += gamma**t * torch.where(valid, r.total, 0.)
        actual += gamma**t * torch.where(mask[:, t], measured[:, t], 0.)
        state = PhysicalState(*(select_lanes(valid, x, old) for x, old in zip(p.state, state)))
        memory = select_lanes(valid, r.next_memory, memory)
        live = following
        if t + 1 in (8, 16, 32):
            row, endpoint = sonic_comparison(
                mask[:, :t+1], ends[:, :t+1], terminated[:, :t+1], valid, rejected, failed, predicted, actual,
            )
            report[f"h{t+1}"] = row
            if endpoint.any():
                truth = unflatten_state(data["next_state"][ids, t])
                feet = task.analytic.foot_indices
                foot = r.bodies.position[:, feet] - task.bodies(truth, xi).position[:, feet]
                contact = batch.body_contact[ids, t].index_select(1, model.feet)[..., 0].bool()
                disagreement = (p.load_logits > 0) != contact
                row.update(foot_contact_disagreement=float(disagreement[endpoint].float().mean()),
                           root_error_m=float((state.position - truth.position)[endpoint].norm(dim=-1).mean()),
                           foot_error_m=float(foot[endpoint].norm(dim=-1).mean()),
                           base_velocity_mae_m_s=float((state.linear_velocity - truth.linear_velocity)[endpoint].abs().mean()))
        if t < 31 and not fixed:
            if view is None:
                frame, depth = predicted_observation(provider, task.grounded_terrain, state, r.bodies, action)
            else:
                frame = provider.proprio(state, action)
                view, depth = advance_camera(task.grounded_terrain, r.bodies, view, sensor, belief.visual)
            ok = torch.isfinite(frame).all(-1) & torch.isfinite(depth).all(-1)
            rejected |= live & ~ok
            live = live & ok
            frame = select_lanes(live, frame, 0.)
            history = provider.append_history(history, frame)
            belief = sensor.observe(select_lanes(live, p.hidden, 0.), frame, select_lanes(live, depth, 0.))
        elif fixed:
            belief = Belief(p.hidden, sensor.prior(p.hidden).mean)
    return report


def audit(runner, resolve=None, filename="v1_audit.json"):
    replay = runner.replay
    width = max(32, runner.config.forecast_steps)
    starts, envs = audit_indices(replay, width)
    data = replay.windows(starts, envs, width)
    data = {k: v.to(runner.device) for k, v in data.items()}
    if resolve is None:
        contexts = runner.adapter.reference_cache.contexts(
            runner.layout,
            data["reference_id"][:, 0],
            data["reference_origin"][:, 0],
            data["context"][:, 0],
            width - 1,
            runner.adapter.foot_ref_ids,
        )
    else:
        contexts = resolve(data, width - 1)
    batch = replay.dynamics_windows(starts, envs, width, runner.device)
    with frozen_parameters(runner.model, runner.policy):
        report = dict(reconstruction=reconstruction(runner, data, contexts, batch))
        if replay.config.rssm_dim:
            report["rssm"] = memory_recovery(runner)
            report["wm"] = prediction_audit(runner, starts, envs, batch)
        if replay.config.sonic_stride:
            report["sonic"] = rollout_audit(runner, batch, data, contexts, batch.sonic_only)
        if runner.model.dynamics is not None:
            terrain = runner.task.layout.context(contexts[0])["terrain"][:, 1:].argmax(-1)
            flat = terrain == runner.task.physics_rewards.terrain_names.index("flat")
            report["integration"] = integration_audit(runner.model, batch, flat)
            if runner.model.config.student_depth:
                from scripts.diagnostics.stumble_v11 import stumble_audit
                report["stumble"] = stumble_audit(runner.model, runner.task, batch,
                    data.get("contact_object_bits") if runner.model.config.action_value else None)
            groups = {"sonic": batch.sonic_only, "train_flat": ~batch.sonic_only & flat,
                      "train_obstacle": ~batch.sonic_only & ~flat}
            report["fixed"] = {key: rollout_audit(runner, batch, data, contexts, lanes, fixed=True)
                               for key, lanes in groups.items()}
        if runner.policy.feedback:
            report["gradients"] = dict(physical=gradients(runner, batch, contexts))
    runner.run_dir.mkdir(parents=True, exist_ok=True)
    (runner.run_dir / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def flatten(tree, prefix="audit"):
    for key, value in tree.items():
        if key == "pr":  # Keep full precision–recall curves in JSON only.
            continue
        name = f"{prefix}/{key}"
        if isinstance(value, dict):
            yield from flatten(value, name)
        elif value is not None:
            yield name, value

def training_audit(runner, *, paired=False):
    """Isolate diagnostic probes from the training RNG and optimizer state."""
    def snapshot():
        return (runner.replay.ptr, runner.replay.size, runner.action_clip.state_dict(),
                runner.value_rng.get_state().clone(), tuple(b.clone() for b in runner.critic.norm.buffers()),
                tuple(b.clone() for b in runner.target_critic.norm.buffers()) if runner.target_critic is not None else ())

    if runner.config.dual_response:
        before = snapshot()
    with torch.random.fork_rng(devices=[runner.device]):
        torch.cuda.manual_seed(42)
        report = audit(runner, filename=f"audit_{runner.iteration-1}.json")
    if paired:
        from scripts.diagnostics.eval_v1 import training_evaluation
        report["paired"] = training_evaluation(runner)
        (runner.run_dir / f"paired_{runner.iteration-1}.json").write_text(
            json.dumps(report["paired"], indent=2, allow_nan=False) + "\n"
        )
    if runner.config.dual_response:
        torch.testing.assert_close(snapshot(), before, rtol=0, atol=0)
    metrics = dict(flatten(report))
    for key, value in report.get("rssm", {}).get("middle", {}).get("k32", {}).items():
        if key.endswith("_recovery_mae"):
            metrics["rssm/" + key] = value
    return metrics


def compare_contact_replays(model, task, meta, paths):
    """Keep weights and mesh fixed. Never restore old weights into the evaluated model."""
    from scripts.diagnostics.stumble_v11 import stumble_audit
    from triview.rssm.replay import DepthReplay
    from triview.training.compact_replay import CompactReplayConfig

    report = {}
    for path in paths:
        other = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        source = other["metadata"]
        for key in ("lineage", "scene_fingerprint", "layout", "sonic_sha256"):
            if meta[key] != source[key]:
                raise ValueError(f"Incompatible contact replay {path} ({key})")
        for key in ("regions", "feet", "physics_dt", "substeps"):
            if meta["dynamics_config"][key] != source["dynamics_config"][key]:
                raise ValueError(f"Incompatible contact replay {path} ({key})")
        if meta["dynamics_config"].get("contact_layout") != source["dynamics_config"].get("contact_layout"):
            raise ValueError(f"Incompatible contact scope in {path}")
        raw = other["replay"]
        cfg = CompactReplayConfig(**dict(raw["config"], device="cpu"))
        replay = DepthReplay(cfg, schema_id=raw["schema_id"])
        replay.load_state_dict(raw)
        envs = torch.arange(cfg.num_envs)
        starts = torch.full_like(envs, (replay.size - 8) // 2)
        batch = replay.dynamics_windows(starts, envs, 8, "cpu")
        bits = replay.windows(starts, envs, 8, fields=("contact_object_bits",))["contact_object_bits"]
        with frozen_parameters(model):
            report[str(path)] = stumble_audit(model,task,batch,bits)
        del replay, other, raw, batch
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import random
    from types import SimpleNamespace
    import numpy as np
    import warp as wp

    from scripts.diagnostics.audit_replay import build, contexts
    from triview.rssm.replay import V1Replay
    from triview.training.compact_replay import CompactReplayConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--contact-replay", type=Path, nargs="+", help="Run only matched force audits")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/scene"))
    parser.add_argument("--sonic-root", type=Path, default=Path(".local/dependencies/GEAR_SONIC"))
    parser.add_argument("--sonic-base", type=Path, default=Path(".cache/sonic_release_g1.pt"))
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--small-terrain", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    meta, raw = saved["metadata"], saved["replay"]
    if meta["lineage"] != "triview_v1":
        parser.error("V1 checkpoint required")
    args.batch = meta["num_envs"]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    wp.init()
    task, model, policy = build(saved, args)
    if args.contact_replay:
        result = compare_contact_replays(model, task, meta, args.contact_replay)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        raise SystemExit(0)
    cfg = CompactReplayConfig(**(raw["config"] | {"device": "cpu"}))
    from triview.rssm.replay import DepthReplay
    replay = (DepthReplay if model.config.student_depth else V1Replay)(cfg, schema_id=raw["schema_id"])
    replay.load_state_dict(raw)
    runner = SimpleNamespace(
        model=model,
        policy=policy,
        task=task,
        layout=task.layout,
        metadata=meta,
        config=SimpleNamespace(
            forecast_steps=model.config.forecast_steps,
            imagination_guard=meta["config"].get("imagination_guard", False),
        ),
        device="cpu",
        adapter=SimpleNamespace(sensor_dim=cfg.physical_sensor_dim),
        run_dir=args.report.parent,
        replay=replay,
        wm_update_id=saved["runner_state"]["wm_update_id"] if cfg.rssm_dim else 0,
    )
    audit(runner, lambda data, length: contexts(saved, task, data, length), args.report.name)
