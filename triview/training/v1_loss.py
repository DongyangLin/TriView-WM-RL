"""V1 supervised views and closed-loop observation feedback under recorded controls."""

import torch
from torch.nn import functional as F

from triview.rssm.command import shifted_command
from triview.rssm.model import Belief, shared_kl
from triview.rssm.reconstruction import DT, proprio_truth, reconstruct, rotate, rotation_step
from .compact_provider import CompactInputProvider
from .device_constants import indices_like
from .physical_rollout import advance_camera, predicted_observation
from .reward_groups import grouped_rewards
from .state import PhysicalState, select_lanes, state_is_valid, velocity_increment


def at(state, t):
    return PhysicalState(*(x[:, t] for x in state))


def robust(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none").mean(-1)


def contact_losses(contact, labels, units):
    """B × time × views × bodies × 15, averaged over views and bodies."""
    error = (contact - labels) / units
    bce = F.binary_cross_entropy_with_logits
    return {
        "contact": bce(contact[..., 0], labels[..., 0], reduction="none").mean((-1, -2)),
        "force": robust(error[..., 1:4]).mean((-1, -2)),
        "moment": robust(error[..., 4:7]).mean((-1, -2)),
        "normal_peak": robust(error[..., 7:11]).mean((-1, -2)),
        "events": bce(contact[..., 11:], labels[..., 11:], reduction="none").mean((-1, -2, -3)),
    }


def state_error(prediction, truth):
    """Bryson-scaled squared error per channel. Base velocities are diagnostic only."""
    def squared(x, y):
        return (x.float() - y.float()).square().sum(-1)

    return (squared(prediction.position, truth.position) / .01**2
            + squared(prediction.rotation.flatten(-2), truth.rotation.flatten(-2)) / (2 * .02**2)
            + squared(prediction.joint_position, truth.joint_position) / .1**2
            + squared(prediction.joint_velocity, truth.joint_velocity) / 3.14**2) / 70


def dynamics_sequence(model, task, batch, mask, *, parallel, details=None, isolate_contact=False):
    """Advance velocity causally. Auxiliary heads never feed the next WM input."""
    state, xi = at(batch.state, 0), batch.physics[:, 0]
    previous = task.layout.memory(batch.memory[:, 0])["previous_action"]
    options = {} if details is None else {"details": details}
    if isolate_contact:
        options["isolate_contact"] = True
    live = mask[:, 0]
    states, contacts, ankles, increments, valid = [], [], [], [], []
    starts, hidden = [], []
    for t, action in enumerate(batch.action.unbind(1)):
        if parallel:
            trunk, delta, ok = model.predict_increment(state, previous, action, xi, task)
            following, ok = model.integrate(state, delta, ok)
            starts.append(state)
            hidden.append(trunk)
        else:
            following, delta, contact, ankle, ok = model.dynamics_step(state, previous, action, xi, task, **options)
            contacts.append(contact)
            ankles.append(ankle)
        live = live & mask[:, t] & ok
        valid.append(live)
        state = PhysicalState(*(select_lanes(live, x, old.detach()) for x, old in zip(following, state)))
        states.append(state)
        increments.append(delta)
        previous = action

    valid = torch.stack(valid, 1)
    predicted = PhysicalState(*(torch.stack(field, 1) for field in zip(*states)))
    increments = torch.stack(increments, 1)
    if parallel:
        shape = valid.shape
        before = PhysicalState(*(torch.stack(field, 1).flatten(0, 1) for field in zip(*starts)))
        after = PhysicalState(*(x.flatten(0, 1) for x in predicted))
        contact, ankle, ok = model.decode_dynamics(
            task, before, after, xi[:, None].expand(*shape, -1).flatten(0, 1),
            torch.stack(hidden, 1).flatten(0, 1), increments.flatten(0, 1), valid.flatten(), **options,
        )
        # A failure in a deferred head invalidates that transition AND every successor.
        valid = ok.view(shape).cumprod(1).bool()
        contacts, ankles = contact.unflatten(0, shape), ankle.unflatten(0, shape)
    else:
        contacts, ankles = torch.stack(contacts, 1), torch.stack(ankles, 1)
    return predicted, increments, contacts, ankles, valid


def dynamics_loss(model, task, batch, mask, *, audit=False):
    details = [] if getattr(model.config, "contact_layout", None) else None
    predicted, increments, contacts, ankles, valid = dynamics_sequence(
        model, task, batch, mask, parallel=model.config.action_value, details=details,
        isolate_contact=getattr(model.config, "isolate_contact", False),
    )
    count = valid.sum()

    def mean(value):
        return torch.where(valid, value, 0.).sum() / count.clamp_min(1)

    truth = batch.next_state
    state_loss = mean(state_error(predicted, truth))
    contact = contact_losses(contacts.unsqueeze(2), batch.body_contact.unsqueeze(2),
                             model.dynamics.contact.units)
    contact_loss = mean(sum(contact.values()))
    ankle = batch.auxiliary_target[..., 16 + task.undesired_contact_count : -10]
    ankle_loss = mean(robust((ankles - ankle) / 100.))
    with torch.no_grad():
        delta = velocity_increment(batch.state, truth, batch.state.rotation)
        diagnostics = {
            "dynamics/state": state_loss.detach(), "dynamics/contact": contact_loss.detach(),
            "dynamics/ankle": ankle_loss.detach(), "dynamics/valid": count,
            "dynamics/dropped": (mask & ~valid).sum(),
            "dynamics/linvel_mae": mean((predicted.linear_velocity - truth.linear_velocity).abs().mean(-1)),
            "dynamics/angvel_mae": mean((predicted.angular_velocity - truth.angular_velocity).abs().mean(-1)),
            "dynamics/increment_mae": mean((increments - delta).abs().mean(-1)),
        }
    main = state_loss + contact_loss + ankle_loss
    if model.config.stumble_coef is None:
        return main, diagnostics

    from .compact_loss import stumble_supervision
    from .reference_context import seed_fields

    ratio, minimum = task.physics_rewards.stumble_thresholds(seed_fields(task.layout, batch.context)["terrain"])
    normal = contacts.index_select(2, model.feet)[..., 7:10]
    measured = batch.body_contact.detach().index_select(2, model.feet)[..., 7:10]
    hinge = mean(stumble_supervision(normal, measured, ratio, minimum, boundary_only=details is not None))
    positive = measured[..., :2].norm(dim=-1) > (ratio * measured[..., 2].abs()).clamp_min(minimum)
    diagnostics.update({
        "dynamics/stumble_loss": hinge.detach(),
        "dynamics/stumble_positive": (positive & valid[..., None]).sum(),
        "dynamics/stumble_negative": (~positive & valid[..., None]).sum(),
    })
    weighted = model.config.stumble_coef * hinge
    impulse_loss = 0.
    if details is not None:
        from .group_loss import supervised_impulse
        impulse_loss, group_metrics = supervised_impulse(details[0], batch.last_group_impulse, valid)
        diagnostics.update(group_metrics)
    if audit:
        from .segmented import gradient_ratio
        if details is not None:
            diagnostics["dynamics/impulse_grad_ratio"] = gradient_ratio(impulse_loss, main, model.dynamics.parameters())
        diagnostics["dynamics/stumble_grad_ratio"] = gradient_ratio(weighted, main, model.dynamics.parameters())
    return main + weighted + impulse_loss, diagnostics


def decoder_losses(model, task, batch, hidden, truth):
    """Average over views, keeping each transition for global valid-step weighting."""
    prop = model.sensor.proprio(hidden)
    depth = model.depth(hidden)
    if batch.depth_valid is None:
        depth = 0.1 + 2.4 * depth
    error = depth - batch.next_depth.unsqueeze(2)
    depth_loss = (robust(error / 2.5) if batch.depth_valid is None else
                  torch.where(batch.depth_valid[..., None], robust(error), 0.))
    contact = model.contact(hidden)
    labels = batch.body_contact.unsqueeze(2).expand_as(contact)
    ankle = batch.auxiliary_target[..., 16 + task.undesired_contact_count : -10]
    losses = contact_losses(contact, labels, model.contact.units)
    losses.update(
        proprio=robust((prop - truth.unsqueeze(2)) / model.sensor.units).mean(-1),
        depth=depth_loss.mean(-1),
        ankle=robust(model.ankle(hidden) - ankle.unsqueeze(2) / 100.0).mean(-1),
    )
    return losses, prop, depth, contact, labels


def reconstruction_losses(state, following, prop, target):
    dq = following.joint_position - state.joint_position
    kinematics = robust(prop[..., -3:] + following.rotation[:, 2]) + robust(
        (dq - 0.5 * DT * (following.joint_velocity + state.joint_velocity)) / 0.05
    )
    drift = robust((following.position - target.position) / 0.1) + robust(
        (following.rotation - target.rotation).flatten(1) / 0.1
    )
    return kinematics, drift


def _camera_pose(task, state, xi):
    # The optical and drift measurements use link poses, never velocities or COM.
    return task.body_pose(state) if hasattr(task, "body_pose") else task.bodies(state, xi)


def recursive_rollout(model, task, initial, xi, actions, mask, first_h, prefix=None):
    """Only the start, recorded actions and static scene can influence future beliefs."""
    sensor = model.sensor
    provider = CompactInputProvider(task.layout, task.physics, xi, getattr(task, "observation_noise", None))
    defaults = task.physics.defaults(xi)
    from triview.rssm.vision import start_vision
    view = start_vision(prefix) if prefix is not None else None
    if view is not None:
        depth = sensor.encode(view.stack())
        if not view.history.requires_grad:
            from triview.rssm.vision import RolloutCamera
            view = RolloutCamera(view)
    state, h = initial, first_h
    hidden, states, valid_steps = [], [], []
    alive = torch.ones_like(mask[:, 0])
    invalid = mask.new_zeros((), dtype=torch.long)
    bad_depth = torch.zeros_like(invalid)
    for t in range(actions.shape[1]):
        active = alive & mask[:, t]
        finite_h = active & torch.isfinite(h).all(-1)
        h = select_lanes(finite_h, h, 0.)
        prop = sensor.proprio(h)
        finite_prop = finite_h & torch.isfinite(prop).all(-1)
        following = reconstruct(state, select_lanes(finite_prop, prop, 0.), defaults)
        valid = finite_prop & state_is_valid(following)
        invalid = invalid + (active & ~valid).sum()
        state = PhysicalState(*(select_lanes(valid, x, old.detach()) for x, old in zip(following, state)))
        hidden.append(select_lanes(valid, h, 0.))
        states.append(state)
        valid_steps.append(valid)
        if t + 1 == actions.shape[1]:
            break
        use = valid & mask[:, t + 1]
        with torch.no_grad():
            bodies = _camera_pose(task, state, xi)
        action = select_lanes(use, actions[:, t], 0.)
        if view is None:
            frame, depth = predicted_observation(provider, task.grounded_terrain, state, bodies, action)
        else:
            frame = provider.proprio(state, action)
            view, depth = advance_camera(task.grounded_terrain, bodies, view, sensor, depth)
        camera_ok = torch.isfinite(depth).all(-1)
        bad_depth = bad_depth + (use & ~camera_ok).sum()
        # The observation feeds the next transition. Never resume from a fallback state.
        frame_ok = torch.isfinite(frame).all(-1)
        invalid = invalid + (use & ~frame_ok).sum()
        alive = use & camera_ok & frame_ok
        belief = sensor.observe(select_lanes(alive, h, 0.), select_lanes(alive, frame, 0.),
                                select_lanes(alive, depth, 0.))
        h = sensor.advance(belief, select_lanes(alive, actions[:, t + 1], 0.))
    return torch.stack(hidden, 1), states, torch.stack(valid_steps, 1), invalid, bad_depth


@torch.no_grad()
def drift_metrics(task, batch, mask, rec_mask, prior, recursive, prior_contact, rec_contact):
    """Paired endpoint errors during training and longer-range checkpoints during audits."""
    result = {}
    xi = batch.physics[:, 0]
    terrain = task.grounded_terrain
    feet = indices_like(xi, task.analytic.foot_indices)
    for k in (2, 5, 8, 16, 32):
        if k > len(recursive):
            continue
        t = k - 1
        result[f"prior/samples_{k}"] = mask[:, t].sum()
        result[f"recursive/samples_{k}"] = rec_mask[:, t].sum()
        if len(recursive) < 16 and k != len(recursive):
            continue
        truth = at(batch.next_state, t)
        foot = _camera_pose(task, truth, xi).position.index_select(1, feet)
        for name, state, contact, valid in (
            ("prior", prior[t], prior_contact, mask[:, t]),
            ("recursive", recursive[t], rec_contact, rec_mask[:, t]),
        ):
            bodies = _camera_pose(task, state, xi)
            if batch.depth_valid is None:
                depth = terrain.camera(bodies.position[:, terrain.torso], bodies.rotation[:, terrain.torso])
                query = valid
            else:
                from triview.rssm.vision import normalize
                query = valid & batch.depth_valid[:, t]
                depth = normalize(terrain.student.capture(bodies.position, bodies.rotation, query)).flatten(1)
            query = query & torch.isfinite(depth).all(-1)
            depth_error = (depth - batch.next_depth[:, t]).abs().mean(-1)
            result[f"{name}/projected_depth_samples_{k}"] = query.sum()
            result[f"{name}/projected_depth_mae_{k}"] = (
                torch.where(query, depth_error, 0.).sum() / query.sum().clamp_min(1)
            )
            hit = contact[:, t, :, 0] > 0.
            errors = {
                "root_position_error": (state.position - truth.position).norm(dim=-1),
                "foot_position_error": (bodies.position.index_select(1, feet) - foot).norm(dim=-1).mean(-1),
                "contact_error": (hit != (batch.body_contact[:, t, :, 0] > .5)).float().mean(-1),
            }
            count = result[f"{name}/samples_{k}"].clamp_min(1)
            for key, error in errors.items():
                result[f"{name}/{key}_{k}"] = torch.where(valid, error, 0.).sum() / count
    return result


def recursive_loss(model, task, batch, mask, first_h, truth, prior_states, prior_contact):
    initial = at(batch.state, 0)
    hidden, states, rec_mask, invalid, bad_depth = recursive_rollout(
        model, task, initial, batch.physics[:, 0], batch.action, mask, first_h, batch.prefix
    )
    losses, prop, depth, contact, _ = decoder_losses(model, task, batch, hidden.unsqueeze(2), truth)
    previous = initial
    kin, root = [], []
    for t, state in enumerate(states):
        motion, drift = reconstruction_losses(previous, state, prop[:, t, 0], at(batch.next_state, t))
        kin.append(motion)
        root.append(drift)
        previous = state
    per_step = sum(losses.values()) + .05 * torch.stack(kin, 1) + .1 * torch.stack(root, 1)
    # The first transition is shared. All WM branches use the same DDP denominator.
    loss = torch.where(rec_mask[:, 1:], per_step[:, 1:], 0.).sum() / mask.sum().clamp_min(1)
    with torch.no_grad():
        result = drift_metrics(task, batch, mask, rec_mask, prior_states, states, prior_contact, contact[:, :, 0])
        result["recursive/nonfinite_or_invalid"] = invalid
        result["recursive/invalid_depth"] = bad_depth
        result["recursive/valid_transitions"] = rec_mask[:, 1:].sum()
        result["recursive/dropped_transitions"] = (mask[:, 1:] & ~rec_mask[:, 1:]).sum()
        groups = {}
        if batch.sonic_only is not None:
            for name, group in (("sonic", batch.sonic_only), ("train", ~batch.sonic_only)):
                valid = rec_mask[:, 1:] & group[:, None]
                result[f"{name}/recursive_samples"] = valid.sum()
                groups[name] = valid
        for key, error in (("proprio", prop[:, :, 0, 3:] - truth[..., 3:]),
                           ("linvel", prop[:, :, 0, :3] - truth[..., :3]),
                           ("depth", depth[:, :, 0] - batch.next_depth)):
            use = rec_mask & batch.depth_valid if key == "depth" and batch.depth_valid is not None else rec_mask
            error = torch.where(use, error.abs().mean(-1), 0.)
            for name, valid in groups.items():
                total = torch.where(valid, error[:, 1:], 0.).sum()
                result[f"{name}/recursive_{key}_mae"] = total / (valid & use[:, 1:]).sum().clamp_min(1)
            mae = error.sum(0) / use.sum(0).clamp_min(1)
            for k in (1, 2, 3, 4, 5, 8, 16, 32):
                if k <= len(states):
                    result[f"recursive/{key}_mae_{k}"] = mae[k - 1]
                    if key == "depth" and batch.depth_valid is not None:
                        result[f"recursive/depth_samples_{k}"] = use[:, k - 1].sum()
    return loss, result


def sequence_loss(model, task, batch, mask):
    sensor, cfg = model.sensor, model.config
    count = mask.sum()
    denom = count.clamp_min(1)
    defaults = task.physics.defaults(batch.physics)
    truth = proprio_truth(batch.next_state, defaults)
    if not cfg.action_value:
        groups = grouped_rewards(batch.reward_components, batch.reward_names)
    memory = task.layout.memory(batch.memory)
    normalized = task.physics.normalize(batch.physics)
    state = at(batch.state, 0)
    initial = state.rotation
    h = sensor.burn_in(*batch.prefix)
    observations = batch.sensor
    if batch.depth_stack is not None:
        observations = torch.cat((observations, sensor.encode(batch.depth_stack)), -1)
    steps = batch.action.shape[1]
    prior_states = []
    hidden, rewards, kl, drift, kinematics = [], [], [], [], []
    for t in range(steps):
        action = batch.action[:, t]
        posterior = sensor.posterior(h, observations[:, t])
        privileged = model.privileged(
            h,
            at(batch.state, t),
            memory["previous_action"][:, t],
            normalized[:, t],
            batch.alignment_contact[:, t],
        )
        kl.append(shared_kl(privileged, posterior, sensor.prior(h), view_kl=cfg.view_kl))
        observed = Belief(h, posterior.mean)
        if t == 0:
            prior = observed
        h = sensor.advance(observed, action)
        privileged_h = sensor.advance(Belief(observed.memory, privileged.mean), action)
        future = h if t == 0 else sensor.advance(prior, action)
        hidden.append(torch.stack((h, privileged_h, future), 1))
        after = Belief(future, sensor.prior(future).mean)
        if not cfg.action_value:
            reference = shifted_command(
                batch.task_command[:, 0], initial.transpose(-1, -2) @ state.rotation, t, cfg.frame_skip
            )

            # Stop supervised reward errors at the WM boundary.
            def predict(before, following, command):
                return sensor.reward(
                    Belief(*(v.detach() for v in before)),
                    action,
                    Belief(*(v.detach() for v in following)),
                    command.detach(),
                )

            rewards.append(
                torch.stack(
                    (
                        predict(observed, Belief(h, sensor.prior(h).mean), batch.task_command[:, t]),
                        predict(prior, after, reference),
                    ),
                    1,
                )
            )
        prior = after
        prop = sensor.proprio(future)
        following = reconstruct(state, prop, defaults[:, t])
        kin, root = reconstruction_losses(state, following, prop, at(batch.next_state, t))
        kinematics.append(kin)
        drift.append(root)
        if cfg.wm_recursive_coef:
            prior_states.append(following)
        state = following

    hidden = torch.stack(hidden, 1)
    losses, prop, depth, contact, labels = decoder_losses(model, task, batch, hidden, truth)
    if not cfg.action_value:
        reward_error = torch.stack(rewards, 1) - groups[:, :, None, :3]
        losses["reward"] = robust(reward_error / 0.1).mean(-1)
    losses.update({
        "kl": 0.1 * torch.stack(kl, 1),

        "kinematics": 0.05 * torch.stack(kinematics, 1),
        "reconstruction": 0.1 * torch.stack(drift, 1),
    })
    terms = {name: torch.where(mask, value, 0.0).sum() / denom for name, value in losses.items()}
    loss = sum(terms.values())
    result = {key: value.detach() for key, value in terms.items()}
    if cfg.wm_recursive_coef and steps > 1:
        rec, diagnostics = recursive_loss(model, task, batch, mask, hidden[:, 0, 0], truth, prior_states,
                                          contact[:, :, -1])
        loss = loss + cfg.wm_recursive_coef * rec
        result.update(diagnostics, recursive_loss=rec.detach())
    with torch.no_grad():
        positive = mask[..., None] & (labels[:, :, -1, :, 0] > 0.5)
        n = positive.sum((0, 1))
        detected = mask[..., None] & (contact[:, :, -1, :, 0] > 0)
        tp = (positive & detected).sum((0, 1))
        recall = tp / n.clamp_min(1)
        precision = tp / detected.sum((0, 1)).clamp_min(1)
        err = contact[:, :, -1, :, 1:7] - labels[:, :, -1, :, 1:7]
        mae = select_lanes(positive, err.abs(), 0.0).sum((0, 1)) / n.clamp_min(1)[:, None]
        coverage = n / denom
        force, moment = mae[:, :3].mean(-1), mae[:, 3:].mean(-1)
        for i, name in enumerate(cfg.regions):
            result[f"body/{name}/coverage"] = coverage[i]
            result[f"body/{name}/recall"] = recall[i]
            result[f"body/{name}/precision"] = precision[i]
            result[f"body/{name}/force_mae_N"] = force[i]
            result[f"body/{name}/moment_mae_Nm"] = moment[i]
        errors = (
            ("proprio", prop[:, :, -1, 3:] - truth[..., 3:]),
            ("depth", depth[:, :, -1] - batch.next_depth),
            ("linvel", prop[:, :, -1, :3] - truth[..., :3]),
        )
        if not cfg.action_value:
            errors += (("reward", reward_error[:, :, -1]),)
        for key, value in errors:
            use = mask & batch.depth_valid if key == "depth" and batch.depth_valid is not None else mask
            mae = torch.where(use, value.abs().mean(-1), 0.0).sum(0) / use.sum(0).clamp_min(1)
            result.update({f"prior/{key}_mae_{i+1}": v for i, v in enumerate(mae.unbind())})
            if key == "depth" and batch.depth_valid is not None:
                result.update({f"prior/depth_samples_{i+1}": v for i, v in enumerate(use.sum(0).unbind())})
        if batch.sonic_only is not None:
            result["sonic_fraction"] = batch.sonic_only.float().mean()
            if not cfg.action_value:
                reward_mae = reward_error[:, :, -1].abs().mean(-1)
                for name, group in (("sonic", batch.sonic_only), ("train", ~batch.sonic_only)):
                    valid = mask & group[:, None]
                    result[f"{name}/prior_reward_mae"] = torch.where(valid, reward_mae, 0.).sum() / valid.sum().clamp_min(1)
        if not cfg.action_value:
            for i, name in enumerate(("tracking", "interaction", "stability")):
                error = reward_error[:, :, -1, i].abs()
                result[f"prior/reward_{name}_mae"] = torch.where(mask, error, 0.).sum() / denom
    if model.dynamics is not None:
        dynamics, diagnostics = dynamics_loss(model, task, batch, mask)
        result.update(diagnostics, sensor_loss=loss.detach(), dynamics_loss=dynamics.detach())
        loss = loss + dynamics
    return dict(result, loss=loss, log_loss=loss.detach(), valid_transitions=count, batch_sequences=count)


def nominal_loss(actor, sensor, batch, layout):
    """Supervise forecasts only from the first real state and its real sensor prefix."""
    n = actor.chunk_size
    with torch.no_grad():
        h = sensor.burn_in(*batch.prefix)
        frame = batch.sensor[:, 0]
        belief = sensor.observe(h, frame[:, :93], frame[:, 93:])
    base = batch.base_action[:, 0]
    previous = ()
    if actor.residual_history:
        previous = (layout.memory(batch.memory[:, 0])["previous_residual"], batch.residual_velocity[:, 0])
    forecast, _ = actor(
        sensor,
        belief,
        frame[:, :93],
        batch.task_command[:, 0],
        base,
        *previous,
    )
    target = batch.base_action[:, 1:n]
    valid = batch.mask()[:, 1:n]
    error = select_lanes(valid, forecast[:, 1:] - target, 0.0)
    hold = select_lanes(valid, base[:, None] - target, 0.0)
    metrics = {}
    for name, diff in (("forecast", error), ("hold", hold)):
        mae = diff.detach().abs().mean(-1).sum(0) / valid.sum(0).clamp_min(1)
        metrics.update({f"nominal/{name}_mae_{i+1}": v for i, v in enumerate(mae.unbind())})
    count = valid.sum()
    for k in range(1, n):
        baseline = metrics[f"nominal/hold_mae_{k}"]
        estimate = metrics[f"nominal/forecast_mae_{k}"]
        metrics[f"nominal/improvement_{k}"] = (baseline - estimate) / baseline.clamp_min(1.e-8)
    return error.square().mean(-1).sum() / count.clamp_min(1), count, metrics


def response_prediction(model, task, pairs, details=None):
    """One geometry query per start. Only the two WM predictions are differentiable."""
    from torch.utils._pytree import tree_map
    from .state import unflatten_state

    with torch.no_grad():
        valid = pairs["valid"].clone()
        fields = ("state", "previous_action", "xi", "plus", "minus", "target")
        for name in fields:
            valid &= (torch.isfinite(pairs[name]) & (pairs[name].abs() <= 1.e4)).all(-1)
        state, previous, xi, plus, minus, target = (
            select_lanes(valid, pairs[name].detach().float(), 0.) for name in fields
        )
        start = unflatten_state(state)
        observation = task.terrain_contact_observation(start, xi)

        def repeat(x):
            return torch.cat((x, x)) if torch.is_tensor(x) else x

        both = tree_map(repeat, (start, previous, xi, observation))

    start, previous, xi, observation = both
    actions = torch.cat((plus, minus))
    if hasattr(model, "response_increment"):
        options = {} if details is None else {"details": details}
        increment, accepted = model.response_increment(start, previous, actions, xi, task, observation, **options)
    else:
        step = model.dynamics_step(start, previous, actions, xi, task, observation=observation)
        increment, accepted = step.increment, step.valid
    ok_plus, ok_minus = (accepted & torch.isfinite(increment).all(-1)).chunk(2)
    keep = valid & ok_plus & ok_minus
    a, b = select_lanes(torch.cat((keep, keep)), increment.float(), 0.).chunk(2)
    return a - b, select_lanes(keep, target, 0.), keep


def response_loss(model, task, pairs, scales):
    """Unnormalised local numerator. DDP uses the global valid pair count."""
    prediction, target, keep = response_prediction(model, task, pairs)
    return response_errors(prediction[:, None], target, keep, pairs, scales)


def sensor_velocities(sensor, memory, frame, depth, actions):
    """Decode [sign, batch, view, 35] in the start base frame, with no privileged inputs."""
    posterior = sensor.observe(memory, frame, depth)
    latent = torch.stack((posterior.latent, sensor.prior(memory).mean), 1)
    shape = (*actions.shape[:2], 2)
    def expand(x):
        return x.expand(*shape, -1).flatten(0, 2)

    belief = Belief(expand(memory[:, None]), expand(latent))
    hidden = sensor.advance(belief, expand(actions[:, :, None]))
    linear, gyro, _, rates, _ = sensor.proprio(hidden).view(*shape, 67).split((3, 3, 29, 29, 3), -1)
    # The decoder reports endpoint-frame velocities. The two endpoints rotate
    # differently. Joint-rate defaults cancel in the signed difference.
    rotation = rotation_step(frame[:, None, :3], gyro)
    return torch.cat((rotate(rotation, linear), rotate(rotation, gyro), rates), -1)


def sensor_response_prediction(sensor, pairs):
    """One shared observation for both controls. Never condition on either successor."""
    fields = ("sensor_h", "sensor_frame", "sensor_depth", "plus", "minus", "target")
    with torch.no_grad():
        valid = pairs["valid"].clone()
        for name in fields:
            x = pairs[name].flatten(1)
            valid &= (torch.isfinite(x) & (x.abs() <= 1.e4)).all(-1)
        h, frame, depth, plus, minus, target = (
            select_lanes(valid, pairs[name].detach().float(), 0.) for name in fields
        )
    a, b = sensor_velocities(sensor, h, frame, depth, torch.stack((plus, minus)))
    keep = valid & torch.isfinite(a - b).all((1, 2))
    return select_lanes(keep, a - b, 0.), select_lanes(keep, target, 0.), keep


def response_errors(prediction, target, keep, pairs, scales):
    """Average equally over the three velocity groups and over views, once per pair."""
    errors = (prediction - target[:, None]).split((3, 3, 29), -1)
    views = torch.stack([robust(error / scale) for error, scale in zip(errors, scales.detach().float())], -1)
    groups = views.mean(1)
    count = keep.sum()
    numerator = torch.where(keep, groups.mean(-1), 0.).sum()
    metrics = {"valid": count, "rejected": (pairs["valid"] & ~keep).sum()}
    if views.size(1) == 2:
        for key, loss in zip(("posterior", "prior"), views.detach().mean(-1).unbind(1)):
            metrics[key + "_loss"] = torch.where(keep, loss, 0.).sum() / count.clamp_min(1)
    for key in ("saturated", "switched"):
        if key in pairs:
            mask = keep & pairs[key]
            size = mask.sum()
            metrics[key + "_count"] = size
            metrics[key + "_loss"] = torch.where(mask, groups.detach().mean(-1), 0.).sum() / size.clamp_min(1)
    for key, error in zip(("linear", "angular", "joint"), errors):
        metrics[key + "_mae"] = error.detach().abs().mean((1, 2)).sum() / count.clamp_min(1)
    return numerator, count, metrics
