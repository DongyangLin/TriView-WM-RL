# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""SuperMimic BPTT/TD(lambda), with external compact task evaluation."""
from copy import copy
from dataclasses import dataclass, replace
import torch
from .state import PhysicalState, select_lanes, state_is_valid
from .trainer import frozen_parameters,ImaginedUpdateConfig
from .segmented import actor_sum, global_sum, segment_metrics
from .distributed import active, all_rank_flags, all_ranks_have, average_gradients, minibatch_weights, sample_weighted_loss

@dataclass
class CompactStart:
    state:PhysicalState
    geometry:torch.Tensor
    memory:torch.Tensor
    history:torch.Tensor
    physics:torch.Tensor
    foot_history:torch.Tensor | None = None
    initial_contact:torch.Tensor | None = None
    sensor_prefix:tuple[torch.Tensor, ...] | None = None
    residual_velocity: torch.Tensor | None = None


def touchdown_cut(contacts, initial_contact, unsupported):
    with torch.no_grad():
        previous = torch.cat((initial_contact[None], contacts[:-1]), dim=0)
        return (contacts * (1. - previous) * unsupported).amax(-1) > .3


def event_actor_return(rewards, failures, next_values, cut, gamma):
    value = next_values[-1]
    for t in range(len(rewards) - 1, -1, -1):
        value = rewards[t] + gamma * (1. - failures[t]) * torch.where(cut[t], next_values[t], value)
    return value


def valid_prefix_returns(rewards, terminals, values, valid, bootstrap, gamma, lam):
    """Keep rewards on terminal transitions and bootstrap at the last valid state."""
    following = values[-1]
    targets = []
    for t in range(len(rewards) - 1, -1, -1):
        continuation = torch.where(bootstrap[t], values[t + 1], (1. - lam) * values[t + 1] + lam * following)
        target = rewards[t] + gamma * (1. - terminals[t]) * continuation
        following = torch.where(valid[t], target, values[t])
        targets.append(following)
    return torch.stack(targets[::-1])


@torch.no_grad()
def critic_targets(rewards, terminals, raw, valid, cuts, config, v_max):
    """Freeze the pre-update values used for TD(lambda) and all critic epochs."""
    values = raw if v_max is None else raw.clamp_max(v_max)
    labels = valid_prefix_returns(rewards, terminals, values, valid, cuts, config.gamma, config.lam)
    if v_max is not None:
        labels = labels.clamp_max(v_max)
    return values, labels


@torch.no_grad()
def critic_bound_metrics(raw, valid, done, timeout, v_max):
    # Count only actual Actor handoffs, including a rejected suffix and time limits.
    last = ~torch.cat((valid[1:], torch.zeros_like(valid[:1])))
    handoff = valid & (done < .5) & (last | timeout)
    samples = raw[:-1][valid].float()
    stats = {
        "critic/v_max": raw.new_tensor(v_max),
        "critic/raw_samples": valid.sum(),
        "critic/above_max_fraction": ((raw[:-1] > v_max) & valid).sum() / valid.sum().clamp_min(1),
        "critic/bootstrap_samples": handoff.sum(),
        "critic/bootstrap_clamp_fraction": ((raw[1:] > v_max) & handoff).sum() / handoff.sum().clamp_min(1),
    }
    if samples.numel():
        q = torch.quantile(samples, samples.new_tensor([.50, .95, .99]))
        stats.update(zip(("critic/raw_p50", "critic/raw_p95", "critic/raw_p99"), q))
    return stats


def real_residual_energy(residual, valid):
    """Per valid start, sum over joints in native SONIC action units."""
    commands = torch.where(valid[:, None], residual.float(), 0.)
    return commands.square().sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def actor_prefix_stats(rewards, terminals, valid, bootstrap, gamma, actor_return):
    """Decompose the pre-update lambda=1 return, including the reward on the cut."""
    active = valid & ~bootstrap
    continuation = torch.where(active, gamma * (1. - terminals), 0.)
    discount = torch.cat((torch.ones_like(rewards[:1]), continuation[:-1].cumprod(0)))
    prefix = valid & torch.cat((torch.ones_like(valid[:1]), active[:-1].cumprod(0).bool()))
    n = valid[0].sum().clamp_min(1)
    selected = torch.where(prefix, rewards, 0.)
    wm = (discount * selected).sum() / n
    return dict(actor_wm_return=wm, actor_bootstrap_return=actor_return - wm,
                actor_prefix_reward=selected.sum() / prefix.sum().clamp_min(1),
                actor_effective_horizon=prefix.sum() / n)


def discounted_weights(valid, gamma):
    steps = torch.arange(len(valid), device=valid.device, dtype=torch.float32)
    return valid * (gamma ** steps)[:, None]


def discounted_residual_energy(residuals, valid, gamma):
    """Squared joint norm of each executed replan, averaged over discounted valid steps."""
    weights = discounted_weights(valid, gamma)
    commands = torch.where(valid[..., None], residuals.float(), 0.)
    return (weights * commands.square().sum(-1)).sum() / weights.sum().clamp_min(1)


def residual_costs(residuals, heights, joint_ids, valid, bootstrap, *, flat_only=True):
    """Average residual costs through the last valid imagined transition."""
    before_cut = torch.cat((torch.ones_like(valid[:1]), (~bootstrap[:-1]).cumprod(0).bool()))
    active = valid & before_cut
    count = active.sum()
    denom = count.clamp_min(1)
    squared = torch.where(active[..., None], residuals.float(), 0.).square()
    upper = squared.index_select(-1, joint_ids).mean(-1).sum() / denom
    if heights is None:
        return upper, upper.new_zeros(()), upper.new_zeros(()), count
    from triview.sonic.losses import compute_flat_mask
    flat = compute_flat_mask(heights.detach().reshape(active.numel(), -1)).reshape_as(active)
    flat_count = (active * flat).sum()
    identity = (squared.sum(-1) * flat).sum() / (flat_count.clamp_min(1) if flat_only else denom)
    return upper, identity, flat_count / denom, count


# Conservative envelope for G1 at 20 ms, checked against both
# ranks of the split-wrench run. These are rejection limits, not reward clips.
@torch.no_grad()
def imagination_health(state, bodies, total, parts, valid):
    joint = state.joint_velocity.abs().amax(-1)
    body = bodies.angular_velocity.norm(dim=-1).amax(-1)
    magnitude = total.abs()
    component = parts.abs().amax(-1)
    speed_ok = (joint <= 100.) & (body <= 100.)
    reward_ok = (magnitude <= 2.5) & (component <= 1.25)
    # Comparisons also reject NaNs. Preserve a finite sentinel only in logs.
    peaks = torch.stack((joint, body, magnitude, component), -1)
    peaks = select_lanes(valid, peaks, 0.).nan_to_num(nan=1.e10, posinf=1.e10)
    return valid & speed_ok & reward_ok, torch.cat((
        peaks, (valid & ~speed_ok)[:, None], (valid & ~reward_ok)[:, None]), -1)


def critic_regression(error, delta):
    """Match MSE within delta, bound the derivative by 2 * delta outside."""
    if not delta:
        return error.square()
    return 2. * torch.nn.functional.huber_loss(error, torch.zeros_like(error), reduction='none', delta=delta)


def _actor_rollout(model, task, policy, critic, provider, start, contexts, config,
                   kernels, upper_waist_coef, flat_identity_coef, first_delta):
    """Local differentiable objective. Optimizers and rank reductions stay outside."""
    if getattr(model, "v1", False):
        from .physical_rollout import actor_rollout
        return actor_rollout(model, task, policy, critic, provider, start, contexts, config, first_delta, flat_identity_coef)
    state=PhysicalState(*(v.detach() for v in start.state));z=start.geometry.detach();m=start.memory.detach();history=start.history.detach()
    foot_history = start.foot_history.detach() if start.foot_history is not None else None
    xi=start.physics.detach();normalized=task.physics.normalize(xi);contexts=contexts.detach();H=len(contexts)-1
    if H<1:raise ValueError('Imagined rollout needs H+1 external contexts')
    from .execution import imagined_step
    imag=kernels.imagined_step if kernels is not None else imagined_step
    dynamics=kernels.dynamics if kernels is not None else model
    reward_step=kernels.reward if kernels is not None else task.step
    critic_features=kernels.critic_features if kernels is not None else task.critic_features
    rewards, terminals, reward_parts = [], [], []
    imagined_contacts, unsupported, valid_steps, time_limits, bootstrap_inputs = [], [], [], [], []
    residuals, heights, chunks = [], [], []
    live = torch.ones_like(state.position[..., 0], dtype=torch.bool)
    recurrent = getattr(model, 'recurrent', False)
    switch_cuts, health = [], []
    if recurrent:
        from triview.rssm.mechanics import guard_transition, switch_risk
        from triview.rssm.refinement import contact_uncertainty, value_gain, scale_gradient, preimpact_risk
        from torch.utils._pytree import tree_map
        joint_term = task.analytic_names.index('joint_limit')
        shake_term = task.analytic_names.index('anti_shake_ang_vel')
        if start.sensor_prefix is None or foot_history is not None:
            raise ValueError("A sensor-only chronology is required for RSSM imagination")
    with torch.no_grad():
        if recurrent:
            sensor = model.sensor
            terrain = task.grounded_terrain
            h_physics = sensor.burn_in(*start.sensor_prefix)
            belief = sensor.observe(h_physics, history[:, -1], start.sensor_prefix[0][:, -1, 93:])
        safe_bodies = None
        if model.uses_contact_impulse:
            safe_bodies, initial_height, terrain_valid, contact_geometry = task.terrain_contact_observation(state, xi)
            live = terrain_valid & contact_geometry.valid
        initial_features = critic_features(state, z, contexts[0], m, xi, provider, bodies=safe_bodies)
        if model.uses_contact_impulse:
            z = initial_height
    friction = task.contact_friction(xi) if model.uses_contact_impulse else None
    for t in range(H):
        source_state, source_bodies = state, safe_bodies
        source_rotation = state.rotation
        if recurrent:
            # The actor receives the frozen SONIC reference and sensor belief only.
            decision = policy(history, provider.motion_reference(state, contexts[t]), sensor, belief)
            if model.config.action_chunk and model.config.chunk_consistency:
                chunks.append(decision.residual_chunk)
        else:
            decision = imag(model, policy, provider, state, z, m, history, contexts[t], normalized, foot_history)
        if t == 0:
            # Anchor only at a real replay observation. No predicted state or
            # contact Jacobian can reduce this term by changing the trajectory.
            first_residual = decision.residual if recurrent else None
            # A zero perturbation makes the first-action VJP observable in both execution modes.
            decision = decision._replace(action=decision.action + first_delta)
        live = live & (torch.isfinite(decision.action) & (decision.action.abs() <= 1.e4)).all(-1)
        action = select_lanes(live, decision.action, 0.)
        if recurrent:
            previous = task.layout.memory(m)["previous_action"]
            prediction = dynamics(h_physics, state, previous, action, xi, contact_geometry, task, actor=True)
            if model.config.switch_guard:
                risk = switch_risk(contact_geometry.contacts, model.solver.dt)
                switch_cuts.append(risk)
                prediction = prediction._replace(state=guard_transition(prediction.state, risk))
        elif model.uses_contact_impulse:
            previous = task.layout.memory(m)["previous_action"]
            prediction = dynamics(state, z, task.actuator_target(action, xi), normalized,
                                  task.actuator_target(previous, xi), contact_geometry, friction=friction)
        else:
            prediction = dynamics(state, z, action, normalized)
        finite = state_is_valid(prediction.state) & torch.isfinite(prediction.physical).all(-1)
        if model.uses_contact_impulse:
            finite = finite & torch.isfinite(prediction.load_logits).all(-1)
            finite = finite & torch.isfinite(prediction.normal_contact_force).flatten(-2).all(-1)
            if prediction.substep_contact is not None:
                finite = finite & torch.isfinite(prediction.substep_contact).flatten(-2).all(-1)
        candidate = PhysicalState(*(select_lanes(live & finite, x, old.detach())
                                    for x, old in zip(prediction.state, state, strict=True)))
        if model.uses_contact_impulse:
            candidate_bodies, next_height, terrain_valid, candidate_contact = task.terrain_contact_observation(candidate, xi)
            valid = live & finite & terrain_valid & candidate_contact.valid
        else:
            valid = live & finite
        # Invalid model destinations do not become reward or value targets.
        state = PhysicalState(*(select_lanes(valid, x, old.detach())
                                for x, old in zip(candidate, state, strict=True)))
        prediction = prediction._replace(state=state,
            physical=select_lanes(valid, prediction.physical, 0.),
            hidden=select_lanes(valid, prediction.hidden, 0.))
        if model.uses_contact_impulse:
            prediction = prediction._replace(
                load_logits=select_lanes(valid, prediction.load_logits, 0.),
                normal_contact_force=select_lanes(valid, prediction.normal_contact_force, 0.),
            )
            if prediction.substep_contact is not None:
                prediction = prediction._replace(substep_contact=select_lanes(valid, prediction.substep_contact, 0.))
            safe_bodies = type(safe_bodies)(*(select_lanes(valid, x, old.detach()) for x, old
                in zip(candidate_bodies, safe_bodies, strict=True)))
        action = select_lanes(valid, decision.action, 0.)
        residual = select_lanes(valid, decision.residual, 0.)
        if upper_waist_coef or flat_identity_coef:
            residuals.append(residual)
            if flat_identity_coef:
                heights.append(z.detach())
        result = reward_step(model, prediction, contexts[t], m, xi, action, residual,
                             bodies=safe_bodies if model.uses_contact_impulse else None,
                             source_rotation=source_rotation if model.uses_contact_impulse else None)
        if recurrent:
            accepted, trace = imagination_health(state, safe_bodies, result.total, result.analytic_components, valid)
            # Keep the raw penalty peaks before masking the rejected reward.
            raw = result.analytic_components.detach()
            penalties = torch.stack((raw[:, joint_term], raw[:, shake_term]), -1)
            penalties = select_lanes(valid, penalties.abs(), 0.).nan_to_num(nan=1.e10, posinf=1.e10)
            health.append(torch.cat((trace, penalties), -1))
            if config.imagination_guard:
                # Do not turn a rejected prediction into a synthetic failure.
                # valid_prefix_returns uses V(source) at the first invalid step.
                valid = accepted
                state = PhysicalState(*(select_lanes(valid, x, old.detach())
                                        for x, old in zip(state, source_state, strict=True)))
                safe_bodies = type(safe_bodies)(*(select_lanes(valid, x, old.detach())
                    for x, old in zip(safe_bodies, source_bodies, strict=True)))
                action = select_lanes(valid, action, 0.)
        history = provider.append_history(history, provider.proprio(state, action))
        if recurrent:
            # Emulate the next observation on *predicted* bodies, never use
            # future replay sensors. The camera raycast is a stop-gradient.
            h_physics = prediction.hidden
            h_sensor = sensor.advance(belief, action)
            depth = terrain.camera(safe_bodies.position[:, terrain.torso], safe_bodies.rotation[:, terrain.torso])
            belief = sensor.observe(h_sensor, history[:, -1], depth)
        if foot_history is not None:
            query = provider.foot_query(state, result.bodies)
            foot_history = provider.append_history(foot_history, query)
        if model.uses_contact_impulse:
            z = select_lanes(valid, next_height, z.detach())
            # Dead lanes retain the last safe geometry at the next model input.
            if recurrent:
                contact_geometry = tree_map(lambda x, old: select_lanes(valid, x, old.detach()),
                                            candidate_contact, contact_geometry)
            else:
                geometry_fields = (select_lanes(valid, x, old.detach()) for x, old in
                                   zip(candidate_contact[:8], contact_geometry[:8], strict=True))
                patches = (type(new)(*(select_lanes(valid, x, old.detach()) for x, old in zip(new, prior, strict=True)))
                           if new is not None else None for new, prior in
                           zip(candidate_contact[8:], contact_geometry[8:], strict=True))
                contact_geometry = type(contact_geometry)(*geometry_fields, *patches)
        else:
            z = select_lanes(valid, task.terrain_height(state, result.bodies), z.detach())
        m = select_lanes(valid, result.next_memory, m.detach())
        timeout = result.timeout
        clip_end = result.clip_end
        terminal = result.failure + (1. - result.failure) * clip_end.to(result.failure)
        valid_steps.append(valid)
        time_limits.append(timeout & ~clip_end)
        reward = result.total
        if recurrent and (config.adaptive_value or config.preimpact_coef):
            contacts = candidate_contact.contacts
            uncertainty = (contact_uncertainty(contacts, prediction.load_logits.detach().sigmoid())
                           if config.adaptive_value else torch.zeros_like(reward))
            risk_cost = preimpact_risk(contacts, model.solver.dt) if config.preimpact_coef else torch.zeros_like(reward)
            # Only supply a pre-impact derivative. Leave reward, termination,
            # critic targets and all logged task returns numerically unchanged.
            reward = reward - config.preimpact_coef * (risk_cost - risk_cost.detach())
            health[-1] = torch.cat((health[-1], uncertainty[:, None], risk_cost.detach()[:, None]), -1)
        rewards.append(select_lanes(valid, reward, 0.))
        terminals.append(select_lanes(valid, terminal, 0.))
        reward_parts.append(select_lanes(valid, result.analytic_components.detach(), 0.))
        if start.initial_contact is not None:
            imagined_contacts.append(prediction.load_logits.detach().sigmoid())
            unsupported.append(result.unsupported_sole.detach())
        features = critic_features(state, z, contexts[t + 1], m, xi, provider,
                                   bodies=safe_bodies if recurrent else result.bodies)
        if recurrent and config.imagination_guard:
            features = select_lanes(valid, features, 0.)
        bootstrap_inputs.append(features)
        live = valid & (terminal.detach() < .5) & ~timeout
    R, D = torch.stack(rewards), torch.stack(terminals)
    valid = torch.stack(valid_steps)
    time_limits = torch.stack(time_limits)
    cut = touchdown_cut(torch.stack(imagined_contacts), start.initial_contact, torch.stack(unsupported)) if imagined_contacts else None
    next_features = torch.stack(bootstrap_inputs)
    next_values = critic(next_features.flatten(0, 1)).reshape_as(R)
    bootstrap = time_limits if cut is None else time_limits | cut
    if switch_cuts:
        switch = torch.stack(switch_cuts)
        bootstrap = bootstrap | switch
        next_values = torch.where(switch, next_values.detach(), next_values)
    diagnostics = torch.stack(health) if health else R.new_empty(0)
    if recurrent and config.adaptive_value:
        gain = value_gain(diagnostics[..., 8], cut if cut is not None else torch.zeros_like(valid),
                          switch if switch_cuts else torch.zeros_like(valid))
        if config.value_state_rms:
            from triview.rssm.refinement import state_confidence
            gain = gain * state_confidence(critic.norm, next_features, config.value_state_rms)
        next_values = scale_gradient(next_values, gain)
        diagnostics = torch.cat((diagnostics, gain[..., None]), -1)
    values = torch.cat((critic(initial_features)[None], next_values), dim=0)
    J = valid_prefix_returns(R, D, values, valid, bootstrap, config.gamma, 1.)[0]
    count = valid[0].sum()
    objective = -select_lanes(valid[0], J, 0.).sum() / count.clamp_min(1)
    anchor_cost = objective.new_zeros(())
    if recurrent and config.real_residual_coef:
        anchor_cost = config.real_residual_coef * real_residual_energy(first_residual, valid[0])
        objective = objective + anchor_cost
    upper = identity = flat_fraction = objective.new_zeros(())
    consistency = objective.new_zeros(())
    aux_count = count
    if chunks:
        from triview.rssm.policy import chunk_consistency_loss
        consistency = chunk_consistency_loss(torch.stack(chunks), valid, bootstrap)
        aux_count = (valid & torch.cat((torch.ones_like(valid[:1]), (~bootstrap[:-1]).cumprod(0).bool()))).sum()
    if residuals:
        upper, identity, flat_fraction, aux_count = residual_costs(
            torch.stack(residuals), torch.stack(heights) if heights else None,
            policy.upper_waist_ids, valid, bootstrap, flat_only=False)
    return (objective, upper, identity, consistency, flat_fraction, aux_count, count,
            initial_features, next_features.detach(), R.detach(), D.detach(), valid, time_limits,
            live, bootstrap, torch.stack(reward_parts),
            torch.zeros_like(valid) if cut is None else cut,
            switch if switch_cuts else torch.zeros_like(valid),
            diagnostics, anchor_cost.detach())


def weighted_rollout_loss(objective, energy, auxiliary, identity, starts, steps, flat_fraction, valid, gamma):
    """Combine rank-local means with their own denominators in one collective."""
    flat_count = (flat_fraction * steps).round()
    if energy is None:
        counts = torch.stack((starts, steps, flat_count))
        return sample_weighted_loss(torch.stack((objective, auxiliary, identity)), counts).sum()
    mass = discounted_weights(valid, gamma).sum()
    counts = torch.stack((starts, mass, steps, flat_count))
    terms = torch.stack((objective - energy, energy, auxiliary, identity))
    return sample_weighted_loss(terms, counts).sum()


def actor_batch(graph, model, task, policy, critic, provider, start, contexts, config,
                kernels, upper_coef, flat_coef, first_delta):
    """Replay equal V9 sub-batches on backward to bound H=32 activation memory.

    Checkpoint restores each sub-batch's RNG state. The copied summaries stay valid
    across replays of the same CUDA graph. Optimizers still see one global batch.
    """
    run = graph or _actor_rollout
    size = len(first_delta)
    from .segmented import actor_chunk_size
    full = getattr(getattr(model, "config", None), "action_value", False)
    chunk = actor_chunk_size(size, full)
    if full and chunk >= 128 and start.sensor_prefix is not None and len(start.sensor_prefix) > 5:
        # One common capacity for all replays sharing this graph. Never drop an
        # image if reset timing or a short replay skews the two phases.
        phase = start.sensor_prefix[5].reshape(-1, chunk).sum(1)
        capacity = (chunk * 5 + 7) // 8
        provider = copy(provider)
        provider.camera_capacity = capacity if (torch.maximum(phase, chunk - phase) <= capacity).all() else None
    if getattr(model, "dynamics", None) is None or size == chunk:
        return run(model, task, policy, critic, provider, start, contexts, config,
                   kernels, upper_coef, flat_coef, first_delta)

    from torch.utils.checkpoint import checkpoint

    second = getattr(graph, "second", None) if full and size == 2 * chunk else None

    def evaluate(delta, index):
        if getattr(config, "action_clip", None) is not None and torch.is_grad_enabled():
            delta.register_hook(lambda grad: config.action_clip.save_chunk(index))
        local = replace(start, state=PhysicalState(*(x[index] for x in start.state)),
                        geometry=start.geometry[index], memory=start.memory[index], history=start.history[index],
                        physics=start.physics[index], sensor_prefix=tuple(x[index] for x in start.sensor_prefix),
                        residual_velocity=start.residual_velocity[index])
        inputs = copy(provider)
        inputs.physics = local.physics
        # Capture requires grad mode even on checkpoint's first, detached pass.
        with torch.enable_grad():
            forward = second if second is not None and index.start else run
            result = forward(model, task, policy, critic, inputs, local, contexts[:, index], config,
                         kernels, upper_coef, flat_coef, delta)
        return tuple(x.clone() for x in result)

    rows = []
    for offset in range(0, size, chunk):
        index = slice(offset, offset + chunk)
        delta = first_delta[index]
        if offset + chunk == size and full:
            # The last forward owns the graph buffers. This zero-valued dependency
            # forces its backward (including save_chunk) before any checkpoint replay.
            delta = delta + rows[-1][0] * 0.
            row = evaluate(delta, index)
        elif second is not None:
            # The second graph has a private pool. The first graph's saved
            # activations survive until backward without a checkpoint replay.
            row = evaluate(delta, index)
        else:
            row = checkpoint(evaluate, delta, index, use_reentrant=True)
        rows.append((*row[:3], *(x.detach() for x in row[3:])))
    fields = tuple(zip(*rows))
    starts, steps = torch.stack(fields[6]), torch.stack(fields[5])
    flat = (torch.stack(fields[4]) * steps).round()

    def mean(field, counts):
        return (torch.stack(fields[field]) * counts).sum() / counts.sum().clamp_min(1)

    # V9 has neither chunk consistency nor a standalone energy term.
    segments = (torch.stack([v[::config.segment_steps].sum() for v in fields[11]])
                if getattr(config, "segment_steps", 0) else starts)
    return (mean(0, segments), mean(1, steps), mean(2, flat), rows[0][3],
            flat.sum() / steps.sum().clamp_min(1), steps.sum(), starts.sum(),
            *(torch.cat(fields[i], dim=0 if i in (7, 13) else 1) for i in range(7, 19)), rows[0][-1])


def compact_actor_critic_update(
    model, task, policy, critic, provider, start, contexts, actor_optimizer, critic_optimizer,
    config=ImaginedUpdateConfig(), *, nominal_batch=None, real_values=None, target_critic=None,
    real_rng=None, audit_segments=False, timings=None, actor_graph=None, kernels=None,
    upper_waist_coef=0., flat_identity_coef=0.,
):
    def mark(name=None):
        if timings is not None:
            timings.mark(name)
    mark()
    z = start.geometry
    model.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    chunk_coef = (model.config.chunk_consistency if getattr(model, 'recurrent', False)
                  and model.config.action_chunk else 0.)
    residuals = bool(upper_waist_coef or flat_identity_coef or chunk_coef)
    switch_cuts = getattr(model, "recurrent", False) and model.config.switch_guard
    first_delta = z.new_zeros((z.shape[0], 29), requires_grad=True)
    value_model = critic if target_critic is None else target_critic
    v_max = getattr(critic, "v_max", None)
    if v_max is not None and (target_critic is not None or real_values is not None
                              or config.real_value_coef or config.critic_huber_delta):
        raise ValueError("Bounded critic requires online, imagination-only MSE")
    adaptive_norm = getattr(model.config, "action_value", False) if hasattr(model, "config") else False
    clip_metrics = {}
    with frozen_parameters(model, value_model):
        if audit_segments and config.segment_steps:
            from .segmented import check_segments
            clip_metrics.update(check_segments(model, task, policy, value_model, provider, start, contexts, config,
                                        upper_waist_coef, flat_identity_coef))
            mark('segment_audit')
        output = actor_batch(actor_graph, model, task, policy, value_model, provider, start, contexts,
                             config, kernels, upper_waist_coef, flat_identity_coef, first_delta)
        (objective, upper, identity, consistency, flat_fraction, aux_count, count,
         initial_features, next_features, R, D, valid, time_limits, live, bootstrap, parts, cut, switch, health, anchor_cost) = output
        auxiliary = upper_waist_coef * upper + chunk_coef * consistency
        flat_cost = flat_identity_coef * identity
        loss = objective + auxiliary + flat_cost if residuals else objective
        rollout_costs = getattr(policy, "rollout_regularization", False)
        nominal_metrics = {}
        if nominal_batch is not None:
            from .v1_loss import nominal_loss
            nominal, samples, nominal_metrics = nominal_loss(policy.actor, model.sensor, nominal_batch, task.layout)
            nominal_metrics["nominal/mse"] = nominal.detach()
            loss = loss + model.config.nominal_coef * nominal
        finite, empty = all_rank_flags(torch.isfinite(loss.detach()), count == 0)
        if not finite:
            raise FloatingPointError('Nonfinite compact Actor objective on at least one rank')
        mark('actor_forward')
        actor_optimizer.zero_grad(set_to_none=True)
        actor_updated = not empty
        if actor_updated:
            if config.segment_steps or config.action_clip is not None:
                distributed_loss, ns = actor_sum(objective, auxiliary, flat_cost, valid, aux_count,
                                                 flat_fraction, config.segment_steps)
            elif rollout_costs:
                distributed_loss = weighted_rollout_loss(
                    objective, anchor_cost if config.real_residual_coef else None, auxiliary, flat_cost,
                    count, aux_count, flat_fraction, valid, config.gamma
                )
            else:
                distributed_loss = sample_weighted_loss(objective, count)
                if residuals:
                    distributed_loss = distributed_loss + sample_weighted_loss(auxiliary + flat_cost, aux_count)
            if nominal_batch is not None:
                distributed_loss = distributed_loss + model.config.nominal_coef * sample_weighted_loss(nominal, samples)
            distributed_loss.backward()
            mark('actor_backward')
            parameters = [p for p in policy.parameters() if p.requires_grad]
            average_gradients(parameters)
            if config.segment_steps or config.action_clip is not None:
                world = torch.distributed.get_world_size() if active() else 1
                torch._foreach_mul_([p.grad for p in parameters if p.grad is not None], world / ns.clamp_min(1))
                first_delta.grad.div_(ns.clamp_min(1))
                if config.action_clip is not None:
                    mark('actor_reduce')
                    clip_metrics.update(config.action_clip.finish(valid, verify=audit_segments))
                    mark('action_quantiles')
            if getattr(model, "v1", False):
                output_grad = policy.actor.output.weight.grad
                first_head_norm = output_grad[:29].norm() if output_grad is not None else loss.new_zeros(())
            if adaptive_norm:
                clip_metrics["actor_param_grad_peak"] = torch.stack(
                    [p.grad.abs().amax() for p in parameters if p.grad is not None]).amax()
            norm = torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite compact Actor gradient')
            torch.nn.utils.clip_grad_value_(parameters, .1)
            first_gradient = first_delta.grad.detach().norm()
            actor_optimizer.step()
            if config.action_clip is not None:
                config.action_clip.advance(float(clip_metrics["action_grad/before_p99"]))
                clip_metrics["action_grad/updates"] = config.action_clip.updates
                if config.action_clip.fixed:
                    clip_metrics["action_grad/frozen"] = config.action_clip.frozen
        else:
            norm = first_gradient = loss.detach().new_zeros(())
        mark('actor_optimizer')
    with torch.no_grad():
        X = torch.cat((initial_features[None], next_features.detach()), dim=0)
        # Normalize valid start states and usable next states, excluding failures
        # and completed clips. Time-limit next states are valid bootstraps.
        next_usable = valid & (D.detach() < .5)
        imagined = torch.cat((X[0][valid[0]], X[1:][next_usable]), dim=0)
        if not adaptive_norm:
            critic.norm.update(imagined)
        critic_cut = time_limits | switch if switch_cuts else time_limits
        raw = value_model(X)
        values, targets = critic_targets(R, D, raw, valid, critic_cut, config, v_max)
        td_error = torch.where(valid, targets - raw[:-1], 0.)
        if v_max is not None:
            clip_metrics.update(critic_bound_metrics(raw, valid, D, critic_cut, v_max))
        inputs, labels = X[:-1].flatten(0, 1), targets.flatten()
        critic_mask = valid.flatten()
        if adaptive_norm:
            from .critic import feature_drift, migrate_statistics

            probe = X[0][:128]
            old_value = critic(probe)
            rows = imagined
            if real_values is not None:
                real = real_values[0][real_values[2]]
                rows = torch.cat((imagined, real))
            clip_metrics.update(migrate_statistics(critic, target_critic, rows))
            moved = critic(probe)
            clip_metrics["norm/migration_mae"] = (moved - old_value).abs().mean()
            old_weight = critic.net[0].weight.clone()
            if audit_segments:
                if real_values is not None:
                    clip_metrics.update(feature_drift(critic.norm, real, "real"))
                clip_metrics.update(feature_drift(critic.norm, imagined, "imagined"))
        if v_max is not None:
            # Normalization is fixed for all epochs after migration.
            inputs = critic.norm(inputs)
    value_losses = []
    real_metrics = {}
    pieces = min(config.critic_minibatches, len(labels))
    if real_values is not None:
        rx, ry, rm = real_values
        real_count = rm.sum()
        with torch.no_grad():
            diff = torch.where(rm, critic(rx) - ry, 0.)
            real_metrics.update(critic_real_samples=real_count, critic_real_mae=diff.abs().sum()/real_count.clamp_min(1),
                                critic_real_bias=diff.sum()/real_count.clamp_min(1))
    mark('critic_features_and_targets')
    for _ in range(config.critic_epochs):
        order=torch.randperm(len(labels),device=z.device)
        if real_values is not None:
            if real_rng is not None:
                real_order = torch.randperm(len(ry), device=z.device, generator=real_rng)
            else:
                real_order = order[order < len(ry)]
            real_parts = torch.tensor_split(real_order, pieces)
        partitions = torch.tensor_split(order, pieces)
        if v_max is not None:
            # Targets and masks stay fixed for an epoch. Reduce all minibatch
            # counts once, keeping the exact permutation and Adam step order.
            counts = torch.stack([critic_mask[ids].sum() for ids in partitions])
            skip, weights = minibatch_weights(counts)
        for part, ids in enumerate(partitions):
            keep = critic_mask[ids]
            if v_max is not None:
                if skip[part]:
                    continue
                count = counts[part]
            else:
                count = keep.sum()
                empty = count == 0
                if real_values is not None and target_critic is not None:
                    n_real = global_sum(rm[real_parts[part]].sum())
                    empty = empty & (n_real == 0)
                if all_ranks_have(empty, z.device):
                    continue
            prediction = critic.from_normalized(inputs[ids]) if v_max is not None else critic(inputs[ids])
            error = critic_regression(prediction - labels[ids], config.critic_huber_delta)
            value_loss = select_lanes(keep, error, 0.).sum() / count.clamp_min(1)
            critic_optimizer.zero_grad(set_to_none=True)
            combined = value_loss * weights[part] if v_max is not None else sample_weighted_loss(value_loss, count)
            if real_values is not None:
                idx = real_parts[part]
                mask = rm[idx]
                n = mask.sum()
                real_error = critic_regression(critic(rx[idx]) - ry[idx], config.critic_huber_delta)
                real_loss = torch.where(mask, real_error, 0.).sum()/n.clamp_min(1)
                alpha = config.real_value_coef
                if target_critic is not None:
                    alpha = alpha * (n_real > 0).float()
                combined = (combined + alpha * sample_weighted_loss(real_loss, n)) / (1. + alpha)
            combined.backward()
            average_gradients(critic.parameters())
            value_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), config.max_grad_norm)
            if not torch.isfinite(value_norm):
                raise FloatingPointError('Nonfinite compact Critic gradient')
            critic_optimizer.step()
            value_losses.append(value_loss.detach())
    if target_critic is not None and value_losses:
        from .calibration import update_target
        update_target(critic, target_critic)
    if adaptive_norm:
        with torch.no_grad():
            clip_metrics["norm/optimizer_mae"] = (critic(probe) - moved).abs().mean()
            clip_metrics["norm/weight_update"] = (critic.net[0].weight - old_weight).norm()
    mark('critic_updates')
    n_valid = valid.sum().clamp_min(1)
    result = {'actor_updated': actor_updated, 'actor_loss': loss.detach(), 'critic_loss': torch.stack(value_losses).mean() if value_losses else loss.detach().new_zeros(()),
              'actor_grad_norm': norm.detach(), 'first_action_grad_norm': first_gradient,
              'mean_survival': live.float().mean(), 'mean_imagined_reward': R.detach().sum() / n_valid,
              'critic_samples': valid.sum(), 'imagined_valid_fraction': valid.float().mean()}
    if v_max is not None:
        result["critic/updates"] = len(value_losses)
    anchor_cost = anchor_cost.detach()
    result.update(clip_metrics)
    result.update(real_metrics)
    result.update(nominal_metrics)
    if residuals:
        result['actor_upper_waist_cost'] = upper_waist_coef * upper.detach()
        result['actor_flat_identity_cost'] = flat_identity_coef * identity.detach()
        result['actor_return'] = anchor_cost - objective.detach()
        if flat_identity_coef:
            result['actor_flat_fraction'] = flat_fraction
    if getattr(model, "v1", False):
        reg = torch.where(valid, health[..., 11], 0.).sum() / n_valid
        if not policy.actor.absolute:
            result["actor_trajectory_cost"] = reg
        result["actor_return"] = anchor_cost + reg - objective.detach()
    if getattr(model, "recurrent", False):
        if config.adaptive_value or config.preimpact_coef:
            prefix = valid & torch.cat((torch.ones_like(valid[:1]), (~bootstrap[:-1]).cumprod(0).bool()))
            if config.preimpact_coef:
                cost = torch.where(prefix, health[..., 9], 0.)
                result["actor_preimpact_mean"] = cost.sum()/prefix.sum().clamp_min(1)
                result["actor_preimpact_active"] = (cost > .01).sum()
            if config.adaptive_value:
                last = ~torch.cat((valid[1:], torch.zeros_like(valid[:1])))
                handoff = prefix & (bootstrap | last) & (D.detach() < .5) & ~switch
                result["actor_value_gain"] = torch.where(handoff, health[..., 10], 0.).sum()/handoff.sum().clamp_min(1)
                result["actor_value_handoffs"] = handoff.sum()
        peaks = health[..., :4].amax(1)
        alarms = health[..., 4:6].bool().any(-1)
        result["guard/flagged"] = alarms.sum()
        result["guard/rejected"] = alarms.sum() if config.imagination_guard else 0
        result["guard/speed"] = health[..., 4].sum()
        result["guard/reward"] = health[..., 5].sum()
        result["guard/joint_rad_s"] = peaks[:, 0].amax()
        result["guard/body_rad_s"] = peaks[:, 1].amax()
        result["guard/max_abs_reward"] = peaks[:, 2].amax()
        result["critic_td_mse_before"] = td_error.square().sum() / n_valid
        result["critic_td_peak_before"] = td_error.abs().amax()
        if config.critic_huber_delta:
            result["critic_huber_fraction"] = (td_error.abs() > config.critic_huber_delta).sum() / n_valid
        # A single transfer for the time series. Store in JSONL only.
        penalties = health[..., 6:8].amax(1)
        result["guard/joint_limit_peak"] = penalties[:, 0].amax()
        result["guard/anti_shake_peak"] = penalties[:, 1].amax()
        result["imagination_trace"] = torch.cat((peaks, health[..., 4:6].sum(1),
            td_error.abs().amax(1, keepdim=True), penalties), -1)
        if config.control_cost_coef:
            result["imagined/control_cost"] = health[..., 13].sum() / n_valid
            result["imagined/physical_reward"] = (R.sum() + health[..., 13].sum()) / n_valid
        elif rollout_costs:
            result["actor_rollout_residual_cost"] = anchor_cost
        else:
            result["actor_real_residual_cost"] = anchor_cost
        if getattr(model, "v1", False) and policy.actor.chunk_size == 1:
            full_return = result["actor_return"]
            if config.segment_steps:
                result.update(segment_metrics(R, D, values, valid, time_limits, config.gamma))
                full = valid_prefix_returns(R, D, values, valid, time_limits, config.gamma, 1.)[0]
                full_return = torch.where(valid[0], full, 0.).sum() / valid[0].sum().clamp_min(1)
                result["actor_full_return"] = full_return
            if adaptive_norm:
                n = valid[0].sum().clamp_min(1)
                refused = valid[:-1] & ~valid[1:] & (D[:-1] < .5) & ~time_limits[:-1]
                result["actor_rejected_tail_fraction"] = refused.sum() / n
                for h in (8, 16, 32):
                    part = valid_prefix_returns(R[:h], D[:h], values[:h+1], valid[:h], time_limits[:h], config.gamma, 1.)[0]
                    total = torch.where(valid[0], part, 0.).sum() / n
                    stats = actor_prefix_stats(R[:h], D[:h], valid[:h], bootstrap[:h], config.gamma, total)
                    result.update({f"prefix/h{h}/{k}": v for k, v in stats.items()})
            result.update(actor_prefix_stats(R, D, valid, bootstrap, config.gamma, full_return))
            for t in (0, 8, 16, 31):
                if t < len(valid):
                    level = torch.where(valid[t], health[t, :, 12], 0.)
                    result[f"imagined/residual_abs_t{t}"] = level.sum() / valid[t].sum().clamp_min(1)
            if v_max is not None and len(valid) == 32:
                # Compare the same surviving starts at both ends.
                survivors = valid[-1]
                first = torch.where(survivors, health[0, :, 12], 0.).sum()
                end = torch.where(survivors, health[-1, :, 12], 0.).sum()
                result["imagined/residual_t31_over_t0"] = end / first.clamp_min(1.e-8)
                result["imagined/residual_paired_starts"] = survivors.sum()
        else:
            result["actor_chunk_cost"] = chunk_coef * consistency.detach()
            result["actor_chunk_mse"] = consistency.detach()
            if getattr(model, "v1", False):
                result[f"chunk/{policy.consistency_target}_mse"] = consistency.detach()
            result["actor_chunk_length"] = policy.actor.chunk_size
        if actor_updated:
            weight = policy.actor.output.weight.grad
            if weight is not None and len(weight) > 29:
                result["actor_tail_grad_norm"] = weight[29:].norm()
            if getattr(model, "v1", False):
                result["actor_first_grad_norm"] = first_head_norm
            if getattr(model, "v1", False) and not policy.actor.absolute:
                for i, key in enumerate(("fallback", "clip_fraction", "gradient_norm"), 8):
                    result["correction/" + key] = torch.where(valid, health[..., i], 0.).sum() / n_valid
            elif policy.feedback:
                result["film_grad_norm"] = torch.stack([p.grad.norm() for p in policy.actor.film.parameters()
                                                        if p.grad is not None]).norm()
    if start.initial_contact is not None:
        result['touchdown_cut_fraction'] = (cut & valid).sum() / n_valid
    if switch_cuts:
        result['switch_cut_fraction'] = (switch & valid).sum()/n_valid
        result.update(actor_prefix_stats(R, D, valid, bootstrap, config.gamma, anchor_cost - objective.detach()))
    for index, name in enumerate(task.analytic_names):
        result['imagined_reward/' + name] = parts[..., index].sum() / n_valid
    return result
