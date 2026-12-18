# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""SuperMimic BPTT/TD(lambda), with external compact Teacher task evaluation."""
from dataclasses import dataclass
import torch
from .state import PhysicalState, select_lanes, state_is_valid
from .trainer import frozen_parameters,ImaginedUpdateConfig
from .distributed import all_ranks_have, average_gradients, sample_weighted_loss

@dataclass
class CompactStart:
    state:PhysicalState
    geometry:torch.Tensor
    memory:torch.Tensor
    history:torch.Tensor
    physics:torch.Tensor
    foot_history:torch.Tensor | None = None
    initial_contact:torch.Tensor | None = None
    sensor_prefix:tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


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


def teacher_actor_costs(residuals, heights, joint_ids, valid, bootstrap):
    """PPO auxiliary means over Actor transitions up to and including a cut."""
    before_cut = torch.cat((torch.ones_like(valid[:1]), (~bootstrap[:-1]).cumprod(0).bool()))
    active = valid & before_cut
    count = active.sum()
    denom = count.clamp_min(1)
    squared = torch.where(active[..., None], residuals.float(), 0.).square()
    upper = squared.index_select(-1, joint_ids).mean(-1).sum() / denom
    if heights is None:
        return upper, upper.new_zeros(()), upper.new_zeros(()), count
    from rsl_rl.modules.perceptive_sonic_teacher.losses import compute_flat_mask
    flat = compute_flat_mask(heights.detach().reshape(active.numel(), -1),
                             variance_threshold=1.e-4, gate_mode="variance").reshape_as(active)
    # Flat samples contribute the squared norm. Non-flat rows still count in the mean.
    identity = (squared.sum(-1) * flat).sum() / denom
    return upper, identity, (active * flat).sum() / denom, count


# Conservative envelope for G1 / Teacher F at 20 ms, checked against both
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
        from rsl_rl.triview_rssm.mechanics import guard_transition, switch_risk
        from rsl_rl.triview_rssm.refinement import contact_uncertainty, value_gain, scale_gradient, preimpact_risk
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
            from rsl_rl.triview_rssm.refinement import state_confidence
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
        from rsl_rl.triview_rssm.policy import chunk_consistency_loss
        consistency = chunk_consistency_loss(torch.stack(chunks), valid, bootstrap)
        aux_count = (valid & torch.cat((torch.ones_like(valid[:1]), (~bootstrap[:-1]).cumprod(0).bool()))).sum()
    if residuals:
        upper, identity, flat_fraction, aux_count = teacher_actor_costs(
            torch.stack(residuals), torch.stack(heights) if heights else None,
            policy.upper_waist_ids, valid, bootstrap)
    return (objective, upper, identity, consistency, flat_fraction, aux_count, count,
            initial_features, next_features.detach(), R.detach(), D.detach(), valid, time_limits,
            live, bootstrap, torch.stack(reward_parts),
            torch.zeros_like(valid) if cut is None else cut,
            switch if switch_cuts else torch.zeros_like(valid),
            diagnostics, anchor_cost.detach())


def compact_actor_critic_update(model,task,policy,critic,provider,start,contexts,actor_optimizer,critic_optimizer,config=ImaginedUpdateConfig(),*,real_values=None,timings=None,actor_graph=None,kernels=None,upper_waist_coef=0.,flat_identity_coef=0.):
    # Opt-in synchronized profiling only; normal training introduces no extra
    # CUDA synchronization. Mirrors the reference repository's PROFILE splits.
    import time
    clock=[0.]
    def mark(name=None):
        if timings is None:return
        if start.geometry.is_cuda:torch.cuda.synchronize(start.geometry.device)
        now=time.perf_counter()
        if name is not None:timings[name]=now-clock[0]
        clock[0]=now
    mark()
    z = start.geometry
    model.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    chunk_coef = (model.config.chunk_consistency if getattr(model, 'recurrent', False)
                  and model.config.action_chunk else 0.)
    residuals = bool(upper_waist_coef or flat_identity_coef or chunk_coef)
    switch_cuts = getattr(model, "recurrent", False) and model.config.switch_guard
    first_delta = z.new_zeros((z.shape[0], 29), requires_grad=True)
    with frozen_parameters(model, critic):
        if actor_graph is not None:
            output = actor_graph(model, task, policy, critic, provider, start, contexts, config,
                                 kernels, upper_waist_coef, flat_identity_coef, first_delta)
        else:
            output = _actor_rollout(model, task, policy, critic, provider, start, contexts, config,
                                    kernels, upper_waist_coef, flat_identity_coef, first_delta)
        (objective, upper, identity, consistency, flat_fraction, aux_count, count,
         initial_features, next_features, R, D, valid, time_limits, live, bootstrap, parts, cut, switch, health, anchor_cost) = output
        auxiliary = upper_waist_coef * upper + flat_identity_coef * identity + chunk_coef * consistency
        loss = objective + auxiliary if residuals else objective
        if not all_ranks_have(torch.isfinite(loss.detach()), z.device):
            raise FloatingPointError('Nonfinite compact Actor objective on at least one rank')
        mark('actor_forward')
        actor_optimizer.zero_grad(set_to_none=True)
        actor_updated = not all_ranks_have(count == 0, z.device)
        if actor_updated:
            # Actor returns are per start. Auxiliary costs are per live step.
            distributed_loss = sample_weighted_loss(objective, count)
            if residuals:
                distributed_loss = distributed_loss + sample_weighted_loss(auxiliary, aux_count)
            distributed_loss.backward()
            mark('actor_backward')
            parameters = [p for p in policy.parameters() if p.requires_grad]
            average_gradients(parameters)
            norm = torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite compact Actor gradient')
            torch.nn.utils.clip_grad_value_(parameters, .1)
            first_gradient = first_delta.grad.detach().norm()
            actor_optimizer.step()
        else:
            norm = first_gradient = loss.detach().new_zeros(())
        mark('actor_optimizer')
    with torch.no_grad():
        X = torch.cat((initial_features[None], next_features.detach()), dim=0)
        # Normalize valid start states and usable next states, excluding failures
        # and completed clips. Time-limit next states are valid bootstraps.
        next_usable = valid & (D.detach() < .5)
        critic.norm.update(torch.cat((X[0][valid[0]], X[1:][next_usable]), dim=0))
        critic_cut = time_limits | switch if switch_cuts else time_limits
        values = critic(X)
        targets = valid_prefix_returns(R.detach(), D.detach(), values, valid, critic_cut, config.gamma, config.lam)
        td_error = torch.where(valid, targets - values[:-1], 0.)
        inputs, labels = X[:-1].flatten(0, 1), targets.flatten()
        critic_mask = valid.flatten()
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
            # Reuse the random permutation to avoid shifting the simulator RNG stream.
            real_parts = torch.tensor_split(order[order < len(ry)], pieces)
        for part, ids in enumerate(torch.tensor_split(order, pieces)):
            keep = critic_mask[ids]
            count = keep.sum()
            if all_ranks_have(count == 0, z.device):
                continue
            error = critic_regression(critic(inputs[ids]) - labels[ids], config.critic_huber_delta)
            value_loss = select_lanes(keep, error, 0.).sum() / count.clamp_min(1)
            critic_optimizer.zero_grad(set_to_none=True)
            combined = sample_weighted_loss(value_loss, count)
            if real_values is not None:
                idx = real_parts[part]
                mask = rm[idx]
                n = mask.sum()
                real_error = critic_regression(critic(rx[idx]) - ry[idx], config.critic_huber_delta)
                real_loss = torch.where(mask, real_error, 0.).sum()/n.clamp_min(1)
                combined = (combined + config.real_value_coef * sample_weighted_loss(real_loss, n)) / (1. + config.real_value_coef)
            combined.backward()
            average_gradients(critic.parameters())
            value_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), config.max_grad_norm)
            if not torch.isfinite(value_norm):
                raise FloatingPointError('Nonfinite compact Critic gradient')
            critic_optimizer.step()
            value_losses.append(value_loss.detach())
    mark('critic_updates')
    n_valid = valid.sum().clamp_min(1)
    result = {'actor_updated': actor_updated, 'actor_loss': loss.detach(), 'critic_loss': torch.stack(value_losses).mean() if value_losses else loss.detach().new_zeros(()),
              'actor_grad_norm': norm.detach(), 'first_action_grad_norm': first_gradient,
              'mean_survival': live.float().mean(), 'mean_imagined_reward': R.detach().sum() / n_valid,
              'critic_samples': valid.sum(), 'imagined_valid_fraction': valid.float().mean()}
    result.update(real_metrics)
    if residuals:
        result['actor_upper_waist_cost'] = upper_waist_coef * upper.detach()
        result['actor_flat_identity_cost'] = flat_identity_coef * identity.detach()
        result['actor_return'] = anchor_cost - objective.detach()
        if flat_identity_coef:
            result['actor_flat_fraction'] = flat_fraction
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
        result["actor_real_residual_cost"] = anchor_cost
        result["actor_chunk_cost"] = chunk_coef * consistency.detach()
        result["actor_chunk_mse"] = consistency.detach()
        result["actor_chunk_length"] = policy.actor.chunk_size
        if actor_updated:
            weight = policy.actor.output.weight.grad
            if weight is not None:
                result["actor_tail_grad_norm"] = weight[29:].norm()
            if policy.feedback:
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
