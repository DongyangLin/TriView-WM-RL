"""V1 physical objective shared by collection and imagination. No learned reward call."""

import torch

from triview.rssm.model import Belief
from triview.rssm.policy import chunk_consistency_loss
from triview.rssm.reconstruction import DT
from .compact_trainer import (
    discounted_residual_energy, imagination_health, real_residual_energy, residual_costs, valid_prefix_returns,
)
from .segmented import boundary, segment_returns
from .state import PhysicalState, select_lanes, state_is_valid


def physical_step(model, task, belief, state, memory, xi, context, action, residual, live, guard, observation=None, *, diagnostics=True):
    action_ok = (torch.isfinite(action) & (action.abs() <= 1.0e4)).all(-1)
    action = select_lanes(live & action_ok, action, 0.0)
    explicit = getattr(model, "dynamics", None) is not None
    if explicit:
        previous = task.layout.memory(memory)["previous_action"]
        details = [] if getattr(model, "support_rows", None) is not None else None
        options = {} if details is None else {"details": details}
        step = model.dynamics_step(state, previous, action, xi, task, observation=observation, **options)
        h = model.sensor.advance(belief, action)
        prediction = model.prediction(step.state, h, step.contact, step.ankle)
        live = live & step.valid
        if details is not None:
            support = details[0].support.index_select(1, model.support_rows)
            prediction = prediction._replace(support_norm=select_lanes(live, support, 0.).norm(dim=-1))
    else:
        prediction = model(belief, state, action, xi, task)
    valid = live & action_ok & state_is_valid(prediction.state)
    for field in (
        prediction.physical,
        prediction.normal_contact_force,
        prediction.substep_contact,
        prediction.hidden,
        prediction.load_logits,
    ):
        valid = valid & torch.isfinite(field).flatten(1).all(-1)
    candidate = PhysicalState(
        *(select_lanes(valid, x, old.detach()) for x, old in zip(prediction.state, state))
    )
    if explicit:
        # Cache the next scan, FK and mesh witnesses for the following decision.
        observation = task.terrain_contact_observation(candidate, xi)
        bodies, height, terrain_valid, frame = observation
        terrain_valid = terrain_valid & frame.valid
    else:
        bodies = task.bodies(candidate, xi)
        height, terrain_valid = task.terrain_observation(candidate, xi, bodies)
    valid = valid & terrain_valid
    prediction = prediction._replace(
        state=candidate,
        physical=select_lanes(valid, prediction.physical, 0.0),
        normal_contact_force=select_lanes(valid, prediction.normal_contact_force, 0.0),
        substep_contact=select_lanes(valid, prediction.substep_contact, 0.0),
    )
    result = task.step(
        model,
        prediction,
        context,
        memory,
        xi,
        action,
        select_lanes(valid, residual, 0.0),
        bodies=bodies,
        source_rotation=state.rotation,
        **({"imagined": True} if getattr(getattr(model, "config", None), "stumble_coef", None) is not None else {}),
    )
    valid = valid & torch.isfinite(result.total) & torch.isfinite(result.next_memory).all(-1)
    trace = None
    if diagnostics or guard:
        accepted, trace = imagination_health(candidate, bodies, result.total, result.analytic_components, valid)
        if guard:
            valid = accepted
    terminal = result.failure + (1.0 - result.failure) * result.clip_end.to(result.failure)
    active = valid & ~result.timeout & (terminal.detach() < 0.5)
    return prediction, result, valid, active, terminal, height, trace, observation


def physical_return(
    model, task, belief, state, memory, xi, contexts, actions, residuals, cfg, guard, *, trace=None
):
    """Discard all simulated state. No bootstrap or residual double charging."""
    belief = Belief(*(x.detach() for x in belief))
    state = PhysicalState(*(x.detach() for x in state))
    memory = memory.detach()
    total = actions.new_zeros(len(actions))
    live = torch.ones_like(total, dtype=torch.bool)
    rejected = torch.zeros_like(live)
    for k in range(cfg.steps):
        previous_live = live
        p, r, valid, live, _, _, _, _ = physical_step(
            model, task, belief, state, memory, xi, contexts[k], actions[:, k], residuals[:, k], live, guard
        )
        rejected = rejected | (previous_live & ~valid)
        if trace is not None:
            trace(p, r, valid, live)
        total = total + cfg.gamma**k * torch.where(valid, r.total, 0.0)
        state, memory = p.state, select_lanes(valid, r.next_memory, memory.detach())
        h = select_lanes(valid, p.hidden, 0.0)
        belief = Belief(h, model.sensor.prior(h).mean)
    # An invalid model transition has no score. Trigger the per-lane fallback.
    return torch.where(rejected, torch.full_like(total, float("nan")), total)


def physical_decision(
    model, policy, task, history, reference, belief, state, memory, velocity, xi, contexts, guard,
    score_fn=physical_return,
):
    cfg = policy.actor.config
    anchor = task.layout.memory(memory)["previous_residual"]

    if not policy.feedback:
        return policy(history, reference, model.sensor, belief, anchor, velocity)

    def score(actions, residuals):
        return score_fn(
            model, task, belief, state, memory, xi, contexts, actions, residuals, cfg, guard
        )

    return policy(history, reference, model.sensor, belief, anchor, velocity, score)


def initial_belief(sensor, prefix):
    from triview.rssm.vision import start_vision
    view = start_vision(prefix)
    frame = prefix[0][:, -1]
    depth = view.stack() if view is not None else frame[:, 93:]
    return sensor.observe(sensor.burn_in(*prefix), frame[:, :93], depth)


def advance_camera(terrain, bodies, view, sensor, previous, camera_rows=None, *, rows=None):
    from triview.rssm.vision import Vision, RolloutCamera, normalize, push
    fresh = view.phase.bool()
    if camera_rows is None:
        image = normalize(terrain.student.capture(bodies.position, bodies.rotation, fresh))
    else:
        # A small directional probe must draw the same noise as its full Newton batch.
        ids, count = camera_rows
        raw = terrain.student.raw(bodies.position, bodies.rotation, fresh)
        full = raw.new_zeros(count, *raw.shape[1:])
        full[ids] = raw
        image = normalize(terrain.student.noise(full)[ids])
    if isinstance(view, RolloutCamera):
        stack = view.push(image, rows)
    else:
        # Also support callers that differentiate through the image history.
        from triview.rssm.vision import visible
        frames = push(view.history, image, fresh, torch.zeros_like(fresh))
        view = Vision(frames, 1 - view.phase, view.delay)
        stack = view.stack() if rows is None else visible(frames[rows], view.delay[rows])
    features = sensor.encode(stack)
    if rows is not None:
        # Unique indices include padding from the opposite phase. Preserve the
        # previous tensor (and its gradient) for every stale camera.
        features = previous.index_copy(0, rows, features)
    return view, torch.where(fresh[:, None], features, previous)


def predicted_observation(provider, terrain, state, bodies, action):
    """Use the same proprioception and pose-based depth for both closed loops."""
    frame = provider.proprio(state, action)
    with torch.no_grad():
        depth = terrain.camera(bodies.position[:, terrain.torso], bodies.rotation[:, terrain.torso])
    return frame, depth


def prefix_return(reward, terminal, valid, tail, gamma):
    """Carry the endpoint through padding. Keep the terminal surrogate gradient."""
    for t in reversed(range(len(reward))):
        target = reward[t] + gamma * (1. - terminal[t]) * tail
        tail = torch.where(valid[t], target, tail)
    return tail


def actor_rollout(model, task, policy, critic, provider, start, contexts, config, first_delta, flat_coef,
                  score_fn=physical_return, residual_scale=1., intervention=None, camera_seed=None, audit=None, start_belief=None, paired=False, safety=False):
    if safety and not paired:
        raise ValueError("Safety targets are for isolated paired supervision only")
    sensor, terrain = model.sensor, task.grounded_terrain
    cfg = policy.actor.config
    state, m, xi, history = start.state, start.memory, start.physics, start.history
    z, velocity = start.geometry, start.residual_velocity
    with torch.no_grad():
        from triview.rssm.vision import start_vision
        view = start_vision(start.sensor_prefix)
        if view is not None and not view.history.requires_grad:
            from triview.rssm.vision import RolloutCamera
            view = RolloutCamera(view)
        belief = initial_belief(sensor, start.sensor_prefix) if start_belief is None else start_belief
    bounded = getattr(critic, "v_max", None) is not None
    # Validity is a prefix. The final carried state is the only lambda=1 handoff,
    # including after a rejected suffix. Audits may explicitly request every value.
    tail_only = paired or (bounded and audit is None and not config.segment_steps)
    if not paired:
        initial = task.critic_features(state, z, contexts[0], m, xi, provider, detach_history=bounded)
    live = torch.ones_like(xi[:, 0], dtype=torch.bool)
    features, rewards, terminals, parts, masks, times, health = [], [], [], [], [], [], []
    chunks, heights, penalties = [], [], []
    single = cfg.steps == 1
    forecasts = [] if not single and policy.consistency_target == "action" else None
    duration = cfg.steps * DT
    horizon = len(contexts) - cfg.steps
    observation = None
    capacity = getattr(provider, "camera_capacity", None)
    if capacity is not None:
        order = view.phase.argsort()
        phase_rows = (order[-capacity:], order[:capacity])
    for t in range(horizon):
        reference = provider.motion_reference(state, contexts[t])
        d = physical_decision(
            model,
            policy,
            task,
            history,
            reference,
            belief,
            state,
            m,
            velocity,
            xi,
            contexts[t : t + cfg.steps],
            config.imagination_guard,
            score_fn,
        )
        if t == 0 and paired:
            proposal = reference, d.base_action, d.action
        if t == 0 and audit is not None and "proposal" in audit:
            audit["proposal"] = (reference, d.base_action, d.action)
        if residual_scale != 1. or (t == 0 and intervention is not None):
            residual = d.residual * residual_scale
            if t == 0 and intervention is not None:
                residual = residual + intervention
            d = d._replace(residual=residual, action=d.base_action + residual)
        chunks.append(d.residual if single else d.residual_chunk)
        if not paired:
            heights.append(z.detach())
            if forecasts is not None:
                forecasts.append(d.nominal_chunk.detach())
            if d.coefficients is None:
                penalty = d.clipped.new_zeros(d.clipped.shape)
                gradient_norm = penalty
            else:
                cv, ca = d.coefficients.unbind(1)
                continuity = (cv / duration - velocity).square().mean(-1)
                acceleration = (2 * ca / duration**2).square().mean(-1)
                penalty = model.config.continuity_coef * continuity + model.config.acceleration_coef * acceleration
                gradient_norm = d.gradient.norm(dim=(1, 2))
            penalties.append(penalty)
        action = d.action + first_delta if t == 0 else d.action
        if config.action_clip is not None:
            config.action_clip.watch(action, t)
        p, r, valid, live, terminal, height, trace, observation = physical_step(
            model, task, belief, state, m, xi, contexts[t], action, d.residual, live,
            config.imagination_guard, observation, diagnostics=not paired
        )
        masks.append(valid)
        times.append(r.timeout & ~r.clip_end)
        if safety:
            from .reward_groups import safety_reward
            rewards.append(safety_reward(r.analytic_components, task.analytic_names))
        else:
            rewards.append(select_lanes(valid, r.total, 0.0))
        terminals.append(select_lanes(valid, terminal, 0.0))
        if not paired:
            parts.append(select_lanes(valid, r.analytic_components.detach(), 0.0))
            peaks = [
                parts[-1][:, task.analytic_names.index(name)].abs()
                for name in ("joint_limit", "anti_shake_ang_vel")
            ]
            health.append(
                torch.cat(
                    (
                        trace,
                        torch.stack(
                            (*peaks, d.fallback, d.clipped, gradient_norm, penalty.detach(), d.residual.detach().abs().mean(-1)),
                            -1,
                        ),
                    ),
                    -1,
                )
            )
        if policy.actor.residual_history:
            velocity = (d.residual - task.layout.memory(m)["previous_residual"]) / DT
        state = PhysicalState(*(select_lanes(valid, x, old if tail_only else old.detach())
                                for x, old in zip(p.state, state)))
        m = select_lanes(valid, r.next_memory, m if tail_only else m.detach())
        z = select_lanes(valid, height, z if tail_only else z.detach())
        if paired and t + 1 == horizon:
            break
        executed_action = select_lanes(valid, action, 0.)
        if view is None:
            frame, depth = predicted_observation(provider, terrain, state, r.bodies, executed_action)
        else:
            frame = provider.proprio(state, executed_action)
            # Paired audits start on a capture and match Newton's noise at t+1.
            if camera_seed is not None and (t + 1) % 2 == 0:
                torch.cuda.manual_seed(camera_seed + t + 1)
            view, depth = advance_camera(terrain, r.bodies, view, sensor, belief.visual,
                                         audit.get("camera_rows") if audit is not None else None,
                                         rows=phase_rows[t % 2] if capacity is not None else None)
        history = provider.append_history(history, frame)
        belief = sensor.observe(select_lanes(valid, p.hidden, 0.0), history[:, -1], depth)
        if not paired:
            with torch.set_grad_enabled(torch.is_grad_enabled() and not tail_only):
                feature = task.critic_features(state, z, contexts[t + 1], m, xi, provider,
                                               bodies=r.bodies, detach_history=bounded)
                features.append(select_lanes(valid, feature, 0.0))
        if audit is not None:
            audit["actions"].append(action)
            if "contacts" in audit:
                audit["contacts"].append(p.substep_contact.detach()[..., -1] > .5)
            if "states" in audit:
                audit["states"].append(torch.cat([x.detach().flatten(1) for x in state], -1))
        if config.segment_steps and (t + 1) % config.segment_steps == 0 and t + 1 < horizon:
            state, m, belief, history, view, z, observation, velocity = boundary(
                state, m, belief, history, view, z, observation, velocity
            )

    valid, timeout, R, D = map(torch.stack, (masks, times, rewards, terminals))
    if safety:
        from .reward_groups import safety_return
        returns, complete = safety_return(R.T, valid.T, D.T >= .5, config.gamma)
        return returns, complete, *proposal
    chunks = torch.stack(chunks)
    executed = chunks if single else chunks[:, :, 0]
    if config.control_cost_coef:
        control = config.control_cost_coef * select_lanes(valid, executed, 0.).square().sum(-1)
        R = R - control
    value = critic.bootstrap if bounded else critic
    if not paired:
        following = torch.stack(features)
    count = valid[0].sum()
    if tail_only:
        index = valid.sum(0)
        goal = contexts[index, torch.arange(len(index), device=index.device)]
        endpoint = task.critic_features(state, z, goal, m, xi, provider, detach_history=bounded)
        returns = prefix_return(R, D, valid, value(endpoint), config.gamma)
        if paired:
            complete = valid[-1] | (valid & ((D >= .5) | timeout)).any(0)
            return returns, complete & torch.isfinite(returns), *proposal
        objective = -torch.where(valid[0], returns, 0.).sum() / count.clamp_min(1)
    else:
        values = torch.cat((value(initial)[None], value(following)), 0)
    if config.segment_steps:
        returns = segment_returns(R, D, values, valid, timeout, config.gamma, config.segment_steps)
        objective = -returns.sum() / valid[::config.segment_steps].sum().clamp_min(1)
    elif not tail_only:
        returns = valid_prefix_returns(R, D, values, valid, timeout, config.gamma, 1.0)[0]
        objective = -torch.where(valid[0], returns, 0.0).sum() / count.clamp_min(1)
    if audit is not None:
        audit["trajectory"] = (R, D, values, valid, timeout)
    # Legacy objectives kept energy outside the return and Critic targets.
    if not config.real_residual_coef:
        energy = R.new_zeros(())
    elif policy.rollout_regularization:
        energy = discounted_residual_energy(executed, valid, config.gamma)
    else:
        energy = real_residual_energy(executed[0], valid[0])
    energy_cost = config.real_residual_coef * energy
    reg = torch.where(valid, torch.stack(penalties), 0.0).sum() / valid.sum().clamp_min(1)
    consistency = R.new_zeros(()) if single else chunk_consistency_loss(
        chunks, valid, timeout, nominal=torch.stack(forecasts) if forecasts is not None else None
    )
    upper, identity, flat, aux_count = residual_costs(
        executed, torch.stack(heights) if flat_coef else None, policy.upper_waist_ids, valid, timeout,
        flat_only=policy.rollout_regularization,
    )
    no_cut = torch.zeros_like(valid)
    diagnostics = torch.stack(health)
    if config.control_cost_coef:
        diagnostics = torch.cat((diagnostics, control.detach().unsqueeze(-1)), -1)
    return (
        objective + energy_cost + reg,
        upper,
        identity,
        consistency,
        flat,
        aux_count,
        count,
        initial,
        following.detach(),
        R.detach(),
        D.detach(),
        valid,
        timeout,
        live,
        timeout,
        torch.stack(parts),
        no_cut,
        no_cut,
        diagnostics,
        energy_cost if policy.rollout_regularization else energy_cost.detach(),
    )
