# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Fit recurrent dynamics and physical measurements to recorded transitions."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .compact_model import SENSOR_CONTACT_THRESHOLD
from .reference_context import seed_fields
from .rotations import yaw_mat
from .state import PhysicalState, local_state_difference, select_lanes, state_is_valid


@dataclass
class CompactBatch:
    state: PhysicalState
    next_state: PhysicalState
    geometry: torch.Tensor | None
    next_geometry: torch.Tensor | None
    action: torch.Tensor
    control: torch.Tensor
    physics: torch.Tensor
    context: torch.Tensor
    memory: torch.Tensor
    reward_components: torch.Tensor
    reward_names: tuple[str, ...]
    auxiliary_target: torch.Tensor
    terminated: torch.Tensor
    episode_end: torch.Tensor
    valid: torch.Tensor
    sensor: torch.Tensor | None = None
    prefix: tuple[torch.Tensor, ...] | None = None
    alignment_contact: torch.Tensor | None = None
    wrench: torch.Tensor | None = None
    wrench_by_source: torch.Tensor | None = None
    shank_valid: torch.Tensor | None = None

    next_depth: torch.Tensor | None = None
    depth_stack: torch.Tensor | None = None
    depth_valid: torch.Tensor | None = None
    task_command: torch.Tensor | None = None
    base_action: torch.Tensor | None = None
    residual_velocity: torch.Tensor | None = None
    body_contact: torch.Tensor | None = None
    last_group_impulse: torch.Tensor | None = None
    anchor_update: torch.Tensor | None = None
    sonic_only: torch.Tensor | None = None

    def mask(self):
        previous = self.valid[:, :-1] & ~self.episode_end[:, :-1]
        return self.valid & torch.cat((torch.ones_like(self.valid[:, :1]), previous), 1).long().cumprod(1).bool()


@torch.no_grad()
def update_compact_normalizers(model, task, batch):
    mask = batch.mask()
    if not mask.any():
        # Still enter every normalizer collective when other ranks have data.
        for norm in (model.input_norm, model.increment_norm, model.timer_norm, model.physical_norm):
            if norm is not None:
                norm.update(norm.mean.new_empty((0, norm.mean.numel())))
        return
    state = PhysicalState(*(v[mask] for v in batch.state))
    following = PhysicalState(*(v[mask] for v in batch.next_state))
    xi = batch.physics[mask]
    if model.input_norm is not None:
        geometry = batch.geometry[mask] if batch.geometry is not None else task.terrain_height(state, task.bodies(state, xi))
        action = batch.action[mask]
        previous_target = None
        foot_terrain = None
        if model.uses_contact_impulse:
            previous = task.layout.memory(batch.memory[mask])["previous_action"]
            previous_target = task.actuator_target(previous, xi)
            action = task.actuator_target(action, xi)
            foot_terrain = task.contact_geometry(state).terrain_features
        model.input_norm.update(model.inputs(state, geometry, action, task.physics.normalize(xi), previous_target, foot_terrain))
    model.increment_norm.update(local_state_difference(state, following))
    model.timer_norm.update(batch.auxiliary_target[mask][..., 2:10])
    if model.physical_norm is not None:
        model.physical_norm.update(
            batch.auxiliary_target[mask][..., 10 + model.learned_sensor_start:10 + model.config.physical_sensor_dim])


def contact_force_calibration(normal, measured):
    """Supervise the shared wrench near the 15 N contact boundary.

    A 1 N binary target and an absolute force regression alone can agree on
    contact while disagreeing on every 15 N reward gate. Log compression keeps
    gradients for false positives above sigmoid saturation and for impacts.
    """
    def features(force):
        magnitude = force.norm(dim=-1)
        horizontal = force[..., :2].norm(dim=-1)
        return torch.log1p(torch.stack((magnitude, horizontal), -1) / 15.)
    compression = F.smooth_l1_loss(features(normal), features(measured), reduction="none").mean((-1, -2))
    # The task gates slip and sidecar confidence at 15 N. The log hinge only
    # contributes on the wrong side of that boundary. A 1 N offset keeps
    # the derivative finite as forces approach zero.
    margin = torch.log((normal.norm(dim=-1) + 1.) / 16.)
    wrong_side = torch.where(measured.norm(dim=-1) > 15., -margin, margin).relu()
    return compression + wrong_side.mean(-1)


def phase_supervision(probability, timers, dt):
    """Use the observed final sensor run and its preceding transition only.

    Contact may bounce inside a policy step. Earlier substeps cannot be
    inferred from the final run, so they contribute neither labels nor loss.
    """
    n = probability.shape[-1]
    age = torch.arange(n - 1, -1, -1, device=timers.device)
    down = timers[..., 0] > 0.
    length = (torch.maximum(timers[..., 0], timers[..., 2]) * (n / dt)).round()[..., None]
    known = (length > 0) & (age <= length)
    label = down[..., None] ^ (age == length)
    # The impulse solver emits probabilities, including exact zeros off mesh.
    # Avoid BCE's device assertion in CUDA graphs and infinite gradients.
    matched = torch.where(label, probability, 1. - probability)
    nll = -torch.log(matched.clamp_min(1.e-5))
    loss = (known * nll).sum((-1, -2)) / known.sum((-1, -2)).clamp_min(1)
    return loss, known, label


def side_amplitude_loss(normal, measured, ratio, minimum):
    """Conditional generalized KL on impulse magnitude at true hits.

    Use all four sensor substeps, not only the final 5 ms. A 15 N offset
    regularizes vanishing predictions, and winsorization limits rare outliers.
    Keep the ordinary vector likelihood and negative examples in the main loss.
    """
    target = measured[..., :2].norm(dim=-1)
    hit = (target > minimum) & (target > ratio[..., None] * measured[..., 2].abs())
    mu = (normal[..., :2].norm(dim=-1) + 15.) / 200.
    y = (target.clamp_max(2000.) + 15.) / 200.
    dev = mu - y + y * (y.log() - mu.log())
    return torch.where(hit, dev, 0.).mean((-1, -2))


def wrench_error(estimate, target):
    force, moment, normal = (estimate - target).split(3, -1)
    scaled = torch.cat((force / 100., moment / 10., normal / 100.), -1)
    return F.smooth_l1_loss(scaled, torch.zeros_like(scaled), reduction="none").mean((-3, -2, -1))


def contact_timing_loss(predicted, target, mask):
    """Align load envelopes and their changes on contiguous 5 ms samples."""
    def envelope(force):
        n = force.norm(dim=-1)
        q = n / (n + 15.)
        return q.transpose(2, 3).flatten(1, 2)

    error = envelope(predicted) - envelope(target)
    valid = mask.repeat_interleave(4, dim=1)
    transition = valid[:, 1:] & valid[:, :-1]
    slope = (error[:, 1:] - error[:, :-1]).square().mean(-1)
    loss = error.square().mean(-1) + F.pad(torch.where(transition, slope, 0.), (1, 0))
    return loss.unflatten(1, (-1, 4)).mean(-1)


def terrain_impulse_losses(predicted, measured, mask, dt):
    """Integrated terrain impulse and first load within each control interval.

    Use Newton's four actual samples, never the internal foot/leg collision.
    The cumulative distribution includes no arrival as a possible outcome.
    Both tensors are [batch, time, foot, substep, xyz] in world axes.
    """
    if predicted.shape[-2:] != (4, 3) or predicted.shape != measured.shape:
        raise ValueError("Expected four xyz loads per foot")
    valid = mask[..., None, None, None]
    p = torch.where(valid, predicted, 0.)
    y = torch.where(valid, measured, 0.)
    # Normalize by a 2 N s impulse (100 N sustained for 20 ms).
    diff = (p - y).sum(-2) * (dt / 4. / 2.)
    impulse = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction='none').mean((-1, -2))
    pressure = p[..., 2].clamp_min(0.)
    probability = pressure.square() / (pressure.square() + 15.**2)
    # cumprod backward checks for zero factors on the host. Use the fixed
    # four-sample prefix product so the entire WM backward stays capturable.
    a, b, c, d = (1. - probability).unbind(-1)
    ab = a * b
    abc = ab * c
    arrived = 1. - torch.stack((a, ab, abc, abc * d), -1)
    target = (y[..., 2] > 15.).float().cummax(-1).values
    timing = (arrived - target).square().mean((-1, -2))
    return impulse, timing


def source_wrench_losses(predicted, batch, mask, config, ratio, minimum):
    """Separate physical targets even when support hides a simultaneous impact."""
    if batch.wrench_by_source is None or batch.shank_valid is None:
        raise ValueError("Split wrench requires Newton partner labels in replay")
    losses = {}
    for i, name in enumerate(("terrain", "foot_pair", "foot_shank")):
        keep = mask[..., None, None]
        if i == 2:
            keep = keep & batch.shank_valid
        p = torch.where(keep[..., None], predicted[..., i, :], 0.)
        y = torch.where(keep[..., None], batch.wrench_by_source[..., i, :], 0.)
        losses["wrench_" + name] = config.wrench_coef * wrench_error(p, y)
        if config.side_amplitude:
            losses["amplitude_" + name] = config.side_amplitude * side_amplitude_loss(
                p[..., 6:], y[..., 6:], ratio, minimum)
    return losses


def stumble_supervision(normal, measured, ratio, minimum, *, boundary_only=False):
    """Emphasize missed side impacts at the exact terrain-dependent boundary."""
    def margin(force):
        xy = force[..., :2].norm(dim=-1)
        bound = (ratio * force[..., 2].abs()).clamp_min(minimum)
        return torch.log1p(xy) - torch.log1p(bound)
    pred, target = margin(normal), margin(measured)
    limit = target.clamp(-math.log(2.), math.log(2.))
    # The shared impulse head has direct load supervision. Penalize only false alarms on negatives.
    negative = pred.relu() if boundary_only else (pred - limit).relu()
    hinge = torch.where(target > 0., 4. * (limit - pred).relu(), negative)
    return hinge.mean(-1)


def foot_velocity_supervision(predicted, measured, loaded):
    """XY ankle COM velocity in world coordinates, matching the slip reward."""
    error = F.smooth_l1_loss(predicted / .25, measured / .25, reduction="none").mean(-1)
    return (error * loaded).mean(-1)


def compact_multistep_loss(model, task, batch, kernels=None):
    mask = batch.mask()
    if getattr(model, "v1", False):
        from .v1_loss import sequence_loss
        return sequence_loss(model, task, batch, mask)
    return kernels.loss(batch, mask) if kernels is not None else compact_loss_tensor(model, task, batch, mask)


def compact_loss_tensor(model, task, batch, mask, dynamics=None):
    dynamics = model if dynamics is None else dynamics
    state = PhysicalState(*(v[:, 0].detach() for v in batch.state))
    height = batch.geometry[:, 0].detach() if batch.geometry is not None else None
    memory = task.layout.memory(batch.memory.detach())
    timers = memory["foot_timers"][:, 0].flatten(-2)
    live = mask[:, 0]
    neutral = PhysicalState(*(torch.zeros_like(x) if i != 1 else torch.eye(3, device=x.device, dtype=x.dtype).expand_as(x)
                              for i, x in enumerate(state)))
    state = PhysicalState(*(select_lanes(live, x, y) for x, y in zip(state, neutral, strict=True)))
    valid_steps = []
    predictions, event_predictions = [], []
    batch_size, window = mask.shape

    recurrent = getattr(model, "recurrent", False)
    if recurrent:
        seed = hidden = model.start_memory(batch)

    for i in range(window):
        live = live & mask[:, i]
        xi = select_lanes(live, batch.physics[:, i].detach(), 0.)
        action = select_lanes(live, batch.action[:, i].detach(), 0.)
        timers = select_lanes(live, timers, 0.)
        normalized = task.physics.normalize(xi)
        if recurrent:
            # No raster and no future observation enter the physics rollout.
            frame = task.mesh_frame(state, xi)
            live = live & frame.valid
            previous = select_lanes(live, memory["previous_action"][:, i], 0.)
            prediction = dynamics(hidden, state, previous, action, xi, frame, task, sample=True)
        elif model.uses_contact_impulse:
            # Re-query the shared heightfield at every model state, including the real start.
            _, height, terrain_valid, contact_geometry = task.terrain_contact_observation(state, xi)
            live = live & terrain_valid & contact_geometry.valid
            previous = select_lanes(live, memory["previous_action"][:, i], 0.)
            prediction = dynamics(state, height, task.actuator_target(action, xi), normalized,
                                  task.actuator_target(previous, xi), contact_geometry, friction=task.contact_friction(xi))
        else:
            prediction = dynamics(state, select_lanes(live, height, 0.), action, normalized)
        live = live & state_is_valid(prediction.state)
        live = live & torch.isfinite(prediction.physical).all(-1)
        if model.uses_contact_impulse:
            live = live & torch.isfinite(prediction.total_contact_force).flatten(-2).all(-1)
            live = live & torch.isfinite(prediction.normal_contact_force).flatten(-2).all(-1)
            live = live & torch.isfinite(prediction.load_logits).all(-1)
            live = live & torch.isfinite(prediction.any_contact_logits).all(-1)
            if prediction.substep_contact is not None:
                live = live & torch.isfinite(prediction.substep_contact).flatten(-2).all(-1)
        valid_steps.append(live)
        # Finite values in masked lanes are required before nonlinear losses.
        state = PhysicalState(*(select_lanes(live, x, y) for x, y in zip(prediction.state, neutral, strict=True)))
        prediction = prediction._replace(
            state=state, physical=select_lanes(live, prediction.physical, 0.),
            hidden=select_lanes(live, prediction.hidden, 0.),
            **({"total_contact_force": select_lanes(live, prediction.total_contact_force, 0.),
                "load_logits": select_lanes(live, prediction.load_logits, 0.),
                "any_contact_logits": select_lanes(live, prediction.any_contact_logits, 0.),
                "normal_contact_force": select_lanes(live, prediction.normal_contact_force, 0.)} if model.uses_contact_impulse else {}),
        )
        if prediction.substep_contact is not None:
            prediction = prediction._replace(substep_contact=select_lanes(live, prediction.substep_contact, 0.))
        if recurrent:
            hidden = prediction.hidden
        events = model.events(prediction, timers)
        predictions.append(prediction)
        event_predictions.append(events)
        state, timers = prediction.state, events.timers
        if not model.uses_contact_impulse and i + 1 < window:
            height = task.terrain_height(state, task.bodies(state, xi))

    following = PhysicalState(*(torch.stack([p.state[i] for p in predictions], 1) for i in range(6)))
    mask = torch.stack(valid_steps, dim=1)
    target = PhysicalState(*(select_lanes(mask, v.detach(), p.detach())
                             for v, p in zip(batch.next_state, following, strict=True)))
    scale = torch.maximum(model.increment_norm.std(), model.state_error_floor)
    sensors = torch.stack([p.physical for p in predictions], 1)
    predicted_timers = torch.stack([e.timers for e in event_predictions], 1)
    targets = select_lanes(mask, batch.auxiliary_target.detach(), 0.)
    end_sensor = 10 + model.config.physical_sensor_dim
    contact_target, timer_target, sensor_target = targets[..., :end_sensor].split(
        (2, 8, model.config.physical_sensor_dim), dim=-1,
    )
    errors = {
        "state_mse": (local_state_difference(target, following) / scale).square().mean(-1),
        "timer_mse": ((predicted_timers - timer_target) / model.timer_norm.std().clamp_min(0.001)).square().mean(-1),
    }
    if model.physical_norm is not None:
        error = (sensors - sensor_target[..., model.learned_sensor_start:]) / model.physical_norm.std().clamp_min(1.0)
        errors["physical_sensor_huber"] = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(-1)
    metrics = {}
    if model.uses_contact_impulse:
        if getattr(model.config, "wrench_coef", 0.):
            if batch.wrench is None:
                raise ValueError("Substep wrench supervision requires native wrench replay")
            if getattr(model.config, "split_wrench", False):
                estimate = torch.stack([p.wrench_by_source for p in predictions], 1)
                terrain = seed_fields(task.layout, batch.context)["terrain"]
                ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
                errors.update(source_wrench_losses(estimate, batch, mask, model.config, ratio, minimum))
                if getattr(model.config, "unified_contact", False):
                    impulse, arrival = terrain_impulse_losses(
                        estimate[..., 0, :3], batch.wrench_by_source[..., 0, :3], mask, model.solver.dt)
                    errors["terrain_impulse"] = model.config.wrench_coef * impulse
                    errors["terrain_arrival"] = arrival
                if model.config.impact_timing:
                    predicted = select_lanes(mask, estimate[..., 6:].sum(-2), 0.)
                    reference = select_lanes(mask, batch.wrench[..., 6:], 0.)
                    errors["contact_timing"] = 2. * contact_timing_loss(
                        predicted, reference, mask)
            else:
                estimate = select_lanes(mask, torch.stack([p.substep_wrench for p in predictions], 1), 0.)
                measured = select_lanes(mask, batch.wrench, 0.)
                errors["substep_wrench"] = model.config.wrench_coef * wrench_error(estimate, measured)
                if getattr(model.config, 'side_amplitude', 0.):
                    terrain = seed_fields(task.layout, batch.context)["terrain"]
                    ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
                    errors['side_amplitude'] = model.config.side_amplitude * side_amplitude_loss(
                        estimate[..., 6:], measured[..., 6:], ratio, minimum)
        total_force = torch.stack([p.total_contact_force for p in predictions], 1)
        load_logits = torch.stack([p.load_logits for p in predictions], 1)
        force_target = targets[..., end_sensor:end_sensor + 6].unflatten(-1, (2, 3))
        load_target = targets[..., end_sensor + 6:end_sensor + 8]
        normal_force = torch.stack([p.normal_contact_force for p in predictions], 1)
        local_normal = sensor_target[..., :6].unflatten(-1, (2, 3))
        real_normal = (yaw_mat(target.rotation).unsqueeze(-3) @ local_normal.unsqueeze(-1)).squeeze(-1)
        any_contact_logits = load_logits
        if model.uses_side_contact:
            any_contact_logits = torch.stack([p.any_contact_logits for p in predictions], 1)
            support_target = targets[..., end_sensor + 8:end_sensor + 10]
            errors["impulse_support_bce"] = .25 * F.binary_cross_entropy_with_logits(
                load_logits, support_target, reduction="none"
            ).mean(-1)
            if model.config.force_calibration:
                errors["impulse_calibration"] = model.config.force_calibration * contact_force_calibration(
                    normal_force, real_normal)
            if model.config.foot_velocity_coef:
                xi = select_lanes(mask, batch.physics.detach(), 0.)
                def foot_xy(state):
                    velocity = task.bodies(state, xi).linear_velocity
                    # Tuple indexing makes a host index tensor during CUDA capture.
                    return torch.stack([velocity[..., i, :2] for i in task.analytic.foot_indices], -2)

                v, v_true = foot_xy(following), foot_xy(target).detach()
                loaded = real_normal.norm(dim=-1) > 15.
                errors["foot_velocity"] = model.config.foot_velocity_coef * foot_velocity_supervision(v, v_true, loaded)
                with torch.no_grad():
                    use = loaded & mask[..., None]
                    metrics["contact/velocity/samples"] = use.sum()
                    metrics["contact/velocity/speed_abs_sum"] = ((v.norm(dim=-1) - v_true.norm(dim=-1)).abs() * use).sum()
            if model.config.contact_phase_coef:
                probs = torch.stack([p.substep_contact for p in predictions], 1)
                phase_loss, known, labels = phase_supervision(
                    probs, timer_target.unflatten(-1, (2, 4)), task.failure_config.dt)
                errors["contact_phase"] = model.config.contact_phase_coef * phase_loss
                use = known & mask[..., None, None]
                metrics["contact/phase/samples"] = use.sum()
                metrics["contact/phase/errors"] = (use & ((probs > SENSOR_CONTACT_THRESHOLD) != labels)).sum()
            if model.config.stumble_coef:
                terrain = seed_fields(task.layout, batch.context)["terrain"]
                ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
                errors["stumble"] = model.config.stumble_coef * stumble_supervision(
                    normal_force, real_normal, ratio, minimum)
            # Preserve side collisions when fitting the split; mean total force alone cannot
            # distinguish the two tangential components from the normal resultant.
            errors["impulse_normal_force_huber"] = .5 * F.smooth_l1_loss(
                normal_force / 50., real_normal / 50., reduction="none"
            ).sum(-1).mean(-1)
        errors["impulse_contact_bce"] = .5 * F.binary_cross_entropy_with_logits(
            any_contact_logits, load_target, reduction="none"
        ).mean(-1)
        errors["impulse_force_huber"] = .5 * F.smooth_l1_loss(
            total_force / 100., force_target / 100., reduction="none"
        ).sum(-1).mean(-1)
        with torch.no_grad():
            impulse_loaded = any_contact_logits > 0.
            predicted_magnitude = normal_force.norm(dim=-1)
            real_loaded = load_target.bool()
            measured_stance = real_normal.norm(dim=-1) > 15.
            predicted_stance = predicted_magnitude > 15.
            valid_feet = mask[..., None]
            for name, selected in (("stance", measured_stance), ("swing", ~measured_stance)):
                selected = selected & valid_feet
                metrics[f"contact/force15/{name}_samples"] = selected.sum()
                metrics[f"contact/force15/{name}_errors"] = (selected & (predicted_stance != measured_stance)).sum()
            timers = timer_target.unflatten(-1, (2, 4))
            side_load = real_normal[..., :2].norm(dim=-1) > 3. * real_normal[..., 2].abs()
            phases = {
                "air": ~real_loaded,
                "touchdown": real_loaded & (timers[..., 0] > 0.) & (timers[..., 0] <= task.failure_config.dt * 1.01),
                "side_load_proxy": real_loaded & side_load,
            }
            for name, phase in phases.items():
                phase = phase & mask[..., None]
                n = phase.sum()
                metrics[f"contact/{name}/samples"] = n
                metrics[f"contact/{name}/load_error_rate"] = (phase & (impulse_loaded != real_loaded)).sum() / n.clamp_min(1)
                normal_error = (predicted_magnitude - real_normal.norm(dim=-1)).abs()
                metrics[f"contact/{name}/normal_magnitude_mae_n"] = torch.where(phase, normal_error, 0.).sum() / n.clamp_min(1)
            if model.uses_side_contact and hasattr(task.physics_rewards, "stumble_thresholds"):
                terrain = seed_fields(task.layout, batch.context)["terrain"]
                ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
                measured_xy = real_normal[..., :2].norm(dim=-1)
                predicted_xy = normal_force[..., :2].norm(dim=-1)
                measured_hit = (measured_xy > minimum) & (measured_xy > ratio * real_normal[..., 2].abs())
                predicted_hit = (predicted_xy > minimum) & (predicted_xy > ratio * normal_force[..., 2].abs())
                valid_feet = mask[..., None]
                groups = {"stumble": valid_feet}
                stair_types = {name: i + 1 for i, name in enumerate(task.physics_rewards.terrain_names) if "stair" in name}
                if stair_types:
                    stairs = valid_feet & (torch.stack([terrain[..., index] for index in stair_types.values()], -1) > .5).any(-1, keepdim=True)
                    groups["stumble_stairs"] = stairs
                    groups["stumble_stairs_low_level"] = stairs & (terrain[..., :1] <= .25)
                    for terrain_name, index in stair_types.items():
                        groups[f"stumble_{terrain_name}"] = valid_feet & (terrain[..., index:index + 1] > .5)
                for name, use in groups.items():
                    prefix = f"contact/{name}"
                    positive = use & measured_hit
                    metrics[f"{prefix}/true_positive"] = (positive & predicted_hit).sum()
                    metrics[f"{prefix}/false_positive"] = (use & ~measured_hit & predicted_hit).sum()
                    metrics[f"{prefix}/false_negative"] = (positive & ~predicted_hit).sum()
                    metrics[f"{prefix}/true_normal_xy_sum_n"] = torch.where(positive, measured_xy, 0.).sum()
                    metrics[f"{prefix}/pred_normal_xy_sum_n"] = torch.where(positive, predicted_xy, 0.).sum()
    else:
        contact_logits = torch.stack([e.contact_logits for e in event_predictions], 1)
        errors["contact_bce"] = F.binary_cross_entropy_with_logits(contact_logits, contact_target, reduction="none").mean(-1)
    if recurrent:
        # Integer clocks are deterministic functions of the supervised phase.
        # Their MSE is useful for diagnostics, but has no derivative.
        metrics["rssm/timer_mse"] = torch.where(mask, errors.pop("timer_mse"), 0.).sum()/mask.sum().clamp_min(1)
        extra, diagnostics = model.sequence_losses(task, batch, mask, seed,
            torch.stack([p.hidden for p in predictions], 1), local_normal, force_target)
        errors.update(extra)
        metrics.update(diagnostics)
    # Train on sum(mask * error) / B, report the mean per sequence step.
    raw = {key: torch.where(mask, value, 0.0).sum() / batch_size for key, value in errors.items()}
    result = {key: value.detach() / window for key, value in raw.items()}
    result.update(metrics)
    result["loss"] = sum(raw.values())
    result["log_loss"] = result["loss"].detach() / window
    result["valid_transitions"] = mask.sum()
    result["batch_sequences"] = torch.full((), batch_size, device=mask.device, dtype=torch.int64)
    return result
