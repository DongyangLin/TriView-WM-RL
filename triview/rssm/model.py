# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
"""A single action-conditioned RSSM with three inference distributions.

BeliefFilter is shared by the legacy FiLM and V1 sensor models. Each training
wrapper attaches privileged inference and its own physical decoders. No module
caches state, so candidate rollouts cannot overwrite the filter.
"""
from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from triview.training.compact_model import CompactEventPrediction, CompactPrediction
from triview.training.compact_task import advance_foot_timers
from triview.training.rotations import yaw_mat
from .foot_pair import FootPairLoad, FootShankLoad, wrench_at
from .mechanics import (
    contact_jacobian,
    CONTACT_DIM,
    contact_features,
    project_loads,
    direct_loads,
    impact_profile,
)
from triview.training.state import PhysicalState, invariant_features, select_lanes
from triview.training.world_model import RunningNorm

PROPRIO_DIM = 93
DEPTH_SHAPE = (9, 16)
SENSOR_DIM = PROPRIO_DIM + DEPTH_SHAPE[0] * DEPTH_SHAPE[1]
FORCE_DIM = 12  # last normal and interval mean total, two feet in heading coordinates
LOAD_DIM = 2 * 4 * 2 * 7  # feet, substeps, surface types, load coefficients


@dataclass(frozen=True)
class RSSMConfig:
    physics_dim: int = 33
    physical_sensor_dim: int = 6
    memory_dim: int = 192
    latent_dim: int = 48
    forecast_steps: int = 5
    action_chunk: bool = True
    chunk_consistency: float = 0.05
    kl_weight: float = 0.1
    view_kl: float = 0.1
    side_envelope: bool = True
    direct_wrench: bool = False
    surface_normals: bool = False
    wrench_coef: float = 0.0
    impact_timing: bool = False
    split_wrench: bool = False
    foot_pair: bool = False
    local_side: bool = False
    side_amplitude: float = 0.0
    balance: float = 0.8
    free_nats: float = 0.5  # per vector, not per latent dimension
    force_calibration: float = 0.25
    foot_velocity_coef: float = 0.5
    contact_phase_coef: float = 0.25
    stumble_coef: float = 2.0
    switch_guard: bool = True
    contact_adjoint: bool = True
    shank_support: bool = False
    unified_contact: bool = False
    event_touchdown: bool = True

    def __post_init__(self):
        if not 0.0 <= self.side_amplitude < float('inf'):
            raise ValueError("Invalid side amplitude coefficient")
        if self.impact_timing and not (self.split_wrench and self.local_side):
            raise ValueError("Impact timing requires the local three-source wrench decoder")
        if self.unified_contact and not self.shank_support:
            raise ValueError("Unified contact requires shank support")
        if self.shank_support and not self.split_wrench:
            raise ValueError("Shank support needs split-wrench capsule geometry")
        if self.split_wrench and not self.foot_pair:
            raise ValueError("Split wrench requires foot-pair geometry")
        if (self.local_side or self.foot_pair or self.side_amplitude) and not (
            self.surface_normals and self.wrench_coef
        ):
            raise ValueError("Side impact modeling needs supervised Wrench 6+2")
        if self.surface_normals and not self.direct_wrench:
            raise ValueError("Surface normals require direct wrench prediction")
        if self.physics_dim != 33 or self.physical_sensor_dim < 6 or not self.event_touchdown:
            raise ValueError("TriView-RSSM requires reference xi33, measured foot forces and event rewards")
        if min(self.memory_dim, self.latent_dim, self.forecast_steps) < 1 or not 0.0 < self.balance < 1.0:
            raise ValueError("Invalid recurrent dimensions or KL balance")
        if not all(
            0.0 <= x < float('inf')
            for x in (
                self.wrench_coef,
                self.free_nats,
                self.kl_weight,
                self.view_kl,
                self.chunk_consistency,
                self.force_calibration,
                self.foot_velocity_coef,
                self.contact_phase_coef,
                self.stumble_coef,
            )
        ):
            raise ValueError("Invalid TriView-RSSM loss coefficient")


class Gaussian(NamedTuple):
    mean: torch.Tensor
    std: torch.Tensor

    def draw(self, stochastic):
        return self.mean + self.std * torch.randn_like(self.std) if stochastic else self.mean

    def detached(self):
        return Gaussian(self.mean.detach(), self.std.detach())


class Belief(NamedTuple):
    memory: torch.Tensor
    latent: torch.Tensor


def normal(parameters):
    location, scale = parameters.float().chunk(2, -1)
    return Gaussian(location, 0.05 + 1.45 * scale.sigmoid())


def gaussian_kl(q, p):
    """KL(q || p) in nats. Standard deviations bounded by normal()."""
    return (
        (p.std.log() - q.std.log())
        + 0.5 * ((q.std / p.std).square() + ((q.mean - p.mean) / p.std).square() - 1.0)
    ).sum(-1)


def shared_kl(privileged, posterior, prior, balance=0.8, free_nats=0.5, view_kl=0.0):
    """Triangular alignment on the same causal history, normalized by edge weight.

    The extra forward KL puts most of the matching gradient on the sensor
    posterior. The privileged estimator can also adapt, with weight 1-balance.
    Zero recovers the original two-edge objective exactly.
    """

    def balanced(q, p):
        dynamics = gaussian_kl(q.detached(), p).clamp_min(free_nats)
        representation = gaussian_kl(q, p.detached()).clamp_min(free_nats)
        return balance * dynamics + (1.0 - balance) * representation

    loss = balanced(privileged, prior) + balanced(posterior, prior)
    if view_kl:
        loss = loss + view_kl * balanced(privileged, posterior)
    return loss / (2.0 + view_kl)


def _head(dim, hidden, output):
    return nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, output))


def pack_sensor(proprio, depth):
    if proprio.shape[-1] != PROPRIO_DIM or depth.shape[-1] != SENSOR_DIM - PROPRIO_DIM:
        raise ValueError("Expected 93 proprioceptive channels and flattened 9x16 optical depth")
    depth = depth.nan_to_num(nan=2.5, posinf=2.5, neginf=2.5)
    # A missing or invalid measurement is coded at far range.
    return torch.cat((proprio, torch.where(depth > 0.0, depth.clamp(0.1, 2.5), 2.5)), -1)


class BeliefFilter(nn.Module):
    """Shared posterior, prior and action-conditioned recurrent transition."""

    def __init__(self, cfg):
        super().__init__()
        h, z = cfg.memory_dim, cfg.latent_dim
        self.memory_dim, self.latent_dim = h, z
        self.forecast_steps = cfg.forecast_steps
        self.prior_head = _head(h, h, 2 * z)
        self.posterior_head = _head(h + SENSOR_DIM, h, 2 * z)
        self.transition = nn.GRUCell(z + 29, h)
        scale = [3.0] * 3 + [1.0] * 29 + [8.0] * 29 + [3.0] * 29 + [1.0] * 3 + [2.5] * (SENSOR_DIM - 93)
        self.register_buffer('scale', torch.tensor(scale))

    def initial(self, like):
        return like.new_zeros(like.shape[0], self.memory_dim)

    def prior(self, memory):
        return normal(self.prior_head(memory))

    def posterior(self, memory, sensor):
        return normal(self.posterior_head(torch.cat((memory, sensor / self.scale), -1)))

    def observe(self, memory, proprio, depth):
        q = self.posterior(memory, pack_sensor(proprio, depth))
        return Belief(memory, q.mean)

    def advance(self, belief, action):
        """Pure transition. A caller commits its return only for the executed action."""
        return self.transition(torch.cat((belief.latent, action / 3.0), -1), belief.memory)

    def commit(self, belief, executed, reset):
        h = self.advance(belief, executed)
        return torch.where(reset[:, None], 0.0, h)

    def burn_in(self, sensor_history, executed, steps, initial=None):
        """Recover pre-observation memory. Only the last nine transitions carry WM gradients."""
        h = self.initial(sensor_history) if initial is None else initial.detach()
        length = sensor_history.shape[1] - 1
        grad = torch.is_grad_enabled()
        for t in range(length):
            with torch.set_grad_enabled(grad and t >= length - 9):
                q = self.posterior(h, sensor_history[:, t])
                update = self.advance(Belief(h, q.mean), executed[:, t])
                h = torch.where((steps[:, t + 1] > steps[:, t])[:, None], update, h)
        return h


class SensorRSSM(BeliefFilter):
    """Legacy deployable force readout for FiLM."""

    def __init__(self, cfg):
        super().__init__(cfg)
        h = cfg.memory_dim
        load_dim = 2 * 4 * (8 if cfg.surface_normals else 9) if cfg.direct_wrench else LOAD_DIM
        self.load_head = _head(h, h, load_dim)
        # The sensor estimate goes through the SAME load coefficients as J^T W.
        # This readout learns the low-dimensional marginal without mesh input.
        self.readout = _head(load_dim, 64, FORCE_DIM)
        self.observation = _head(h, h, SENSOR_DIM - 29)

    def forecast(self, memory):
        return self.readout(self.load_head(memory))

    def counterfactual(self, belief, base, proposal):
        """Roll out two causal action sequences. A 2D input denotes a hold."""
        count = base.shape[0]

        def sequence(action):
            if action.ndim == 2:
                action = action[:, None].expand(-1, self.forecast_steps, -1)
            if action.shape != (count, self.forecast_steps, 29):
                raise ValueError("Expected [batch, forecast_steps, 29] actions")
            return action

        actions = torch.cat((sequence(base), sequence(proposal)), 0)
        temp = Belief(*(torch.cat((x, x), 0) for x in belief))
        memories = []
        for k, action in enumerate(actions.unbind(1)):
            h = self.advance(temp, action)
            memories.append(h)
            if k + 1 < self.forecast_steps:
                temp = Belief(h, self.prior(h).mean)
        # Only the transition is sequential. Decode both branches and all
        # forecast times in one batch, preserving their chronological order.
        summary = self.forecast(torch.stack(memories, 1)).flatten(1)
        nominal, candidate = summary[:count], summary[count:]
        return torch.cat((candidate, candidate - nominal), -1)


class ContactRSSM(nn.Module):
    """Privileged decoder re-queries geometry on its own states during rollout."""

    recurrent = True
    uses_contact_impulse = uses_side_contact = True
    learned_sensor_start = 6
    input_norm = None  # units explicitly fixed, no statistics from simulator-only inputs on deployment

    def __init__(self, config, solver):
        super().__init__()
        self.config = config
        self.sensor = SensorRSSM(config)
        self.solver = solver
        h = config.memory_dim
        self.privileged_head = _head(
            h + 71 + config.physics_dim + CONTACT_DIM + 29, 2 * h, 2 * config.latent_dim
        )
        self.residual_head = nn.Linear(h, 35)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.normal_(self.residual_head.weight, std=0.001)
        # Unobserved contact and model mismatch can explain a bounded residual.
        self.register_buffer('residual_limit', torch.tensor([80.0] * 3 + [20.0] * 3 + [4.0] * 29))
        self.register_buffer('state_scale', torch.tensor([1.0] * 7 + [3.0] * 6 + [1.0] * 29 + [8.0] * 29))
        self.register_buffer(
            'state_error_floor',
            torch.tensor([0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3 + [0.003] * 29 + [0.05] * 29),
        )
        self.increment_norm = RunningNorm(70, eps=1.0e-4)
        self.timer_norm = RunningNorm(8, eps=1.0e-4)
        auxiliary = config.physical_sensor_dim - self.learned_sensor_start
        self.physical_norm = RunningNorm(auxiliary, eps=1.0e-4) if auxiliary else None
        self.physical_head = nn.Linear(h, auxiliary) if auxiliary else None
        if config.foot_pair:
            self.pair = FootPairLoad(config.impact_timing)
        self.local_side = None
        if config.local_side:
            self.local_side = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.local_side[-1].weight)
            nn.init.zeros_(self.local_side[-1].bias)
        if config.split_wrench:
            self.shank = FootShankLoad(config.impact_timing)

    def get_extra_state(self):
        config = asdict(self.config)
        if not self.config.unified_contact:
            config.pop("unified_contact")
        if not self.config.shank_support:
            config.pop("shank_support")
        return config

    def set_extra_state(self, state):
        if (
            {
                "direct_wrench": False,
                "surface_normals": False,
                "wrench_coef": 0.0,
                "impact_timing": False,
                "split_wrench": False,
                "foot_pair": False,
                "local_side": False,
                "side_amplitude": 0.0,
            }
            | state
        ) != self.get_extra_state():
            raise ValueError("RSSM architecture or physical loss contract changed")

    def privileged(self, memory, state, previous, normalized, geometry):
        if not self.config.side_envelope:
            # Equal parameter count and identical initialization for ablations.
            geometry = F.pad(geometry[..., :40], (0, CONTACT_DIM - 40))
        inputs = (memory, invariant_features(state) / self.state_scale, normalized, geometry, previous / 3.0)
        return normal(self.privileged_head(torch.cat(inputs, -1)))

    def forward(
        self,
        memory,
        state,
        previous,
        action,
        xi,
        frame,
        task,
        *,
        sample=False,
        actor=False,
        responses=(impact_profile, impact_profile, impact_profile),
    ):
        q = self.privileged(memory, state, previous, task.physics.normalize(xi), contact_features(frame))
        h = self.sensor.advance(Belief(memory, q.draw(sample)), action)
        parameters = self.sensor.load_head(h)
        by_source = reaction = support = None
        com = task.physics.com(xi)
        report = not actor and (not self.training or self.config.wrench_coef > 0.0)
        if self.config.direct_wrench or report:
            offset = task.analytic.kinematics.contact_site_offset
            arm = (frame.frames.rotation @ offset).unsqueeze(-2)
        if self.config.direct_wrench:
            contacts = frame.contacts
            if self.config.unified_contact:
                from .unified_contact import front_faces

                contacts = front_faces(contacts, task.grounded_terrain.side_radii, crossing=True)
            load = direct_loads(
                contacts,
                yaw_mat(state.rotation),
                parameters,
                self.solver.dt,
                surface_normals=self.config.surface_normals,
                local_side=self.local_side,
                impact_timing=self.config.impact_timing,
                response=responses[0],
            )
            if self.config.foot_pair:
                pair, point = self.pair(frame.frames, task.grounded_terrain, self.solver.dt, responses[1])
                ankle = frame.frames.position - arm.squeeze(-2)
                internal = wrench_at(pair, point[:, None], ankle)
                if self.config.split_wrench:
                    terrain = task.grounded_terrain
                    f, x, shank = self.shank(frame, terrain, com, self.solver.dt, responses[2])
                    crossed = wrench_at(f, x, ankle)
                    # The opposite shank must receive the reaction at the very same
                    # point. It contributes to dynamics but not the foot sensor.
                    mask = self.solver.ancestor.index_select(0, terrain.shank_ids)
                    jac = contact_jacobian(state, shank, mask)
                    reaction = (wrench_at(-f, x, shank.position)[..., :6] @ jac).sum(1)
                    if self.config.unified_contact:
                        from .unified_contact import manifold

                        feet = contact_jacobian(state, frame.frames, self.solver.foot_mask)
                        support = manifold(
                            frame, feet, terrain, shank, jac, task.contact_friction(xi), parameters
                        )
                    elif self.config.shank_support:
                        from .shank_support import shank_support

                        support = shank_support(terrain, shank, jac, task.contact_friction(xi))
                    if report:
                        ground = torch.cat((load.force, load.moment, load.normal), -1)
                        pair_wrench = internal
                        if not self.config.unified_contact:
                            by_source = torch.stack((ground, pair_wrench, crossed), -2)
                    internal = internal + crossed
                force = load.force + internal[..., :3]
                magnitude = force.norm(dim=-1)
                load = load._replace(
                    force=force,
                    moment=load.moment + internal[..., 3:6],
                    normal=load.normal + internal[..., 6:],
                    touch=magnitude / (magnitude + 15.0),
                )
            # Supervise at the ankle-roll link. J^T uses the offset sole site.
            link_moment = load.moment
            load = load._replace(moment=link_moment - torch.cross(arm, load.force, dim=-1))
        else:
            load = project_loads(
                frame, parameters.reshape(-1, 2, 4, 2, 7), task.contact_friction(xi), self.solver.dt
            )
            if report:
                link_moment = load.moment + torch.cross(arm, load.force, dim=-1)
        wrench = torch.cat((load.force, link_moment, load.normal), -1) if report else None
        correction = self.residual_limit * self.residual_head(h).tanh()
        friction = task.contact_friction(xi) if actor and self.config.contact_adjoint else None
        following = self.solver(
            state,
            frame,
            com,
            task.actuator_target(action, xi),
            load,
            correction,
            adjoint_friction=friction,
            reaction=reaction,
            support=support,
        )
        if self.config.unified_contact:
            from .unified_contact import foot_correction

            following, impulses = following
            extra = foot_correction(support, impulses, ankle, self.solver.dt / self.solver.steps)
            force = load.force + extra[..., :3]
            normals = load.normal + extra[..., 6:]

            def probability(x):
                return x / (x + 15.0)

            load = load._replace(
                force=force,
                normal=normals,
                touch=probability(force.norm(dim=-1)),
                support=probability(normals[..., 2].clamp_min(0.0)),
            )
            if report:
                wrench = wrench + extra
                by_source = torch.stack((ground + extra, pair_wrench, crossed), -2)
        physical = (
            self.physical_norm.denormalize(self.physical_head(h))
            if self.physical_head is not None
            else h[..., :0]
        )
        return CompactPrediction(
            following,
            physical,
            h,
            load.force.mean(-2),
            torch.logit(load.support[..., -1], 1.0e-5),
            load.normal[..., -1, :],
            torch.logit(load.touch[..., -1], 1.0e-5),
            load.touch,
            wrench,
            by_source,
        )

    @staticmethod
    def foot_forces(prediction):
        return prediction.normal_contact_force

    def events(self, prediction, previous_timers):
        logits = (prediction.normal_contact_force.norm(dim=-1) - 15.0) / 5.0
        floor = 0.04742587317756678  # sigmoid(-3), no device copy during CUDA capture
        contact = ((logits.sigmoid() - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        timers, _ = advance_foot_timers(
            previous_timers.unflatten(-1, (2, 4)), prediction.substep_contact, self.solver.dt, self.solver.dt
        )
        return CompactEventPrediction(contact, logits, timers.flatten(-2))

    @torch.no_grad()
    def start_memory(self, batch):
        if batch.sensor is None:
            raise ValueError("RSSM needs recorded observations. Legacy replay has no depth.")
        if batch.prefix is None:
            return self.sensor.initial(batch.action)
        return self.sensor.burn_in(*batch.prefix)

    def sequence_losses(self, task, batch, mask, seed, physical_hidden, real_normal_local, real_force):
        """Filter, open-loop and privileged supervision with the same causal controls.

        Re-encode the *recorded* states only for KL alignment on a common
        sensor prefix. Never feed these states to the autonomous physics branch.
        """
        b, horizon = mask.shape
        sensor = select_lanes(mask, batch.sensor.detach(), 0.0)
        actions = select_lanes(mask, batch.action.detach(), 0.0)
        previous = task.layout.memory(select_lanes(mask, batch.memory.detach(), 0.0))['previous_action']
        h, h_open = seed, seed
        histories, filtered, open_loop, posteriors = [], [], [], []
        for t in range(horizon):
            histories.append(h)
            q = self.sensor.posterior(h, sensor[:, t])
            posteriors.append(q)
            h = self.sensor.advance(Belief(h, q.draw(True)), actions[:, t])
            # The first observation seeds a rollout. Later measurements are targets only.
            if t == 0:
                h_open = h
            else:
                p = self.sensor.prior(h_open)
                h_open = self.sensor.advance(Belief(h_open, p.draw(True)), actions[:, t])
            filtered.append(h)
            open_loop.append(h_open)
        history = torch.stack(histories, 1).flatten(0, 1)
        with torch.no_grad():
            xi = select_lanes(mask, batch.physics, 0.0).flatten(0, 1)
            state = PhysicalState(
                *(
                    select_lanes(mask, x, torch.eye(3, device=x.device) if i == 1 else 0.0).flatten(0, 1)
                    for i, x in enumerate(batch.state)
                )
            )
            if batch.alignment_contact is None:
                geometry = contact_features(task.mesh_frame(state, xi))
            else:
                geometry = select_lanes(mask, batch.alignment_contact, 0.0).flatten(0, 1)
            # The total force is stored in world axes, the last normal in destination heading.
            destination = select_lanes(mask, batch.next_state.rotation, torch.eye(3, device=xi.device))
            local_total = (yaw_mat(destination).mT.unsqueeze(-3) @ real_force[..., None]).squeeze(-1)
            force = torch.asinh(
                torch.cat((real_normal_local.flatten(-2), local_total.flatten(-2)), -1) / 50.0
            )
            normalized = sensor / self.sensor.scale
            observed = torch.cat((normalized[..., :61], normalized[..., 90:]), -1)
            target = F.pad(observed[:, 1:], (0, 0, 0, 1))
            has_target = F.pad(mask[:, 1:], (0, 1)) & ~batch.episode_end
        q_star = self.privileged(history, state, previous.flatten(0, 1), task.physics.normalize(xi), geometry)
        q = Gaussian(*(torch.stack(values, 1).flatten(0, 1) for values in zip(*posteriors)))
        p = self.sensor.prior(history)
        kl = shared_kl(q_star, q, p, self.config.balance, self.config.free_nats, self.config.view_kl).reshape(
            b, horizon
        )
        errors = dict(
            rssm_kl=self.config.kl_weight * kl / self.config.latent_dim,
            residual_prior=0.05 * self.residual_head(physical_hidden).tanh().square().mean(-1),
        )
        for name, hidden in [
            ('filter', torch.stack(filtered, 1)),
            ('prior', torch.stack(open_loop, 1)),
            ('privileged', physical_hidden),
        ]:
            estimate = self.sensor.forecast(hidden)
            errors[name + '_load'] = 0.5 * F.smooth_l1_loss(estimate, force, reduction='none').mean(-1)
            if name != 'privileged':
                difference = self.sensor.observation(hidden) - target
                # Depth image size must not change the weight of proprioception.
                error = difference[..., :64].square().mean(-1) + difference[..., 64:].square().mean(-1)
                errors[name + '_observation'] = 0.5 * torch.where(has_target, error, 0.0)
        with torch.no_grad():

            def mean(x):
                return torch.where(mask, x.reshape(b, horizon), 0.0).sum() / mask.sum().clamp_min(1)

            diagnostics = {
                'rssm/kl_privileged_nats': mean(gaussian_kl(q_star, p)),
                'rssm/kl_sensor_nats': mean(gaussian_kl(q, p)),
                'rssm/kl_view_nats': mean(gaussian_kl(q_star, q)),
                'rssm/posterior_std': mean(q.std.mean(-1)),
                'rssm/privileged_std': mean(q_star.std.mean(-1)),
                'rssm/prior_std': mean(p.std.mean(-1)),
                'rssm/observed_pairs': has_target.sum(),
            }
        return errors, diagnostics
