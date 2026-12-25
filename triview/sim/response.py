"""Collect and validate isolated Newton responses before admitting training labels."""

import time

import torch

from triview.training.response import GROUPS, WIDTHS, PairReplay, calibrate, directions
from triview.training.state import (
    PhysicalState,
    flatten_state,
    select_lanes,
    state_is_valid,
    unflatten_state,
    velocity_increment,
)
from .backend.branches import NewtonBranches
from .backend.numerics import STATE_ABS_LIMIT


def split_states(state):
    return tuple(PhysicalState(*fields) for fields in zip(*(x.chunk(2) for x in state)))


def rms(x):
    return torch.stack([v.square().mean(-1).sqrt() for v in x.split(WIDTHS, -1)], -1)


def increments(start, plus, minus):
    valid = state_is_valid(start) & state_is_valid(plus) & state_is_valid(minus)

    def safe(state):
        return PhysicalState(*(select_lanes(valid, x, 0.0) for x in state))

    start = safe(start)
    a = velocity_increment(start, safe(plus), start.rotation)
    b = velocity_increment(start, safe(minus), start.rotation)
    return a - b, valid


class ResponseCollector:
    def __init__(self, runner):
        self.env = env = runner.env
        self.layout = runner.layout
        self.replay = PairReplay(env.device, torch.initial_seed() + 7907)
        self.count = min(64, env.num_envs // 4 * 4)
        if self.count < 4 or env.sonic_only is None:
            raise ValueError("Paired training needs both SONIC and ordinary environments")
        self.version = runner.metadata["runner_version"]
        self.epsilon = runner.config.response_epsilon
        self.scene = runner.adapter.scene_fingerprint
        self.scales = self.noise = None
        self.metrics = {}
        self.branch = None
        self.contract = dict(
            interval=8,
            starts=self.count,
            slots=self.count * 2,
            capacity=1024,
            samples=8,
            sonic_fraction=0.25,
            unit="final_action",
            epsilon=self.epsilon,
            weight=runner.config.response_coef,
            scales=None,
            repeat_rms=None,
        )

        if self.version == 16:
            self.contract.update(identify_batches=8, directions="random")
        if runner.config.external_contact:
            self.contract["group_hash"] = runner.metadata["group_hash"]
        if runner.config.dual_response:
            self.contract["sensor"] = "posterior_prior_mean_v1"

    def state_dict(self):
        return dict(scene=self.scene, replay=self.replay.state_dict())

    def restore(self, state, metadata):
        if state["scene"] != self.scene:
            raise ValueError("Response terrain changed")
        self.replay.load_state_dict(state["replay"])
        for name, key in (("scales", "scales"), ("noise", "repeat_rms")):
            value = metadata[key]
            if value is not None:
                setattr(self, name, torch.tensor(value, device=self.env.device))
                self.contract[key] = value

    def select(self, eligible):
        # Independent, without replacement. Deficient groups contribute masked padding.
        scores = torch.rand(len(eligible), device=eligible.device, generator=self.replay.generator)
        sonic = self.env.sonic_only
        ids = []
        for mask, n in ((sonic, self.count // 4), (~sonic, self.count * 3 // 4)):
            ids.append((scores + eligible.float() + 2 * mask.float()).topk(n).indices)
        return torch.cat(ids)

    @torch.no_grad()
    def begin(self, runner, snapshot, action, depth):
        self.replay.steps += 1
        if self.replay.steps % self.contract["interval"]:
            return None
        if self.scene != runner.adapter.scene_fingerprint:
            raise ValueError("Terrain changed during response collection")
        tick = time.perf_counter()
        if self.branch is None:
            with torch.random.fork_rng(devices=[self.env.device]):
                self.branch = NewtonBranches(self.env, self.count * 2)
        eligible = snapshot.valid & (torch.isfinite(action) & (action.abs() < STATE_ABS_LIMIT - 0.05)).all(-1)
        ids = self.select(eligible)
        valid = eligible[ids]
        center = select_lanes(valid, action[ids], 0.0)
        start = unflatten_state(snapshot.state[ids].clone())
        direction = directions(len(ids), self.replay.generator, self.env.device)
        terrain = self.env.native_scene.terrain
        pairs = dict(
            state=flatten_state(start),
            previous_action=self.layout.memory(snapshot.memory)["previous_action"][ids],
            xi=snapshot.physics[ids],
            env=ids,
            episode=runner.collector.episode_ids[ids],
            terrain=terrain.terrain_types[ids],
            level=terrain.terrain_levels[ids],
            step=torch.full_like(ids, self.replay.steps),
            sonic=self.env.sonic_only[ids],
            direction=direction,
            epsilon=torch.full_like(center[:, 0], self.epsilon),
        )
        if runner.config.dual_response:
            # Save the actual information available before action t. Re-encode with
            # current weights, even after the source episode has left the main replay.
            pairs.update(sensor_h=runner.sensor_memory[ids], sensor_frame=runner.history[ids, -1],
                         sensor_depth=depth[ids])
        # Test both copies against the live transition, including contacts.
        # A first-step solver warm-up may differ even if copies agree.
        twin_ids = ids.repeat(2)
        zero, events, targets = self.branch.step(twin_ids, center.repeat(2, 1))
        if self.version >= 14:
            self.twin_impulses = self.branch.groups.value.clone()
        a, b = split_states(zero)
        repeat, ok = increments(start, a, b)
        valid &= ok
        candidates = {}
        for eps in (0.01, 0.03, 0.05) if self.scales is None else (self.epsilon,):
            plus, minus = center + eps * direction, center - eps * direction
            controls = torch.cat((plus, minus))
            result, hits, pd = self.branch.step(twin_ids, controls)
            diff, finite = increments(start, *split_states(result))
            expected = self.env.default_position[twin_ids] + self.env.action_scale * controls
            finite &= (pd == expected).all(-1).view(2, -1).all(0)
            switch = (hits[: len(ids)] != hits[len(ids) :]).flatten(1).any(-1)
            candidates[eps] = diff, finite, switch
            if eps == self.epsilon:
                if self.version >= 14:
                    regions = runner.model.dynamics.impulses.geometry.regions
                    force = self.branch.wrench.index_select(1, regions)[:, :, 3, 6:8]
                    pairs["impulses"] = torch.stack(self.branch.groups.value.chunk(2), 1)
                    pairs["normal_xy"] = torch.stack(force.chunk(2), 1)
                pairs.update(
                    plus=plus,
                    minus=minus,
                    target=diff,
                    switched=switch,
                    saturated=self.branch.saturated.view(2, -1).any(0),
                )
        elapsed = time.perf_counter() - tick
        self.metrics.update(
            ineligible=int((~eligible[ids]).sum()), bad_branch=int((~candidates[self.epsilon][1]).sum())
        )
        return pairs, valid, center, a, b, repeat, events, targets, candidates, elapsed

    @torch.no_grad()
    def finish(self, runner, pending, after):
        import warp as wp

        pairs, valid, center, a, b, repeat, events, targets, candidates, elapsed = pending
        tick = time.perf_counter()
        ids = pairs["env"]
        truth = unflatten_state(after.state[ids])
        start = unflatten_state(pairs["state"])
        live = self.env.sim.physics_manager.backend.control
        target = wp.to_torch(live.joint_target_q).view(self.env.num_envs, -1)[ids, -29:][
            :, self.branch.public
        ]
        pd_error = (targets - target.repeat(2, 1)).abs().view(2, len(ids), -1).amax((0, 2))
        matches = (self.layout.memory(after.memory)["previous_action"][ids] == center).all(-1)
        contacts = self.env.wrench_recorder.value[ids, ..., :3].norm(dim=-1) > 1.0
        disagreement = (events != contacts.repeat(2, 1, 1)).view(2, len(ids), -1).any((0, 2))
        error = torch.maximum(rms(increments(start, a, truth)[0]), rms(increments(start, b, truth)[0]))
        pose = torch.stack(
            [
                (x - y).abs().flatten(1).amax(-1)
                for s in (a, b)
                for x, y in zip(
                    (s.position, s.rotation, s.joint_position),
                    (truth.position, truth.rotation, truth.joint_position),
                )
            ]
        ).amax(0)
        accepted = valid & after.valid[ids] & matches & (pd_error < 1.0e-6) & ~disagreement & (pose < 0.001)
        accepted &= (error < error.new_tensor([0.002, 0.01, 0.03])).all(-1)
        self.metrics.update(
            center_rejected=int((valid & ~accepted).sum()),
            contact_disagreement=float(disagreement.float().mean()),
            pd_max=float(pd_error.max()),
            pose_max=float(pose.max()),
            fallback=int((~matches).sum()),
        )
        if self.scales is None:
            for eps, (diff, finite, switch) in candidates.items():
                scales, noise = calibrate(diff, repeat, accepted & finite)
                self.metrics[f"epsilon_{eps}/switch_rate"] = float(switch.float().mean())
                for key, value in zip(GROUPS, scales):
                    self.metrics[f"epsilon_{eps}/{key}_rms"] = float(value)
                if eps == self.epsilon:
                    self.scales, self.noise = scales, noise
            if (self.scales <= 5 * self.noise.clamp_min(1.0e-5)).any():
                raise RuntimeError("Newton response too close to repeated-action error")
            self.contract.update(scales=self.scales.tolist(), repeat_rms=self.noise.tolist())
            print(f"[v1.{self.version}-response]", self.contract, flush=True)
        reliable = (error < 0.1 * self.scales).all(-1)
        pairs["valid"] = accepted & reliable & candidates[self.epsilon][1]
        if self.version >= 14:
            recorder = self.env.wrench_recorder.groups
            recorder.check()
            self.branch.groups.check()
            u, v = self.twin_impulses.chunk(2)
            live_error = (u - recorder.value[ids]).abs().amax(-1)
            repeated = (u - v).abs().amax(-1)
            self.metrics.update(impulse_repeat_max=float(repeated.max()), impulse_live_max=float(live_error.max()))
            # No extra rejection for noisy but valid solver copies. Use the calibrated centre filter.
            pairs["impulse_valid"] = torch.isfinite(repeated) & torch.isfinite(live_error)
        if self.version == 16:
            pairs["next_dq"] = truth.joint_velocity
        self.replay.add(pairs)
        if self.version == 16 and self.replay.steps <= self.contract["interval"] * self.contract["identify_batches"]:
            from triview.training.response import identify_mobility, identify_relaxation
            fit = identify_mobility(self.replay.data)
            decay = identify_relaxation(self.replay.data, fit)
            dynamics = runner.model.dynamics
            dynamics.mobility.copy_(fit)
            dynamics.joint_decay.copy_(decay)
            self.metrics.update(mobility_norm=float(fit.norm()), joint_decay=float(decay))
        for i, key in enumerate(GROUPS):
            self.metrics[key + "_scale"] = float(self.scales[i])
            self.metrics[key + "_repeat_rms"] = float(self.noise[i])
            for p in (0.5, 0.95):
                self.metrics[f"{key}_center_p{int(p*100)}"] = float(error[:, i].quantile(p))
        near = rms(pairs["target"]) <= 5 * self.noise.clamp_min(1.0e-5)
        for key, value in zip(GROUPS, near.float().mean(0)):
            self.metrics[key + "_near_zero"] = float(value)
        self.metrics.update(
            accepted=int(pairs["valid"].sum()),
            unreliable_center=int((accepted & ~reliable).sum()),
            invalid_live=int((~after.valid[ids]).sum()),
            total=self.count,
            rejected_rate=float((~pairs["valid"]).float().mean()),
            saturation_rate=float(pairs["saturated"].float().mean()),
            switch_rate=float(pairs["switched"].float().mean()),
            seconds=elapsed + time.perf_counter() - tick,
        )

    def drain(self):
        metrics, self.metrics = self.metrics, {}
        return {"pairs/" + k: v for k, v in metrics.items()}
