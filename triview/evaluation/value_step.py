"""Optional v1.12–v1.15 action-only PyTorch correction with a fixed replay calibration."""

import math
from dataclasses import asdict

import torch
from torch import nn

from triview.rssm.model import Belief
from triview.training.action_value import Costs, score


@torch.inference_mode(False)
@torch.enable_grad()
def derivative(sensor, belief, command, action, costs, history):
    # Handles controller calls made under an outer inference_mode as well.
    def leaf(x):
        return x.clone() if x.is_inference() else x.detach()

    a = leaf(action).requires_grad_()
    q = score(sensor, Belief(*map(leaf, belief)), leaf(command), a, costs, tuple(map(leaf, history)))
    return q.detach(), torch.autograd.grad(q.sum(), a)[0]


def proposed_delta(g, reference, *, fixed=False, limit=0.01):
    rms = g.float().square().mean(-1, keepdim=True).sqrt()
    denom = rms if fixed else rms.clamp_min(reference)
    valid = (rms > 1.0e-8) & torch.isfinite(rms)
    if not math.isfinite(reference) or reference <= 1.0e-8:
        return torch.zeros_like(g)
    return torch.where(valid, limit * (g / denom.clamp_min(1.0e-8)), 0.0)


@torch.no_grad()
def improve(sensor, belief, command, action, costs, history, reset, reference, *, fixed=False, check=True):
    before, grad = derivative(sensor, belief, command, action, costs, history)
    delta = proposed_delta(grad, reference, fixed=fixed)
    after = score(sensor, belief, command, action + delta, costs, history)
    gain = after - before
    ok = ~reset & torch.isfinite(gain) & (delta.abs().sum(-1) > 0)
    if check:
        ok &= gain > 0
    applied = torch.where(ok[:, None], delta, 0.0)
    metrics = torch.stack((ok.float(), torch.where(ok, gain, 0.0), applied.square().mean(-1).sqrt()), -1)
    return action + applied, metrics


class ValueController(nn.Module):
    def __init__(self, controller, costs, reference, *, fixed=False, check=True):
        super().__init__()
        self.controller = controller.requires_grad_(False).eval()
        self.costs, self.reference = costs, float(reference)
        self.fixed, self.check = fixed, check

    @property
    def sensor(self):
        return self.controller.sensor

    def initial(self, n):
        return self.controller.initial(n)

    def settings(self):
        return dict(
            policy_action="sensor_value_ascent",
            value_ref=self.reference,
            value_rms_limit=0.01,
            value_fixed=self.fixed,
            value_check=self.check,
            value_costs=str(asdict(self.costs)),
            value_gate="sensor_horizontal_speed",
            value_calibration="ordinary_replay_p90_seed1242",
        )

    @torch.no_grad()
    def forward(
        self, h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay
    ):
        action, *cache = self.controller(
            h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay
        )
        belief = Belief(*cache[:2])
        fixed = (cache[3], executed, cache[4], self.costs.gate(self.sensor, belief))
        updated, self.metrics = improve(
            self.sensor,
            belief,
            reference,
            action,
            self.costs,
            fixed,
            reset,
            self.reference,
            fixed=self.fixed,
            check=self.check,
        )
        return (updated, *cache)


@torch.no_grad()
def calibrate(saved, controller, limit=1024):
    """Deterministic sample of ordinary replay, disjoint from Newton test episodes."""
    from triview.rssm.replay import DepthReplay
    from triview.training.compact_contract import CompactLayout
    from triview.training.compact_replay import CompactReplayConfig

    meta = saved["metadata"]
    if meta["runner_version"] not in (12, 13, 14, 15, 16):
        raise ValueError("Value correction requires a v1.12–v1.15 checkpoint")
    costs = Costs.from_metadata(meta)
    layout = CompactLayout(**meta["layout"])
    state = saved["replay"]
    replay = DepthReplay(
        CompactReplayConfig(**dict(state["config"], device="cpu")), schema_id=state["schema_id"]
    )
    replay.load_state_dict(state)
    depth = getattr(getattr(controller, "adapter", controller), "depth", None)
    return replay_reference(replay, controller.sensor, controller.policy, layout, costs, limit, depth=depth)


@torch.no_grad()
def replay_reference(replay, sensor, policy, layout, costs, limit=1024, *, depth=None):
    from triview.training.physical_rollout import initial_belief
    from triview.rssm.safety import Adapter, Snapshot, replay_history
    from triview.rssm.vision import start_vision
    from triview.training.policy import SonicPreview

    adapter = Adapter(sensor, policy.actor, depth, costs) if getattr(policy, "command_free", False) else None
    device = sensor.scale.device
    data = replay.data
    lanes = replay.group_ids[1]
    times = torch.arange(replay.size, device=lanes.device)
    physical = (times + replay.ptr - replay.size) % replay.config.steps
    rows, col = (
        data["valid"][physical[:, None], lanes] & (data["episode_step"][physical[:, None], lanes] > 0)
    ).nonzero(as_tuple=True)
    draw = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1242))[:limit]
    values = []
    for i in draw.split(128):
        if not len(i):
            continue
        t, e = rows[i], lanes[col[i]]
        index_t = physical[t]
        prefix, _ = replay.filter_prefix(t, e, device)
        obs = initial_belief(sensor, prefix)
        b = Belief(*obs[:2])
        cmd = data["task_command"][index_t, e].to(device)
        mem = layout.memory(data["memory"][index_t, e].to(device))
        history = replay_history(prefix)
        dec = policy(history, cmd, sensor, obs, mem["previous_residual"], None)
        args = (dec.base_action, mem["previous_action"], mem["previous_residual"], costs.gate(sensor, b))
        if adapter is not None:
            snapshot = Snapshot(obs, start_vision(prefix), dec.action, *args[:3], torch.zeros_like(args[-1]))
            preview = SonicPreview(policy.base, history, cmd, policy.actor.config.frame_skip)
            q, path, g = safety_derivative(adapter, snapshot, preview)
            q = torch.where(finite_branch(path), q, float("nan"))
        else:
            q, g = derivative(sensor, b, cmd, dec.action, costs, args)
        rms = g.square().mean(-1).sqrt()
        ok = torch.isfinite(q) & torch.isfinite(rms) & (rms > 1.0e-8)
        ok &= prefix[2][:, -1] >= data["episode_step"][index_t, e].to(device).clamp_max(9)
        values.append(rms[ok])
    return _p90(values)


def _p90(values):
    pool = torch.cat(values) if values else torch.empty(0)
    return float(torch.quantile(pool, .90)) if len(pool) else 0.


@torch.no_grad()
def calibrate_adapter(adapter, samples):
    """Recalibrate with ordinary (snapshot, preview) batches from the replacement base."""
    values = []
    for snapshot, preview in samples:
        q, path, g = safety_derivative(adapter, snapshot, preview)
        rms = g.float().square().mean(-1).sqrt()
        ok = ~snapshot.reset & finite_branch(path) & torch.isfinite(q) & torch.isfinite(rms) & (rms > 1.e-8)
        values.append(rms[ok])
    return _p90(values)


def corrected(saved, controller, *, fixed=False, check=True):
    if saved["metadata"]["runner_version"] in (15, 16):
        if fixed or not check:
            raise ValueError("v1.15 only supports bounded ascent with strict score improvement")
        controller.reference = calibrate(saved, controller)
        return controller
    return ValueController(
        controller,
        Costs.from_metadata(saved["metadata"]),
        calibrate(saved, controller),
        fixed=fixed,
        check=check,
    )


@torch.inference_mode(False)
@torch.enable_grad()
def safety_derivative(adapter, snapshot, preview):
    """Only a0 is a leaf. Fork inside autograd so future feedback stays connected."""
    from torch.utils._pytree import tree_map

    if not getattr(preview, "differentiable", False):
        raise ValueError("Safety ascent requires a differentiable base preview")
    fixed = tree_map(lambda x: x.clone() if x.is_inference() else x.detach(), snapshot)
    a = fixed.action.requires_grad_()
    score0, prediction = adapter.score(fixed, preview, a)
    grad, = torch.autograd.grad(score0.sum(), a)
    return score0.detach(), tree_map(torch.Tensor.detach, prediction), grad


def finite_branch(prediction):
    return torch.stack([torch.isfinite(x).flatten(1).all(-1) for x in prediction]).all(0)


@torch.no_grad()
def select_branch(adapter, snapshot, preview, reference):
    action = snapshot.action
    if reference is None:
        score0, path = adapter.score(snapshot, preview, action)
        return action, score0, path, action.new_zeros(len(action), 3)
    before, path, g = safety_derivative(adapter, snapshot, preview)
    delta = proposed_delta(g, reference)
    after, alternative = adapter.score(snapshot, preview, action + delta)
    gain = after - before
    accept = (~snapshot.reset & torch.isfinite(gain) & (gain > 0) & (delta.abs().sum(-1) > 0)
              & finite_branch(path) & finite_branch(alternative))
    chosen = type(path)(*(torch.where(accept[:, None, None], y, x) for x, y in zip(path, alternative)))
    rms = delta.square().mean(-1).sqrt()
    metrics = torch.stack((accept.float(), torch.where(accept, gain, 0.), torch.where(accept, rms, 0.)), -1)
    return chosen.actions[:, 0], torch.where(accept, after, before), chosen, metrics


class SafetyController(nn.Module):
    """SONIC scheduler. Only the adapter is needed with a different base policy."""

    def __init__(self, adapter, policy):
        super().__init__()
        self.adapter, self.policy = adapter, policy
        self.reference = None
        self.use_graph = True
        self._graph = self._signature = None
        self.requires_grad_(False).eval()

    @property
    def sensor(self):
        return self.adapter.sensor

    def initial(self, n):
        h, z, base, frames = self.adapter.initial(n)
        return h, z, h.new_zeros(n, 10, 93), base, torch.zeros_like(base), frames

    def settings(self):
        return dict(policy_action="sensor_value_ascent" if self.reference is not None else "deterministic_mean",
                    value_layout="safety_q_closed_loop4", online_rollout_steps=4,
                    value_ref=self.reference, value_rms_limit=.01, value_check=True,
                    value_calibration="ordinary_replay_p90_seed1242" if self.reference is not None else "none")

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward(self, h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay):
        args = h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay
        if self.use_graph and h.is_cuda and not torch.cuda.is_current_stream_capturing():
            from torch.utils._pytree import tree_map
            from triview.training.dynamics_graph import LocalGraph

            signature = self.reference, tuple((x.shape, x.device, x.dtype) for x in args)
            if self._signature != signature:
                self._graph, self._signature = LocalGraph(), signature
            # Keep outputs independent of graph-owned storage across cycles and resets.
            result = tree_map(torch.Tensor.clone, self._graph(self._cycle, *args))
        else:
            result = self._cycle(*args)
        output, self.score, self.prediction, self.metrics = result
        return output

    def _cycle(self, h, z, history, base, last, frames, executed, reset, observation, depth, reference, fresh, delay):
        from triview.rssm.safety import current_frame
        from triview.training.policy import SonicPreview

        frame = current_frame(executed, reset, observation)
        history = torch.where(reset[:, None, None], frame[:, None], torch.cat((history[:, 1:], frame[:, None]), 1))
        current = self.policy.base(history, reference)
        snapshot, (h, z, base, frames) = self.adapter(
            h, z, base, frames, executed, reset, observation, depth, current, fresh, delay
        )
        preview = SonicPreview(self.policy.base, history, reference, self.policy.actor.config.frame_skip)
        action, score, prediction, metrics = self.adapter.select(snapshot, preview, self.reference)
        return (action, h, z, history, base, snapshot.anchor, frames), score, prediction, metrics
