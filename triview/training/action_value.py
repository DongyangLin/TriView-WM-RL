"""Detached sensor action-value supervision from real prefixes and paired WM rollouts."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from triview.rssm.model import Belief
from triview.rssm.safety import closed_loop, replay_history
from triview.rssm.vision import start_vision
from .policy import SonicPreview
from triview.rssm.reconstruction import horizontal_speed
from .compact_trainer import CompactStart, valid_prefix_returns
from .distributed import average_gradients, sample_weighted_loss
from .physical_rollout import actor_rollout, initial_belief
from .response import directions
from .reward_groups import smoothness
from .segmented import global_sum
from .state import unflatten_state
from .trainer import ImaginedUpdateConfig


@dataclass(frozen=True)
class Costs:
    weights: tuple
    threshold: float
    energy: float

    @classmethod
    def from_metadata(cls, meta):
        return cls(tuple(meta["smoothness_weights"]), meta["slow_threshold"], meta["control_cost_coef"])

    def gate(self, sensor, belief):
        obs = sensor.proprio(belief.memory)
        return horizontal_speed(obs[..., :3], obs[..., -3:]) < self.threshold

    def analytic(self, action, base, previous, anchor, slow):
        residual = action - base
        return smoothness(
            action, residual, previous, anchor, slow, self.weights
        ) - self.energy * residual.square().sum(-1)


def successor(sensor, belief, action):
    h = sensor.advance(belief, action)
    return Belief(h, sensor.prior(h).mean)


def score(sensor, belief, command, action, costs, history):
    return sensor.value(belief, action, successor(sensor, belief, action), command) + costs.analytic(
        action, *history
    )


class LabelScale:
    """Pool sums of squares globally. Only nonempty batches contribute to calibration."""

    def __init__(self):
        self.batches = 0
        self.count = 0
        self.square = 0.0

    def update(self, labels, mask):
        total, square = global_sum(
            torch.stack((mask.sum(), torch.where(mask, labels.square(), 0.0).sum()))
        ).tolist()
        if not total:
            return None
        if self.batches < 100:
            self.batches += 1
            self.count += int(total)
            self.square += square
        return max(0.001, (self.square / self.count) ** 0.5)


def regression(error, mask, scale):
    e = torch.where(mask, error, 0.0) / scale
    loss = F.smooth_l1_loss(e, torch.zeros_like(e), reduction="sum") / mask.sum().clamp_min(1)
    return sample_weighted_loss(loss, mask.sum())


def paired_return(trajectory, gamma=0.99):
    reward, terminal, values, valid, timeout = trajectory
    result = valid_prefix_returns(reward, terminal, values, valid, timeout, gamma, 1.0)[0]
    complete = valid[-1] | (valid & ((terminal >= 0.5) | timeout)).any(0)
    return result, complete & torch.isfinite(result)


@torch.no_grad()
def pair_labels(runner, sample, prefix, belief, eligible):
    ids = eligible.nonzero().flatten()[:32]
    if not len(ids):
        return None

    def take(name):
        return sample[name][ids]

    state = unflatten_state(take("state"))
    xi = take("physics")
    refs = runner.adapter.reference_cache.contexts(
        runner.layout,
        take("reference_id"),
        take("reference_origin"),
        take("context"),
        32,
        runner.adapter.foot_ref_ids,
    )
    b = type(belief)(*(x[ids] for x in belief))
    local = tuple(x[ids] for x in prefix)
    history = replay_history(local)
    perturb = 0.01 * directions(len(ids), runner.value_rng, ids.device)
    graph = runner.value_training.graph if len(ids) == 32 else None
    inputs = (*state, take("memory"), history, xi, take("residual_velocity"), *b, *local, refs)

    def evaluate(*args):
        return paired_rollout(runner, type(b), *args)

    def run(delta):
        # Keep the same GEMM shapes as the reference. Even a few ULPs at the
        # first action can change contact and flip a signed H=32 label. Short
        # batches run at their actual width, without contaminating graph storage.
        with torch.random.fork_rng(devices=[ids.device] if ids.is_cuda else []):
            if graph is None:
                return evaluate(*inputs, delta)
            return tuple(x.clone() for x in graph(evaluate, *inputs, delta))

    pos, ok, command, base, action = run(perturb)
    neg, good, *_ = run(-perturb)
    return ids, command, base, action, perturb, pos - neg, ok & good


def paired_rollout(runner, belief_type, *inputs):
    from .state import PhysicalState

    state = PhysicalState(*inputs[:6])
    memory, history, xi, velocity = inputs[6:10]
    belief = belief_type(*inputs[10:13])
    prefix = inputs[13:-2]
    refs, delta = inputs[-2:]
    # Only the endpoint scan is used. Invalid first transitions are masked out.
    start = CompactStart(state, xi.new_zeros(len(xi), 1, 16, 16), memory, history, xi,
                         sensor_prefix=prefix, residual_velocity=velocity)
    cfg = ImaginedUpdateConfig(control_cost_coef=runner.config.real_residual_coef,
                               imagination_guard=runner.config.imagination_guard)
    return actor_rollout(
        runner.model, runner.task, runner.policy, runner.bootstrap_critic, runner._provider(physics=xi),
        start, refs, cfg, torch.zeros_like(delta), 0., intervention=delta, start_belief=belief, paired=True,
        safety=(getattr(runner.config, "v15", False) or getattr(runner.config, "v16", False)),
    )


@torch.no_grad()
def safety_endpoint(runner, obs, prefix, command, action):
    model, policy = runner.model, runner.policy
    preview = SonicPreview(policy.base, replay_history(prefix), command, model.config.frame_skip)
    return closed_loop(model.sensor, policy.actor, model.depth, obs, start_vision(prefix), preview, action).endpoint()


class ValueTraining:
    def __init__(self, *, graph=False, pool=None):
        from .dynamics_graph import LocalGraph
        self.graph = LocalGraph(pool) if graph else None
        self.absolute, self.difference = LabelScale(), LabelScale()

    def state_dict(self):
        return dict(absolute=vars(self.absolute).copy(), difference=vars(self.difference).copy())

    def load_state_dict(self, state):
        for key in ("absolute", "difference"):
            vars(getattr(self, key)).update(state[key])

    def update(self, runner, real, samples, paired):
        safety = getattr(runner.model.config, "online_rollout_steps", 0) == 4
        if safety:
            target, valid = samples["safety"]
        else:
            _, target, valid = real
        replay, sensor = runner.replay, runner.model.sensor
        costs = Costs.from_metadata(runner.metadata)
        start, env = samples["starts"], samples["envs"]
        idx = replay._index(start, env)
        keys = (
            "task_command",
            "action",
            "control",
            "memory",
            "base_action",
            "wm_update_id",
            "corrected_residual",
            "state",
            "physics",
            "reference_id",
            "reference_origin",
            "context",
            "residual_velocity",
            "episode_step",
        )
        data = {k: replay.data[k][idx].to(start.device) for k in keys}
        for key, x in data.items():
            if x.is_floating_point():
                data[key] = torch.where(valid.view(-1, *([1] * (x.ndim - 1))), x, 0.0)
        with torch.no_grad():
            prefix, _ = replay.filter_prefix(start, env, start.device)
            obs = initial_belief(sensor, prefix)
            b = Belief(*obs[:2])
            slow = costs.gate(sensor, b)
            action = data["action"]
            base = action - data["control"]
            mem = runner.layout.memory(data["memory"])
            history = (mem["previous_action"], mem["previous_residual"], slow)
            if safety:
                valid = valid & (prefix[2][:, -1] >= data["episode_step"].clamp_max(9))
                label = target
            else:
                label = target - costs.analytic(action, base, *history)
            valid = valid & torch.isfinite(label)
            scale = self.absolute.update(label, valid)
            if scale is None:
                return {}
            if safety:
                following = safety_endpoint(runner, obs, prefix, data["task_command"], action)
            else:
                following = successor(sensor, b, action)
            pairs = None
            if paired:
                eligible = valid & (prefix[2][:, -1] >= data["episode_step"].clamp_max(9))
                pairs = pair_labels(runner, data, prefix, obs, eligible)

        def mean(x, mask=valid):
            return torch.where(mask, x, 0.0).sum() / mask.sum().clamp_min(1)

        opt = runner.optimizers["action_value"]
        opt.zero_grad(set_to_none=True)
        u = sensor.value(b, action, following) if safety else sensor.value(b, action, following, data["task_command"])
        error = u - label
        loss = regression(error, valid, scale)
        metrics = dict(
            samples=valid.sum(),
            scale=scale,
            u_mae=mean(error.abs()),
            q_bias=mean(error),
            base_error=mean((base - data["base_action"]).abs().mean(-1)),
            age=mean(runner.wm_update_id - data["wm_update_id"]),
            exploration=mean((data["control"] - data["corrected_residual"]).abs().mean(-1)),
        )
        noise = (data["control"] - data["corrected_residual"]).abs().mean(-1)
        for key, group in (
            ("slow", samples["slow"]),
            ("fast", ~samples["slow"]),
            ("recent", runner.wm_update_id - data["wm_update_id"] < 400),
            ("high_noise", noise > 0.1),
        ):
            mask = valid & group
            metrics[key + "/count"] = mask.sum()
            metrics[key + "/gate_error"] = mean((slow != samples["slow"]).float(), mask)
            metrics[key + "/q_bias"] = mean(error, mask)
            metrics[key + ("/safe_return" if safety else "/net_return")] = mean(target, mask)
        if paired:
            if pairs is not None:
                ids, cmd, original, a, delta, diff, ok = pairs
                local = Belief(*(x[ids] for x in b))
                if safety:
                    views = type(obs)(*(x[ids] for x in obs))
                    local_prefix = tuple(x[ids] for x in prefix)
                    plus, minus = (
                        sensor.value(local, x, safety_endpoint(runner, views, local_prefix, cmd, x))
                        for x in (a + delta, a - delta)
                    )
                else:
                    hist = (original, *(x[ids] for x in history))
                    with torch.no_grad():
                        successors = [successor(sensor, local, x) for x in (a + delta, a - delta)]
                    plus, minus = (
                        sensor.value(local, x, y, cmd) + costs.analytic(x, *hist)
                        for x, y in zip((a + delta, a - delta), successors)
                    )
                estimate = plus - minus
            else:
                diff, ok, estimate = target[:0], valid[:0], u[:0]
            unit = self.difference.update(diff, ok)
            if unit is not None:
                loss = loss + regression(estimate - diff, ok, unit)
                metrics.update(
                    pair_count=ok.sum(),
                    delta_scale=unit,
                    delta_mae=mean((estimate - diff).abs(), ok),
                    agreement=mean((estimate * diff > 0).float(), ok & (diff.abs() > 1.0e-5)),
                )
        loss.backward()
        average_gradients(sensor.value.parameters())
        norm = torch.nn.utils.clip_grad_norm_(sensor.value.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        metrics.update(loss=loss, grad_norm=norm)
        return {
            "action_value/" + k: float(x.detach() if torch.is_tensor(x) else x) for k, x in metrics.items()
        }
