"""Single Q interventions. Keep paired Newton returns separate from the training targets."""

import numpy as np
import torch

from scripts.diagnostics.reward_direction import NewtonFork, Probe, agreement, difference, paired_mask
from triview.evaluation.value_step import derivative, improve, proposed_delta
from triview.training.action_value import Costs, score
from triview.training.response import directions


class ValueProbe(Probe):
    def record(self, runner, t, cache, action, delay, live, source):
        if not runner.config.single_frame:
            return
        from triview.rssm import vision
        from triview.rssm.reconstruction import proprio_truth
        from triview.training.state import unflatten_state

        if t == self.at:
            self.history, self.camera = cache[2], vision.Vision(cache[5], torch.full_like(delay, t % 2).long(), delay)
            self.frames = []
            self.fall = torch.zeros_like(live)
            self.truncated = torch.zeros_like(live)
            self.triggered = {}
        truth = proprio_truth(unflatten_state(source.state), runner.task.physics.defaults(source.physics))
        visual = runner.model.sensor.encode(vision.visible(cache[5], delay))
        self.frames.append((truth, cache[1], visual, cache[3], action, live & source.valid))

    def outcome(self, runner, use, terminated, timeout, source, components):
        from triview.training.reward_contract import REWARD_DEPENDENCIES
        from triview.training.reward_groups import GROUPS
        clip = runner.layout.context(source.context)["motion_completed"][:, 0].bool()
        self.truncated |= use & timeout & ~(terminated | clip) & (len(self.rows) < 32)
        self.fall |= use & runner.env.termination_manager.last_terms["bad_orientation"]
        for name in GROUPS["interaction"] + GROUPS["stability"]:
            if any("reference" in dep for dep in REWARD_DEPENDENCIES[name]):
                hit = use & (components[:, runner.layout.reward_names.index(name)] != 0)
                self.triggered[name] = self.triggered.get(name, False) | hit

    def observe(self, runner, use, reward, components, residual, terminal, invalid):
        super().observe(runner, use, reward, components, residual, terminal, invalid)
        flags = runner.adapter.v1_targets["body_contact"][..., 0].bool()
        support = flags.index_select(1, runner.model.feet)
        if len(self.rows) == 1:
            self.switched = torch.zeros_like(use)
        elif len(self.rows) <= 8:
            self.switched |= use & (support != self.previous_support).any(-1)
        self.previous_support = support


def clustered(gains, use, motions, draws=10000):
    """All horizons share resampled motion IDs. Preserve episode weighting."""
    rows = gains[use].double().cpu().numpy()
    _, idx = np.unique(motions[use].cpu().numpy(), return_inverse=True)
    if not len(rows):
        return {}
    count = np.bincount(idx)
    sums = np.stack([np.bincount(idx, weights=x) for x in rows.T], 1)
    rng = np.random.default_rng(42)
    pieces = []
    for i in range(0, draws, 128):
        sample = rng.integers(len(count), size=(min(128, draws - i), len(count)))
        pieces.append(sums[sample].sum(1) / count[sample].sum(1, keepdims=True))
    low, high = np.quantile(np.concatenate(pieces), [0.025, 0.975], axis=0)
    return {
        f"h{h}": dict(
            n=len(rows),
            mean=float(x.mean()),
            median=float(np.median(x)),
            win=float((x > 0).mean()),
            low=float(low[j]),
            high=float(high[j]),
        )
        for j, (h, x) in enumerate(zip((1, 8, 16, 32), rows.T))
    }


@torch.no_grad()
def audit(runner, episode, seed, reference):
    sensor = runner.model.sensor
    costs = Costs.from_metadata(runner.metadata)
    safety = runner.config.single_frame
    if safety:
        from triview.evaluation.value_step import safety_derivative
        from triview.rssm.decoders import VisualBelief
        from triview.rssm.safety import Adapter, Snapshot
        from triview.training.policy import SonicPreview

        adapter = Adapter(sensor, runner.policy.actor, runner.model.depth, costs)
    report = dict(reference=reference)
    for at in (0, 16):
        fork = NewtonFork()

        def run(delta=None):
            probe = ValueProbe(at, delta, fork)
            initial, _ = episode(runner, "none", at + 32, seed, reward_probe=probe)
            probe.terrain = runner.layout.context(initial[-1])["terrain"][:, 1:].argmax(-1)
            returns = probe.returns()
            probe.net = returns[:, :, 5]
            if safety:
                probe.invalid |= probe.truncated
                probe.safe = returns[:, :, 1:3].sum(-1)
                probe.net = probe.safe
            return probe

        center, repeat = run(), run()
        base = center.action
        memory = runner.layout.memory(center.memory)
        slow = costs.gate(sensor, center.belief)
        history = (center.base, memory["previous_action"], center.anchor, slow)
        args = (sensor, center.belief, center.command)
        reset = torch.full_like(center.live, at == 0)
        if safety:
            obs = VisualBelief(*center.belief, center.frames[0][2])
            snapshot = Snapshot(obs, center.camera, base, *history[:3], reset)
            preview = SonicPreview(runner.policy.base, center.history, center.command, runner.model.config.frame_skip)
            q, path, g = safety_derivative(adapter, snapshot, preview)
            new, _, _, metrics = adapter.select(snapshot, preview, reference)

            def predict(action):
                return adapter.score(snapshot, preview, action)[0]

            def actual(probe):
                probe.net = probe.safe + costs.analytic(probe.action + (0. if probe.delta is None else probe.delta),
                                                       *history)[:, None]
            actual(center)
            actual(repeat)
        else:
            q, g = derivative(*args, base, costs, history)
            new, metrics = improve(*args, base, costs, history, reset, reference)

            def predict(action):
                return score(*args, action, costs, history)
        accepted = metrics[:, 0].bool()
        random = directions(
            len(base), torch.Generator(device=base.device).manual_seed(seed + at + 872), base.device
        )
        unit = proposed_delta(g, reference, fixed=True)
        valid = paired_mask(center, repeat) & torch.isfinite(q) & torch.isfinite(g).all(-1)
        noise = repeat.net - center.net
        row = report[f"t{at}"] = dict(
            valid=int(valid.sum()),
            accepted_count=int((valid & accepted).sum()),
            acceptance=float((valid & accepted).sum() / valid.sum().clamp_min(1)),
            proposed_gain=difference(metrics[:, 1],valid & accepted),
            correction_rms=difference(metrics[:, 2],valid),
            repeat=difference(noise[:, 3], valid),
            q_minus_h32=difference(q - center.net[:, 3], valid),
        )
        if safety:
            from scripts.diagnostics.safety_v15 import prediction_errors
            row["prediction"] = prediction_errors(sensor, adapter.depth, snapshot, path, center.frames)
            flat = center.terrain == runner.task.physics_rewards.terrain_names.index("flat")
            strata = dict(flat=flat, obstacle=~flat, fall=center.fall, task_failure=center.failed & ~center.fall,
                          **center.triggered)
            row["safety_error"] = {name: difference(q - center.net[:, 3], valid & mask)
                                   for name, mask in strata.items()}
        for key, delta in (("random", 0.01 * random), ("gradient", unit), ("accepted", new - base)):
            if key == "accepted" and not accepted.any():
                continue
            plus = run(delta)
            minus = run(-delta) if key != "accepted" else center
            keep = valid & paired_mask(center, plus) & paired_mask(center, minus) & (delta.abs().sum(-1) > 0)
            if safety:
                actual(plus)
                actual(minus)
            tokens = []
            if safety:
                handle = runner.policy.base.quantizer.register_forward_hook(
                    lambda module, inputs, output: tokens.append(output[0].detach()))
            try:
                pred = predict(base + delta) - (predict(base - delta) if key != "accepted" else q)
            finally:
                if safety:
                    handle.remove()
            gains = plus.net - center.net
            diff = plus.net - minus.net
            sub = row[key] = dict(plus_zero=clustered(gains, keep, center.reference[:, 1]))
            if key != "accepted":
                sub["plus_minus"] = clustered(diff, keep, center.reference[:, 1])
                sub["minus_zero"] = clustered(minus.net - center.net, keep, center.reference[:, 1])
            for j, h in enumerate((1, 8, 16, 32)):
                floor = max(1.0e-5, float(noise[valid, j].abs().quantile(0.95))) if valid.any() else 1.0e-5
                sub[f"sign_h{h}"] = agreement(pred, diff[:, j], keep, floor)
            if safety:
                sub["strata"] = {name: agreement(pred, diff[:, 3], keep & mask, floor)
                                 for name, mask in strata.items()}
                if key != "accepted" and keep.any():
                    pos, neg = torch.stack(tokens, 1).chunk(2, 1)
                    sub["fsq_crossing"] = float((pos[keep] != neg[keep]).float().mean())
                    sub["surrogate_direction"] = agreement((g * delta).sum(-1), diff[:, 3], keep, floor)
                sub["tracking_gain"] = difference(plus.returns()[:, 3, 0] - minus.returns()[:, 3, 0], keep)
                sub["fall_change"] = difference(plus.fall.float() - minus.fall.float(), keep)
            sub["delta_error_h32"] = difference(pred - diff[:, 3], keep)
            if key != "accepted":
                sub["model_fd_error"] = difference(pred - 2 * (g * delta).sum(-1), keep)
            for name, group in (
                ("support_switch", center.switched),
                ("stable_support", ~center.switched),
                ("slow", slow),
                ("fast", ~slow),
            ):
                sub[name] = difference(gains[:, 3], keep & group)
            for i, name in enumerate(runner.task.physics_rewards.terrain_names):
                if "stair" in name or "slope" in name:
                    sub[name] = difference(gains[:, 3], keep & (center.terrain == i))
    return report
