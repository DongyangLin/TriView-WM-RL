"""Single Q interventions. Keep paired Newton returns separate from the training targets."""

import numpy as np
import torch

from scripts.diagnostics.reward_direction import NewtonFork, Probe, agreement, difference, paired_mask
from triview.evaluation.value_step import derivative, improve, proposed_delta
from triview.training.action_value import Costs, score
from triview.training.response import directions


class ValueProbe(Probe):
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
    report = dict(reference=reference)
    for at in (0, 16):
        fork = NewtonFork()

        def run(delta=None):
            probe = ValueProbe(at, delta, fork)
            initial, _ = episode(runner, "none", at + 32, seed, reward_probe=probe)
            probe.terrain = runner.layout.context(initial[-1])["terrain"][:, 1:].argmax(-1)
            probe.net = probe.returns()[:, :, 5]
            return probe

        center, repeat = run(), run()
        base = center.action
        memory = runner.layout.memory(center.memory)
        slow = costs.gate(sensor, center.belief)
        history = (center.base, memory["previous_action"], center.anchor, slow)
        args = (sensor, center.belief, center.command)
        q, g = derivative(*args, base, costs, history)
        reset = torch.full_like(center.live, at == 0)
        new, metrics = improve(*args, base, costs, history, reset, reference)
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
        for key, delta in (("random", 0.01 * random), ("gradient", unit), ("accepted", new - base)):
            if key == "accepted" and not accepted.any():
                continue
            plus = run(delta)
            minus = run(-delta) if key != "accepted" else center
            keep = valid & paired_mask(center, plus) & paired_mask(center, minus) & (delta.abs().sum(-1) > 0)
            pred = score(*args, base + delta, costs, history)
            pred = pred - (score(*args, base - delta, costs, history) if key != "accepted" else q)
            gains = plus.net - center.net
            diff = plus.net - minus.net
            sub = row[key] = dict(plus_zero=clustered(gains, keep, center.reference[:, 1]))
            if key != "accepted":
                sub["plus_minus"] = clustered(diff, keep, center.reference[:, 1])
                sub["minus_zero"] = clustered(minus.net - center.net, keep, center.reference[:, 1])
            for j, h in enumerate((1, 8, 16, 32)):
                floor = max(1.0e-5, float(noise[valid, j].abs().quantile(0.95))) if valid.any() else 1.0e-5
                sub[f"sign_h{h}"] = agreement(pred, diff[:, j], keep, floor)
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
