"""Per-rank Newton measurements. Ratios use only eligible transitions or episodes."""

import torch
import torch.distributed as dist

from triview.sonic.losses import compute_flat_mask
from triview.training.distributed import active
from triview.training.state import unflatten_state


def residual_statistics(samples):
    """Pool absolute joint values across all valid steps in this collection."""
    values, flat, valid = (torch.cat(part) for part in zip(*samples))
    stats = {}
    for name, mask in (("Flat", valid & flat), ("Rough", valid & ~flat)):
        group = values[mask]
        stats[f"Residual/{name}Samples"] = values.new_tensor(len(group))
        if len(group):
            q = group.new_tensor([.95, .99])
            for prefix, data in zip(("Residual", "Proposal"), group.unbind(1)):
                stats[f"{prefix}/{name}Mean"] = data.mean()
                stats[f"{prefix}/{name}P95"], stats[f"{prefix}/{name}P99"] = torch.quantile(data, q)
    return dict(zip(stats, torch.stack(list(stats.values())).tolist()))


def global_episode_metrics(totals, keys):
    """Pool episode numerators and denominators before computing cross-rank rates."""
    names = ["real/success", "real/fall", "real/flat_success"]
    names.extend(k for k in keys if k.startswith(("sonic/", "train/")))
    pooled = torch.stack([totals[:, keys.index(key)] for key in names])
    if active():
        dist.all_reduce(pooled)
    metrics = {}
    for key, (total, count) in zip(names, pooled.tolist()):
        name = "global/" + key.removeprefix("real/")
        if count:
            metrics[name] = total / count
        if name.endswith("success"):
            metrics[name.removesuffix("success") + "episodes"] = count
    return metrics


def episode_totals(accumulator, reward, valid, reset):
    total = accumulator + torch.where(valid, reward, 0.)
    accumulator.copy_(torch.where(reset | ~valid, 0., total))
    return total


class V1Metrics:
    def __init__(self, runner):
        self.pool_episodes = runner.config.episode_replay
        self.sonic = runner.env.sonic_only if runner.config.v8 else None
        if self.sonic is not None:
            self.episode_return = torch.zeros_like(self.sonic, dtype=torch.float32)
        self.net_return = torch.zeros_like(self.episode_return) if self.sonic is not None else None
        if (getattr(runner.config, "v15", False) or getattr(runner.config, "v16", False)):
            from triview.sonic.joint_residual import G1_29DOF_JOINT_ORDER
            self.wrists = [G1_29DOF_JOINT_ORDER.index(f"{side}_wrist_pitch_joint") for side in ("left", "right")]
            self.terrain_names = runner.task.physics_rewards.terrain_names
        self.flat = runner.task.physics_rewards.terrain_names.index("flat")
        self.previous = None
        self.rows = []
        self.samples = []

    def observe(self, runner, before, decision, anchor, reset):
        after, reward, terminated, timeout, _ = runner.adapter.capture
        layout, dt = runner.layout, runner.env.step_dt
        valid = before.valid & after.valid
        ended = valid & (terminated | timeout)
        context = layout.context(before.context)
        flat = valid & (context["terrain"][:, 1:].argmax(-1) == self.flat)
        current = unflatten_state(after.state)
        tracking = (current.position[:, :2] - context["reference_bodies"][:, 0, :2]).norm(dim=-1)
        executed = layout.memory(after.memory)["previous_action"]
        residual = executed - decision.base_action
        step = (residual - anchor).abs()
        curve = runner.policy.actor.trajectory
        cfg = runner.policy.actor.config
        # Use the same local geometry test as Flat Identity, independent of terrain labels.
        scan = before.height.flatten(1)
        self.samples.append((
            torch.stack((residual, decision.residual), dim=1).abs(),
            compute_flat_mask(scan).squeeze(-1).bool(),
            valid & torch.isfinite(scan).any(-1),
        ))
        acc = (current.joint_velocity - unflatten_state(before.state).joint_velocity) / dt
        torque = runner.adapter.v1_torque
        prev_acc, prev_torque, continued = self.previous or (acc, torque, torch.zeros_like(valid))
        self.previous = acc, torque, ~reset
        previous = layout.memory(before.memory)["previous_action"]
        fall = runner.env.termination_manager.last_terms["bad_orientation"]
        values = {
            "real/residual_abs": (residual.abs().mean(-1), valid),
            "real/residual_step_abs": (step.mean(-1), valid),
            "real/amplitude_over_0_2": ((residual.abs() > .2 + 1e-6).float().mean(-1), valid),
            "real/step_over_0_08": ((step > .08 + 1e-6).float().mean(-1), valid),
            "collection/exploration_abs": ((residual - decision.residual).abs().mean(-1), valid),
            "real/action_rate": ((executed - previous).norm(dim=-1) / dt, valid),
            "real/joint_jerk": ((acc - prev_acc).norm(dim=-1) / dt, valid & continued),
            "real/torque_rate": ((torque - prev_torque).norm(dim=-1) / dt, valid & continued),
            "real/tracking_xy_m": (tracking, valid),
            "real/flat_tracking_xy_m": (tracking, flat),
            "real/flat_reward": (reward, flat),
            "real/success": (timeout & ~terminated, ended),
            "real/fall": (fall, ended),
            "real/flat_success": (timeout & ~terminated, ended & flat),
        }
        if self.sonic is not None:
            physical = episode_totals(self.episode_return, reward, valid, reset)
            net = reward - runner.config.real_residual_coef * residual.square().sum(-1)
            net_total = episode_totals(self.net_return, net, valid, reset)
            anchor_idx = layout.reward_names.index("track_sonic_anchor_pos_xy")
            progress = runner.env.termination_manager.last_terms["persistent_path_no_progress"]
            levels = runner.env.native_scene.terrain.max_terrain_level
            # Curriculum may already have moved ended lanes before this callback.
            level = (context["terrain"][:, 0] * max(levels - 1, 1)).round()
            if hasattr(self, "wrists"):
                done = ended & ~self.sonic
                for side, index in zip(("left", "right"), self.wrists):
                    wrist = decision.residual[:, index]
                    values[f"train/{side}_wrist_pitch_bias"] = (wrist, valid & ~self.sonic)
                    values[f"train/{side}_wrist_pitch_energy"] = (wrist.square(), valid & ~self.sonic)
                terrain = context["terrain"][:, 1:].argmax(-1)
                for i, name in enumerate(self.terrain_names):
                    if "stair" in name or "grid" in name:
                        mask = done & (terrain == i)
                        for key, item in (("success", timeout & ~terminated), ("fall", fall),
                                          ("no_progress", progress), ("net_return", net_total)):
                            values[f"train/{name}/{key}"] = (item, mask)
            for group, members in (("sonic", self.sonic), ("train", ~self.sonic)):
                done = ended & members
                values[group + "/success"] = (timeout & ~terminated, done)
                values[group + "/fall"] = (fall, done)
                values[group + "/episode_return"] = (physical, done)
                values[group + "/net_return"] = (net_total, done)
                values[group + "/hard_termination"] = (terminated, done)
                values[group + "/no_progress"] = (progress, done)
                values[group + "/terrain_level"] = (level, done)
                if runner.config.action_value:
                    for i in range(1 if group == "sonic" else levels):
                        mask = done & (level == i)
                        for metric in ("success", "fall", "hard_termination", "no_progress", "net_return"):
                            values[f"{group}/level_{i}/{metric}"] = (values[f"{group}/{metric}"][0], mask)
                values[group + "/action_rate"] = (values["real/action_rate"][0], valid & members)
                values[group + "/track_sonic_anchor_pos_xy"] = (runner.adapter.capture[-1][:, anchor_idx], valid & members)
                values[group + "/reward"] = (reward, valid & members)
                values[group + "/residual_abs"] = (residual.abs().mean(-1), valid & members)
        if curve is not None:
            path = decision.residual_chunk
            delta = torch.diff(path, dim=1, prepend=curve.anchor(anchor)[:, None])
            binding = curve.binding(path, delta, tolerance=1e-6)
            values["collection/fallback"] = (decision.fallback, valid)
            values["collection/clip_fraction"] = (decision.clipped, valid)
            values["trajectory/projection_ratio"] = (binding.any(1).float().mean(-1), valid)
            values["trajectory/cv_abs"] = (decision.coefficients[:, 0].abs().mean(-1), valid)
            values["trajectory/ca_abs"] = (decision.coefficients[:, 1].abs().mean(-1), valid)
        elif decision.residual_chunk.shape[1] > 1:
            values["proposal/tail_abs"] = (decision.residual_chunk[:, 1:].abs().mean((1, 2)), valid)
        if cfg.limit is not None:
            values["collection/anchor_recovery"] = ((anchor.abs() > cfg.limit + 1e-6).any(-1), valid)
            values["real/amplitude_saturation"] = ((residual.abs() >= cfg.limit - 1e-6).float().mean(-1), valid)
        if cfg.step_limit is not None:
            values["real/step_saturation"] = ((step >= cfg.step_limit - 1e-6).float().mean(-1), valid)
        self.keys = tuple(values)
        data, masks = (torch.stack(group) for group in zip(*values.values()))
        self.rows.append(torch.stack((torch.where(masks, data, 0.).sum(-1), masks.sum(-1))))

    def drain(self):
        if not self.rows:
            return {}
        totals = torch.stack(self.rows).sum(0)
        sums, counts = totals.tolist()
        self.rows.clear()
        metrics = {k: s / n for k, s, n in zip(self.keys, sums, counts) if n}
        metrics["real/episodes"] = counts[self.keys.index("real/success")]
        metrics["real/flat_episodes"] = counts[self.keys.index("real/flat_success")]
        if self.pool_episodes:
            metrics.update(global_episode_metrics(totals, self.keys))
        if self.sonic is not None:
            for group in ("sonic", "train"):
                metrics[group + "/episodes"] = counts[self.keys.index(group + "/success")]
        metrics.update(residual_statistics(self.samples))
        self.samples.clear()
        return metrics
