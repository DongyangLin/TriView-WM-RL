"""Compare a sensor-only first action derivative with independent closed-loop Newton rewards."""

import json

import torch
from torch.utils._pytree import tree_map_only

from triview.evaluation.reward_step import ascent, prediction
from triview.rssm.model import Belief
from triview.training.response import directions
from triview.training.reward_groups import grouped_rewards


class NewtonFork:
    """Restore the live evaluation batch in-place, including solver warm starts and reward history."""

    def buffers(self, env):
        import warp as wp

        manager = env.sim.physics_manager
        for owner, names in (
            (manager.backend.state_0, "body_q body_qd joint_q joint_qd body_f"),
            (manager.backend.control, "joint_f joint_target_q joint_target_qd joint_act"),
            (
                manager._solver.mjw_data,
                "qpos qvel qacc qacc_warmstart qfrc_applied xfrc_applied act ctrl time",
            ),
        ):
            for name in names.split():
                array = getattr(owner, name)
                if array is not None and array.size:
                    yield wp.to_torch(array)

        robot = env.scene["robot"].data
        contact = env.scene.sensors["contact_forces"].data
        for owner, names in (
            (robot, "body_link_pose_w body_link_vel_w body_com_vel_w joint_pos joint_vel joint_acc"),
            (
                contact,
                "net_forces_w net_forces_w_history net_total_forces_w net_total_forces_w_history "
                "current_contact_time last_contact_time current_air_time last_air_time",
            ),
        ):
            for name in names.split():
                yield getattr(owner, name)

        # Includes command history, sidecars, previous controls and path termination counters.
        for owner in (env, env.reference, env.action_manager, self.progress):
            for name, value in sorted(vars(owner).items()):
                if isinstance(value, torch.Tensor) and value.ndim and 0 not in value.stride():
                    if value.shape[0] == env.num_envs or name in ("robot_xy_history", "reference_xy_history"):
                        yield value

    def branch(self, env, cache, reset, live, invalid, delay):
        self.progress = env.termination_manager.get_term_cfg("persistent_path_no_progress").func
        if not hasattr(self, "saved"):
            self.saved = [x.clone() for x in self.buffers(env)]
            self.index = self.progress.history_index
            self.inputs = (*cache, reset, live, invalid, delay)
            self.inputs = tuple(x.clone() for x in self.inputs)
            self.rng = torch.cuda.get_rng_state(env.device)
        else:
            for dst, src in zip(self.buffers(env), self.saved, strict=True):
                dst.copy_(src)
            self.progress.history_index = self.index
            torch.cuda.set_rng_state(self.rng, env.device)
        *cache, reset, live, invalid, delay = (x.clone() for x in self.inputs)
        return cache, reset, live, invalid, delay


class Probe:
    def __init__(self, at, delta=None, fork=None):
        self.fork = fork
        self.at, self.delta = at, delta
        self.rows = []

    def perturb(self, source, cache, command, action, live):
        self.start = torch.cat(
            (source.state, source.physics, source.memory, command.flatten(1), cache[0], cache[1], action), -1
        ).clone()
        self.base, self.anchor, self.memory = cache[3], cache[4], source.memory
        self.reference = source.reference_id.clone()
        self.live = live & source.valid
        self.action = action
        self.belief = Belief(*cache[:2])
        self.command = command
        return torch.zeros_like(action) if self.delta is None else self.delta

    def observe(self, runner, use, reward, components, residual, terminal, invalid):
        groups = grouped_rewards(components, runner.layout.reward_names)
        cost = runner.config.real_residual_coef * residual.square().sum(-1)
        values = torch.cat((groups, reward[:, None], (reward - cost)[:, None]), -1)
        self.rows.append(torch.where(use[:, None], values, 0.0))
        self.invalid = invalid.clone()
        self.failed = getattr(self, "failed", torch.zeros_like(terminal)) | (terminal & use)

    def returns(self):
        x = torch.stack(self.rows)
        weights = 0.99 ** torch.arange(len(x), device=x.device)
        total = (x * weights[:, None, None]).cumsum(0)
        return total[[min(h, len(x)) - 1 for h in (1, 8, 16, 32)]].transpose(0, 1)


def paired_mask(center, branch):
    # Exclude lanes whose pre-intervention states have diverged between replays.
    same = (center.reference == branch.reference).all(-1)
    same &= (center.start - branch.start).abs().amax(-1) <= 1.0e-4
    return same & center.live & branch.live & ~center.invalid & ~branch.invalid


def difference(x, mask):
    x = x[mask].double()
    row = {"n": len(x)}
    if len(x):
        row.update(
            mean=float(x.mean()),
            median=float(x.quantile(0.5)),
            positive=float((x > 0).double().mean()),
            mae=float(x.abs().mean()),
        )
    return row


def agreement(predicted, measured, mask, floor):
    keep = mask & (predicted.abs() > 1.0e-6) & (measured.abs() > floor)
    result = {"valid": int(mask.sum()), "decisive": int(keep.sum()), "floor": float(floor)}
    if keep.any():
        result["agreement"] = float(((predicted * measured)[keep] > 0).float().mean())
    return result


@torch.no_grad()
def audit(runner, episode, seed):
    sensor = runner.model.sensor
    names = runner.task.physics_rewards.terrain_names
    report = {}
    for at in (0, 16):
        fork = NewtonFork() if at else None

        def run(delta=None):
            probe = Probe(at, delta, fork)
            initial, _ = episode(runner, "none", at + 32, seed, reward_probe=probe)
            probe.terrain = runner.layout.context(initial[-1])["terrain"][:, 1:].argmax(-1)
            return probe

        c = run()
        repeated = run()
        reference = c.returns()
        check = paired_mask(c, repeated)
        noise = repeated.returns() - reference
        d, g, head = ascent(sensor, c.belief, c.command, c.action)
        grad_ok = (d.abs().sum(-1) > 0) & torch.isfinite(g).all(-1)
        use = c.live & ~c.invalid & grad_ok

        def predict(delta):
            return prediction(sensor, c.belief, c.command, c.action + delta)

        # A direction independent of the model gives an unbiased sign check.
        gen = torch.Generator(device=c.action.device).manual_seed(seed + 723 + at)
        random = directions(len(g), gen, c.action.device)
        data = dict(
            reference=reference,
            repeat_noise=noise,
            repeat_ok=check,
            motion=c.reference,
            terrain=c.terrain,
            grad=g,
            head=head,
            valid=use,
        )
        truth = reference[:, 0, :3]
        score = truth.sum(1)
        repeat_delta = noise[:, 0, :3].sum(1)
        floor = max(1.0e-5, float(repeat_delta[check].abs().quantile(0.95))) if check.any() else 1.0e-5
        row = report[str(at)] = dict(
            starts=len(g),
            valid=int(use.sum()),
            terrain_names=names,
            prediction_error=difference(head.sum(-1) - score, use),
            repeat_noise=difference(repeat_delta, check),
            gradient_norm=difference(g.norm(dim=-1), use),
            floor=floor,
        )
        for key, u, eps in (("random", random, 0.03), ("step01", d, 0.01), ("step03", d, 0.03)):
            delta = eps * u
            plus, minus = run(delta), run(-delta)
            valid = use & paired_mask(c, plus) & paired_mask(c, minus)
            pos, neg = plus.returns(), minus.returns()
            ph, mh = predict(delta), predict(-delta)
            ad = (g * u).sum(-1)
            fd = (ph - mh).sum(-1) / (2 * eps)
            true = (pos - neg)[:, 0, :3].sum(-1)
            data[key] = dict(plus=pos, minus=neg, valid=valid, estimated_plus=ph, estimated_minus=mh, ad=ad)
            result = row[key] = dict(
                samples=int(valid.sum()),
                rms=eps,
                ad_fd_error=difference(ad - fd, valid),
                head_agreement=agreement(2 * eps * ad, true, valid, floor),
                physical_agreement=agreement(2 * eps * ad, (pos - neg)[:, 0, 4], valid, floor),
                predicted_gain=difference((ph - head).sum(-1), valid),
                realized_head_gain=difference((pos - reference)[:, 0, :3].sum(-1), valid),
                failed_plus=int((valid & plus.failed).sum()),
                failed_minus=int((valid & minus.failed).sum()),
            )
            for j, h in enumerate((1, 8, 16, 32)):
                result[f"h{h}"] = {
                    part: {
                        label: difference((a - b)[:, j, i], valid)
                        for label, a, b in (
                            ("plus_zero", pos, reference),
                            ("minus_zero", neg, reference),
                            ("plus_minus", pos, neg),
                        )
                    }
                    for part, i in (("physical", 4), ("net", 5))
                }
            print(
                f"[reward-direction] t={at} {key}",
                result["head_agreement"],
                result["h1"]["physical"]["plus_zero"],
                flush=True,
            )
        torch.save(
            tree_map_only(torch.Tensor, torch.Tensor.cpu, data), runner.run_dir / f"reward_pairs_{at}.pt"
        )
        (runner.run_dir / f"reward_summary_{at}.json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
    return report
