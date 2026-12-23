"""Independent directional response probes. Never insert these transitions into either replay."""

import torch

from triview.sim.backend.branches import NewtonBranches
from triview.sim.response import increments, rms, split_states
from triview.training.response import GROUPS, WIDTHS, directions
from triview.training.state import unflatten_state
from triview.training.v1_loss import response_prediction, sensor_response_prediction, sensor_velocities


def group_errors(prediction, truth, valid, thresholds):
    report = {"valid": int(valid.sum())}
    if not valid.any():
        return report
    for key, a, b, threshold in zip(
        GROUPS, prediction[valid].split(WIDTHS, -1), truth[valid].split(WIDTHS, -1), thresholds
    ):
        true = b.square().mean(-1).sqrt()
        pred = a.square().mean(-1).sqrt()
        keep = (true > threshold) & (pred > threshold)
        group = report[key] = dict(
            mae=float((a - b).abs().mean()),
            threshold=float(threshold),
            true_near_zero=int((true <= threshold).sum()),
            model_near_zero=int((pred <= threshold).sum()),
            decisive=int(keep.sum()),
        )
        if keep.any():
            group.update(
                cosine=float(torch.nn.functional.cosine_similarity(a[keep], b[keep]).mean()),
                amplitude_ratio=float((pred[keep] / true[keep]).mean()),
            )
    return report


@torch.no_grad()
def probe(runner, source, action, seed, memory, frame, depth):
    env = runner.env
    branch = runner.response.branch if runner.response is not None else None
    n = branch.size // 2 if branch is not None else min(64, env.num_envs)
    if branch is None:
        branch = NewtonBranches(env, 2 * n)
    generator = torch.Generator(device=env.device).manual_seed(seed + 1901)
    ids = torch.randperm(env.num_envs, device=env.device, generator=generator)[:n]
    slots = ids.repeat(2)
    center = action[ids]
    start = unflatten_state(source.state[ids])
    pairs = dict(
        state=source.state[ids],
        sensor_h=memory[ids],
        sensor_frame=frame[ids],
        sensor_depth=depth[ids],
        xi=source.physics[ids],
        valid=source.valid[ids],
        previous_action=runner.layout.memory(source.memory)["previous_action"][ids],
    )
    terrain = runner.layout.context(source.context)["terrain"][ids, 1:].argmax(-1)
    flat = terrain == runner.task.physics_rewards.terrain_names.index("flat")
    same, events, _ = branch.step(slots, center.repeat(2, 1))
    copies = split_states(same)
    eps = runner.config.response_epsilon
    joint = torch.randint(29, (n,), device=env.device, generator=generator)
    probes = {}
    for key, direction in (
        ("random", directions(n, generator, env.device)),
        ("single", torch.nn.functional.one_hot(joint, 29).float()),
    ):
        controls = torch.cat((center + eps * direction, center - eps * direction))
        result, contact, _ = branch.step(slots, controls)
        diff, valid = increments(start, *split_states(result))
        switched = (contact[:n] != contact[n:]).flatten(1).any(-1)
        reversed_result, _, _ = branch.step(slots, torch.cat(controls.chunk(2)[::-1]))
        reverse, reverse_ok = increments(start, *split_states(reversed_result))
        probes[key] = (
            dict(pairs, plus=controls[:n], minus=controls[n:], target=diff),
            valid & reverse_ok,
            switched,
            reverse,
            direction,
        )

    def score(after):
        actual = unflatten_state(after.state[ids])
        matches = after.valid[ids] & source.valid[ids]
        actual_events = env.wrench_recorder.value[ids, ..., :3].norm(dim=-1) > 1.0
        matches &= (events == actual_events.repeat(2, 1, 1)).view(2, n, -1).all((0, 2))
        for copy in copies:
            error, ok = increments(start, copy, actual)
            matches &= ok & (rms(error) < error.new_tensor([0.002, 0.01, 0.03])).all(-1)
        repeat = runner.metadata.get("response", {}).get("repeat_rms") or [0.0] * 3
        thresholds = center.new_tensor(repeat).clamp_min(1.0e-5) * 5
        report = {"starts": n, "center_matched": int(matches.sum())}
        for key, (batch, valid, switched, reverse, direction) in probes.items():
            pred, truth, ok = response_prediction(runner.model, runner.task, batch)
            valid = valid & matches & ok
            responses, _, sensor_ok = sensor_response_prediction(runner.model.sensor, batch)
            result = report[key] = {"posterior": {}, "prior": {}}
            for name, mask in (
                ("all", valid),
                ("flat", valid & flat),
                ("obstacle", valid & ~flat),
                ("switch", valid & switched),
            ):
                result[name] = group_errors(pred, truth, mask, thresholds)
                for view, estimate in zip(("posterior", "prior"), responses.unbind(1)):
                    result[view][name] = group_errors(estimate, truth, mask & sensor_ok, thresholds)
            smooth = valid & ~switched
            if valid.any():
                result["swap_mae"] = float((truth + reverse)[valid].abs().mean())
            if smooth.any():
                obs = runner.task.terrain_contact_observation(start, batch["xi"])

                def forward(a):
                    return runner.model.dynamics_step(
                        start, batch["previous_action"], a, batch["xi"], runner.task, observation=obs
                    ).increment

                def sensor_forward(a):
                    return sensor_velocities(runner.model.sensor, batch["sensor_h"], batch["sensor_frame"],
                                             batch["sensor_depth"], a[None])[0]

                with torch.enable_grad():
                    _, jvp = torch.autograd.functional.jvp(forward, center, direction)
                    _, sensor_jvp = torch.autograd.functional.jvp(sensor_forward, center, direction)
                for view, estimate in zip(("posterior", "prior"), sensor_jvp.unbind(1)):
                    result[view]["smooth_jvp"] = group_errors(
                        estimate, truth / (2 * eps), smooth & sensor_ok, thresholds / (2 * eps)
                    )
                result["smooth_jvp"] = group_errors(jvp, truth / (2 * eps), smooth, thresholds / (2 * eps))
        return report

    return score
