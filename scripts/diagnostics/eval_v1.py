"""Matched first episodes. Reset to the same seed, motion subset, frame zero and terrain."""

import hashlib
import json
import time

import torch

from triview.rssm.controller import Controller
from triview.rssm.model import Belief
from triview.training.compact_provider import CompactInputProvider
from triview.training.physical_rollout import actor_rollout, physical_decision
from triview.training.compact_trainer import CompactStart
from triview.training.trainer import ImaginedUpdateConfig, frozen_parameters
from triview.training.rotations import quat_to_mat
from triview.training.state import unflatten_state


@torch.no_grad()
def episode(runner, mode, steps, seed, film=None, *, scale=None, intervention=None, diagnostic=None, trace=None, newton_only=False, reward_probe=None):
    import warp as wp
    from scripts.diagnostics.gradient_v11 import critic_at, record_newton

    env, adapter, task = runner.env, runner.adapter, runner.task
    policy, sensor = runner.policy, runner.model.sensor
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    env.reset(torch.arange(env.num_envs, device=env.device))
    source = adapter.read()
    initial = (source.state, source.physics, source.reference_id, source.memory, source.context)
    provider = CompactInputProvider(task.layout, task.physics, source.physics)
    camera = task.grounded_terrain
    robot = env.scene["robot"].data
    from triview.rssm.controller import DepthController
    student = runner.config.v10 and mode == "none"
    controller = (DepthController if student else Controller)(sensor, policy)
    if student:
        delay = torch.rand(env.num_envs, device=env.device)
        camera_seed = seed + 10000
    policy.set_feedback(mode == "physical")
    cache = controller.initial(env.num_envs)
    if mode == "film":
        h, z, history = film.initial(env.num_envs)
        cache = (h, z, history, *cache[3:])
    live = torch.ones_like(source.valid)
    reset = live.clone()
    ended, truncated = torch.zeros_like(live), torch.zeros_like(live)
    complete = student and scale is None and reward_probe is None
    continuation = "bounded" if runner.config.bounded_critic else "target"
    if trace is not None:
        trace["online"], trace[continuation] = critic_at(runner, provider, source)
    elif complete:
        online, target_value = critic_at(runner, provider, source)
        net_return = torch.zeros_like(online)
    failure, success, fall, invalid = (torch.zeros_like(live) for _ in range(4))
    duration = torch.zeros_like(live, dtype=torch.long)
    torque = wp.to_torch(env.sim.physics_manager._solver.mjw_data.qfrc_actuator)[:, -29:]
    records = []
    torch.cuda.synchronize()
    tick = time.perf_counter()
    for t in range(steps):
        if reward_probe is not None and t == reward_probe.at and reward_probe.fork is not None:
            cache, reset, live, invalid, delay = reward_probe.fork.branch(env, cache, reset, live, invalid, delay)
            source = adapter.read()
        state = unflatten_state(source.state)
        memory = task.layout.memory(source.memory)
        executed = memory["previous_action"]
        frame = provider.proprio(state, executed, source.physics)
        command = provider.motion_reference(state, source.context)
        extra = ()
        if student:
            # Identical exogenous sensor draws even when resets differ between policies.
            fresh = torch.full_like(reset, t % 2 == 0)
            if not t % 2:
                with torch.random.fork_rng(devices=[env.device]):
                    torch.cuda.manual_seed(camera_seed + t)
                    depth = camera.student.capture(robot.body_link_pos_w, quat_to_mat(robot.body_link_quat_w), fresh)
            extra = fresh, delay
        else:
            depth = camera.camera(
                robot.body_link_pos_w[:, camera.torso], quat_to_mat(robot.body_link_quat_w[:, camera.torso])
            )
        h, z, history, base, last = cache[:5]
        if mode == "none":
            observation = torch.cat((frame[:, :61], frame[:, -3:]), -1)
            result = controller(*cache, executed, reset, observation, depth, command, *extra)
            action, cache = result[0], result[1:]
            residual = action - cache[3]
            if scale is not None:
                residual = residual * scale
                if t == 0 and intervention is not None:
                    residual = residual + intervention
                action = cache[3] + residual
                if t == 0 and not newton_only:
                    camera_start = (cache[-1], delay, camera_seed) if student else None
                    wm = imagined_episode(runner, source, provider, frame, depth, steps, scale, camera_start, intervention,
                                           trace if diagnostic is not None else None)
        else:
            history = torch.where(
                reset[:, None, None], frame[:, None], provider.append_history(history, frame)
            )
            if mode == "base":
                action = policy.base(history, command)
                residual = torch.zeros_like(action)
                cache = (h, z, history, action, residual)
            elif mode == "film":
                belief = film.sensor.observe(film.sensor.commit(Belief(h, z), executed, reset), frame, depth)
                decision = film.policy(history, command, film.sensor, belief)
                action, residual = decision.action, decision.residual
                cache = (*belief, history, base, last)
            else:
                belief = sensor.observe(sensor.commit(Belief(h, z), executed, reset), frame, depth)
                contexts = adapter.reference_cache.contexts(
                    task.layout,
                    source.reference_id,
                    source.reference_origin,
                    source.context,
                    policy.actor.chunk_size - 1,
                    adapter.foot_ref_ids,
                )
                anchor = memory["previous_residual"]
                velocity = torch.where(reset[:, None], 0.0, (anchor - last) / env.step_dt)
                decision = physical_decision(
                    runner.model,
                    policy,
                    task,
                    history,
                    command,
                    belief,
                    state,
                    source.memory,
                    velocity,
                    source.physics,
                    contexts,
                    runner.config.imagination_guard,
                )
                action, residual = decision.action, decision.residual
                cache = (*belief, history, decision.base_action, anchor)
        if reward_probe is not None and hasattr(reward_probe, "record") and reward_probe.at <= t <= reward_probe.at + 4:
            reward_probe.record(runner, t, cache, action, delay, live, source)
        if reward_probe is not None and t == reward_probe.at:
            change = reward_probe.perturb(source, cache, command, action, live)
            action, residual = action + change, residual + change
        response = None
        if diagnostic is not None and t == 1:
            from scripts.diagnostics.response_v10 import probe
            from triview.rssm.vision import visible
            response = probe(runner, source, action, seed, cache[0], cache[2][:, -1], visible(cache[-1], delay))
        adapter.prepare_action(residual)
        adapter.capture = None
        env.step(action)
        target, reward, terminated, timeout, components = adapter.capture
        if response is not None:
            diagnostic.update(response(target))
        use = live & source.valid & target.valid
        invalid |= live & ~use
        if reward_probe is not None and t >= reward_probe.at:
            reward_probe.observe(runner, use, reward, components, residual, terminated, invalid)
            if runner.config.single_frame and hasattr(reward_probe, "outcome"):
                reward_probe.outcome(runner, use, terminated, timeout, source, components)
        if complete:
            cost = runner.config.real_residual_coef * residual.square().sum(-1)
            net_return += ImaginedUpdateConfig.gamma**t * torch.where(use, reward - cost, 0.)
        if trace is not None or complete:
            clip = task.layout.context(source.context)["motion_completed"][:,0].bool()
            ended |= use & (terminated | clip)
            truncated |= use & timeout & ~(terminated | clip)
        duration += use
        failure |= use & terminated
        fall |= use & env.termination_manager.last_terms["bad_orientation"]
        success |= use & timeout & ~terminated
        ref = task.layout.context(source.context)["reference_bodies"][:, 0, :2]
        tracking = (target.state[:, :2] - ref).norm(dim=-1)
        acc = (target.state[:, -29:] - source.state[:, -29:]) / env.step_dt
        tau = torque.clone()
        flags = adapter.v1_targets["body_contact"][..., 0].bool()
        support = flags.index_select(1, runner.model.feet).sum(-1)
        stats = dict(
            reward=reward,
            tracking_m=tracking,
            action_rate=(action - executed).norm(dim=-1) / env.step_dt,
            slip_cost=-components[:, task.layout.reward_names.index("foot_slip")],
            collision=(flags.sum(-1) > support).float(),
        )
        if scale is not None:
            stats.update(residual_abs=residual.abs().mean(-1),
                         control_cost=runner.config.real_residual_coef * residual.square().sum(-1))
        if t:
            stats.update(
                jerk=(acc - prev_acc).norm(dim=-1) / env.step_dt,
                torque_rate=(tau - prev_torque).norm(dim=-1) / env.step_dt,
            )
        if trace is not None:
            stats["feet"] = flags.index_select(1, runner.model.feet)
        records.append((use, support, stats))
        prev_acc, prev_torque = acc, tau
        reset = terminated | timeout
        live = use & ~reset
        adapter.clear_ended(reset)
        if trace is not None or live.any():
            source = adapter.read()
        if trace is not None:
            record_newton(trace,runner,provider,source,records,live,invalid,ended,truncated)
        if not live.any():
            break
    torch.cuda.synchronize()
    seconds = time.perf_counter() - tick

    if newton_only or reward_probe is not None:
        return initial, None
    if scale is not None:
        def series(key):
            return torch.stack([torch.where(use, stats[key], 0.) for use, _, stats in records])

        discount = ImaginedUpdateConfig.gamma ** torch.arange(len(records), device=env.device)[:, None]
        valid = ~invalid & wm.pop("wm_valid") & (duration > 0)
        return initial, dict(
            **wm, valid=valid,
            newton_return=(discount * series("reward")).sum(0),
            newton_control_cost=(discount * series("control_cost")).sum(0),
            tracking_m=series("tracking_m").sum(0) / duration.clamp_min(1),
            residual_abs=series("residual_abs").sum(0) / duration.clamp_min(1),
            fall=fall.float(), termination=failure.float(),
        )

    def aggregate(lanes, contacts=None):
        summary = {"episodes": int(lanes.sum())}
        for key in records[-1][2]:
            rows = [
                (use & lanes if contacts is None else use & lanes & (support == contacts), stats[key])
                for use, support, stats in records
                if key in stats
            ]
            mask, values = (torch.stack(x) for x in zip(*rows))
            if key == "reward":
                summary["samples"] = int(mask.sum())
            summary[key] = float(values[mask].mean()) if mask.any() else None
        if contacts is None and complete:
            use = lanes & ended & ~invalid & ~truncated
            summary["value_complete_samples"] = int(use.sum())
            if use.any():
                for name, estimate in (("online", online), (continuation, target_value)):
                    error = (estimate - net_return)[use]
                    summary[f"value_complete_{name}_mae"] = float(error.abs().mean())
                    summary[f"value_complete_{name}_bias"] = float(error.mean())
        if contacts is None:
            for name, flags in dict(
                success=success, failure=failure, fall=fall, invalid=invalid, censored=live
            ).items():
                summary[name] = float(flags[lanes].float().mean())
        return summary

    all_lanes = torch.ones_like(live)
    terrain = task.layout.context(initial[-1])["terrain"][:, 1:].argmax(-1)
    groups = {
        task.physics_rewards.terrain_names[i]: aggregate(terrain == i) for i in terrain.unique().tolist()
    }
    return initial, dict(
        overall=aggregate(all_lanes),
        terrain=groups,
        seconds=seconds,
        contacts={i: aggregate(all_lanes, i) for i in range(3)},
        length=duration.tolist(),
        complete=(success | failure).tolist(),
        returns=torch.stack([torch.where(u, s["reward"], 0.0) for u, _, s in records]).sum(0).tolist(),
    )


def imagined_episode(runner, source, provider, frame, depth, steps, scale, camera_start=None, intervention=None, trace=None):
    """Start with the exact same reset state, observation and motion as Newton."""
    refs = runner.adapter.reference_cache.contexts(
        runner.layout, source.reference_id, source.reference_origin, source.context, steps, runner.adapter.foot_ref_ids,
    )
    zeros = frame.new_zeros(len(frame), 29)
    camera_seed = None
    if camera_start is not None:
        frames, delay, camera_seed = camera_start
        phase = torch.zeros_like(delay, dtype=torch.long)
        prefix = (frame[:, None], zeros[:, None], phase[:, None], runner.model.sensor.initial(frame),
                  frames, phase, delay)
    else:
        prefix = (torch.cat((frame, depth), -1)[:, None], zeros[:, None], zeros[:, :1])
    start = CompactStart(unflatten_state(source.state), source.height[:, None], source.memory,
                         frame[:, None].expand(-1, 10, -1), source.physics,
                         sensor_prefix=prefix, residual_velocity=zeros)
    cfg = ImaginedUpdateConfig(control_cost_coef=runner.config.real_residual_coef,
                               imagination_guard=runner.config.imagination_guard)
    critic = runner.bootstrap_critic
    with torch.random.fork_rng(devices=[frame.device], enabled=camera_seed is not None):
        output = actor_rollout(runner.model, runner.task, runner.policy, critic, provider,
                               start, refs, cfg, zeros, 0., residual_scale=scale, intervention=intervention,
                               camera_seed=camera_seed)
    if trace is not None and steps >= 8:
        from scripts.diagnostics.gradient_v11 import gradients
        horizons = (8,16,32) if runner.config.action_value else (8,)
        trace["probes"] = {h: gradients(runner,provider,start,refs,cfg,critic,camera_seed,h)
                           for h in horizons if h<=steps}
        trace["probe"] = trace["probes"][max(trace["probes"])]
    features, reward, done, valid, timeout, live = output[8:14]
    cost = output[18][..., 13] if cfg.control_cost_coef else torch.zeros_like(reward)
    discount = cfg.gamma ** torch.arange(steps, device=frame.device)[:, None]
    # A model failure or time limit is a valid outcome. A rejected transition is not.
    stopped = valid & ((done >= .5) | timeout)
    tail = torch.zeros_like(valid)
    tail[-1] = live
    tail |= timeout & valid & (done < .5)
    return dict(
        wm_valid=source.valid & (live | stopped.any(0)),
        wm_termination=(valid & (done >= .5)).any(0).float(),
        wm_return=(discount * (reward + cost)).sum(0),
        wm_control_cost=(discount * cost).sum(0),
        wm_bootstrap=(discount * cfg.gamma * torch.where(tail, critic.bootstrap(features), 0.)).sum(0),
    )


def paired_gains(results, lanes, epsilon=1.e-3):
    """Use a common population across all gains. Never count ties as sign agreement."""
    base = results[0.]
    use = lanes.clone()
    for row in results.values():
        use &= row["valid"]
    report = {"starts": int(lanes.sum()), "valid": int(use.sum()), "epsilon": epsilon}
    if not report["valid"]:
        return report
    for scale, row in results.items():
        summary = report[f"x{scale:g}"] = {k: float(v[use].mean()) for k, v in row.items() if k != "valid"}
        if not scale:
            continue
        wm = (row["wm_return"] - base["wm_return"])[use]
        real = (row["newton_return"] - base["newton_return"])[use]
        decided = (wm.abs() > epsilon) & (real.abs() > epsilon)
        summary.update(wm_gain=float(wm.mean()), newton_gain=float(real.mean()),
                       near_zero=int((~decided).sum()), decisive_pairs=int(decided.sum()))
        near_zero = min(abs(summary["wm_gain"]), abs(summary["newton_gain"])) <= epsilon
        summary["mean_near_zero"] = int(near_zero)
        if not near_zero:
            summary["mean_sign_agreement"] = int(summary["wm_gain"] * summary["newton_gain"] > 0)
        if decided.any():
            summary["sign_agreement"] = float((wm[decided].sign() == real[decided].sign()).float().mean())
    return report


@torch.no_grad()
def paired_evaluation(runner, seed, steps=32):
    env = runner.env
    results = {}
    diagnostic = {}
    center = {}
    extended = runner.config.v10 and steps >= 8
    for scale in (0., .25, .5, 1.):
        kwargs = dict(diagnostic=diagnostic) if runner.config.v10 and scale == 1. else {}
        if extended and scale == 1.:
            kwargs["trace"] = center
        initial, row = episode(runner, "none", steps, seed, scale=scale, **kwargs)
        if not results:
            start = initial
        else:
            torch.testing.assert_close(initial, start, atol=1.e-5, rtol=1.e-5)
        results[scale] = row
    terrain = runner.layout.context(start[-1])["terrain"][:, 1:].argmax(-1)
    flat = terrain == runner.task.physics_rewards.terrain_names.index("flat")
    # The training-only SONIC lanes remain a separate replay diagnostic.
    lanes = torch.ones_like(flat) if env.sonic_only is None else ~env.sonic_only
    report = {"horizon": steps, "seed": seed, "overall": paired_gains(results, lanes),
              "flat": paired_gains(results, lanes & flat), "obstacle": paired_gains(results, lanes & ~flat)}
    if runner.config.v10:
        report["response"] = diagnostic
        from triview.training.response import directions
        generator = torch.Generator(device=env.device).manual_seed(seed + 730)
        from scripts.diagnostics.gradient_v11 import directional_report, intervention_report, value_errors
        direction = directions(env.num_envs, generator, env.device)
        eps = runner.config.response_epsilon
        delta = eps * direction
        probes = report["first_action"] = {}
        for horizon in (8, 16, 32):
            if horizon > steps:
                continue
            rows, signed = {}, {-1:{}, 1:{}}
            for sign in (-1, 1):
                initial, rows[sign] = episode(runner, "none", horizon, seed, scale=1., intervention=sign * delta,
                                              trace=signed[sign] if horizon == 8 or runner.config.action_value else None)
                torch.testing.assert_close(initial, start, atol=1.e-5, rtol=1.e-5)
            if horizon in center["probes"]:
                grad = directional_report(center["probes"][horizon],rows,signed,direction,eps,terrain,
                                          runner.task.physics_rewards.terrain_names,horizon)
                if runner.config.action_value:
                    report.setdefault("gradient", {})[f"h{horizon}"] = grad
                else:
                    report["gradient"] = grad
            a, b = rows[1], rows[-1]
            ok = lanes & a["valid"] & b["valid"]
            result = probes[f"h{horizon}"] = {"samples": int(ok.sum())}
            if ok.any():
                def difference(key):
                    return (a[key] - b[key])[ok]
                wm, real = difference("wm_return"), difference("newton_return")
                decided = (wm.abs() > .001) & (real.abs() > .001)
                result.update(wm_gain=float(wm.mean()), newton_gain=float(real.mean()),
                              mae=float((wm - real).abs().mean()), near_zero=int((~decided).sum()),
                              wm_control=float(difference("wm_control_cost").mean()),
                              newton_control=float(difference("newton_control_cost").mean()),
                              bootstrap=float(difference("wm_bootstrap").mean()),
                              wm_terminal_disagreement=float(difference("wm_termination").abs().mean()),
                              newton_terminal_disagreement=float(difference("termination").abs().mean()))
                if decided.any():
                    result["sign_agreement"] = float((wm[decided].sign() == real[decided].sign()).float().mean())
        if extended:
            probe = center["probe"]
            g = probe["raw"]
            size = g.norm(dim=-1,keepdim=True)
            unit = torch.where((size>1.e-8) & torch.isfinite(size), g / size.clamp_min(1.e-8), 0.)
            delta = torch.zeros_like(delta)
            delta[probe["ids"]] = eps * 29**.5 * unit
            signed = {-1:{}, 1:{}}
            if runner.config.action_value and steps==32:
                steps = 64
                _,_ = episode(runner,"none",steps,seed,scale=1.,trace=center,newton_only=True)
            for sign in (-1, 1):
                initial,_ = episode(runner, "none", steps, seed, scale=1., intervention=sign*delta,
                                    trace=signed[sign], newton_only=True)
                torch.testing.assert_close(initial,start,atol=1.e-5,rtol=1.e-5)
            report["along_gradient"] = intervention_report(probe,center,signed[1],signed[-1],steps)
            if steps>=32:
                report["value"] = value_errors(center,lanes,32)
    return report


def training_evaluation(runner):
    """Use the upcoming full RSI boundary. Evaluation steps never enter replay or telemetry."""
    from triview.sim.logging.metrics import EpisodeMetrics

    env = runner.env
    original = env.telemetry, env.training_features, env.motion_bank.pinned_start
    counters = env.common_step_counter, env.numerical_resets
    modes = [(mod, mod.training) for root in (runner.model, runner.policy) for mod in root.modules()]
    try:
        env.telemetry, env.training_features, env.motion_bank.pinned_start = EpisodeMetrics(env), False, True
        with frozen_parameters(runner.model, runner.policy, runner.critic), torch.random.fork_rng(devices=[runner.device]):
            report = paired_evaluation(runner, 42 + runner.rank)
            if runner.config.action_value:
                from triview.evaluation.value_step import replay_reference
                from triview.training.action_value import Costs
                from scripts.diagnostics.value_direction import audit
                reference = replay_reference(runner.replay,runner.model.sensor,runner.policy,
                                             runner.layout, Costs.from_metadata(runner.metadata), depth=runner.model.depth)
                report["action_value"] = audit(runner,episode,4242 + runner.rank,reference)
            return report
    finally:
        env.telemetry, env.training_features, env.motion_bank.pinned_start = original
        env.common_step_counter, env.numerical_resets = counters
        for module, training in modes:
            module.training = training
        runner.adapter.capture = None


def evaluate(runner, args):
    saved = torch.load(args.v1_eval, weights_only=True, map_location="cpu", mmap=True)
    from triview.rssm.trajectory import TrajectoryConfig

    if TrajectoryConfig.from_saved(saved["metadata"]["trajectory"]) != runner.policy.actor.config:
        raise ValueError("Incompatible evaluation trajectory")
    for key in (
        "architecture",
        "runner_version",
        "policy_architecture",
        "sonic_sha256",
        "dynamics_config",
        "contact_sources",
        "reward_groups",
        "smoothness_weights",
        "slow_threshold",
        "command",
    ):
        if saved["metadata"].get(key) != runner.metadata[key]:
            raise ValueError(f"Incompatible evaluation checkpoint field {key}")
    for key in (("policy", "world_model", "critic") if runner.config.v9 else ("policy", "world_model")):
        runner.modules[key].load_state_dict(saved["modules"][key], strict=True)
        runner.modules[key].requires_grad_(False).eval()
    if runner.config.calibrated:
        runner.target_critic.load_state_dict(saved["modules"]["target_critic"])
    if runner.config.bounded_critic and saved["metadata"]["critic_contract"] != runner.metadata["critic_contract"]:
        raise ValueError("Incompatible critic contract")
    if runner.config.dual_response:
        runner.action_clip.load_state_dict(saved["runner_state"]["action_clip"])
    for name, weight in runner.policy.base.state_dict().items():
        torch.testing.assert_close(weight, runner.base_before[name], atol=0, rtol=0)
    report = dict(
        seed=args.seed,
        checkpoint=str(args.v1_eval),
        steps=args.eval_steps,
        hardware=torch.cuda.get_device_name(),
        modes={},
    )
    film = None
    if args.eval_film_checkpoint:
        from scripts.export import load_controller
        from triview.rssm.policy import SensorController

        legacy = torch.load(args.eval_film_checkpoint, weights_only=True, map_location="cpu", mmap=True)
        film = load_controller(legacy, args.sonic_base).to(runner.device)
        if not isinstance(film, SensorController) or not film.policy.feedback:
            raise ValueError("Expected a historical checkpoint with FiLM enabled")
        report["film_checkpoint"] = str(args.eval_film_checkpoint)
    if runner.config.v10 and "response" in saved["metadata"]:
        runner.metadata["response"] = saved["metadata"]["response"]
    runner.env.training_features = False  # keep terrain fixed on auto-reset
    runner.adapter.install()
    try:
        if args.training_paired_audit:
            from scripts.diagnostics.async_audit import evaluate_checkpoint
            evaluate_checkpoint(runner, saved)
            return
        if args.value_direction_audit:
            from triview.evaluation.value_step import calibrate
            from scripts.diagnostics.value_direction import audit
            from types import SimpleNamespace
            if not runner.config.action_value or args.eval_steps != 32:
                raise ValueError("Value audit requires a v1.12–v1.15 checkpoint and --eval-steps=32")
            ref = calibrate(saved,SimpleNamespace(sensor=runner.model.sensor, policy=runner.policy, depth=runner.model.depth))
            report["value_direction"] = audit(runner,episode,args.seed,ref)
            (runner.run_dir/"value_direction.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            return
        if args.reward_direction_audit:
            from scripts.diagnostics.reward_direction import audit
            if not runner.config.v11 or args.eval_steps != 32:
                raise ValueError("Use a v1.11 checkpoint and --eval-steps=32 for reward direction audits")
            report["reward_direction"] = audit(runner, episode, args.seed)
            (runner.run_dir / "reward_direction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            return
        if runner.config.v9:
            report["paired"] = paired_evaluation(runner, args.seed, min(32, args.eval_steps))
            print(f"[v1.{runner.metadata['runner_version']}-paired]", report["paired"]["overall"], flush=True)
        for mode in args.eval_modes or ("base", "none"):
            initial, result = episode(runner, mode, args.eval_steps, args.seed, film)
            if not report["modes"]:
                start = initial
                report["motion_keys"] = [runner.env.motion_bank.keys[i] for i in start[2][:, 1].tolist()]
                # Matching motion names alone cannot establish identical initial conditions.
                report["start_sha256"] = {
                    key: hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                    for key, x in zip(("state", "physics", "reference_id", "memory", "context"), start)
                }
            else:
                torch.testing.assert_close(initial, start, atol=1.0e-5, rtol=1.0e-5)
            report["modes"][mode] = result
            print(f"[V1-eval] {mode} {result['overall']}", flush=True)
    finally:
        runner.adapter.uninstall()
    reference = report["modes"]["none"]
    for mode, result in report["modes"].items():
        if mode == "none":
            continue
        difference = torch.tensor(result["returns"]) - torch.tensor(reference["returns"])
        complete = torch.tensor(result["complete"]) & torch.tensor(reference["complete"])
        result.update(
            paired_gain=float(difference.mean()),
            improved=float((difference > 0).float().mean()),
            complete_pairs=int(complete.sum()),
            complete_gain=float(difference[complete].mean()) if complete.any() else None,
        )
    (runner.run_dir / "v1_eval.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
