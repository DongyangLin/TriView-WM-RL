"""Collect and audit Newton foot contacts by collision partner, without policy updates."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch


@torch.no_grad()
def predicted_normal(task, model, replay, saved):
    """Score the original privileged one-step model with the actual action and causal prefix."""
    from scripts.perceptive_sonic.audit_triview_fit import fixed_batches
    from rsl_rl.world_model_teacher.state import PhysicalState

    model.load_state_dict(saved["modules"]["world_model"], strict=True)
    model.eval()
    results = []
    for batch in fixed_batches(replay, 4096, 1):
        state = PhysicalState(*(v[:, 0] for v in batch.state))
        physics = batch.physics[:, 0]
        prev = task.layout.memory(batch.memory)["previous_action"][:, 0]
        frame = task.mesh_frame(state, physics)
        out = model(model.start_memory(batch), state, prev, batch.action[:, 0], physics, frame, task)
        results.append(out.normal_contact_force)
    return torch.cat(results).view(replay.size, replay.config.num_envs, 2, 3).cpu()


@torch.no_grad()
def collect(runner, checkpoint, sonic_base, seed, scene_from=None, reset_seed=None, *, compact_steps=None):
    from scripts.perceptive_sonic.export_triview import load_controller
    from rsl_rl.world_model_teacher.reference_context import seed_fields

    saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    meta = saved["metadata"]
    if meta["scene_fingerprint"] != runner.metadata["scene_fingerprint"]:
        raise ValueError("Frozen audit requires the checkpoint terrain mesh")
    controller = load_controller(saved, sonic_base).to(runner.device)
    runner.model.sensor, runner.policy = controller.sensor, controller.policy
    training = meta["config"]
    runner.config = replace(
        runner.config,
        wm_only_iters=training["wm_only_iters"],
        film_delay=training["film_delay"],
        action_noise=training["action_noise"],
        residual_limit=training.get("residual_limit", 0.0),
    )
    runner.iteration = saved["iteration"] - 1
    if scene_from is not None:
        scene = torch.load(scene_from, weights_only=True, mmap=True, map_location="cpu")
        for key in ("scene_fingerprint", "physics_constants_hash", "num_envs"):
            if scene["metadata"][key] != runner.metadata[key]:
                raise ValueError(f"Scene checkpoint differs in {key}")
        runner.env.load_training_state_dict(scene["runner_state"]["environment"])
        if reset_seed is not None:
            torch.manual_seed(reset_seed)
        runner.env.reset(torch.arange(runner.env.num_envs, device=runner.device))
        runner.collector.mark_external_reset()
    runner._reset_history()
    replay = runner.replay
    steps = replay.config.steps if compact_steps is None else compact_steps
    if not 0 < steps <= replay.config.steps:
        raise ValueError("Invalid collection length")
    if replay.size or replay.ptr:
        raise ValueError("Frozen collection needs an empty replay")
    print(
        f"[contact] frozen iteration={runner.iteration} feedback={runner.policy.feedback} steps={steps}",
        flush=True,
    )
    runner.adapter.install()
    try:
        runner.collect(steps)
    finally:
        runner.adapter.uninstall()
    if replay.ptr != steps % replay.config.steps or replay.size != steps:
        raise RuntimeError("Incomplete contact replay")
    report = runner.env.wrench_recorder.report()
    if not all(
        0 <= v < (0.01 if k.endswith("_Nm") else 0.05) for k, v in report.items() if k.startswith("max_")
    ):
        raise RuntimeError(f"Contact reconstruction failed: {report}")
    payload = dict(
        iteration=runner.iteration,
        checkpoint=str(checkpoint),
        scene_from=str(scene_from) if scene_from else None,
        seed=seed,
        reset_seed=reset_seed,
        audit=report,
        feedback=runner.policy.feedback,
        action_noise=runner.config.action_noise,
        scene_fingerprint=meta["scene_fingerprint"],
        contact_sources=runner.metadata["contact_sources"],
    )
    if compact_steps is not None:
        # Retain the last solver substep used by Teacher F and the complete
        # reward time series. Do not serialize the multi-GB training replay.
        d = replay.data
        rewards = runner.task.physics_rewards
        terrain = seed_fields(runner.layout, d["context"][:steps])["terrain"]
        ratio, minimum = rewards.stumble_thresholds(terrain)
        force = d["wrench"][:steps, ..., -1, 6:]
        hits = force[..., :2].norm(dim=-1) > (force[..., 2].abs() * ratio).clamp_min(minimum)
        partner = d["wrench_by_source"][:steps, ..., -1, :, 6:8].norm(dim=-1).argmax(-1)
        names = replay.config.reward_term_names
        weight = rewards.terms[2].weight * rewards.step_dt
        torch.testing.assert_close(hits.float().sum(-1)*weight,
                                   d["reward_components"][:steps, :, names.index("foot_stumble")])
        if not d["valid"][:steps].all():
            raise RuntimeError("Invalid Newton step")
        payload.update(start={key:d[key][0].cpu().clone() for key in (
            "state","physics","reference_id","reference_origin","context","memory","sensor","action")},
            reward=d["reward"][:steps].cpu(), terminated=d["terminated"][:steps].cpu(),
            ended=d["episode_end"][:steps].cpu(), components=d["reward_components"][:steps].cpu(),
            names=names, hits=hits.cpu(), partner=partner.cpu())
        return payload
    # Preserve causal inputs together with the targets for future offline fits.
    # Tensor aliases below share the same storage in torch.save.
    payload["replay"] = replay.state_dict()
    records = payload["replay"]["data"]
    for key in ("wrench", "wrench_by_source", "contact_object_bits", "valid"):
        payload[key] = records[key]
    payload["terrain"] = seed_fields(runner.layout, records["context"])["terrain"].contiguous()
    rewards = runner.task.physics_rewards
    payload["terrain_names"] = list(rewards.terrain_names)
    payload["ratio"], payload["minimum"] = rewards.stumble_thresholds(payload["terrain"])
    payload["stumble_weight_dt"] = rewards.terms[2].weight * rewards.step_dt
    torch.save(payload, runner.run_dir / "contact_labels.pt")
    (runner.run_dir / "wrench_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[contact] {report}", flush=True)
    if runner.metadata["dynamics_config"] == meta["dynamics_config"]:
        prediction = predicted_normal(runner.task, runner.model, replay, saved)
        torch.save(prediction, runner.run_dir / "predicted_normal.pt")
        print("[contact] saved matching frozen one-step predictions", flush=True)


def metrics(values):
    if not values.numel():
        return None
    q = values.quantile(torch.tensor([0.5, 0.95]))
    return dict(mean=float(values.mean()), p50=float(q[0]), p95=float(q[1]), peak=float(values.max()))


def share_interval(subset, total):
    """Resample environment lanes, retaining both feet and each complete time series."""
    hits = total.sum((0, 2))
    n = hits.numel()
    indices = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(42))
    denominator = hits[indices].sum(1)
    good = denominator > 0
    if not good.any():
        return None
    numerator = subset.sum((0, 2))[indices].sum(1)
    shares = numerator[good] / denominator[good]
    return shares.quantile(torch.tensor([0.025, 0.975])).tolist()


def summarize(data, prediction=None):
    """Classify the original reward positives. Preserve independent labels for mixed contacts."""
    spec = data["contact_sources"]
    groups = ["terrain", "foot_pair", "other_body"]
    if spec["version"] != 1 or spec["groups"] != groups:
        raise ValueError("Unsupported contact label schema")
    names = spec["object_bits"]
    feet = [names.index(x) for x in spec["feet"]]
    pair_mask = torch.tensor([1 << i for i in reversed(feet)])[:, None]
    bits = data["contact_object_bits"]
    sources = data["wrench_by_source"]
    valid = data["valid"]
    if (bits < 0).any() or (bits >> len(names)).any() or names[0] != "terrain":
        raise ValueError("Unmapped partner")
    partner = torch.stack([(bits & 1) != 0, (bits & pair_mask) != 0, (bits & ~(1 | pair_mask)) != 0], -1)
    if (partner[..., 0, :, 1] != partner[..., 1, :, 1]).any():
        raise ValueError("Asymmetric foot pair ID")
    if ((sources[..., :3].abs().amax(-1) > 0) & ~partner).any():
        raise ValueError("Load without matching Newton object ID")
    wrench = data["wrench"]
    torch.testing.assert_close(sources.sum(-2), wrench, atol=0.01, rtol=1.0e-5)
    torch.testing.assert_close(sources[..., 0, :, 1, :3], -sources[..., 1, :, 1, :3], atol=0.01, rtol=1.0e-5)
    ratio = data["ratio"]

    def side(n, r):
        return n[..., :2].norm(dim=-1) > (r * n[..., 2].abs()).clamp_min(data["minimum"])

    normal = wrench[..., 6:]
    all_hits = side(normal, ratio[..., None]) & valid[..., None, None]
    hit = all_hits[..., -1]
    xy = normal[..., -1, :2]
    size = xy.norm(dim=-1)
    components = sources[..., -1, :, 6:]
    comp_xy = components[..., :2].norm(dim=-1)
    own = side(components, ratio[..., None]) & valid[..., None, None]
    dominant = comp_xy.argmax(-1)
    pair = hit & (dominant == 1)
    opp = hit & (xy.sum(-2).norm(dim=-1, keepdim=True) < 0.05 * size)
    correct = int((opp & pair).sum())
    report = dict(
        iteration=data["iteration"],
        scene_from=data.get("scene_from"),
        seed=data["seed"],
        feedback=data["feedback"],
        action_noise=data["action_noise"],
        scene_fingerprint=data["scene_fingerprint"],
        shape=list(valid.shape),
        audit=data["audit"],
        contact_sources=spec,
        valid_foot_steps=int(valid.sum()) * 2,
        final_hits=int(hit.sum()),
        final_env_steps=int(hit.any(-1).sum()),
        any_substep_hits=int(all_hits.any(-1).sum()),
        substep_hits=int(all_hits.sum()),
        total_xy_N=metrics(size[hit]),
        mixed_load_hits=int((hit & ((sources[..., -1, :, :3].norm(dim=-1) > 1.0).sum(-1) > 1)).sum()),
        opposing=dict(
            count=int(opp.sum()),
            true_pair=correct,
            precision=correct / int(opp.sum()) if opp.any() else None,
            recall=correct / int(pair.sum()) if pair.any() else None,
        ),
        groups={},
    )
    if "stumble_weight_dt" in data:
        replay = data["replay"]
        channel = replay["config"]["reward_term_names"].index("foot_stumble")
        actual = replay["data"]["reward_components"][..., channel]
        expected = hit.float().sum(-1) * data["stumble_weight_dt"]
        report["reward_mismatches"] = int((valid & ~torch.isclose(actual, expected, atol=1.0e-6)).sum())
        report["terminal_hits"] = int((hit & replay["data"]["terminated"][..., None]).sum())
        report["initial_level_zero"] = int((data["terrain"][0, :, 0] == 0).sum())
        report["level_zero_fraction"] = float((data["terrain"][..., 0][valid] == 0).float().mean())
        report["ratio"] = ratio.unique().tolist()
        report["minimum_N"] = float(data["minimum"])
        report["weight_dt"] = float(data["stumble_weight_dt"])
    if prediction is not None:
        if prediction.shape != normal[..., -1, :].shape or not prediction[valid].isfinite().all():
            raise ValueError("Invalid one-step normal predictions")
        forecast = prediction[..., :2].norm(dim=-1)
        detected = side(prediction, ratio) & valid[..., None]
        report.update(predicted_hits=int(detected.sum()), correct_hits=int((hit & detected).sum()))
    for i, name in enumerate(groups):
        mask = hit & (dominant == i)
        count = int(mask.sum())
        item = dict(
            dominant=count,
            dominant_env_steps=int(mask.any(-1).sum()),
            environments=int(mask.any(0).any(-1).sum()),
            share_interval=share_interval(mask, hit),
            independent=int(own[..., i].sum()),
            independent_hidden=int((own[..., i] & ~hit).sum()),
            independent_on_dominant=int((own[..., i] & mask).sum()),
            contributing=int((hit & (comp_xy[..., i] > 1.0)).sum()),
            mixed=int((mask & ((sources[..., -1, :, :3].norm(dim=-1) > 1.0).sum(-1) > 1)).sum()),
            own_xy_N=metrics(comp_xy[..., i][mask]),
            total_xy_N=metrics(size[mask]),
            above_2kN=int((mask & (size > 2000.0)).sum()),
        )
        if prediction is not None and count:
            item.update(
                recalled=int((mask & detected).sum()),
                predicted_xy_N=metrics(forecast[mask]),
                mean_abs_error_N=float((forecast[mask] - size[mask]).abs().mean()),
                amplitude_ratio=float(forecast[mask].sum() / size[mask].sum()),
                below_half=int((mask & (forecast < 0.5 * size)).sum()),
            )
        report["groups"][name] = item
    report["other_partners"] = {}
    for j, foot in enumerate(spec["feet"]):
        other_ids = bits[..., j, -1][hit[..., j] & (dominant[..., j] == 2)]
        report["other_partners"][foot] = {
            name: int(((other_ids & (1 << i)) != 0).sum())
            for i, name in enumerate(names)
            if i not in [0, *feet] and (other_ids & (1 << i)).any()
        }
    report["terrain_groups"] = {}
    for j, name in enumerate(data["terrain_names"]):
        subset = hit & (data["terrain"][..., j + 1, None] > 0.5)
        report["terrain_groups"][name] = {
            g: int((subset & (dominant == i)).sum()) for i, g in enumerate(groups)
        }
    return report


@torch.no_grad()
def compare(labels, args):
    """Score every frozen WM on identical physical states, controls and history."""
    import sys
    import warp as wp

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from scripts.perceptive_sonic.audit_triview_fit import build, configure_execution, to_device
    from scripts.perceptive_sonic.audit_triview_wrench import dataset
    from rsl_rl.triview_rssm.model import ContactRSSM, RSSMConfig

    configure_execution("none", False)
    wp.init()
    args.cache = root / ".cache/world_model_native_scene"
    args.sonic_root = root / ".local/dependencies/GEAR_SONIC"
    args.sonic_base = root / ".cache/world_model_training/sonic_release_g1.pt"
    args.batch = labels["valid"].shape[1]
    device = torch.device("cuda:0")
    replay = dataset(labels, device)
    results = {}
    for checkpoint in args.compare_checkpoints:
        saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        meta = saved["metadata"]
        if meta["scene_fingerprint"] != labels["scene_fingerprint"] or meta["schema_id"] != replay.schema_id:
            raise ValueError("Mismatch in scene or observation schema")
        if not results:
            task, initial, _ = build(saved, args)
            task = to_device(task, device)
        model = ContactRSSM(RSSMConfig(**meta["dynamics_config"]), initial.solver).to(device)
        prediction = predicted_normal(task, model, replay, saved)
        report = summarize(labels, prediction)
        score = {k: report[k] for k in ("groups", "predicted_hits", "correct_hits")}
        if checkpoint.resolve() == Path(labels["checkpoint"]).resolve():
            native = torch.load(args.directory / "predicted_normal.pt", weights_only=True, map_location="cpu")
            score["max_native_difference_N"] = float((prediction - native).abs().max())
        results[checkpoint.name] = score
    return dict(data=str(args.directory), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-checkpoints", type=Path, nargs="+")
    parser.add_argument("--mesh", type=Path)
    args = parser.parse_args()
    pred_path = args.directory / "predicted_normal.pt"
    pred = torch.load(pred_path, weights_only=True, map_location="cpu") if pred_path.exists() else None
    labels = torch.load(args.directory / "contact_labels.pt", weights_only=True, mmap=True, map_location="cpu")
    result = compare(labels, args) if args.compare_checkpoints else summarize(labels, pred)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text)
