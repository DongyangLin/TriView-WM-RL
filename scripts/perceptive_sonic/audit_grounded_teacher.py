"""Inspect saved WM replay and compare disposable copies. Never update a training run."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--check-graph", action="store_true")
comparison = parser.add_mutually_exclusive_group()
comparison.add_argument("--compare-calibration", type=Path, nargs="+", metavar="OTHER_CKPT",
                    help="Run a paired 64-update loss ablation on disposable WM copies, evaluate separate replay")
comparison.add_argument("--compare-contact", type=Path, metavar="FUTURE_CKPT",
                        help="Ablate v19 contact losses on disposable copies, validate on later replay")
parser.add_argument("--contact-updates", type=int, default=96)
parser.add_argument("--contact-weights", type=float, nargs=3, metavar=("VELOCITY", "PHASE", "STUMBLE"))
add_launcher_args(parser)
args = parser.parse_args()
sys.path[:0] = [str(ROOT / "rsl_rl"), str(args.sonic_root)]
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_motion import TeacherMotionBank
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import (
    original_sonic_robot_cfg, make_native_scene_cfg, make_native_sim_cfg,
)
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import fingerprint_terrain_mesh
from unitree_rl_lab.tasks.perceptive_sonic.world_model_compact_bridge import CompactTeacherAdapter
from rsl_rl.world_model_teacher.compact_model import CompactModelConfig, CompactWorldModel
from rsl_rl.world_model_teacher.compact_replay import CompactReplayConfig, CompactReplay
from rsl_rl.world_model_teacher.compact_loss import compact_multistep_loss
from rsl_rl.world_model_teacher.execution import configure_execution
from rsl_rl.world_model_teacher.rotations import quat_to_mat, yaw_mat, so3_log
from rsl_rl.world_model_teacher.state import PhysicalState


@torch.no_grad()
def orientation_report(saved):
    """Compare archived command targets with the current-frame formulation."""
    from rsl_rl.world_model_teacher.hybrid_reward import aligned_body_rotations
    from rsl_rl.world_model_teacher.reference_context import seed_fields
    from rsl_rl.world_model_teacher.compact_contract import CompactLayout
    data = saved["replay"]["data"]
    layout = CompactLayout(saved["replay"]["config"]["reward_term_names"])
    target = seed_fields(layout, data["context"])["orientation_target"]
    valid = data["valid"]
    paired = valid[:-1] & valid[1:] & data["continuation"][:-1]
    paired &= (data["episode_id"][1:] == data["episode_id"][:-1])
    paired &= (data["episode_step"][1:] == data["episode_step"][:-1]+1)
    same = (target[1:] == target[:-1]).flatten(2).all(-1)
    generation, motion, frame = data["reference_id"][valid].unbind(-1)
    rotation = quat_to_mat(data["state"][valid][:, 3:7])
    cached = target[valid]
    errors, foot_stats = [], []
    measured = data["auxiliary_target"][valid][:, 10:16].reshape(-1, 2, 3).norm(dim=-1) > 15.
    for g in generation.unique().tolist():
        e = saved["runner_state"]["reference_cache"][g]
        for rows in (generation == g).nonzero().flatten().split(8192):
            idx = e["offsets"][motion[rows]] + frame[rows]
            new = aligned_body_rotations(rotation[rows], quat_to_mat(e["bodies"][idx, :, 3:7]))
            diff = new.transpose(-1, -2) @ quat_to_mat(cached[rows])
            errors.append(so3_log(diff).norm(dim=-1))
            ref = e["contact"][idx, :, 0] > .5
            foot_stats.append(torch.stack([ref.sum(), (~ref & measured[rows]).sum(), (~ref).sum()]))
    angle = torch.cat(errors)
    stance, loaded_swing, swing = torch.stack(foot_stats).sum(0)
    return dict(valid_pairs=int(paired.sum()), unchanged=int((paired & same).sum()),
                median_rad=float(angle.median()), mean_rad=float(angle.mean()),
                over_04=float((angle > .4).float().mean()), reference_stance=float(stance/(stance+swing)),
                measured_stance=float(measured.float().mean()), loaded_in_swing=float(loaded_swing/swing.clamp_min(1)))


@torch.no_grad()
def rollout(model, task, batch, *, current_heading):

    state = PhysicalState(*(x[:, 0] for x in batch.state))
    mask = batch.mask()
    valid = mask[:, 0]
    memory = task.layout.memory(batch.memory)
    predicted_memory = batch.memory[:, 0]
    if tuple(task.analytic_names) != tuple(batch.reward_names):
        raise ValueError("Different reward orders")
    report = {}
    for t in range(mask.shape[1]):
        xi = batch.physics[:, t]
        _, height, inside, contact = task.terrain_contact_observation(state, xi)
        valid = valid & mask[:, t] & inside & contact.valid
        pred = model(state, height, task.actuator_target(batch.action[:, t], xi),
                     task.physics.normalize(xi), task.actuator_target(memory["previous_action"][:, t], xi),
                     contact, friction=task.contact_friction(xi))
        result = task.step(model, pred, batch.context[:, t], predicted_memory, xi, batch.action[:, t],
                           batch.control[:, t], source_rotation=state.rotation if current_heading else None)
        predicted_memory = result.next_memory
        state = pred.state
        if t + 1 not in (1, 4, 8, 16, 32):
            continue
        truth = PhysicalState(*(x[:, t] for x in batch.next_state))
        raw = batch.auxiliary_target[:, t, 10:16].reshape(-1, 2, 3)
        force = (yaw_mat(truth.rotation)[:, None] @ raw.unsqueeze(-1)).squeeze(-1)
        def mae(x):
            return float(x[valid].abs().mean())
        row = dict(count=int(valid.sum()), real_prefix=int(mask[:, t].sum()),
                   root_l2_m=mae((state.position-truth.position).norm(dim=-1)),
                   rot_rad=mae(so3_log(state.rotation.transpose(-1,-2) @ truth.rotation).norm(dim=-1)),
                   joint_rad=mae(state.joint_position-truth.joint_position),
                   v_mps=mae(state.linear_velocity-truth.linear_velocity),
                   normal_N=mae(force-pred.normal_contact_force))
        for key, v in zip(("true", "model"), (force, pred.normal_contact_force)):
            row[key+"_loaded"] = float((v[valid].norm(dim=-1)>15).float().mean())
        real = batch.reward_components[valid, t]
        imagined = result.analytic_components[valid]
        row["reward"] = dict(real=float(real.sum(-1).mean()), imagined=float(imagined.sum(-1).mean()),
                             mae=float((imagined.sum(-1)-real.sum(-1)).abs().mean()))
        means = torch.stack([real.mean(0), imagined.mean(0), (imagined - real).abs().mean(0)], -1)
        row["terms_real_predicted_mae"] = dict(zip(batch.reward_names, means.tolist(), strict=True))
        report[t+1] = row
    return report


def compare_calibration(model, task, replay, saved, paths, terrain_hash):
    """Paired local ablation with frozen normalizers, no policy or checkpoint updates."""
    from copy import deepcopy
    from dataclasses import replace
    from rsl_rl.world_model_teacher.dynamics_graph import DynamicsGraph
    device = next(model.parameters()).device
    cfg = saved["metadata"]["config"]
    settings = (cfg["wm_batch"], cfg["wm_window"], device)
    held = {}
    for path in paths:
        other = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (other["metadata"].get("scene_fingerprint", terrain_hash) != terrain_hash or
                other["metadata"]["schema_id"] != saved["metadata"]["schema_id"]):
            raise ValueError("Validation replay geometry/schema mismatch")
        candidate = CompactReplay(replay.config, schema_id=replay.schema_id)
        candidate.load_state_dict(other["replay"])
        held[str(path)] = candidate
    groups = {}
    for coef in (0., .1, .25):
        copy = deepcopy(model)
        copy.config = replace(model.config, force_calibration=coef)
        optimizer = torch.optim.Adam(copy.parameters(), lr=cfg["lr"])
        optimizer.load_state_dict(deepcopy(saved["optimizers"]["world_model"]))
        groups[coef] = (DynamicsGraph(copy, task), optimizer)
    torch.manual_seed(args.seed)
    output = {}
    for step in range(65):
        if step:
            batch = replay.sample_dynamics_batch(*settings)
            for graph, optimizer in groups.values():
                optimizer.zero_grad(set_to_none=True)
                graph.backward(batch)
                torch.nn.utils.clip_grad_norm_(graph.parameters, 1., error_if_nonfinite=True)
                optimizer.step()
        if step not in (0, 16, 64):
            continue
        for name, validation in held.items():
            # Repeat the same validation windows at each step for both treatments.
            with torch.random.fork_rng(devices=[device]):
                torch.cuda.manual_seed(args.seed+1)
                totals = {k: {} for k in groups}
                for _ in range(16):
                    sample = validation.sample_dynamics_batch(*settings)
                    for coef, (graph, _) in groups.items():
                        result = graph.backward(sample)
                        for key, value in result.items():
                            if key == "state_mse" or key.startswith(("contact/force15/", "contact/stumble/", "contact/stumble_stairs/")):
                                totals[coef][key] = totals[coef].get(key, 0.) + value
                output.setdefault(name, {})[step] = {
                    coef: {k: float(v) for k, v in metrics.items()} for coef, metrics in totals.items()}
                print("[calibration]", name, step, flush=True)
    return {"updates": 64, "validation_batches": 16, "batch": list(settings[:2]), "measurements_sum": output}


def main():
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    meta = saved["metadata"]
    dev = args.device or "cuda:0"
    cfg = meta["config"]
    configure_execution(cfg["amp"], cfg["tf32"])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    bank = TeacherMotionBank(meta["motion_root"], args.sonic_root, num_envs=meta["num_envs"],
                             device=dev, max_motions=16)
    robot, source = original_sonic_robot_cfg(args.sonic_root, ROOT / ".cache/world_model_native_scene")
    scene_cfg = make_native_scene_cfg(robot, num_envs=meta["num_envs"], full_terrain=True)
    sim_cfg = make_native_sim_cfg(dev, args)
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        scene = instantiate(scene_cfg)
        sim.reset()
        scene.update(.005)
        env = NativeTeacherFEnv(scene, sim, robot, None, quaternion_ops=qops, motion_bank=bank, training_features=True)
        adapter = CompactTeacherAdapter(env, height_query=env.geometry_query,
            scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query), urdf=source["urdf"])
        if adapter.schema_id != meta["schema_id"]:
            raise ValueError("Replay and scene schemas differ")
        if meta.get("scene_fingerprint", adapter.scene_fingerprint) != adapter.scene_fingerprint:
            raise ValueError("Terrain mesh differs from the training checkpoint")
        task = adapter.task
        task.register_buffer("action_scale", env.action_scale.detach().clone(), persistent=False)
        task.load_state_dict(saved["modules"]["task"])
        model = CompactWorldModel(CompactModelConfig(**meta["dynamics_config"]),
                                 task.analytic.kinematics.contact_joint_mask).to(dev)
        model.load_state_dict(saved["modules"]["world_model"])
        data = saved["replay"]
        replay = CompactReplay(CompactReplayConfig(**dict(data["config"], device=dev)), schema_id=data["schema_id"])
        replay.load_state_dict(data)
        adapter.reference_cache.load_state_dict(saved["runner_state"]["reference_cache"])
        replay.context_resolver = lambda identity, origin, seed: adapter.reference_cache.contexts(
            task.layout, identity, origin, seed, 0, adapter.foot_ref_ids)[0]
        torch.manual_seed(args.seed)
        batch = replay.sample_dynamics_batch(cfg["wm_batch"], cfg["wm_window"], dev)
        if args.compare_contact:
            from world_model_contact_audit import compare_contact
            from unitree_rl_lab.tasks.perceptive_sonic.world_model_runner import TeacherFTrainingConfig
            defaults = TeacherFTrainingConfig()
            weights = args.contact_weights or (defaults.foot_velocity_coef, defaults.contact_phase_coef, defaults.stumble_coef)
            experiment = compare_contact(model, task, replay, saved, adapter, args, weights)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(experiment, indent=2, allow_nan=False)+"\n")
            return
        if args.compare_calibration:
            experiment = compare_calibration(model, task, replay, saved, args.compare_calibration,
                                             adapter.scene_fingerprint)
            experiment["source"] = str(args.checkpoint)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(experiment, indent=2, allow_nan=False)+"\n")
            return
        window = replay.sample_windows(4096, 32)
        roll = replay.to_world_model_batch(window, dev)
        report = {"checkpoint": str(args.checkpoint), "terrain": adapter.scene_fingerprint,
                  "terrain_hash_verified": "scene_fingerprint" in meta,
                  "scope": "in-sample open loop under recorded actions, no optimizer",
                  "orientation": orientation_report(saved),
                  "rollout": rollout(model, task, roll, current_heading=meta["runner_version"] >= 18)}
        del window, roll
        print("[replay]", report["orientation"], report["rollout"][32]["reward"], flush=True)
        times = []
        for i in range(5):
            torch.cuda.synchronize()
            before = time.perf_counter()
            model.zero_grad(set_to_none=True)
            loss = compact_multistep_loss(model, task, batch)
            loss["loss"].backward()
            torch.cuda.synchronize()
            times.append(time.perf_counter()-before)
        report.update(wm_loss=float(loss["log_loss"]), wm_forward_backward_s=times,
                      grad_norm=float(torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])))
        print("[timing]", times, flush=True)
        if args.check_graph:
            from rsl_rl.world_model_teacher.dynamics_graph import DynamicsGraph
            graph = DynamicsGraph(model, task)
            graph_times = []
            errors = []
            for _ in range(4):
                b = replay.sample_dynamics_batch(cfg["wm_batch"], cfg["wm_window"], dev)
                model.zero_grad(set_to_none=True)
                ref = compact_multistep_loss(model, task, b)
                ref["loss"].backward()
                gradients = [p.grad for p in graph.parameters]
                torch.cuda.synchronize()
                begin = time.perf_counter()
                out = graph.backward(b)
                torch.cuda.synchronize()
                graph_times.append(time.perf_counter() - begin)
                for name, val in out.items():
                    torch.testing.assert_close(val, ref[name].detach(), atol=1.e-5, rtol=1.e-5)
                diff = torch.cat([(p.grad-g).flatten() for p, g in zip(graph.parameters, gradients, strict=True)])
                scale = torch.cat([g.flatten() for g in gradients]).norm()
                errors.append(float(diff.norm()/scale.clamp_min(1.e-8)))
                if not errors[-1] < 1.e-3:
                    raise ValueError(f"Graph gradient relative error {errors[-1]}")
            report.update(graph_s=graph_times, graph_relative_grad_error=errors)
            print("[graph]", graph_times, errors, flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
