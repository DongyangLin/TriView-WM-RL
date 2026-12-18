"""Paired velocity-bin terrain evaluation with optional frozen residuals."""

from __future__ import annotations


def run(argv=None):
    import argparse
    import hashlib
    import json
    import math
    import os
    from copy import deepcopy
    from pathlib import Path
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-start", type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--terrain", type=str, required=True)
    parser.add_argument("--policy", choices=("base", "residual"), required=True)
    parser.add_argument("--variant-count", type=int, default=8)
    parser.add_argument("--blind-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    asset_root = Path(
        os.environ.get(
            "UNITREE_ISAAC_ASSET_ROOT",
            "/opt/ci/ws0001/ws_build_0001/isaac_assets_local/Assets/Isaac/5.1",
        )
    )
    if asset_root.is_dir():
        args.kit_args = " ".join(
            [args.kit_args or ""]
            + [
                f"--/persistent/isaac/asset_root/{key}={asset_root}"
                for key in ("default", "cloud", "nvidia")
            ]
        ).strip()
    app = AppLauncher(args).app
    import gymnasium as gym
    import torch
    import yaml
    from isaaclab.envs import mdp as isaac_mdp
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
    from isaaclab.sensors import RayCasterCfg, patterns
    from isaaclab.terrains import TerrainGeneratorCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.math import euler_xyz_from_quat, quat_apply
    import unitree_rl_lab.tasks
    from rsl_rl.modules.actor_critic import ActorCritic
    from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
    from rsl_rl.modules.perceptive_sonic_teacher.utils import reshape_proprio_sequence
    from unitree_rl_lab.tasks.locomotion.env_cfg.sonic_compatible_velocity_env_cfg import (
        SonicCompatibleObservationsCfg,
        SonicCompatibleVelocityPlayEnvCfg,
    )
    from unitree_rl_lab.tasks.locomotion.sonic_compat import physical_target_to_sonic_action
    from unitree_rl_lab.tasks.perceptive_sonic.mdp import perceptive_rewards as rewards
    from unitree_rl_lab.tasks.perceptive_sonic.mdp.terrain_height_query import (
        make_height_query_for_env,
    )
    from unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg import (
        PerceptiveSonicSceneCfg,
    )
    from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import (
        PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG,
    )

    @configclass
    class TerrainScanObservationsCfg(ObservationGroupCfg):
        height_scan = ObservationTermCfg(
            func=isaac_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.history_length = 1
            self.flatten_history_dim = False
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class BlindResidualObservationsCfg(SonicCompatibleObservationsCfg):
        teacher_perception: TerrainScanObservationsCfg = TerrainScanObservationsCfg()

    def load_policy_contract(blind: Path, residual: Path) -> dict:

        def load(path, name):
            with (path.parent / "params" / name).open() as handle:
                return yaml.load(handle, Loader=yaml.UnsafeLoader)

        be, re = (load(blind, "env.yaml"), load(residual, "env.yaml"))
        ba, ra = (load(blind, "agent.yaml"), load(residual, "agent.yaml"))
        for label, x, y in (
            ("robot/actuator", be["scene"]["robot"], re["scene"]["robot"]),
            (
                "joint action",
                be["actions"]["JointPositionAction"],
                re["actions"]["JointPositionAction"],
            ),
            ("decimation", be["decimation"], re["decimation"]),
            ("simulation dt", be["sim"]["dt"], re["sim"]["dt"]),
            ("runner clip", ba["clip_actions"], ra["clip_actions"]),
        ):
            if x != y:
                raise RuntimeError(f"Base and residual disagree on {label}")
        if (
            ba["clip_actions"] is not None
            or be["actions"]["JointPositionAction"]["clip"] is not None
        ):
            raise RuntimeError("The action path must be unclipped before joint scaling")
        policy = ra["policy"]
        if policy["trunk_input"] != "ctx_a_proprio" or policy["cross_attn_query"] not in ("foot_xy_dual", "proprio_only"):
            raise RuntimeError("Residual checkpoint is not a reference-free model")
        return policy

    def load_blind(path: Path, device: torch.device) -> ActorCritic:
        state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        model = ActorCritic(
            960,
            int(state["critic.0.weight"].shape[1]),
            29,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        )
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    def load_residual(path: Path, policy: dict, device: torch.device):
        from locomotion_residual import load_residual as load_external_residual
        encoder, adaptor, latent_dim, scale = load_external_residual(path, policy, device)
        return encoder, adaptor, latent_dim, scale

    def terrain_height_query(base):
        query = getattr(base, "_blind_eval_height_query", None)
        if query is None:
            query = make_height_query_for_env(base)
            base._blind_eval_height_query = query
        return query

    def terrain_relative_base_height(base, minimum_height: float) -> torch.Tensor:
        root = base.scene["robot"].data.root_pos_w
        ground = terrain_height_query(base).sample_heights(root[:, :2])
        return ~torch.isfinite(ground) | (root[:, 2] - ground < float(minimum_height))

    def lift_reset_feet(base, ids: torch.Tensor, clearance_m: float = 0.06):
        robot = base.scene["robot"]
        foot_ids = robot.find_bodies(
            ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )[0]
        feet = robot.data.body_pos_w[ids][:, foot_ids]
        ground = (
            terrain_height_query(base)
            .sample_heights(feet[..., :2].reshape(-1, 2))
            .reshape(len(ids), 2)
        )
        if not torch.isfinite(ground).all():
            raise RuntimeError("Invalid reset terrain height under foot")
        lift = (clearance_m - (feet[..., 2] - ground)).clamp_min(0).amax(dim=1)
        state = robot.data.root_state_w[ids].clone()
        state[:, 2] += lift
        robot.write_root_state_to_sim(state, env_ids=ids)
        base.scene.write_data_to_sim()
        base.sim.forward()

    def summarize(rows: list[dict]) -> dict:
        n = len(rows)
        frames = sum((row["valid_frames"] for row in rows))
        early_frames = sum((row["early_valid_frames"] for row in rows))
        contacts = sum((row["stance_samples"] for row in rows))
        touchdowns = sum((row["touchdowns"] for row in rows))
        slips = sum((row["slip_samples"] for row in rows))
        div = lambda x, y: None if y == 0 else x / y
        return {
            "n": n,
            "traversal_rate": div(sum((row["traversed"] for row in rows)), n),
            "survival_rate": div(sum((row["survived"] for row in rows)), n),
            "hard_failure_rate": div(sum((row["hard_fail"] for row in rows)), n),
            "mean_progress_m": div(sum((row["progress_m"] for row in rows)), n),
            "speed_mae_m_s": div(sum((row["speed_abs_error_sum"] for row in rows)), frames),
            "speed_mae_first_2s_m_s": div(
                sum((row["early_speed_abs_error_sum"] for row in rows)), early_frames
            ),
            "speed_rmse_m_s": None
            if frames == 0
            else math.sqrt(sum((row["speed_sq_error_sum"] for row in rows)) / frames),
            "stance_support_fraction": div(
                sum((row["stance_support_sum"] for row in rows)), contacts
            ),
            "stance_slip_speed_m_s": div(sum((row["slip_speed_sum"] for row in rows)), slips),
            "first_contact_force_mean_n": div(
                sum((row["touchdown_force_sum"] for row in rows)), touchdowns
            ),
            "short_recontacts_per_touchdown": div(
                sum((row["short_recontacts"] for row in rows)), touchdowns
            ),
            "touchdowns": touchdowns,
            "roll_rms_deg": None
            if frames == 0
            else math.sqrt(sum((row["roll_sq_sum"] for row in rows)) / frames) * 180 / math.pi,
            "pitch_rms_deg": None
            if frames == 0
            else math.sqrt(sum((row["pitch_sq_sum"] for row in rows)) / frames) * 180 / math.pi,
            "valid_frames": frames,
        }

    def main() -> None:
        schedule_data = args.schedule.expanduser().resolve().read_bytes()
        schedule = json.loads(schedule_data)
        specs = [
            row
            for row in schedule["episodes"]
            if row["terrain"] == args.terrain
            and args.variant_start
            <= row["geometry_variant"]
            < args.variant_start + args.variant_count
        ]
        variants = int(schedule["geometry_variants_per_cell"])
        bins = tuple(schedule["speed_bins"])
        if (
            args.variant_start < 0
            or args.variant_count < 1
            or args.variant_start + args.variant_count > variants
        ):
            raise ValueError("Variant batch is outside the fixed schedule")
        if len(specs) != len(schedule["levels"]) * args.variant_count * len(bins):
            raise RuntimeError("Terrain schedule is incomplete")
        blind_path = args.blind_checkpoint.expanduser().resolve()
        residual_path = args.residual_checkpoint.expanduser().resolve()
        policy_cfg = load_policy_contract(blind_path, residual_path)
        cfg = SonicCompatibleVelocityPlayEnvCfg()
        cfg.scene.num_envs = len(specs)
        cfg.sim.device = args.device or "cuda:0"
        cfg.scene.robot.spawn.usd_dir = str((args.output.parent / ".robot_usd" / args.output.stem).resolve())
        cfg.seed = int(schedule["seed"])
        cfg.episode_length_s = 25.0
        native_obs = cfg.observations
        cfg.observations = BlindResidualObservationsCfg()
        cfg.observations.policy = native_obs.policy
        cfg.observations.critic = native_obs.critic
        cfg.observations.foot_query = native_obs.foot_query
        cfg.observations.policy.enable_corruption = False
        from locomotion_residual import configure_matched_depth
        configure_matched_depth(cfg)
        scene = PerceptiveSonicSceneCfg()
        cfg.scene.height_scanner = deepcopy(scene.height_scanner)
        cfg.scene.left_height_scanner = deepcopy(scene.left_height_scanner)
        cfg.scene.right_height_scanner = deepcopy(scene.right_height_scanner)
        source = PECP_SONIC_V8N8_LEGACY_UNSEEN_TERRAIN_CFG
        square = source.normal_sub_terrains
        strip = source.strip_sub_terrains
        bank = square if args.terrain in square else strip
        sub = deepcopy(bank[args.terrain])
        sub.proportion = 1.0
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=int(schedule["seed"]) + 997 * args.variant_start,
            size=tuple(source.normal_size if bank is square else source.strip_size),
            border_width=20.0,
            num_rows=12,
            num_cols=args.variant_count * len(bins),
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            difficulty_range=(0.0, 1.0),
            curriculum=True,
            use_cache=False,
            sub_terrains={args.terrain: sub},
        )
        cfg.scene.terrain.max_init_terrain_level = 0
        cfg.curriculum.terrain_levels = None
        cfg.terminations.base_height.func = terrain_relative_base_height
        cfg.commands.base_velocity.resampling_time_range = (1000000000.0, 1000000000.0)
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.ranges = cfg.commands.base_velocity.limit_ranges
        cfg.commands.base_velocity.ranges.lin_vel_x = (0.2, 1.0)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands.base_velocity.debug_vis = False
        yaw = math.pi if args.terrain.startswith("long_") else 0.0
        lateral_jitter = 0.08 if args.terrain.startswith("long_") else 0.2
        cfg.events.reset_base.params["pose_range"] = {
            "x": (-0.2, 0.2),
            "y": (-lateral_jitter, lateral_jitter),
            "yaw": (yaw, yaw),
        }
        for name in (
            "physics_material",
            "add_joint_default_pos",
            "base_com",
            "randomize_rigid_body_mass",
            "push_robot",
        ):
            if hasattr(cfg.events, name):
                setattr(cfg.events, name, None)
        gym.register(
            id="BlindBaseVelocityBinnedEval-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )
        env = gym.make("BlindBaseVelocityBinnedEval-v0", cfg=cfg)
        base = env.unwrapped
        if (
            base.command_manager.active_terms != ["base_velocity"]
            or base.cfg.curriculum.terrain_levels is not None
        ):
            raise RuntimeError(
                "Evaluation must use only velocity commands and no terrain-level updates"
            )
        level = torch.tensor(
            [s["terrain_level"] for s in specs], device=base.device, dtype=torch.long
        )
        col = torch.tensor(
            [
                (s["geometry_variant"] - args.variant_start) * len(bins)
                + next((i for i, (name, _) in enumerate(bins) if name == s["speed_bin"]))
                for s in specs
            ],
            device=base.device,
            dtype=torch.long,
        )
        speed = torch.tensor(
            [s["command_vx_m_s"] for s in specs], device=base.device, dtype=torch.float32
        )
        ground = base.scene.terrain
        ground.terrain_levels[:] = level
        ground.terrain_types[:] = col
        ground.env_origins[:] = ground.terrain_origins[level, col]
        base.scene.env_origins[:] = ground.env_origins
        original_reset = base._reset_idx

        def reset_with_clearance(env_ids):
            original_reset(env_ids)
            ids = torch.as_tensor(env_ids, device=base.device, dtype=torch.long)
            base.scene.write_data_to_sim()
            base.sim.forward()
            lift_reset_feet(base, ids)

        base._reset_idx = reset_with_clearance
        command = base.command_manager.get_term("base_velocity")
        original_resample = command._resample_command

        def pinned_command(env_ids):
            original_resample(env_ids)
            command.vel_command_b[env_ids, 0] = speed[env_ids]
            command.vel_command_b[env_ids, 1:] = 0.0

        command._resample_command = pinned_command
        robot = base.scene["robot"]
        action_term = base.action_manager.get_term("JointPositionAction")
        if (
            tuple(action_term._joint_names) != G1_29DOF_JOINT_ORDER
            or action_term.cfg.clip is not None
        ):
            raise RuntimeError("Joint action contract differs from the blind checkpoint")
        blind = load_blind(blind_path, base.device)
        encoder, adaptor, latent_dim, residual_scale = load_residual(
            residual_path, policy_cfg, base.device
        )
        torch.manual_seed(int(schedule["seed"]))
        observations, _ = env.reset()
        if not torch.allclose(command.vel_command_b[:, 0], speed):
            raise RuntimeError(
                "Velocity command history was not pinned before the first observation"
            )
        torch.testing.assert_close(observations["policy"][:, 87], speed, atol=1e-06, rtol=0)
        initial_root_state = robot.data.root_state_w.clone()
        initial_joint_state = torch.cat((robot.data.joint_pos, robot.data.joint_vel), dim=-1).clone()
        initial = robot.data.root_pos_w[:, :2].clone()
        unit = initial.new_tensor((1.0, 0.0, 0.0)).expand(len(specs), -1)
        heading = quat_apply(robot.data.root_quat_w, unit)[:, :2]
        heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        initial_relative = initial - base.scene.env_origins[:, :2]
        dt = float(base.step_dt)
        target_m = float(schedule["target_progress_m"])
        deadline = torch.ceil((target_m / speed + float(schedule["deadline_margin_s"])) / dt).long()
        active = torch.ones(len(specs), dtype=torch.bool, device=base.device)
        passed = torch.zeros_like(active)
        hard_fail = torch.zeros_like(active)
        exited_corridor = torch.zeros_like(active)
        progress_last = torch.zeros(len(specs), device=base.device)
        max_lateral = torch.zeros_like(progress_last)
        elapsed = torch.zeros(len(specs), dtype=torch.long, device=base.device)
        valid_frames = torch.zeros_like(elapsed)
        early_frames = torch.zeros_like(elapsed)
        speed_abs = torch.zeros_like(progress_last)
        early_speed_abs = torch.zeros_like(progress_last)
        speed_sq = torch.zeros_like(progress_last)
        roll_sq = torch.zeros_like(progress_last)
        pitch_sq = torch.zeros_like(progress_last)
        support_sum = torch.zeros_like(progress_last)
        stance_samples = torch.zeros_like(progress_last)
        slip_sum = torch.zeros_like(progress_last)
        slip_samples = torch.zeros_like(progress_last)
        touchdown_count = torch.zeros_like(elapsed)
        touchdown_force_sum = torch.zeros_like(progress_last)
        short_recontact = torch.zeros_like(elapsed)
        last_touch_step = torch.full((len(specs), 2), -1000, dtype=torch.long, device=base.device)
        term_reason = [""] * len(specs)
        sensor = base.scene["contact_forces"]
        contact_ids = sensor.find_bodies(
            ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )[0]
        foot_ids = robot.find_bodies(
            ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )[0]
        scanners = (base.scene["left_height_scanner"], base.scene["right_height_scanner"])
        max_inverse_error = 0.0
        try:
            for step in range(int(deadline.max().item())):
                policy_obs = observations["policy"]
                if policy_obs.shape != (len(specs), 960):
                    raise RuntimeError(f"Blind observation shape: {policy_obs.shape}")
                with torch.no_grad():
                    blind_action = blind.act_inference(policy_obs)
                    physical = blind_action * action_term._scale + action_term._offset
                    canonical = physical_target_to_sonic_action(
                        physical, action_term._joint_names, action_term._offset, action_term._scale
                    )
                    max_inverse_error = max(
                        max_inverse_error, float((canonical - blind_action).abs().max().item())
                    )
                    if max_inverse_error > 1e-05:
                        raise RuntimeError(
                            "Blind action does not map exactly to residual action coordinates"
                        )
                    if args.policy == "residual":
                        proprio = torch.cat(
                            (
                                policy_obs[:, :30],
                                policy_obs[:, 90:380],
                                policy_obs[:, 380:670],
                                policy_obs[:, 670:960],
                                policy_obs[:, 30:60],
                            ),
                            dim=-1,
                        )
                        proprio = reshape_proprio_sequence(proprio, 10, 93, (3, 29, 29, 29, 3))
                        terrain_tokens = encoder(observations[encoder.external_perception_group])
                        delta = adaptor(
                            canonical,
                            canonical.new_zeros(len(specs), 1, latent_dim),
                            terrain_tokens,
                            proprio,
                            foot_xy_scanner=observations["foot_query"],
                        )
                        actions = canonical + residual_scale * delta
                    else:
                        actions = canonical
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Non-finite policy action")
                    before = active.clone()
                    observations, _, terminated, truncated, _ = env.step(actions)
                    done = (terminated | truncated).bool().reshape(-1)
                    good = before & ~done
                    valid_frames += good.long()
                    velocity_error = robot.data.root_lin_vel_b[:, 0] - speed
                    speed_abs += velocity_error.abs() * good
                    if step < 100:
                        early_frames += good.long()
                        early_speed_abs += velocity_error.abs() * good
                    speed_sq += velocity_error.square() * good
                    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
                    roll_sq += roll.square() * good
                    pitch_sq += pitch.square() * good
                    displacement = robot.data.root_pos_w[:, :2] - initial
                    progress = (displacement * heading).sum(dim=-1)
                    lateral = torch.abs(
                        displacement[:, 0] * -heading[:, 1] + displacement[:, 1] * heading[:, 0]
                    )
                    progress_last = torch.where(good, progress, progress_last)
                    max_lateral = torch.maximum(
                        max_lateral, torch.where(good, lateral, torch.zeros_like(lateral))
                    )
                    corridor_limit = 0.55 if args.terrain.startswith("long_") else 4.5
                    exited_corridor |= good & (max_lateral > corridor_limit)
                    forces = torch.linalg.norm(sensor.data.net_forces_w[:, contact_ids, :], dim=-1)
                    contact = forces > 15.0
                    gaps = torch.stack(
                        [
                            rewards._foot_gaps(robot, int(foot_ids[i]), scanners[i], -0.035)
                            for i in range(2)
                        ],
                        dim=1,
                    )
                    support = (gaps.abs() < 0.02).float().mean(dim=-1)
                    sample = good[:, None] & contact
                    support_sum += (support * sample).sum(dim=-1)
                    stance_samples += sample.sum(dim=-1)
                    slip = torch.linalg.vector_norm(
                        robot.data.body_lin_vel_w[:, foot_ids, :2], dim=-1
                    )
                    slip_sum += (slip * sample).sum(dim=-1)
                    slip_samples += sample.sum(dim=-1)
                    first = (
                        sensor.compute_first_contact(dt)[:, contact_ids] & contact & good[:, None]
                    )
                    touchdown_count += first.sum(dim=-1)
                    touchdown_force_sum += (forces * first).sum(dim=-1)
                    short_recontact += (first & (step - last_touch_step < 15)).sum(dim=-1)
                    last_touch_step = torch.where(
                        first, torch.full_like(last_touch_step, step), last_touch_step
                    )
                    new_pass = good & (progress >= target_m) & ~exited_corridor
                    passed |= new_pass
                    new_fail = before & done
                    hard_fail |= new_fail
                    if bool(new_fail.any()):
                        terms = base.termination_manager._last_episode_dones[new_fail]
                        names = base.termination_manager.active_terms
                        for env_id, row in zip(
                            new_fail.nonzero(as_tuple=True)[0].tolist(), terms.tolist()
                        ):
                            term_reason[env_id] = ",".join(
                                (name for name, flag in zip(names, row) if flag)
                            )
                    timed_out = before & ~new_pass & ~new_fail & (step + 1 >= deadline)
                    finished = new_pass | new_fail | timed_out
                    elapsed = torch.where(finished, torch.full_like(elapsed, step + 1), elapsed)
                    active &= ~finished
                    if step == 0 or (step + 1) % 100 == 0:
                        print(
                            f"[eval] {args.policy} {args.terrain} step={step + 1} active={int(active.sum())} passed={int(passed.sum())} hard_fail={int(hard_fail.sum())}",
                            flush=True,
                        )
                    if not bool(active.any()):
                        break
        except BaseException:
            import traceback

            traceback.print_exc()
            raise
        finally:
            import sys

            sys.stdout.flush()
            sys.stderr.flush()
            env.close()
        if bool(active.any()):
            raise RuntimeError("Evaluation stopped with unfinished episodes")
        cpu = lambda value: value.detach().cpu().tolist()
        arrays = {
            "traversed": cpu(passed),
            "survived": cpu(~hard_fail),
            "hard_fail": cpu(hard_fail),
            "progress_m": cpu(progress_last),
            "max_lateral_m": cpu(max_lateral),
            "elapsed_steps": cpu(elapsed),
            "valid_frames": cpu(valid_frames),
            "early_valid_frames": cpu(early_frames),
            "speed_abs_error_sum": cpu(speed_abs),
            "speed_sq_error_sum": cpu(speed_sq),
            "early_speed_abs_error_sum": cpu(early_speed_abs),
            "roll_sq_sum": cpu(roll_sq),
            "pitch_sq_sum": cpu(pitch_sq),
            "stance_support_sum": cpu(support_sum),
            "stance_samples": cpu(stance_samples),
            "slip_speed_sum": cpu(slip_sum),
            "slip_samples": cpu(slip_samples),
            "touchdowns": cpu(touchdown_count),
            "touchdown_force_sum": cpu(touchdown_force_sum),
            "short_recontacts": cpu(short_recontact),
        }
        rows = []
        for i, spec in enumerate(specs):
            row = dict(spec)
            row.update(
                {
                    key: float(values[i]) if isinstance(values[i], float) else int(values[i])
                    for key, values in arrays.items()
                }
            )
            row["termination_reason"] = term_reason[i]
            row["initial_xy_relative_m"] = [float(v) for v in initial_relative[i].tolist()]
            row["initial_root_state"] = initial_root_state[i].tolist()
            row["initial_joint_state"] = initial_joint_state[i].tolist()
            row["deadline_steps"] = int(deadline[i].item())
            rows.append(row)
        summary = {
            "policy": args.policy,
            "terrain": args.terrain,
            "schedule": str(args.schedule.resolve()),
            "schedule_sha256": hashlib.sha256(schedule_data).hexdigest(),
            "variant_start": args.variant_start,
            "variant_count": args.variant_count,
            "terrain_seed": int(schedule["seed"]) + 997 * args.variant_start,
            "blind_checkpoint": str(blind_path),
            "residual_checkpoint": str(residual_path),
            "action_inverse_max_error": max_inverse_error,
            "residual_input": encoder.external_perception_group,
            "depth_protocol": "stacked10_lazy25Hz_skip3_delay0to1_matched_all_policies",
            "overall": summarize(rows),
            "by_speed_bin": {
                name: summarize([row for row in rows if row["speed_bin"] == name])
                for name, _ in bins
            },
            "by_level": {
                str(level): summarize([row for row in rows if row["terrain_level"] == level])
                for level in schedule["levels"]
            },
            "episodes": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[eval] complete {args.policy} {args.terrain} n={len(rows)} traversal={summary['overall']['traversal_rate']:.4f} survival={summary['overall']['survival_rate']:.4f}",
            flush=True,
        )

    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        app.close()


import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Velocity-bin evaluation: schedule, run, merge", add_help=False
    )
    parser.add_argument("command", choices=("schedule", "run", "merge"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    if args.command == "schedule":
        from prepare_evaluations import locomotion_main

        return locomotion_main(remaining)
    if args.command == "merge":
        from merge_eval_batches import locomotion_main

        return locomotion_main(remaining)
    return run(remaining)


if __name__ == "__main__":
    main()
