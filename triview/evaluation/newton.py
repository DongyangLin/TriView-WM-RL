"""Run a pinned episode per Newton lane with the deployment controller."""

import json

import torch

from triview.sim.backend.rotations import quat_apply, quat_inv, quat_mul
from triview.sim.env import TriViewEnv
from triview.sim.motion.bank import MotionBank
from triview.sim.motion.reference import MotionReference
from triview.sim.task.spawn import standing_root_z
from triview.sim.terrain.mesh import MeshQueries, TorsoDepth
from triview.training.reference import MotionInputProvider
from triview.training.rotations import quat_to_mat
from triview.training.state import PhysicalState
from .behavior_observer import BehaviorObserver
from .metrics_core import EpisodeMetricAccumulator, finalize_episode_row
from .schedule import STRIPS, quotas, terrain_indices


class ScheduledMotions(MotionBank):
    def __init__(self, root, sonic_root, keys, **kwargs):
        self.requested = keys
        super().__init__(root, sonic_root, **kwargs)
        if list(self.keys) != keys:
            raise ValueError("Motion loader changed the requested key order")
        self.index = {key: i for i, key in enumerate(keys)}

    def _load_motions(self):
        index = {str(k): i for i, k in enumerate(self.lib._motion_data_keys)}
        ids = torch.tensor([index[k] for k in self.requested], dtype=torch.long)
        self.lib.load_motions(random_sample=False, is_evaluation=True, _override_sample_idxes=ids)

    def pin(self, scene, rows, window):
        terrain = scene.terrain
        columns = terrain.cfg.terrain_generator.column_type_names()
        levels = [r["terrain_level"] for r in rows]
        terrain.terrain_levels.copy_(torch.tensor(levels, device=self.device))
        terrain.terrain_types.copy_(torch.tensor(terrain_indices(rows, columns), device=self.device))
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        origins[:, :2] += origins.new_tensor([r["spawn_offset_xy"] for r in rows])
        terrain.env_origins.copy_(origins)
        scene.env_origins.copy_(origins)
        self.ids = torch.tensor([self.index[r["motion_key"]] for r in rows], device=self.device)
        self.starts = torch.tensor([r["motion_start_step"] for r in rows], device=self.device)
        self.strip = torch.tensor([r["terrain_name"] in STRIPS for r in rows], device=self.device)
        lengths = self.lib.get_motion_num_steps(self.ids)
        if not torch.equal(lengths, self.lib.get_time_step_total(self.ids)):
            raise ValueError("Evaluation requires 50 Hz motion frames")
        return torch.tensor(quotas(rows, lengths.tolist(), window), device=self.device)

    def sample(self, count, horizon):
        from gear_sonic.trl.utils.torch_transform import get_heading_q

        if count != len(self.ids):
            raise ValueError("Scheduled batches only reset at a full boundary")
        sample = self.frames_at(self.ids, self.starts, horizon)
        sample["noise_cfg"] = None
        heading = quat_inv(get_heading_q(sample["body_quaternion"][:, 0]))
        heading[~self.strip] = heading.new_tensor([1.0, 0.0, 0.0, 0.0])
        self.heading = heading
        for key in ("body_quaternion", "body_linear_velocity", "body_angular_velocity"):
            sample[key] = self.rotate(sample[key])
        return sample

    def rotate(self, value):
        heading = self.heading.view(len(value), *([1] * (value.ndim - 2)), 4).expand(*value.shape[:-1], 4)
        return quat_mul(heading, value) if value.shape[-1] == 4 else quat_apply(heading, value)


class ScheduledReference(MotionReference):
    def _raw(self, label, frames):
        value = super()._raw(label, frames)
        if label != "position":
            return self.motion_bank.rotate(value)
        # Rotate about the motion start, before MotionReference rebases onto the tile.
        pivot = torch.nn.functional.pad(self.rsi_xy_anchor, (0, 1)).view(len(value), *([1] * frames.ndim), 3)
        return self.motion_bank.rotate(value - pivot) + pivot


class EvaluationEnv(TriViewEnv):
    reference_type = ScheduledReference

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, filter_contacts=True)
        # Quotas control clip ends. Only fall-like terms can veto success.
        terms = self.termination_manager.terms
        self.termination_manager.terms = {name: terms[name] for name in ("anchor_ori", "bad_orientation")}
        self.body = self.scene["robot"]
        self.torso = self.body.body_names.index("torso_link")
        self.feet = [self.body.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
        self.camera = TorsoDepth(MeshQueries(self.geometry_query._mesh))
        self.provider = MotionInputProvider(None, self.default_position, self.body.data.default_joint_vel)

    def snap_feet(self):
        ids = torch.arange(self.num_envs, device=self.device)
        feet = self.body.data.body_pos_w[:, self.feet]
        heights = self.geometry_query.sample_heights(feet[..., :2])
        if not torch.isfinite(heights).all():
            raise ValueError("Scheduled foot spawn missed the evaluation mesh")
        robot = self.native_scene["robot"]
        pose = robot.data.root_link_pose_w.torch.clone()
        pose[:, 2] = standing_root_z(pose[:, 2], heights.amax(-1), feet[..., 2])
        robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.native_scene.write_data_to_sim()
        self.sim.forward()
        self.native_scene.update(0.0)
        self.reference.reset_reference_caches(ids)

    def inputs(self):
        data, cmd = self.body.data, self.reference
        rotation = quat_to_mat(data.root_quat_w)
        state = PhysicalState(
            data.root_pos_w,
            rotation,
            data.root_lin_vel_w,
            data.root_ang_vel_w,
            data.joint_pos,
            data.joint_vel,
        )
        frame = self.provider.proprio(state, self.action_manager.action)
        relative = rotation.transpose(-1, -2)[:, None] @ quat_to_mat(
            cmd._raw("quaternion", cmd.future_time_steps)[:, :, 0]
        )
        command = torch.cat((cmd.future_joint_reference, relative[..., :2].flatten(-2)), -1)
        return frame, command

    @torch.no_grad()
    def evaluate(self, rows, limits, controller, base, metadata):
        self.snap_feet()
        n, cmd = self.num_envs, self.reference
        active = torch.arange(n, device=self.device) < len(rows)
        acc = EpisodeMetricAccumulator(n, self.device, self.step_dt)
        acc.initialize_path_state(cmd, active=active, quotas=limits)
        behavior = BehaviorObserver(self, cmd, limits, self.step_dt)
        behavior.observe(active, torch.zeros_like(acc.steps), seed=True)
        cache = controller.initial(n) if controller is not None else None
        reset = torch.ones_like(active)
        if hasattr(self, "student"):
            delay = torch.rand(n, device=self.device)
        offsets = torch.zeros(n, 6, device=self.device)
        rate_sum = offsets.new_zeros(n)
        correction = offsets.new_zeros(n,3) if metadata.get("policy_action")=="sensor_value_ascent" else None
        pairs = [
            [self.body.joint_names.index(f"{side}_{part}_joint") for side in ("left", "right")]
            for part in ("hip_pitch", "knee", "ankle_pitch")
        ]
        indices = torch.tensor(pairs, device=self.device)
        for step in range(int(limits.max())):
            frame, command = self.inputs()
            if controller is None:
                history = (
                    frame[:, None].expand(-1, 10, -1)
                    if not step
                    else torch.cat((history[:, 1:], frame[:, None]), 1)
                )
                action = nominal = base(history, command)
            else:
                data = self.body.data
                extra = ()
                if hasattr(self, "student"):
                    fresh = torch.full_like(reset, step % 2 == 0)
                    if step % 2 == 0:
                        depth = self.student.capture(data.body_link_pos_w, quat_to_mat(data.body_link_quat_w), fresh)
                    extra = fresh, delay
                else:
                    depth = self.camera(
                        data.body_pos_w[:, self.torso], quat_to_mat(data.body_quat_w[:, self.torso])
                    )
                observation = torch.cat((frame[:, :61], frame[:, -3:]), -1)
                action, *cache = controller(
                    *cache, self.action_manager.action, reset, observation, depth, command, *extra
                )
                nominal = cache[3] if len(cache) >= 5 else controller.policy.base(cache[2], command)
                if correction is not None:
                    correction += torch.where(active[:,None],controller.metrics,0.)
                reset.zero_()
            if step:
                rate = (action - previous_action).norm(dim=-1) / self.step_dt
                rate_sum += torch.where(active, rate, 0.)
            previous_action = action.clone()
            delta = torch.where(active[:, None], action - nominal, 0.0)
            norm = delta.norm(dim=-1)
            joint_offset = self.action_scale * delta
            offsets[:, 0] += norm
            offsets[:, 1] += norm.square()
            offsets[:, 2] += joint_offset.norm(dim=-1)
            offsets[:, 3:] += joint_offset[:, indices].abs().mean(-1)
            self.step_physics(torch.where(active[:, None], action, self.hold_action))
            if (active & self._wm_numerical_invalid).any():
                raise FloatingPointError(f"Invalid active simulation state at step {step}")
            cmd.advance_reference()
            tm = self.termination_manager
            acc.update(self, cmd, dones=tm.terminated, timeouts=tm.time_outs, active=active)
            active &= acc.alive
            behavior.observe(active, acc.steps * self.step_dt)
            active &= limits > step + 1
            if not active.any():
                break
        behavior.acc.finish()
        offsets /= acc.steps.clamp_min(1)[:, None]
        offsets[:, 1] = (offsets[:, 1] - offsets[:, 0].square()).clamp_min(0.0).sqrt()
        values = offsets.tolist()
        rates = (rate_sum / (acc.steps - 1).clamp_min(1)).tolist()
        if correction is not None:
            correction = correction.tolist()
        results = []
        for i, spec in enumerate(rows):
            meta = dict(spec)
            meta["scheduled_episode_steps"] = meta.pop("episode_steps")
            meta["motion_family"] = meta.pop("tags")["motion_family"]
            meta["spawn_offset_xy"] = json.dumps(meta["spawn_offset_xy"])
            meta.update(metadata, executed_step_quota=int(limits[i]))
            row = finalize_episode_row(acc, i, meta=meta)
            row.update(
                zip(
                    (
                        "mean_delta_a_norm",
                        "std_delta_a_norm",
                        "mean_joint_offset_from_sonic_l2",
                        "mean_abs_hip_pitch_offset_from_sonic",
                        "mean_abs_knee_offset_from_sonic",
                        "mean_abs_ankle_pitch_offset_from_sonic",
                    ),
                    values[i],
                    strict=True,
                )
            )
            row["mean_action_rate_l2"] = rates[i] if row["steps"] > 1 else None
            if correction is not None:
                row.update(zip(("value_accepted_sum","value_predicted_gain_sum","value_rms_sum"),correction[i],strict=True))
            row["residual_diag_steps"] = int(row["steps"])
            row.update(
                behavior.acc.row(
                    i,
                    terrain_success=bool(row["success"]),
                    term_names=json.loads(row["termination_reasons"]),
                    episode_steps=int(row["steps"]),
                )
            )
            results.append(row)
        return results
