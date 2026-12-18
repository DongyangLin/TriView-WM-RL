# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Teacher F reference/path/sidecar state for native fixture and live MotionLib.

Shares tracking_z path and cache methods; live rows retain their own motion
identity, start frame, length and original sidecar offsets.
"""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .teacher_reference_state import TeacherPathReferenceState, refresh_relative_body_buffers
from .teacher_reset_state import reset_teacher_reward_caches


class TeacherFReferenceState(TeacherPathReferenceState):
    def __init__(self, scene, sim, fixture_path, initialization, *, quaternion_ops, motion_bank=None):
        self.motion_bank = motion_bank
        archive = np.load(fixture_path, allow_pickle=False) if motion_bank is None else None
        metadata = json.loads(str(archive["metadata"])) if archive is not None else initialization["provider"]
        if metadata.get("teacher_profile") != "Paper_baseline1EnvCfg":
            raise ValueError("Native reference adapter requires the Teacher F / PaperBaseline1 fixture")
        self.profile = "Paper_baseline1EnvCfg"
        self.device, self.robot = scene.device, scene["robot"]
        self.num_envs = self.robot.data.joint_pos.torch.shape[0]
        self._env = SimpleNamespace(scene=scene, sim=sim, device=self.device, num_envs=self.num_envs, common_step_counter=0)
        # Read the original task's exact body selection without importing old
        # sensor/Isaac2 modules or inventing a second tracked-body list.
        source = Path(__file__).with_name("perceptive_sonic_env_cfg.py")
        nodes = ast.parse(source.read_text()).body
        node = next(n for n in nodes if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_SONIC_BODY_NAMES")
        names = tuple(ast.literal_eval(node.value))
        self.cfg = SimpleNamespace(body_names=names, rebase_rsi_xy_to_env_origin=True)
        constants = {n.targets[0].id: ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("_NUM_FUTURE_FRAMES", "_DT_FUTURE_REF_FRAMES")}
        self.num_bodies = len(names)
        self.num_future_frames = int(constants["_NUM_FUTURE_FRAMES"])
        self.frame_skips = int(constants["_DT_FUTURE_REF_FRAMES"] // (1./metadata["target_fps"]))
        self._robot_indices = [list(self.robot.body_names).index(name) for name in names]
        self.cfg.anchor_body = "pelvis"
        if motion_bank is None:
            all_names = archive["body_names"].tolist()
            selected = [all_names.index(name) for name in names]
            joint_order = [archive["joint_names"].tolist().index(name) for name in self.robot.joint_names]
            self._joint_position = torch.as_tensor(archive["all_joint_position"][:, joint_order], dtype=torch.float32, device=self.device)
            self._joint_velocity = torch.as_tensor(archive["all_joint_velocity"][:, joint_order], dtype=torch.float32, device=self.device)
            self._sequence = {}
            for label, key in (("position", "all_body_position"), ("quaternion", "all_body_quaternion"),
                               ("linear_velocity", "all_body_linear_velocity"), ("angular_velocity", "all_body_angular_velocity")):
                self._sequence[label] = torch.as_tensor(archive[key][:, selected], dtype=torch.float32, device=self.device)
            self.total_frames = self._sequence["position"].shape[0]
            self.motion_num_steps = torch.full((self.num_envs,), self.total_frames, device=self.device, dtype=torch.long)
            self.motion_lib = SimpleNamespace(
                get_time_step_total=lambda ids: torch.full_like(ids, self.total_frames),
                get_body_pos_w=lambda ids, frames: self._sequence["position"][frames.long()])
            self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            starts = torch.tensor(metadata["frame_indices"], device=self.device)
            self.motion_start_time_steps = starts[torch.arange(self.num_envs, device=self.device) % len(starts)].clone()
        else:
            if tuple(names) != motion_bank.body_names or tuple(self.robot.joint_names) != motion_bank.joint_names:
                raise ValueError("Live motion body/joint convention differs from Teacher F")
            self.motion_lib = motion_bank.lib
            self.motion_ids = initialization["motion_ids"].clone()
            self.motion_start_time_steps = initialization["start_frames"].clone()
            self.motion_num_steps = self.motion_lib.get_time_step_total(self.motion_ids)
        self.time_steps = torch.zeros_like(self.motion_start_time_steps)
        self.motion_completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.motion_anchor_body_index = 0
        self.rsi_xy_anchor = torch.tensor(initialization["rsi_xy_anchor"], device=self.device)
        self._rsi_xy_rebase_active = True
        self._traj_buf_ready = False
        self._path_prog_commit_step = self._traj_sync_step = -1
        self._ops = quaternion_ops
        if motion_bank is None:
            self.reference_contact_events = SimpleNamespace(
                frame_offsets=torch.tensor([0, self.total_frames], device=self.device),
                contact_mask=torch.as_tensor(archive["contact_mask"], device=self.device),
                contact_confidence=torch.as_tensor(archive["contact_confidence"], device=self.device))
            if self.reference_contact_events.contact_mask.shape != (self.total_frames, 2):
                raise ValueError("Sidecar frame/foot layout differs from the Teacher motion sequence")
        else:
            self.reference_contact_events = motion_bank.sidecars
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(names), 4, device=self.device)
        self.reference_anchor_z_offset = torch.zeros(self.num_envs, device=self.device)
        self.reset_reference_caches(torch.arange(self.num_envs, device=self.device))

    def _rsi_xy_rebase_enabled(self):
        return True

    def _frames(self):
        return torch.minimum(self.raw_absolute_frame().clamp(min=0), self.motion_num_steps-1).long()

    def _raw(self, label, frames):
        if self.motion_bank is None:
            return self._sequence[label][frames]
        getters = {"position": "get_body_pos_w", "quaternion": "get_body_quat_w",
                   "linear_velocity": "get_body_lin_vel_w", "angular_velocity": "get_body_ang_vel_w"}
        ids = self.motion_ids if frames.ndim == 1 else self.motion_ids[:, None].expand_as(frames)
        result = getattr(self.motion_lib, getters[label])(ids.reshape(-1), frames.reshape(-1))
        return result.reshape(*frames.shape, self.num_bodies, result.shape[-1])

    @property
    def body_pos_w(self):
        value = self._raw("position", self._frames()) + self._env.scene.env_origins[:, None, :]
        value[..., :2] -= self.rsi_xy_anchor[:, None, :]
        return value

    @property
    def body_quat_w(self):
        return self._raw("quaternion", self._frames())

    @property
    def body_lin_vel_w(self):
        return self._raw("linear_velocity", self._frames())

    @property
    def body_ang_vel_w(self):
        return self._raw("angular_velocity", self._frames())

    @property
    def future_time_steps(self):
        offsets = torch.arange(self.num_future_frames, device=self.device)*self.frame_skips
        return torch.minimum((self.raw_absolute_frame()[:, None]+offsets).clamp(min=0), self.motion_num_steps[:, None]-1).long()

    @property
    def future_joint_reference(self):
        # Preserve original TrackingCommand.command_multi_future then the
        # non_flatten observation reshape: [ALL q | ALL qd] -> (10,58).
        if self.motion_bank is None:
            position = self._joint_position[self.future_time_steps].reshape(self.num_envs, -1)
            velocity = self._joint_velocity[self.future_time_steps].reshape(self.num_envs, -1)
        else:
            frames = self.future_time_steps.reshape(-1)
            ids = self.motion_ids[:, None].expand(-1, self.num_future_frames).reshape(-1)
            position = self.motion_lib.get_dof_pos(ids, frames).reshape(self.num_envs, -1)
            velocity = self.motion_lib.get_dof_vel(ids, frames).reshape(self.num_envs, -1)
        return torch.cat((position, velocity), -1).reshape(self.num_envs, self.num_future_frames, 58)

    @property
    def body_pos_w_multi_future(self):
        value = self._raw("position", self.future_time_steps)+self._env.scene.env_origins[:, None, None, :]
        value[..., :2] -= self.rsi_xy_anchor[:, None, None, :]
        return value.reshape(self.num_envs, -1)

    @property
    def body_quat_w_multi_future(self):
        return self._raw("quaternion", self.future_time_steps).reshape(self.num_envs, -1)

    @property
    def body_lin_vel_w_multi_future(self):
        return self._raw("linear_velocity", self.future_time_steps).reshape(self.num_envs, -1)

    @property
    def body_ang_vel_w_multi_future(self):
        return self._raw("angular_velocity", self.future_time_steps).reshape(self.num_envs, -1)

    @property
    def anchor_pos_w(self):
        return self.body_pos_w[:, 0]

    @property
    def anchor_quat_w(self):
        return self.body_quat_w[:, 0]

    @property
    def anchor_lin_vel_w(self):
        return self.body_lin_vel_w[:, 0]

    @property
    def anchor_ang_vel_w(self):
        return self.body_ang_vel_w[:, 0]

    @property
    def robot_body_pos_w(self):
        return self.robot.data.body_link_pose_w.torch[:, self._robot_indices, :3]

    @property
    def robot_body_quat_w(self):
        value = self.robot.data.body_link_pose_w.torch[:, self._robot_indices, 3:7]
        return torch.cat((value[..., 3:], value[..., :3]), -1)

    @property
    def robot_body_lin_vel_w(self):
        return self.robot.data.body_com_vel_w.torch[:, self._robot_indices, :3]

    @property
    def robot_body_ang_vel_w(self):
        return self.robot.data.body_com_vel_w.torch[:, self._robot_indices, 3:]

    @property
    def robot_anchor_pos_w(self):
        return self.robot.data.root_link_pose_w.torch[:, :3]

    @property
    def robot_anchor_quat_w(self):
        value = self.robot.data.root_link_pose_w.torch[:, 3:7]
        return torch.cat((value[:, 3:], value[:, :3]), -1)

    @property
    def robot_anchor_lin_vel_w(self):
        return self.robot.data.root_com_vel_w.torch[:, :3]

    @property
    def robot_anchor_ang_vel_w(self):
        return self.robot.data.root_com_vel_w.torch[:, 3:]

    @torch.no_grad()
    def reset_reference_caches(self, env_ids):
        """Remaining reset order from tracking_z._finalize_reset_geometry.

        Caller must first apply RSI geometry for these rows. Reference poses,
        velocities and sampling identity are not changed by cache reset.
        """
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        refresh_relative_body_buffers(self, env_ids, quat_mul=self._ops.quat_mul, quat_inv=self._ops.quat_inv,
                                      get_heading_q=self._ops.get_heading_q, quat_apply=self._ops.quat_apply)
        self.reference_anchor_z_offset[env_ids] = (self.robot_anchor_pos_w[env_ids, 2]-self.anchor_pos_w[env_ids, 2]).detach()
        self.ensure_traj_buffers()
        self._rebuild_aligned_ref_paths(env_ids)
        self._reset_robot_hist(env_ids)
        self.traj_robot_xy_hist[env_ids, 0] = self.robot_anchor_pos_w[env_ids, :2]
        self.traj_robot_hist_len[env_ids] = 1
        projected, _ = self.project_robot_onto_ref_path(self.robot_anchor_pos_w[:, :2])
        self.traj_s_proj_prev[env_ids] = projected[env_ids]
        self.traj_s_target_prev[env_ids] = self.ref_path_target_arclength()[env_ids]
        reset_teacher_reward_caches(self._env, env_ids)

    def advance_reference(self):
        """Call after current-step reward, matching command_manager.compute order."""
        self.motion_completed = self.raw_absolute_frame()+1 >= self.motion_num_steps
        self.time_steps = torch.minimum(self.time_steps+1, self.motion_num_steps-1-self.motion_start_time_steps)
        # Tracking targets belong to the newly selected command frame, not
        # the RSI frame. Freeze this heading for the upcoming transition.
        self.refresh_orientation_target()

    def refresh_orientation_target(self):
        reference = self.body_quat_w
        delta = self._ops.quat_mul(self.robot_anchor_quat_w, self._ops.quat_inv(reference[:, 0]))
        heading = self._ops.get_heading_q(delta)
        self.body_quat_relative_w.copy_(self._ops.quat_mul(heading[:, None].expand_as(reference), reference))
