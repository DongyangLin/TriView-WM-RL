# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""G1 motion tracking in Newton. Owns observation, reward, termination and reset state."""

import re
from types import SimpleNamespace

import torch
from isaaclab.managers import RewardTermCfg, TerminationTermCfg, SceneEntityCfg

from triview.sim.motion.reference import MotionReference
from triview.sim.task.reset import SpawnMeshQuery, initialize_from_reference
from triview.sim.rewards.config import reward_and_termination_configs
from triview.sim.backend.scene import CONTROL_DECIMATION, PHYSICS_DT
from triview.sim.backend.views import SceneView
from triview.sim.backend.numerics import STATE_ABS_LIMIT, ACCELERATION_ABS_LIMIT


def resolve_selections(params, scene):
    for value in params.values():
        if isinstance(value, SceneEntityCfg):
            value.resolve(scene)


class RewardManager:
    def __init__(self, env, cfg):
        self.env = env
        self.terms = {name: value for name, value in vars(cfg).items() if isinstance(value, RewardTermCfg)}
        from triview.training.reward_contract import REWARD_DEPENDENCIES
        if set(self.terms) != set(REWARD_DEPENDENCIES):
            raise ValueError("Native reward set differs from the 28 configured rewards")
        self.active_terms = tuple(self.terms)
        for term in self.terms.values():
            resolve_selections(term.params, env.scene)
        self._step_reward = torch.zeros(env.num_envs, len(self.terms), device=env.device)

    def get_term_cfg(self, name):
        return self.terms[name]

    def compute(self, dt):
        # Original RewardManager contract: per-term storage is weighted but
        # not dt-scaled. Scalar env.step return multiplies dt exactly once.
        for i, term in enumerate(self.terms.values()):
            value = term.func(self.env, **term.params) if term.weight != 0 else 0.
            value = torch.as_tensor(value,device=self.env.device).expand(self.env.num_envs)
            self.env._wm_numerical_invalid |= ~torch.isfinite(value)
            self._step_reward[:, i] = torch.nan_to_num(value*term.weight,nan=0.,posinf=0.,neginf=0.)
        self.env.termination_manager.terminated |= self.env._wm_numerical_invalid
        self._step_reward[self.env._wm_numerical_invalid] = 0.
        return self._step_reward.sum(-1)*dt


class TerminationManager:
    def __init__(self, env, cfg):
        self.env = env
        self.terms = {name: value for name, value in vars(cfg).items() if isinstance(value, TerminationTermCfg)}
        for term in self.terms.values():
            resolve_selections(term.params, env.scene)
            if isinstance(term.func, type):
                term.func = term.func(term, env)
        self.terminated = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.time_outs = torch.zeros_like(self.terminated)
        self.last_terms = {}

    def get_term_cfg(self, name):
        return self.terms[name]

    def compute(self):
        self.terminated.zero_()
        self.time_outs.zero_()
        for name, term in self.terms.items():
            value = term.func(self.env, **term.params).bool()
            self.last_terms[name] = value.clone()
            (self.time_outs if term.time_out else self.terminated).logical_or_(value)
        return self.terminated | self.time_outs

    def reset(self, ids):
        for term in self.terms.values():
            reset = getattr(term.func, "reset", None)
            if callable(reset):
                reset(ids)


class TriViewEnv:
    reference_type = MotionReference

    def __init__(self, scene, sim, robot_cfg, fixture_path, *, quaternion_ops, motion_bank=None, training_features=False, sonic_stride=0, filter_contacts=False):
        self.native_scene, self.scene, self.sim = scene, SceneView(scene), sim
        self.device, self.num_envs = scene.device, scene["robot"].data.joint_pos.torch.shape[0]
        self.sonic_stride = sonic_stride
        self.sonic_only = None
        if sonic_stride:
            from triview.sim.rewards.terrain import _terrain_type_names_by_column

            names = _terrain_type_names_by_column(self)
            flat = [i for i, name in enumerate(names) if name == "flat"]
            if not flat or self.num_envs < 2:
                raise ValueError("V8 collection requires flat terrain and two environment groups")
            terrain = scene.terrain
            ids = torch.arange(0, self.num_envs, sonic_stride, device=self.device)
            self.sonic_only = torch.arange(self.num_envs, device=self.device) % sonic_stride == 0
            # Leave the interleaved training environments on their original terrain columns.
            columns = terrain.terrain_types.new_tensor(flat)[torch.arange(len(ids), device=self.device) % len(flat)]
            terrain.terrain_types[ids] = columns
            terrain.terrain_levels[ids] = 0
            terrain.env_origins[ids] = terrain.terrain_origins[0, columns]
        self.decimation, self.physics_dt = CONTROL_DECIMATION, PHYSICS_DT
        self.step_dt = self.decimation * self.physics_dt
        self.max_episode_length = 1000
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.common_step_counter = 0
        self._wm_numerical_invalid = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self._wm_snapshot_invalid = self._wm_numerical_invalid.clone()
        self.numerical_resets = 0
        self.fixture_path, self.motion_bank = fixture_path, motion_bank
        self._motion_generation = motion_bank.generation if motion_bank is not None else None
        self._spawn_query = SpawnMeshQuery(scene)
        self._reward_height_query = self._spawn_query
        self.geometry_query = SpawnMeshQuery(scene, preserve_misses=True)
        self.terrain_contact_filter = None
        if training_features or filter_contacts:
            from triview.sim.backend.contact_filter import TerrainContactFilter

            manager = sim.physics_manager
            mesh_query = self.geometry_query
            self.terrain_contact_filter = TerrainContactFilter(
                manager.get_model(), mesh_query._mesh, mesh_query.mesh_prim_path,
            )
            self.terrain_contact_filter.install(manager._collision_pipeline)
        sample = motion_bank.sample(self.num_envs, self.max_episode_length) if motion_bank is not None else None
        target, _, initialization = initialize_from_reference(scene, sim, fixture_path, height_query=self._spawn_query, sample=sample)
        self.reference = self.reference_type(scene, sim, fixture_path, initialization, quaternion_ops=quaternion_ops, motion_bank=motion_bank)
        self.reference._env = self
        self.command_manager = SimpleNamespace(get_term=lambda name: self.reference if name == "motion" else None)
        self.action_manager = SimpleNamespace(action=torch.zeros_like(target), prev_action=torch.zeros_like(target))
        self._last_meta_action, self._prev_meta_action = torch.zeros_like(target), torch.zeros_like(target)
        self.reference.reset_reference_caches(torch.arange(self.num_envs, device=self.device))
        rewards, terminations = reward_and_termination_configs()
        self.termination_manager = TerminationManager(self, terminations)
        self.reward_manager = RewardManager(self, rewards)
        self.default_position = scene["robot"].data.default_joint_pos.torch.clone()
        # Original action scale is 0.25 * effort / stiffness per joint.
        scales = []
        for name in scene["robot"].joint_names:
            groups = [group for group in robot_cfg.actuators.values() if any(re.fullmatch(p, name) for p in group.joint_names_expr)]
            if len(groups) != 1:
                raise ValueError(f"Ambiguous action scaling: {name}")
            def value(field):
                raw = getattr(groups[0], field)
                if not isinstance(raw, dict):
                    return float(raw)
                values = [v for pattern, v in raw.items() if re.fullmatch(pattern, name)]
                if len(values) != 1:
                    raise ValueError(f"Ambiguous actuator field: {name}/{field}")
                return float(values[0])
            scales.append(.25*value("effort_limit_sim")/value("stiffness"))
        self.action_scale = target.new_tensor(scales)
        self.hold_action = (target-self.default_position)/self.action_scale
        self.extras = {}
        from triview.sim.logging.metrics import EpisodeMetrics
        self.telemetry = EpisodeMetrics(self)
        self.training_features = training_features
        self.dr = None
        self.curriculum_updates = 0
        if training_features:
            from triview.sim.task.randomization import DomainRandomization
            self.dr = DomainRandomization(self)
            self.hold_action.copy_((target-self.default_position)/self.action_scale)
            # COM changes alter FK velocities and cached reset geometry.
            self.reset(torch.arange(self.num_envs,device=self.device))

    def physics_context(self):
        """Read actual native parameters; do not substitute randomization ranges."""
        import warp as wp
        from triview.sim.backend.views import wxyz
        robot = self.native_scene["robot"]
        data = robot.data
        com = data.body_com_pose_b.torch
        parts = [data.body_mass.torch, data.body_inertia.torch,
                 torch.cat((com[..., :3], wxyz(com[..., 3:])), -1)]
        model = self.sim.physics_manager.get_model()
        for name in ("shape_material_mu", "shape_material_restitution", "shape_material_ke", "shape_material_kd"):
            parts.append(wp.to_torch(robot._root_view.get_attribute(name, model)[:, 0]))
        for name in ("default_joint_pos", "joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff",
                     "joint_effort_limits", "joint_vel_limits"):
            parts.append(getattr(data, name).torch)
        parts.extend((self.action_scale.expand(self.num_envs, -1), self.default_position))
        return torch.cat([part.reshape(self.num_envs, -1) for part in parts], -1).clone()

    @property
    def unwrapped(self):
        return self

    @torch.no_grad()
    def reset(self, ids, *, curriculum=False):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        self.telemetry.clear(ids)
        if hasattr(self, "landing_history"):
            self.landing_history[ids] = 0.
        external = self.scene.sensors["contact_forces"].external
        if external is not None:
            external.reset(ids)
        if curriculum and self.training_features:
            from triview.sim.task.curriculum import terrain_levels_motion_horizon
            curriculum_ids = ids if self.sonic_only is None else ids[~self.sonic_only[ids]]
            terrain_levels_motion_horizon(self, curriculum_ids)
            self.curriculum_updates += curriculum_ids.numel()
        if self.dr is not None:self.dr.reset_offsets(ids)
        sample = self.motion_bank.sample(ids.numel(), self.max_episode_length) if self.motion_bank is not None else None
        target, _, info = initialize_from_reference(self.native_scene, self.sim, self.fixture_path,
                                                         env_ids=ids, height_query=self._spawn_query, sample=sample)
        if sample is not None:
            self.reference.motion_ids[ids] = sample["motion_ids"]
            self.reference.motion_start_time_steps[ids] = sample["start_frames"]
            self.reference.motion_num_steps[ids] = self.motion_bank.lib.get_time_step_total(sample["motion_ids"])
        self.reference.time_steps[ids] = 0
        self.reference.motion_completed[ids] = False
        self.reference.rsi_xy_anchor[ids] = target.new_tensor(info["rsi_xy_anchor"])
        self.reference.reset_reference_caches(ids)
        self.termination_manager.reset(ids)
        self.episode_length_buf[ids] = 0
        for value in (self.action_manager.action, self.action_manager.prev_action, self._last_meta_action, self._prev_meta_action):
            value[ids] = 0.
        self.hold_action[ids] = (target-self.default_position[ids])/self.action_scale

    def training_state_dict(self):
        terrain = self.native_scene.terrain
        return {"terrain_levels":terrain.terrain_levels.cpu().clone(),"terrain_types":terrain.terrain_types.cpu().clone(),
                "curriculum_updates":self.curriculum_updates,"numerical_resets":self.numerical_resets,"dr":self.dr.state_dict() if self.dr is not None else None}

    def load_training_state_dict(self,state):
        terrain = self.native_scene.terrain
        levels,types = state["terrain_levels"].to(self.device),state["terrain_types"].to(self.device)
        if levels.shape != terrain.terrain_levels.shape or types.shape != terrain.terrain_types.shape:
            raise ValueError("Curriculum checkpoint environment count differs")
        if (levels<0).any() or (levels>=terrain.max_terrain_level).any():
            raise ValueError("Curriculum checkpoint terrain level invalid")
        if self.sonic_only is not None:
            fixed = self.sonic_only
            if levels[fixed].any() or not torch.equal(types[fixed], terrain.terrain_types[fixed]):
                raise ValueError("Pure SONIC terrain assignment differs from checkpoint")
        terrain.terrain_levels.copy_(levels)
        terrain.terrain_types.copy_(types)
        terrain.env_origins.copy_(terrain.terrain_origins[levels,types])
        self.curriculum_updates = int(state["curriculum_updates"])
        self.numerical_resets = int(state.get("numerical_resets",0))
        if self.dr is not None:
            self.dr.load_state_dict(state["dr"])

    @torch.no_grad()
    def reload_motions(self):
        """Original subset reload, paired with a full RSI/cache reset.

        Caller must mark the collector boundary and rebuild policy history.
        """
        if self.motion_bank is None:
            raise RuntimeError("Motion reload requires the live motion bank")
        if not self.motion_bank.reload():
            return False
        self.reference.reference_contact_events = self.motion_bank.sidecars
        self._motion_generation = self.motion_bank.generation
        self.reset(torch.arange(self.num_envs, device=self.device))
        return True

    @torch.no_grad()
    def step_physics(self, action):
        """Apply one control step and determine terminations before rewards or automatic resets."""
        if self.motion_bank is not None and self.motion_bank.generation != self._motion_generation:
            raise RuntimeError("Motion subset changed under live environments; recreate environment/collector before stepping")
        if action.shape != self.action_manager.action.shape:
            raise ValueError("Expected aligned 29-D action")
        invalid_action = (~torch.isfinite(action) | (action.abs()>STATE_ABS_LIMIT)).any(-1)
        action = torch.where(invalid_action[:,None],self.hold_action,action)
        self.action_manager.prev_action.copy_(self.action_manager.action)
        self.action_manager.action.copy_(action)
        target = self.default_position+self.action_scale*action
        self.native_scene["robot"].set_joint_position_target_index(target=target)
        contact_sensor = self.native_scene.sensors['contact_forces']
        for substep in range(self.decimation):
            self.native_scene.write_data_to_sim()
            self.sim.step(render=False)
            self.native_scene.update(self.physics_dt)
            # Isaac Lab 3's lazy sensor fills the history on data access.
            _ = contact_sensor.data
            if getattr(self, "wrench_recorder", None) is not None:
                self.wrench_recorder.record(substep)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        data = self.native_scene["robot"].data
        self._wm_numerical_invalid.copy_(self._wm_snapshot_invalid | invalid_action)
        for value,limit in ((data.body_link_pose_w.torch,STATE_ABS_LIMIT),(data.body_com_vel_w.torch,STATE_ABS_LIMIT),
                            (data.joint_pos.torch,STATE_ABS_LIMIT),(data.joint_vel.torch,STATE_ABS_LIMIT),
                            (data.joint_acc.torch,ACCELERATION_ABS_LIMIT)):
            self._wm_numerical_invalid |= ~(torch.isfinite(value) & (value.abs()<=limit)).flatten(1).all(-1)
        self.termination_manager.compute()
        self.termination_manager.terminated |= self._wm_numerical_invalid

    @torch.no_grad()
    def step(self, action):
        self.step_physics(action)
        reward = self.reward_manager.compute(self.step_dt)
        terminated = self.termination_manager.terminated.clone()
        timeout = self.termination_manager.time_outs.clone()
        invalid_ids = self._wm_numerical_invalid.nonzero(as_tuple=True)[0]
        ended = terminated | timeout
        self.telemetry.observe(reward,ended,self._wm_numerical_invalid)
        if invalid_ids.numel():
            self.numerical_resets += invalid_ids.numel()
            print(f"[WM-numerical-reset] device={self.device} step={self.common_step_counter} count={invalid_ids.numel()} total={self.numerical_resets} envs={invalid_ids[:8].tolist()}",flush=True)
        # Numerical failures have invalid replay labels, not a task outcome for
        # curriculum. Original reward/curriculum semantics stay exact elsewhere.
        self.reset((ended & ~self._wm_numerical_invalid).nonzero(as_tuple=True)[0],curriculum=True)
        self.reset(invalid_ids,curriculum=False)
        self._wm_numerical_invalid.zero_()
        self._wm_snapshot_invalid.zero_()
        self.telemetry.update_tracking()
        self.reference.advance_reference()
        self.reference.sync_traj_robot_history()
        if self.dr is not None:
            self.dr.interval()
        return {}, reward, terminated, timeout, self.extras
