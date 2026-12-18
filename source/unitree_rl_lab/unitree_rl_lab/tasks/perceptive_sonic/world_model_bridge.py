# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Opt-in runner-side snapshots for PaperBaseline1 world-model training.

No reward function is replaced or evaluated twice. A temporary compute wrapper
copies the real post-reward/pre-reset state. This file has no Isaac imports at
module load so lifecycle tests can exercise it without launching a simulator.
"""

from dataclasses import dataclass
import hashlib
import json
import copy

import torch

from rsl_rl.world_model_teacher.reward_contract import PAPER_REWARD_FUNCTION_NAMES, RewardInputLayout
from rsl_rl.world_model_teacher.state import PhysicalState, flatten_state
from rsl_rl.world_model_teacher.rotations import quat_to_mat


SIDECAR_ATTRIBUTES = (
    "_sidecar_contact_prev_expected", "_sidecar_contact_accum_actual_s", "_sidecar_contact_accum_ref_s",
    "_sidecar_contact_debounced_actual", "_sidecar_contact_debounce_on_cnt", "_sidecar_contact_debounce_off_cnt",
    "_sidecar_contact_island_rise_count", "_sidecar_contact_z_frag", "_sidecar_contact_z_dur",
)


def _tensor(value) -> torch.Tensor:
    """Explicit Torch view for Isaac2 tensors, Isaac3 ProxyArray or Warp data."""
    if isinstance(value, torch.Tensor):
        return value
    view = getattr(value, "torch", None)
    if isinstance(view, torch.Tensor):
        return view
    import warp as wp
    return wp.to_torch(value)


def require_validated_task_state_convention(data) -> None:
    """Do not silently read Isaac3 native xyzw through the Isaac2 wxyz bridge.

    Converting only the WM root quaternion would still leave task references,
    sensors, FK and reward functions inconsistent. A complete task-boundary
    adapter must be validated before enabling that backend here.
    """
    backend = getattr(data, "__backend_name__", None)
    if backend is not None:
        raise RuntimeError(
            f"Isaac Lab 3 backend {backend!r} is not validated by this wxyz task bridge; "
            "native xyzw state/reference/sensor/reward conversion is required before collection"
        )


def physical_state_from_xyzw(root_pose, root_link_velocity, joint_position, joint_velocity):
    """SuperMimic env.state conversion, retaining world XY for our tracking task.

    This converts the physical-state boundary only; it does not certify native
    command/reference/reward compatibility or enable the legacy collector.
    """
    if root_pose.shape[-1] != 7 or root_link_velocity.shape[-1] != 6:
        raise ValueError("Expected native root pose (xyz+xyzw) and link velocity (v,w)")
    q = root_pose[..., 3:7]
    wxyz = torch.cat((q[..., 3:], q[..., :3]), -1)
    return PhysicalState(root_pose[..., :3], quat_to_mat(wxyz), root_link_velocity[..., :3],
                         root_link_velocity[..., 3:], joint_position, joint_velocity)


def capture_physics_context(env) -> torch.Tensor:
    """Capture REAL randomized parameters once, not the configured ranges.

    Unsupported backend properties fail explicitly. A backend adapter must
    expose equivalent properties; silently filling nominal defaults is unsafe.
    """
    robot = env.scene["robot"]
    view, data = robot.root_physx_view, robot.data
    parts = [_tensor(getattr(view, method)()).to(env.device).reshape(env.num_envs, -1)
             for method in ("get_masses", "get_inertias", "get_coms", "get_material_properties")]
    for name in ("default_joint_pos", "joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff",
                 "joint_effort_limits", "joint_vel_limits"):
        parts.append(_tensor(getattr(data, name)).reshape(env.num_envs, -1))
    # The model receives raw env actions; physical control scale/offset matter.
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        for attr in ("_scale", "_offset"):
            raw = getattr(term, attr)
            value = torch.as_tensor(raw if isinstance(raw, (int, float)) else _tensor(raw),
                                    device=env.device, dtype=torch.float32)
            parts.append(value.expand(env.num_envs, term.action_dim).reshape(env.num_envs, -1))
    return torch.cat(parts, -1).detach().clone()


def fingerprint_terrain_mesh(height_query) -> str:
    """Bind replay/model to the actual fixed mesh, not just terrain type or seed.

    Tile origin + world pose identify terrain on this fixed scene; rejecting a
    different mesh avoids contradictory targets under identical tile metadata.
    Hash once at initialization, never in the collection hot path.
    """
    mesh = height_query._mesh
    digest = hashlib.sha256()
    for array in (mesh.points, mesh.indices):
        value = array.numpy()
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


@dataclass
class WorldModelSnapshot:
    state: torch.Tensor
    height: torch.Tensor
    fields: dict[str, torch.Tensor]
    valid: torch.Tensor


def sanitize_numerical_snapshot(state, height, fields, invalid_mask):
    """Padding for invalid numerical rows, never valid WM supervision."""
    finite = ~invalid_mask.clone()
    from .world_model_numerics import STATE_ABS_LIMIT, ACCELERATION_ABS_LIMIT, DATA_ABS_LIMIT
    finite &= (torch.isfinite(state) & (state.abs()<=STATE_ABS_LIMIT)).all(-1)
    finite &= torch.isfinite(height).flatten(1).all(-1)
    for name,limit in (("robot_bodies",STATE_ABS_LIMIT),("joint_acceleration",ACCELERATION_ABS_LIMIT),
                       ("reference_anchor",STATE_ABS_LIMIT),("reference_bodies",STATE_ABS_LIMIT),
                       ("future_reference",STATE_ABS_LIMIT),("future_joint_reference",STATE_ABS_LIMIT)):
        if name in fields:
            finite &= (fields[name].abs()<=limit).flatten(1).all(-1)
    for value in fields.values():
        finite &= (torch.isfinite(value) & (value.abs()<=DATA_ABS_LIMIT)).flatten(1).all(-1)
    clean = {name:torch.where(finite.reshape(-1,*([1]*(value.ndim-1))),value,0.) for name,value in fields.items()}
    neutral = torch.zeros_like(state)
    neutral[:,3] = 1.
    state = torch.where(finite[:,None],state,neutral)
    height = torch.where(finite[:,None,None],height,0.)
    return state,height,clean,finite


class PaperBaselineSnapshotAdapter:
    """Read the actual reward dependencies; caller owns a dedicated training env.

    Physics context and mesh query are explicit, allowing backend-specific
    extraction without importing a simulator into algorithm modules.
    """

    def __init__(self, env, *, physics_context: torch.Tensor, height_query, scene_fingerprint: str, height_shape=(16, 16)):
        self.env, self.height_query, self.height_shape = env, height_query, tuple(height_shape)
        from .world_model_training_contract import teacher_f_training_contract
        height_contract = teacher_f_training_contract()
        self.height_clip, self.height_offset = height_contract["height_clip"],height_contract["height_offset"]
        if not getattr(height_query, "live_mesh_backed", False) or not getattr(height_query, "preserve_misses", False):
            raise ValueError("Collector requires a live mesh query with preserve_misses=True")
        self._physics_provider = physics_context if callable(physics_context) else None
        physics_context = physics_context() if self._physics_provider else physics_context
        self.physics_context = physics_context.detach().clone()
        self.scene_fingerprint = scene_fingerprint
        if len(scene_fingerprint) != 64:
            raise ValueError("Actual terrain mesh SHA256 fingerprint is required")
        if physics_context.ndim != 2 or physics_context.shape[0] != env.num_envs or not physics_context.shape[1]:
            raise ValueError("Actual per-environment randomized physics context is required")
        robot = env.scene["robot"]
        require_validated_task_state_convention(robot.data)
        self.pelvis_id = list(robot.body_names).index("pelvis")
        self.foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
        self.command = env.command_manager.get_term("motion")
        self.foot_ids = [list(self.command.cfg.body_names).index(name) for name in self.foot_names]
        if self.command.num_future_frames < 4:
            raise ValueError("PaperBaseline1 requires four swept reference frames")
        self.reward_names = tuple(env.reward_manager.active_terms)
        self.layout = None
        self.capture = None
        self._original_compute = None
        # Only the delta-a branch is supported in this staged collector.
        for attr in ("_last_meta_action", "_prev_meta_action"):
            if not hasattr(env, attr):
                setattr(env, attr, torch.zeros(env.num_envs, 29, device=env.device))
            elif getattr(env, attr).shape != (env.num_envs, 29):
                raise ValueError("World-model collector requires 29-D delta-a residual buffers")
        # Function/weight/params changes invalidate an existing replay schema.
        terms = []
        for name in self.reward_names:
            cfg = env.reward_manager.get_term_cfg(name)
            func = cfg.func
            if name not in PAPER_REWARD_FUNCTION_NAMES or getattr(func, "__name__", "") != PAPER_REWARD_FUNCTION_NAMES[name]:
                raise ValueError(f"Unaudited reward function for {name}: {func}")
            terms.append((name, getattr(func, "__module__", ""), getattr(func, "__qualname__", type(func).__qualname__),
                          float(cfg.weight), repr(cfg.params)))
        identities = (list(robot.body_names), list(robot.joint_names), list(self.command.cfg.body_names))
        self.reward_fingerprint = hashlib.sha256(json.dumps((terms, identities, scene_fingerprint)).encode()).hexdigest()

    @staticmethod
    def _body_state(owner, prefix=""):
        return torch.cat([getattr(owner, f"{prefix}{name}") for name in
                          ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")], -1)

    @staticmethod
    def _scan(scanner):
        hits = scanner.data.ray_hits_w
        valid = torch.isfinite(hits).all(-1, keepdim=True)
        return torch.cat((torch.where(valid, hits, 0.), valid.float()), -1)

    def _future_reference(self):
        c, n = self.command, self.env.num_envs
        return torch.cat([getattr(c, f"body_{name}_w_multi_future").reshape(n, c.num_future_frames, c.num_bodies, width)
                          for name, width in (("pos", 3), ("quat", 4), ("lin_vel", 3), ("ang_vel", 3))], -1)

    def _path_terrain(self, future):
        c, n = self.command, self.env.num_envs
        # Same four reference points and yaw/XY re-anchoring as the reward.
        feet = future[:, :4, self.foot_ids, :2] - c.anchor_pos_w[:, None, None, :2]

        def yaw(q):
            w, x, y, z = q.unbind(-1)
            return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

        angle = yaw(c.robot_anchor_quat_w) - yaw(c.anchor_quat_w)
        co, si = angle.cos()[:, None, None], angle.sin()[:, None, None]
        xy = torch.stack((co*feet[..., 0]-si*feet[..., 1], si*feet[..., 0]+co*feet[..., 1]), -1)
        xy = xy + c.robot_anchor_pos_w[:, None, None, :2]
        z = self.height_query.sample_heights(xy.reshape(-1, 2)).reshape(n, 4, 2, 1)
        valid = torch.isfinite(z) & torch.isfinite(xy).all(-1, keepdim=True)
        return torch.cat((torch.nan_to_num(xy), torch.where(valid, z, 0.), valid.float()), -1)

    def _progress(self):
        term = self.env.termination_manager.get_term_cfg("persistent_path_no_progress").func
        index = int(term.history_index)
        indices = (torch.arange(term.history_length, device=term.robot_xy_history.device) + index) % term.history_length
        robot = term.robot_xy_history[indices].transpose(0, 1).clone()
        reference = term.reference_xy_history[indices].transpose(0, 1).clone()
        # Unused ring cells are uninitialized history, not meaningful episode input.
        count = term.valid_steps.clamp(max=term.history_length)
        available = torch.arange(term.history_length, device=count.device)[None, :] >= term.history_length-count[:, None]
        robot = torch.where(available[..., None], robot, 0.)
        reference = torch.where(available[..., None], reference, 0.)
        return torch.cat((robot.flatten(1), reference.flatten(1), count[:, None], term.persistence_counter[:, None]), -1)

    def build_hybrid_reward(self, urdf_path: str):
        """Resolve current cfg to tensor-only FK/reward modules; never change env reward."""
        from rsl_rl.world_model_teacher.hybrid_reward import AnalyticTermSpec, HybridReward
        from rsl_rl.world_model_teacher.kinematics import DifferentiableKinematics
        from rsl_rl.world_model_teacher.reward_partition import ANALYTIC_REWARD_TERMS
        if self.layout is None:
            self.read()
        robot = self.env.scene["robot"]
        if self.command.cfg.anchor_body != "pelvis":
            raise ValueError("This physical-state/FK contract requires pelvis as the command anchor")
        reference_names = tuple(self.command.cfg.body_names)
        terms = []
        for name in self.reward_names:
            if name not in ANALYTIC_REWARD_TERMS:
                continue
            cfg = self.env.reward_manager.get_term_cfg(name)
            params = copy.deepcopy(cfg.params)
            if params.pop("command_name", "motion") != "motion":
                raise ValueError("Hybrid reward supports the audited motion command only")
            names = params.pop("body_names", None)
            body_indices = tuple(i for i, body in enumerate(reference_names) if names is None or body in names)
            asset = params.pop("asset_cfg", None)
            if asset is not None and asset.name != "robot":
                raise ValueError("Analytic reward must use the audited robot asset")
            if (name == "track_sonic_anchor_rel_z" and asset is not None
                    and tuple(asset.body_names or self.foot_names) != self.foot_names):
                raise ValueError("Relative-height reward requires the audited ordered ankle-roll feet")
            selection = getattr(asset, "joint_ids", slice(None))
            joint_indices = tuple(range(29))[selection] if isinstance(selection, slice) else tuple(selection)
            terms.append(AnalyticTermSpec(name, float(cfg.weight), params, body_indices, joint_indices))
        kinematics = DifferentiableKinematics(urdf_path, tuple(robot.joint_names), tuple(robot.body_names))
        return HybridReward(self.layout, kinematics, reference_body_names=reference_names,
                            terms=tuple(terms), step_dt=float(self.env.step_dt)).to(self.env.device)

    @torch.no_grad()
    def read(self) -> WorldModelSnapshot:
        e, c = self.env, self.command
        data = e.scene["robot"].data
        # Explicit LINK origin, never silently substitute COM velocity.
        pid = self.pelvis_id
        state = PhysicalState(data.body_link_pos_w[:, pid], quat_to_mat(data.body_link_quat_w[:, pid]),
                              data.body_link_lin_vel_w[:, pid], data.body_link_ang_vel_w[:, pid], data.joint_pos, data.joint_vel)
        sensors = e.scene.sensors
        contact = sensors["contact_forces"].data
        torso = self._scan(sensors["height_scanner"])
        if torso.shape[1] != self.height_shape[0]*self.height_shape[1]:
            raise ValueError("Height scanner does not match the declared grid")
        feet = torch.stack([self._scan(sensors[name]) for name in ("left_height_scanner", "right_height_scanner")], 1)
        terrain = e.scene.terrain
        # Same column naming used by reward terrain-disable routes.
        names = tuple(terrain.cfg.terrain_generator.sub_terrains)
        columns = getattr(e, "_perceptive_sonic_terrain_type_names_by_column", None)
        if columns is None:
            # Use the repository's exact column-allocation implementation.
            from .mdp.perceptive_rewards import _terrain_type_names_by_column
            columns = _terrain_type_names_by_column(e)
        type_ids = torch.tensor([names.index(name) for name in columns], device=e.device)[terrain.terrain_types]
        kind = torch.nn.functional.one_hot(type_ids, num_classes=len(names))
        level = terrain.terrain_levels.float()[:, None] / max(float(terrain.max_terrain_level)-1, 1.)
        future = self._future_reference()
        fields = {
            "reference_anchor": torch.cat([getattr(c, f"anchor_{name}_w") for name in ("pos", "quat", "lin_vel", "ang_vel")], -1),
            "reference_bodies": self._body_state(c), "future_reference": future,
            "reference_contact": torch.stack((c.reference_contact_mask(), c.reference_contact_confidence()), -1),
            "terrain_metadata": torch.cat((level, kind, e.scene.env_origins), -1),
            "physics": self._physics_provider() if self._physics_provider else self.physics_context,
            "joint_defaults": torch.stack((_tensor(data.default_joint_pos), _tensor(data.default_joint_vel)), -2),
            "joint_limits": data.soft_joint_pos_limits,
            "body_com": _tensor(data.body_com_pos_b),
            "reference_body_orientation_target": c.body_quat_relative_w,
            "future_joint_reference": c.future_joint_reference,
            "robot_bodies": self._body_state(data), "joint_acceleration": data.joint_acc,
            "contact_forces": contact.net_forces_w, "contact_force_history": contact.net_forces_w_history,
            "contact_timers": torch.stack([getattr(contact, name) for name in
                                            ("current_contact_time", "last_contact_time", "current_air_time", "last_air_time")], -1),
            "torso_scan": torso, "foot_scans": feet, "future_path_terrain": self._path_terrain(future),
            "sidecar_memory": torch.stack([getattr(e, name, torch.zeros(e.num_envs, 2, device=e.device))
                                           for name in SIDECAR_ATTRIBUTES], -1),
            "previous_action": e.action_manager.action, "previous_residual": e._last_meta_action,
            "path_progress": self._progress(),
            "episode_clock": torch.stack((e.episode_length_buf.float(),
                                           torch.full_like(c.time_steps, e.max_episode_length, dtype=torch.float32),
                                           (c.motion_num_steps-c.motion_start_time_steps-c.time_steps).float()), -1),
        }
        fields = {name: value.detach().clone() for name, value in fields.items()}
        # Preserve hit validity; numerical padding is exclusively for rows
        # whose transition is excluded from all WM/AE/Actor supervision.
        valid = torso[...,3].bool().all(-1) & feet[...,3].bool().flatten(1).all(-1)
        valid &= fields["future_path_terrain"][...,3].bool().flatten(1).all(-1)
        include = getattr(c,"tcrs_train_include",None)
        if include is not None:
            valid &= include.bool()
        height = (sensors["height_scanner"].data.pos_w[:,2,None]-torso[...,2]-self.height_offset).clamp(*self.height_clip)
        flat_state = flatten_state(state).clone()
        height = height.reshape(e.num_envs,*self.height_shape).clone()
        invalid = getattr(e,"_wm_numerical_invalid",None)
        if invalid is not None:
            flat_state,height,fields,finite = sanitize_numerical_snapshot(flat_state,height,fields,invalid)
            valid &= finite
            if hasattr(e,"_wm_snapshot_invalid"):
                e._wm_snapshot_invalid.copy_(~finite)
        if self.layout is None:
            self.layout = RewardInputLayout.resolve(fields,self.reward_names)
        else:
            self.layout.pack(fields)
        return WorldModelSnapshot(flat_state,height,fields,valid)

    @property
    def schema_id(self):
        if self.layout is None:
            raise RuntimeError("Read a snapshot before requesting its schema")
        return hashlib.sha256((repr(self.layout)+self.reward_fingerprint).encode()).hexdigest()

    def install(self):
        """Explicit opt-in; install only on the new runner's own environment."""
        if self._original_compute is not None:
            raise RuntimeError("Capture hook already installed")
        self._original_compute = self.env.reward_manager.compute

        def compute(dt):
            if self.capture is not None:
                raise RuntimeError("Reward compute called more than once in a captured step")
            reward = self._original_compute(dt)
            snapshot = self.read()
            if hasattr(self.env,"_wm_snapshot_invalid"):
                invalid = self.env._wm_snapshot_invalid
                self.env._wm_numerical_invalid |= invalid
                self.env.termination_manager.terminated |= invalid
                self.env.reward_manager._step_reward[invalid] = 0.
                reward = torch.where(invalid,0.,reward)
            self.capture = (snapshot, reward.detach().clone(),
                            self.env.termination_manager.terminated.detach().clone(),
                            self.env.termination_manager.time_outs.detach().clone(),
                            self.env.reward_manager._step_reward.detach().clone() * float(dt))
            return reward

        self._installed_compute = compute
        self.env.reward_manager.compute = compute

    def uninstall(self):
        if self._original_compute is not None:
            if self.env.reward_manager.compute is not self._installed_compute:
                raise RuntimeError("Another hook replaced reward_manager.compute")
            self.env.reward_manager.compute = self._original_compute
            self._original_compute = None

    def prepare_action(self, residual):
        if residual.shape != (self.env.num_envs, 29):
            raise ValueError("Expected 29-D delta-a action")
        self.env._prev_meta_action.copy_(self.env._last_meta_action)
        self.env._last_meta_action.copy_(residual.detach())

    def clear_ended(self, ended):
        self.env._last_meta_action[ended] = 0.
        self.env._prev_meta_action[ended] = 0.
