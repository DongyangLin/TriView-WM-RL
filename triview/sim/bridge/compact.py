# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Newton tensor boundary: compact xi/ref/task state and raw HM.

Read a full snapshot once to resolve the analytic reward terms. Per-step collection records real sensor observations before reset.
Imagination reconstructs the terrain scans from the scene mesh.
"""
from dataclasses import dataclass
import hashlib
import json
import re
import torch
import warp as wp

from triview import compat
from triview.training.state import PhysicalState, flatten_state, unflatten_state
from triview.training.rotations import quat_to_mat,yaw_mat
from triview.training.compact_contract import CompactLayout,ReferencePhysics
from triview.training.compact_task import TrackingTask,FailureConfig
from .snapshot import SnapshotAdapter
from triview.sim.backend.numerics import STATE_ABS_LIMIT,DATA_ABS_LIMIT
from triview.sim.task.config import training_contract

@dataclass
class CompactSnapshot:
    state:torch.Tensor
    height:torch.Tensor
    physics:torch.Tensor
    context:torch.Tensor
    memory:torch.Tensor
    auxiliary:torch.Tensor
    valid:torch.Tensor
    reference_id:torch.Tensor
    reference_origin:torch.Tensor


def _hash_tensors(items):
    h=hashlib.sha256()
    for name,value in items:
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CompactPhysicsReader:
    def __init__(self,env):
        self.env=env;robot=env.native_scene['robot'];self.robot=robot
        self.device=env.device
        dr=env.dr
        if dr is not None:
            nominal_q,nominal_mass,nominal_com,nominal_inertia=dr.nominal_default[0],dr.nominal_mass[0],dr.nominal_com[0],dr.nominal_inertia[0]
            self.mass_ids=dr.mass_ids;self.torso_id=dr.com_ids[0]
        else:
            nominal_q=robot.data.default_joint_pos.torch[0];nominal_mass=robot.data.body_mass.torch[0]
            nominal_com=robot.data.body_com_pos_b.torch[0];nominal_inertia=robot.data.body_inertia.torch[0]
            events=training_contract()['events']
            pattern=events['randomize_rigid_body_mass']['params']['asset_cfg']['body_names']
            self.mass_ids=[i for i,n in enumerate(robot.body_names) if re.fullmatch(pattern,n)]
            self.torso_id=list(robot.body_names).index('torso_link')
        self.nominal_inertia=nominal_inertia.clone()
        self.codec=ReferencePhysics(nominal_q,robot.data.default_joint_vel.torch[0],nominal_mass,nominal_com,
            robot.data.soft_joint_pos_limits.torch[0],self.torso_id).to(self.device)
        self.fixed_joints={name:getattr(robot.data,name).torch[0].clone() for name in
            ('joint_stiffness','joint_damping','joint_armature','joint_friction_coeff','joint_effort_limits','joint_vel_limits')}
        self.fixed_kd=self.binding('shape_material_kd')[0].clone()
        self.fixed_ke=self.binding('shape_material_ke')[0].clone()
        self.fixed_restitution=self.binding('shape_material_restitution')[0].clone()
        self.constant_hash=_hash_tensors([('inertia',self.nominal_inertia),('kd',self.fixed_kd),('ke',self.fixed_ke),('restitution',self.fixed_restitution),('scale',env.action_scale),
            *self.fixed_joints.items(),('nominal_mass',self.codec.nominal_mass),('nominal_com',self.codec.nominal_com),
            ('default_position',self.codec.default_position),('default_velocity',self.codec.default_velocity),('joint_limits',self.codec.joint_limits)])
        self.revision=None;self.value=None
        self.read()
    def binding(self,name):
        return wp.to_torch(self.robot._root_view.get_attribute(name,self.env.sim.physics_manager.get_model())[:,0])
    @torch.no_grad()
    def read(self):
        revision=getattr(self.env.dr,'revision',0)
        if self.value is not None and self.revision==revision:return self.value
        data=self.robot.data
        xi=self.codec.encode(data.default_joint_pos.torch,data.body_mass.torch,data.body_com_pos_b.torch,
                             self.binding('shape_material_mu'),self.binding('shape_material_ke'),self.binding('shape_material_kd'))
        # Prove that no omitted variable changes: full inertia/COM/defaults are
        # reconstructed from the compact DOFs, all other PD/contact constants fixed.
        mass=self.codec.nominal_mass.expand_as(data.body_mass.torch).clone()
        inertia=self.nominal_inertia.expand_as(data.body_inertia.torch).clone()
        torch.testing.assert_close(mass,data.body_mass.torch,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(inertia,data.body_inertia.torch,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(self.codec.com(xi),data.body_com_pos_b.torch,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(self.codec.defaults(xi)[:,0],data.default_joint_pos.torch,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(self.codec.default_velocity.expand_as(data.default_joint_vel.torch),data.default_joint_vel.torch,atol=0,rtol=0)
        for key,constant in (('shape_material_kd',self.fixed_kd),('shape_material_ke',self.fixed_ke),('shape_material_restitution',self.fixed_restitution)):
            torch.testing.assert_close(constant.expand_as(self.binding(key)),self.binding(key),atol=0,rtol=0)
        for name,nominal in self.fixed_joints.items():
            torch.testing.assert_close(getattr(data,name).torch,nominal.expand_as(getattr(data,name).torch),atol=0,rtol=0)
        self.value=xi.detach().clone();self.revision=revision
        return self.value


class CompactReplayAdapter:
    def __init__(self,env,*,height_query,scene_fingerprint,urdf,mesh_mode=False,v16=False):
        self.urdf = urdf
        self.env=env;self.command=env.reference;self.scene_fingerprint=scene_fingerprint
        snapshot=SnapshotAdapter(env,physics_context=env.physics_context,height_query=height_query,scene_fingerprint=scene_fingerprint)
        snapshot.read()
        engine=snapshot.build_hybrid_reward(urdf)
        self.layout=CompactLayout(tuple(env.reward_manager.active_terms), version="triview_rssm_native_foot_contacts" if mesh_mode else compat.HEIGHTFIELD_LAYOUT)
        if v16:
            if not mesh_mode:
                raise ValueError("v1.16 needs triangle mesh support queries")
            self.layout=CompactLayout(self.layout.reward_names, version="triview_v16_landing")
            env.landing_history = torch.zeros(env.num_envs, 2, 8, device=env.device)
        self.physics_reader=CompactPhysicsReader(env);self.physics=self.physics_reader.codec
        self.pelvis_id=engine.anchor_index
        self.foot_ref_ids=engine.ref_foot_indices;self.foot_body_ids=engine.foot_indices
        foot_names = [engine.kinematics.body_names[i] for i in self.foot_body_ids]
        contact_sensor = env.scene.sensors['contact_forces']
        self.foot_sensor_ids, _ = contact_sensor.find_sensors(foot_names, preserve_order=True)
        self.progress_reader=lambda:SnapshotAdapter._progress(self)
        term=env.termination_manager.get_term_cfg('persistent_path_no_progress').params
        failure=FailureConfig(orientation_limit=env.termination_manager.get_term_cfg('bad_orientation').params['limit_angle'],
            anchor_gravity_limit=env.termination_manager.get_term_cfg('anchor_ori').params['threshold'],
            window_seconds=term['window_seconds'],progress_threshold=term['window_progress_threshold'],
            persistence_seconds=term['persistence_seconds'],minimum_reference_displacement=term['min_window_reference_displacement'],dt=env.step_dt)
        self.task=TrackingTask(self.layout,self.physics,engine,env.reward_manager.get_term_cfg('is_terminated').weight,failure,contact_weights=tuple(env.reward_manager.get_term_cfg(n).weight for n in
            ('illegal_out_of_window','contact_duration_shortfall','extra_contact_rising_edge'))).to(env.device)
        from triview.sim.rewards.grounded_terrain import TerrainRewardModel
        self.task.grounded_terrain = TerrainRewardModel(
            env, height_query, engine.kinematics.body_names, self.pelvis_id, self.foot_body_ids, urdf, mesh_mode=mesh_mode
        )
        if v16:
            env.landing_terrain = self.task.grounded_terrain
        from triview.sim.rewards.grounded_physics import PhysicsRewardModel
        terrain_names=tuple(env.native_scene.terrain.cfg.terrain_generator.sub_terrains)
        self.task.physics_rewards=PhysicsRewardModel(env.reward_manager,env.step_dt,terrain_names)
        self.undesired_contact_ids=env.reward_manager.get_term_cfg('undesired_contacts').params['sensor_cfg'].body_ids
        self.ankle_acceleration_ids=env.reward_manager.get_term_cfg('feet_acc').params['asset_cfg'].joint_ids
        self.task.undesired_contact_count=len(self.undesired_contact_ids)
        self.sensor_dim=6+len(self.undesired_contact_ids)+len(self.ankle_acceleration_ids)
        self.auxiliary_dim = 10 + self.sensor_dim + 10  # sensors, mean total force, any contact, support.
        self.event_touchdown = False
        self.reward_fingerprint=snapshot.reward_fingerprint
        self.native_contact_version = getattr(env.terrain_contact_filter, "version", None)
        schema = repr(self.layout) + self.reward_fingerprint + self.physics_reader.constant_hash + repr(self.physics.get_extra_state())
        schema += repr((self.foot_sensor_ids, self.undesired_contact_ids, self.ankle_acceleration_ids,
                        "net_normal_forces_w", "control_step_mean_total_force_w",
                        "latest_total_contact_gt_1n", "latest_upward_normal_gt_1n"))
        if self.native_contact_version is not None:
            schema += self.native_contact_version
        self.schema_id = hashlib.sha256(schema.encode()).hexdigest()
        self.capture=None;self._original_compute=None
        self.reward_audit = None
        self.reward_sequence_audit = {}
        from .reference_cache import ReferenceCache
        self.reference_cache=ReferenceCache(env)
    @torch.no_grad()
    def read(self):
        e,c=self.env,self.command;data=e.scene['robot'].data;n=e.num_envs
        state=PhysicalState(data.body_link_pos_w[:,self.pelvis_id],quat_to_mat(data.body_link_quat_w[:,self.pelvis_id]),
            data.body_link_lin_vel_w[:,self.pelvis_id],data.body_link_ang_vel_w[:,self.pelvis_id],data.joint_pos,data.joint_vel)
        reference=torch.cat((c.body_pos_w,c.body_quat_w,c.body_lin_vel_w,c.body_ang_vel_w),-1)
        future_q=c.body_quat_w_multi_future.reshape(n,10,14,4)
        future_p=c.body_pos_w_multi_future.reshape(n,10,14,3)
        # Use the original reward's terrain family allocator, not column IDs.
        from triview.sim.rewards.terrain import _terrain_type_names_by_column
        terrain=e.native_scene.terrain;families=tuple(terrain.cfg.terrain_generator.sub_terrains)
        columns=_terrain_type_names_by_column(e)
        category=torch.tensor([families.index(x) for x in columns],device=e.device)[terrain.terrain_types]
        types=torch.nn.functional.one_hot(category,len(families))
        level=terrain.terrain_levels.float()[:,None]/max(terrain.max_terrain_level-1,1)
        context=self.layout.pack_context({'reference_bodies':reference,'orientation_target':c.body_quat_relative_w,
            'future_joint_reference':c.future_joint_reference,'future_root_quaternion':future_q[:,:,0],
            'future_foot_xy':future_p[:,:4,self.foot_ref_ids,:2],
            'reference_contact':torch.stack((c.reference_contact_mask(),c.reference_contact_confidence()),-1),
            'terrain':torch.cat((level,types),-1),'motion_completed':c.motion_completed[:,None].float()})
        terrain_query = self.task.grounded_terrain
        torso = terrain_query.torso
        scan, height_valid = terrain_query.torso_scan(
            data.body_link_pos_w[:, torso], quat_to_mat(data.body_link_quat_w[:, torso]),
        )
        height = scan.squeeze(-3)
        contact=e.scene.sensors['contact_forces'].data
        forces=contact.net_forces_w[:,self.foot_sensor_ids]
        confidence=((torch.sigmoid((forces.norm(dim=-1)-15)/5)-torch.sigmoid(forces.new_tensor(-3.)))/(1-torch.sigmoid(forces.new_tensor(-3.)))).clamp(0.,1.)
        timers=torch.stack([getattr(contact,k)[:,self.foot_sensor_ids] for k in
            ('current_contact_time','last_contact_time','current_air_time','last_air_time')],-1)
        from triview.sim.rewards.state import _SIDECAR_STATE_NAMES
        sidecar=torch.stack([getattr(e,name,torch.zeros(n,2,device=e.device)) for name in _SIDECAR_STATE_NAMES],-1)
        memory=self.layout.pack_memory({'previous_action':e.action_manager.action,'previous_residual':e._last_meta_action,
            **({"landing": e.landing_history} if self.layout.landing else {}),
            'sidecar':sidecar,'foot_timers':timers,'path_progress':self.progress_reader(),
            'episode_clock':torch.stack((e.episode_length_buf.float(),torch.full_like(c.time_steps,e.max_episode_length,dtype=torch.float32),
                (c.motion_num_steps-c.motion_start_time_steps-c.time_steps).float()),-1)})
        physics=self.physics_reader.read()
        local_forces=(yaw_mat(state.rotation).transpose(-1,-2)[:,None]@forces.unsqueeze(-1)).squeeze(-1)
        peak_contacts=contact.net_forces_w_history[:,:,self.undesired_contact_ids,:].norm(dim=-1).amax(dim=1)
        ankle_acceleration=data.joint_acc[:,self.ankle_acceleration_ids]
        # Match TGI's force supervision, using the full physics-step history in world coordinates.
        total_forces = contact.net_total_forces_w_history[:, :e.decimation, self.foot_sensor_ids].mean(dim=1)
        latest_total_forces = contact.net_total_forces_w[:, self.foot_sensor_ids]
        total_contact = (latest_total_forces.norm(dim=-1) > 1.0).to(total_forces)
        # The sensor reports an aggregate resultant; positive upward normal is the support label proxy.
        support = contact.support_forces_w[:, self.foot_sensor_ids] if hasattr(contact, "support_forces_w") else forces
        support_contact = (support[..., 2] > 1.0).to(total_forces)
        auxiliary = torch.cat((confidence, timers.flatten(1), local_forces.flatten(1), peak_contacts, ankle_acceleration,
                               total_forces.flatten(1), total_contact, support_contact), dim=-1)
        state=flatten_state(state)
        finite=~e._wm_numerical_invalid.clone()
        for value in (state,height,context,memory,physics,auxiliary,forces,latest_total_forces):
            finite &= (torch.isfinite(value)&(value.abs()<=DATA_ABS_LIMIT)).flatten(1).all(-1)
        finite &= (state.abs()<=STATE_ABS_LIMIT).all(-1)
        finite &= (context.abs()<=STATE_ABS_LIMIT).all(-1)
        valid = finite & height_valid
        neutral=torch.zeros_like(state);neutral[:,3]=1.
        state=torch.where(finite[:,None],state,neutral)
        height=torch.where(finite[:,None,None],height,0.)
        context=torch.where(finite[:,None],context,0.);memory=torch.where(finite[:,None],memory,0.)
        auxiliary=torch.where(finite[:,None],auxiliary,0.)
        e._wm_snapshot_invalid.copy_(~finite)
        generation=self.reference_cache.register_current()
        identity=torch.stack((torch.full_like(c.motion_ids,generation),c.motion_ids,c.raw_absolute_frame()),-1)
        origin=e.scene.env_origins.clone();origin[:,:2]-=c.rsi_xy_anchor
        return CompactSnapshot(state.detach().clone(),height.detach().clone(),physics,context.detach(),memory.detach(),auxiliary.detach(),valid,identity,origin)
    def prepare_action(self,residual):
        self.env._prev_meta_action.copy_(self.env._last_meta_action);self.env._last_meta_action.copy_(residual.detach())
    def clear_ended(self,ended):
        self.env._last_meta_action[ended]=0.;self.env._prev_meta_action[ended]=0.
    @torch.no_grad()
    def _audit_reward_formulas(self, snapshot, reward, components):
        from triview.training.kinematics import BodyState
        from triview.training.state import unflatten_state

        valid = snapshot.valid
        if not valid.any():
            return
        data = self.env.scene['robot'].data
        bodies = BodyState(
            data.body_link_pos_w, quat_to_mat(data.body_link_quat_w), data.body_lin_vel_w, data.body_ang_vel_w,
        )
        state = unflatten_state(snapshot.state)
        measured = snapshot.auxiliary
        contact = self.env.scene.sensors['contact_forces'].data
        forces = contact.net_forces_w[:, self.foot_sensor_ids]
        context = self.layout.context(snapshot.context)
        split = 16 + self.task.undesired_contact_count
        sensor_end = 10 + self.sensor_dim
        physical = self.task.physics_rewards(
            bodies, self.foot_body_ids, forces, measured[:, 16:split], measured[:, split:sensor_end],
            context['terrain'], smooth=False,
            support_norm=getattr(self, "v1_targets", {}).get("last_support_norm"),
        )
        options = {}
        if self.layout.landing:
            manager = self.env.termination_manager
            options.update(history=self._initial_landing, support_norm=self.v1_targets["last_support_norm"],
                           failure=manager.terminated & ~manager.time_outs)
        geometry = self.task.grounded_terrain(state, bodies, context, forces, measured[:, 2:10].reshape(-1, 2, 4), **options)
        if self.layout.landing:
            geometry, _ = geometry
        names = (*self.task.physics_rewards.names, *self.task.grounded_terrain.names)
        expected = components[:, [self.layout.reward_names.index(name) for name in names]]
        errors = (torch.cat((physical, geometry), -1) - expected)[valid].abs().amax(0).tolist()
        total_error = float((components.sum(-1) - reward)[valid].abs().max())
        native_scan = self.env.scene.sensors['height_scanner'].data
        ray_hits = native_scan.ray_hits_w[..., 2]
        exact_height = (native_scan.pos_w[:, 2, None] - ray_hits - .5).clamp(-1., 5.)
        shared_valid = valid & torch.isfinite(ray_hits).all(-1)
        scan_error = (exact_height.reshape_as(snapshot.height) - snapshot.height)[shared_valid].abs()
        height_error = float(scan_error.max()) if scan_error.numel() else None
        height_mean_error = float(scan_error.mean()) if scan_error.numel() else None
        total_force_history = contact.net_total_forces_w_history[:, :self.env.decimation, self.foot_sensor_ids]
        latest_total_force = contact.net_total_forces_w[:, self.foot_sensor_ids]
        target_total_force = measured[:, sensor_end:sensor_end + 6].reshape(-1, 2, 3)
        target_contact = measured[:, -4:-2]
        self.reward_audit = {
            'valid_envs': int(valid.sum()), 'reward_total_max_abs_error': total_error,
            'torso_height_scan_max_abs_error_m': height_error,
            'torso_height_scan_mean_abs_error_m': height_mean_error,
            'torso_height_scan_compared_envs': int(shared_valid.sum()),
            'measured_input_max_abs_error': dict(zip(names, errors)),
            'total_force_supervision': {
                'physics_samples': self.env.decimation,
                'force_max_abs_error_n': float((target_total_force - total_force_history.mean(1))[valid].abs().max()),
                'latest_history_max_abs_error_n': float((latest_total_force - total_force_history[:, 0])[valid].abs().max()),
                'loaded_foot_fraction': float(target_contact[valid].mean()),
                'contact_label_disagreement': int((target_contact[valid].bool() != (latest_total_force[valid].norm(dim=-1) > 1.0)).sum()),
            },
        }
        print("[WM-grounded-reward-audit] " + json.dumps(self.reward_audit, sort_keys=True), flush=True)

    @torch.no_grad()
    def audit_transition(self, before, after, components, terminated, timeout):
        """Compare both imagined objectives with real inputs and the original reward manager."""
        from triview.training.compact_model import CompactPrediction, CompactEventPrediction
        from triview.training.state import unflatten_state

        valid = before.valid & after.valid
        timers = after.auxiliary[:, 2:10].reshape(-1, 2, 4)
        loaded = after.auxiliary[:, -4:-2].bool()
        touchdown = loaded & (timers[..., 0] > 0.) & (timers[..., 0] <= self.env.step_dt * 1.01)
        phases = {
            'swing': ~loaded.any(-1),
            'touchdown': touchdown.any(-1),
            'stance': loaded.any(-1) & ~touchdown.any(-1),
            'failure': terminated & ~timeout,
            'motion_end': timeout & self.layout.context(before.context)['motion_completed'][:, 0].bool(),
            'time_limit': timeout & ~self.layout.context(before.context)['motion_completed'][:, 0].bool(),
        }
        limit = 128
        if all(self.reward_sequence_audit.get(name, {}).get('samples', 0) >= limit for name in phases):
            return
        wanted = torch.stack([phase & valid if self.reward_sequence_audit.get(name, {}).get('samples', 0) < limit
                              else torch.zeros_like(valid) for name, phase in phases.items()], dim=0)
        indices = wanted.any(0).nonzero(as_tuple=True)[0]
        if not indices.numel():
            return

        class MeasuredSensors:
            def events(self, prediction, previous_timers):
                return CompactEventPrediction(measured[:, 0:2], torch.logit(measured[:, 0:2].clamp(1e-5, 1-1e-5)),
                                              measured[:, 2:10])

            def foot_forces(self, prediction):
                local = prediction.physical[:, :6].unflatten(-1, (2, 3))
                return (yaw_mat(prediction.state.rotation)[:, None] @ local.unsqueeze(-1)).squeeze(-1)

        measured = after.auxiliary[indices]
        state = unflatten_state(after.state[indices])
        physical = measured[:, 10:10 + self.sensor_dim]
        inputs = (before.context[indices], before.memory[indices], before.physics[indices],
                  self.layout.memory(after.memory[indices])['previous_action'],
                  self.layout.memory(after.memory[indices])['previous_residual'])
        model = MeasuredSensors()
        support = getattr(self, "v1_targets", {}).get("last_support_norm")
        prediction = CompactPrediction(state, physical, state.position.new_empty((len(indices), 0)),
                                       support_norm=None if support is None else support[indices])
        hard = self.task.step(model, prediction, *inputs, smooth=False)
        # Event-based touchdown uses the measured substep contact clock.
        soft_prediction = prediction if self.event_touchdown else prediction._replace(
            load_logits=torch.logit(measured[:, -2:].clamp(1e-5, 1-1e-5)))
        soft = self.task.step(model, soft_prediction, *inputs, smooth=self.event_touchdown)
        native = components[indices]
        for (name, _), included in zip(phases.items(), wanted[:, indices], strict=True):
            entry = self.reward_sequence_audit.get(name)
            remaining = limit - (entry['samples'] if entry is not None else 0)
            if remaining <= 0:
                continue
            rows = included.nonzero(as_tuple=True)[0][:remaining]
            if not rows.numel():
                continue
            error = (hard.analytic_components[rows] - native[rows]).abs()
            native_sum = native[rows].sum(0)
            soft_sum = soft.analytic_components[rows].sum(0)
            quantities = torch.stack((error.amax(0), error.sum(0), native_sum, soft_sum)).cpu()
            if entry is None:
                entry = {'samples': 0, 'hard_abs_max': torch.zeros_like(quantities[0]),
                         'hard_abs_sum': torch.zeros_like(quantities[0]), 'real_sum': torch.zeros_like(quantities[0]),
                         'soft_sum': torch.zeros_like(quantities[0])}
                self.reward_sequence_audit[name] = entry
            entry['samples'] += len(rows)
            entry['hard_abs_max'] = torch.maximum(entry['hard_abs_max'], quantities[0])
            for key, vector in zip(('hard_abs_sum', 'real_sum', 'soft_sum'), quantities[1:], strict=True):
                entry[key] += vector

    def reward_sequence_report(self):
        report = {}
        for phase, entry in self.reward_sequence_audit.items():
            n = entry['samples']
            report[phase] = {'samples': n, 'terms': {
                name: {'hard_mae': float(entry['hard_abs_sum'][i] / n),
                       'hard_max_abs': float(entry['hard_abs_max'][i]),
                       'real_mean': float(entry['real_sum'][i] / n),
                       'soft_on_measured_mean': float(entry['soft_sum'][i] / n)}
                for i, name in enumerate(self.layout.reward_names)
            }}
        return report

    def install(self):
        if self._original_compute is not None:raise RuntimeError('Compact capture already installed')
        self._original_compute=self.env.reward_manager.compute
        def compute(dt):
            if self.capture is not None:raise RuntimeError('Duplicate compact reward capture')
            if self.layout.landing and self.reward_audit is None:
                self._initial_landing = self.env.landing_history.clone()
            reward=self._original_compute(dt)
            snapshot=self.read();invalid=self.env._wm_snapshot_invalid
            self.env._wm_numerical_invalid |= invalid;self.env.termination_manager.terminated |= invalid
            self.env.reward_manager._step_reward[invalid]=0.;reward=torch.where(invalid,0.,reward)
            components = self.env.reward_manager._step_reward.clone() * dt
            if getattr(self, "record_v1", False):
                from triview.rssm.contact import contact_targets
                import warp as wp
                solver = self.env.sim.physics_manager._solver
                self.v1_torque = wp.to_torch(solver.mjw_data.qfrc_actuator)[:, -29:].clone()
                terrain = self.task.grounded_terrain
                data = self.env.scene["robot"].data
                recorder = self.env.wrench_recorder
                self.v1_targets = dict(timeout=self.env.termination_manager.time_outs.clone(),
                                       body_contact=contact_targets(recorder.value, unflatten_state(snapshot.state).rotation),
                                       contact_object_bits=recorder.object_bits)
                if hasattr(recorder, "groups"):
                    self.v1_targets["last_group_impulse"] = recorder.groups.value
                    self.v1_targets["last_support_norm"] = recorder.groups.support[:, recorder.foot_regions].norm(dim=-1)
                if not hasattr(terrain, "student"):
                    self.v1_targets["next_depth"] = terrain.camera(
                        data.body_link_pos_w[:, terrain.torso], quat_to_mat(data.body_link_quat_w[:, terrain.torso]))
            self.capture=(snapshot,reward.detach().clone(),self.env.termination_manager.terminated.clone(),
                self.env.termination_manager.time_outs.clone(),components)
            if self.reward_audit is None:
                self._audit_reward_formulas(snapshot, reward, components)
            return reward
        self.env.reward_manager.compute=compute
    def uninstall(self):
        if self._original_compute is not None:
            self.env.reward_manager.compute=self._original_compute;self._original_compute=None
