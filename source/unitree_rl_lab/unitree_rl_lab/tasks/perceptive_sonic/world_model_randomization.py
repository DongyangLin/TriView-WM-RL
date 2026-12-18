# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""WMRL v7 uses reference xi33 without pushes; legacy v6 DR is archived below.

Ranges/modes/selectors come from the original task declarations. Newton has a
single Coulomb coefficient: use sampled dynamic mu; preserve static-mu targets
for provenance. Restitution is represented by an explicitly approximate contact
damping ratio, never by Newton's unused MJWarp restitution buffer alone.
"""
import math
import re

import torch
import warp as wp
from newton import ModelFlags

from .world_model_training_contract import teacher_f_training_contract


def restitution_contact_gains(restitution, time_constant=.01):
    loge = restitution.clamp_min(1e-8).log()
    zeta = torch.where(restitution <= 0, torch.ones_like(loge), -loge/torch.sqrt(math.pi**2+loge.square()))
    return 1/(time_constant*zeta).square(), torch.full_like(zeta,2/time_constant)


def _write_shape_property(robot, model, name, value):
    view = robot.root_view
    binding = view.get_attribute(name, model)
    wp.to_torch(binding)[:, 0].copy_(value)
    # Indexed bindings can be staging arrays. Scatter them back into the model.
    view.set_attribute(name, model, binding)


class LegacyTeacherFDomainRandomization:
    def __init__(self, env):
        self.env, self.robot = env, env.native_scene['robot']
        self.contract = teacher_f_training_contract()
        self.events = self.contract['events']
        robot, n = self.robot, env.num_envs
        self.mass_ids = [i for i,name in enumerate(robot.body_names) if re.fullmatch(
            self.events['randomize_rigid_body_mass']['params']['asset_cfg']['body_names'],name)]
        self.com_ids = [i for i,name in enumerate(robot.body_names) if re.fullmatch(
            self.events['base_com']['params']['asset_cfg']['body_names'],name)]
        if not self.mass_ids or len(self.com_ids) != 1:
            raise ValueError('Teacher F DR body selectors do not match current native articulation')
        self.nominal_default = robot.data.default_joint_pos.torch.clone()
        self.nominal_mass = robot.data.body_mass.torch.clone()
        self.nominal_inertia = robot.data.body_inertia.torch.clone()
        self.nominal_com = robot.data.body_com_pos_b.torch.clone()
        self.push_count = 0
        self.revision = 0
        self.time_left = torch.empty(n,device=env.device)
        self.last_push_ids = torch.empty(0,dtype=torch.long,device=env.device)
        self._sample_timer(torch.arange(n,device=env.device))
        self.startup()

    def _uniform(self, bounds, shape):
        lo,hi = bounds
        return torch.rand(shape,device=self.env.device)*(hi-lo)+lo

    def _sample_timer(self, ids):
        self.time_left[ids] = self._uniform(self.events['push_robot']['interval_range_s'], (ids.numel(),))

    def _binding(self, name):
        return wp.to_torch(self.robot._root_view.get_attribute(name,self.env.sim.physics_manager.get_model())[:,0])

    @torch.no_grad()
    def startup(self):
        n, e = self.env.num_envs, self.events
        self.defaults = self.nominal_default+self._uniform(e['add_joint_default_pos']['params']['pos_distribution_params'],self.nominal_default.shape)
        self.masses = self.nominal_mass.clone()
        factor = self._uniform(e['randomize_rigid_body_mass']['params']['mass_distribution_params'],(n,len(self.mass_ids)))
        self.masses[:,self.mass_ids] *= factor
        self.inertias = self.nominal_inertia.clone()
        shape = (n,len(self.mass_ids))+(1,)*(self.inertias.ndim-2)
        self.inertias[:,self.mass_ids] *= factor.reshape(shape)
        self.coms = self.nominal_com.clone()
        ranges = e['base_com']['params']['com_range']
        offset = torch.stack([self._uniform(ranges[key],(n,)) for key in ('x','y','z')],-1)
        self.coms[:,self.com_ids] += offset[:,None]
        material = e['physics_material']['params']
        buckets = material['num_buckets']
        self.material_buckets = torch.stack([self._uniform(material[key],(buckets,)) for key in
            ('static_friction_range','dynamic_friction_range','restitution_range')],-1)
        self.bucket_ids = torch.randint(buckets,self._binding('shape_material_mu').shape,device=self.env.device)
        self.apply()

    @torch.no_grad()
    def apply(self):
        self.revision += 1
        robot, env = self.robot,self.env
        robot.data.default_joint_pos.torch.copy_(self.defaults)
        env.default_position.copy_(self.defaults)
        robot.set_masses_index(masses=self.masses)
        robot.set_inertias_index(inertias=self.inertias.reshape(env.num_envs,len(robot.body_names),9))
        robot.set_coms_index(coms=self.coms)
        manager = env.sim.physics_manager
        model = manager.get_model()
        samples = self.material_buckets[self.bucket_ids]
        ke, kd = restitution_contact_gains(samples[..., 2], 2 * env.physics_dt)
        _write_shape_property(robot, model, 'shape_material_mu', samples[..., 1])
        _write_shape_property(robot, model, 'shape_material_restitution', samples[..., 2])
        _write_shape_property(robot, model, 'shape_material_ke', ke)
        _write_shape_property(robot, model, 'shape_material_kd', kd)
        robot_shapes = wp.to_torch(model.shape_body)>=0
        # Mode 2 uses native time-constant/damping-ratio conversion, rather than
        # force-space mass scaling or an asset-authored raw solref override.
        wp.to_torch(model.mujoco.solref_mode)[robot_shapes] = 2
        wp.to_torch(model.mujoco.geom_priority)[robot_shapes] = 1
        wp.to_torch(model.mujoco.geom_priority)[~robot_shapes] = 0
        # Priority is structural in Newton's MJWarp binding, so update the
        # already constructed solver's corresponding static geom array too.
        solver = manager._solver
        body = wp.to_torch(solver.mjw_model.geom_bodyid)
        priority = wp.to_torch(solver.mjw_model.geom_priority)
        priority.copy_((body>0).to(priority.dtype))
        # Robot priority makes robot-ground material sampling effective despite
        # ground mu=1; robot-robot keeps MuJoCo's equal-priority pair mixing.
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        env.native_scene.write_data_to_sim()
        env.sim.forward()
        env.native_scene.update(0.)
        torch.testing.assert_close(robot.data.body_mass.torch,self.masses,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(robot.data.body_com_pos_b.torch,self.coms,atol=1e-6,rtol=1e-6)

    @torch.no_grad()
    def interval(self):
        self.time_left -= self.env.step_dt
        ids = (self.time_left<1e-6).nonzero(as_tuple=True)[0]
        self.last_push_ids = ids
        if not ids.numel():
            return
        self._sample_timer(ids)
        ranges = self.events['push_robot']['params']['velocity_range']
        delta = torch.stack([self._uniform(ranges.get(key,(0.,0.)),(ids.numel(),)) for key in ('x','y','z','roll','pitch','yaw')],-1)
        velocity = self.robot.data.root_com_vel_w.torch[ids].clone()+delta
        self.robot.write_root_com_velocity_to_sim_index(root_velocity=velocity,env_ids=ids)
        self.env.native_scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.native_scene.update(0.)
        self.push_count += ids.numel()

    def state_dict(self):
        return {name:getattr(self,name).detach().cpu().clone() for name in
            ('defaults','masses','inertias','coms','material_buckets','bucket_ids','time_left')} | {'push_count':self.push_count}

    def load_state_dict(self, state):
        for name in ('defaults','masses','inertias','coms','material_buckets','bucket_ids','time_left'):
            value = state[name].to(self.env.device)
            if value.shape != getattr(self,name).shape:
                raise ValueError(f'Randomization checkpoint shape differs: {name}')
            setattr(self,name,value.clone())
        self.push_count = int(state['push_count'])
        self.apply()

    def audit_solver(self):
        """Read the active MJWarp arrays, not merely the requested DR buffers."""
        model = self.env.sim.physics_manager.get_model()
        solver = self.env.sim.physics_manager._solver
        shape_ids = wp.to_torch(solver.mjc_geom_to_newton_shape).long()
        selected = (shape_ids>=0) & (wp.to_torch(model.shape_body)[shape_ids.clamp_min(0)]>=0)
        ids = shape_ids.clamp_min(0)
        actual_mu = wp.to_torch(solver.mjw_model.geom_friction)[...,0]
        expected_mu = wp.to_torch(model.shape_material_mu)[ids]
        ke,kd = wp.to_torch(model.shape_material_ke)[ids],wp.to_torch(model.shape_material_kd)[ids]
        expected_solref = torch.stack((2/kd,kd/2/ke.sqrt()),-1)
        actual_solref = wp.to_torch(solver.mjw_model.geom_solref)
        body_ids = wp.to_torch(solver.mjc_body_to_newton).long()
        body_mask = body_ids>=0
        expected_mass = wp.to_torch(model.body_mass)[body_ids.clamp_min(0)]
        actual_mass = wp.to_torch(solver.mjw_model.body_mass)
        errors = {"solver_mu":float((actual_mu-expected_mu)[selected].abs().max()),
                  "solver_solref":float((actual_solref-expected_solref)[selected].abs().max()),
                  "solver_mass":float((actual_mass-expected_mass)[body_mask].abs().max())}
        if max(errors.values())>2e-5:
            raise AssertionError(errors)
        return errors

    def report(self):
        return {'startup_applied':True,'push_count':self.push_count,'mass_body_names':[self.robot.body_names[i] for i in self.mass_ids],
            'material_mapping':'sampled dynamic Coulomb mu + restitution-to-contact-damping approximation; robot-ground priority=1',
            'static_dynamic_independent':False,'restitution_exact':False,'num_buckets':len(self.material_buckets)}


class TeacherFDomainRandomization:
    """WMRL-only reference DR. Original PPO Teacher events remain unchanged.

    Matches supermimic.env: friction/COM once per environment, q-default
    offsets every episode. No mass, restitution, or interval-push randomness.
    Asset PD/contact constants and this project's RSI implementation stay fixed.
    """
    def __init__(self,env):
        self.env,self.robot=env,env.native_scene['robot'];r=self.robot;n=env.num_envs
        self.nominal_default=r.data.default_joint_pos.torch.clone()
        self.nominal_mass=r.data.body_mass.torch.clone();self.nominal_inertia=r.data.body_inertia.torch.clone()
        self.nominal_com=r.data.body_com_pos_b.torch.clone()
        self.com_ids=[list(r.body_names).index('torso_link')];self.mass_ids=[]
        self.defaults=self.nominal_default.clone();self.coms=self.nominal_com.clone()
        self.friction=torch.empty(n,1,device=env.device).uniform_(.3,1.2)
        offset=torch.stack((torch.empty(n,device=env.device).uniform_(-.025,.025),
            torch.empty(n,device=env.device).uniform_(-.05,.05),torch.empty(n,device=env.device).uniform_(-.05,.05)),-1)
        self.coms[:,self.com_ids[0]]+=offset
        self.push_count=0;self.revision=0;self._restore_offsets_once=False
        self._fixed_ke=self._binding('shape_material_ke').clone();self._fixed_kd=self._binding('shape_material_kd').clone()
        self._fixed_restitution=self._binding('shape_material_restitution').clone()
        self._solver_solref=wp.to_torch(env.sim.physics_manager._solver.mjw_model.geom_solref).clone()
        self.apply()

    def _binding(self,name):
        return wp.to_torch(self.robot._root_view.get_attribute(name,self.env.sim.physics_manager.get_model())[:,0])

    @torch.no_grad()
    def apply(self):
        self.revision+=1
        self.robot.data.default_joint_pos.torch.copy_(self.defaults);self.env.default_position.copy_(self.defaults)
        self.robot.set_coms_index(coms=self.coms)
        manager = self.env.sim.physics_manager
        model = manager.get_model()
        _write_shape_property(self.robot, model, 'shape_material_mu', self.friction)
        body=wp.to_torch(model.shape_body)
        wp.to_torch(model.shape_material_mu)[body<0]=.3
        # Reference uses equal priority / max pair friction. Each robot shape
        # shares its environment mu>=.3, so the ground cannot override it.
        wp.to_torch(model.mujoco.geom_priority).zero_()
        wp.to_torch(manager._solver.mjw_model.geom_priority).zero_()
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self.env.native_scene.write_data_to_sim();self.env.sim.forward();self.env.native_scene.update(0.)
        self.check_fixed_properties()

    @torch.no_grad()
    def reset_offsets(self,ids):
        if self._restore_offsets_once:
            self._restore_offsets_once=False
            return
        self.defaults[ids]=self.nominal_default[ids]+torch.empty(len(ids),29,device=self.env.device).uniform_(-.01,.01)
        self.robot.data.default_joint_pos.torch[ids]=self.defaults[ids]
        self.env.default_position[ids]=self.defaults[ids];self.revision+=1

    def interval(self):
        # Intentionally no timer, RNG consumption, or velocity write.
        return

    def check_fixed_properties(self):
        for actual,expected in ((self.robot.data.body_mass.torch,self.nominal_mass),
            (self.robot.data.body_inertia.torch,self.nominal_inertia),
            (self._binding('shape_material_ke'),self._fixed_ke),(self._binding('shape_material_kd'),self._fixed_kd),
            (self._binding('shape_material_restitution'),self._fixed_restitution)):
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)

    def state_dict(self):
        return {'profile':'supermimic_xi33_v7',**{k:getattr(self,k).detach().cpu().clone() for k in ('defaults','coms','friction')}}

    def load_state_dict(self,state):
        if state.get('profile')!='supermimic_xi33_v7':raise ValueError('DR checkpoint profile differs')
        for name in ('defaults','coms','friction'):
            value=state[name].to(self.env.device)
            if value.shape!=getattr(self,name).shape:raise ValueError('DR checkpoint shape differs: '+name)
            setattr(self,name,value.clone())
        self.apply();self._restore_offsets_once=True

    def audit_solver(self):
        manager=self.env.sim.physics_manager;model=manager.get_model();solver=manager._solver
        ids=wp.to_torch(solver.mjc_geom_to_newton_shape).long();valid=ids>=0;ids=ids.clamp_min(0)
        mu=wp.to_torch(solver.mjw_model.geom_friction)[...,0]
        expected=wp.to_torch(model.shape_material_mu)[ids]
        body=wp.to_torch(solver.mjc_body_to_newton).long();ok=body>=0
        errors={'solver_mu':float((mu-expected)[valid].abs().max()),
            'solver_solref_fixed':float((wp.to_torch(solver.mjw_model.geom_solref)-self._solver_solref).abs().max()),
            'solver_mass':float((wp.to_torch(solver.mjw_model.body_mass)-wp.to_torch(model.body_mass)[body.clamp_min(0)])[ok].abs().max())}
        self.check_fixed_properties()
        if max(errors.values())>2e-5:raise AssertionError(errors)
        return errors

    def report(self):
        return {'profile':'supermimic_xi33_v7','startup_applied':True,'push_enabled':False,'push_count':0,
            'mass_randomization':False,'restitution_randomization':False,'friction_range':[.3,1.2],
            'friction_shared_across_shapes':True,'q_default_offset_range':[-.01,.01],
            'q_default_resampled_per_episode':True,'com_ranges':[[-.025,.025],[-.05,.05],[-.05,.05]],
            'contact_stiffness_damping':'fixed original asset constants'}
