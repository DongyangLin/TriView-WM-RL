# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Randomize friction, torso center of mass and joint offsets in Newton."""

import torch
import warp as wp
from newton import ModelFlags


def _write_shape_property(robot, model, name, value):
    view = robot.root_view
    binding = view.get_attribute(name, model)
    wp.to_torch(binding)[:, 0].copy_(value)
    # Indexed bindings can be staging arrays. Scatter them back into the model.
    view.set_attribute(name, model, binding)


class DomainRandomization:
    """Domain randomization for G1 tracking.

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
