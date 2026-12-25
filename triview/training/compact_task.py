# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""External reference, FK, task-state transitions and rewards for compact WM.

Nothing here reads an environment. Real scalar rewards remain the original
simulation functions. Imagination uses their hard event values and smooth
surrogate derivatives at discrete thresholds.
"""
from dataclasses import dataclass
from typing import NamedTuple
import math
import torch
from .device_constants import indices_like, values_like
from torch import nn
from .compact_model import SENSOR_CONTACT_THRESHOLD
from .kinematics import BodyState
from .state import invariant_features
from .rotations import quat_to_mat,yaw_mat


@dataclass(frozen=True)
class FailureConfig:
    orientation_limit:float=.8
    anchor_gravity_limit:float=.6
    window_seconds:float=2.
    progress_threshold:float=.5
    persistence_seconds:float=.75
    minimum_reference_displacement:float=.2
    dt:float=.02
    soft_width:float=.05


class CompactTaskOutput(NamedTuple):
    total:torch.Tensor
    analytic_components:torch.Tensor
    failure:torch.Tensor
    next_memory:torch.Tensor
    contact:torch.Tensor
    contact_logits:torch.Tensor
    timers:torch.Tensor
    bodies:BodyState
    unsupported_sole:torch.Tensor | None = None
    timeout:torch.Tensor | None = None
    clip_end:torch.Tensor | None = None


def with_gradient(hard_value, smooth_value):
    """Use the original value in the rollout and a surrogate during backward."""
    return hard_value.detach() + (smooth_value - smooth_value.detach())


def advance_foot_timers(previous, substep_contact, dt, min_air_time):
    """Advance Newton's four contact clocks and compute a differentiable landing probability.

    A qualifying landing follows an uninterrupted flight, then stays in contact
    until the last sensor sample. The air-time gate exceeds one control
    interval, so a within-step bounce cannot qualify. Never count an initial
    contact from reset as a flight. No measured future timers enter imagination.
    """
    if min_air_time < dt:
        raise ValueError("The landing gate must span at least one control interval")
    c, last_c, a, last_a = previous.unbind(-1)
    step = dt / substep_contact.shape[-1]
    # The sensor includes the transition substep in the previous phase duration.
    # Keep probability gradients local instead of differentiating integer clocks.
    air_prefix = (a > 0.).to(a)
    landed = torch.zeros_like(a)
    # The load score is a geometry-gated probability, not a force. Calibrate
    # the sensor clock at 0.2 (v18 replay), leaving the 15 N reward gate intact.
    # Shift the surrogate odds so its midpoint matches the hard decision.
    odds = (1. - SENSOR_CONTACT_THRESHOLD) / SENSOR_CONTACT_THRESHOLD
    for i, score in enumerate(substep_contact.unbind(-1)):
        prob = odds * score / (1. + (odds - 1.) * score)
        allowed = previous[..., 2] + (i + 1) * step >= min_air_time
        landed = (landed + air_prefix * allowed) * prob
        air_prefix = air_prefix * (1. - prob)
        down = score > SENSOR_CONTACT_THRESHOLD
        last_a = torch.where(down & (a > 0.), a + step, last_a)
        last_c = torch.where(~down & (c > 0.), c + step, last_c)
        c = torch.where(down, c + step, 0.)
        a = torch.where(down, 0., a + step)
    return torch.stack((c, last_c, a, last_a), -1), landed


def advance_sidecar(old,expected,confidence,actual,ended,dt,*,smooth=False,width=.1):
    """Original debounce transitions, with optional straight-through gradients."""
    hard = _advance_sidecar(old,expected,confidence,actual,(ended > .5).to(actual),dt,smooth=False,width=width)
    if not smooth:
        return hard
    surrogate = _advance_sidecar(old,expected,confidence,actual,ended,dt,smooth=True,width=width)
    return with_gradient(hard,surrogate)


def _advance_sidecar(old,expected,confidence,actual,ended,dt,*,smooth=False,width=.1):
    """Original nine states/foot, with a functional hard or smooth latch."""
    prev,acc,ref,latch,on,off,rises,zfrag,zdur=old.unbind(-1)
    active=expected>.5
    rising=active & ~(prev>.5)
    acc=torch.where(rising,0.,acc)+active*actual*dt
    ref=torch.where(rising,0.,ref)+active*dt
    latch=torch.where(rising,0.,latch)
    on=torch.where(rising,0.,on);off=torch.where(rising,0.,off);rises=torch.where(rising,0.,rises)
    want=torch.sigmoid((actual-.5)/width) if smooth else (actual>.5).to(actual)
    on=torch.where(active,want*(on+1),on)
    off=torch.where(active,(1-want)*(off+1),off)
    if smooth:
        new=latch+(1-latch)*torch.sigmoid((on-1.5)/width)*active
        new=new*(1-torch.sigmoid((off-1.5)/width)*active)
        actual_rise=(new-latch).clamp_min(0)*active
        extra=actual_rise*torch.sigmoid((rises-.5)/width)
    else:
        before=latch>.5
        new=((before | (active & (on>=2))) & ~(active & (off>=2))).to(actual)
        actual_rise=((new>.5)&~before&active).to(actual)
        extra=actual_rise*(rises>=1-1e-6)
    rises=rises+actual_rise
    phase_fall=(~active & (prev>.5)).to(actual)
    fall=1-(1-phase_fall)*(1-expected.gt(.5).to(actual)*ended[...,None])
    duration=(ref>1e-6).to(actual)*(.7-(acc/ref.clamp_min(.0001)).clamp(0.,2.)).clamp_min(0)*confidence*fall
    frag=extra*confidence
    keep=1-fall
    # The path termination rule uses use_event_trace=False, rho=0.
    return torch.stack((active.to(actual),acc*keep,ref*keep,new*keep,on*keep,off*keep,rises*keep,frag,duration),-1)


def advance_path(old,robot_xy,reference_xy,cfg,*,smooth=False):
    n=101
    if round(cfg.window_seconds/cfg.dt)+1!=n:raise ValueError('Path window changed. Update the compact task schema.')
    robot=torch.cat((old[...,:202].reshape(*old.shape[:-1],n,2)[...,1:,:],robot_xy[...,None,:]),-2)
    ref=torch.cat((old[...,202:404].reshape(*old.shape[:-1],n,2)[...,1:,:],reference_xy[...,None,:]),-2)
    count=(old[...,404]+1).clamp(max=n)
    dr=ref[...,1:,:]-ref[...,:-1,:];dx=robot[...,1:,:]-robot[...,:-1,:]
    lengths=dr.norm(dim=-1);moving=lengths>1e-6
    dref=torch.where(moving,lengths,0.).sum(-1)
    drobot=torch.where(moving,(dx*dr/lengths.clamp_min(1e-6)[...,None]).sum(-1),0.).sum(-1)
    rho=drobot/dref.clamp_min(1e-6)
    ready=count>=n
    threshold=math.ceil(cfg.persistence_seconds/cfg.dt)
    stall=ready & torch.isfinite(rho) & (dref>=cfg.minimum_reference_displacement) & (rho<cfg.progress_threshold)
    persist=torch.where(stall,old[...,405]+1,0.)
    fail=(persist>=threshold).to(old)
    if smooth:
        soft_stall=ready*torch.sigmoid((cfg.progress_threshold-rho)/cfg.soft_width)*torch.sigmoid((dref-cfg.minimum_reference_displacement)/.02)
        soft_persist=soft_stall*(old[...,405]+1)
        soft_failure=ready*torch.sigmoid((soft_persist-(threshold-.5))/.5)
        persist=with_gradient(persist,soft_persist)
        fail=with_gradient(fail,soft_failure)
    progress=torch.cat((robot.flatten(-2),ref.flatten(-2),count[...,None],persist[...,None]),-1)
    summary=torch.stack((rho,dref,drobot,count/n,persist/math.ceil(cfg.persistence_seconds/cfg.dt),ready.to(old)),-1)
    return progress,summary,fail.to(old)


class TrackingTask(nn.Module):
    def __init__(self,layout,physics,analytic_engine,termination_weight, failure=FailureConfig(), contact_weights=(0.,0.,0.),critic_frame="source_xyyaw"):
        super().__init__();self.layout=layout;self.physics=physics;self.analytic=analytic_engine
        self.termination_weight=float(termination_weight);self.failure_config=failure
        if critic_frame not in ("source_xyyaw","legacy_raw_world"):raise ValueError("Unknown critic frame")
        self.critic_frame=critic_frame
        self.contact_weights=tuple(float(x) for x in contact_weights)
        self._tracking_names=(*analytic_engine.analytic_names,'is_terminated','illegal_out_of_window','contact_duration_shortfall','extra_contact_rising_edge')
        self.analytic_names=layout.reward_names
        self.physics_rewards=None
        self.grounded_terrain=None
        self.undesired_contact_count=0

    def terrain_height(self,state,bodies):
        if self.grounded_terrain is None:
            raise RuntimeError("Grounded task needs the simulator terrain lookup")
        return self.grounded_terrain.height_map(state,bodies)

    def terrain_observation(self, state, xi, bodies=None):
        bodies = self.bodies(state, xi) if bodies is None else bodies
        torso = self.grounded_terrain.torso
        return self.grounded_terrain.torso_scan(bodies.position[..., torso, :], bodies.rotation[..., torso, :, :])

    def actuator_target(self, action, xi):
        """Convert actions to the joint targets applied by the native scene."""
        return self.physics.defaults(xi)[..., 0, :] + self.action_scale * action

    def contact_geometry(self, state):
        return self._contact_geometry(self.analytic.kinematics.contact_frames(state))

    def contact_witnesses(self, state, xi, samples, radii):
        bodies, frames = self.analytic.kinematics.bodies_and_contact(state, self.physics.com(xi))
        contacts = self.grounded_terrain.mesh.contacts(frames, samples, radii)
        return bodies, frames, contacts

    def mesh_frame(self, state, xi):
        from triview.rssm.mechanics import MeshFrame
        terrain = self.grounded_terrain
        bodies, frames, contacts = self.contact_witnesses(state, xi, terrain.side_samples, terrain.side_radii)
        # Empty manifolds are valid in flight. Endpoints outside the scene
        # are rejected separately by the torso scan during actor imagination.
        valid = torch.isfinite(contacts.gap).flatten(1).all(-1)
        return MeshFrame(frames, bodies, contacts, valid)

    def terrain_contact_observation(self, state, xi):
        if getattr(self.grounded_terrain, 'mesh', None) is not None:
            frame = self.mesh_frame(state, xi)
            height, valid = self.terrain_observation(state, xi, frame.bodies)
            return frame.bodies, height, valid, frame
        bodies, frames = self.analytic.kinematics.bodies_and_contact(state, self.physics.com(xi))
        height, valid = self.terrain_observation(state, xi, bodies)
        return bodies, height, valid, self._contact_geometry(frames)

    def _contact_geometry(self, frames):
        from .contact_impulse import ContactGeometry, SIDE_GATE_RANGE

        geometry = self.grounded_terrain.contact_geometry(frames.position, frames.rotation)
        support, side, side_features = self.grounded_terrain.swept_contact_patches(frames)
        features = torch.cat((geometry["features"], side_features), -1)
        # A foot deep under every tread is only usable when it still has an
        # achievable side contact. A finite height lookup alone is insufficient.
        latest_contact_valid = support.valid[..., -1] | (side.valid[..., -1] & (side.gap[..., -1] < SIDE_GATE_RANGE))
        valid = geometry["valid"] & latest_contact_valid.all(-1)
        return ContactGeometry(geometry["phi"], geometry["n"], geometry["x"], geometry["foot_R"],
                               frames.hinge_axis, frames.hinge_origin, features, valid, support, side)

    def contact_friction(self, xi):
        return self.physics.contact_friction(xi) if hasattr(self.physics, "contact_friction") else None

    def get_extra_state(self):
        from dataclasses import asdict
        return {'layout':asdict(self.layout),'termination_weight':self.termination_weight,'failure':asdict(self.failure_config),'contact_weights':self.contact_weights,'critic_frame':self.critic_frame}
    def set_extra_state(self,s):
        s=dict(s);s.setdefault('critic_frame','legacy_raw_world')
        if s!=self.get_extra_state():raise ValueError('Compact task contract differs')
    def bodies(self,state,xi):return self.analytic.kinematics(state,self.physics.com(xi))
    def body_pose(self, state):
        return self.analytic.kinematics.body_pose(state)
    def fields(self,context,memory,xi):
        c=self.layout.context(context);m=self.layout.memory(memory)
        return {'reference_anchor':c['reference_bodies'][...,0,:],'reference_bodies':c['reference_bodies'],
            'reference_body_orientation_target':c['orientation_target'],'terrain_metadata':c['terrain'],
            'reference_contact':c['reference_contact'],'joint_limits':self.physics.joint_limits.expand(*xi.shape[:-1],29,2),
            'previous_action':m['previous_action'],'previous_residual':m['previous_residual']}
    def failure(self,state,context,memory,*,smooth=True):
        c=self.layout.context(context);m=self.layout.memory(memory);cfg=self.failure_config
        path,summary,stall=advance_path(m['path_progress'],state.position[...,:2],c['reference_bodies'][...,0,:2],cfg,smooth=smooth)
        ref=quat_to_mat(c['reference_bodies'][...,0,3:7])
        z=state.rotation[...,2,2];refz=ref[...,2,2]
        gravity_error=(refz-z).abs()
        d=((torch.acos(z.clamp(-1.,1.))>cfg.orientation_limit)
           |(gravity_error>cfg.anchor_gravity_limit)|(stall>.5)).to(z)
        if smooth:
            angle=torch.acos(z.clamp(-1+1e-7,1-1e-7))
            orientation=torch.sigmoid((angle-cfg.orientation_limit)/cfg.soft_width)
            anchor=torch.sigmoid((gravity_error-cfg.anchor_gravity_limit)/cfg.soft_width)
            d=with_gradient(d,1-(1-orientation)*(1-anchor)*(1-stall))
        return d,path,summary
    def step(self,model,prediction,context,memory,xi,action,residual,*,smooth=True,bodies=None,source_rotation=None,imagined=False):
        c=self.layout.context(context);m=self.layout.memory(memory)
        bodies=self.bodies(prediction.state,xi) if bodies is None else bodies
        failure,path,_=self.failure(prediction.state,context,memory,smooth=smooth)
        foot_forces=model.foot_forces(prediction)
        if self.grounded_terrain is None or self.physics_rewards is None:
            raise RuntimeError("Grounded task needs terrain and physical reward bindings")
        events=model.events(prediction,m['foot_timers'].flatten(-2))
        foot_timers=events.timers.reshape(*xi.shape[:-1],2,4)
        event_touchdown = prediction.substep_contact is not None and model.config.event_touchdown
        if event_touchdown:
            foot_timers, landing_probability = advance_foot_timers(
                m['foot_timers'], prediction.substep_contact, self.failure_config.dt,
                self.grounded_terrain.touchdown["min_air_time"])
        # Archived and measured-input audit predictions still pack normal force
        # in the first six channels. TGI outputs it directly in world coordinates.
        physical_sensors = prediction.physical if prediction.normal_contact_force is not None else prediction.physical[..., 6:]
        peak_contacts = physical_sensors[..., :self.undesired_contact_count]
        ankle_acceleration = physical_sensors[..., self.undesired_contact_count:]
        options = {}
        if prediction.support_norm is not None:
            options["support_norm"] = prediction.support_norm
        if imagined:
            options["stumble_weight"] = prediction.substep_contact[..., -1].detach()
        physical=self.physics_rewards(bodies,self.analytic.foot_indices,foot_forces,peak_contacts,
                                      ankle_acceleration,c['terrain'],smooth=smooth,**options)
        unsupported_sole = None
        if self.layout.landing:
            timed_out = (m["episode_clock"][..., 0]+1 >= m["episode_clock"][..., 1]) | (c["motion_completed"][...,0] > .5)
            terrain, landing = self.grounded_terrain(
                prediction.state, bodies, c, foot_forces, foot_timers, history=m["landing"],
                support_norm=prediction.support_norm, failure=failure * (~timed_out),
                landing_probability=landing_probability if event_touchdown else None, smooth=smooth)
        elif prediction.load_logits is not None:
            feet = indices_like(action, self.analytic.foot_indices)
            foot_rotation = bodies.rotation[..., feet, :, :]
            offset = self.analytic.kinematics.contact_site_offset
            foot_position = bodies.position[..., feet, :] + (foot_rotation @ offset[:, None]).squeeze(-1)
            unsupported_sole, deficit = self.grounded_terrain.unsupported_sole(foot_position, foot_rotation)
            if event_touchdown:
                terrain = self.grounded_terrain(prediction.state, bodies, c, foot_forces, foot_timers,
                    landing_probability=landing_probability if smooth else None)
            else:
                terrain = self.grounded_terrain(prediction.state, bodies, c, foot_forces, foot_timers,
                                                soft_foothold=(prediction.load_logits.sigmoid(), unsupported_sole, deficit))
            # TGI's independent bootstrap cutoff remains a geometric risk check.
            unsupported_sole = unsupported_sole * self.grounded_terrain.touchdown_allowed(c)[..., None]
        else:
            terrain = self.grounded_terrain(prediction.state,bodies,c,foot_forces,foot_timers)
        fields = self.fields(context, memory, xi)
        if self.layout.landing:
            fields["progress_history"] = m["path_progress"]
        if source_rotation is not None:
            fields["source_rotation"] = source_rotation
        analytic = self.analytic.analytic_from_bodies(prediction.state, bodies, fields, action, residual)
        clock=m['episode_clock']
        clip_end = c['motion_completed'][...,0] > .5
        timeout = (clock[...,0]+1>=clock[...,1]) | clip_end
        timeout_value = timeout.to(failure)
        term=failure*(1-timeout_value)*(self.termination_weight*self.failure_config.dt)
        analytic=torch.cat((analytic,term[...,None]),-1)
        ended=1-(1-failure)*(1-timeout_value)
        sidecar=advance_sidecar(m['sidecar'],c['reference_contact'][...,0],c['reference_contact'][...,1],events.contact,ended,
                                self.failure_config.dt,smooth=smooth)
        contact_costs=torch.stack(((events.contact*(1-c['reference_contact'][...,0])*c['reference_contact'][...,1]).mean(-1),
            sidecar[...,8].mean(-1),sidecar[...,7].mean(-1)),-1)
        analytic=torch.cat((analytic,contact_costs*values_like(contact_costs, self.contact_weights)*self.failure_config.dt),-1)
        following={'previous_action':action,'previous_residual':residual,'sidecar':sidecar,
            'foot_timers':foot_timers,'path_progress':path,
            'episode_clock':torch.stack((clock[...,0]+1,clock[...,1],(clock[...,2]-1).clamp_min(1)),-1)}
        if self.layout.landing:
            following["landing"] = landing
        names=(*self._tracking_names,*self.physics_rewards.names,*self.grounded_terrain.names)
        components=torch.cat((analytic,physical,terrain),-1)[...,indices_like(action, (names.index(name) for name in self.analytic_names))]
        return CompactTaskOutput(components.sum(-1),components,failure,self.layout.pack_memory(following),
                                 events.contact,events.contact_logits,foot_timers.flatten(-2),bodies,unsupported_sole,timeout,clip_end)
    def critic_features(self,state,z,context,memory,xi,provider,*,bodies=None,detach_history=False):
        c=self.layout.context(context);m=self.layout.memory(memory)
        bodies=self.bodies(state,xi) if bodies is None else bodies
        R=state.rotation.transpose(-1,-2)
        reference=c['reference_bodies']
        ref_position=reference[...,:3]
        frame=R
        if self.critic_frame=='source_xyyaw':
            frame=yaw_mat(state.rotation).transpose(-1,-2)
            ref_rotation=quat_to_mat(reference[...,0,3:7])
            alignment=yaw_mat(state.rotation@ref_rotation.transpose(-1,-2))
            anchor=torch.cat((state.position[...,:2],reference[...,0,2:3]),-1)
            ref_position=anchor[...,None,:]+(alignment[...,None,:,:]@(ref_position-reference[...,0:1,:3])[...,None]).squeeze(-1)
        error=(frame[...,None,:,:]@(ref_position-bodies.position[...,indices_like(z, self.analytic.ref_to_robot),:])[...,None]).squeeze(-1).flatten(-2)
        root=(frame@(reference[...,0,:3]-state.position)[...,None]).squeeze(-1)
        ori=(R@quat_to_mat(reference[...,0,3:7]))[...,:,:2].flatten(-2)
        qref=c['future_joint_reference'].flatten(-2)[...,:29]
        p=m['path_progress'];robot=p[...,:202].reshape(*p.shape[:-1],101,2);ref=p[...,202:404].reshape(*p.shape[:-1],101,2)
        dr=ref[...,1:,:]-ref[...,:-1,:];dx=robot[...,1:,:]-robot[...,:-1,:];length=dr.norm(dim=-1)
        dref=length.sum(-1);drobot=(dx*dr/length.clamp_min(1e-6)[...,None]).sum((-1,-2))
        summary=torch.stack((drobot/dref.clamp_min(1e-6),dref,drobot,p[...,404]/101,p[...,405]/38,(p[...,404]>=101).to(p)),-1)
        previous, residual = m['previous_action'], m['previous_residual']
        if detach_history:
            # Local to the value readout. The next dynamics and reward still use live memory.
            previous, residual = previous.detach(), residual.detach()
        small=torch.cat((previous,residual,m['sidecar'].flatten(-2),m['foot_timers'].flatten(-2),m['episode_clock']/1000.,summary),-1)
        if self.layout.landing:
            pending = m["landing"].flatten(-2)
            small = torch.cat((small, pending.detach() if detach_history else pending), -1)
        goal=provider.motion_reference(state,context,add_noise=False).flatten(-2)
        return torch.cat((invariant_features(state),error,qref-state.joint_position,root,ori,z.flatten(-3),
                          self.physics.normalize(xi),small,goal),-1)
