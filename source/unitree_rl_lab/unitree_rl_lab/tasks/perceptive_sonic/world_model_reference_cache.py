# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Snapshot active MotionLib reference tensors; retain generations used by replay.

No simulator state is rolled forward to create future references. Native
Teacher reset/XY/Z conventions remain authoritative at the tensor boundary.
"""
import torch
from rsl_rl.world_model_teacher.reference_context import ReferenceFrames


class TeacherReferenceCache:
    def __init__(self,env):self.env=env;self.entries={}

    @torch.no_grad()
    def register_current(self):
        e=self.env;c=e.reference;bank=e.motion_bank;generation=bank.generation if bank is not None else 0
        if generation in self.entries:return generation
        if bank is None:
            bodies=torch.cat(tuple(c._sequence[k] for k in ('position','quaternion','linear_velocity','angular_velocity')),-1).clone()
            joints=torch.cat((c._joint_position,c._joint_velocity),-1).clone()
            offsets=torch.tensor([0,len(bodies)],device=e.device)
        else:
            lengths=bank.lib.get_time_step_total(torch.arange(len(bank.keys),device=e.device)).long()
            offsets=torch.cat((lengths.new_zeros(1),lengths.cumsum(0)))
            total=int(offsets[-1]);bodies=torch.empty(total,14,13,device=e.device);joints=torch.empty(total,58,device=e.device)
            for lo in range(0,total,65536):
                flat=torch.arange(lo,min(total,lo+65536),device=e.device)
                ids=torch.searchsorted(offsets[1:],flat,right=True);frames=flat-offsets[ids]
                bodies[lo:lo+len(flat)]=torch.cat(tuple(getattr(bank.lib,getter)(ids,frames) for getter in
                    ('get_body_pos_w','get_body_quat_w','get_body_lin_vel_w','get_body_ang_vel_w')),-1)
                joints[lo:lo+len(flat)]=torch.cat((bank.lib.get_dof_pos(ids,frames),bank.lib.get_dof_vel(ids,frames)),-1)
        sidecar=c.reference_contact_events
        contact=torch.stack((sidecar.contact_mask.float(),sidecar.contact_confidence.float()),-1).clone()
        self.entries[generation]=ReferenceFrames(offsets,bodies,joints,contact)
        return generation

    @torch.no_grad()
    def contexts(self,layout,identity,origin,initial,horizon,foot_ids):
        device=self.env.device;identity=identity.to(device);origin=origin.to(device);initial=initial.to(device)
        result=torch.empty(horizon+1,len(identity),layout.context_dim,device=device)
        for generation in identity[:,0].unique().tolist():
            if generation not in self.entries:raise RuntimeError('Missing replay reference generation: '+str(generation))
            use=(identity[:,0]==generation).nonzero(as_tuple=True)[0]
            result[:,use]=self.entries[generation].contexts(layout,identity[use,1],identity[use,2],origin[use],initial[use],
                horizon,self.env.reference.frame_skips,foot_ids)
        return result

    def prune(self,needed):
        current=self.register_current();keep=set(needed)|{current}
        self.entries={k:v for k,v in self.entries.items() if k in keep}

    def state_dict(self):
        return {generation:{key:getattr(value,key).detach().cpu() for key in ('offsets','bodies','joints','contact')}
            for generation,value in self.entries.items()}

    def load_state_dict(self,state):
        self.entries={int(g):ReferenceFrames(**{k:v.to(self.env.device) for k,v in values.items()}) for g,values in state.items()}
        # Live physics is freshly RSI-reset on resume. Give its freshly loaded
        # subset a NEW identity; saved replay still resolves its original refs.
        if self.env.motion_bank is not None:
            self.env.motion_bank.generation=max(self.entries,default=-1)+1
            self.env._motion_generation=self.env.motion_bank.generation
        self.register_current()
