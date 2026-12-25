# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Separate reference context, physical parameters and raw height scans."""
from dataclasses import dataclass
from math import prod
import torch
from torch import nn

from triview import compat

CONTEXT_SHAPES=(('reference_bodies',(14,13)),('orientation_target',(14,4)),
 ('future_joint_reference',(10,58)),('future_root_quaternion',(10,4)),('future_foot_xy',(4,2,2)),
 ('reference_contact',(2,2)),('terrain',(8,)),('motion_completed',(1,)))
MEMORY_SHAPES=(('previous_action',(29,)),('previous_residual',(29,)),('sidecar',(2,9)),
 ('foot_timers',(2,4)),('path_progress',(406,)),('episode_clock',(3,)))

@dataclass(frozen=True)
class CompactLayout:
    reward_names: tuple[str,...]
    version: str=compat.COMPACT_LAYOUT
    @property
    def context_dim(self):return sum(prod(s) for _,s in CONTEXT_SHAPES)
    @property
    def landing(self):return self.version == "triview_v16_landing"
    @property
    def memory_shapes(self):
        return MEMORY_SHAPES + (("landing", (2,8)),) if self.landing else MEMORY_SHAPES
    @property
    def memory_dim(self):return sum(prod(s) for _,s in self.memory_shapes)
    @staticmethod
    def pack(fields,shapes):return torch.cat([fields[k].flatten(1) for k,_ in shapes],-1)
    @staticmethod
    def unpack(value,shapes):
        if value.shape[-1]!=sum(prod(s) for _,s in shapes):raise ValueError('Compact task layout mismatch')
        return {k:v.reshape(*value.shape[:-1],*s) for (k,s),v in zip(shapes,value.split([prod(s) for _,s in shapes],-1))}
    def context(self,x):return self.unpack(x,CONTEXT_SHAPES)
    def memory(self,x):return self.unpack(x,self.memory_shapes)
    def pack_context(self,x):return self.pack(x,CONTEXT_SHAPES)
    def pack_memory(self,x):return self.pack(x,self.memory_shapes)


class CompactPhysics(nn.Module):
    """Only actual randomized DOFs; fixed asset/PD parameters stay metadata.

    xi = q-default offsets29, selected mass ratios3, torso COM offsets3,
    per-geometry effective mu(S), per-geometry effective damping ratio(S).
    """
    def __init__(self,default_position,default_velocity,nominal_mass,nominal_com,joint_limits,mass_ids,torso_id,num_shapes):
        super().__init__()
        if len(mass_ids)!=3:raise ValueError('Compact codec requires three randomized bodies')
        for name,value in (('default_position',default_position),('default_velocity',default_velocity),
                           ('nominal_mass',nominal_mass),('nominal_com',nominal_com),('joint_limits',joint_limits)):
            self.register_buffer(name,value.detach().clone())
        self.mass_ids=tuple(mass_ids);self.torso_id=int(torso_id);self.num_shapes=int(num_shapes)
    @property
    def dimension(self):return 35+2*self.num_shapes
    def get_extra_state(self):return (self.mass_ids,self.torso_id,self.num_shapes)
    def set_extra_state(self,s):
        if s!=self.get_extra_state():raise ValueError('Compact physics body/geometry ordering differs')
    def encode(self,defaults,masses,coms,mu,ke,kd):
        ratio=masses[...,self.mass_ids]/self.nominal_mass[list(self.mass_ids)]
        offset=coms[...,self.torso_id,:]-self.nominal_com[self.torso_id]
        damping=kd/(2*ke.clamp_min(1e-12).sqrt())
        return torch.cat((defaults-self.default_position,ratio,offset,mu,damping),-1)
    def defaults(self,xi):
        q=self.default_position+xi[...,:29]
        return torch.stack((q,self.default_velocity.expand_as(q)),-2)
    def com(self,xi):
        offset=xi[...,32:35]
        mask=torch.nn.functional.one_hot(torch.tensor(self.torso_id,device=xi.device),len(self.nominal_com)).to(xi)
        return self.nominal_com+mask[...,None]*offset[...,None,:]
    def normalize(self,xi):
        if xi.shape[-1]!=self.dimension:raise ValueError('Actual compact physics parameters required')
        scale=xi.new_tensor([.025,.05,.05])
        return torch.cat((xi[...,:29]/.01,(xi[...,29:32]-1.65)/.85,xi[...,32:35]/scale,
                          (xi[...,35:35+self.num_shapes]-.75)/.45,(xi[...,35+self.num_shapes:]-.6)/.4),-1)


class ReferencePhysics(nn.Module):
    """Reference xi33: shared friction1, default-q offsets29, torso COM3.

    Mass/inertia, contact stiffness/damping and all PD parameters are fixed
    asset constants checked by the runner, not redundant neural inputs.
    """
    def __init__(self,default_position,default_velocity,nominal_mass,nominal_com,joint_limits,torso_id):
        super().__init__();self.torso_id=int(torso_id)
        for name,value in (('default_position',default_position),('default_velocity',default_velocity),
            ('nominal_mass',nominal_mass),('nominal_com',nominal_com),('joint_limits',joint_limits)):
            self.register_buffer(name,value.detach().clone())
        torso = torch.arange(len(self.nominal_com), device=self.nominal_com.device) == self.torso_id
        self.register_buffer("torso_mask", torso[:, None].to(self.nominal_com), persistent=False)
    dimension=33
    def get_extra_state(self):return {'schema':'reference_xi33','torso_id':self.torso_id}
    def set_extra_state(self,value):
        if value!=self.get_extra_state():raise ValueError('Reference xi33 ordering differs')
    def encode(self,defaults,masses,coms,mu,*_):
        if not torch.allclose(mu,mu[...,:1].expand_as(mu),atol=1e-6,rtol=1e-6):raise ValueError('Shared per-env friction required')
        return torch.cat((mu[...,:1],defaults-self.default_position,coms[...,self.torso_id,:]-self.nominal_com[self.torso_id]),-1)
    def defaults(self,xi):
        q=self.default_position+xi[...,1:30]
        return torch.stack((q,self.default_velocity.expand_as(q)),-2)
    def com(self,xi):
        return self.nominal_com + self.torso_mask * xi[..., None, 30:33]
    def contact_friction(self, xi):
        return xi[..., 0]

    def normalize(self,xi):
        if xi.shape[-1]!=33:raise ValueError('Reference xi33 required')
        # Exactly supermimic.mdp.normalize_xi (including .05 on all COM axes).
        return torch.cat(((xi[...,:1]-.75)/.45,xi[...,1:30]/.01,xi[...,30:33]/.05),-1)
