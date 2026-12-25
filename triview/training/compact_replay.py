# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Compact replay of real sensor measurements and trajectories."""
from dataclasses import dataclass
import torch
from .replay import ReplayConfig,WorldModelReplay
from .state import unflatten_state
from .compact_loss import CompactBatch
from .compact_model import height_features

@dataclass(frozen=True)
class CompactReplayConfig(ReplayConfig):
    physics_dim:int=33
    physical_sensor_dim:int=0
    reference_schedule:bool=True
    compact_context:bool=False  # production opts in; archived full-context replay stays readable
    contact_impulse: bool = False
    recompute_geometry: bool = False
    side_contact: bool = False
    region_count: int = 0
    rssm_dim: int = 0
    sonic_stride: int = 0
    impulse_groups: int = 0

class CompactReplay(WorldModelReplay):
    history_fields=('state','physics','memory','valid')
    imagination_fields=('state','height','physics','memory','context')
    @staticmethod
    def field_spec(config):
        spec=WorldModelReplay.field_spec(config)
        del spec['next_memory']
        spec['physics']=((config.physics_dim,),torch.float32)
        auxiliary_dim = 10 + config.physical_sensor_dim + (8 if config.contact_impulse else 0)
        auxiliary_dim += 2 if config.side_contact else 0
        spec['auxiliary_target'] = ((auxiliary_dim,), torch.float32)
        if config.recompute_geometry:
            del spec['height'], spec['next_height']
        if config.compact_context:
            if not config.reference_schedule:raise ValueError('Context compression requires reference identities')
            from .reference_context import CONTEXT_SEED_DIM
            spec['context']=((CONTEXT_SEED_DIM,),torch.float32)
        if config.reference_schedule:
            spec['reference_id']=((3,),torch.int64)
            spec['reference_origin']=((3,),torch.float32)
        return spec

    @torch.no_grad()
    def add(self,transition,*,schema_id):
        if self.config.compact_context:
            from .reference_context import context_seed
            from .compact_contract import CompactLayout
            transition=dict(transition)
            transition['context']=context_seed(CompactLayout(self.config.reward_term_names),transition['context'])
        return super().add(transition,schema_id=schema_id)

    def state_dict(self):
        state = super().state_dict()
        if not self.config.impulse_groups:
            state["config"].pop("impulse_groups")
        if not self.config.sonic_stride:
            state["config"].pop("sonic_stride")
        if not self.config.rssm_dim:
            state["config"].pop("rssm_dim")
        return state

    def load_state_dict(self,state):
        state=dict(state);state['config']=dict(state['config'])
        state['config'].setdefault('compact_context',False)
        state['config'].setdefault('physical_sensor_dim',0)
        state['config'].setdefault('contact_impulse',False)
        state['config'].setdefault('recompute_geometry',False)
        state['config'].setdefault('side_contact',False)
        state['config'].setdefault('region_count',0)
        state['config'].setdefault('rssm_dim',0)
        state['config'].setdefault('sonic_stride',0)
        state['config'].setdefault('impulse_groups',0)
        return super().load_state_dict(state)

    def resolved_context(self,window,device):
        value=window['context']
        if value.shape[-1]!=self.config.context_dim:
            if not hasattr(self,'context_resolver'):raise ValueError('Compact replay needs an explicit reference context resolver')
            shape=value.shape[:-1]
            value=self.context_resolver(window['reference_id'].flatten(0,1),window['reference_origin'].flatten(0,1),value.flatten(0,1))
            value=value.reshape(*shape,self.config.context_dim)
        return value.to(device)

    def sample_imagination(self,batch_size,horizon,history_length=10,max_attempts=16):
        if not self.config.reference_schedule:
            return super().sample_imagination(batch_size,horizon,history_length,max_attempts)
        if min(batch_size,horizon,history_length)<1 or self.size<1:raise ValueError('Invalid imagination request')
        device=self.data['valid'].device;chosen_starts=[];chosen_envs=[];remaining=batch_size
        for _ in range(max_attempts):
            count=max(2*remaining,32)
            starts=torch.randint(self.size,(count,),device=device);envs=torch.randint(self.config.num_envs,(count,),device=device)
            first=self.windows(starts,envs,1,fields=())
            step=first['episode_step'][:,0]
            back=torch.minimum(torch.arange(history_length-1,-1,-1,device=device)[None],step[:,None])
            rows=(self.ptr-self.size+starts[:,None]-back)%self.config.steps;ids=envs[:,None].expand_as(rows)
            good=first['valid'][:,0]&(back<=starts[:,None]).all(-1)
            good&=(self.data['episode_id'][rows,ids]==first['episode_id'][:,:1]).all(-1)
            good&=(self.data['episode_step'][rows,ids]==step[:,None]-back).all(-1)
            good&=self.data['valid'][rows,ids].all(-1)
            # Actor/Critic handle time limits and clip ends inside imagination.
            # Sampling uses no future outcomes from the real replay.
            eligible=good.nonzero(as_tuple=True)[0][:remaining]
            if len(eligible):
                chosen_starts.append(starts[eligible]);chosen_envs.append(envs[eligible]);remaining-=len(eligible)
            if not remaining:break
        if remaining:raise ValueError('Insufficient valid present/history and reference horizon for imagined starts')
        starts,envs=torch.cat(chosen_starts),torch.cat(chosen_envs)
        fields = tuple(name for name in self.imagination_fields if name in self.spec)
        window = self.windows(starts, envs, 1, fields=(*fields, 'reference_id', 'reference_origin'))
        if self.config.contact_impulse:
            prior = (self.ptr - self.size + starts - 1) % self.config.steps
            same_episode = self.data['episode_id'][prior, envs] == window['episode_id'][:, 0]
            current_step = window['episode_step'][:, 0]
            consecutive = self.data['episode_step'][prior, envs] + 1 == current_step
            available = (starts > 0) & (current_step > 0) & same_episode & consecutive & self.data['valid'][prior, envs]
            contact = self.data['auxiliary_target'][prior, envs, -2:]
            window['initial_contact'] = torch.where(available[:, None], contact, 0.)
        history = self.history(starts, envs, history_length)
        if self.config.rssm_dim:
            history["rssm_prefix"] = self.filter_prefix(starts, envs, device)[0]
        return window, history, envs
    def sample_dynamics_batch(self, batch_size, horizon, device):
        # Dynamics uses endogenous state/action plus the saved terrain category.
        # Full future reference frames are reconstructed for Actor/Critic instead.
        fields = tuple(name for name in ('state', 'next_state', 'height', 'next_height', 'action', 'control',
                                        'physics', 'context', 'memory', 'reward_components', 'auxiliary_target',
                                        'terminated') if name in self.spec)
        window = self.sample_windows(batch_size, horizon, fields=fields)
        return self.to_world_model_batch(window, device, resolve_reference=False)

    @torch.no_grad()
    def to_world_model_batch(self,window,device,*,resolve_reference=True):
        valid=window['valid'].clone()
        previous=valid[:,:-1]&~window['episode_end'][:,:-1]
        valid &= torch.cat((torch.ones_like(valid[:,:1]),previous),1).long().cumprod(1).bool()
        mask=valid.to(device)
        z = height_features(window['height'].to(device)).detach() if 'height' in window else None
        z1 = height_features(window['next_height'].to(device)).detach() if 'next_height' in window else None
        get=lambda name:window[name].to(device)
        context = self.resolved_context(window,device) if resolve_reference else get('context')
        return CompactBatch(unflatten_state(get('state')),unflatten_state(get('next_state')),z,z1,get('action'),get('control'),
            get('physics'),context,get('memory'),get('reward_components'),self.config.reward_term_names,get('auxiliary_target'),
            get('terminated'),get('episode_end'),mask, sensor=get('sensor') if 'sensor' in window else None,
            alignment_contact=get('alignment_contact') if 'alignment_contact' in window else None)
