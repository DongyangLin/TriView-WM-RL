# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Reset-safe compact collection; references stay outside the dynamics input."""
import torch
from .collector import WorldModelCollector

class CompactCollector(WorldModelCollector):
    def __init__(self,adapter,step,replay):
        self.adapter,self.step,self.replay=adapter,step,replay
        initial=adapter.read()
        if adapter.schema_id!=replay.schema_id:raise ValueError('Compact collector schema differs')
        self.episode_ids=torch.zeros(initial.state.shape[0],dtype=torch.long,device=initial.state.device)
    @torch.no_grad()
    def collect(self,action,residual,*,before=None,sensor=None,alignment_contact=None, decision_fields=None):
        if before is None:
            before = self.adapter.read()
        self.adapter.prepare_action(residual)
        self.adapter.capture = None
        output=self.step(action)
        if self.adapter.capture is None:raise RuntimeError('Missing compact pre-reset capture')
        after,reward,terminated,timeout,components=self.adapter.capture
        valid=before.valid&after.valid
        if not torch.equal(before.context[valid],after.context[valid]):raise RuntimeError('Reference changed before compact reward capture')
        if not torch.equal(before.physics[valid],after.physics[valid]):raise RuntimeError('Physics changed inside compact transition')
        if not torch.allclose(reward,output[1],atol=1e-6,rtol=1e-5):raise RuntimeError('Captured compact reward differs')
        if not torch.equal(terminated,output[2]) or not torch.equal(timeout,output[3]):raise RuntimeError('Captured compact flags differ')
        ended=terminated|timeout;self.adapter.clear_ended(ended)
        following = self.last_following = self.adapter.read()
        continuous=torch.isclose(after.state,following.state,atol=1e-6,rtol=1e-5).all(-1)&~ended
        continuous &= torch.isclose(after.physics,following.physics,atol=0,rtol=0).all(-1)
        if self.replay.config.rssm_dim:
            continuous &= valid & following.valid
        clock=self.adapter.layout.memory(before.memory)['episode_clock']
        executed=self.adapter.layout.memory(after.memory)['previous_action']
        transition={'state':before.state,'next_state':after.state,
            'physics':before.physics,'context':before.context,'memory':before.memory,'action':executed,
            'control':torch.where(valid[:,None],residual.detach(),0.),'reward':reward,'reward_components':components,
            'auxiliary_target':after.auxiliary,'terminated':terminated,'episode_end':ended,'valid':valid,
            'episode_id':self.episode_ids.clone(),'episode_step':clock[:,0].long(),'continuation':continuous}
        if sensor is not None:
            transition["sensor"] = sensor.detach()
        if alignment_contact is not None:
            transition["alignment_contact"] = alignment_contact.detach()
        if self.replay.config.reference_schedule:
            transition.update(reference_id=before.reference_id,reference_origin=before.reference_origin)
        if 'height' in self.replay.spec:
            transition.update(height=before.height, next_height=after.height)
        if "wrench" in self.replay.spec:
            recorder = self.adapter.env.wrench_recorder
            transition["wrench"] = recorder.value
            if "wrench_by_source" in self.replay.spec:
                transition["wrench_by_source"] = recorder.by_source
                transition["contact_object_bits"] = recorder.object_bits
        if decision_fields is not None:
            transition.update(decision_fields, **self.adapter.v1_targets)
            transition["control"] = executed - transition["base_action"]
        self.replay.add(transition,schema_id=self.adapter.schema_id)
        self.episode_ids += (~continuous).long();self.last_continuation=continuous
        return output
