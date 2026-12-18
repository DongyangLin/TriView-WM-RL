"""Held-out, sample-weighted diagnostics for the action-conditioned predictor."""
from __future__ import annotations

import torch
from rsl_rl.modules.perceptive_sonic_teacher.action_conditioned_prediction import physical_delta_targets
from rsl_rl.modules.perceptive_sonic_teacher.path_state_prediction import transition_validity


class PredictionMetrics:
    def __init__(self, foot_scale=.02, linear_velocity_scale=.1, angular_velocity_scale=.5):
        self.scales = (foot_scale, linear_velocity_scale, angular_velocity_scale)
        self.buckets = {}
        self.frames = self.valid_transitions = self.reset_or_discontinuous = 0
        self.protocol = {
            'version':'action_prediction_eval_v1', 'action_condition':'current raw composed 29-D command before env clipping/scaling',
            'next_state_horizon':'one control step', 'contact_threshold_N':15.,
            'path_target':'current reference-path geometry, not actual future foot placement',
            'height_scale_m':.1, 'physical_delta_scales':list(self.scales),
            'regression_support':'finite valid labels at both endpoints, with identical support for persistence',
            'transition_exclusion':'done/reset/motion change/non-consecutive reference frame',
            'shuffle_probe':'cyclically permute action inputs among active envs; compare on actual transitions, not a counterfactual rollout',
        }

    def _regression(self, bucket, name, prediction, target, baseline, mask, shuffled=None, shuffle_valid=None):
        mask = mask & torch.isfinite(target) & torch.isfinite(baseline)
        if not torch.isfinite(prediction[mask]).all():
            raise FloatingPointError(f'Non-finite predictor output: {name}')
        key=('regression',name)
        if key not in bucket:
            bucket[key]=prediction.new_zeros(8,dtype=torch.float64)
        error=torch.where(mask,prediction-target,0.).double()
        persist=torch.where(mask,baseline-target,0.).double()
        values=torch.stack((mask.sum(),error.abs().sum(),error.square().sum(),persist.square().sum(),
                            error.new_zeros(()),error.new_zeros(()),error.new_zeros(()),mask.numel()*error.new_ones(())))
        if shuffled is not None:
            selected=mask & shuffle_valid[:,None]
            if not torch.isfinite(shuffled[selected]).all():raise FloatingPointError('Non-finite shuffled prediction')
            values[4]=selected.sum()
            values[5]=torch.where(selected,shuffled-target,0.).double().square().sum()
            values[6]=torch.where(selected,prediction-target,0.).double().square().sum()
        bucket[key]+=values

    def _contact(self,bucket,predictions,current,following,mask):
        if not torch.isfinite(predictions[mask]).all():raise FloatingPointError('Non-finite contact logits')
        old=current>.5; truth=following>.5; guess=predictions>=0
        changed=mask & (old!=truth);td=changed & truth;lo=changed & ~truth;stable=mask & ~changed
        probability=predictions.sigmoid()
        vals=[mask.sum(),(mask&guess&truth).sum(),(mask&guess&~truth).sum(),(mask&~guess&truth).sum(),
              (mask&(guess==truth)).sum(),(mask&(old==truth)).sum(),changed.sum(),(changed&(guess==truth)).sum(),
              td.sum(),(td&(guess==truth)).sum(),lo.sum(),(lo&(guess==truth)).sum(),
              stable.sum(),(stable&(guess!=truth)).sum(),
              torch.where(mask,(probability-truth.float()).square(),0.).sum(),
              torch.where(mask,(old.float()-truth.float()).square(),0.).sum()]
        if ('contact','contact') not in bucket:bucket[('contact','contact')]=predictions.new_zeros(len(vals),dtype=torch.float64)
        bucket[('contact','contact')]+=torch.stack([v.double() for v in vals])

    @torch.no_grad()
    def observe(self,predictions,shuffled,current,following,dones,active,terrain_names,shuffle_valid):
        if current.shape[-1]!=571 or following.shape!=current.shape:
            raise ValueError('Prediction eval requires the exact 571-D ActionDynamics labels')
        valid=transition_validity(current,following,dones)&active
        self.frames+=int(active.sum())
        self.valid_transitions+=int(valid.sum())
        self.reset_or_discontinuous+=int((active&~valid).sum())
        physical=physical_delta_targets(current,following,valid)
        groups={'overall':active}
        for terrain in sorted(set(terrain_names)):
            groups['terrain/'+terrain]=active & active.new_tensor([n==terrain for n in terrain_names])
        old=current[:,16:276];new=following[:,16:276]
        masks=(current[:,276:536]>.5)&(following[:,276:536]>.5)&valid[:,None]
        path=current[:,:8];path_valid=current[:,8:16]>.5
        first=path.reshape(-1,2,4)[:,:,:1].expand(-1,-1,4).reshape(-1,8)
        first_valid=path_valid.reshape(-1,2,4)[:,:,:1].expand(-1,-1,4).reshape(-1,8)
        for group,selected in groups.items():
            bucket=self.buckets.setdefault(group,{})
            for horizon in range(4):
                ids=[horizon,horizon+4]
                pred=predictions['path_height'][:,ids]*.1
                target=path[:,ids]*.1
                baseline=first[:,ids]*.1
                mask=path_valid[:,ids]&first_valid[:,ids]&selected[:,None]
                self._regression(bucket,f'path_height_k{horizon}_m',pred,target,baseline,mask)
            for name,begin,end,scale,threshold in [('sole_height',0,2,.1,.005),('height_scan',4,260,1.,.005)]:
                pred=predictions[name]*scale;target=new[:,begin:end]*scale;baseline=old[:,begin:end]*scale
                mask=masks[:,begin:end]&selected[:,None]
                alternate=None if shuffled is None else shuffled[name]*scale
                self._regression(bucket,name+'_m',pred,target,baseline,mask,alternate,shuffle_valid)
                changed=mask&((target-baseline).abs()>threshold)
                self._regression(bucket,name+'_changed_m',pred,target,baseline,changed,alternate,shuffle_valid)
            self._contact(bucket,predictions['contact_logits'],old[:,2:4],new[:,2:4],masks[:,2:4]&selected[:,None])
            for name,parts in [('foot_displacement',[('xy_m',[0,1,3,4],.002),('z_m',[2,5],.002)]),
                               ('base_velocity_change',[('linear_m_s',[0,1,2],.02),('angular_rad_s',[3,4,5],.05)])]:
                target,mask=physical[name]
                scale=target.new_tensor([self.scales[0]]*6 if name=='foot_displacement' else [self.scales[1]]*3+[self.scales[2]]*3)
                pred=predictions[name]*scale
                alt=None if shuffled is None else shuffled[name]*scale
                for suffix,ids,threshold in parts:
                    paired=mask[:,ids]&selected[:,None]
                    self._regression(bucket,name+'_'+suffix,pred[:,ids],target[:,ids],torch.zeros_like(target[:,ids]),paired,
                                     None if alt is None else alt[:,ids],shuffle_valid)
                    self._regression(bucket,name+'_changed_'+suffix,pred[:,ids],target[:,ids],torch.zeros_like(target[:,ids]),
                                     paired&(target[:,ids].abs()>threshold),None if alt is None else alt[:,ids],shuffle_valid)

    def summary(self):
        result={'protocol':self.protocol,'active_frames':self.frames,'valid_one_step_transitions':self.valid_transitions,
                'excluded_reset_or_discontinuous':self.reset_or_discontinuous,'groups':{}}
        def ratio(a,b):return a/b if b else None
        for group,bucket in self.buckets.items():
            output={}
            for (kind,name),value in bucket.items():
                v=value.cpu().tolist()
                if kind=='regression':
                    n,mae,se,pe,ns,ss,paired_se,possible=v
                    output[name]={'n':int(n),'mae':ratio(mae,n),'rmse':ratio(se,n)**.5 if n else None,
                                  'persistence_rmse':ratio(pe,n)**.5 if n else None,
                                  'mse_skill_vs_persistence':1-se/pe if pe else None,
                                  'shuffle_n':int(ns),'shuffled_action_rmse':ratio(ss,ns)**.5 if ns else None,
                                  'mse_gain_vs_shuffled_action':ratio(ss-paired_se,ns)}
                else:
                    n,tp,fp,fn,correct,pc,nt,tc,ntd,tdc,nlo,loc,nstable,sflip,brier,pbrier=v
                    output['next_contact']={'n':int(n),'accuracy':ratio(correct,n),'persistence_accuracy':ratio(pc,n),
                       'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),
                       'transition_n':int(nt),'transition_accuracy':ratio(tc,nt),'touchdown_n':int(ntd),
                       'touchdown_accuracy':ratio(tdc,ntd),'liftoff_n':int(nlo),'liftoff_accuracy':ratio(loc,nlo),
                       'stable_n':int(nstable),'stable_false_flip_rate':ratio(sflip,nstable),
                       'brier':ratio(brier,n),'persistence_brier':ratio(pbrier,n)}
            result['groups'][group]=output
        return result
