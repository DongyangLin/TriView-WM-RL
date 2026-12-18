# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Collect new real transitions with a frozen policy; never fit these labels.

Physical resets/noise/DR follow Teacher F WMRL; policy observation/exploration
noise is disabled for repeatable checkpoint evaluation. Terrain seed is held
fixed independently of the validation sampling seed.
"""
import argparse,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rsl_rl'))
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=512);p.add_argument('--max-motions',type=int,default=128)
p.add_argument('--steps',type=int,default=256);p.add_argument('--seed',type=int,default=31415)
p.add_argument('--terrain-seed',type=int,default=42);p.add_argument('--headless',action='store_true')
p.add_argument('--terrain-level',type=int,default=0)
p.add_argument('--motion-root',type=Path,default=Path('/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train'))
p.add_argument('--sonic-root',type=Path,default=Path.home()/'humanoid/GRAIL/imports/SONIC')
add_launcher_args(p);args=p.parse_args();sys.path.insert(0,str(args.sonic_root))
import numpy as np
import torch
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_motion import TeacherMotionBank
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import original_sonic_robot_cfg,make_native_scene_cfg,make_native_sim_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import fingerprint_terrain_mesh
from unitree_rl_lab.tasks.perceptive_sonic.world_model_compact_bridge import CompactTeacherAdapter
from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
from rsl_rl.world_model_teacher.compact_collector import CompactCollector
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.compact_model import height_features
from rsl_rl.world_model_teacher.state import unflatten_state
from profile_world_model_updates import restore


def main():
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(8)
    args.full_terrain=True
    bank=TeacherMotionBank(args.motion_root,args.sonic_root,num_envs=args.num_envs,device=args.device or 'cuda:0',max_motions=args.max_motions)
    robot_cfg,source=original_sonic_robot_cfg(args.sonic_root,ROOT/'.cache/world_model_native_scene')
    scene_cfg=make_native_scene_cfg(robot_cfg,num_envs=args.num_envs,full_terrain=True)
    sim_cfg=make_native_sim_cfg(args.device or 'cuda:0',args)
    with launch_simulation(sim_cfg,args):
        sim=SimulationContext(sim_cfg)
        py,npstate=random.getstate(),np.random.get_state()
        try:
            random.seed(args.terrain_seed);np.random.seed(args.terrain_seed)
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(args.terrain_seed);scene=instantiate(scene_cfg);sim.reset();scene.update(.005)
        finally:random.setstate(py);np.random.set_state(npstate)
        env=NativeTeacherFEnv(scene,sim,robot_cfg,None,quaternion_ops=qops,motion_bank=bank,training_features=True)
        terrain=env.native_scene.terrain
        if not 0<=args.terrain_level<terrain.max_terrain_level:raise ValueError('Invalid fixed terrain level')
        if args.terrain_level:
            terrain.terrain_levels.fill_(args.terrain_level)
            terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels,terrain.terrain_types])
            env.reset(torch.arange(env.num_envs,device=env.device))
        reset=env.reset
        def fixed_level_reset(ids,*,curriculum=False):return reset(ids,curriculum=False)
        env.reset=fixed_level_reset
        adapter=CompactTeacherAdapter(env,height_query=env.geometry_query,scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query),urdf=source['urdf'])
        saved,task,model,policy,critic,_training_replay=restore(args.checkpoint,env.device)
        del _training_replay
        if adapter.schema_id!=saved['metadata']['schema_id']:
            raise ValueError('Validation physical/reward/terrain schema differs from training; do not call this paired calibration')
        model.eval();policy.eval();task.eval()
        layout=adapter.layout
        replay=CompactReplay(CompactReplayConfig(args.steps,env.num_envs,(16,16),layout.context_dim,layout.memory_dim,
            layout.reward_names,2*1024**3,device='cpu',physics_dim=33),schema_id=adapter.schema_id)
        collector=CompactCollector(adapter,env.step,replay);adapter.install()
        numeric={};original_compute=env.reward_manager.compute
        def capture_numeric(dt):
            reward=original_compute(dt);numeric['mask']=env._wm_numerical_invalid.clone();return reward
        env.reward_manager.compute=capture_numeric
        returns=torch.zeros(env.num_envs,device=env.device);lengths=torch.zeros_like(returns)
        bad=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        ep_returns=[];ep_lengths=[];excluded=0;reward_sums=[];residual_sums=[];term_counts={k:0 for k in env.termination_manager.terms}
        frozen_before={k:v.clone() for k,v in model.state_dict().items() if torch.is_tensor(v)}
        try:
            with torch.no_grad():
                initial=adapter.read();provider=CompactInputProvider(layout,adapter.physics,initial.physics)
                frame=provider.proprio(unflatten_state(initial.state),layout.memory(initial.memory)['previous_action'])
                history=frame[:,None].expand(-1,10,-1).clone()
                for step in range(args.steps):
                    before=adapter.read();provider.physics=before.physics;state=unflatten_state(before.state)
                    decision=policy(history,provider.motion_reference(state,before.context),height_features(before.height),
                        actor_proprio=provider.actor_proprio(state,before.memory))
                    out=collector.collect(decision.action,decision.residual)
                    returns+=out[1];lengths+=1;bad|=numeric['mask']
                    ended=out[2]|out[3];valid_ended=ended&~bad
                    ep_returns.extend(returns[valid_ended].cpu().tolist());ep_lengths.extend(lengths[valid_ended].cpu().tolist())
                    excluded+=int((ended&bad).sum())
                    for name,values in env.termination_manager.last_terms.items():term_counts[name]+=int((values&valid_ended).sum())
                    returns[ended]=0.;lengths[ended]=0.;bad[ended]=False
                    reward_sums.append(float(out[1].mean()));residual_sums.append(float(decision.residual.abs().mean()))
                    following=adapter.read()
                    frame=provider.proprio(unflatten_state(following.state),layout.memory(following.memory)['previous_action'],physics=following.physics)
                    history=torch.where((~ended)[:,None,None],provider.append_history(history,frame),frame[:,None].expand(-1,10,-1))
                    if (step+1)%8==0:print(f'[heldout] {step+1}/{args.steps} completed_episodes={len(ep_returns)}',flush=True)
        finally:adapter.uninstall()
        for key,value in model.state_dict().items():
            if torch.is_tensor(value):torch.testing.assert_close(value,frozen_before[key],atol=0,rtol=0)
        report={'actor_checkpoint':str(args.checkpoint),'model_iteration':saved['iteration'],'seed':args.seed,'terrain_seed':args.terrain_seed,
            'scope':__doc__,'steps':args.steps,'num_envs':env.num_envs,'motion_keys':list(bank.keys),'schema_id':adapter.schema_id,
            'new_labels_never_used_for_fit':True,'model_and_normalizers_unchanged':True,'completed_episodes':len(ep_returns),
            'episode_return_mean':sum(ep_returns)/len(ep_returns) if ep_returns else None,
            'episode_length_mean':sum(ep_lengths)/len(ep_lengths) if ep_lengths else None,
            'numerical_episodes_excluded':excluded,'numerical_resets':env.numerical_resets,'termination_counts':term_counts,
            'real_step_reward_mean':sum(reward_sums)/len(reward_sums),'residual_abs_mean':sum(residual_sums)/len(residual_sums),
            'domain_randomization':env.dr.report()}
        report.update(curriculum_enabled=False,fixed_terrain_level=args.terrain_level,ongoing_episodes_at_end=int((lengths>0).sum()),
            note='Completed episode means are censored by finite collection length; compare dense real-step reward and termination counts as well.')
        from unitree_rl_lab.tasks.perceptive_sonic.world_model_reward_ranges import learned_reward_ranges
        report['reward_component_ranges']=learned_reward_ranges(env)
        terrain_names=tuple(env.native_scene.terrain.cfg.terrain_generator.sub_terrains)
        disabled=env.reward_manager.get_term_cfg('unsupported_touchdown').params.get('disable_terrain_type_names',())
        report['touchdown_disabled_terrain_indices']=[i for i,name in enumerate(terrain_names) if name in disabled]
        args.output.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'metadata':report,'replay':replay.state_dict()},args.output)
        args.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print('saved heldout',args.output,flush=True)


if __name__=='__main__':main()
