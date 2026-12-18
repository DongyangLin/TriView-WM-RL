# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Bounded real Teacher F oracle for compact physics/task separation."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rsl_rl'))
from isaaclab.app import add_launcher_args,launch_simulation
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--num-envs',type=int,default=4);parser.add_argument('--steps',type=int,default=32)
parser.add_argument('--headless',action='store_true')
parser.add_argument('--output',type=Path,default=ROOT/'logs/runtime_checks/world_model_raw_hm_oracle.json')
parser.add_argument('--sonic-root',type=Path,default=Path.home()/'humanoid/GRAIL/imports/SONIC')
add_launcher_args(parser);args=parser.parse_args();sys.path.insert(0,str(args.sonic_root))
import torch
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import original_sonic_robot_cfg,make_native_scene_cfg,make_native_sim_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import fingerprint_terrain_mesh
from unitree_rl_lab.tasks.perceptive_sonic.world_model_compact_bridge import CompactTeacherAdapter
from rsl_rl.world_model_teacher.compact_replay import CompactReplay,CompactReplayConfig
from rsl_rl.world_model_teacher.compact_collector import CompactCollector
from rsl_rl.world_model_teacher.compact_model import CompactPrediction,CompactEventPrediction,CompactWorldModel,CompactModelConfig,height_features
from rsl_rl.world_model_teacher.state import unflatten_state

torch.manual_seed(42);torch.set_num_threads(1);args.full_terrain=False
robot_cfg,source=original_sonic_robot_cfg(args.sonic_root,ROOT/'.cache/world_model_native_scene')
scene_cfg=make_native_scene_cfg(robot_cfg,num_envs=args.num_envs,full_terrain=False)
sim_cfg=make_native_sim_cfg(args.device or 'cuda:0',args)
with launch_simulation(sim_cfg,args):
    sim=SimulationContext(sim_cfg);scene=instantiate(scene_cfg);sim.reset();scene.update(.005)
    env=NativeTeacherFEnv(scene,sim,robot_cfg,ROOT/'.cache/world_model_native_scene/teacher_rsi.npz',quaternion_ops=qops,training_features=True)
    adapter=CompactTeacherAdapter(env,height_query=env.geometry_query,scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query),urdf=source['urdf'])
    layout,task=adapter.layout,adapter.task
    replay=CompactReplay(CompactReplayConfig(args.steps,args.num_envs,(16,16),layout.context_dim,layout.memory_dim,
        layout.reward_names,512*1024**2,device=env.device,physics_dim=adapter.physics.dimension),schema_id=adapter.schema_id)
    collector=CompactCollector(adapter,env.step,replay);adapter.install()
    names=layout.reward_names;indices=[names.index(n) for n in task.learned_names]
    analytic_indices=[names.index(n) for n in task.analytic_names]
    max_analytic=max_total=max_memory=0.;checked=0
    try:
        with torch.no_grad():
            for step in range(args.steps):
                before=adapter.read();action=env.hold_action.clone();residual=torch.zeros_like(action)
                generated=adapter.reference_cache.contexts(layout,before.reference_id,before.reference_origin,before.context,0,adapter.foot_ref_ids)[0]
                torch.testing.assert_close(generated,before.context,atol=3e-5,rtol=1e-5)
                collector.collect(action,residual)
                after,reward,terminated,timeout,components=adapter.capture
                following=adapter.read();valid=before.valid&after.valid
                event=CompactEventPrediction(after.auxiliary[:,:2],torch.zeros_like(after.auxiliary[:,:2]),after.auxiliary[:,2:])
                class Oracle:
                    def events(self,prediction,previous_timers):return event
                    def interaction_rewards(self,prediction,condition):return components[:,indices]
                prediction=CompactPrediction(unflatten_state(after.state),height_features(after.height),torch.zeros(args.num_envs,1,device=env.device))
                mixed=task.step(Oracle(),prediction,before.context,before.memory,before.physics,action,residual,smooth=False)
                if valid.any():
                    max_analytic=max(max_analytic,float((mixed.analytic_components-components[:,analytic_indices])[valid].abs().max()))
                    max_total=max(max_total,float((mixed.total-reward)[valid].abs().max()))
                    assert torch.equal(mixed.failure[valid].bool(),terminated[valid])
                    checked+=int(valid.sum())
                continuous=valid&collector.last_continuation&following.valid
                if continuous.any():
                    max_memory=max(max_memory,float((mixed.next_memory-following.memory)[continuous].abs().max()))
                print(f'[compact oracle] {step+1}/{args.steps} analytic={max_analytic:.3g} memory={max_memory:.3g}',flush=True)
    finally:adapter.uninstall()
    assert max_analytic<1e-4 and max_total<1e-4 and max_memory<1e-4,(max_analytic,max_total,max_memory)
    model=CompactWorldModel(CompactModelConfig(adapter.physics.dimension))
    report={'profile':'Paper_baseline1EnvCfg','schema':layout.version,'core_input':model.input_dim,'core_output':model.output_dim,
        'auxiliary_event_outputs':10,'auxiliary_reward_outputs':len(task.learned_names),'context_outside_model':layout.context_dim,'memory_outside_model':layout.memory_dim,
        'analytic_terms':task.analytic_names,'learned_terms':task.learned_names,'actual_physics_reconstruction_checked':True,
        'analytic_max_error':max_analytic,'hybrid_GT_composition_max_error':max_total,'exact_task_state_transition_max_error':max_memory,
        'checked_real_transitions':checked,'replay_bytes_per_transition':replay.allocated_bytes/(args.steps*args.num_envs),
        'raw_hm_in_dynamics_input':True,'full_snapshot_in_dynamics_input':False,'oracle_passed':True,
        'reference_context_parity':True,'physics_dim':adapter.physics.dimension,'domain_randomization':env.dr.report(),
        'solver_readback':env.dr.audit_solver()}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
