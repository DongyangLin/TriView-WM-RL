# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Bounded Teacher F collection timing with the original RSI fixture.

No training, motion reload or long run. Fixture motion diversity differs from
v9/4096; timings isolate the same 8192-env scene/sensor/reward/collector code.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'rsl_rl'))
from isaaclab.app import add_launcher_args,launch_simulation
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--num-envs',type=int,default=8192)
parser.add_argument('--steps',type=int,default=4)
parser.add_argument('--warmup',type=int,default=4)
parser.add_argument('--headless',action='store_true')
parser.add_argument('--detailed-rewards',action='store_true')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--sonic-root',type=Path,default=Path.home()/'humanoid/GRAIL/imports/SONIC')
add_launcher_args(parser)
args=parser.parse_args()
sys.path.insert(0,str(args.sonic_root))
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from gear_sonic.trl.utils import torch_transform as qops
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import make_native_sim_cfg,make_native_scene_cfg,original_sonic_robot_cfg
from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_env import NativeTeacherFEnv
from unitree_rl_lab.tasks.perceptive_sonic.world_model_bridge import PaperBaselineSnapshotAdapter,fingerprint_terrain_mesh
from unitree_rl_lab.tasks.perceptive_sonic.world_model_training_contract import teacher_f_training_contract
from rsl_rl.world_model_teacher import (ReplayConfig,WorldModelReplay,WorldModelCollector,GeometryAutoencoder,GeometryConfig,
    FrozenSonicBase,ResidualActor,ResidualActorConfig,WorldModelTeacherPolicy,TeacherFInputProvider,unflatten_state)
from rsl_rl.world_model_teacher.observation_noise import TeacherObservationNoise
from rsl_rl.world_model_teacher.reward_contract import CONTEXT_FIELDS,MEMORY_FIELDS

random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(1)
args.full_terrain=True
robot_cfg,_=original_sonic_robot_cfg(args.sonic_root,ROOT/'.cache/world_model_native_scene')
cfg=make_native_scene_cfg(robot_cfg,num_envs=args.num_envs,full_terrain=True)
sim_cfg=make_native_sim_cfg(args.device or 'cuda:0',args)
times=defaultdict(float);calls=defaultdict(int);enabled=False
@contextmanager
def measure(name):
    if not enabled:
        yield;return
    torch.cuda.synchronize();start=time.perf_counter()
    try:yield
    finally:
        torch.cuda.synchronize();times[name]+=time.perf_counter()-start;calls[name]+=1

def wrap(obj,method,label):
    original=getattr(obj,method)
    def timed(*a,**kw):
        with measure(label):return original(*a,**kw)
    setattr(obj,method,timed)

with launch_simulation(sim_cfg,args):
    sim=SimulationContext(sim_cfg);scene=instantiate(cfg);sim.reset();scene.update(.005)
    env=NativeTeacherFEnv(scene,sim,robot_cfg,ROOT/'.cache/world_model_native_scene/teacher_rsi.npz',quaternion_ops=qops,training_features=True)
    adapter=PaperBaselineSnapshotAdapter(env,physics_context=env.physics_context,height_query=env.geometry_query,
        scene_fingerprint=fingerprint_terrain_mesh(env.geometry_query))
    first=adapter.read();layout=adapter.layout
    replay=WorldModelReplay(ReplayConfig(args.steps+args.warmup,args.num_envs,(16,16),layout.dimension(CONTEXT_FIELDS),
        layout.dimension(MEMORY_FIELDS),tuple(env.reward_manager.active_terms),12*1024**3,device='cpu'),schema_id=adapter.schema_id)
    ae=GeometryAutoencoder(GeometryConfig(height_shape=(16,16))).to(env.device)
    policy=WorldModelTeacherPolicy(FrozenSonicBase(ROOT/'.cache/world_model_training/sonic_release_g1.pt'),ResidualActor(ResidualActorConfig())).to(env.device)
    noise=teacher_f_training_contract()['noise']
    provider=TeacherFInputProvider(layout,env.default_position,noise=TeacherObservationNoise(noise['PolicyCfg'],(-.05,.05)))
    context,_=layout.pack(first.fields)
    history=provider.proprio(unflatten_state(first.state),first.fields['previous_action'],context)[:,None].expand(-1,10,-1).clone()
    for obj,method,label in ((sim,'step','physics_step'),(sim,'forward','sim_forward'),(scene,'update','scene_update'),
        (scene,'write_data_to_sim','scene_write'),(env.termination_manager,'compute','termination'),
        (env.reward_manager,'compute','original_rewards'),(env,'reset','reset_including_children'),
        (env.reference,'advance_reference','reference_advance'),(env.reference,'sync_traj_robot_history','reference_history'),
        (adapter,'read','snapshot_including_sensors'),(replay,'add','replay_add_including_D2H')):
        wrap(obj,method,label)
    if args.detailed_rewards:
        for name,term in env.reward_manager.terms.items():
            original=term.func
            def timed_term(*a,_fn=original,_label='reward_term/'+name,**kw):
                with measure(_label):return _fn(*a,**kw)
            term.func=timed_term
        wrap(env._spawn_query,'sample_heights','reward_mesh_queries')
        wrap(env.geometry_query,'sample_heights','snapshot_path_mesh_queries')
        for name,sensor in scene.sensors.items():
            if hasattr(sensor,'_update_buffers_impl'):
                wrap(sensor,'_update_buffers_impl','sensor_update/'+name)
    adapter.install();wrap(env,'step','env_step_including_children')
    collector=WorldModelCollector(adapter,env.step,replay)
    try:
        with torch.no_grad():
            for step in range(args.warmup+args.steps):
                enabled=step>=args.warmup
                with measure('whole_control_step'):
                    snapshot=adapter.read()
                    with measure('pack_and_proprio'):
                        context,memory=layout.pack(snapshot.fields);state=unflatten_state(snapshot.state)
                        proprio=provider.actor_proprio(state,memory,context)
                    with measure('height_encoder'):geometry=ae.encode(snapshot.height)
                    with measure('frozen_sonic'):base=policy.base(history,provider.motion_reference(state,context))
                    with measure('actor_norm_and_forward'):
                        policy.actor.norm.update(policy.actor.inputs(proprio,base,geometry)[snapshot.valid])
                        residual=policy.actor(proprio,base,geometry)+.1*torch.randn_like(base)
                    with measure('collector_including_children'):result=collector.collect(base+residual,residual)
                    following=adapter.read()
                    with measure('history_update'):
                        next_context,_=layout.pack(following.fields)
                        frame=provider.proprio(unflatten_state(following.state),following.fields['previous_action'],next_context)
                        appended=provider.append_history(history,frame)
                        history=torch.where(collector.last_continuation[:,None,None],appended,frame[:,None].expand(-1,10,-1))
                print(f'[bounded profile] {step+1}/{args.warmup+args.steps}',flush=True)
    finally:adapter.uninstall()
    report={'scope':__doc__,'num_envs':args.num_envs,'measured_control_steps':args.steps,'device':env.device,'warmup_steps':args.warmup,'detailed_rewards':args.detailed_rewards,
        'timings':{key:{'seconds_per_control_step':value/args.steps,'calls_per_control_step':calls[key]/args.steps} for key,value in times.items()},
        'note':'Nested timings overlap; do not sum all rows. Single rank, original fixture, no NCCL.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
