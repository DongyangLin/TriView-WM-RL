# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Compare FP32 eager and graphed gradients on changing inputs from a v19 replay."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_fit import to_device
from scripts.perceptive_sonic.audit_triview_replay import build, contexts, load_replay
from rsl_rl.triview_rssm.actor_graph import ActorGraph
from rsl_rl.world_model_teacher import CompactInputProvider, ValueCritic
from rsl_rl.world_model_teacher.compact_loss import compact_multistep_loss, update_compact_normalizers
from rsl_rl.world_model_teacher.compact_trainer import CompactStart, _actor_rollout
from rsl_rl.world_model_teacher.dynamics_graph import DynamicsGraph
from rsl_rl.world_model_teacher.execution import configure_execution
from rsl_rl.world_model_teacher.observation_noise import TeacherObservationNoise
from rsl_rl.world_model_teacher.state import unflatten_state
from rsl_rl.world_model_teacher.trainer import ImaginedUpdateConfig, frozen_parameters
from unitree_rl_lab.tasks.perceptive_sonic.world_model_training_contract import teacher_f_training_contract


def compare(evaluate, graph, seed):
    def run(fn):
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss, grads, *metrics = evaluate(fn)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return elapsed, loss.detach().clone(), torch.cat([x.flatten() for x in grads]), [v.clone() for v in metrics]
    eager, a, grad_a, summary_a = run(None)
    captured, b, grad_b, summary_b = run(graph)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(grad_a, grad_b)
    torch.testing.assert_close(summary_a, summary_b)
    if not grad_a.isfinite().all() or not grad_a.norm() > 0.:
        raise AssertionError('Invalid gradient reference')
    return dict(seed=seed, eager_s=eager, graph_s=captured, loss=float(a), loss_delta=float((a-b).abs()),
                relative_gradient_error=float((grad_a-grad_b).norm()/grad_a.norm()),
                max_abs_gradient_error=float((grad_a-grad_b).abs().max()))


def world_checks(args, model, task, replay):
    graph = DynamicsGraph(model, task)
    for i in range(4):
        batch = replay.sample_dynamics_batch(args.batch, args.window, 'cuda:0')

        def evaluate(fn):
            model.zero_grad(set_to_none=True)
            if fn is None:
                loss = compact_multistep_loss(model, task, batch)['loss']
                loss.backward()
            else:
                loss = fn.backward(batch)['loss']
            return loss, [p.grad for p in model.parameters()]
        yield compare(evaluate, graph, 44+i)
        # The next replay must see optimizer-like in-place writes.
        with torch.no_grad():
            model.residual_head.bias.add_(.0001)


def actor_checks(args, model, task, policy, saved, replay):
    graph = ActorGraph()
    noise = teacher_f_training_contract()['noise']
    noise = TeacherObservationNoise(noise["PolicyCfg"], noise["MotionRefG1Cfg"]["motion_anchor_ori_b_mf_nonflat"])
    config = ImaginedUpdateConfig(critic_epochs=1, critic_minibatches=1)
    torch.nn.init.normal_(policy.actor.film[-1].weight, std=.01)
    for i in range(2):
        w, history, _ = replay.sample_imagination(args.batch, args.horizon)
        refs = contexts(saved, task, w, args.horizon).cuda()
        prefix = tuple(history[k].cuda() for k in ('sensor', 'action', 'episode_step'))
        state = unflatten_state(w['state'][:, 0].cuda())
        xi, memory = w['physics'][:, 0].cuda(), w['memory'][:, 0].cuda()
        provider = CompactInputProvider(task.layout, task.physics, xi, noise=noise)
        z = task.terrain_height(state, task.bodies(state, xi))
        start = CompactStart(state, z, memory, prefix[0][..., :93], xi, None, w['initial_contact'].cuda(), prefix)
        if i == 0:
            features = task.critic_features(state, z, refs[0], memory, xi, provider)
            critic = ValueCritic(features.shape[-1]).cuda()

        def evaluate(fn):
            policy.zero_grad(set_to_none=True)
            delta = z.new_zeros((args.batch, 29), requires_grad=True)
            with frozen_parameters(model, critic):
                result = (fn or _actor_rollout)(model, task, policy, critic, provider, start,
                                                refs, config, None, .01, .03, delta)
                loss = result[0]+.01*result[1]+.03*result[2]+model.config.chunk_consistency*result[3]
                loss.backward()
            grads = [x.grad for x in policy.actor.parameters() if x.requires_grad] + [delta.grad]
            return loss, grads, result[7], result[9], result[11]
        yield compare(evaluate, graph, i)
        with torch.no_grad():
            policy.actor.output.bias.add_(.0001)
            model.sensor.transition.bias_hh.add_(.0001)
            next(critic.parameters()).add_(.0001)


def audit(args):
    configure_execution('none', False)
    torch.manual_seed(42)
    wp.init()
    saved = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location='cpu')
    task, model, policy = build(saved, args)
    # A small, real subset is sufficient for changing graph signatures/inputs.
    subset = argparse.Namespace(window=args.window, batch=32)
    replay = load_replay(saved, task, subset)
    model.config = replace(model.config, view_kl=args.view_kl, stumble_coef=args.stumble_coef)
    task = to_device(task, torch.device('cuda:0'))
    model, policy = model.cuda(), policy.cuda()
    update_compact_normalizers(model, task, replay.sample_dynamics_batch(args.batch, args.window, 'cuda:0'))
    checks = (world_checks(args, model, task, replay) if args.mode == 'wm'
              else actor_checks(args, model, task, policy, saved, replay))
    rows = []
    for row in checks:
        print(row, flush=True)
        rows.append(row)
    return dict(mode=args.mode, device=torch.cuda.get_device_name(), batch=args.batch, horizon=args.horizon,
                window=args.window, view_kl=args.view_kl, stumble_coef=args.stumble_coef,
                chunk_size=policy.actor.chunk_size, first_includes_capture=True, results=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--mode', choices=['wm', 'actor'], required=True)
    p.add_argument('--cache', type=Path, default=ROOT/'.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--horizon', type=int, default=32)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--view-kl', type=float, default=.1)
    p.add_argument('--stumble-coef', type=float, default=2.)
    p.add_argument('--report', type=Path, required=True)
    opt = p.parse_args()
    opt.report.write_text(json.dumps(audit(opt), allow_nan=False, indent=2)+'\n')
