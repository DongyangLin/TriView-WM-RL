# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Compare FP32 eager and graphed gradients on changing inputs from replay."""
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
from scripts.diagnostics.audit_fit import to_device
from scripts.diagnostics.audit_replay import build, contexts, load_replay
from triview.rssm.actor_graph import ActorGraph
from triview.training import CompactInputProvider, ValueCritic
from triview.training.compact_loss import compact_multistep_loss, update_compact_normalizers
from triview.training.compact_trainer import CompactStart, actor_batch
from triview.training.dynamics_graph import DynamicsGraph
from triview.training.execution import configure_execution
from triview.training.observation_noise import ObservationNoise
from triview.training.state import unflatten_state
from triview.training.trainer import ImaginedUpdateConfig, frozen_parameters
from triview.sim.task.config import training_contract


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
                loss = fn.backward(batch, reuse_metrics=getattr(model.config, "action_value", False))['loss']
            return loss, [p.grad for p in graph.parameters]
        yield compare(evaluate, graph, 44+i)
        # The next replay must see optimizer-like in-place writes.
        with torch.no_grad():
            if getattr(model, "v1", False):
                model.sensor.proprio_head[-1].bias.add_(.0001)
            else:
                model.residual_head.bias.add_(.0001)


def response_checks(model, task, saved):
    """Compare every paired gradient row with changing real Newton inputs, including an empty rank."""
    from triview.training.dynamics_graph import LocalGraph, capture_view
    from triview.training.response import PairReplay, local_response

    view, graph = capture_view(model), LocalGraph()
    replay = PairReplay("cuda:0", 42)
    replay.load_state_dict(saved["runner_state"]["response"]["replay"])
    scales = model.feet.new_tensor(saved["metadata"]["response"]["scales"], dtype=torch.float32)
    report = []
    for i in range(3):
        pairs = replay.sample()
        if i == 1:
            pairs["valid"].zero_()
        expected = local_response(model, task, pairs, scales)
        keys = sorted(pairs)

        def evaluate(scale, *values):
            return local_response(view, task, dict(zip(keys, values)), scale)

        actual = graph(evaluate, scales, *(pairs[k] for k in keys))
        torch.testing.assert_close(actual, expected)
        rows = {}
        for name, (stats, _, grads), (_, _, reference) in zip(
            ("velocity", "sensor", "impulse"), actual, expected, strict=True
        ):
            rows[name] = dict(valid=int(stats[1]), max_error=max(
                float((x - y).abs().max()) for x, y in zip(grads, reference, strict=True)))
        report.append(rows)
    return report


def actor_checks(args, model, task, policy, saved, replay):
    graph = ActorGraph()
    noise = (saved['metadata'].get('training_contract') or training_contract())['noise']
    noise = ObservationNoise(noise["PolicyCfg"], noise["MotionRefG1Cfg"]["motion_anchor_ori_b_mf_nonflat"])
    config = ImaginedUpdateConfig(
        critic_epochs=1, critic_minibatches=1,
        real_residual_coef=(0. if "control_cost_coef" in saved["metadata"]
                            else saved["metadata"]["config"].get("real_residual_coef", 0.)),
        control_cost_coef=saved["metadata"].get("control_cost_coef", 0.),
    )
    v1 = getattr(model, "v1", False)
    if saved["metadata"]["runner_version"] in (12, 13, 14, 15, 16):
        from triview.training.segmented import ActionClip
        clip = ActionClip(args.horizon,args.batch,"cuda:0",fixed=True)
        clip.load_state_dict(saved["runner_state"]["action_clip"])
        config = replace(config,action_clip=clip)
    if not v1:
        torch.nn.init.normal_(policy.actor.film[-1].weight, std=.01)
    for i in range(2):
        w, history, _ = replay.sample_imagination(args.batch, args.horizon)
        length = args.horizon + (model.config.forecast_steps - 1 if v1 else 0)
        refs = contexts(saved, task, w, length).cuda()
        prefix = replay.imagination_prefix(history, "cuda")
        state = unflatten_state(w['state'][:, 0].cuda())
        xi, memory = w['physics'][:, 0].cuda(), w['memory'][:, 0].cuda()
        provider = CompactInputProvider(task.layout, task.physics, xi, noise=noise)
        z = task.terrain_height(state, task.bodies(state, xi))
        start = CompactStart(state, z, memory, history["sensor"][..., :93].cuda(), xi, None,
                             None if v1 else w["initial_contact"].cuda(), prefix,
                             w["residual_velocity"][:, 0].cuda() if v1 else None)
        if i == 0:
            features = task.critic_features(state, z, refs[0], memory, xi, provider)
            v_max = saved["metadata"].get("critic_contract", {}).get("v_max")
            critic = ValueCritic(features.shape[-1], v_max=v_max).cuda()
            if v1:
                critic.load_state_dict(saved["modules"].get("target_critic",saved["modules"]["critic"]))

        if getattr(policy, "full_history", False):
            start.history.requires_grad_()

        def evaluate(fn):
            start.history.grad = None
            policy.zero_grad(set_to_none=True)
            delta = z.new_zeros((args.batch, 29), requires_grad=True)
            with frozen_parameters(model, critic):
                result = actor_batch(fn, model, task, policy, critic, provider, start,
                                     refs, config, None, .01, .03, delta)
                loss = result[0]+.01*result[1]+.03*result[2]+model.config.chunk_consistency*result[3]
                if config.action_clip is not None:
                    from triview.training.segmented import actor_sum
                    loss,_ = actor_sum(result[0],.01*result[1],.03*result[2],result[11],result[5],result[4],0)
                loss.backward()
            grads = [x.grad for name, x in policy.actor.named_parameters()
                     if x.requires_grad and not name.startswith("nominal.")] + [delta.grad]
            if config.action_clip is not None:
                grads.append(config.action_clip.norms.clone())
            if start.history.requires_grad:
                grads.append(start.history.grad)
            return loss, grads, result[7], result[9], result[11]
        # Cover both the recompute path and the retained first forward, using
        # the same headroom check as training on the second input.
        if saved["metadata"]["runner_version"] in (13, 14, 15, 16) and args.batch == 1024 and args.horizon == 32:
            graph.prepare_second(z.device, full_history=policy.full_history)
        row = compare(evaluate, graph, i)
        yield dict(row, actor_second_graph=graph.second is not None)
        with torch.no_grad():
            policy.actor.output.bias.add_(.0001)
            model.sensor.transition.bias_hh.add_(.0001)
            next(critic.parameters()).add_(.0001)


def audit(args):
    configure_execution('none', False)
    torch.manual_seed(42)
    wp.init()
    saved = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location='cpu')
    if saved["metadata"].get("lineage") == "triview_v1":
        import numpy as np
        import random
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
    task, model, policy = build(saved, args)
    # A small, real subset is sufficient for changing graph signatures/inputs.
    subset = argparse.Namespace(window=args.window, batch=32)
    replay = load_replay(saved, task, subset)
    if not getattr(model, "v1", False):
        model.config = replace(model.config, view_kl=args.view_kl, stumble_coef=args.stumble_coef)
    task = to_device(task, torch.device('cuda:0'))
    if getattr(model.config,"student_depth",False):
        from triview.sim.terrain.student_depth import StudentDepth
        asset=json.loads((args.cache/"current_g1_usd/asset_manifest.json").read_text())
        task.grounded_terrain.student=StudentDepth(task.grounded_terrain.mesh,
                                                  task.analytic.kinematics.body_names,asset["urdf"])
    model, policy = model.cuda(), policy.cuda()
    if not getattr(model, 'v1', False):
        update_compact_normalizers(model, task, replay.sample_dynamics_batch(args.batch, args.window, 'cuda:0'))
    checks = (world_checks(args, model, task, replay) if args.mode == 'wm'
              else actor_checks(args, model, task, policy, saved, replay))
    rows = []
    for row in checks:
        print(row, flush=True)
        rows.append(row)
    extra = {}
    if args.mode == "wm" and saved["metadata"]["runner_version"] in (14, 15, 16) and "response" in saved["runner_state"]:
        extra["response"] = response_checks(model, task, saved)
    return dict(**extra, mode=args.mode, device=torch.cuda.get_device_name(), batch=args.batch, horizon=args.horizon,
                window=args.window, view_kl=model.config.view_kl, stumble_coef=getattr(model.config, "stumble_coef", None),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                chunk_size=policy.actor.chunk_size, first_includes_capture=True, results=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--mode', choices=['wm', 'actor'], required=True)
    p.add_argument('--cache', type=Path, default=ROOT/'.cache/scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path)
    p.add_argument('--small-terrain', action="store_true")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--horizon', type=int, default=32)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--view-kl', type=float, default=.1)
    p.add_argument('--stumble-coef', type=float, default=2.)
    p.add_argument('--report', type=Path, required=True)
    opt = p.parse_args()
    opt.report.write_text(json.dumps(audit(opt), allow_nan=False, indent=2)+'\n')
