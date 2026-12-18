# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Intervene on a real checkpoint's proposal only, leaving the corrective readout intact."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'rsl_rl')]
from scripts.perceptive_sonic.export_triview import load_controller
from rsl_rl.world_model_teacher.compact_contract import CompactLayout
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.reference_context import ReferenceFrames
from rsl_rl.world_model_teacher.state import unflatten_state


def observations(saved, sensor, size):
    """Use only the 10-frame filtered prefix, executed actions and motion schedule."""
    data = saved['replay']['data']
    t = len(data['valid'])
    ok = data['valid'].unfold(0, 10, 1).all(-1)
    linked = (data['continuation'][:-1] & (data['episode_id'][1:] == data['episode_id'][:-1])
              & (data['episode_step'][1:] == data['episode_step'][:-1]+1))
    ok &= linked.unfold(0, 9, 1).all(-1)
    pairs = torch.nonzero(ok)
    if len(pairs) < size:
        raise ValueError(f'Need {size} continuous ten-frame prefixes, got {len(pairs)} from {t} rows')
    start, col = pairs[torch.randperm(len(pairs))[:size]].unbind(1)
    rows = start[:, None] + torch.arange(10)
    prefix = [data[k][rows, col[:, None]] for k in ('sensor', 'action', 'episode_step')]
    memory = sensor.burn_in(*prefix)
    history = prefix[0][..., :93]
    belief = sensor.observe(memory, history[:, -1], prefix[0][:, -1, 93:])
    layout = CompactLayout(**saved['metadata']['layout'])
    storage = saved['metadata']['replay_storage']
    i = (rows[:, -1], col)
    state = unflatten_state(data['state'][i])
    ids = data['reference_id'][i]
    context = torch.empty(size, layout.context_dim)
    for generation in ids[:, 0].unique().tolist():
        frames = ReferenceFrames(**saved['runner_state']['reference_cache'][generation])
        use = ids[:, 0] == generation
        context[use] = frames.contexts(layout, ids[use, 1], ids[use, 2], data['reference_origin'][i][use],
                                       data['context'][i][use], 0, storage['reference_frame_skips'],
                                       storage['foot_ids'])[0]
    task = saved['modules']['task']
    codec = SimpleNamespace(default_position=task['physics.default_position'],
                            default_velocity=task['physics.default_velocity'])
    provider = CompactInputProvider(layout, codec, data['physics'][i])
    reference = provider.motion_reference(state, context, add_noise=False)
    return history, reference, sensor, belief


def audit(saved, sonic_base, batch):
    torch.manual_seed(42)
    controller = load_controller(saved, sonic_base)
    policy = controller.policy
    steps = policy.actor.chunk_size
    if not policy.feedback or steps != 5:
        raise ValueError('Expected a joint-stage controller with a five-frame residual chunk')
    inputs = observations(saved, controller.sensor, batch)
    clean = policy(*inputs)
    torch.testing.assert_close(clean.action, clean.base_action + clean.residual_chunk[:, 0])

    def intervene(transform):
        proposals = []
        def hook(module, args, output):
            if proposals:
                return output  # second call is the corrected readout
            proposal = transform(output.reshape(batch, steps, 29)).detach().requires_grad_()
            proposals.append(proposal)
            return proposal.flatten(1)
        handle = policy.actor.output.register_forward_hook(hook)
        try:
            return policy(*inputs), proposals
        finally:
            handle.remove()

    decision, (proposal,) = intervene(lambda x: x)
    torch.testing.assert_close(clean.action, decision.action)
    direction = torch.randn_like(decision.action)
    grad, = torch.autograd.grad((decision.action*direction).sum(), proposal)
    sensitivity = grad.square().mean((0, 2)).sqrt()
    if not (sensitivity.isfinite() & (sensitivity > 0.)).all():
        raise AssertionError(f'Missing or invalid proposal gradient: {sensitivity}')
    changes = {}
    for name, intervention in (
        ('hold_frame1', lambda x: x[:, :1].expand_as(x)),
        ('reverse_tail', lambda x: torch.cat((x[:, :1], x[:, 1:].flip(1)), 1)),
        ('replace_frame5_with_frame1', lambda x: torch.cat((x[:, :-1], x[:, :1]), 1)),
    ):
        modified, (alternative,) = intervene(intervention)
        torch.testing.assert_close(proposal[:, 0], alternative[:, 0], atol=0., rtol=0.)
        delta = modified.action.detach()-clean.action
        changes[name] = dict(action_rms=float(delta.square().mean().sqrt()), max_abs=float(delta.abs().max()),
                             changed_rows=int(delta.ne(0.).any(1).sum()))
    policy.set_feedback(False)
    no_film = policy(*inputs)
    torch.testing.assert_close(no_film.residual_chunk, proposal)
    return dict(iteration=saved['iteration'], rank=saved['metadata']['rank'], batch=batch,
                proposal_rms=proposal.detach().square().mean((0, 2)).sqrt().tolist(),
                corrected_rms=clean.residual_chunk.square().mean((0, 2)).sqrt().tolist(),
                film_action_rms=float((clean.action-no_film.action).square().mean().sqrt()),
                proposal_vjp_rms=sensitivity.tolist(), interventions=changes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--report', type=Path, required=True)
    opt = p.parse_args()
    saved = torch.load(opt.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    report = audit(saved, opt.sonic_base, opt.batch)
    text = json.dumps(report, indent=2, allow_nan=False)
    opt.report.write_text(text+'\n')
    print(text)
