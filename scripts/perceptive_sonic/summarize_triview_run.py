# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Summarize synchronized two-rank timings, separating capture, save and reload iterations."""
import argparse
import json
from pathlib import Path
from statistics import mean, median, quantiles


def timing(values):
    return dict(mean=mean(values), median=median(values),
                p95=quantiles(values, n=20, method='inclusive')[18] if len(values) > 1 else values[0])


def summarize(path):
    ranks = sorted(path.glob('rank_*'))
    if len(ranks) != 2:
        raise ValueError(f'{path} is not a dual GPU run')
    logs = [list(map(json.loads, (rank/'iterations.jsonl').read_text().splitlines())) for rank in ranks]
    status = [json.loads((rank/'run_report.json').read_text()) for rank in ranks]
    args = json.loads((ranks[0]/'launches.jsonl').read_text().splitlines()[-1])['args']
    phases, special = {}, []
    counters = ('true_positive', 'false_positive', 'false_negative')
    for i, pair in enumerate(zip(*logs, strict=True)):
        it = pair[0]['iteration']
        if any(r['iteration'] != it or r['rank'] != k or r['world_size'] != 2 for k, r in enumerate(pair)):
            raise ValueError(f'Unaligned ranks at {it}')
        phase = 'joint' if pair[0]['film_enabled'] else ('actor' if pair[0]['actor_enabled'] else 'wm')
        events = [k for k in ('wm_graph_capture', 'actor_graph_capture', 'motion_reloaded', 'checkpoint')
                  if any(r.get(k) for r in pair)]
        # The early pilots predate the explicit capture flags.
        if 'wm_graph_capture' not in pair[0]:
            if i == 0 and pair[0].get('wm_cuda_graph'):
                events.append('wm_graph_capture')
            if pair[0].get('actor_cuda_graph') and it in (args['wm_only_iters'], args['wm_only_iters']+args['film_delay']):
                events.append('actor_graph_capture')
        if events or i == 0:
            special.append(dict(iteration=it, events=events or ['start'], seconds=max(r['seconds'] for r in pair),
                                motion_reload_time=max(r['motion_reload_time'] for r in pair)))
        else:
            phases.setdefault(phase, []).append((i, pair))
    rows = [r for log in logs for r in log]
    report = dict(run=path.name, iterations=len(logs[0]), first=rows[0]['iteration'], last=rows[-1]['iteration'],
                  global_wm_batch=rows[0]['wm_batch_per_rank']*2, global_actor_batch=rows[0]['actor_batch_global'],
                  wm_updates=rows[0]['wm_updates'], horizon=args['horizon'], forecast_steps=args['forecast_steps'],
                  action_chunk=args.get('action_chunk', False), peak_reserved_gib=max(r['pytorch_peak_reserved_bytes']
                                                                                  for r in rows)/2**30,
                  numerical_resets_by_rank=[log[-1]['numerical_resets'] for log in logs],
                  all_wm_updates_applied=all(r['wm_updates_applied'] == r['wm_updates'] for r in rows),
                  all_expected_actor_updates=all(r['actor_enabled'] == r['actor_updated'] for r in rows),
                  frozen_sonic_unchanged=all(s['frozen_sonic_unchanged'] for s in status),
                  training_features=all(s['training_configuration_complete'] for s in status),
                  special=special, phases={})
    for key, indexed in phases.items():
        group = [r for i, pair in indexed for r in pair]
        out = report['phases'][key] = dict(n=len(indexed), first=group[0]['iteration'], last=group[-1]['iteration'])
        for metric in ('seconds', 'collection_time', 'wm_update_time', 'imagination_sample_time', 'actor_critic_time'):
            out[metric] = timing([max(r[metric] for r in pair) for i, pair in indexed])
        walls = [max(log[i+1]['previous_iteration_wall_s'] for log in logs)
                 for i, pair in indexed if i+1 < len(logs[0]) and 'previous_iteration_wall_s' in logs[0][i+1]]
        if walls:
            out['wall_s'] = timing(walls)
        for metric in ('wm_loss', 'actor_grad_norm', 'first_action_grad_norm', 'imagined_valid_fraction',
                       'actor_effective_horizon', 'actor_chunk_mse', 'actor_tail_grad_norm', 'film_grad_norm',
                       'wm_rssm/kl_view_nats', 'wm_rssm/kl_privileged_nats', 'wm_rssm/kl_sensor_nats'):
            if metric in group[0]:
                out[metric] = median(r[metric] for r in group)
        for subset in ('stumble', 'stumble_stairs'):
            counts = [sum(r['wm_all_contact/'+subset+'/'+k] for r in group) for k in counters]
            tp, fp, fn = counts
            out[subset] = dict(tp=tp, fp=fp, fn=fn, recall=tp/max(1, tp+fn), precision=tp/max(1, tp+fp),
                               f1=2*tp/max(1, 2*tp+fp+fn))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    results = [summarize(run) for run in args.runs]
    args.report.write_text(json.dumps(results, allow_nan=False, indent=2)+'\n')
    for run in results:
        print(run['run'], {name: round(v['seconds']['median'], 4) for name, v in run['phases'].items()})
