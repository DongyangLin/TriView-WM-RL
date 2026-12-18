# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Summarize a completed bounded WMRL run; preserve every iteration's metrics."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def summarize(run, iterations, wm_only_iters,start_iteration=0):
    ranks=sorted(run.glob('rank_*')) or [run]
    records=[];errors=[]
    for directory in ranks:
        local=[json.loads(line) for line in (directory/'iterations.jsonl').read_text().splitlines() if line.strip()]
        if [row['iteration'] for row in local]!=list(range(start_iteration,iterations)):
            errors.append(f'{directory.name}: incomplete iteration sequence')
        event=EventAccumulator(str(directory),size_guidance={'scalars':0}).Reload()
        tb={}
        for tag in event.Tags()['scalars']:
            if tag.endswith('/time'):continue
            for item in event.Scalars(tag):tb.setdefault(item.step,{})['TB/'+tag]=item.value
        for row in local:
            it=row['iteration'];joint=it>=wm_only_iters
            if bool(row['actor_enabled'])!=joint or bool(row['actor_updated'])!=joint:
                errors.append(f'{directory.name} iteration {it}: unexpected Actor update state')
            if any(not math.isfinite(v) for v in row.values() if isinstance(v,(int,float))):
                errors.append(f'{directory.name} iteration {it}: nonfinite scalar')
            records.append(row | {'phase':'joint' if joint else 'wm_only'} | tb.get(it,{}))
    fields=['rank','iteration','phase','seconds','collection_time','learning_time']
    fields+=sorted({key for row in records for key in row}-set(fields))
    with (run/'iterations.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
    paired=[]
    for it in range(start_iteration,iterations):
        rows=[r for r in records if r['iteration']==it]
        if len(rows)!=len(ranks):continue
        paired.append({'iteration':it,'phase':rows[0]['phase'],
            'seconds_slowest_rank':max(r['seconds'] for r in rows),
            'collection_time_slowest_rank':max(r['collection_time'] for r in rows),
            'learning_time_slowest_rank':max(r['learning_time'] for r in rows),
            'mean_wm_loss':statistics.mean(r['wm_loss'] for r in rows),
            'mean_actor_loss':statistics.mean(r['actor_loss'] for r in rows if 'actor_loss' in r) if any('actor_loss' in r for r in rows) else None,
            'mean_critic_loss':statistics.mean(r['critic_loss'] for r in rows if 'critic_loss' in r) if any('critic_loss' in r for r in rows) else None})
    if paired:
        with (run/'per_iteration.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    phases={}
    for phase in ('wm_only','joint'):
        selected=[r['seconds_slowest_rank'] for r in paired if r['phase']==phase]
        if selected:phases[phase]={'iterations':len(selected),'mean_seconds':statistics.mean(selected),
            'median_seconds':statistics.median(selected),'min_seconds':min(selected),'max_seconds':max(selected)}
    report={'passed':not errors,'errors':errors,'run':str(run),'ranks':len(ranks),
        'iterations_per_rank':iterations-start_iteration,'start_iteration':start_iteration,'absolute_target_iteration':iterations,'wm_only_iters':wm_only_iters,'phases':phases,
        'timing_scope':'seconds includes reload/checkpoint overhead; collection_time and learning_time measured separately; process initialization and prefill are excluded',
        'checkpoint_iterations':[r['iteration'] for r in records if r.get('checkpoint')],
        'rank_records':len(records),'csv':'iterations.csv','paired_csv':'per_iteration.csv'}
    (run/'smoke_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return not errors


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--iterations',type=int,default=30)
    parser.add_argument('--wm-only-iters',type=int,default=10)
    parser.add_argument('--start-iteration',type=int,default=0)
    args=parser.parse_args()
    raise SystemExit(0 if summarize(args.run,args.iterations,args.wm_only_iters,args.start_iteration) else 1)
