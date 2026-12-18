"""Plan and run independent paper seeds on fixed GPU pairs, with full-clip evaluation.

Train from a frozen source snapshot. Each tmux worker claims one complete
train/evaluate job at a time; failed jobs stop that worker and retain their logs.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import time

TEACHER_PREFIX = "Unitree-G1-29dof-Perceptive-Sonic-"
VARIANTS = {
    "no_token_student": (TEACHER_PREFIX + "Depth-Student-PaperBaseline1-NoSpatialToken", 30000, 4096),
    "teacher": (TEACHER_PREFIX + "Paper_baseline1", 28500, 8192),
    "no_cross_attention": (TEACHER_PREFIX + "Paper_baseline1-FlattenMLP", 28500, 8192),
    "direct_ft": (TEACHER_PREFIX + "PaperBaseline1-DecoderFineTune-F", 28500, 8192),
    "no_swept": (TEACHER_PREFIX + "Paper_baseline1-NoSwept", 28500, 8192),
    "no_contact_costs": (TEACHER_PREFIX + "Paper_baseline1-NoSidecarCosts", 28500, 8192),
    "depth_student": (TEACHER_PREFIX + "Depth-Student-PaperBaseline1-Legacy25", 30000, 4096),
    "blind_student": (TEACHER_PREFIX + "Depth-Student-PaperBaseline1-Blind", 30000, 4096),
}


def save(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


@contextlib.contextmanager
def locked_state(plan_path):
    with plan_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = plan_path.parent / "state.json"
        state = json.loads(path.read_text())
        yield state
        save(path, state)


def shell_prelude(plan, gpus, temp):
    return "\n".join([
        "set -euo pipefail",
        "source /home/S9064229/miniconda3/etc/profile.d/conda.sh",
        "conda activate sonic",
        f"cd {shlex.quote(plan['snapshot'])}",
        "source scripts/activate_oppo_grail_env.sh",
        f"export CUDA_VISIBLE_DEVICES={','.join(map(str, gpus))}",
        f"export PERCEPTIVE_SONIC_MOTION_LIBS={shlex.quote(plan['train_motion_lib'])}",
        "export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off",
        "export PERCEPTIVE_SONIC_MOTION_ENCODER=g1",
        "export LD_PRELOAD=/home/S9064229/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0",
        f"export TMPDIR={shlex.quote(str(temp))}",
        "export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1",
    ]) + "\n"


def train_command(plan, job, gpus):
    task, iterations, envs = VARIANTS[job['variant']]
    overrides = [
        "agent.resume=false", "agent.resume_load_optimizer=false",
        "env.episode_length_s=20.0", "env.commands.motion.max_num_load_motions=4096",
        "env.commands.motion.motion_family_sampling=null",
        "env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false",
        "env.commands.motion.rebase_rsi_xy_to_env_origin=true",
        "env.commands.motion.sample_start_with_episode_horizon=true",
        "env.commands.motion.start_from_first_frame=true",
        "env.commands.motion.tcrs_max_horizon=1000",
        "env.scene.terrain.terrain_generator.use_cache=false",
    ]
    if job['variant'].endswith('student'):
        overrides.remove('agent.resume_load_optimizer=false')
        overrides += [f"agent.teacher_run_dir={Path(plan['fixed_student_teacher']).parent}",
                      f"agent.teacher_checkpoint={plan['fixed_student_teacher']}",
                      "agent.policy.depth_temporal_attention=false"]
    if job['variant'] == 'direct_ft':
        # Fix the historical adaptive upper-bound change for the whole run.
        overrides += ["agent.algorithm.adaptive_lr_max=0.001"]
    if job.get('resume_checkpoint'):
        checkpoint = Path(job['resume_checkpoint'])
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        iterations -= int(job['resume_iteration'])
        if iterations <= 0:
            raise ValueError('Recovery checkpoint has already reached the training budget')
        overrides.remove('agent.resume=false')
        overrides += ['agent.resume=true', f'agent.load_run={checkpoint.parent.name}',
                      f'agent.load_checkpoint={checkpoint.name}']
        if 'agent.resume_load_optimizer=false' in overrides:
            overrides.remove('agent.resume_load_optimizer=false')
            overrides.append('agent.resume_load_optimizer=true')
    args = ["python", "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            "scripts/rsl_rl/train.py", "--distributed", "--distributed_motion_shard",
            f"--task={task}", f"--num_envs={envs}", f"--max_iterations={iterations}",
            f"--seed={job['seed']}", "--headless", "--kit_args=--/UJITSO/datastore/localDataStore/largeChunkDiskBudgetMB=262144", f"--experiment_name={plan['experiment_name']}",
            f"--run_name={job['id']}", "--logger=tensorboard", *overrides]
    if job.get('resume_checkpoint'):
        # The CLI's store_true default overrides Hydra's agent.resume field.
        args[args.index('--logger=tensorboard'):args.index('--logger=tensorboard')] = [
            '--resume', f'--load_run={checkpoint.parent.name}',
            f'--checkpoint={checkpoint.name}',
        ]
    temp = Path('/tmp') / ('psm16_' + hashlib.sha256(job['id'].encode()).hexdigest()[:12] + '_train')
    temp.mkdir(parents=True, exist_ok=True)
    suffix = '_resume_20261119' if job.get('resume_checkpoint') else ''
    log = Path(plan['root']) / 'console' / f"{job['id']}{suffix}.log"
    return shell_prelude(plan, gpus, temp) + " \\\n  ".join(shlex.quote(a) for a in args) + f" 2>&1 | tee {shlex.quote(str(log))}\n"


def create(repo, root):
    root.mkdir(parents=True, exist_ok=False)
    snapshot = root / 'source_snapshot'
    snapshot.mkdir()
    for name in ('source', 'rsl_rl', 'scripts', '.vendor'):
        shutil.copytree(repo / name, snapshot / name, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.ruff_cache', 'tests'))
    for name in ('logs', '.cache', 'data', 'policy', 'configs'):
        if (repo / name).exists():
            (snapshot / name).symlink_to(repo / name, target_is_directory=True)
    for name in ('pyproject.toml', 'README.md', 'AGENTS.md'):
        if (repo / name).is_file():
            shutil.copy2(repo / name, snapshot / name)
    hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob('*') if p.is_file() and not any(
                  part in ('logs', '.cache', 'data', 'policy', 'configs') for part in p.relative_to(snapshot).parts)}
    # Avoid rglob following external directory links; the snapshot links assets,
    # but the source inventory contains only copied code.
    save(root / 'source_hashes.json', hashes)
    schedule_root = repo / 'logs/evals/schedules/v8n8_full_motion_seed42_all_20261030'
    fixed_teacher = next((repo / 'logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent').glob('2026-10-14_17-35-53*')) / 'model_28500.pt'
    assert fixed_teacher.is_file()
    jobs = []
    order = [('teacher', s) for s in ()]
    for seed in (42, 142, 242):
        order.extend([('teacher', seed), ('no_cross_attention', seed)])
    for seed in (42, 142, 242):
        order.extend([('depth_student', seed), ('blind_student', seed)])
    for variant in ('direct_ft', 'no_swept', 'no_contact_costs'):
        order.extend((variant, seed) for seed in (42, 142, 242))
    for variant, seed in order:
        jobs.append({'id': f'multiseed_{variant}_s{seed}_20261116', 'variant': variant, 'seed': seed})
    plan = dict(version=1, root=str(root), repo=str(repo), snapshot=str(snapshot),
                seeds=[42,142,242], gpu_pairs=[[0,1],[4,5],[6,7]], jobs=jobs,
                experiment_name='paper_multiseed_20261116',
                train_motion_lib='/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train',
                eval_motion_lib='/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/test',
                schedule=str(schedule_root/'schedule.json'),
                batch_manifest=str(schedule_root/'schedule_batches_2048/batch_manifest.json'),
                schedule_sha256=hashlib.sha256((schedule_root/'schedule.json').read_bytes()).hexdigest(),
                fixed_student_teacher=str(fixed_teacher), episode_count=20758,
                checkpoint_rule='final update only: teachers model_28499.pt; students model_29999.pt',
                legacy_runs='Historical runs excluded from the new three-seed statistics',
                direct_ft_protocol='F scratch, FiLM decoder, FI .03/UW .01, LR cap .001 fixed from iteration 0')
    for name in ('console','commands','evaluations','tmp'):
        (root/name).mkdir()
    save(root/'plan.json', plan)
    save(root/'state.json', {j['id']: {'status':'pending'} for j in jobs})
    for job in jobs:
        (root/'commands'/f"{job['id']}.txt").write_text(train_command(plan,job,[0,1]))
    (root/'git_status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=repo,text=True))
    (root/'git_diff.patch').write_text(subprocess.check_output(['git','diff','--binary'],cwd=repo,text=True))
    print(root/'plan.json')


def verify_snapshot(plan):
    for relative, digest in json.loads((Path(plan['root'])/'source_hashes.json').read_text()).items():
        if hashlib.sha256((Path(plan['snapshot'])/relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Frozen source changed: {relative}')
    if hashlib.sha256(Path(plan['schedule']).read_bytes()).hexdigest()!=plan['schedule_sha256']:
        raise RuntimeError('Evaluation schedule changed')


def evaluate(plan,job,checkpoint,gpu):
    out=Path(plan['root'])/'evaluations'/job['id'];out.mkdir(exist_ok=True)
    manifest=json.loads(Path(plan['batch_manifest']).read_text())
    task=VARIANTS[job['variant']][0]
    for batch in manifest['batches']:
        dst=out/batch['name']
        check=['python','scripts/perceptive_sonic/merge_eval_batches.py','motion',
               '--manifest',plan['batch_manifest'],'--batch-root',str(out),
               '--check-batch',batch['name'],'--checkpoint',str(checkpoint)]
        env_script=shell_prelude(plan,[gpu],Path('/tmp') / ('psm16_' + hashlib.sha256(job['id'].encode()).hexdigest()[:12] + '_eval'))
        (Path('/tmp') / ('psm16_' + hashlib.sha256(job['id'].encode()).hexdigest()[:12] + '_eval')).mkdir(parents=True,exist_ok=True)
        env_script+=f"export PERCEPTIVE_SONIC_MOTION_LIBS={shlex.quote(plan['eval_motion_lib'])}\n"
        if subprocess.run(['bash','-lc',env_script+shlex.join(check)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
            continue
        cmd=['python','-u','scripts/perceptive_sonic/eval_teacher_general.py','--mode','eval',
             '--task',task,'--checkpoint',str(checkpoint),'--schedule',batch['schedule'],
             '--num_envs',str(batch['count']),'--max_num_load_motions','2048',
             '--out_dir',str(dst),'--terrain_pack','unseen','--full_metrics','--full_motion_clip','--headless','--kit_args=--/UJITSO/datastore/localDataStore/largeChunkDiskBudgetMB=262144']
        command=env_script+shlex.join(cmd)+' 2>&1 | tee '+shlex.quote(str(out/f"{batch['name']}.log"))
        subprocess.run(['bash','-lc',command],check=True)
        subprocess.run(['bash','-lc',env_script+shlex.join(check)],check=True)
    merge=['python','scripts/perceptive_sonic/merge_eval_batches.py','motion','--manifest',plan['batch_manifest'],'--batch-root',str(out),'--out-dir',str(out/'merged'),'--checkpoint',str(checkpoint)]
    subprocess.run(['bash','-lc',env_script+shlex.join(merge)],check=True)
    summary=json.loads((out/'merged/summary.json').read_text())
    assert summary['evaluation_horizon_mode']=='full_motion_clip' and summary['overall']['n']==20758
    return str(out/'merged/summary.json')


def export_identity_tb(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    tags = [tag for tag in acc.Tags()["scalars"] if any(word in tag.lower() for word in
            ("flat_identity", "upper_waist", "learning_rate"))]
    values = {tag: [{"step": x.step, "value": x.value, "wall_time": x.wall_time}
                    for x in acc.Scalars(tag)] for tag in tags}
    save(run / "multiseed_identity_tb.json", values)
    return {tag: statistics.mean(x["value"] for x in data[-500:])
            for tag, data in values.items() if data}


def aggregate(plan_path):
    plan=json.loads(plan_path.read_text())
    with locked_state(plan_path) as state:
        groups={}
        def numeric(tree,prefix=''):
            out={}
            for k,v in tree.items():
                key=f'{prefix}.{k}' if prefix else k
                if isinstance(v,dict):out.update(numeric(v,key))
                elif isinstance(v,(int,float)) and math.isfinite(v):out[key]=v
            return out
        for job in plan['jobs']:
            item=state[job['id']]
            if item['status']!='complete':continue
            summary=json.loads(Path(item['summary']).read_text())
            values=numeric({'overall':summary['overall'],'flat':summary['by_terrain']['flat']})
            values.update({f'training.last500.{k}': v for k,v in item.get('identity_tb_last500',{}).items()})
            # Terrain counts retain the fixed episode weighting for OOD success.
            ood=[v for k,v in summary['by_terrain'].items() if k in (
                'random_pyramid_stairs','random_inverse_pyramid_stairs','long_stair_course','long_slope_course')]
            values['ood.success_rate']=sum(v['n']*v['success_rate'] for v in ood)/sum(v['n'] for v in ood)
            groups.setdefault(job['variant'],[]).append({'seed':job['seed'],'metrics':values,'summary':item['summary']})
        result={}
        for variant,rows in groups.items():
            keys=set.intersection(*(set(r['metrics']) for r in rows))
            result[variant]={'n_seeds':len(rows),'complete_three_seeds':len(rows)==3,'seeds':rows,
                             'statistics':{k:{'values':[r['metrics'][k] for r in rows],
                                              'mean':statistics.mean(r['metrics'][k] for r in rows),
                                              'sample_sd':statistics.stdev(r['metrics'][k] for r in rows) if len(rows)>1 else None} for k in sorted(keys)}}
        save(Path(plan['root'])/'seed_statistics.json',result)


def worker(plan_path,gpus):
    plan=json.loads(plan_path.read_text());verify_snapshot(plan)
    while True:
        with locked_state(plan_path) as state:
            eligible = [j for j in plan['jobs'] if state[j['id']]['status']=='pending'
                        and (not j.get('resume_gpus') or j['resume_gpus'] == gpus)]
            job=next((j for j in eligible if j.get('resume_checkpoint')),
                     next(iter(eligible), None))
            if job is not None:state[job['id']]={'status':'training','gpus':gpus,'started':time.time()}
        if job is None:return
        try:
            verify_snapshot(plan)
            command=train_command(plan,job,gpus)
            (Path(plan['root'])/'commands'/f"{job['id']}.txt").write_text(command)
            print(f"[multiseed] START {job['id']} GPU{gpus}\n{command}",flush=True)
            subprocess.run(['bash','-lc',command],check=True)
            runs=[r for r in (Path(plan['repo'])/'logs/rsl_rl'/plan['experiment_name']).glob('*_'+job['id']) if (r/f"model_{VARIANTS[job['variant']][1]-1}.pt").is_file()]
            if len(runs)!=1:raise RuntimeError(f'Expected one run, found {runs}')
            checkpoint=runs[0]/f"model_{VARIANTS[job['variant']][1]-1}.pt"
            if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
            identity = export_identity_tb(runs[0])
            with locked_state(plan_path) as state:state[job['id']].update(status='evaluating',checkpoint=str(checkpoint),identity_tb_last500=identity)
            summary=evaluate(plan,job,checkpoint,gpus[0])
            with locked_state(plan_path) as state:state[job['id']].update(status='complete',summary=summary,finished=time.time())
            aggregate(plan_path)
        except BaseException as exc:
            with locked_state(plan_path) as state:state[job['id']].update(status='failed',error=str(exc))
            raise


def index_runs(plan_path):
    """Index task-specific RSL log roots without moving active run directories."""
    plan = json.loads(plan_path.read_text())
    log_root = Path(plan['repo']) / 'logs/rsl_rl'
    destination = log_root / plan['experiment_name']
    destination.mkdir(parents=True, exist_ok=True)
    roots = [log_root / x for x in ('paper_baseline1', 'paper_cross_attention_ablation',
                                    'g1_perceptive_sonic_teacher_delta_a_intent', 'student/dagger')]
    while True:
        for job in plan['jobs']:
            for source in roots:
                for run in source.glob('*_' + job['id']):
                    alias = destination / run.name
                    if not alias.exists():
                        alias.symlink_to(run.resolve(), target_is_directory=True)
        state = json.loads((plan_path.parent / 'state.json').read_text())
        if all(s['status'] in ('complete', 'failed') for s in state.values()):
            return
        time.sleep(10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan');p.add_argument('--root',type=Path,required=True)
    p=sub.add_parser('worker');p.add_argument('--plan',type=Path,required=True);p.add_argument('--gpus',required=True)
    p=sub.add_parser('aggregate');p.add_argument('--plan',type=Path,required=True)
    p=sub.add_parser('index');p.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='plan':create(Path(__file__).resolve().parents[2],args.root.resolve())
    elif args.command=='worker':worker(args.plan.resolve(),[int(x) for x in args.gpus.split(',')])
    elif args.command=='index':index_runs(args.plan.resolve())
    else:aggregate(args.plan.resolve())


if __name__=='__main__':main()
