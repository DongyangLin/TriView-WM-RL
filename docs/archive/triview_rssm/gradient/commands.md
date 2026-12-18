# TriView 反传实验复现

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

在仓库根目录执行。下列 tmux 任务各自独立，每次使用空闲 GPU、空目录和新日志名。重放前等待相应任务退出码为 0。原 1499 和 1599 检查点、同一 1499 场景、重复随机方向、统一接触 1515 对照及原始材料生成方式见[上一轮实验](../unified/commands.md)。本轮只使用了短训和冻结验证。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
py="$CONDA_PREFIX/bin/python"
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$PWD/.local/dependencies/GEAR_SONIC"
export OMP_NUM_THREADS=3
s=scripts/perceptive_sonic
mesh=.cache/world_model_native_scene/mesh_d06457fe2500209a.npz
base=logs/rsl_rl/triview_rssm/teacher_f
ut=$base/triview_unified_graph_1515_1218
gt=$base/triview_detach_sonic_1515_1218
uc=logs/runtime_checks/triview_unified_1218
gc=logs/runtime_checks/triview_gradient_1218
gd=docs/triview_rssm/gradient
```

## 初始观测与 Newton 正负方向

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_gradient_1218/tvg_inputs_1218
test ! -e logs/tmux/tvg_inputs_1218.log
mkdir -p logs/runtime_checks/triview_gradient_1218
tmux new-session -d -s tvg_inputs_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_gradient_1218 --run_name=tvg_inputs_1218 \
  --buffer_steps=128 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt --fd-probe=base --save-actor-start --fd-extra-reset-seed=202 --fd-reset-seed=101 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvg_inputs_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvg_inputs_1218.log
exit "$status"
'
tmux list-panes -t tvg_inputs_1218 -F '#S #{pane_pid}'

```

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_gradient_1218/tvg_eval101_1218
test ! -e logs/tmux/tvg_eval101_1218.log
tmux new-session -d -s tvg_eval101_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_gradient_1218 --run_name=tvg_eval101_1218 \
  --buffer_steps=256 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt --fd-probe=gradient --fd-reset-seed=101 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvg_eval101_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvg_eval101_1218.log
exit "$status"
'
tmux list-panes -t tvg_eval101_1218 -F '#S #{pane_pid}'

```

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_gradient_1218/tvg_eval202_1218
test ! -e logs/tmux/tvg_eval202_1218.log
tmux new-session -d -s tvg_eval202_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_gradient_1218 --run_name=tvg_eval202_1218 \
  --buffer_steps=256 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt --fd-probe=gradient --fd-reset-seed=202 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvg_eval202_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvg_eval202_1218.log
exit "$status"
'
tmux list-panes -t tvg_eval202_1218 -F '#S #{pane_pid}'

```

## 反向消融和有限差分

使用封存的初始输入。运行时旧对照为统一接触，开启开关只修改反向传播。原生正负方向任务初跑以无梯度上下文包裹冻结基座，整理后改用等价的训练开关。另用训练开关单独复算两批首动作梯度。

```bash
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd.pt" "$uc/tvuc_eval101_1218/unified.pt" "$gc/g101d.pt" --mesh "$mesh" --modes original base policy load geometry residual hidden gate head terrain gap velocity
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd.pt" "$uc/tvuc_eval101_1218/unified.pt" "$gc/gf101d.pt" --mesh "$mesh" --modes original history reference gyro position speed previous gravity actor random sweep
CUDA_VISIBLE_DEVICES=8 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd_202.pt" "$uc/tvuc_eval202_1218/unified.pt" "$gc/g202d.pt" --mesh "$mesh" --modes original base policy history reference load geometry
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd.pt" "$uc/tvuc_eval101_1218/unified.pt" "$gc/prod101.pt" --mesh "$mesh" --modes original base
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd_202.pt" "$uc/tvuc_eval202_1218/unified.pt" "$gc/prod202.pt" --mesh "$mesh" --modes original base
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd.pt" "$uc/tvuc_eval101_1218/unified.pt" "$gc/reward101.pt" --mesh "$mesh" --modes reward
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd_202.pt" "$uc/tvuc_eval202_1218/unified.pt" "$gc/reward202.pt" --mesh "$mesh" --modes reward
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd.pt" "$uc/tvuc_eval101_1218/unified.pt" "$gc/matched101.pt" --mesh "$mesh" --modes matched
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_gradient.py" "$gc/tvg_inputs_1218/fd_202.pt" "$uc/tvuc_eval202_1218/unified.pt" "$gc/matched202.pt" --mesh "$mesh" --modes matched
```

## 双卡 16 轮与独立起点

```bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_detach_sonic_1515_1218"
test ! -e "logs/tmux/triview_detach_sonic_1515_1218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_detach_sonic_1515_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --fork-unified-contact --detach-sonic \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1516 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_detach_sonic_1515_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_detach_sonic_1515_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_detach_sonic_1515_1218.log
exit "$status"
'
tmux list-panes -t triview_detach_sonic_1515_1218 -F '#S #{pane_pid} #{pane_current_command}'

```

确认两个 rank 都已写出 1515 后运行下列评测。

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_gradient_1218/tvg_post_1218
test ! -e logs/tmux/tvg_post_1218.log
tmux new-session -d -s tvg_post_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_gradient_1218 --run_name=tvg_post_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_detach_sonic_1515_1218/rank_0/model_1515.pt --fd-probe=base --fd-reset-seed=303 --fd-extra-reset-seed=404 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvg_post_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvg_post_1218.log
exit "$status"
'
tmux list-panes -t tvg_post_1218 -F '#S #{pane_pid}'

```

## 汇总和测试

```bash
"$py" "$s/summarize_triview_unified.py" "$gd/probes.json" --gradient --probes "$gc/tvg_eval101_1218" "$gc/tvg_eval202_1218"
"$py" "$s/summarize_triview_unified.py" "$gd/policies.json" --gradient --policies "$uc/tvuc_post1_1218" "$gc/tvg_post_1218"
python - "$gd" "$ut" "$gt" <<'PY'
import json,statistics,sys,math
from pathlib import Path
out={}
for name,d in zip(('unified','frozen_base'),sys.argv[2:]):
 for path in sorted(Path(d).glob('*/iterations.jsonl')):
  rows=[json.loads(s) for s in path.read_text().splitlines()]
  assert [a['iteration'] for a in rows]==list(range(1500,1516))
  for row in rows:
   assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
  stats={k:sum(r[k]for r in rows) for k in ['actor_updated','wm_graph_capture','actor_graph_capture','numerical_resets']}
  for k in ['seconds','actor_grad_norm','first_action_grad_norm','film_grad_norm','critic_loss','wm_loss','wm_terrain_impulse','wm_terrain_arrival','real_reward']:
   if k not in rows[0]:continue
   a=[r[k]for r in rows]
   stats[k]=[statistics.median(a[1:-1] if k=='seconds' else a),max(a)]
  out[name+'_'+path.parent.name]=stats
  if path.parent.name=='rank_0':print(name,stats)
(Path(sys.argv[1])/'training.json').write_text(json.dumps(out,indent=2)+'\n')
PY

"$py" - "$gc" "$gd" <<'PY'
import json,sys,torch as t
from pathlib import Path
from scripts.perceptive_sonic.summarize_triview_fd import discounted,interval
from scripts.perceptive_sonic.summarize_triview_physics import read
src,dst=map(Path,sys.argv[1:])
summary={}
for seed in (101,202):
    folder=src/f'tvg_eval{seed}_1218'
    def get(name):
        return read(folder/(name+'.pt'))
    a,b=get('unified'),get('frozen_base')
    def flat(d):
        return t.cat([v.flatten() for v in d['policy_direction'].values()])
    extrema=read(src/f'g{seed}d.pt')
    prod=read(src/f'prod{seed}.pt')
    lane=int(a['gradients'][-1].norm(dim=-1).argmax())
    row={'lane':lane,'policy_cos':float(t.dot(flat(a),flat(b)))}
    for name,d in [('original',a),('base',b)]:
        g=d['gradients'][-1]
        t.testing.assert_close(prod[name]['gradient'],g,atol=2e-4,rtol=1e-4)
        t.testing.assert_close(extrema[name]['gradient'],prod[name]['gradient'],rtol=1e-5,atol=1e-6)
        norm=g.norm(dim=-1)
        wm=d['wm_grad']
        x=dict(policy=float(d['policy_grad_norm']),max=float(norm.max()),p99=float(norm.quantile(.99)),
               median=float(norm.median()),lane=float(norm[lane]),wm=float(wm[lane].norm()),value=float((g-wm)[lane].norm()),
               control=prod[name]['control'][:,lane].tolist())
        for k in ('unified','frozen_base'):
            plus,minus=[get(k+'_actor_'+i) for i in ('p','m')]
            slope=(discounted(plus,0,32)-discounted(minus,0,32))/.08
            if (k=='unified')==(name=='original'):
                x['actual_lane']=float(slope[lane])
                x['mean_signed_fd']=interval(slope)
                x['fraction_positive']=float((slope>0).float().mean())
        row[name]=x
    row['paths']={k:float(v['gradient'][lane].norm()) for k,v in extrema.items()}
    if seed==101:
        extra=read(src/'gf101d.pt')
        row['paths'].update({k:float(v['gradient'][lane].norm()) for k,v in extra.items() if 'gradient' in v})
        row['horizon']={k:float(v['gradient'][lane].norm()) for k,v in extra['sweep'].items()}
        row['finite']={axis:{eps:[*v['slopes'][:,lane].tolist(),int(v['plus'][lane]),int(v['minus'][lane]),int((v['plus']!=v['minus']).sum())] for eps,v in extra[axis].items()} for axis in ('actor','random')}
    summary[seed]=row
    for k in ('original','base'):
        print(seed,k,{n:v for n,v in row[k].items() if n!='control'})
(dst/'paths.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
PY
"$py" - "$gc" "$uc" "$gd" <<'PY'
import torch as t,sys,json
from pathlib import Path
from scripts.perceptive_sonic.summarize_triview_unified import read, discounted
from scripts.perceptive_sonic.audit_triview_fd import direction
root,old,out=map(Path,sys.argv[1:])
bank={}
for seed in (101,202):
    d=root/f'tvg_eval{seed}_1218'
    ref=read(d/'unified.pt')
    r=read(root/f'reward{seed}.pt')['reward']
    def pair(src,prefix):
        x,y=[read(src/f'{prefix}_random_{sign}.pt') for sign in ('p','m')]
        assert x['scale']==-y['scale']==.04
        for key,z in ref['start'].items():
            if key!='action':
                for p in (x,y):
                    t.testing.assert_close(z,p['start'][key],rtol=0,atol=0)
        return x,y
    x,y=pair(d,'unified')
    xp,yp=pair(old/f'tvuc_eval{seed}_1218','shank')
    for z,k in ((x,xp),(y,yp)):
        t.testing.assert_close(z['start']['action'],k['start']['action'],rtol=0,atol=0)
    dx=direction('random',ref)
    t.testing.assert_close(x['start']['action']-y['start']['action'],.08*dx,atol=2e-6,rtol=1e-5)
    for h in r['original']:
        end=ref['duration'].clamp_max(h)
        cols=[end,*( (r[k][h]['gradient']*dx).sum(-1) for k in ('original','base'))]
        for p,m in ((x,y),(xp,yp)):
            cols.append((discounted(p,0,end)-discounted(m,0,end))/.08)
        bank.setdefault(h,[]).append(t.stack(cols,dim=-1))
summary={}
def valid(g,b,fd,repeat):
    return (fd.abs()>1e-6)&(repeat.abs()>1e-6)&(g.abs()>1e-6)&(b.abs()>1e-6)
common=t.cat(bank[8])[:,0]==8
for k in (1,2,4,8):
    common &= valid(*t.cat(bank[k]).T[1:])
for h,lst in bank.items():
    end,g,b,fd,repeat=t.cat(lst).T
    def compare(mask):
        def agreement(x):
            return float(((x[mask]*fd[mask])>0).double().mean())
        return dict(n=int(mask.sum()),before=agreement(g),after=agreement(b),newton_repeat=agreement(repeat),
                    median_abs_fd=float(fd[mask].abs().median()),median_abs_noise=float((fd-repeat)[mask].abs().median()))
    ok=(end>0)&(fd.abs()>1e-6)&(repeat.abs()>1e-6)&(g.abs()>1e-6)&(b.abs()>1e-6)
    summary[h]=dict(all=compare(ok),full=compare(ok&(end==h)),repeat_same_sign=compare(ok&(fd*repeat>0)))
    if h<=8: summary[h]['same_8']=compare(common)
    print(h,*( (z['n'],*[round(z[k],4) for k in ('before','after','newton_repeat','median_abs_fd','median_abs_noise')]) for z in summary[h].values()))
(out/'reward.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
PY
"$py" - "$gc" "$gd" <<'PY'
from pathlib import Path
import torch as t,json,sys
from scripts.perceptive_sonic.summarize_triview_unified import read,discounted
from scripts.perceptive_sonic.audit_triview_fd import direction
src,out=map(Path,sys.argv[1:])
rows=[]
for seed in (101,202):
    d=src/f'tvg_eval{seed}_1218'
    ref=read(d/'unified.pt')
    g=read(src/f'reward{seed}.pt')['reward']
    wm=read(src/f'matched{seed}.pt')['matched']
    x,y=[read(d/f'unified_random_{sign}.pt') for sign in ('p','m')]
    r=direction('random',ref)
    ok=(ref['duration']>=8)&wm['valid'][7]&~(x['ended'][:8]|y['ended'][:8]).any(0)
    z=[]
    for h in (1,2,4,8):
        newton=(discounted(x,0,h)-discounted(y,0,h))/.08
        v=t.stack([newton,wm['slope'][h-1],*((g[k][h]['gradient']*r).sum(-1) for k in ('original','base'))],-1)
        ok &= (v.abs()>1e-6).all(-1)
        z.append(v)
    rows.append(t.stack(z)[:,ok])
a=t.cat(rows,1)
stats={}
for h,row in zip((1,2,4,8),a):
    n,f,g,b=row.T
    def acc(x,y):
        return float((x*y>0).double().mean())
    stats[h]=dict(samples=len(n),wm_vs_newton=acc(f,n),before_vs_wm=acc(g,f),after_vs_wm=acc(b,f),
                  before_vs_newton=acc(g,n),after_vs_newton=acc(b,n))
print(stats)
(out/'matched.json').write_text(json.dumps(stats,indent=2)+'\n')
PY
"$py" -m pytest -q rsl_rl/tests/test_world_model_teacher*.py rsl_rl/tests/test_triview*.py tests/test_perceptive_sonic_reward_math.py
```
