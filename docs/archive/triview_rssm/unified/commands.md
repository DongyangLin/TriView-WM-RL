# 统一接触响应验证命令

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

从项目根目录运行。tmux 片段各自是独立实验。先核对空闲 GPU 以及输出名。重跑使用新的目录和日志名，按顺序等待所需快照和测评结果生成。原始 1499 重放及上一版 1515 双卡对照的启动方式在[上一轮实验记录](../physics/commands.md)。本次没有启动正式长训。


```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
py="$CONDA_PREFIX/bin/python"
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$PWD/.local/dependencies/GEAR_SONIC"
export OMP_NUM_THREADS=3
s=scripts/perceptive_sonic
mesh=.cache/world_model_native_scene/mesh_d06457fe2500209a.npz
base=logs/rsl_rl/triview_rssm/teacher_f
ck2=$base/triview_ab_state_1599_1218/rank_0/model_1599.pt
src=logs/runtime_checks/triview_split_diag_1218/tvdiag_split_1499_1218/contact_labels.pt
pn=logs/runtime_checks/triview_physics_1218/tvphysical_links_1218/physical.pt
ucsrc=logs/runtime_checks/triview_refine_1218/tvr_repeat_g_1218/contact_labels.pt
uc=logs/runtime_checks/triview_unified_1218
ud=docs/triview_rssm/unified
ucpn=$uc/tvuc_verify_1218/physical.pt
pta=$base/triview_support_adjoint_1515_1218
ut=$base/triview_unified_graph_1515_1218
mkdir -p "$uc" "$ud" logs/tmux
```

## 真实物理回放

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_unified_1218/tvuc_verify_1218
test ! -e logs/tmux/tvuc_verify_1218.log
tmux new-session -d -s tvuc_verify_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_unified_1218 --run_name=tvuc_verify_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_guard_gpu67_1599_1218/rank_0/model_1599.pt --fd-probe=physics --fd-baseline=logs/runtime_checks/triview_refine_1218/tvr_repeat_g_1218/contact_labels.pt \
  2>&1 | tee logs/tmux/tvuc_verify_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvuc_verify_1218.log
exit "$status"
'
tmux list-panes -t tvuc_verify_1218 -F '#S #{pane_pid}'
```

## 冻结 1599 模型

v4.pt 是本次诊断的第四项候选文件名。最终方案对应 --unified-contact。

```bash
export CUDA_VISIBLE_DEVICES=7
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$src" --mesh "$mesh" --report "$uc/base.pt" --shank-support --modes real model
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$src" --mesh "$mesh" --report "$uc/v4.pt" --unified-contact --modes model
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$ucsrc" --mesh "$mesh" --report "$uc/holdbase.pt" --shank-support --modes real model && "$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$ucsrc" --mesh "$mesh" --report "$uc/holdnew.pt" --unified-contact --modes model
```

## 两批同状态动作差分、策略差分和带动量 Adam 更新

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_unified_1218/tvuc_eval101_1218
test ! -e logs/tmux/tvuc_eval101_1218.log
tmux new-session -d -s tvuc_eval101_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_unified_1218 --run_name=tvuc_eval101_1218 \
  --buffer_steps=256 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt --fd-probe=contact --fd-reset-seed=101 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvuc_eval101_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvuc_eval101_1218.log
exit "$status"
'
tmux list-panes -t tvuc_eval101_1218 -F '#S #{pane_pid}'
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 4 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_unified_1218/tvuc_eval202_1218
test ! -e logs/tmux/tvuc_eval202_1218.log
tmux new-session -d -s tvuc_eval202_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_unified_1218 --run_name=tvuc_eval202_1218 \
  --buffer_steps=256 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt --fd-probe=contact --fd-reset-seed=202 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvuc_eval202_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvuc_eval202_1218.log
exit "$status"
'
tmux list-panes -t tvuc_eval202_1218 -F '#S #{pane_pid}'
```

## 统一求解从 1499 迁移到 1515

这一步与上一版 shank 支撑使用相同的恢复点和 P0。完整命令只包含成功运行的版本。

```bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_unified_graph_1515_1218"
test ! -e "logs/tmux/triview_unified_graph_1515_1218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_unified_graph_1515_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --fork-unified-contact \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1516 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_unified_graph_1515_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_unified_graph_1515_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_unified_graph_1515_1218.log
exit "$status"
'
tmux list-panes -t triview_unified_graph_1515_1218 -F '#S #{pane_pid} #{pane_current_command}'
```

## 两版短训快照的固定动作回放及无噪声策略回报

```bash
export CUDA_VISIBLE_DEVICES=8
"$py" -u "$s/audit_triview_terrain_replay.py" "$pta/rank_0/model_1515.pt" "$ucsrc" --mesh "$mesh" --report "$uc/postbase.pt" --modes real model && "$py" -u "$s/audit_triview_terrain_replay.py" "$ut/rank_0/model_1515.pt" "$ucsrc" --mesh "$mesh" --report "$uc/postnew.pt" --modes model
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_unified_1218/tvuc_post0_1218
test ! -e logs/tmux/tvuc_post0_1218.log
tmux new-session -d -s tvuc_post0_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_unified_1218 --run_name=tvuc_post0_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_support_adjoint_1515_1218/rank_0/model_1515.pt --fd-probe=base --fd-reset-seed=303 --fd-extra-reset-seed=404 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvuc_post0_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvuc_post0_1218.log
exit "$status"
'
tmux list-panes -t tvuc_post0_1218 -F '#S #{pane_pid}'
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_unified_1218/tvuc_post1_1218
test ! -e logs/tmux/tvuc_post1_1218.log
tmux new-session -d -s tvuc_post1_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_unified_1218 --run_name=tvuc_post1_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_unified_graph_1515_1218/rank_0/model_1515.pt --fd-probe=base --fd-reset-seed=303 --fd-extra-reset-seed=404 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvuc_post1_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvuc_post1_1218.log
exit "$status"
'
tmux list-panes -t tvuc_post1_1218 -F '#S #{pane_pid}'
```

## 汇总与测试

```bash
export CUDA_VISIBLE_DEVICES=""
"$py" "$s/summarize_triview_unified.py" "$ud/tuning.json" --physics "$uc/base.pt" "$uc/v4.pt" "$pn" && "$py" "$s/summarize_triview_unified.py" "$ud/heldout.json" --physics "$uc/holdbase.pt" "$uc/holdnew.pt" "$ucpn" && "$py" "$s/summarize_triview_unified.py" "$ud/postphysics.json" --physics "$uc/postbase.pt" "$uc/postnew.pt" "$ucpn"
"$py" "$s/summarize_triview_unified.py" "$ud/gradients.json" --probes "$uc/tvuc_eval101_1218" "$uc/tvuc_eval202_1218"
"$py" "$s/summarize_triview_unified.py" "$ud/policies.json" --policies "$uc/tvuc_post0_1218" "$uc/tvuc_post1_1218"
python - "$ud" "$pta" "$ut" <<'PY'
import json,statistics,sys,math
from pathlib import Path
out={}
for name,d in zip(('shank','unified'),sys.argv[2:]):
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
"$py" -m pytest -q rsl_rl/tests/test_world_model_teacher*.py rsl_rl/tests/test_triview*.py tests/test_perceptive_sonic_reward_math.py
```

