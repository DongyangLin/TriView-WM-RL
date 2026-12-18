# TriView 物理重放与支撑分支验证命令

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

2026-12-18。命令在仓库根目录执行，每段 tmux 命令独立。新跑时需为输出使用未占用的名称。运行前核对空闲设备。离线分析段在下列环境中执行并另行设置可见 GPU。读取已有 1499 轮实采轨迹和 1599 轮 state 分支快照。


```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
py="$CONDA_PREFIX/bin/python"
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$PWD/.local/dependencies/GEAR_SONIC"
export OMP_NUM_THREADS=3
s=scripts/perceptive_sonic
mesh=.cache/world_model_native_scene/mesh_d06457fe2500209a.npz
run=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218
ck="$run/rank_0/model_1499.pt"
ck2=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt
src=logs/runtime_checks/triview_split_diag_1218/tvdiag_split_1499_1218/contact_labels.pt
pw=logs/runtime_checks/triview_physics_1218
pfa="$pw/tvleg_adj_1218"
ph=docs/triview_rssm/physics
mkdir -p "$pw" "$ph" logs/tmux
```

## 同动作 Newton 重放与全身外力记录

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 8 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_physics_1218/tvphysical_links_1218
test ! -e logs/tmux/tvphysical_links_1218.log
tmux new-session -d -s tvphysical_links_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_physics_1218 --run_name=tvphysical_links_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt --fd-probe=physics --fd-baseline=logs/runtime_checks/triview_split_diag_1218/tvdiag_split_1499_1218/contact_labels.pt \
  2>&1 | tee logs/tmux/tvphysical_links_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvphysical_links_1218.log
exit "$status"
'
tmux list-panes -t tvphysical_links_1218 -F '#S #{pane_pid}'
```

## 固定动作的基线、实测载荷干预、小腿支撑与第二份权重

```bash
export CUDA_VISIBLE_DEVICES=7
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$src" --mesh "$mesh" --report "$pw/state.pt"
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$src" --mesh "$mesh" --report "$pw/measured.pt" --newton "$pw/tvphysical_links_1218/physical.pt" --modes measured_feet measured_legs
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck2" "$src" --mesh "$mesh" --report "$pw/revised.pt" --shank-support --modes model
"$py" -u "$s/audit_triview_terrain_replay.py" "$ck" "$src" --mesh "$mesh" --report "$pw/base1499.pt" --modes real model && "$py" -u "$s/audit_triview_terrain_replay.py" "$ck" "$src" --mesh "$mesh" --report "$pw/leg1499.pt" --shank-support --modes model
```

## 导出 1499 轮压力测试触发保护的动作，再用原物理环境编号重放

每个 rank 重放前先等对应导出结束。地形共用种子 42。rank 1 最初以 43 建场景，指纹检查拦截，该轮没有计入报告。

```bash
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_guard.py" "$run/rank_0/model_1499.pt" --seed 1700 --mesh "$mesh" --report "$pw/alarms0.json" --export-alarms "$pw/alarms0.pt"
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_guard.py" "$run/rank_1/model_1499.pt" --seed 2200 --mesh "$mesh" --report "$pw/alarms1.json" --export-alarms "$pw/alarms1.pt"
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 8 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_physics_1218/tvalarm0_1218
test ! -e logs/tmux/tvalarm0_1218.log
tmux new-session -d -s tvalarm0_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_physics_1218 --run_name=tvalarm0_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt --fd-probe=physics --fd-baseline=logs/runtime_checks/triview_physics_1218/alarms0.pt \
  2>&1 | tee logs/tmux/tvalarm0_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvalarm0_1218.log
exit "$status"
'
tmux list-panes -t tvalarm0_1218 -F '#S #{pane_pid}'
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 9 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_physics_1218/tvalarm1b_1218
test ! -e logs/tmux/tvalarm1b_1218.log
tmux new-session -d -s tvalarm1b_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_physics_1218 --run_name=tvalarm1b_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_1/model_1499.pt --fd-probe=physics --fd-baseline=logs/runtime_checks/triview_physics_1218/alarms1.pt \
  2>&1 | tee logs/tmux/tvalarm1b_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvalarm1b_1218.log
exit "$status"
'
tmux list-panes -t tvalarm1b_1218 -F '#S #{pane_pid}'
```

## 用原始种子检查带小腿支撑的 1499 轮冻结权重

```bash
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_guard.py" "$run/rank_0/model_1499.pt" --seed 1700 --mesh "$mesh" --shank-support --report "$pw/guard_leg0.json"
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_guard.py" "$run/rank_1/model_1499.pt" --seed 2200 --mesh "$mesh" --shank-support --report "$pw/guard_leg1.json"
```

## 1599 轮权重无噪声接续点对照

使用 1499 轮的物理场景。每批只采一次 Newton，基线和支撑分支共用该批完整回报。第一次全梯度对照的名称为 tvleg_fd_1218，正式保留的接触反传版本如下。

```bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_physics_1218/tvleg_adj_1218
test ! -e logs/tmux/tvleg_adj_1218.log
tmux new-session -d -s tvleg_adj_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_physics_1218 --run_name=tvleg_adj_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218/rank_0/model_1599.pt --fd-probe=base --compare-shank-support --fd-extra-reset-seed=202 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvleg_adj_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvleg_adj_1218.log
exit "$status"
'
tmux list-panes -t tvleg_adj_1218 -F '#S #{pane_pid}'
```

## 双卡短测

初次全梯度对照名为 triview_support_check_1515_1218，仅用于故障定位。下方是修改反传后的复跑指令。二者从同一个 1499 轮检查点独立恢复。旧的全梯度试验须使用修改前实现，当前代码下只换名称会得到相同的接触反传方案。训练输出保存在命令指定的 run 目录和 logs/tmux。

```bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_support_adjoint_1515_1218"
test ! -e "logs/tmux/triview_support_adjoint_1515_1218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_support_adjoint_1515_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --fork-shank-support \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1516 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_support_adjoint_1515_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_support_adjoint_1515_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_support_adjoint_1515_1218.log
exit "$status"
'
tmux list-panes -t triview_support_adjoint_1515_1218 -F '#S #{pane_pid} #{pane_current_command}'
```

## 小腿支撑分支报警复核

```bash
CUDA_VISIBLE_DEVICES=7 "$py" -u "$s/audit_triview_guard.py" "$run/rank_0/model_1499.pt" --seed 1700 --mesh "$mesh" --report "$pw/support_alarms0.json" --export-alarms "$pw/support_alarms0.pt" --shank-support
CUDA_VISIBLE_DEVICES=4 "$py" -u "$s/audit_triview_guard.py" "$run/rank_1/model_1499.pt" --seed 2200 --mesh "$mesh" --report "$pw/support_alarms1.json" --export-alarms "$pw/support_alarms1.pt" --shank-support
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 8 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_physics_1218/tvaleg0_1218
test ! -e logs/tmux/tvaleg0_1218.log
tmux new-session -d -s tvaleg0_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_physics_1218 --run_name=tvaleg0_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt --fd-probe=physics --fd-baseline=logs/runtime_checks/triview_physics_1218/support_alarms0.pt \
  2>&1 | tee logs/tmux/tvaleg0_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvaleg0_1218.log
exit "$status"
'
tmux list-panes -t tvaleg0_1218 -F '#S #{pane_pid}'
```


```bash
set -eo pipefail
test -z "$(nvidia-smi -i 9 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_physics_1218/tvaleg1_1218
test ! -e logs/tmux/tvaleg1_1218.log
tmux new-session -d -s tvaleg1_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_physics_1218 --run_name=tvaleg1_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_1/model_1499.pt --fd-probe=physics --fd-baseline=logs/runtime_checks/triview_physics_1218/support_alarms1.pt \
  2>&1 | tee logs/tmux/tvaleg1_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvaleg1_1218.log
exit "$status"
'
tmux list-panes -t tvaleg1_1218 -F '#S #{pane_pid}'
```

## 汇总与回归

```bash
export CUDA_VISIBLE_DEVICES=""
"$py" "$s/summarize_triview_physics.py" "$pw/state.pt" "$src" "$pw/tvphysical_links_1218/physical.pt" "$ph/comparison.json" --compare "$pw/measured.pt" "$pw/revised.pt" --actor "$pfa" --alarms "$pw/tvalarm0_1218/alarms.pt" "$pw/tvalarm1b_1218/alarms.pt" "$pw/tvaleg0_1218/alarms.pt" "$pw/tvaleg1_1218/alarms.pt"
"$py" "$s/summarize_triview_physics.py" "$pw/base1499.pt" "$src" "$pw/tvphysical_links_1218/physical.pt" "$ph/comparison1499.json" --compare "$pw/leg1499.pt"
"$py" -m pytest -q rsl_rl/tests/test_world_model_teacher*.py rsl_rl/tests/test_triview*.py tests/test_perceptive_sonic_reward_math.py
```

