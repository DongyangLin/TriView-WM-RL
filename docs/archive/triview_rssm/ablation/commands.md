# TriView 独立消融命令

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

每次重跑请使用新路径和会话名。所有分叉仅调整列出的优化项，起点保持同一第 1499 轮。

## real

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_ab_real_1599_1218"
test ! -e "logs/tmux/triview_ab_real_1599_1218.log"
nvidia-smi -i 6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 6,7 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_ab_real_1599_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --real-value-coef=.5 \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_ab_real_1599_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_ab_real_1599_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_ab_real_1599_1218.log
exit "$status"
'
tmux list-panes -t triview_ab_real_1599_1218 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## contact

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_ab_contact_1599_1218"
test ! -e "logs/tmux/triview_ab_contact_1599_1218.log"
nvidia-smi -i 1,4 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 1,4 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_ab_contact_1599_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=1,4 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --real-value-coef=.5 --adaptive-value \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_ab_contact_1599_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_ab_contact_1599_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_ab_contact_1599_1218.log
exit "$status"
'
tmux list-panes -t triview_ab_contact_1599_1218 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## state

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_ab_state_1599_1218"
test ! -e "logs/tmux/triview_ab_state_1599_1218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_ab_state_1599_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --real-value-coef=.5 --adaptive-value --value-state-rms=1.5 \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_ab_state_1599_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_ab_state_1599_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_ab_state_1599_1218.log
exit "$status"
'
tmux list-panes -t triview_ab_state_1599_1218 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## strong

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_ab_strong_1599_1218"
test ! -e "logs/tmux/triview_ab_strong_1599_1218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_ab_strong_1599_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --real-value-coef=.5 --adaptive-value --preimpact-coef=.4 \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_ab_strong_1599_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_ab_strong_1599_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_ab_strong_1599_1218.log
exit "$status"
'
tmux list-panes -t triview_ab_strong_1599_1218 -F '#S #{pane_pid} #{pane_current_command}'
~~~


## 冻结评测

四组均用同一 1499 场景。先跑 400 步带噪声初始批，再独立重置 303 跑 400 步，最后独立重置 101 和 202 各跑 512 步无噪声。评测入口提前返回，不更新权重。下列是 real 的实际命令。其他三组替换所有 real 以及显卡编号即可，contact、state、strong 分别用 GPU 1、4、8。前序 guard 和 weak 的产物与命令见[上轮实验](../refine/README.md)。

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_ab_1218/tvab_real_1218
test ! -e logs/tmux/tvab_real_1218.log
tmux new-session -d -s tvab_real_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_ab_1218 --run_name=tvab_real_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_ab_real_1599_1218/rank_0/model_1599.pt --fd-probe=ablation --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvab_real_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvab_real_1218.log
exit "$status"
'
tmux list-panes -t tvab_real_1218 -F '#S #{pane_pid}'

~~~

## 离线审计与汇总

仓库根目录运行。GPU 7 只用于三个冻结诊断。脚本按真实采集文件读数据，输出覆盖指定的 JSON，建议新实验更换报告目录。

~~~bash
py=$HOME/anaconda3/envs/p-sonic-wm/bin/python
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$PWD/.local/dependencies/GEAR_SONIC" OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
s=scripts/perceptive_sonic
q=/tmp/tv_ready1218
export WP_CACHE_DIR="$q/warp" WARP_CACHE_PATH="$q/warp"
val=logs/runtime_checks/triview_split_diag_1218
run=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218
base=logs/rsl_rl/triview_rssm/teacher_f
ref=$base/triview_refine_gpu89_1599_1218
ctrl=$base/triview_guard_gpu67_1599_1218
rv=logs/runtime_checks/triview_refine_1218
ab=docs/triview_rssm/ablation
ar=logs/runtime_checks/triview_ab_1218
mesh=.cache/world_model_native_scene/mesh_d06457fe2500209a.npz
mkdir -p "$q" "$ab"
set -eo pipefail
test -z "$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=7
"$py" -u "$s/audit_triview_side_gradient.py" "$run" --mesh "$mesh" --adaptive --batch 1024 --batches 8 --report "$ab/gradient.json" 2>&1 | tee "$q/grad_ab.log"
set -eo pipefail
test -z "$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=7
"$py" -u "$s/audit_triview_preimpact_coverage.py" "$run/rank_0/model_1499.pt" "$val/tvdiag_split_1499_1218/contact_labels.pt" --mesh "$mesh" --report "$ab/coverage.json" 2>&1 |tee "$q/ab_coverage.log"
set -eo pipefail
test -z "$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=7
"$py" -u "$s/audit_triview_vertical.py" "$run/rank_0/model_1499.pt" "$val/tvdiag_split_1499_1218/contact_labels.pt" --mesh "$mesh" --more "$ref/rank_0/model_1599.pt" "$ctrl/rank_0/model_1599.pt" "$base/triview_ab_state_1599_1218/rank_0/model_1599.pt" "$base/triview_ab_real_1599_1218/rank_0/model_1599.pt" "$base/triview_ab_contact_1599_1218/rank_0/model_1599.pt" "$base/triview_ab_strong_1599_1218/rank_0/model_1599.pt" --report "$ab/vertical.json" 2>&1 |tee "$q/ab_vertical.log"
export CUDA_VISIBLE_DEVICES=""
"$py" "$s/audit_triview_handoff.py" "$rv/tvr_clean_g_1218" "$rv/tvr_clean_r_1218" "$ar"/tvab_{real,contact,state,strong}_1218 --report "$ab/handoff.json"
OPENBLAS_NUM_THREADS=2 "$py" "$s/summarize_triview_ablation.py" clean --groups real contact state strong --output "$ab/clean.json"
OPENBLAS_NUM_THREADS=2 "$py" "$s/summarize_triview_ablation.py" train --groups real contact state strong --output "$ab/train.json"
OPENBLAS_NUM_THREADS=2 "$py" "$s/summarize_triview_ablation.py" noisy --groups real contact state strong --output "$ab/noisy.json"
OPENBLAS_NUM_THREADS=2 "$py" "$s/summarize_triview_ablation.py" fixed --groups real contact state strong --output "$ab/fixed.json"
~~~

