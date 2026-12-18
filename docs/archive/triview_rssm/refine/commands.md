# TriView 续训与冻结复测命令记录

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

2026-12-18 · [联训对照](README.md) · 用于追溯。各次重跑应选未使用的运行目录和日志名。以下按实际启动参数保存，未创建训练脚本。

## P0 对照

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_guard_gpu67_1599_1218"
test ! -e "logs/tmux/triview_guard_gpu67_1599_1218.log"
nvidia-smi -i 6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 6,7 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_guard_gpu67_1599_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_guard_gpu67_1599_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_guard_gpu67_1599_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_guard_gpu67_1599_1218.log
exit "$status"
'
tmux list-panes -t triview_guard_gpu67_1599_1218 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## 三项联训

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_refine_gpu89_1599_1218"
test ! -e "logs/tmux/triview_refine_gpu89_1599_1218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_refine_gpu89_1599_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --resume="logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_{rank}/model_1499.pt" --fork-objective --imagination-guard --critic-huber-delta=2 --real-value-coef=.5 --adaptive-value --preimpact-coef=.04 \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_refine_gpu89_1599_1218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_refine_gpu89_1599_1218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_refine_gpu89_1599_1218.log
exit "$status"
'
tmux list-panes -t triview_refine_gpu89_1599_1218 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## 碰撞前扰动

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_early_1218
test ! -e logs/tmux/tvr_early_1218.log
tmux new-session -d -s tvr_early_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_early_1218 \
  --buffer_steps=80 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt --fd-probe=preimpact --fd-baseline=logs/runtime_checks/triview_split_diag_1218/tvdiag_split_1499_1218/contact_labels.pt \
  2>&1 | tee logs/tmux/tvr_early_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_early_1218.log
exit "$status"
'
tmux list-panes -t tvr_early_1218 -F '#S #{pane_pid}'

~~~

## 独立策略方向

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_gradient_1218
test ! -e logs/tmux/tvr_gradient_1218.log
tmux new-session -d -s tvr_gradient_1218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain  \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_gradient_1218 \
  --buffer_steps=256 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt --fd-probe=refinement --preimpact-coef=.04 --fd-reset-seed=303 \
  2>&1 | tee logs/tmux/tvr_gradient_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_gradient_1218.log
exit "$status"
'
tmux list-panes -t tvr_gradient_1218 -F '#S #{pane_pid}'

~~~

## 对照组无噪声

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_clean_g_1218
test ! -e logs/tmux/tvr_clean_g_1218.log
tmux new-session -d -s tvr_clean_g_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_clean_g_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_guard_gpu67_1599_1218/rank_0/model_1599.pt --fd-probe=base --fd-reset-seed=101 --fd-extra-reset-seed=202 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvr_clean_g_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_clean_g_1218.log
exit "$status"
'
tmux list-panes -t tvr_clean_g_1218 -F '#S #{pane_pid}'

~~~

## 联训组无噪声

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 8 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_clean_r_1218
test ! -e logs/tmux/tvr_clean_r_1218.log
tmux new-session -d -s tvr_clean_r_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_clean_r_1218 \
  --buffer_steps=512 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_refine_gpu89_1599_1218/rank_0/model_1599.pt --fd-probe=base --fd-reset-seed=101 --fd-extra-reset-seed=202 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvr_clean_r_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_clean_r_1218.log
exit "$status"
'
tmux list-panes -t tvr_clean_r_1218 -F '#S #{pane_pid}'

~~~

## 对照组带噪声

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_noise_g_1218
test ! -e logs/tmux/tvr_noise_g_1218.log
tmux new-session -d -s tvr_noise_g_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_noise_g_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_guard_gpu67_1599_1218/rank_0/model_1599.pt  --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvr_noise_g_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_noise_g_1218.log
exit "$status"
'
tmux list-panes -t tvr_noise_g_1218 -F '#S #{pane_pid}'

~~~

## 联训组带噪声

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 9 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_noise_r_1218
test ! -e logs/tmux/tvr_noise_r_1218.log
tmux new-session -d -s tvr_noise_r_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_noise_r_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_refine_gpu89_1599_1218/rank_0/model_1599.pt  --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvr_noise_r_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_noise_r_1218.log
exit "$status"
'
tmux list-panes -t tvr_noise_r_1218 -F '#S #{pane_pid}'

~~~

## 两组带噪声复核

~~~bash
set -eo pipefail
test -z "$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_repeat_g_1218
test ! -e logs/tmux/tvr_repeat_g_1218.log
tmux new-session -d -s tvr_repeat_g_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_repeat_g_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_guard_gpu67_1599_1218/rank_0/model_1599.pt  --contact-reset-seed=303 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvr_repeat_g_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_repeat_g_1218.log
exit "$status"
'
tmux list-panes -t tvr_repeat_g_1218 -F '#S #{pane_pid}'

set -eo pipefail
test -z "$(nvidia-smi -i 9 --query-compute-apps=pid --format=csv,noheader)"
test ! -e logs/runtime_checks/triview_refine_1218/tvr_repeat_r_1218
test ! -e logs/tmux/tvr_repeat_r_1218.log
tmux new-session -d -s tvr_repeat_r_1218 -c "$PWD" bash -lc '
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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_refine_1218 --run_name=tvr_repeat_r_1218 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_refine_gpu89_1599_1218/rank_0/model_1599.pt  --contact-reset-seed=303 --contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/model_1499.pt \
  2>&1 | tee logs/tmux/tvr_repeat_r_1218.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvr_repeat_r_1218.log
exit "$status"
'
tmux list-panes -t tvr_repeat_r_1218 -F '#S #{pane_pid}'

~~~

## 汇总

~~~bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab"
base=logs/rsl_rl/triview_rssm/teacher_f
for mode in early training fixed transfer noisy repeat clean; do
  python scripts/perceptive_sonic/summarize_triview_refinement.py "$mode" \
    --old "$base/triview_split12_gpu89_1600_r500_20261218" --guard "$base/triview_guard_gpu67_1599_1218" --refine "$base/triview_refine_gpu89_1599_1218" \
    --fd logs/runtime_checks/triview_fd_1218 --noisy logs/runtime_checks/triview_split_diag_1218 \
    --eval logs/runtime_checks/triview_refine_1218 --report "docs/triview_rssm/refine/$mode.json"
done
~~~

