# 实验复现

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

## 离线对照

使用 p-sonic-wm、原始 G1 资产和 [Newton 冻结回放](../contact_sources/reproduce.md)。下面是第 2 个种子在共同课程起点组的最终配置。固定数据、批次次序与随机种子，Warp 和 CUDA 原子加法等会引入微小的数值差异。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$PWD/.local/dependencies/GEAR_SONIC"
export CUDA_VISIBLE_DEVICES=9 OMP_NUM_THREADS=3
python -u scripts/perceptive_sonic/fit_triview_side.py \
  logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217 \
  --sources-root logs/runtime_checks/triview_sources_1217 \
  --mesh .cache/world_model_native_scene/mesh_d06457fe2500209a.npz \
  --steps 499 2499 --test 499 1499 2499 --horizons 1 8 \
  --batch 512 --lr 0.0002 --seed 74 --test-group c --updates 600 \
  --options '{"split_wrench":true,"foot_pair":true,"local_side":true,"side_amplitude":48,"impact_timing":true}' \
  --report /tmp/impact_timing_74.json
python scripts/perceptive_sonic/summarize_triview_impacts.py \
  /tmp/impact_timing_74.json --output /tmp/impact_summary.json
```

对照组使用相同命令，将 impact_timing 设为 false，side_amplitude 设为 12。仅提高权重的对照保留 48。使用 `--test-group b --seed 73` 评估另一初始课程，使用 `--updates 1800 --test-group c --seed 74` 延长离线拟合。训练始终使用 c 组的第 499 和 2499 轮回放偶数环境，评估使用各组的奇数环境。离线命令不更新策略，不使用模拟器。

[筛选记录](screening.csv) 保存了相同种子、预算及切分下的 18 组统计。筛选期间的试验配置只保留结果，未把所有分支带入训练主线。pulse 只按门值上升及接近速度放大，compression 也考虑压入量。early、narrow、moderate 的支撑门限中心和宽度分别为 (4,5)、(−2,1.5)、(3,2.5) mm。筛选时还尝试了冲击过采样、足端位置损失、几何梯度衰减和额外侧碰起点监督。最终 mild 对应 `--impact-timing`，before 对应 `--split-wrench`。原始筛选 JSON 的历史选项名仅用于溯源。

## 原生集成验证

GPU 6，独立 tmux 会话 tvcheck_impact6_1217，PID 1036283。以下为会话内部命令。复测时选用新名称和输出路径。仅做六轮链路验证。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --small-terrain \
  --num_envs=128 --max-motions=128 --max_iterations=6 --motion_reload_interval=200 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_impact_1217 --run_name=tvcheck_impact6_1217 \
  --buffer_steps=96 --replay_device=device --warmup_steps=64 --wm_only_iters=1 --film-delay=2 \
  --wm_window=8 --wm_updates=2 --wm_batch=128 --pi_batch=128 --horizon=12 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --impact-timing --residual-limit=0.2 \
  2>&1 | tee logs/tmux/tvcheck_impact6_1217.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/tvcheck_impact6_1217.log
exit "$status"
```

[六轮损失和梯度](smoke.json) 均来自训练日志。另在 CPU 上验证旧版和新版 model_5.pt 的控制器、历史缓存与回放重读，输出形状不变。此处未测双卡吞吐量。
