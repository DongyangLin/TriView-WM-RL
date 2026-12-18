# TriView Wrench 复现实验

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

在仓库根目录、已确认空闲的两张卡上分别开独立 tmux 会话。换用未占用的运行名和日志路径。三组实验均只做 96 轮短测。下方保留网格法向，纯回归组去掉 `--surface-normals`，基线将两个开关换成 `--record-wrench`。双卡每卡 1024 个环境，WM batch 每卡 1024，Actor batch 全局 2048。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=3,6 OMP_NUM_THREADS=4 
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=96 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_wrench_1217 --run_name=tw_surface96_1217 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=56 --film-delay=8 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 --forecast-steps=5 --action-chunk --chunk-consistency=.05 --direct-wrench --surface-normals \
  2>&1 | tee logs/tmux/tw_surface96_1217.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/tw_surface96_1217.log
exit "$status"
```

## 固定回放

在同一环境的独立终端选择一张空闲卡。以下均为离线诊断，不启动仿真训练。可通过 `--mesh` 指向原始网格的 vertices/faces NPZ 加速，默认重新构建。两条路径都检查场景指纹。每个种子先运行前四组，再指定 `--variants direct_surface` 单独输出带 `_surface` 的文件。切换为 142 重复。每种方案均从同一初始化模板复制形状兼容的参数及归一化统计，再重设抽样和随机隐变量的种子。

```bash
D=logs/runtime_checks/triview_wrench_1217
R=$D/tw_ref96_1217
A=scripts/perceptive_sonic/audit_triview_wrench.py
O=$(mktemp -d)
python "$A" "$R" --proxy --report "$O/proxy.json"
python "$A" "$R" --seed 42 --updates 800 --batch 512 --report "$O/fit42.json"
python "$A" "$R" --seed 42 --updates 800 --batch 512 --variants direct_surface --report "$O/fit42_surface.json"
python scripts/perceptive_sonic/summarize_triview_run.py "$R" "$D/tw_direct96_1217" "$D/tw_surface96_1217" --report "$O/timing.json"
```

## 高难度独立回放

以 28499 为例，26999 同理。传感器缓存由状态及原始三角网格重建，校验摘要后复用。测评读取双卡短测结束时 rank 0 保存的同步模型，对两个测试 rank 分别评分。复现时原始回放必须可用。

```bash
V=logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215
python scripts/perceptive_sonic/audit_triview_fit.py "$V" --prepare --iteration 28499 --observations "$O"
python "$A" "$R" --compare "$D/tw_direct96_1217" --legacy "$V" --legacy-iteration 28499 --observations "$O" --report "$O/held_direct_28499.json"
python "$A" "$R" --compare "$D/tw_surface96_1217" --legacy "$V" --legacy-iteration 28499 --observations "$O" --report "$O/held_surface_28499.json"
```
