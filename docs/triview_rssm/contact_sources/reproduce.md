# 冻结策略复采与核验

使用原长训 rank 0 的三个检查点，各在独立的 tmux 会话执行。下面为第 499 轮的会话内容。第 1499 和 2499 轮分别换用 GPU 6、9，并同步替换检查点、会话名、run_name 和输出路径中的轮次。重新执行时需要使用新目录，避免覆盖原数据。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain \
  --num_envs=1024 --max-motions=1024 --max_iterations=1 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_sources_1217 --run_name=tvcheck_source499b_1217 \
  --buffer_steps=400 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=200 \
  --wm_window=8 --wm_updates=4 --wm_batch=256 --pi_batch=256 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --direct-wrench --surface-normals --real-residual-coef=0 --contact-sources --collect-contact-labels=logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217/rank_0/model_499.pt --residual-limit=0 \
  2>&1 | tee logs/tmux/tvcheck_source499b_1217.log
status=$?
echo "collection_exit_status=$status" | tee -a logs/tmux/tvcheck_source499b_1217.log
exit "$status"
```

实采共用原生环境入口。指定 `--collect-contact-labels` 后只恢复推理控制器，重置历史，运行一个缓冲区的仿真采集。按存档的时间表开启 FiLM，读取原残差限制与探索噪声。若世界模型配置匹配，采集后重新载入原始 WM 权重及正规化统计，在同一批样本上做单步推理。代码不进入 `learn()`，没有反向传播和优化器更新。`--max_iterations` 在该路径不生效。

共同课程起点对照组将上述会话和输出后缀从 `b_1217` 换为 `c_1217`，在每条命令中额外传入以下参数。三个策略都使用第 499 轮 rank 0 的课程等级、地形类别和物理随机化快照。调用原生 RSI 重置，保留新动作采样和原课程更新规则。并未恢复训练中的具体轨迹。

```text
--contact-scene-from=logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217/rank_0/model_499.pt
```

## 离线检查

在仓库根目录使用 p-sonic-wm 环境。脚本从保存的对象字典恢复链接名称，检查每个子步的来源合力、双足对象对称性和双足内力，使用任务本身的阈值生成报告。

```bash
for step in 499 1499 2499; do
  python scripts/perceptive_sonic/audit_triview_sources.py \
    "logs/runtime_checks/triview_sources_1217/tvcheck_source${step}b_1217" \
    --output "docs/triview_rssm/contact_sources/${step}.json"
  python scripts/perceptive_sonic/audit_triview_sources.py \
    "logs/runtime_checks/triview_sources_1217/tvcheck_source${step}c_1217" \
    --output "docs/triview_rssm/contact_sources/c${step}.json"
done
```

## 数据接口

- [Newton 记录器](../../../source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/world_model_wrench.py) 在物理步完成后、重置前读 Newton 的碰撞双方 shape ID。地形按场景 mesh 路径精确匹配。另一只脚按同一环境的另一足传感器匹配。其他连杆保留各自的对象位。无法识别的静态物体、环境编号不符会在审计时报错。
- `contact_object_bits[2,4]` 是每足每子步的对象集合。第 i 位对应 `contact_sources.object_bits[i]`，第 0 位固定为地形。多个形状若归属同一连杆，合并到同一位。保留零载荷接触的 ID，不用 ID 单独判定是否产生冲击。没有保存每个接触点的原始形状编号或逐点载荷。
- `wrench_by_source[2,4,3,9]` 的来源顺序为地形、对侧足、其他身体。每项保存世界系总力 XYZ、绕本足连杆原点的力矩 XYZ、法向合力 XYZ。单位为 N、N·m、N。每个控制步 20 ms，含 4 个 5 ms 物理子步。
- [ContactSourceReplay](../../../rsl_rl/rsl_rl/triview_rssm/replay.py) 的 `contact_windows` 按时间索引读取上述标签和原始 wrench、有效掩码及上下文。单条增量为 928 B，1,024 环境 × 200 步增加 181.25 MiB。分项真值不送入 Actor、传感器历史或日常 WM 计算图。
- 新建 TriView wrench 回放默认开启，`--no-contact-sources` 可关闭。恢复旧检查点时，默认沿用旧回放的字段，不补造旧标签。冻结采集文件 `contact_labels.pt` 包含完整 `replay` 和标签，`predicted_normal.pt` 是同序单步预测。两者都不用于续训。

## 固定回放交叉评估

在上述环境变量及 p-sonic-wm 下使用空闲的单卡，需让 PYTHONPATH 包含仓库根目录。网格缓存只在本机保存，脚本会核验原场景指纹。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
run=logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217
python scripts/perceptive_sonic/audit_triview_sources.py \
  logs/runtime_checks/triview_sources_1217/tvcheck_source499c_1217 \
  --mesh .cache/world_model_native_scene/mesh_d06457fe2500209a.npz \
  --compare-checkpoints "$run"/rank_0/model_{499,1499,2499}.pt \
  --output docs/triview_rssm/contact_sources/fixed499.json
```
