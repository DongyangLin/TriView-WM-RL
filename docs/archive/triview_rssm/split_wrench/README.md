# TriView-RSSM 三路接触力短测

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

2026-12-17。使用 [Newton 分项实采](../contact_sources/README.md) 中的统一课程起点组。目标是验证动力学和奖励输入，未做闭环策略评测。

## 方法

- TriView 新开关 `--split-wrench` 启用 Wrench 6+2、局部侧面校正、双脚与对侧小腿分支、Newton 分项标签，默认 `--side-amplitude 12`。保留旧版参数和检查点的读取路径。
- [胶囊几何和载荷](../../../../triview/rssm/foot_pair.py) 从当前姿态和速度外推 0、5、10、15 ms 的最近点。双脚间每个子步共享一个非负法向力幅值。脚与对侧小腿使用第二个左右共享的小网络。两种自碰均只建模沿法向的力，用作用点叉乘力得到力矩，尚未单独建模自碰切向摩擦或多点力偶。
- [合成与动力学](../../../../triview/rssm/model.py) 在足连杆原点合成三路载荷，换算到足底作用点送入关节动力学。小腿在同一世界坐标作用点接收反作用力。Teacher F 用足端合成法向力计算侧碰，保留原奖励权重和时序。未给部署传感器或策略增加输入。
- [分项监督](../../../../triview/training/compact_loss.py) 对每一路分别计算力、矩、法向分量的 Huber 损失和正例幅值损失。小腿标签只在没有无关身体部位时使用。合成载荷继续参与已有的接触、相位、状态和奖励相关损失。新分支需要带对象 ID 的回放，不能从旧数据反推标签。

## 统一条件

每版从随机初始化拟合 600 次，Adam 学习率 2e−4，512 个 8 步窗口，CUDA Graph。训练只取第 499、2499 轮策略回放的偶数环境，测试取第 499、1499、2499 轮的奇数环境，整段回合按环境隔离。第 1499 轮策略没有参与拟合。环境之间可能共享动作片段，结果只表示该回放上的泛化。检查点编号指采样策略。

### 单步预测

合并 1,228,800 个足样本，592 个正例。召回、精确率、F1 使用合计 TP、FP、FN。幅值为真实侧碰样本的水平法向合力模长，真值均值 570.2 N。总力和力矩误差为全样本每个子步的向量误差模长均值。

| 方案 | 召回 | 精确率 | F1 | 预测均值 N | 幅值 MAE N | 总力 MAE N | 力矩 MAE N·m |
|---|---:|---:|---:|---:|---:|---:|---:|
| [原始 6+2](base.json) | 16.72% | 21.02% | 18.63% | 21.3 | 553.1 | 84.49 | 7.53 |
| [双脚 + 局部校正，12](pair.json) | 44.43% | 27.11% | 33.67% | 90.5 | 497.1 | 83.60 | 7.47 |
| [三路，12](split.json) | 49.16% | 27.43% | 35.21% | 93.9 | 494.8 | 83.50 | 7.44 |
| [三路，48](strong.json) | 50.51% | 27.28% | 35.43% | 117.6 | 480.6 | 84.27 | 7.56 |
| [双脚，12，种子 74](pair74.json) | 45.27% | 27.18% | 33.97% | 94.7 | 493.9 | 86.82 | 7.58 |
| [三路，12，种子 74](split74.json) | 49.83% | 27.52% | 35.46% | 101.3 | 489.0 | 86.88 | 7.62 |

前四行种子 73。与双脚版相比，三路版 12 的地形主导检出从 103/182 到 102/182，双脚从 160/377 到 164/377，其他身体从 0/33 到 25/33。三类按真实主导来源分组，评估合成预测是否命中。误报从 707 增到 770。种子 74 下其他身体从 0/33 到 26/33。小腿样本很少，两个种子使用相同验证集，不能当成独立采样。

### 8 步递推

| 方案，种子 73 | 窗口内有效步召回 | 窗口内 F1 | 仅第 8 步 F1 | 第 8 步根位置误差 mm |
|---|---:|---:|---:|---:|
| 原始 6+2 | 13.97% | 15.30% | 13.70% | 15.56 |
| 双脚，12 | 21.47% | 18.18% | 11.76% | 15.50 |
| 三路，12 | 23.68% | 18.27% | 8.97% | 15.28 |
| 三路，48 | 25.21% | 19.32% | 12.50% | 15.69 |

每 8 步从真实前缀初始化，随后用记录动作递推。窗口中跨回合的后缀被排除，末步只有 85 个正例。三路 12 相比双脚版在种子 74 的窗口 F1 从 19.01% 到 19.90%，末步 F1 从 13.54% 到 12.18%。位置误差是三份回放各自均值的简单平均。所有测试均无非有限预测。幅值权重 48 提高了正例预测均值，但在种子 73 的全样本力误差和末步根位置上表现较差，因此保留 12 为新开关默认值。当前不宜断言长时程接触或闭环策略已经改善。

## 复现

在 p-sonic-wm 中设置仓库根、rsl_rl、source/unitree_rl_lab 和 GEAR_SONIC 的 PYTHONPATH，绑定空闲 GPU。单次离线拟合示例如下。

```bash
python -u scripts/perceptive_sonic/fit_triview_side.py \
  logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217 \
  --mesh .cache/world_model_native_scene/mesh_d06457fe2500209a.npz \
  --sources-root logs/runtime_checks/triview_sources_1217 \
  --steps 499 2499 --test 499 1499 2499 --horizons 1 8 \
  --updates 600 --batch 512 --lr 0.0002 --seed 73 \
  --options '{"foot_pair":true,"local_side":true,"side_amplitude":12,"split_wrench":true}' \
  --report /tmp/triview_split_check.json
```

其他组按对应 JSON 的 options 和 seed 替换。GPU 8 运行原始与三路 12，GPU 9 运行双脚与三路 48。种子 73 的双脚与三路 12 拟合用时 37.3 和 40.3 秒，含图捕获，不代表双卡训练耗时。

### 原生集成测试

GPU 6，tmux 会话 tvcheck_split6_1217，PID 1006172。小地形、128 个环境、128 条动作。第 0 轮只更新 WM，第 1、2 轮打开 Actor，第 3 至 5 轮加入 FiLM，三次 FiLM 梯度范数在 0.000445 至 0.000697 之间。两类 CUDA Graph 均正常启用。退出码 0，model_5.pt 重新加载后部署输出有限，分项回放求和与合力一致。训练仅用于检查链路。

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
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/runtime_checks/triview_split_1217 --run_name=tvcheck_split6_1217 \
  --buffer_steps=96 --replay_device=device --warmup_steps=64 --wm_only_iters=1 --film-delay=2 \
  --wm_window=8 --wm_updates=2 --wm_batch=128 --pi_batch=128 --horizon=12 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --residual-limit=0.2 \
  2>&1 | tee logs/tmux/tvcheck_split6_1217.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/tvcheck_split6_1217.log
exit "$status"
```
