# TriView 训练与导出

[返回首页](../README.md) · [准备外部资源](setup.md) · [诊断工具](../scripts/diagnostics/README.md)

所有命令从仓库根目录执行。示例使用 Bash，在 `tmux new -s triview` 打开的终端中激活已配置的仿真环境。GPU 编号按空闲情况调整。选择下面一个配置执行即可。

## 单轮检查

先确认 Newton 采样、世界模型更新、策略反传和检查点保存都能走通。这里特意取消纯模型预热和 FiLM 等待，不能用这一轮的回报判断策略好坏。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
mkdir -p logs/tmux
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --small-terrain --num_envs=16 --max-motions=24 \
  --max_iterations=1 --run_name=smoke --split-wrench \
  --buffer_steps=80 --warmup_steps=64 --wm_only_iters=0 --film-delay=0 \
  --wm_window=8 --wm_updates=1 --wm_batch=16 --pi_batch=16 --horizon=4 \
  --no-wm-graph --no-actor-graph --checkpoint_every=1 \
  2>&1 | tee logs/tmux/smoke.log
```

成功时会看到 `Learning iteration 0/1`、WM 和 Actor/Critic 损失，以及 `logs/triview/smoke/model_0.pt`。重复检查请同时更换运行名和日志名。入口会拒绝意外覆盖非空目录。

## 双卡训练示例

下例从零训练三路 Wrench 基线。每卡 1024 个环境、1024 条动作，500 轮更换动作子集。统一接触求解仍是独立实验，可以在新运行中加 `--unified-contact`。所有参数可用 `python scripts/rsl_rl/train.py --help` 查看。

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
mkdir -p logs/tmux
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --num_envs=1024 --max-motions=1024 --motion_reload_interval=500 \
  --run_name=split_wrench --max_iterations=30000 --seed=42 \
  --wm_only_iters=300 --film-delay=300 --wm_window=8 --wm_updates=8 \
  --wm_batch=1024 --pi_batch=2048 --horizon=32 --wm-graph --actor-graph \
  --forecast-steps=5 --action-chunk --split-wrench --side-amplitude=12 \
  --event-touchdown --residual-limit=.2 --real-residual-coef=.25 \
  --checkpoint_every=500 \
  2>&1 | tee logs/tmux/split_wrench.log
```

| 参数 | 在这个配置中的含义 |
| --- | --- |
| `--wm_batch=1024` | 每卡 1024，双卡世界模型全局批量 2048 |
| `--pi_batch=2048` | 策略全局批量 2048，双卡各取 1024 |
| `--wm_only_iters=300 --film-delay=300` | 第 0–299 轮只训练模型，第 300 轮起加入 Actor/Critic，第 600 轮起联合训练 FiLM |
| `--forecast-steps=5 --horizon=32` | 前者是策略的在线预测长度，后者是训练时想象轨迹的长度 |

## 日志和续训

- `tensorboard --logdir logs/triview` 查看各个运行。每个进程写入自己的 `iterations.jsonl`、`launches.jsonl` 和检查点，双卡目录下有 `rank_0/` 和 `rank_1/`。
- 续训时保持架构、奖励、批量、训练阶段和卡数不变，在原命令中加入 `--resume logs/triview/split_wrench`，并更换控制台日志名。入口会选择两卡都保存过的最新轮次。`--max_iterations` 是包含已训练部分的总轮数。
- 更新训练配置前先核对 `launches.jsonl`。分支实验应使用新运行名。涉及检查点结构变更时使用对应的显式迁移参数。

## 导出部署控制器

```bash
python scripts/export.py logs/triview/smoke/model_0.pt logs/triview/smoke/controller.pt2
```

双卡运行可用 `rank_0/model_<轮次>.pt`。导出脚本校验冻结权重、重新加载产物并逐步对照推理结果。输出路径必须尚不存在。若显示 `feedback=False`，表示该检查点尚未进入联合 FiLM 阶段。

控制器批量为 1，输入依次为上一步的递归记忆、隐变量、SONIC 历史、实际执行的 29 维动作、重置标志、当前 64 维本体观测、展平的 9×16 深度（米）和 10×64 参考命令。输出为本步动作和更新后的三项记忆。接口样例见 [export.py](../scripts/export.py) 中的 `example`。
