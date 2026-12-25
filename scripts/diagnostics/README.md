# 诊断工具

常规训练和导出只需[训练指南](../../docs/training.md)。这里的脚本用于定位特定实验问题，从仓库根目录运行。

| 问题 | 入口 |
| --- | --- |
| v1.15 四步安全预测 | `python -m scripts.diagnostics.safety_v15 <检查点> --cycles 500` 对照单机器人 eager 与图执行并测时。周期配对审计在 `audit/paired/action_value/` 下逐步比较真实动作序列与闭环预测，并统计安全收益方向。 |
| v1.12 动作价值和力 | [value_direction.py](value_direction.py) 做 Newton 配对方向试验。[audit_v1.py](audit_v1.py) 支持 `--contact-replay` 固定回放对照，见[测评](../../docs/evaluation.md)。 |
| v1.11 响应与闭环梯度 | [response_v10.py](response_v10.py) 对比显式动力学、传感器后验和先验的速度差及 JVP。[gradient_v11.py](gradient_v11.py) 核对首段自动微分、WM 和 Newton 中心差分，以及沿梯度首步干预后的长期实际收益 |
| v1.11 绊脚与价值 | [stumble_v11.py](stumble_v11.py) 复算单步和 8 步逐脚事件并比较固定权重代理导数。[eval_v1.py](eval_v1.py) 对照无探索的 Newton 净回报与价值偏差 |
| 正式 500 步配对结果 | [compare_newton.py](compare_newton.py) 按回合核对清单，按动作聚类给出成功率差的 95% 区间。命令见[测评说明](../../docs/evaluation.md) |
| V1 记忆恢复与预测漂移 | [audit_v1.py](audit_v1.py) 用 V7 至 V9 回放比较 K=0、9、32 和最长可用前缀，配对检查 2、5、8、16、32 步的先验与递归预测。旧二次头开启物理校正时另查物理梯度 |
| V8、V9 纯 SONIC 闭环 | [audit_v1.py](audit_v1.py) 从固定平地组重滤起点出发，用预测观测逐帧重算 SONIC。报告 `sonic/h{8,16,32}` 的物理折扣回报、终止率、位姿和速度误差。V8 在预热结束时首次执行，V9 在完成 500 轮时首次执行，之后每 500 轮执行 |
| V9 积分与固定动作 | [audit_v1.py](audit_v1.py) 的 `integration` 用 Newton 速度差比较子步与梯形积分，`fixed` 以实际动作检查平地与障碍物上的状态、接触、回报和终止偏差 |
| V9 策略收益方向 | [eval_v1.py](eval_v1.py) 对比四档倍率的 WM 和 Newton 收益变化。训练中见 `paired_<轮次>.json`，独立评测见 `v1_eval.json` 的 `paired` |
| CUDA Graph 是否复用过期输入 | [audit_graph.py](audit_graph.py) 多次更换回放批次，对比 WM 与 Actor 的 eager 和图执行损失、梯度 |
| V1 在相同起点的闭环表现 | [eval_v1.py](eval_v1.py) 由 [训练入口的 `--v1-eval`](../../docs/training.md#triview-v1) 调用 |
| V1 导出控制器的时延分位数和超时比例 | [benchmark_v1.py](benchmark_v1.py) 读取批量 1 的 `.pt2`，可选 `--graph` |
| v1.14 末子步冲量 | [contact_v14.py](contact_v14.py) 在第 0、33、99、499 轮及以后每 500 轮审计自然回放和固定 776 个历史磕碰正例中的纯外部子集。自碰和混合来源从历史分母剔除，计入 `fixed/excluded_mixed_or_internal`。查看 `diagnostics/self_contact_points` 和 `diagnostics/self_contact_mean_force_N` 跟踪独立自碰统计。检查 `audit/last_contact`，历史回放缺失或地形不同会显示 `fixed/available=0`。用 [audit_graph.py](audit_graph.py) 的 `--mode wm` 同时检查三路配对梯度，`--mode actor` 检查动作和十帧历史梯度。 |
| v1.13 续训显存和分项耗时 | [training_speed.py](training_speed.py) 支持指定连续轮次。例如 `python scripts/diagnostics/training_speed.py logs/triview_v1.13_mem_check --start 6000 --iterations 88`。整卡可用量为各采样点最小值，PyTorch 峰值为进程累计值。 |
| 双卡训练各阶段耗时如何 | [summarize_run.py](summarize_run.py) 读取已结束运行的两个 rank 目录 |
| 回放能否重建传感器状态和奖励 | [audit_replay.py](audit_replay.py) 需要匹配的检查点、网格与冻结权重 |
| 侧碰来自地形还是自身碰撞 | [audit_sources.py](audit_sources.py) · [fit_side.py](fit_side.py) |
| 策略梯度是否与物理仿真一致 | [audit_gradient.py](audit_gradient.py) · [summarize_fd.py](summarize_fd.py) |

```bash
python -m scripts.diagnostics.summarize_run --help
python -m scripts.diagnostics.audit_replay --help
```

`audit_fd.py`、`audit_impact_fd.py` 和 `audit_newton.py` 由训练入口的 `--fd-probe` 等诊断模式调用。部分对照实验依赖[档案](../../docs/archive/README.md)中记录的特定检查点和额外采样数据。
