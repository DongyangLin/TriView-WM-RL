# 诊断工具

常规训练和导出只需[训练指南](../../docs/training.md)。这里的脚本用于定位特定实验问题，从仓库根目录运行。

| 问题 | 入口 |
| --- | --- |
| 双卡训练各阶段耗时如何 | [summarize_run.py](summarize_run.py) 读取已结束运行的两个 rank 目录 |
| 回放能否重建传感器状态和奖励 | [audit_replay.py](audit_replay.py) 需要匹配的检查点、网格与冻结权重 |
| 侧碰来自地形还是自身碰撞 | [audit_sources.py](audit_sources.py) · [fit_side.py](fit_side.py) |
| 策略梯度是否与物理仿真一致 | [audit_gradient.py](audit_gradient.py) · [summarize_fd.py](summarize_fd.py) |

```bash
python -m scripts.diagnostics.summarize_run --help
python -m scripts.diagnostics.audit_replay --help
```

`audit_fd.py`、`audit_impact_fd.py` 和 `audit_newton.py` 由训练入口的 `--fd-probe` 等诊断模式调用。部分对照实验依赖[档案](../../docs/archive/README.md)中记录的特定检查点和额外采样数据。
