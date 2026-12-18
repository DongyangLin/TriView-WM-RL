# Newton 仿真

[TriViewEnv](env.py) 推进仿真、结算奖励并重置环境。[TriViewRunner](runner.py) 负责采样、回放和更新参数。训练命令见[训练指南](../../docs/training.md)。

| 目录 | 职责 | 常用入口 |
| --- | --- | --- |
| [backend](backend/) | Newton 场景、机器人张量、坐标转换和接触记录 | [建场](backend/scene.py) · [接触力与力矩](backend/wrench.py) |
| [terrain](terrain/) | 地形生成、原始网格与高度查询 | [地形配置](terrain/config.py) · [网格查询](terrain/mesh.py) |
| [motion](motion/) | 动作库、参考轨迹、起始帧和接触标注 | [动作库](motion/bank.py) · [参考状态](motion/reference.py) |
| [task](task/) | 任务参数、重置、随机化、课程和终止条件 | [任务配置](task/config.py) · [重置](task/reset.py) · [课程](task/curriculum.py) |
| [rewards](rewards/) | 实采奖励、奖励状态和想象时的可微计算 | [权重与终止项](rewards/config.py) · [实采地形奖励](rewards/terrain.py) · [想象地形奖励](rewards/grounded_terrain.py) |
| [bridge](bridge/) | 在环境重置前提取训练样本，保存回放所需的参考数据 | [状态快照](bridge/snapshot.py) · [紧凑采样](bridge/compact.py) |
| [logging](logging/) | 训练终端、TensorBoard 和每回合统计 | [训练指标](logging/metrics.py) · [奖励诊断](logging/diagnostics.py) |

修改奖励时，先查 [rewards/config.py](rewards/config.py) 中的函数绑定，再对照 [想象奖励](../training/hybrid_reward.py) 和 [奖励回归测试](../../tests/test_training_hybrid_reward.py)。回放校验会检查奖励函数、权重和参数。检查点格式使用的固定标识集中在 [compat.py](../compat.py)。
