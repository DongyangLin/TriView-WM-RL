# TriView WM RL

面向 Unitree G1 的地形运动跟踪。TriView 用一个递归状态空间模型（RSSM）同时学习三种估计。训练时，特权估计器利用仿真状态和地形网格预测接触与运动。部署时，后验用最新的本体和深度观测更新状态。

[TriView v1](docs/training.md#triview-v1) 在冻结 SONIC 的基础动作上叠加单步 29 维绝对残差。[v1.9](docs/triview_v8_dynamics_plan.md) 采集 9 步后开始联合训练，保留 25% 的平地纯 SONIC 环境。训练用显式动力学分支根据当前状态、动作、地形和域随机化参数预测速度增量，部署仅使用感知和策略网络。其余环境使用时间相关探索。Actor 在 32 步闭环想象中逐步重规划，与 Critic 共用扣除控制代价的奖励。部署关闭探索。奖励头仅用于世界模型监督。用 `--architecture=v1` 启用 v1.9。

当前版本 [v1.13](docs/training.md) 使用 `--architecture=v1 --v13`。Actor 对完整 32 步闭环轨迹反传，前 100 次有效更新标定动作梯度阈值。单个在线 Critic 用想象 λ-return 做 MSE 回归，Bootstrap 和监督标签受奖励上界约束。动力学用末子步冲量预测足部法向力。传感器动作价值头独立训练，部署默认使用原生 Actor，可在[测评](docs/evaluation.md)单独开启有界价值梯度修正。

[v1.11](docs/triview_v11_wm_plan.md) 使用 `--architecture=v1 --v11`。32 步想象连续前向，Actor 每 8 步切断历史梯度并用目标 Critic 接续，逐步裁剪动作梯度。训练用近期 Newton 回报校准价值，用实测力监督绊脚边界。显式动力学与传感器 RSSM 共用同一批 Newton 正负动作响应标签。部署接口保持不变。

[v1.10](docs/triview_v10_wm_plan.md) 使用 `--architecture=v1 --v10`。RSSM 和 Actor 共享 10 帧深度图特征，训练时用同一起点的两条 Newton 转移监督动作变化引起的速度响应。加 `--response-coef=0` 可运行仅对齐深度的对照组。入口默认保留 FiLM 基线及其检查点接口。

[方法与架构](docs/triview_wm_intro.md) · [PDF](docs/triview_wm_intro.pdf) · [准备仿真环境](docs/setup.md) · [训练、续训与导出](docs/training.md) · [测评](docs/evaluation.md) · [实验记录](docs/archive/README.md)

## 第一次运行

在仓库根目录使用 Python 3.12。只改模型、策略和损失时，可以先在 CPU 运行测试，无需安装 Isaac Lab、下载动作库或准备权重。

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_triview_rssm.py
python scripts/rsl_rl/train.py --help
```

完整回归用 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q`，其中双进程测试需要允许本机 Gloo 通信。

运行 Newton 仿真前，按[环境指南](docs/setup.md)准备 G1 资产和冻结权重。获得私有数据集访问权后，用 `python scripts/download_motions.py` [下载训练集、测试集和足端接触标注](docs/setup.md#下载动作库)，再做[单轮检查](docs/training.md#单轮检查)。

## 测评

[固定清单测评](docs/evaluation.md)覆盖 2,048 条测试动作、11 类地形、20,758 个回合。用 `python scripts/evaluate.py --checkpoint <model.pt> --output <目录>` 运行，默认执行完整片段。加 `--window` 切换到 300 步窗口，也可以把 `--checkpoint <model.pt>` 换成 `--sonic` 测冻结基座。

## 从哪里读代码

| 想了解或修改 | 从这里开始 |
| --- | --- |
| 三个估计器、KL 和递归预测 | [rssm/model.py](triview/rssm/model.py) |
| 五帧残差、FiLM 和部署时序 | [rssm/policy.py](triview/rssm/policy.py) · [冻结的 G1 策略](triview/training/policy.py) |
| Newton 仿真、动作库和重置流程 | [仿真目录导航](triview/sim/README.md) · [sim/env.py](triview/sim/env.py) |
| 原始网格查询、接触力与力矩 | [terrain/mesh.py](triview/sim/terrain/mesh.py) · [rssm/mechanics.py](triview/rssm/mechanics.py) · [统一接触求解](triview/rssm/unified_contact.py) |
| 仿真实采和想象奖励 | [rewards/config.py](triview/sim/rewards/config.py) · [training/hybrid_reward.py](triview/training/hybrid_reward.py) |
| 训练时序、模型损失和策略更新 | [sim/runner.py](triview/sim/runner.py) · [compact_loss.py](triview/training/compact_loss.py) · [compact_trainer.py](triview/training/compact_trainer.py) |
| 实验验证 | [tests](tests/) · [诊断工具](scripts/diagnostics/README.md) |

![TriView 模型、策略与训练数据流](docs/images/triview_wm_rl.png)

## 协作约定

- Python 包统一为 `triview`，训练入口为 [scripts/rsl_rl/train.py](scripts/rsl_rl/train.py)。无需注册任务或设置旧仓库的 `PYTHONPATH`。
- [TriViewEnv](triview/sim/env.py) 管理动作跟踪和仿真步进，[TriViewRunner](triview/sim/runner.py) 负责采样和训练。冻结的 SONIC 提供基础动作，训练只更新世界模型、残差策略、FiLM 和价值网络。
- 改算法时把对应测试放入 [tests](tests/)。提交实验结论时注明配置、种子、起始检查点和验证场景，区分想象回报与 Newton 实采回报。
- 主项目许可见 [LICENCE](LICENCE)。复用代码的许可见 [licenses](licenses/)、[SuperMimic](triview/training/SUPERMIMIC_LICENSE) 和 [TGI](triview/training/TGI_LICENSE)。
