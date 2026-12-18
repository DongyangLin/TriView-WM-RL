# TriView WM RL

面向 Unitree G1 的地形运动跟踪。TriView 用一个递归状态空间模型（RSSM）同时学习三种估计。训练时，特权估计器利用仿真状态和地形网格预测接触与运动。部署时，后验用最新的本体和深度观测更新状态，先验滚动预测未来五步。FiLM 根据预测修正冻结 SONIC 策略上的残差动作，每次只执行第一步。

[方法与架构](docs/triview_wm_intro.md) · [PDF](docs/triview_wm_intro.pdf) · [准备仿真环境](docs/setup.md) · [训练、续训与导出](docs/training.md) · [实验记录](docs/archive/README.md)

## 第一次运行

在仓库根目录使用 Python 3.12。只改模型、策略和损失时，可以先在 CPU 运行测试，无需安装 Isaac Lab、下载动作库或准备权重。

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_triview_rssm.py
python scripts/rsl_rl/train.py --help
```

完整回归用 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q`，其中双进程测试需要允许本机 Gloo 通信。

运行 Newton 仿真前，按[环境指南](docs/setup.md)准备 G1 资产和冻结权重。获得私有数据集访问权后，用 `python scripts/download_motions.py` [下载训练集、测试集和足端接触标注](docs/setup.md#下载动作库)，再做[单轮检查](docs/training.md#单轮检查)。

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
