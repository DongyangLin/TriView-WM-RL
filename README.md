# TriView WM RL

[项目介绍](docs/triview_wm_intro.md) · [PDF](docs/triview_wm_intro.pdf) · [训练配置与预检](docs/perceptive_sonic_triview_preflight.md)

本仓库从 Perceptive-SONIC-private 的 `wm-based` 工作区独立提取，基于 `4ae1486b41195f3da8ba9a394dbc6eee54929e9a` 和当时尚未提交的 TriView 改动。以独立提交开始维护，保留共享训练组件、测试及许可。历史实验记录中的机器路径仅供参考。

## 代码入口

- [TriView RSSM、接触力学与 FiLM](rsl_rl/rsl_rl/triview_rssm/)
- [共享世界模型训练组件](rsl_rl/rsl_rl/world_model_teacher/)
- [仿真任务与训练循环](source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/world_model_runner.py)
- [训练入口](scripts/rsl_rl/train.py) 使用 `--triview-rssm`，[部署导出](scripts/perceptive_sonic/export_triview.py) 使用训练后的检查点。

## 算法测试

在仓库根目录使用已安装 PyTorch 和 pytest 的环境。本机验证使用 p-sonic-wm。

```bash
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q rsl_rl/tests/test_triview*.py
```

## 仿真依赖

训练使用 Isaac Lab、Newton、GEAR SONIC 和 GPU。以下外部资源需要另外准备，路径可参照预检文档配置。

- `.local/dependencies/GEAR_SONIC` 对应 GEAR SONIC 源码与资产。
- `.local/motion_library_v9/train` 对应训练动作库，使用 PERCEPTIVE_SONIC_MOTION_LIBS 指定。
- `.cache/world_model_training/sonic_release_g1.pt` 为冻结的 SONIC 权重，使用 `--sonic-base` 指定。

预检文档保留了历史机器上的设备编号和运行名。启动前应根据实际环境调整。训练日志、运行缓存和模型权重不随仓库分发。
