# 准备 Newton 仿真

[返回首页](../README.md) · [单轮检查](training.md#单轮检查)

以下命令都从仓库根目录运行。只做 CPU 测试可直接用[首页的安装命令](../README.md#第一次运行)。

## 1. Python 环境

先准备带 NVIDIA GPU、Isaac Lab 3 和 Newton 的 Linux 环境。训练依赖 Isaac Lab 的独立仿真启动接口和 Newton 后端。安装本仓库不会自动配置驱动、Isaac Lab 或外部资产。

本机验证组合为 Python 3.12、PyTorch 2.11.0+cu130、Isaac Lab 3.0.0、Newton 1.6.1、Warp 1.17.0、MuJoCo 和 MuJoCo Warp 3.12.0。在这样的环境中安装项目及 GEAR SONIC 的运行依赖。

```bash
python -m pip install -e '.[sim,test]' joblib lxml loguru 'wandb==0.26.1' \
  'vector-quantize-pytorch==1.22.15' 'einx==0.3.0'
python -c 'import torch, newton, warp, mujoco, mujoco_warp; from isaaclab.app import launch_simulation; print(torch.__version__, torch.cuda.device_count())'
```

## 2. 外部资源

### 下载动作库

训练和测试使用私有数据集 [kkZhuang/Perceptive-SONIC-Motions](https://huggingface.co/datasets/kkZhuang/Perceptive-SONIC-Motions/tree/main/motion_library_v9)。先让维护者为你的 Hugging Face 账号开通读取权限。上一步的 `sim` 依赖已包含 `hf` 命令。已登录或已配置 `HF_TOKEN` 时可跳过登录。

```bash
hf auth login
python scripts/download_motions.py
```

| 划分 | 动作和接触标注对数 | 解压目录 |
| --- | ---: | --- |
| 训练集 | 18,562 | `.local/motion_library_v9/train/` |
| 测试集 | 7,889 | `.local/motion_library_v9/test/` |

[下载脚本](../scripts/download_motions.py) 固定数据版本，校验压缩包 SHA-256，解压后核对动作、清单和 50 Hz 双脚接触标注一一对应。默认下载两组，含缓存建议预留 8 GB。已有目录会检查文件名和数量，通过后跳过，不覆盖原文件。两组中有一个同名动作，内容不同，请保留分目录结构。

- 只下载一组可加 `--split train` 或 `--split test`。
- 自定义位置可加 `--output /data/motion_library_v9`。训练时把 `TRIVIEW_MOTION_LIBS` 指向其 `train/` 子目录，保留 `test/` 用于评测。
- 已有仿真环境但没有 `hf` 时，运行 `python -m pip install 'huggingface_hub>=1.0'`。

### 准备 G1 资产和冻结权重

GEAR SONIC 发布包需单独获取。以下路径可以是目录或指向已有资源的符号链接，均已由 Git 忽略。

| 资源 | 默认位置及检查项 |
| --- | --- |
| GEAR SONIC | `.local/dependencies/GEAR_SONIC/` 下有 `gear_sonic/envs/manager_env/robots/g1.py` 和 `gear_sonic/data/assets/unitree_description/urdf/g1/main_nodex.urdf` 及其网格 |
| 官方冻结策略 | GEAR SONIC 下的 `models/gear_sonic_official/sonic_release/last.pt` |

```bash
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
test -s "$TRIVIEW_MOTION_LIBS/reference_contact_events_manifest_v1.json"
python scripts/prepare_sonic.py \
  --checkpoint "$GEAR_SONIC_ROOT/models/gear_sonic_official/sonic_release/last.pt"
```

脚本提取冻结 G1 参数到 `.cache/sonic_release_g1.pt`，已有文件时拒绝覆盖。续训和导出均校验文件 SHA-256。跨机器复现实验时优先复制训练时实际使用的提取文件。

## 3. 转换机器人资产

每套机器人资产只需转换一次。转换器使用临时目录，避免给训练环境引入另一套 Isaac Sim 包。下面列出本机用到的转换器版本，需从可访问的 NVIDIA 和 Python 软件源获取对应包。

```bash
importer="$(mktemp -d)"
python -m pip install --no-deps --target "$importer" \
  'isaacsim-asset-isolated==6.2.0.0' 'isaacsim-robot-schema==6.2.0.0' \
  'mujoco-usd-converter==0.6.1' 'urdf-usd-converter==0.3.2' \
  'numpy-stl==4.1.4' 'python-utils==5.0.0' 'tinyobjloader==2.0.0rc13'
PYTHONPATH="$importer" python scripts/prepare_assets.py --sonic-root "$GEAR_SONIC_ROOT"
test -s .cache/scene/current_g1_usd/asset_manifest.json
```

如果资源放在其他位置，给训练命令传入 `--sonic-root`、`--sonic-base` 和 `--native-asset-cache`。最后一项指向包含 `current_g1_usd/` 的父目录。动作库始终通过 `TRIVIEW_MOTION_LIBS` 指定。

## 4. 检查环境

运行下列命令确认训练所需的模块均可加载，然后执行[单轮检查](training.md#单轮检查)。

```bash
python -c 'from triview.sim.env import TriViewEnv; from triview.sim.runner import TriViewRunner'
python scripts/rsl_rl/train.py --help
```
