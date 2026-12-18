# Perceptive SONIC脚本

本目录仅保留正式训练配套的数据、测评、分析、录制与导出入口。
smoke、工程验收和一次性probe不放在此目录。子命令均可追加`--help`查看参数。

| 入口 | 功能／参数 |
|---|---|
| `prepare_motion_library.py` | `split`划分、`families`分类、`contacts`接触标注、`subset`长条子集 |
| `convert_motions.py` | `amass`、`motiondecode`、`pico`、`scalebfm`格式转换 |
| `filter_motions.py` | `support`足部支撑筛选、`locomotion`运动学筛选 |
| `audit_motion_library.py` | `alignment`运动对齐、`contacts`接触置信度 |
| `build_motion_library.py` | `v8`、`v9` G1建库、`smpl`配对 |
| `prepare_evaluations.py` | `split`分批、`fullclip`完整clip清单、`locomotion`速度分桶 |
| `eval_teacher_general.py` | `--mode eval/write_schedule/attention`；Teacher、Student、FT共用 |
| `eval_locomotion.py` | `schedule/run/merge`；`run --policy base/residual` |
| `merge_eval_batches.py` | `motion/locomotion`结果校验与聚合 |
| `analyze_evaluations.py` | `matrix/sonic/fusion`配对横评，`tensorboard`标量导出 |
| `run_eval_matrix.py` | 按plan与GPU顺序执行多checkpoint测评 |
| `record_videos.py` | `motion`运动参考策略；`locomotion`盲视及挂残差策略 |
| `render_motions.py` | `contacts` G1接触可视化、`smpl`人体网格、`isaac`运动参考回放 |
| `compose_videos.py` | RGB与深度视频拼接 |
| `export_perceptive_onnx.py` | `export`导出、`verify`数值核对 |
| `launch_eval_teacher_batched_tmux.sh` | 已生成批量runner的tmux启动器 |

## 测评

`eval_teacher_general.py`保留原文件名和普通测评参数，兼容现有批量runner。
注意力诊断通过`--cross_attn_diag`开启；闭环多模式对比使用`--mode attention --modes …`。
正式full-clip测评继续复用固定schedule，并传入`--full_motion_clip`。

```bash
# 普通测评入口的参数说明。
python scripts/perceptive_sonic/eval_teacher_general.py --help
```

```bash
# 创建固定速度分桶清单，不启动仿真。
python scripts/perceptive_sonic/eval_locomotion.py schedule \
  --output /path/to/locomotion_schedule.json
```

```bash
# 校验并合并base/residual的全部配对批次。
python scripts/perceptive_sonic/eval_locomotion.py merge \
  --schedule /path/to/locomotion_schedule.json \
  --root /path/to/eval_batches --output /path/to/summary.json
```

批量launcher支持`ATTENTION_DIAGNOSTICS=1`及`ATTN_MODE=normal/top_mask/random_mask/uniform_attn/no_terrain`。
已有同名tmux session时会退出，需显式选择其他`SESSION`。

## 录制与导出

Teacher、Student、FT由`motion --task … --checkpoint …`选择。
`motion --sonic-only`使用Teacher checkpoint中的冻结SONIC基础动作；
`locomotion --base-only`关闭NoHRef残差；Locomotion录制需加`--video`。
常规交互play继续使用`scripts/rsl_rl/play.py`。

```bash
# 运动参考策略录制参数。
python scripts/perceptive_sonic/record_videos.py motion --help
```

```bash
# 盲视速度策略与残差组合录制参数。
python scripts/perceptive_sonic/record_videos.py locomotion --help
```

```bash
# 导出训练后的Student policy；默认读取checkpoint旁的params。
python scripts/perceptive_sonic/export_perceptive_onnx.py export \
  --checkpoint /path/to/student.pt --cpu
```

```bash
# 核对ONNX与PyTorch，需要onnxruntime。
python scripts/perceptive_sonic/export_perceptive_onnx.py verify \
  --checkpoint /path/to/student.pt --onnx /path/to/student.onnx --cpu
```
