# 测评

[测评入口](../scripts/evaluate.py) 在 Isaac Lab 3 和 Newton 中运行 TriView 部署控制器或冻结的 SONIC 基座。使用原仓库的固定测试清单、地形分配和评分口径，保留逐回合 ID。跨物理引擎比较时，接触求解、地形生成和传感器实现都可能影响结果。建议在同一个 Newton 版本上重测基座和待比较的策略。

## 运行

在仓库根目录按[环境指南](setup.md)准备 G1、GEAR SONIC、冻结权重和测试集。本机使用 `p-sonic-wm`。默认读取 `.local/motion_library_v9/test`，可用 `--motion-root` 指向其他位置。无需安装原仓库。正式测评会逐一核对清单所用动作与接触标注的内容。

选择一张空闲显卡，使用独立输出目录。以下示例以第 499 轮检查点为例。

```bash
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=8
python -u scripts/evaluate.py --viz none \
  --checkpoint logs/tv1_v9_b2048_seed42/rank_0/model_499.pt \
  --batch-size 1024 --output logs/evaluation/v9_499
```

v1.10 和 v1.11 检查点沿用同一命令。测评自动使用真实仿真位姿下的带噪 Student 相机和对应控制器缓存。比较 v1.9、v1.10、仅深度对照和纯 SONIC 时保持种子、批量、测试清单与时长一致。

另可在独立测试动作库上检查 WM。以下小规模诊断在运行目录写入 `v1_eval.json`，与正式成功率分开统计。

```bash
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/test"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
python -u scripts/rsl_rl/train.py \
  --headless --viz none --small-terrain --num_envs=16 --max-motions=24 \
  --buffer_steps=80 --wm_batch=16 --pi_batch=16 --horizon=32 \
  --architecture=v1 --v1-eval logs/tv10_resume_final/model_14.pt \
  --eval-steps=32 --run_name=tv10_test_diagnostic
```

`paired.response` 用独立随机方向与单关节方向测单步响应，报告中心匹配数、正负交换误差、接触切换分组和平滑样本 JVP。`paired.first_action` 只在第一步加入相反扰动，分别闭环 8、16、32 步，比较折扣物理回报差、方向、终止、控制代价与尾值。方向一致率排除任一侧绝对收益差 ≤ 0.001 的起点。原有 `paired.overall` 保留四档残差对照。训练中的周期审计使用训练动作库固定起点，留出集诊断需单独指定测试动作库。

v1.11 与 v1.10 可用同一组测试起点复测。先核对两份 `v1_eval.json` 的 `motion_keys` 和 `start_sha256`，后者分别记录物理状态、DR、参考索引、历史记忆和上下文的校验值。相同起点并不保证两次 Newton 长轨迹逐帧一致。`paired.response` 同时列出显式动力学、传感器后验及先验的单步响应。`paired.gradient` 比较 8 步净回报加固定尾值的自动微分和中心差分。`paired.along_gradient` 沿未裁剪梯度干预 Newton，比较无尾值的 8、16、32 步净收益。`paired.value` 记录无探索价值误差，独立长回合诊断在 `modes.none.overall.value_complete_*` 另计已自然结束或失败的样本。配对回放的 `audit_<轮次>.json` 中 `stumble` 按地形和预测长度给出事件统计，召回率为 null 表示没有真实正例。

对完整的 500 步测评 CSV，使用以下命令与同级仓库的 Newton Teacher、Student 基准对照。可重复指定 `--reference <episodes.csv>` 改用其他参照，例如 v1.10 第 4499 轮。工具逐回合检查配对字段，用种子 42 按动作聚类有放回重采样 10,000 次，以回合数加权计算总体成功率差及 95% 区间。500 步组按执行上限选取，保留提前失败。新测评的 `mean_action_rate_l2` 为相邻实际动作差的 L2 范数除以控制周期，排除重置首帧。历史 CSV 缺少此字段时显示 null。

```bash
python scripts/diagnostics/compare_newton.py logs/evaluation/v9_b2048_seed42_500steps/model_28999/merged/episodes.csv
```

在相同口径下运行纯 SONIC 对照。

```bash
python -u scripts/evaluate.py --viz none --sonic \
  --batch-size 1024 --output logs/evaluation/sonic
```

- 默认执行完整片段。加 `--window` 使用原 300 步窗口，或用 `--max-steps 500` 将每个回合上限设为 500 步（10 秒）。短片段执行到最后一个有效转移，不跨片段拼接。自定义上限沿用完整片段的排序，汇总中记录 `evaluation_horizon_mode=capped_clip` 和 `max_steps`。
- 加 `--smoke` 只测固定的两个动作，每个覆盖 11 类地形。结果写入 `smoke/`，标记 `complete=false`，仅用于检查流程。
- 每批写入 `batches/batch_*.csv`。中断后在相同命令末尾加 `--resume`，程序校验已完成的批次并补跑缺失批次。更换检查点、批量或测评口径时使用新目录。
- 只比较 `merged/summary.json` 中 `complete=true` 的正式结果。逐回合明细为 `merged/episodes.csv`。按 `episode_id` 对齐，比较时核对 `schedule_sha256`、`mesh_sha256` 和 `evaluation_horizon_mode`。

## 固定协议

清单固定种子 42，共 2,048 条动作、20,758 个回合。九类方形地形各 2,048 个回合，长楼梯与长斜坡各 1,163 个回合。方形地形包括平地、正反楼梯、斜坡、离散障碍、粗糙地面、随机网格和正反随机高度楼梯。保留原始 12 行、23 列方形地形和 10 列长条地形。沟槽列保留在网格中，没有安排计分回合。

- [清单](../triview/evaluation/schedule.json.gz) 解压后的 SHA-256 为 `953490508987850467fa73ae45952c4b8a8a7e170e4bef4db3baae75a0d18394`。窗口按原清单顺序遍历。完整片段使用 [原始时长排序](../triview/evaluation/full_order.bin)，文件为 20,758 个从零开始的小端 uint16 行号。
- 每个回合按清单固定动作、起始帧、地形等级、列变体和出生位置。长条地形将机器人及参考朝向对齐到世界 +X。关闭课程、域随机化、重置噪声和动作探索。测评使用 50 Hz 控制频率，完整片段不受训练的 20 秒上限影响。
- 成功要求无硬失败、路径进度严格大于 75%、最长连续停滞严格小于 1 秒。参考路程小于 0.25 米时进度记为 1。机器人水平速度低于 0.05 m/s 且参考沿路径速度超过 0.15 m/s 时计为停滞。硬失败由 `anchor_ori` 或 `bad_orientation` 触发。数值异常会中断该批，避免计入有效成绩。
- 汇总按总体、数据划分、地形、等级和动作类别统计。另含 SONIC 身体跟踪、预接触行为、稳定性、落脚冲击、接触时序、打滑和残差幅值。跟踪保留失败前缀并排除终止帧，缺失的统计量在 JSON 中为 `null`。残差范数按动作空间计算，关节目标偏移按 G1 动作缩放后计算。
- 训练入口的 `--v1-eval` 和周期性 WM 审计继续用于训练诊断，独立于本测评。

## 2026-12-21 v1.9 训练末期测评

使用 `tv1_v9_b2048_seed42/rank_0` 的最后四个检查点，按上方示例指定对应模型，设置 `--batch-size 2076 --max-steps 500`。GPU 6–9 按下表顺序各运行一个检查点。每个检查点均完成 20,758 个回合，清单和地形网格哈希一致。按片段可用时长分组，短片段 17,527 个回合，可用时长至少 500 步的片段 3,231 个回合。提前硬失败仍计入对应分组。

| 轮次 | 总成功率 | 短片段成功率 | 500 步组成功率 | 硬失败率 | MPJPE-L (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 29999 | 72.71% | 73.62% | 67.78% | 18.42% | 34.51 |
| 29499 | 76.54% | 77.28% | 72.58% | 13.78% | 33.08 |
| 28999 | 77.43% | 78.39% | 72.24% | 12.71% | 32.83 |
| 28499 | 76.02% | 76.70% | 72.36% | 16.36% | 33.66 |

本机结果位于 `logs/evaluation/v9_b2048_seed42_500steps/`。总体、分地形、两两配对统计分别见 `comparison.csv`、`by_terrain.csv`、`paired.csv`。配对差值为 A 减 B，单位为百分点。95% 区间按动作分组重采样 10,000 次，同一动作的所有地形回合一起抽取，种子为 42。

## v1.15 四步安全评分

`scripts/evaluate.py` 默认计算四步评分，执行原动作。增加 `--value-step bounded` 后，以当前检查点普通组有效回放标定梯度 RMS 的 P90。首动作干预 RMS 上限 0.01，完整重算两条闭环分支，严格增益才接受。重置、无效标定或非有限分支回退原动作。v1.15 禁用固定步长和跳过复评分。以下例子使用短测检查点验证接口。

```bash
ckpt=logs/triview_v1.15_check/rank_0/model_3.pt
python scripts/export.py "$ckpt" adapter.pt
python scripts/export.py "$ckpt" adapter_calibrated.pt --value-step
python -m scripts.diagnostics.safety_v15 "$ckpt" --cycles 500
```

独立 PyTorch 包只包含适配器、传感器 RSSM、共享 CNN、深度解码器和安全头的权重及推理配置。用 `scripts.export.load_adapter(path, base_id=...)` 加载，SONIC 的标识为基座权重文件的 SHA-256。未传标识或换基座时返回的 P90 为 `None`。新基座用 `triview.evaluation.value_step.calibrate_adapter` 和普通组的 `(snapshot, preview)` 批次重新标定，避免复用其他策略的阈值。

```python
adapter, p90 = load_adapter(path, base_id=base_id)
cache = adapter.initial(batch_size)
# 每个真实周期只调用一次，重置行需同步提供新的深度帧并重置基座。
snapshot, cache = adapter(*cache, executed, reset, observation, depth, base_action, fresh, delay)
action, score, prediction, metrics = adapter.select(snapshot, preview, p90)
```

`observation` 按角速度、关节位置偏差、关节速度和投影重力排列，共 64 维。上一实际执行动作由 `executed` 单独提供。深度为 36×64 米制光轴深度。基座自行管理任务命令和私有缓存。在当前动作生成之后保存基座快照，每次 `preview.fork()` 给出独立分支，`step(frame, k)` 接收含上一动作的 93 维预测帧和步号 1–3，返回 29 维基座动作。修正需要 `differentiable=True` 且实现输入导数。SONIC 使用 FSQ 直通估计，离散前向差分与代理梯度分开审计。无预演能力时直接使用 `snapshot.action`。推演状态全部丢弃，只提交真实缓存。

内置 SONIC 调度器在 CUDA 上默认捕获完整周期，切换标定或输入规格会重新捕图。部署前应预热。外部基座需自行对组合调度器做延迟验收。使用 `--value-direction-audit --eval-steps=32` 检查 Newton 干预方向、先验与真实后验差异、FSQ 跨格比例和各地形上的误差。带参考依赖的 14 项安全标签仅在训练和审计端计算，Tracking 只作独立对照。

## v1.12 传感器动作价值修正

原生 Actor 保持默认。相同检查点、清单、种子和步数分别写入独立目录。对 `scripts/evaluate.py` 追加 `--value-step bounded` 启用一次价值梯度上升，`--value-step fixed` 用固定 RMS 作对照。两者都可用 `--no-value-check` 单独关掉二次打分的增益门槛。旧的 `--reward-step` 仅供 v1.11。

从检查点普通组回放单独取样标定净价值动作梯度 RMS 的 P90。修正上限为 0.01 RMS，重置帧、无效标定、异常梯度和默认检查下无正增益的候选均返回原动作。部署仅需原有传感器、命令与真实执行反馈。低速门控使用传感器 WM 的水平速度估计。记录标定、门控、接受率、预测增益与修正 RMS。预测增益须与 Newton 实测净增益分开解读。

```bash
ckpt=logs/triview_v1.12_b2048_seed42/rank_0/model_499.pt
python scripts/export.py "$ckpt" native.pt2
python scripts/export.py "$ckpt" corrected.pt --value-step
python scripts/diagnostics/benchmark_v1.py native.pt2 --graph
python scripts/diagnostics/benchmark_v1.py corrected.pt --graph
python -m scripts.diagnostics.audit_v1 "$ckpt" --report contact.json \
  --contact-replay logs/triview_v1.11_b2048_seed42/rank_0/model_{5999,6499}.pt "$ckpt"
```

修正包用 `scripts.export.load_value_package` 加载，提供与检查点哈希一致的冻结 SONIC，保留 PyTorch 动作求导能力。延迟按单环境、输入已就绪、同步执行和缓存交接计量。Newton 方向诊断沿用下节的环境与入口，将检查点、运行名换为 v1.12，并以 `--value-direction-audit` 替换 `--reward-direction-audit`。输出 `value_direction.json`，按重置帧、有历史状态和动作 ID 聚类，比较重复基线、随机扰动、价值梯度正负扰动及实际接受的单次修正。

## v1.11 传感器 Reward Head 单步修正

[修正实现](../triview/evaluation/reward_step.py)从冻结检查点读取传感器后验、先验、递推器和 Reward Head。令原生 Actor 最终动作为 `a`。固定当前后验和公开命令，沿 `a → GRU → 下一帧先验均值 → Reward Head` 和奖励头的直接动作输入两条路径求导。目标为 tracking、interaction、stability 三项预测之和。每个控制周期只做一次 `a + ε g / RMS(g)`，RMS 在 29 个动作通道上计算。非有限或 RMS 不超过 1e-8 的方向回退到原提案。丢弃候选记忆，下一帧使用实际执行动作更新后验。修正不读取特权动力学、Critic、Newton 真值、参考速度或未来观测，不加解析平滑项与控制代价。此路径用于 PyTorch 测评，现有导出控制器维持原样。

[收益方向审计](../scripts/diagnostics/reward_direction.py)在测试动作库固定起点分别运行两组实验。第一组在重置后第一帧干预，第二组先执行 16 个原生控制步，再从同一份 Newton 状态、求解器热启动、接触与任务历史、传感器缓存和 CUDA 随机数状态分支。每组重复两次无干预基线，并比较 RMS 为 0.03 的随机方向与 RMS 为 0.01、0.03 的传感器梯度方向的正负分支。每个分支只改一次动作，后续恢复原生策略。配对要求参考标识相同，干预前物理状态、随机化参数、记忆、命令、后验和动作最大绝对差不超过 1e-4。过滤无效起点，但保留干预后真实失败及终止步奖励。方向一致率排除预测差不超过 1e-6 或真实差不超过噪声阈值的样本。噪声阈值取 1e-5 与无扰动重复分支三组奖励差绝对值的 P95 中较大者。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=9 OMP_NUM_THREADS=3 PYTORCH_ALLOC_CONF=expandable_segments:True
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/test"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
ckpt=logs/triview_v1.11_b2048_seed42/rank_0/model_5999.pt
audit=triview_v1.11_audit_reward5999b
output=/mnt/disk_2/zikunzhuang/triview_logs
set -o pipefail
mkdir "$output/$audit" &&
ln -sT "$output/$audit" "logs/$audit" &&
python -u scripts/rsl_rl/train.py \
  --headless --viz none --full-terrain --num_envs=1024 --max-motions=1024 \
  --architecture=v1 --output "$output" --run_name="$audit" --max_iterations=1 \
  --buffer_steps=80 --warmup_steps=9 --wm_only_iters=0 --wm_window=8 \
  --wm_updates=2 --wm_batch=16 --pi_batch=16 --horizon=32 --wm-graph --actor-graph \
  --checkpoint_every=2 --checkpoint_keep=0 --v1-eval "$ckpt" --eval-steps=32 \
  --reward-direction-audit 2>&1 | tee "logs/tmux/$audit.log"
```

`reward_direction.json` 汇总审计。`reward_pairs_{0,16}.pt` 保存配对数据，其中实际回报按 H=1、8、16、32 排列，末维依次为三组奖励、平滑项、物理总奖励和扣除每步 0.01 倍残差平方和的净奖励。折扣为 0.99，无价值尾项。

正式测评在上方命令的同一环境中运行。每组用独立新目录。原生组省略 `--reward-step`。修正组在每个控制周期重新求导。

```bash
root=logs/evaluation/v1.11_5999_reward
python -u scripts/evaluate.py --viz none --checkpoint "$ckpt" \
  --batch-size 2076 --max-steps 500 --output "$root/baseline"
python -u scripts/evaluate.py --viz none --checkpoint "$ckpt" \
  --batch-size 2076 --max-steps 500 --reward-step 0.01 --output "$root/step01"
python -u scripts/evaluate.py --viz none --checkpoint "$ckpt" \
  --batch-size 2076 --max-steps 500 --reward-step 0.03 --output "$root/step03"
```

### 2026-12-22 第 5999 轮实测

**建议保留原生 Actor。** 冻结 v1.11 第 5999 轮后，传感器奖励头能在有历史的状态下识别一部分有利的单步干预。两种步长都没有提高正式测评的总体成功率。

三组分别在 GPU 5、6、7 完成全部 20,758 个回合。检查点、地形网格、清单、起点、批量、Student 相机条件一致。每个回合最长 500 步，短片段跑到结束，提前失败照常计分。下表的胜和负分别表示相对原生由失败变成功、由成功变失败的回合数。区间按 2,048 条动作成组重采样 10,000 次，种子 42。

| 每帧修正 RMS | 成功数 | 成功率 | 差值及 95% 区间（百分点） | 胜 / 负 | 硬终止 | 进度不足 | MPJPE-L (mm) | 动作变化率 L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 16,921 | 81.52% | — | — | 2,350 | 1,487 | 43.910 | 53.61 |
| 0.01 | 16,911 | 81.47% | −0.048 [−0.485, +0.395] | 1,072 / 1,082 | 2,345 | 1,502 | 43.911 | 53.37 |
| 0.03 | 16,826 | 81.06% | −0.458 [−0.926, +0.010] | 1,085 / 1,180 | 2,408 | 1,524 | 43.962 | 52.98 |

所有组的无效跟踪帧数和非硬终止停滞数均为零。两组总体差值区间都覆盖零。以下为部分子集的描述性结果，未做多重比较校正。

| 子集 | 回合 | 原生 | 0.01 | 0.03 |
| --- | ---: | ---: | ---: | ---: |
| 计划执行 500 步 | 3,231 | 77.68% | 77.62% | 77.07% |
| 未见地形 | 4,096 | 87.77% | 87.74% | 87.57% |
| 反向楼梯 | 2,048 | 67.19% | 68.41% | 67.24% |
| 随机格子 | 2,048 | 72.17% | 70.95% | 70.65% |
| 长楼梯 | 1,163 | 41.01% | 39.38% | 39.47% |
| 长斜坡 | 1,163 | 58.73% | 59.24% | 55.89% |

**独立方向审计**在 GPU 9 运行。重置时和执行 16 步后分别有 1,024、1,023 个配对起点，各覆盖 663 个动作 ID。初次仅靠固定种子重放时，第 16 步没有通过配对的样本。下表全部使用恢复现场后重新运行的同批实验。两组重复基线的单步三项奖励差绝对值均值分别为 0.000011 和 0.000017。

在随机方向上，模型导数与 Newton 三项奖励中心差分的符号一致率分别为 50.30%（1,016 个可判定样本）和 52.27%（1,014 个）。按动作重采样的 95% 区间分别为 [47.26%, 53.37%] 和 [49.15%, 55.32%]。模型导数与模型自身中心差分的平均绝对误差分别为 2.04e−6 和 5.87e−6。

下表“正优于负”比较梯度正负分支的三项奖励，只计超过噪声阈值的样本。其余差值均为正向减无干预，包含全部有效配对。物理奖励包含平滑项，净回报另扣控制代价。

| 已执行步数 | RMS | 正优于负 | 预测三项增量 | Newton 三项增量 | 平滑项增量 | 物理奖励增量 | 当步净收益为正 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.01 | 53.75% (986) | +0.000770 | +0.000097 | −0.000314 | −0.000218 | 37.01% |
| 0 | 0.03 | 53.66% (1,010) | +0.002286 | +0.001030 | −0.001576 | −0.000546 | 29.49% |
| 16 | 0.01 | 64.97% (1,002) | +0.000942 | +0.000328 | −0.000063 | +0.000264 | 59.53% |
| 16 | 0.03 | 64.76% (1,016) | +0.002752 | +0.000281 | −0.000621 | −0.000340 | 43.89% |

| 已执行步数 | RMS | Δ净回报 H=1 | H=8 | H=16 | H=32 及 95% 区间 | H=32 正收益占比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.01 | −0.000326 | −0.002050 | +0.000442 | +0.018206 [+0.000284, +0.036681] | 48.83% |
| 0 | 0.03 | −0.001046 | −0.001788 | −0.001340 | +0.011220 [−0.012324, +0.034564] | 48.14% |
| 16 | 0.01 | +0.000325 | +0.002403 | −0.001102 | −0.003696 [−0.014449, +0.007224] | 47.21% |
| 16 | 0.03 | −0.000333 | −0.000744 | −0.000755 | −0.002438 [−0.011630, +0.006668] | 45.75% |

重置首帧仅修正一次 0.01 时，32 步均值为正，中位数为 −0.000866。第 16 步干预没有复现这项均值增益。步长 0.03 时两个起点的平滑损失都超过三项奖励的实际改善。单步奖励方向、一次干预后的累计回报和持续修正的任务成功率应分别解读。本次只验证一个冻结检查点和两个固定步长。

本机正式结果在 `logs/evaluation/v1.11_5999_reward/`。其中 `comparison.csv` 覆盖所有地形，`step01_vs_baseline.json`、`step03_vs_baseline.json` 和 `direction_ci.json` 记录配对差和区间。可从仓库根目录用 `PYTHONPATH=. python logs/evaluation/v1.11_5999_reward/reproduce.py` 重新汇总。方向审计使用 `logs/triview_v1.11_audit_reward5999b/`，早期未恢复现场的目录不参与汇总。
