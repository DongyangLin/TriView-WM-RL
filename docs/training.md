# TriView 训练与导出

[返回首页](../README.md) · [准备外部资源](setup.md) · [诊断工具](../scripts/diagnostics/README.md)

所有命令从仓库根目录执行。示例使用 Bash，在 `tmux new -s triview` 打开的终端中激活已配置的仿真环境。GPU 编号按空闲情况调整。选择下面一个配置执行即可。

## TriView V1

选 `--architecture v1` 启用运动学世界模型、全身接触、单步绝对残差策略与连续记忆回放。旧命令默认使用 `film`。两种架构分别续训，不相互加载。以下单卡检查覆盖 首轮联合更新、递归动力学、CUDA Graph 和回放审计。请使用新运行名。

```bash
mkdir -p logs/tmux
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --small-terrain --num_envs=16 --max-motions=24 \
  --max_iterations=12 --run_name=v1_smoke --architecture=v1 \
  --buffer_steps=80 --warmup_steps=9 --wm_only_iters=0 --train-correction=none \
  --wm_window=8 --wm_updates=10 --wm_batch=16 --pi_batch=16 --horizon=32 \
  --wm-graph --actor-graph --checkpoint_every=4 --checkpoint_keep=0 --v1-audit \
  2>&1 | tee logs/tmux/v1_smoke.log
```

### v1.16 分层起步、动作响应、沿程跟踪与落脚支撑

[方案](triview_v16_wm_plan.md)中的 S+D+R+C 由 `--architecture=v1 --v16` 同时启用。沿用下方 v1.12 双卡命令，将 `--v12` 替换为 `--v16`，另取新目录和会话名。正式归档参数见本页末尾。仅从相同版本续训，恢复各 rank 的回放、课程及动作响应辨识进度。v1.15 的 493 维任务记忆不能直接作为 v1.16 的 509 维记忆使用。

- 每卡 768 个普通环境按 12 级分层起步。256 个纯 SONIC 环境继续用平地。前 64 步复用每 8 步的 Newton 正负动作对，合并两卡统计量估计动作响应矩阵和关节速度衰减，随后固定。
- 在速度跟踪项内对沿参考方向落后且仍在掉速的情况增加扣分。站立支撑门控使用非侧向承载力，落脚后 40–100 ms 按相邻两帧的承载和足底贴合程度结算一次。新增 16 维历史只在训练侧使用。
- 沿用 v1.15 的单帧 458 维 Actor、29 维残差、四步独立安全头和 H=32。实采与想象均用原生策略。部署包沿用相同接口，保留 v1.16 版本号。

### v1.15 无命令单帧 Actor 与四步安全预测

[方案](triview_v15_wm_plan.md)沿用 v1.14 的外部接触、在线 Critic 和 H=32 完整 BPTT。正式配置沿用下方 v1.12 双卡命令，版本切换为 `--architecture=v1 --v15`，使用新目录和完整版本号，从头训练。命令行保持 `--lr=2e-4`，Actor 自动取余弦调度的 0.5 倍。续训只接收同布局和同学习率系数的 v1.15 检查点。

- 运动与接触只在拟合 WM 时隔离。查看 `wm_sensor_grad_norm`、`wm_dynamics_grad_norm`、`wm_contact_grad_norm` 及各组更新次数。配对冲量梯度仍只更新分组解码器。
- Actor 用 458 维单帧输入，四层 LayerNorm + SiLU，直接输出当前 29 维残差。前 100 轮观察 `actor_lr`、`actor/update_rms`、`time/actor_probe`、`imagined/residual_t31_over_t0` 和 `global/train/*wrist_pitch*`。
- 独立 `safety_q_closed_loop4` 只学 Interaction 与 Stability 的 32 步折扣和，保留原奖励中的参考依赖。看 `time/action_value` 和 `action_value/`。训练实采与 Actor 想象都走原生策略。部署默认评分，可按[评测指南](evaluation.md#v115-四步安全评分)启用严格增益修正。

### v1.14 末子步分组冲量与十帧 Residual Actor

沿用 v1.13 的双卡配置，把版本参数换成 `--architecture=v1 --v14`。首次启动使用独立目录，从头采集。续训只接收同一组表、区域配置和布局的检查点，两个布局分别为 `external_group_impulse_v2` 和 `four_branch_history10`。旧版混合接触、四子步试验和 v1.13 存档不能用于本版续训。

- 主环境与配对分支在 Newton 原始接触点分离自碰撞，只监督外部接触，保存第 4 子步全身 28 组法向冲量。普通回放按各卡非空层等权拟合原始输出，系数 1，另按有效转移数跨卡加权。配对冲量只更新接触解码器，沿用响应系数 0.1，有效对数独立全局归并。
- 默认精解左右脚。切换区域时可用 `--active-contact-regions left_ankle_roll_link right_ankle_roll_link left_knee_link right_knee_link left_wrist_yaw_link right_wrist_yaw_link`。启用的区域共用 67 → 64 → 32 → 1 冲量头。保持原地形任务奖励，手膝接触仍受非期望接触惩罚。
- 重点查看 `wm_all_impulse/` 各层累计分子与计数、`wm_impulse_response/` 的有限动作差分，以及 `audit/last_contact/`。自然回放按普通组与纯 SONIC 分开统计。固定组取本机 `logs/triview_v1.13_speed_final/rank_0/model_5999.pt` 中的 768 个受罚步，从 776 个单脚正例中选出 752 个纯外部样本，只用于审计。部署无组表依赖，推理修正默认关闭。

### v1.13 单个在线 Critic 与价值上界

沿用下方 v1.12 双卡命令，将 `--v12` 换为 `--v13`，运行名改为 `triview_v1.13_b2048_seed42`，tmux 会话名用 `triview_v1_13_b2048_seed42`。从头训练或恢复同版本检查点。

- 保留完整 H=32 反传、γ=0.99 和 256/128 网络。Actor 使用在线 Critic 尾值，只有该读出中的上一动作与上一残差停止梯度。物理状态、地形、控制代价仍可反传。
- 价值上界为当前启用的正奖励权重之和乘控制周期再除以 `1−γ`，当前约为 24。正奖励核须以 1 为上界。只对 Bootstrap 和 λ-return 标签施加上界，保留原始预测及负值。每轮 Actor 更新后固定想象标签（λ=0.95），用 MSE 训练 5 轮，每轮 4 个小批次。
- 无 EMA 目标网络。Newton 标签用于独立审计和传感器动作价值头，不进入 Critic 回归与统计更新。核对 `critic/raw_p99`、`critic/bootstrap_clamp_fraction` 与 `critic_real_mae`。其中 `critic_newton/terminal_mae` 只统计窗口内已结束的真实回报，`critic_newton/continuing_mae` 的标签含有界尾值。结合对应样本数解读。

#### v1.13 计时与加速

- 沿用 `--wm-graph --actor-graph`。WM 将两条响应监督放入独立图，分支按各自的全局有效对数合并梯度。速度积分仍逐步进行，接触、冲量和踝加速度按时间合批，并按首个无效步截断。Actor 闭环仍逐步计算接触。
- 每卡 1,024 个 Actor 起点按 512 分两批，先对第二批反传，再重算第一批。共用全局分母、动作梯度阈值和一次 Adam 更新。相机按相位选行，未刷新时沿用旧特征，相位过度偏斜时回到全批编码。Actor 只对有效前缀的末端价值求导，Critic 保留所有有效步的监督。
- 每 8 轮最多 32 对干预。正负分支在相同随机状态下各重放一次 32 行前向图，复制结果后复用图缓冲。少于 32 对时直接按实际行数计算。变更行数可能改变 SONIC 的数值结果并放大为配对回报方向差异。
- 可选 `--prefetch-motions` 在切换前最多 128 轮由 CPU 进程准备下一批动作，到原定轮次才替换。使用独立随机流，相同种子与默认同步路径的动作序列可能不同。检查点保存实际动作子集供审计还原。
- 双卡训练可加 `--paired-audit-gpus 6 7` 为每个 rank 各指定一张空闲物理卡。仅将配对测评交给独立进程，轻量审计仍在训练进程。指定卡忙、上个任务未完成、没有同期检查点或子进程无法启动时同步执行。检查 `audit/paired_async`、TensorBoard 的 `WMRL/audit/paired_worker_ok` 和 `paired_workers/<轮次>/console.log`。默认同步执行重载和审计。
- 用 `python scripts/diagnostics/training_speed.py logs/<运行名> --iterations 500` 从两个 rank 的连续记录生成 `speed_500.json`，可加 `--wait 4200` 等待日志齐全。墙钟取两卡较大值，累计相邻轮起始间隔和末轮耗时，含训练内存档和同步审计，排除仿真初始化、末轮日志收尾和后台进程退出等待。稳态统计从第 17 轮开始，排除存档、重载、捕图和审计轮。CUDA Event 分项与外层计时有包含关系，不能直接全部相加。

### v1.12 完整反传、末子步法向力和传感器动作价值

按 [v1.12 方案](triview_v12_wm_plan.md) 从头训练。使用独立 tmux 会话 `triview_v1_12_b2048_seed42`，已存在的运行请改用新名字或按原版本续训。`--v10`、`--v11`、`--v12`、`--v13` 互斥。

```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate p-sonic-wm || exit 1
export CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
export PYTORCH_ALLOC_CONF=expandable_segments:True
run_name=triview_v1.12_b2048_seed42
output=/mnt/disk_2/zikunzhuang/triview_logs
set -o pipefail
mkdir -p logs/tmux logs/formal "$output" &&
mkdir "$output/$run_name" &&
ln -sT "$output/$run_name" "logs/$run_name" &&
mkdir "logs/formal/$run_name" &&
ln -sT "../../$run_name/rank_0" "logs/formal/$run_name/rank_0" &&
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --architecture=v1 --v12 --num_envs=1024 --max-motions=2048 --motion_reload_interval=500 \
  --output "$output" --run_name="$run_name" --max_iterations=30000 --seed=42 \
  --buffer_steps=200 --replay_device=device --warmup_steps=9 --wm_only_iters=0 --train-correction=none \
  --wm_window=8 --wm_updates=10 --wm_batch=512 --pi_batch=2048 --horizon=32 \
  --wm-graph --actor-graph --lr=2e-4 --lr_decay_iters=100000 --utd=.4 \
  --event-touchdown --exploration=trajectory --exploration-rho=.95 --action_noise=.1 \
  --real-residual-coef=.01 --flat_identity_coef=.03 --checkpoint_every=500 --checkpoint_keep=0 \
  --stumble_coef=2.0 --response-coef=.1 --response-epsilon=.03 --archive-iterations 500 1000 2000 5000 10000 15000 20000 30000 \
  2>&1 | tee "logs/tmux/$run_name.log"
```

- 完整 H=32 回传，每卡 1,024 个起点在 24 GB 卡上按两批 512 重计算。两批共用全局分母，只更新一次参数。前 100 次有正动作梯度的有效更新标定全局 P99，取这 100 个数的中位数，从下次更新起固定使用。核对 `action_grad/`、`prefix/h{8,16,32}/` 和 `norm/`。
- Critic 先冻结想象及 Newton 标签，然后以 0.01 更新两网共享的输入统计，等价变换首层后做回归。保留 0.95 的想象 λ、0.5 的 Newton 权重和 0.01 的目标网 EMA。Actor 使用净回报和末端目标价值，平地与腰部正则单独计入。
- 新增末子步双足法向冲量解码。动作价值头独立训练，实采绝对值每轮可用时监督，每 8 轮额外采每卡最多 32 对首动作干预。两种标签各自用前 100 个有效批的 RMS 标定。部署默认不修正，修正需单独导出和[测评](evaluation.md)。
- 第 499、999、1499… 轮检查每卡 `audit/ok`、`audit_<轮次>.json` 和 `paired_<轮次>.json`。训练组和纯 SONIC 组的回合数加权结果分别在 `global/train/` 与 `global/sonic/`。核对 `action_value/`、`audit/stumble/`、`audit/paired/gradient/`、`audit/paired/along_gradient/` 和 `audit/paired/action_value/`。恢复时沿用同版本和规模，保留检查点的两网、优化器、统计、回放与随机流，仿真从新回合开始。

### v1.11 分段反传、价值校准与双路径响应

按 [v1.11 方案](triview_v11_wm_plan.md) 从头启动时，沿用下面的 v1.10 双卡配置，将 `--v10` 替换为 `--v11`，运行名用 `triview_v1.11_b2048_seed42`，tmux 会话名用 `triview_v1_11_b2048_seed42`。关键参数如下。

```text
--architecture=v1 --v11 --num_envs=1024 --max-motions=2048
--buffer_steps=200 --replay_device=device --warmup_steps=9 --wm_only_iters=0
--wm_window=8 --wm_updates=10 --wm_batch=512 --pi_batch=2048 --horizon=32
--wm-graph --actor-graph --response-coef=.1 --response-epsilon=.03 --stumble_coef=2.0
```

- 保持 32 步连续闭环。Actor 按全局有效的 8 步段平均，Critic 在整条轨迹计算 λ-return。每轮每卡从近期普通环境抽取 1,024 个 33 行窗口，32 步 Newton 净回报占组合价值损失的 1/3。缓存不足或无有效标签时仅用想象项。单纯超时且无法重建重置前端点的窗口丢弃。目标 Critic 每轮有效价值更新后以 0.01 做一次 EMA，归一化缓冲直接复制。
- `wm_response/` 与 `wm_sensor_response/` 共用一次采集及抽样，独立按全局有效对数归一化。后者对后验和先验等权。两项都使用 `--response-coef`。核对 `wm_dynamics/stumble_*`、`segment/`、`segment_check/`、`critic_newton/`、`critic_real_*` 和 `action_grad/`。前 100 次有效 Actor 更新只标定动作阈值。之后每 100 次按跨卡 P99 的窗口中位数更新阈值，原参数梯度裁剪继续生效。
- 检查点 `runner_version=11` 保存目标 Critic、阈值及其窗口、采样 RNG 和含真实传感器输入的配对缓存。精确续训时保持原超参。导出接口与 v1.10 相同，未启用推理期梯度校正。

### v1.10 深度观测与单步响应

当前主版本为 v1。实验和 TensorBoard 使用完整的 `v1.10`，例如 `triview_v1.10_b2048_seed42`。tmux 会话使用 `triview_v1_10_b2048_seed42`。命令行保留 `--v10`，检查点保留 `runner_version=10`。

按 [v1.10 方案](triview_v10_wm_plan.md) 从头训练时，在下方 v1.9 正式双卡命令中使用新的运行名，并替换对应参数为 `--architecture=v1 --v10 --num_envs=1024 --max-motions=2048 --wm_batch=512 --pi_batch=2048 --replay_device=device`。保留每轮 10 次 WM 更新、8 步窗口、H=32、两张 CUDA Graph、每卡 25% 纯 SONIC 和 500 轮审计。去掉 `--v10` 仍走 v1.9。续训与导出按检查点版本恢复。

- 主实验默认 `--response-coef=.1 --response-epsilon=.03`。仅对齐深度的对照组用 `--response-coef=0`，不建训练分支。保持种子、采集量、动作库和评测清单一致。
- 相机每两个控制步采一帧。36 × 64 光轴深度经过自遮挡、噪声、模糊和中心下半幅裁剪，按 2.5 m 归一化，零值保留。32 帧缓存按每回合延迟选取 10 帧。Actor 和 RSSM 共享 96 维 CNN 特征。回放用独立帧环保存重滤前缀，深度只监督新帧，结合 `depth_samples_*` 解读误差。
- 每卡每 8 个实采控制步抽 16 个纯 SONIC 和 48 个常规起点。在独立 128 槽 Newton 场景执行两份中心动作和正负扰动。首次采样比较 0.01、0.03、0.05，按选定幅度跨卡固定三组 RMS。每卡缓存 1024 对，每次更新抽 2 + 6 对。响应梯度在主图回放后按全局有效对数合入动力学主干和增量头。用 `pairs/` 检查中心误差和拒绝率，用 `wm_response/` 检查有效数、损失和审计时的梯度范数比与余弦。
- 动作库重载保留同一地形下独立于参考的配对状态。续训恢复采样相位、独立 RNG、标定值和缓存，切断重置前后的主回放。地形指纹不一致时拒绝混用。
- 导出控制器额外缓存 32 张处理后的图像。调用方传入米制 `[B,36,64]` 原图，参考命令后追加 `fresh[B]` 布尔值和 `delay[B]` 浮点帧延迟。重置时提供首帧，延迟在回合内固定。控制器自行裁剪、归一化、选择历史，不添加仿真噪声。部署无需 Newton、动力学标签或额外速度真值。

### v1.9 显式动力学

新 V1 运行采用[显式动力学方案](triview_v8_dynamics_plan.md)。V4 至 V8 仍按原版本续训、评测和导出。v1.9 从头开始，每个环境先采 9 步，直接计入第 0 轮，随后每轮交替采集 2、3 步。每轮先更新 WM 10 次，再更新 Actor、Critic。首次更新前只有 9 帧，SONIC 用首帧左填充，RSSM 只重滤实际可用的连续历史。H=32 使用动作库缓存构造未来参考。

- 训练时，独立的 474→1024→1024→1024 主干接收当前状态、上次和当前执行动作、DR、躯干高度扫描与双足接触几何。35 维速度增量按 Newton 子步积分，另预测全身接触与踝加速度。用 8 步递归积分后的根位置、姿态、关节角及关节速度监督，按有效转移和 70 个误差通道归一。感知与动力学分别做全局样本加权和梯度裁剪。
- Actor 每步执行后单独推进感知记忆，下一次决策使用预测状态生成的本体和深度。导出保留感知与策略，训练时的特权输入不进入部署接口。

- 每卡固定环境编号 0、4、8、… 为纯 SONIC，2048 个环境中占 512 个。绑定平地第 0 级，关闭课程、残差与动作探索。其余 1536 个环境沿用完整地形、课程和探索。两组共用动作库和域随机化，动作重载和续训保持分组。
- WM 在每个本地批次中分层抽取约 25% 的纯 SONIC 窗口。有效转移数会受回合长度影响。Actor 仍从两组有效历史均匀采样想象起点。
- 默认在第 499、999、1499… 轮更新完成后自动写入每卡的 `audit_<轮次>.json` 与 TensorBoard。无需额外指定 `--v1-audit-every`，验收数据只用于观察。回放不足 32 行时跳过长时域审计。四档策略评测在完整重置边界执行，首选与 500 轮动作重载对齐，评测轨迹不写入回放。

### 单步残差、回放记忆与递归监督

- v1.9 Actor 输入为 93 维本体、29 维当前 SONIC 动作、64 维命令编码和 RSSM 的 192 维 h、48 维 z。网络宽度为 426 → 256 → 256 → 29。v1.10 额外拼接 96 维共享视觉特征，输入宽度为 522。每步执行当前基础动作加绝对残差。没有显式残差历史、硬限幅、Nominal Head、尾帧一致性或内层校正。正常训练组按环境加入 AR(1) 探索，默认 σ=0.1、ρ=0.95。想象、评测和部署关闭探索。
- 实采在观测前保存 FP32 的 `rssm_h_in` 和更新序号 `wm_update_id`，用实际执行动作推进。回放按环境和连续回合从缓存状态重滤最多 32 步。WM 仅对最近 9 个历史转移保留梯度。SONIC 单独取 10 帧。重置和物理断点清空相应环境的在线记忆。续训恢复旧回放和更新序号，新仿真环境从零记忆开始。
- WM 默认监督 8 步。递归分支从真实起点和首步后验转移出发，用实际执行动作、重建本体和预测躯干位姿下的地形深度重新估计后验。第 2 至 8 步的解码与重建损失乘 0.25，分母沿用窗口内全部有效转移数。v1.11 及更早版本保留即时奖励头监督。Actor 在 32 步闭环想象中逐步重规划，保留末端 Critic Bootstrap。
- 新运行默认 `--forecast-steps=1 --nominal-coef=0 --chunk-consistency=0`。单步模式拒绝非零辅助权重。V4 至 V8 按原架构和回放格式续训、评测与导出。显式指定多步仍按历史方案运行。不要复制下方旧实验的五步选项来启动 v1.9。

### 闭环控制代价与正则

- v1.8 至 v1.10 沿用参数名 `--real-residual-coef`，默认 0.01。每步想象奖励为 `R_physical - 0.01 * residual.square().sum(-1)`。Actor 和 Critic 共用此奖励，不再叠加独立残差能量损失。查看 `imagined/physical_reward` 与 `imagined/control_cost`。WM 奖励头继续拟合原始物理奖励，Upper Waist 正则不变。V7 的旧参数值 0.25 仅用于旧版独立能量损失。
- `--flat_identity_coef=.03` 只在有效且局部高度扫描平坦的步上平均残差平方和。没有平坦样本时损失和梯度均为零。结合 `actor_flat_identity_cost` 和 `actor_flat_fraction` 观察。
- 多卡更新分别按有效起点数、有效步数及有效平坦步数合并损失。日志仍逐 rank 记录。

<a id="v9-正式双卡命令"></a>

### v1.9 正式双卡命令

在新的命名 tmux 会话内执行。每卡 2048 个环境、2048 条动作和 1024 个 WM 窗口，全局 4096 个 Actor 起点，默认保留全部检查点。本机 24 GB 卡使用 CPU 存放完整 200 步回放。每卡 2048 个 Actor 起点分两批重计算，共用一张 1024 起点的图。按有效起点、有效步和平坦步分别加权，同一轮只执行一次 Actor 优化器更新。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
export PYTORCH_ALLOC_CONF=expandable_segments:True
run_name=tv1_v9_main_seed42
output=/mnt/disk_2/zikunzhuang/triview_logs
set -o pipefail
mkdir -p logs/tmux "$output" &&
mkdir "$output/$run_name" &&
ln -sT "$output/$run_name" "logs/$run_name" &&
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --architecture=v1 --num_envs=2048 --max-motions=2048 --motion_reload_interval=500 \
  --output "$output" --run_name="$run_name" --max_iterations=30000 --seed=42 \
  --buffer_steps=200 --replay_device=cpu --warmup_steps=9 --wm_only_iters=0 --train-correction=none \
  --wm_window=8 --wm_updates=10 --wm_batch=1024 --pi_batch=4096 --horizon=32 \
  --wm-graph --actor-graph --lr=2e-4 --lr_decay_iters=100000 --utd=.4 \
  --event-touchdown --exploration=trajectory --exploration-rho=.95 --action_noise=.1 \
  --real-residual-coef=.01 --flat_identity_coef=.03 --checkpoint_every=500 --checkpoint_keep=0 \
  --archive-iterations 500 1000 2000 5000 10000 15000 20000 30000 \
  2>&1 | tee "logs/tmux/$run_name.log"
```

### 历史二次残差对照

版本 4 的检查点在续训、评测和导出时自动恢复二次头。复现实验时显式加 `--residual-head=quadratic`，使用残差一致性。以下三组均使用 `--action_noise=0.1 --train-correction=none`。仅二次头支持物理校正对照和系数连续性、加速度损失。

| 组别 | 采集与限幅参数 |
|---|---|
| A 原基线 | `--exploration=action --residual-limit=.2 --residual-step-limit=.08` |
| B 仅限步长 | `--exploration=trajectory --exploration-rho=.95 --residual-limit=0 --residual-step-limit=.08` |
| C 无轨迹限幅 | `--exploration=trajectory --exploration-rho=.95 --residual-limit=0 --residual-step-limit=0` |

两项限幅单独设为 0 即可关闭。Actor 输入独立使用正数 `--residual-normalization-scale=.2 --step-normalization-scale=.08`。缺少探索配置的早期检查点按原始限幅恢复归一化和独立动作噪声。普通续训保留检查点的探索方式、相关系数和轨迹配置，禁止借校正分支改变这些参数。

Newton 采集为每个环境、每个关节维护从零开始的 AR(1) 偏移 e。轨迹模式下 `action_noise` 表示平稳偏移标准差。将 `N × (e_t − e_{t-1})` 加至速度系数，加速度系数保持原值，再按启用的限制投影，执行首帧。默认参数下，投影前首帧偏移差的平稳标准差约 0.0316。无限幅且确定性系数为零时，累计扰动等于偏移之差。步长投影或策略反馈可能改变该关系。回合边界、无效转移、动作重载及仿真重建都会清空相应偏移。回放保留确定性提案与实际执行控制。想象、评测和导出均无探索。

### 采集指标

每个 rank 的 `iterations.jsonl` 和 TensorBoard 的 `WMRL/` 下记录以下指标。

- v1.9 的 `wm_dynamics/` 记录积分状态损失、接触与踝加速度损失、速度及增量 MAE 和丢弃的步数。`wm_sensor_grad_norm` 与 `wm_dynamics_grad_norm` 是分别裁剪前的梯度范数。
- `audit/integration/` 比较两种积分系数的真值速度回放。`audit/fixed/` 复用实采动作，分纯 SONIC、正常组平地和障碍。固定动作在实采提前结束时停下，纯 SONIC 闭环独立预测终止。两者均比较回报、终止、足部接触和状态误差。
- `audit/paired/` 与 `paired_<轮次>.json` 在完整地形组比较 0、0.25、0.5、1 倍残差。对同一批四档均有效的起点，报告折扣物理回报相对纯 SONIC 的变化。任一侧变化绝对值 ≤0.001 单列，其余计入逐起点符号一致率 `sign_agreement`。两侧平均收益差均超过这一阈值时，`mean_sign_agreement` 指示平均收益方向是否一致。另列 WM 尾值、控制代价、Newton 跌倒、跟踪和残差。独立 `--v1-eval` 使用所有评测环境。
- V8、v1.9 用 `global/train/` 判断正常训练组表现，用 `global/sonic/` 对照纯 SONIC。两组分别记录 `episodes`、`success`、`fall`、`episode_return`、`reward` 和 `residual_abs`。回合指标按结束回合数加权，无结束回合时省略。去掉 `global/` 可看单卡结果。
- `wm_sonic_fraction` 为纯 SONIC 采样比例。`wm_sonic/` 与 `wm_train/` 分别记录递归本体、基座线速度、深度 MAE 和有效样本数，`prior_reward_mae` 为三个奖励预测分组的平均绝对误差。
- `audit/sonic/h8`、`h16`、`h32` 使用相同实采起点，重滤后由预测观测逐步重算冻结的 SONIC。比较 γ=0.99 的折扣物理回报，不加 Critic 估值。提前失败保留在回报与终止率中，正常超时不算失败。外部截断和无效预测分别计入 `incomplete`、`rejected`。根位置及足部位置距离（米）、基座线速度 MAE（米/秒）只统计两侧均到达的端点，检查 `samples` 和 `endpoints` 后再比较误差。
- `Residual/FlatMean`、`FlatP95`、`FlatP99` 和对应的 `Rough` 项按本轮有效转移的执行残差绝对值逐关节统计。`Proposal/` 同步记录探索前策略输出。分组使用 Flat Identity 的局部高度方差判据，忽略无有效射线的样本。分组样本数为转移数，空组省略均值和分位数。
- `real/amplitude_over_0_2` 和 `real/step_over_0_08` 始终相对旧边界统计。`real/amplitude_saturation` 和 `real/step_saturation` 仅在相应硬约束启用时记录。`trajectory/projection_ratio` 衡量探索前整段轨迹触及启用边界的关节比例。`collection/exploration_abs` 记录实际执行与确定性残差的平均绝对差。

- `rssm/history_length` 和 `rssm/anchor_age` 分别为重滤步数和采样时距锚点的 WM 更新次数。审计时 `rssm/*_recovery_mae` 比较中段起点的 32 步重滤与最长可用连续前缀。完整报告同时列出靠近重置的起点以及 K=0、9、32 的结果和样本数。
- `wm_recursive/` 和 `wm_prior/` 在同一动作序列上对比本体、线速度、深度和位姿漂移。`depth_mae` 比较解码深度，`projected_depth_mae` 比较相机重投影深度。第 16、32 步仅做回放审计。
- 递归状态异常会从当前步截断该环境的递归监督。若生成下一观测时出错，保留已完成的转移，从下一步截断。`wm_recursive/nonfinite_or_invalid`、`invalid_depth` 和 `dropped_transitions` 分别统计状态或本体异常、深度反馈异常和被排除的递归监督步数。原 WM 监督及多卡归一化继续使用真实回放有效步数。
- `actor_wm_return`、`actor_bootstrap_return`、`actor_effective_horizon` 分解想象回报。结合 `imagined/residual_abs_t{0,8,16,31}`、裁剪前的 `actor_grad_norm` 与 `actor_first_grad_norm` 观察残差和梯度。V7 的 `global/success`、`global/fall`、`global/flat_success` 按跨卡结束回合数汇总，保留 `real/` 下的局部统计。

### 回放、评测和导出

正式的 20,758 回合固定清单见[测评](evaluation.md)。下方 `--v1-eval` 用于同初态训练诊断。

```bash
run=logs/triview/v1_smoke
python -m scripts.diagnostics.audit_v1 "$run/model_11.pt" --small-terrain --report "$run/offline.json"
python scripts/export.py "$run/model_11.pt" "$run/controller.pt2"
python -m scripts.diagnostics.benchmark_v1 "$run/controller.pt2" --graph
python -u scripts/rsl_rl/train.py \
  --architecture=v1 --headless --viz none --small-terrain --num_envs=16 --max-motions=24 \
  --run_name=v1_eval --buffer_steps=80 --warmup_steps=64 --wm_batch=16 --pi_batch=16 \
  --v1-eval "$run/model_11.pt" --eval-steps=1000 \
  2>&1 | tee logs/tmux/v1_eval.log
```

- 在线审计写入 `v1_audit.json`。离线审计需相同的网格、模型和动作缓存。用 `python -m scripts.diagnostics.audit_graph` 的 `--mode wm` 或 `--mode actor` 比较 Eager 与 CUDA Graph 的损失、梯度。
- V7 定期和离线审计优先选取回放中段，尽量预留 32 步历史和 32 步预测窗口。`audit/wm/cold_start/` 直接使用当前行缓存，`audit/wm/refiltered/` 用当前参数重滤最多 32 步。两组共用起点、动作、标签与观测噪声。比较误差时核对 `history_length`、`full_history_samples` 和各时距的 `prior/samples_*`、`recursive/samples_*`。回合断点可能缩短历史或预测窗口。
- 评测固定随机种子和首帧起点，逐一核对初态、物理参数、参考和场景。分别运行冻结基座、无校正策略，记录首回合有效前缀。按地形和支撑脚数分桶，结果见 `logs/triview/v1_eval/v1_eval.json`。短于回合的截断样本单列为 `censored`。
- 物理校正仅适用于旧二次头。扩展消融可在评测命令中加 `--eval-modes base none film --eval-film-checkpoint <旧版检查点>`。保留 `none` 作为配对基准。配对统计同时提供所有有效前缀的 `paired_gain` 和双方均有完整结局的 `complete_gain`。
- V1 仅导出无校正策略。重载后逐帧核对动作、缓存和重置。GPU 加载示例见 [benchmark_v1.py](../scripts/diagnostics/benchmark_v1.py)。去掉 `--graph` 可测普通调用。
- 部署批量为 1。依次输入缓存 `(h, z, history, previous_base, last_residual)`、上一实际动作、重置标志、64 维本体、展平的 144 维深度（米）、10×64 参考命令。首次缓存清零，重置置真。返回 `(action, h, z, history, base, confirmed_residual)`，下一周期沿用输出的 `[1:6]`，实际动作由执行端反馈。
- 旧 V1 检查点可以重新导出。旧部署端需去掉有效掩码输入和梯度、回退输出。无需输入速度真值。下方历史验证中的预测校正及其消融仅供追溯。

### 2026-12-19 单卡验证记录

环境为 `p-sonic-wm`、RTX 4090、FP32、seed 42、小地形、v9/train 抽取的 24 个动作和 16 个环境。运行名对应 `logs/triview/<运行名>/`，参数见 `launches.jsonl`，控制台见 `logs/tmux/<运行名>.log`。训练用同名 tmux 会话。除续训外均从冻结 SONIC 和新优化器开始。没有进行长训。

| 运行名 | 配置和结果 |
| --- | --- |
| `tv1_check01` | GPU 0，H=4，关闭两种图，第 0 轮开启校正，完成 1 轮 |
| `tv1_graph01` | GPU 0，H=4，图预热遇到未使用的基础动作预测头参数，首轮中止。修复后仅在真实回放监督中对该头反传 |
| `tv1_graph02`、`tv1_eval01` | GPU 0，H=4，分阶段完成 3 轮，`model_2.pt` 四组各运行 32 步，回合尚未结束 |
| `tv1_h32` | GPU 0，上述四轮检查，含探索后约束。共 1184 个转移，冻结权重未变，保存 `model_3.pt` 和 `controller.pt2` |
| `tv1_resume` | GPU 1，从 `tv1_h32/model_3.pt` 恢复模型、优化器、回放、课程和参考缓存，目标总轮数 5，保存 `model_4.pt`。仿真器重新开局，回放回合编号分开 |
| `tv1_eval_h32` | GPU 0，载入 `tv1_h32/model_3.pt`，每组最多 1000 步，评测不做外层想象 |
| `tv1_controls` | GPU 0，使用同一 V1 检查点及旧版 `sim_resume_check/model_1.pt`，比较无校正、FiLM、独立逐帧校正、保持基础动作、预测校正 |
| `tv1_paircheck` | GPU 1，七种模式分别运行 3 步，含奖励记忆的初态检查全部通过 |

**重建和监督**　以下取 `tv1_h32/offline.json` 的 16 个起点，真值列只衡量 50 Hz 离散积分和 FK，先验列同时包含模型误差。单位依次为根位置 mm、姿态 rad、足位置 mm。奖励误差为真值重建后的加权单步 MAE。

| 步数 | 真值积分 | WM 先验 | 跟踪 | 交互 |
| ---: | --- | --- | ---: | ---: |
| 1 | 1.22 / 0.0197 / 12.90 | 17.12 / 0.0569 / 264.38 | 0.000369 | 0.000296 |
| 5 | 2.43 / 0.0136 / 8.80 | 90.32 / 0.1839 / 248.92 | 0.000226 | 0.000325 |
| 8 | 2.42 / 0.0132 / 8.10 | 128.64 / 0.2142 / 218.63 | 0.000223 | 0.000329 |
| 32 | 5.37 / 0.0159 / 11.13 | 409.27 / 0.5726 / 477.24 | 0.000231 | 0.000833 |

四个时点稳定性和平滑性 MAE 均小于 2e-9，失败判定无分歧，样本未覆盖实际失败。四组奖励总和最大偏差 5.96e-8。14 个碰撞刚体共 66304 个子步，合力和法向力对账最大偏差为 0.00061 N 和 0.00073 N。回放中双脚末子步法向力最大偏差 0.00018 N，接触事件无分歧。50 Hz 差分与仿真脚踝加速度 MAE 为 91.92 rad/s²，因此保留独立辅助头。末轮先验第 5 步线速度、深度、三组奖励 MAE 分别为 0.402 m/s、0.448 m、0.0459。未来第 4 步基础动作预测和保持基线 MAE 为 0.5043 和 0.5054。

**梯度**　离线全 58 维余弦相似度 0.268，速度块 0.284，加速度块 0.230，有效维度符号一致率 59.3%。预测梯度更新后，模型内物理回报均值增加 1.56e-5，11/16 改善，无裁剪或回退。WM 水平速度与原参考速度门控有 9/16 不同。随机方向中心差分（步长 0.002）MAE 为物理 0.00566、预测 5.87e-6。16 次均未触发监测的接触或低速门控切换、饱和及掩码边界。物理路径保留硬事件的替代梯度，网格高度梯度只在固定命中且法向分量 `|nz| > 0.35` 时有效，相机查询停止梯度。物理有限差分仍有偏差，边界样本也需补充。

**Newton 配对首回合**　每组各 1 个无效回合、0 个截断回合。成功为到达片段末尾或时限且没有任务失败。平均奖励按有效步计算。配对变化为 16 个起点相对无校正的累计奖励差均值，包含无效回合的有效前缀。跟踪为根部 XY 距离，滑脚为加权代价，碰撞为非脚部接触步占比。按地形和接触类型的统计见 `tv1_eval_h32/v1_eval.json`。

| 模式 | 有效步 | 成功 / 跌倒 | 平均奖励 | 配对变化 | 跟踪 m | 滑脚 | 碰撞 | 动作变化率 | 关节 jerk | 力矩变化率 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SONIC | 5423 | 12 / 2 | 0.1530 | — | 0.395 | 0.0086 | 11.6% | 44.0 | 10047 | 793 |
| none | 5535 | 11 / 4 | 0.1363 | 0 | 0.465 | 0.0102 | 20.9% | 51.6 | 12210 | 938 |
| physical | 5254 | 10 / 5 | 0.1307 | −4.22 | 0.466 | 0.0106 | 21.6% | 56.0 | 13142 | 1008 |
| predicted | 5175 | 10 / 5 | 0.1341 | −3.79 | 0.486 | 0.0100 | 22.2% | 55.5 | 13275 | 1009 |

**扩展消融**　另一次启动的结果见 `tv1_controls/v1_eval.json`。同一随机种子下，无校正的结果也有变化，因此只在各次运行内部做配对。完整配对仅统计两边都已正常结束或失败的起点。历史 FiLM 来自另一个短训检查点，训练轮数与结构都不同。

| 模式 | 有效步 | 成功 / 跌倒 | 平均奖励 | 完整配对数 | 完整配对累计奖励差 |
| --- | ---: | --- | ---: | ---: | ---: |
| none | 5166 | 10 / 5 | 0.1325 | 15 | +0.00 |
| film | 5680 | 12 / 3 | 0.1511 | 15 | +11.09 |
| independent | 5659 | 12 / 3 | 0.1349 | 15 | +5.30 |
| hold | 5345 | 11 / 4 | 0.1335 | 15 | +1.93 |
| predicted | 5335 | 11 / 3 | 0.1261 | 15 | -0.74 |

**开销和限制**　H=32 开启物理校正后首次捕图轮约 32.79 s，末轮 2.54 s，PyTorch 峰值分配约 370 MiB。独立 H=4 审计中，4 批 WM 和 2 批 Actor 的 Eager 与 CUDA Graph 损失和梯度差为零。导出控制器批量 1，预热 50 次，合成输入同步测量 500 次。普通调用 P50/P95/P99 为 21.25/21.83/23.57 ms，全部超出 20 ms。CUDA Graph 为 1.64/1.76/1.76 ms，无超时。未计传感器和执行器 I/O。用首个环境的 74 帧 Newton 传感器与执行反馈连续驱动 Eager 和重载控制器，各自独立更新缓存。动作、缓存和校正梯度最大偏差为零，未回退。

短训结果尚未显示稳定校正收益。上述误差为观测值，任务容差待标定。完整训练、多种子、独立测试集和未见地形、独立训练的逐帧残差策略及目标设备端到端时延均待验证。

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

- 正式 TensorBoard 用 `tensorboard --logdir logs/formal`，默认只展示每个主实验的 `rank_0`。双卡主实验在 `logs/formal/<运行名>/` 下只建一个 `rank_0` 软链接，指向 `../../<运行名>/rank_0`。续训复用同一入口，短测、诊断和独立对照分支默认跳过看板目录及链接的创建。
- 各卡的事件、`iterations.jsonl`、`launches.jsonl` 和检查点仍保存在 `logs/<运行名>/rank_0/` 和 `logs/<运行名>/rank_1/`。续训和逐卡诊断使用原始运行目录。
- 续训时保持架构、奖励、批量、训练阶段和卡数不变，在原命令中加入 `--resume logs/triview/split_wrench`，并更换控制台日志名。入口会选择两卡都保存过的最新轮次。`--max_iterations` 是包含已训练部分的总轮数。
- 更新训练配置前先核对 `launches.jsonl`。分支实验应使用新运行名。涉及检查点结构变更时使用对应的显式迁移参数。

## 导出部署控制器

```bash
python scripts/export.py logs/triview/smoke/model_0.pt logs/triview/smoke/controller.pt2
```

双卡运行可用 `rank_0/model_<轮次>.pt`。导出脚本校验冻结权重、重新加载产物并逐步对照推理结果。输出路径必须尚不存在。若显示 `feedback=False`，表示该检查点尚未进入联合 FiLM 阶段。

控制器批量为 1，输入依次为上一步的递归记忆、隐变量、SONIC 历史、实际执行的 29 维动作、重置标志、当前 64 维本体观测、展平的 9×16 深度（米）和 10×64 参考命令。输出为本步动作和更新后的三项记忆。接口样例见 [export.py](../scripts/export.py) 中的 `example`。

## 2026-12-19 V1 历史物理校正基线 tv1_main_seed42

GPU 8、9 各 1024 环境，Full Terrain。冻结 SONIC，重新初始化 WM、Actor、Critic 和优化器。训练在同名 tmux 会话运行。输出目录保存源码快照、控制台日志和各 rank 的事件与检查点。复跑请更换运行名和日志位置。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --architecture=v1 --residual-head=quadratic --num_envs=1024 --max-motions=1024 --motion_reload_interval=500 \
  --output /mnt/disk_2/zikunzhuang/triview_logs --run_name=tv1_main_seed42 --max_iterations=30000 --seed=42 \
  --buffer_steps=200 --wm_only_iters=300 --exploration=action --train-correction=physical --correction-delay=200 --wm_window=8 --wm_updates=8 \
  --wm_batch=1024 --pi_batch=2048 --horizon=32 --wm-graph --actor-graph \
  --lr=2e-4 --lr_decay_iters=100000 --utd=.4 --forecast-steps=5 --action-chunk \
  --event-touchdown --residual-limit=.2 --residual-step-limit=.08 --correction-lr=.1 --max-update=.02 \
  --nominal-coef=1 --continuity-coef=.0001 --acceleration-coef=.0000001 --real-residual-coef=.25 \
  --checkpoint_every=500 --checkpoint_keep=6 --v1-audit-every=500 \
  --archive-iterations 500 1000 2000 5000 10000 15000 20000 30000 \
  2>&1 | tee /mnt/disk_2/zikunzhuang/triview_logs/tv1_main_seed42/console.log
```

每个 rank 的 `iterations.jsonl` 与 TensorBoard 的 `WMRL/` 记录本地指标。WM 指标取最后一次更新，接触精度按区域统计。基础动作预测改善率以保持当前动作为基准。实采统计包含探索，`trajectory/projection_ratio` 表示校正后曲线触及幅值或步长约束的关节比例。成功、跌倒率仅统计有效结束回合，缺样时不写比例。关节 jerk 和力矩变化率排除跨重置差分。

首轮和每 500 轮写入 `audit_<轮次>.json`，标量同步写入 `audit/`。有限差分相对误差以方向导数绝对值之和为分母。真实闭环评测与回放审计分开。每卡保留最近 6 个检查点，指定轮次在 `milestones/` 下额外保留硬链接。计划在里程碑用同一检查点对照 base、none、physical、predicted。

### 2026-12-19 第 500 轮显存修复与续训

`tv1_main_seed42` 首次进入物理校正阶段时，rank 0 在捕获完整 H=32 的 Actor 前向图结束时发生 CUDA OOM。修复后外层闭环用 Eager，五步物理目标的前向与反向各捕获一次，按决策复用。采集和想象批量相同时共享这组图。WM 图及提案阶段的 Actor 图保持不变。

GPU 8、9 沿用上文命令和同名 tmux 会话，增加 `--resume /mnt/disk_2/zikunzhuang/triview_logs/tv1_main_seed42`，控制台日志改为 `resume_500.log`，修复快照为 `source_resume_500.tar.gz`。两卡从各自的 `model_499.pt` 恢复模型、优化器、回放和课程，仿真重新开局。第 500、501 轮两卡均完成 8 次 WM 更新和 Actor 更新，无梯度回退或数值重置。第 501 轮约 5.24 秒，物理阶段的实际吞吐低于提案阶段。

## 2026-12-19 V1 无校正分支 tv1_none_seed42

原实验停在第 999 轮。新分支从各 rank 的第 499 轮检查点恢复，第 500 轮起继续训练到总计 30000 轮。沿用 WM、奖励头监督、外层 H=32 物理回报、轨迹一致性、优化器、回放和课程。仿真重新初始化。在线指标仅供观察，比较两种训练方式时应固定 Newton 初态，分别用两份检查点的 `none` 策略评测。

```bash
mkdir -p /mnt/disk_2/zikunzhuang/triview_logs/tv1_none_seed42
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --architecture=v1 --residual-head=quadratic --num_envs=1024 --max-motions=1024 --motion_reload_interval=500 \
  --output /mnt/disk_2/zikunzhuang/triview_logs --run_name=tv1_none_seed42 --max_iterations=30000 --seed=42 \
  --resume '/mnt/disk_2/zikunzhuang/triview_logs/tv1_main_seed42/rank_{rank}/model_499.pt' \
  --fork-train-correction --train-correction=none --exploration=action \
  --buffer_steps=200 --wm_only_iters=300 --correction-delay=200 --wm_window=8 --wm_updates=8 \
  --wm_batch=1024 --pi_batch=2048 --horizon=32 --wm-graph --actor-graph \
  --lr=2e-4 --lr_decay_iters=100000 --utd=.4 --forecast-steps=5 --action-chunk \
  --event-touchdown --residual-limit=.2 --residual-step-limit=.08 --correction-lr=.1 --max-update=.02 \
  --nominal-coef=1 --continuity-coef=.0001 --acceleration-coef=.0000001 --real-residual-coef=.25 \
  --checkpoint_every=500 --checkpoint_keep=6 --v1-audit-every=500 \
  --archive-iterations 500 1000 2000 5000 10000 15000 20000 30000 \
  2>&1 | tee /mnt/disk_2/zikunzhuang/triview_logs/tv1_none_seed42/console.log
```

普通续训继承已保存的模式，旧版 V1 视为 `physical`。仅首次切换模式时使用 `--fork-train-correction`、显式目标模式和空的输出目录。后续恢复本分支时删去分支标志，将 `--resume` 改为本分支目录并另存控制台日志。每个 rank 的 `launches.jsonl` 记录来源路径、原模式、目标模式和起始轮次。无校正阶段只做重建审计，物理校正阶段额外做物理梯度有限差分检查。

启动核验通过。两卡从第 500 轮恢复，训练配置与原分支仅差 `train_correction=none`。WM 和 Actor 均启用 CUDA Graph，内层物理图关闭。排除第 500 轮动作重载和首次捕获后，第 501–510 轮两卡的 `seconds` 均值分别为 0.997 和 1.000 秒，旧分支同期均约 5.24 秒。新分支该窗口每轮完成 8 次 WM 更新及 Actor 更新，无非有限标量或数值重置。短窗口只用于确认运行与速度。

## 2026-12-20 V1 轨迹探索 B、C 双卡对照

两组独立从第 0 轮开始，冻结同一 SONIC 基座，每组 2048 个环境，目标各 30000 轮。探索偏移标准差 0.1、相关系数 0.95，均关闭残差幅值限制和训练校正。每组输出目录保存源码快照和各 rank 的日志。复跑时使用新的运行名与对应日志路径。

| tmux 会话 | GPU | 残差步长上限 |
|---|---|---|
| `tv1_traj_b_seed42` | 8、9 | 0.08 |
| `tv1_traj_c_seed42` | 6、7 | 无 |

B 组启动命令如下。C 组在另一会话执行相同命令，将 `CUDA_VISIBLE_DEVICES` 设为 `6,7`，将 `--residual-step-limit` 设为 `0`，将运行名和路径中的 `tv1_traj_b_seed42` 全部替换为 `tv1_traj_c_seed42`。

```bash
mkdir -p /mnt/disk_2/zikunzhuang/triview_logs/tv1_traj_b_seed42
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --architecture=v1 --residual-head=quadratic --num_envs=1024 --max-motions=1024 --motion_reload_interval=500 \
  --output /mnt/disk_2/zikunzhuang/triview_logs --run_name=tv1_traj_b_seed42 --max_iterations=30000 --seed=42 \
  --buffer_steps=200 --wm_only_iters=300 --train-correction=none --wm_window=8 --wm_updates=8 \
  --wm_batch=1024 --pi_batch=2048 --horizon=32 --wm-graph --actor-graph \
  --lr=2e-4 --lr_decay_iters=100000 --utd=.4 --forecast-steps=5 --action-chunk \
  --event-touchdown --exploration=trajectory --exploration-rho=.95 --action_noise=.1 \
  --residual-limit=0 --residual-step-limit=.08 \
  --nominal-coef=1 --continuity-coef=.0001 --acceleration-coef=.0000001 --real-residual-coef=.25 \
  --checkpoint_every=500 --checkpoint_keep=6 --v1-audit-every=500 \
  --archive-iterations 500 1000 2000 5000 10000 15000 20000 30000 \
  2>&1 | tee /mnt/disk_2/zikunzhuang/triview_logs/tv1_traj_b_seed42/console.log
```

## 2026-12-20 V1 绝对残差短测

B、C 由用户因训练坍塌停训，保留二次头检查点。新实验采用本文开头的单卡检查命令，使用训练动作库 `.local/motion_library_v9/train`、seed 42、16 环境、N=5、H=32、4 轮、预热 1 轮。两个独立 tmux 会话均从零初始化 WM、Actor、Critic 和优化器，未续训。输出根为 `/mnt/disk_2/zikunzhuang/triview_logs`，控制台记录在 `logs/tmux/<run_name>.log`。第一次尝试因单卡目录已有控制台文件而在初始化前退出，以下记录为分离日志后的成功运行。

| 运行名及会话 | GPU | `--consistency-target` | 首次 Actor 更新的尾帧梯度范数 | 第 3 轮尾帧梯度范数 |
|---|---|---|---:|---:|
| `tv1_abs_action_check` | 6 | action | 0.000623 | 0.000215 |
| `tv1_abs_residual_check` | 7 | residual | 0 | 0.00000733 |

两组均完成 3 次 Actor 更新，WM 和 Actor 图已启用，无数值重置。第 3 轮检查点的第 2 至 5 帧权重均已离开零初始化，两个导出控制器均通过重载验证。短测只验证梯度路径与执行，不判断长期稳定性或两种目标的优劣。

## 2026-12-20 V1 绝对残差正式对照

两组使用相同的冻结 SONIC 基座，WM、Actor、Critic、回放及优化器从零初始化。训练动作库为 `.local/motion_library_v9/train`，每组全地形 2 × 1024 环境，seed 42，目标 30000 轮。输出目录下有相同的源码快照，仓库内通过 `logs/<运行名>` 访问，正式 TensorBoard 读取 `logs/formal/`。

| 运行名及 tmux 会话 | GPU | 一致性目标 |
|---|---|---|
| `tv1_abs_action_seed42` | 6、7 | 最终动作 |
| `tv1_abs_residual_seed42` | 4、5 | 绝对残差 |

以下为 action 组命令。residual 组将 GPU 改成 `4,5`、目标改成 `--consistency-target=residual` 并替换运行名和日志路径。复跑使用新目录。两组均每 500 轮存档，保留全部检查点。

```bash
mkdir -p /mnt/disk_2/zikunzhuang/triview_logs/tv1_abs_action_seed42
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=3
export TRIVIEW_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PERCEPTIVE_SONIC_MOTION_LIBS="$TRIVIEW_MOTION_LIBS"
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --headless --viz none --distributed --nproc_per_node=2 --full-terrain \
  --architecture=v1 --residual-head=absolute --consistency-target=action --num_envs=1024 --max-motions=1024 --motion_reload_interval=500 \
  --output /mnt/disk_2/zikunzhuang/triview_logs --run_name=tv1_abs_action_seed42 --max_iterations=30000 --seed=42 \
  --buffer_steps=200 --wm_only_iters=300 --train-correction=none --wm_window=8 --wm_updates=8 \
  --wm_batch=1024 --pi_batch=2048 --horizon=32 --wm-graph --actor-graph \
  --lr=2e-4 --lr_decay_iters=100000 --utd=.4 --forecast-steps=5 --action-chunk \
  --event-touchdown --exploration=trajectory --exploration-rho=.95 --action_noise=.1 \
  --residual-limit=0 --residual-step-limit=0 \
  --nominal-coef=1 --chunk-consistency=.05 --real-residual-coef=.25 \
  --checkpoint_every=500 --checkpoint_keep=0 --v1-audit-every=500 \
  --archive-iterations 500 1000 2000 5000 10000 15000 20000 30000 \
  2>&1 | tee /mnt/disk_2/zikunzhuang/triview_logs/tv1_abs_action_seed42/console.log
```

启动验收通过。四个 rank 均从第 0 轮开始，配置仅 `consistency_target` 不同，首轮回放审计成功，WM 图启用，每轮 8 次 WM 更新。启动窗口未出现非有限标量或数值重置，TensorBoard 已加载四条 WM 曲线。Actor 和 Critic 从第 300 轮开始更新。

## 2026-12-20 V1 版本 6 双卡短测

两组版本 5 长训由用户反馈出现坍塌。版本 6 在 GPU 6、7 使用独立会话和运行名 `tv1_abs_v6_check`。沿用本文开头的短测命令，增加 `--distributed --nproc_per_node=2 --output /mnt/disk_2/zikunzhuang/triview_logs --pi_batch=32`（替换原批量）。训练动作库为 `.local/motion_library_v9/train`，每卡 16 个环境、24 条动作，seed 42。模型与优化器重新初始化，采用最终动作一致性，预热 1 轮，总计 4 轮。

两卡均从第 0 轮启动并完成 3 次 Actor 更新。WM 和 Actor 的 CUDA Graph 启用，无非有限标量或数值重置。第 3 轮的两卡策略权重完全一致，部署导出重载通过。首层输入为 426 维。短测只验证执行与梯度路径，未评估长期收敛。

## 2026-12-20 V1 版本 7 验收

使用本文开头的 V1 短测命令，加入 `--distributed --nproc_per_node=2 --output /mnt/disk_2/zikunzhuang/triview_logs --v1-audit-every=4`，替换为 `--pi_batch=32`。每卡 16 个环境、24 条动作，使用 `.local/motion_library_v9/train`，seed 42。会话与运行同名，控制台在 `logs/tmux/<运行名>.log`，各 rank 的检查点和事件文件在 `logs/<运行名>/rank_<编号>/`。

| 运行名 | GPU | 初始化与结果 |
|---|---|---|
| `tv1_v7_check` | 6、7 | 从头训练 4 轮，预热 1 轮。两卡均完成 4 次 WM 和 3 次 Actor 更新 |
| `tv1_v7_resume` | 6、7 | 从 `tv1_v7_check` 的第 3 轮续至第 4 轮。两卡均分配新回合，首帧 h 为零，WM 更新序号恢复至 4 并推进到 5 |
| `tv1_v7_final` | 6、7 | 同一 V7 起点重复续训一轮，核对跨卡统计、采样时锚点年龄和裁剪前输出梯度 |
| `tv1_v6_resume` | 8、9 | 从 `tv1_abs_v6_check` 的第 3 轮续至第 4 轮，保留 V6 五步结构与回放字段 |

续训使用 `--resume logs/<来源运行名> --max_iterations=5`。各次均启用 WM 和 Actor 的 CUDA Graph，未出现非有限训练标量或数值重置。V7 第 3 轮独立回放中，rank 0 的 16 个中段起点对比最长可用前缀，K=0、9、32 的 h 平均绝对误差分别约为 0.0502、0.000734、7.52×10⁻⁸。4 批 WM 和 2 批 Actor 图执行均与 eager 的损失和梯度一致。V4 至 V7 各取一个检查点完成导出重载与执行反馈验证。短测仅验证训练路径，未检验长期稳定性。

### 2026-12-20 V1 V7 主实验 tv1_v7_main_seed42

14:32 在 `p-sonic-wm` 环境中从头启动，运行名与 tmux 会话均为 `tv1_v7_main_seed42`。物理 GPU 6、7 各运行 1024 个环境，共 2048 个。基础种子为 42，两卡分别使用 42、43。训练输出见 `logs/tv1_v7_main_seed42/`，控制台见 `logs/tmux/tv1_v7_main_seed42.log`。

沿用 `tv1_abs_action_seed42` 的完整地形和采集配置。两个动作库环境变量均指向 `$PWD/.local/motion_library_v9/train`，每卡加载 1024 条动作，每 500 轮重载。回放长度 200，预热 64 步，UTD 0.4，轨迹探索 σ=0.1、ρ=0.95。相对该运行的启动参数，仅替换运行名和日志路径，改用 `--forecast-steps=1 --nominal-coef=0 --chunk-consistency=0` 并去掉 `--consistency-target`。

计划训练 30000 轮，前 300 轮只训练 WM。WM 窗口 8，每轮更新 8 次，V7 递归监督权重 0.25，RSSM 最多重滤 32 步。单步残差 Actor 想象 32 步，残差能量权重 0.25，Flat Identity 权重 0.03，训练时关闭梯度校正。每 500 轮审计并保存检查点，`--checkpoint_keep=0` 保留全部。

启动验收通过。两卡均从第 0 轮开始，首轮各完成 8 次 WM CUDA Graph 更新，WM loss 分别为 2.8811 和 2.9015。两卡均有 `audit/ok=1`，数值重置和递归预测无效计数均为 0，TensorBoard 首轮事件可读。验收时仍处于 WM 预热阶段。

2026-12-20 15:07，用户观察到策略坍塌，按要求停止本次训练。两卡最后完整记录均为第 1641 轮，最近共同检查点为第 1499 轮，两份 `model_1499.pt` 均通过 CRC 校验。GPU 6、7 已释放，保留日志、检查点和 TensorBoard 会话。

### 2026-12-20 V1 V8 双卡短测

在 `p-sonic-wm` 环境使用物理 GPU 6、7，基础种子 42，动作库为 `$PWD/.local/motion_library_v9/train`。三次运行名与各自的 tmux 会话名相同。仓库 `logs/<运行名>` 链接到 `/mnt/disk_2/zikunzhuang/triview_logs/<运行名>`，控制台保存在 `logs/tmux/<运行名>.log`。

沿用本页 V1 单卡短测命令，增加 `--distributed --nproc_per_node=2 --motion_reload_interval=2`，调整输出目录、运行名和日志路径。每卡加载 24 个动作，WM 预热 1 轮，每轮更新 1 次，H=32，WM 和 Actor 均启用 CUDA Graph。

| 运行 | 规模与差异 | 结果 |
|---|---|---|
| `tv1_v8_check` | 从头训练，每卡 16 环境，`--pi_batch=32` | 第 0–3 轮完成，含预热结束审计和第 2 轮动作库重载 |
| `tv1_v8_resume` | 同上，`--resume logs/tv1_v8_check --max_iterations=5` | 两卡从第 3 轮检查点恢复，保存第 4 轮，平地分配不变，纯 SONIC 动作等于基础动作 |
| `tv1_v8_full_check` | 从头训练，改用 `--full-terrain --num_envs=128 --wm_batch=64 --pi_batch=64` | 第 0–3 轮完成，每卡 32 个纯 SONIC 环境固定在第 0 级的 4 个平地列，96 个正常环境覆盖全部 33 列 |

完整地形短测各轮两卡均记录 `wm_sonic_fraction=0.25`、`global/sonic/residual_abs=0`、`numerical_resets=0`。第 0 轮审计每卡 32 个纯 SONIC 起点，首帧动作 MAE 小于 3×10⁻⁷。H=32 的预测与 Newton 平均折扣物理回报分别为 −14.40 对 3.99、−13.14 对 3.83。两卡各有 15、7 个可比较位姿端点。审计未剔除无效预测或外部截断。该结果只经过一次 WM 更新，不能代表正式预热后的拟合能力。

另用 GPU 8 对 `tv1_v8_check/rank_0/model_3.pt` 运行独立审计、图执行对照和导出重载验证。4 批 WM、2 批 Actor 的损失和梯度与 eager 一致。短测未验证长期稳定性。

### 2026-12-20 v1.9 显式动力学验收

环境为 `p-sonic-wm`，动作库为 `$PWD/.local/motion_library_v9/train`，种子 42。下述双卡训练均保留控制台 `logs/tmux/<运行名>.log`，`logs/<运行名>` 链接至 `/mnt/disk_2/zikunzhuang/triview_logs/<运行名>`。除续训外，tmux 会话和运行同名。

- GPU 6、7 的 `tv1_v9_check` 从头运行 12 轮，使用本页单卡短测参数，改为双卡、全局 `--pi_batch=32`，动作重载间隔 500。两卡每卡 16 环境、24 条动作。前四轮累计每环境采集 9、11、14、16 步。首轮均更新 WM 10 次，Actor 和 Critic 均有更新。
- `tv1_v9_paired` 在同两张卡从头运行 13 轮，额外用 `--motion_reload_interval=12 --v1-audit-every=12` 提前验证评测与重载。第 11 轮两卡 `audit/ok=1`，检查 `audit_11.json` 和 `paired_11.json`。第 12 轮重载后继续联合更新。GPU 8 的独立 `tv1_v9_eval` 从 `tv1_v9_check/rank_0/model_11.pt` 运行 32 步，结果见 `logs/triview/tv1_v9_eval/v1_eval.json`。
- 在 GPU 8、9 的 `tv1_v9_resume_checks` 会话中，`tv1_v9_resume_v8` 恢复 `tv1_v8_check` 的第 3 轮，`tv1_v9_resume_v9` 恢复 `tv1_v9_check` 的第 11 轮。沿用来源配置，省略预采集步数、WM 预热和每轮 WM 更新次数。两次均续训 1 轮，分别收集 2、3 步并更新 WM 1、10 次，未重复预采集。
- GPU 8、9 独立检查 v1.9 模型的导出重载、回放和图执行。WM 每卡 1024 个窗口，Actor 每卡 2048 个起点。在变化的输入上，4 批 WM 和 2 批 Actor 的图执行损失与梯度均与普通执行一致，Actor 比较包含首步动作梯度。

下表为 `tv1_v9_paired` 第 11 轮 Newton 真值积分对照。H=32 的 32 条有效轨迹都包含接触切换，平地 10 条、障碍 22 条。指标按轨迹取平均，关节角先取 29 个关节的平均绝对误差。每卡各时距和分组的 P95 见审计文件。

| 积分方法 | 根位置误差 mm | 姿态误差 rad | 关节角误差 rad |
|---|---:|---:|---:|
| 半隐式子步 c=0.625 | 1.47 | 0.0141 | 0.0147 |
| 梯形 c=0.5 | 2.71 | 0.0158 | 0.0174 |

同期完整地形组四档倍率共有 23 个匹配有效起点。1 倍相对 0 倍的平均折扣物理收益差，rank 0 为 WM +0.054、Newton −0.010，rank 1 为 WM −0.008、Newton +0.064。短测仅验证评测链路，尚未证明模型能正确判断策略收益方向。

正式规模容量检查均用 GPU 6、7 和本页 v1.9 双卡命令，从头运行至多 4 轮，去掉里程碑。每卡 2048 个环境、2048 条动作、1024 个 WM 窗口和 2048 个 Actor 起点。首次 `tv1_v9_capacity` 使用 GPU 回放，初始化后空闲 14.72、14.84 GiB，未满足 3.97 GiB 回放和 12 GiB 训练预留。`tv1_v9_cpu_replay` 使用 CPU 回放，整批 Actor 在图预热时显存不足。随后将 Actor 分为两批重计算，保留全局批量和一次优化器更新。首次分批梯度核查发现图复用时累积梯度被覆盖，现已隔离缓冲区并通过对照。

修复后的 `tv1_v9_split_check` 完成第 0–3 轮。两卡首轮合计 36,864 条转移，每环境累计 9、11、14、16 步。两份 `model_3.pt` 均可重载，版本为 9，各有 40 次 WM、4 次 Actor、80 次 Critic 优化器更新。每卡 512 个固定平地环境的回放动作与基础动作完全一致。每轮 WM 采样比例 0.25，数值重置为零，各轮训练标量有限。两卡 TensorBoard 的状态损失、Actor 梯度和 Critic 损失各有 4 个点。

| 指标 | GPU 6 | GPU 7 |
|---|---:|---:|
| PyTorch 峰值分配 GiB | 9.97 | 9.86 |
| PyTorch 峰值预留 GiB | 15.08 | 14.96 |
| nvidia-smi 采样峰值 MiB | 22355 | 22235 |
| 第 1、2 轮耗时 s | 3.62、3.84 | 3.59、3.83 |

以上显存采样覆盖首次联合更新和保存检查点。正式规模只测 4 轮，尚未覆盖第 499 轮的周期评测及后续动作库重载。

### 2026-12-20 v1.9 正式训练 tv1_v9_b2048_seed42

16:48 在 `p-sonic-wm` 环境从头启动，tmux 会话与运行名均为 `tv1_v9_b2048_seed42`。物理 GPU 6、7 分别使用种子 42、43。两个动作库环境变量指向 `$PWD/.local/motion_library_v9/train`。采用本页 v1.9 正式双卡命令，将运行名改为上述名称，替换 `--num_envs=1024 --pi_batch=2048 --wm_batch=512 --replay_device=device`。本次调整仅用于该实验。

两卡共 2048 个环境，每卡固定 256 个纯 SONIC 平地环境，768 个完整地形环境。每卡仍加载 2048 条动作，500 轮重载一次。Actor 每卡一次处理 1024 个想象起点，跳过分批重计算。WM 每次更新全局 1024 个 8 步窗口，每轮更新 10 次。保留 9 步首次采集、UTD 0.4、H=32、双 CUDA Graph 和 200 步 GPU 回放。目标 30000 轮，每 500 轮保存并保留全部检查点，首次定期验收为第 499 轮。

运行目录为 `logs/tv1_v9_b2048_seed42/`，控制台为 `logs/tmux/tv1_v9_b2048_seed42.log`，正式 TensorBoard 入口为 `logs/formal/tv1_v9_b2048_seed42`。

启动验收覆盖第 0–9 轮。首轮每卡采集 9216 条转移，WM 采样中纯 SONIC 占 25%，Actor 和 Critic 均已更新。两卡每轮完成 10 次 WM 更新，Actor 全局批量为 2048，WM 与 Actor CUDA Graph 均已启用。未记录非有限指标、数值重置或动力学样本丢弃。正式 TensorBoard 已加载两个 rank。第 1–8 轮平均墙钟耗时约 1.67 秒，尚未覆盖周期评测和重载。

### 2026-12-21 v1.10 工程验收

在 `p-sonic-wm` 前台短测，未启动正式长训或常驻 tmux。训练动作库为 `.local/motion_library_v9/train`，仓库 `logs/<运行名>` 链接到 `/mnt/disk_2/zikunzhuang/triview_logs/` 下同名目录，控制台保存在 `logs/tmux/<运行名>.log`。

GPU 8、9 从头运行 `tv10_dual_check01` 和 `tv10_dual_depth01`。按本页 v1.10 双卡配置，各跑第 0–4 轮，种子 42、43，`--checkpoint_every=5 --checkpoint_keep=1`，不设里程碑。下表计时取第 1–4 轮。分项取 rank 0，合计取两卡平均，显存取两卡较大值。

| 运行 | 采集 s | WM s | Actor/Critic s | 采集 + 学习 s | PyTorch 峰值分配 / 预留 GiB |
|---|---:|---:|---:|---:|---:|
| 仅深度 | 0.594 | 0.946 | 0.651 | 2.211 | 12.55 / 15.78 |
| 完整 v1.10 | 0.493 | 1.170 | 0.642 | 2.321 | 12.56 / 15.72 |

两组双图均完成更新，未发生 OOM。完整组通过 253/256 对，0.03 扰动下的线速度、角速度、关节速度 RMS 依次约为 0.00885、0.13226、0.22743，同动作重复差约为 0.000081、0.000641、0.00189。第二次采样两卡各约 0.165、0.119 秒。表中未计入首次建场、存档、重载和周期审计。样本只有四轮，不能据此推算达到某成功率的墙钟时间。

- 早期 `tv10_depth_probe01` 暴露图缓冲区梯度问题，修复后 `tv10_depth_probe02` 通过。`tv10_branch_probe01` 发现两份中心副本相同时仍可能与主环境接触不同，因此每批都对照主环境。每对额外执行两条零扰动转移，稳态分支物理步预算从方案估算的 1.5625% 增至 3.125%。两副本都要求接触事件一致、PD 误差小于 1e-6、位姿逐元素差小于 0.001，三组速度差 RMS 小于 0.002、0.01、0.03 且小于各自标定尺度的 10%。这些为本次工程筛选阈值。
- `tv10_isolation01` 采用单卡 16 环境、24 条动作、小地形、32 步预采、每轮 2 次 WM 更新，重载间隔 8 轮，审计间隔 4 轮。第 8–56 步共七次调用，逐次比较同一进程采样前后 70 项主仿真、相机、回放和随机状态，均无变化。独立启动的 Newton 运行在首次采样前即有数值差异，未建立跨进程逐位一致性。GPU 9 上 `tv10_resume_final` 恢复 `tv10_isolation01/model_12.pt` 并完成第 13、14 轮，第 64 步接受 16/16 对。
- 按原传感器懒刷新逻辑回放 50 Hz 控制时钟，采集间隔 40 ms。固定噪声输入的归一化图最大误差 2.4e-7。在同一组 G1 URDF visual mesh 与平面上对照原射线内核，固定姿态下 2304 像素中 93 个被遮挡，最大深度差 8.9e-6 m 以内。未做原 Isaac Sim 完整 USD 场景逐帧等价验收。
- v1.10 与 v1.9 的控制器均通过导出重载、多步执行偏差与重置检查。GPU 8 单环境 v1.10 CUDA Graph 预热 20 次、计时 200 次，P50 / P95 / P99 为 0.343 / 0.347 / 0.352 ms，不含相机采集。独立测评入口只跑了 22 个短回合的流程检查，未据此评价策略强弱。
- GPU 9 使用 `.local/motion_library_v9/test` 在 `tv10_audit_probe02` 审计 `tv10_resume_final/model_14.pt`，命令见[测评说明](evaluation.md)。中心动作匹配 16/16，随机方向与单关节方向对调正负槽位后的差分反号 MAE 分别为 6.59e-5、6.34e-6。首步扰动 H=8、16、32 分别有 16、16、12 个有效起点。H=32 的 WM / Newton 平均回报差为 −0.1044 / +0.0279，方向一致率 7/12。此检查点仅用于验证流程。

### 2026-12-21 v1.10 正式训练 triview_v1.10_b2048_seed42

12:51 在 `p-sonic-wm` 环境从头启动主实验，tmux 会话为 `triview_v1_10_b2048_seed42`。GPU 8、9 分别使用种子 42、43。两个动作库环境变量均指向 `$PWD/.local/motion_library_v9/train`。按本页 v1.10 配置替换 v1.9 正式双卡命令中的参数，显式传入 `--response-coef=.1 --response-epsilon=.03`。每卡 1024 个环境、2048 条动作、512 个 WM 窗口，全局 Actor 批量 2048，H=32。目标 30000 轮，每 500 轮存档并保留全部检查点，首个常规存档为第 499 轮。

运行根目录为 `logs/triview_v1.10_b2048_seed42/`，检查点、事件和逐轮记录分开写入 `rank_0/` 和 `rank_1/`。正式 TensorBoard 从 `logs/formal/triview_v1.10_b2048_seed42` 加载，控制台日志见 `logs/tmux/triview_v1.10_b2048_seed42.log`。

启动验收时两卡第 0 轮共采集 18,432 条转移，配对中心对照通过 128/128。两卡均完成 10 次 WM 更新和 Actor/Critic 更新，WM、Actor CUDA Graph 均启用。首轮响应损失 0.4326，两卡未见非有限标量或数值重置。正式 TensorBoard 已加载两个 rank。首轮 48.91 秒含分支初始化与图捕获。

### 2026-12-21 v1.11 工程验收

v1.10 主实验由用户停止，两个 rank 最后均记录到 4977 轮，留存的第 4499 轮作为后续对照。以下为 `p-sonic-wm` 环境中的短测。训练目录位于 `/mnt/disk_2/zikunzhuang/triview_logs/`，在仓库 `logs/` 下保留同名软链接。前台运行，控制台日志在 `logs/tmux/<运行名>.log`。均未加入正式 TensorBoard 目录。

- 增加传感器响应监督前，用 GPU 8、9 的 `triview_v1.11_check01` 检查每卡 16 环境、24 条动作和两张 CUDA Graph。GPU 9 的 `triview_v1.11_clip01` 从头跑 103 轮。初次分段检查的物理状态、动作和奖励前向最大差及跨段梯度均为 0。第 101 次更新启用阈值 0.13261，当次动作梯度 P99 从 0.17860 降到 0.13261。首次续训因检查点间隔填成 2 而被拒绝，恢复原值 50 后，`triview_v1.11_resume02` 从 `model_102.pt` 接续到 `model_104.pt`，标定计数达到 105。另在 `triview_v1.11_periodic01` 第 2 轮完成配对审计，再经过动作库重载继续到第 4 轮。这些早期短测检查点缺少新增的响应传感器输入，仅用于回顾以上检查。
- 正式规模短测保留每卡 1024 环境、2048 条动作、512 个 WM 窗口、每轮 10 次 WM 更新、全局 Actor 2048 和 200 步设备回放。GPU 8、9 的 `triview_v1.11_scale01` 启动时遇到 12 GiB 预留检查及修改过程中延迟加载的采集接口不一致。`scale02` 清理空闲缓存后，剩余 14.23 GiB，仍低于所需的 14.28 GiB。v1.11 改为在预检不足时先释放未使用的分配器缓存，预留 11.5 GiB。旧版本保留 12 GiB 预留量。
- `triview_v1.11_scale03` 从头跑完第 0–12 轮，种子 42、43。沿用上面的完整批量，仅将审计、重载与检查点周期设为 13，便于在最后一轮触发审计。两卡每轮各完成 10 次 WM 更新和 1 次 Actor 更新，全程启用 WM 与 Actor CUDA Graph，数值重置为 0。第 10–12 轮每卡每轮得到 1024 条有效 Newton 价值标签。第 12 轮 `model_12.pt` 两卡 WM、策略、在线和目标 Critic 的状态字典逐项相同。目标与在线归一化统计一致，动作阈值标定窗口一致。已在 CPU 导出并核验多步控制、反馈与重置。
- 两卡初次诊断的分段状态、动作、奖励最大差及跨段梯度均为 0，跨卡动作梯度 P99 的相对估计误差为 0.172%。首次诊断的传感器响应梯度与对应主梯度范数比为 0.139。第 12 轮两个 rank 的 `audit/ok` 均为 1，各有 64 个有效梯度起点和 768 个无探索价值样本。H=1 的审计窗口没有真实绊脚正例，无法判断召回率。
- 第 2–11 轮日志中相邻启动时间差的中位数为 2.74 / 2.77 秒，分位数统计用时中位数 3.5 / 3.6 毫秒。最后一轮独立审计用时 46.66 / 45.85 秒。PyTorch 峰值分配 12.39 / 12.28 GiB，峰值预留 15.79 / 15.57 GiB。上述短测没有填满回放，也没有覆盖完整的正式训练周期。
- 固定起点诊断使用测试动作库、种子 42、16 环境、24 条动作和 128 步上限。v1.10 第 4499 轮与 v1.11 第 12 轮各做两次，第二次交换 GPU 8、9。`logs/triview_v1.10_matched02/v1_eval.json` 和 `logs/triview_v1.11_matched02/v1_eval.json` 的动作列表、起始状态、物理参数、参考索引、记忆及上下文校验值一致。两次纯 SONIC 对照在该批次的第 8 个回合分别执行了 126 和 124 步，跨进程滚动仍有差异。仅验收诊断链路，不用这些短测判断策略优劣或推理修正收益。

### 2026-12-21 v1.11 正式训练 triview_v1.11_b2048_seed42

18:24 在 `p-sonic-wm` 环境从头启动 30000 轮，tmux 会话为 `triview_v1_11_b2048_seed42`。GPU 8、9 对应 rank 0、1，种子分别为 42、43。两个动作库环境变量均指向 `$PWD/.local/motion_library_v9/train`。按本页正式双卡命令替换为 v1.11 参数，保留完整地形、每卡 1024 环境和 2048 条动作、200 步 GPU Replay、每卡 512 个 8 步 WM 窗口、每轮 10 次 WM 更新、全局 Actor 批量 2048、UTD 0.4 和双 CUDA Graph。

预采 9 步，从第 0 轮联合训练。Actor 在 32 步连续想象中分 4 段反传。绊脚监督系数 2.0，显式动力学与传感器 RSSM 共用正负 Newton 响应对，`--response-coef=.1 --response-epsilon=.03`。前 100 次有效 Actor 更新标定动作梯度阈值。每 500 轮重载动作、审计并存档，`--checkpoint_keep=0` 保留全部检查点。首次常规存档为各 rank 的 `model_499.pt`。

检查点、事件及逐轮记录写入 `logs/triview_v1.11_b2048_seed42/{rank_0,rank_1}/`。正式 TensorBoard 链接为 `logs/formal/triview_v1.11_b2048_seed42`，控制台日志为 `logs/tmux/triview_v1.11_b2048_seed42.log`。

启动验收时，两卡第 0 轮合计采集 18,432 条转移，响应采集通过 128/128。两卡均完成 10 次 WM 更新和 Actor/Critic 更新，WM 和 Actor CUDA Graph 均启用，跨段梯度为 0。首轮最后一次 WM 更新的传感器响应损失为 0.4305，全局有效响应对为 16。第 0–2 轮均无非有限标量或数值重置。首轮耗时约 74 秒，包含配对场景初始化与图捕获。正式 TensorBoard 已加载两个 rank。

2026-12-22 用户已停训。两个 rank 的最后一条逐轮记录均为 19485，最后一次定期存档为 18999。[传感器奖励头测评](evaluation.md#2026-12-22-第-5999-轮实测)按指定的第 5999 轮独立运行。

### 2026-12-22 v1.12 工程验收

- 在 `p-sonic-wm` 执行全套测试，354 项通过。GPU 8、9 上的 `triview_v1.12_test_a` 首次捕获完整 Actor 反传时显存不足。按起点重计算后，`triview_v1.12_test_b` 使用本页 v1.12 双卡参数从头运行 500 轮，额外存档第 19、99 轮。两个 rank 均通过第 499 轮审计，递归无效状态、无效深度与数值重置计数为零，前 100 次全局动作梯度 P99 的中位数固定为 1.20295。
- 不计仿真初始化，500 轮采集、学习和审计累计约 2,509 秒。按相邻轮起始时间加末轮耗时计，墙钟约 2,557 秒，单轮中位数约 4.16 秒，全局吞吐约 1,006 个环境步/秒。第 499 轮审计约 134 秒。两卡 PyTorch 预留显存峰值分别约 15.19、14.97 GiB，包含 Newton 等分配的整卡占用更高。
- `logs/analysis/v1_12_validation/` 保存图重放对照、传感器控制延迟、固定回放与测评结果。第 99 轮启用固定动作阈值后，1,024 个起点的 Actor 重计算在两次 Eager 与 CUDA Graph 比对中损失和梯度一致。第 19 轮 WM 四次比对的最大相对梯度误差低于 2×10⁻⁹。第 99 轮在 `triview_v1.12_test_paired_b` 完成 64 个起点的 H=8/16/32 梯度和 64 步真实干预对照。第 19 轮单环境输入就绪后，同步 CUDA Graph 测试 500 步，原生 P50/P95/P99 为 0.340/0.376/0.403 ms，修正为 0.543/0.593/0.599 ms，均无超过 20 ms 的样本。第 99 轮有界修正另在 11 类地形上跑通 22 回合、每回合 32 步的冒烟测评。这些结果用于验证实现。
- 500 轮短测启动后，回放检查发现旧的参考帧严格递增校验丢弃 Newton 在片段结束时重复的末帧。v1.12 现仅接受同一动作库、同一动作、恰好到达真实末帧且同时标记完成和回合结束的重复。第 99 轮两卡普通组全部 258,048 个窗口中恢复 18,137 个，原有效窗口净回报不变。短测的前 500 轮使用修复前的校验。
- 修复后用同一目录、相同超参、`--resume "$output/$run_name"` 和 `--max_iterations=506` 在 GPU 8、9 验证恢复，tmux 为 `triview_v1_12_test_b_resume`。两卡均从第 500 轮恢复，切断旧仿真回合并重载动作库，第 505 轮保存后退出。动作阈值和窗口与第 499 轮一致，在线和目标 Critic 的统计同步，价值优化器前进 6 步，第 504 轮各有 32 对有效标签。

### 2026-12-22 v1.12 正式训练 triview_v1.12_b2048_seed42

13:06 CST 在 GPU 8、9 启动 `triview_v1_12_b2048_seed42`，采用本页 v1.12 的完整命令。训练库 `.local/motion_library_v9/train`，种子 42，从头训练 30,000 轮。每卡 1,024 环境和 2,048 条动作，WM 每卡 512×8、每轮更新 10 次，全局 Actor 批量 2,048，H=32，UTD 0.4。每 500 轮审计并存档，保留全部检查点。训练采用完整反传、固定动作梯度阈值、持续归一化、末子步冲量、独立动作价值头和修复后的末帧校验。实采不启用推理修正。

控制台日志 `logs/tmux/triview_v1.12_b2048_seed42.log`。检查点、TensorBoard 事件、逐轮指标与审计文件写入 `logs/triview_v1.12_b2048_seed42/{rank_0,rank_1}/`。正式看板通过 `logs/formal/triview_v1.12_b2048_seed42` 加载。

启动验收时，两卡均已完成第 0–3 轮。第 0 轮合计采集 18,432 条转移，两个 rank 均成功捕获 WM 和 Actor CUDA Graph。递归无效状态与无效深度计数为零，逐轮标量有限。已在 `tb_triview` 的 6006 端口核对两条正式运行记录。首个定期检查点为每卡的 `model_499.pt`。

### 2026-12-22 v1.13 工程加速验收

本组均为临时短测。运行名为 `triview_v1.13_speed_<后缀>`，tmux 为 `triview_v1_13_speed_<后缀>`。控制台见 `logs/tmux/<运行名>.log`，检查点、TensorBoard 和逐轮记录在 `logs/<运行名>/`，双卡各有 `rank_0` 和 `rank_1`。沿用本页双卡命令，改用 `--v13`，从头训练，种子 42，动作库 `.local/motion_library_v9/train`，全地形，每卡 1,024 环境、2,048 条动作，WM 512×8、10 次更新，全局 Actor 批量 2,048，H=32，UTD 0.4，Critic 每轮 5×4 次更新。除表中指定外不额外存档。

| 启动时间 CST | 后缀 | GPU | 配置与结果 |
|---|---|---|---|
| 17:21 | base | 8、9 | 只加计时的基线，34 轮完成 |
| 17:28 | check | 8、9 | 计划 500 轮，额外存档第 33 轮。64 行合批造成配对标签偏差，经授权在两卡完成第 129 轮后停止，最后可恢复文件为 model_33.pt，不用于后续训练 |
| 17:34 | verified | 6、7 | 32 行前向图，34 轮完成，稳态约 3.10 秒/轮 |
| 17:37 | reload | 3 | 小地形单卡 21 轮，16 环境、32 条动作，WM 与 Actor 批量均为 16，回放 80 步，重载和存档间隔 20。启用 `--prefetch-motions`，第 20 轮切换约 0.057 秒。独立进程从 model_20.pt 生成 paired_20.json 并回写 TensorBoard |
| 17:38 | final | 8、9 | 修正版 500 轮，`--archive-iterations 34 100 --checkpoint_every=500`，采用同步审计。第 33、99 轮已完成存档，启动验收到第 139 轮时两卡均无无效递归、无效深度、非有限损失或数值重置 |

同卡对照取 `base` 和 `final` 的 `speed_34.json`。第 17–32 轮共 14 个普通轮、2 个配对轮，表中为两卡平均秒数。WM 响应耗时已含在 WM 总耗时内。

| 指标 | 基线 | 修正版 |
|---|---:|---:|
| 稳态每轮 | 4.469 | 3.200 |
| 普通轮 | 3.908 | 3.148 |
| 配对轮 | 8.396 | 3.561 |
| 配对轮动作价值 | 4.311 | 0.390 |
| WM 总计 | 1.773 | 1.139 |
| WM 响应 | 0.540 | 0.046 |
| Actor 前向 | 0.549 | 0.550 |
| Actor 反向和重算 | 1.067 | 0.779 |
| Critic 更新 | 0.068 | 0.086 |

- 端到端稳态耗时下降 28.4%。前 34 轮整段墙钟为 218.85 和 172.53 秒，PyTorch 峰值分配为 10.64 和 10.54 GiB。离线取消两批重算需额外约 3.46 GiB，超过 24 GiB 整卡实测余量，保留首批重算。完整 500 轮由 `triview_v1_13_speed_report` 等待两卡记录齐全后写入 `logs/triview_v1.13_speed_final/speed_500.json`。第 500 轮开始才触发重载，因此本段同周期的重载开销单独验证。
- 64 行合批在一组 32 对样本中改变了 4 对回报差的符号。恢复为 32 行后，两批回放配对差值的最大绝对误差为 1.20×10⁻⁶ 以内。固定 WM 回放 512×8 的 4,095 个有效位置相同，参数梯度相对误差 6.15×10⁻⁸。
- 第 99 轮固定动作梯度阈值 1.84166。在 GPU 6、7 用同一份 rank 0 回放、模型、Adam 状态和随机输入对照 1,024 个起点。损失、逐步奖励和有效掩码逐元素相同，裁剪均为 196/31,228。首步动作梯度与 Actor 参数梯度相对误差分别为 1.54×10⁻⁶ 和 2.10×10⁻⁷，单次 Adam 更新后参数最大绝对误差 7.45×10⁻⁹。CPU 完整回归 374 项通过。

### 2026-12-22 v1.13 正式续训 triview_v1.13_speed_final

首段从第 0 轮到第 499 轮，两卡均通过第 499 轮审计。每卡共更新 WM 5,000 次、Actor 500 次、Critic 10,000 次，无数值重置、非有限损失、递归异常和无效深度。详见 `logs/triview_v1.13_speed_final/speed_500.json`。两个 rank 的 480 个稳态轮次平均约 3.23 秒，其中普通轮约 3.17 秒，配对轮约 3.63 秒。含存档、捕图和同步审计的整段墙钟为 1,929.42 秒，平均 3.86 秒/轮。首次动作库重载发生在续训的第 500 轮。

18:20 CST 在 GPU 8、9 用 tmux 会话 `triview_v1_13_speed_final_resume499` 启动。沿用本页 v1.13 双卡命令，复用原运行名、输出目录和日志链接。指定 `--resume "$output/$run_name/rank_{rank}/model_499.pt" --max_iterations=30000`，从第 500 轮继续至第 29,999 轮。每 500 轮审计并保留所有检查点，后续额外存档列表为 `1000 2000 5000 10000 15000 20000 30000`。

种子 42，动作库 `.local/motion_library_v9/train`，每卡 1,024 环境、2,048 条动作，WM 每卡 512×8、每轮更新 10 次，全局 Actor 批量 2,048，H=32，UTD 0.4。沿用原来的同步重载和审计配置，开启 WM 与 Actor CUDA Graph。续训控制台保存到 `logs/tmux/triview_v1.13_speed_final_resume499.log`，检查点、事件和逐轮记录继续写入 `logs/triview_v1.13_speed_final/{rank_0,rank_1}/`。已在 6006 端口确认正式看板通过 `logs/formal/triview_v1.13_speed_final` 加载两个 rank。

启动验收确认两个 rank 从各自的 `model_499.pt` 恢复到第 500 轮，配置与首段一致。已恢复模型、优化器、回放、地形课程、域随机化与参考缓存，重建仿真并切断回合边界。第 500 轮动作库重载用时约 100 和 94 秒，均重新捕获 WM 和 Actor CUDA Graph。第 500、501 轮两卡各执行 10 次 WM、1 次 Actor 和 20 次 Critic 更新，标量有限，递归无效、深度无效和数值重置均为零。续训事件文件已写入，下一次定期存档为 `model_999.pt`。

### 2026-12-23 v1.13 显存优化验收 triview_v1.13_mem_check

原正式续训在第 6000 轮重载动作库，完成第 6005 轮后，rank 0 在第 6006 轮 Newton 物理步的 `wp.capture_launch` 报 CUDA OOM。两卡最近的完整存档为 `logs/triview_v1.13_speed_final/rank_{rank}/model_5999.pt`。正式目录保留原记录。

15:13 CST 在 GPU 8、9 用 tmux 会话 `triview_v1_13_mem_check` 启动隔离短测。沿用上面的 v1.13 正式续训命令和 `.local/motion_library_v9/train`，种子 42，每卡 1,024 环境、2,048 条动作、512×8 WM 窗口、10 次更新，全局 Actor 批量 2,048，H=32，UTD 0.4，保留两张主 CUDA Graph、同步重载和周期审计。更改运行名，指定 `--resume "$output/triview_v1.13_speed_final/rank_{rank}/model_5999.pt" --max_iterations=6088 --archive-iterations 6016 --checkpoint_every=500 --checkpoint_keep=0`。控制台见 `logs/tmux/triview_v1.13_mem_check.log`，检查点和事件见 `logs/triview_v1.13_mem_check/rank_{0,1}/`。短测未加入正式 TensorBoard。

v1.13 在同一进程内按顺序复用 WM、响应、配对和 Actor 图的临时显存。并行执行这些图或插入其他图到 Actor 前反向之间时，需要重新隔离内存池。当前参考表借用 MotionLib 张量，旧代在 GPU 上保留回放引用区段与未来帧，CPU 保留完整表用于存档和越界诊断。完整骨架等低频字段驻留 CPU，首次访问时回到原设备。主机内存需求相应增加。采集前空闲量低于 2 GiB 且有足够可回收缓存时才额外清理，在重载、旧表释放和审计边界主动清理。整卡余量见 `memory/*_free_gib`，进程累计峰值见 `pytorch_peak_*_bytes`。

固定第 5999 轮 rank 0 的回放和模型，在两张 RTX 4090 上各测 7 组交替运行的 10 次 WM 前反向和 1 次 Actor 前反向。稳态 PyTorch 保留显存从 7.50 降至 5.02 GiB，WM 和 Actor 合计耗时均值从 2.313 降至 2.253 秒。该对照不含仿真、优化器和通信。Actor 损失、梯度、更新结果、逐步奖励与有效掩码一致。WM 损失和有效掩码一致，参数梯度相对误差 1.97×10⁻⁸。第 6015 轮两卡各含 163,840 条旧代和 40,960 条新代回放，重建缓存后在 0、8、32、64 步各抽查 1,024 条，查询结果与完整表逐元素一致。

两卡完成第 6000–6087 轮并正常退出，每卡 WM、Actor、Critic 分别更新 880、88、1,760 次。非有限损失、递归异常、无效深度、数值重置均为零，冻结 SONIC 权重未变。第 6079 轮旧回放过期后，两卡释放 1.61 和 1.65 GiB。两个 `model_6087.pt` 均可读，参考表和回放均只含第 14 代。见 `logs/triview_v1.13_mem_check/speed_6000_88.json` 和 `device_memory.csv`，CSV 各列为时间、GPU 编号、已用 MiB、空闲 MiB、利用率百分比，约每两秒采样一次。

| 测量项 | 正式续训历史窗口 | 隔离短测 |
| --- | ---: | ---: |
| 两卡较高的进程累计 PyTorch 分配峰值 | 11.35 GiB | 7.68 GiB |
| 两卡较高的进程累计 PyTorch 保留峰值 | 15.72 GiB | 10.53 GiB |
| 采集前整卡空闲量最低采样值 | 未记录 | 6.37 GiB |
| 采集均值 | 0.341 s | 0.480 s |
| 含写日志的每轮墙钟均值 | 3.132 s | 3.269 s |

墙钟取第 5517–5586 和 6017–6086 轮各 70 个起点到下一轮起点的间隔。两个窗口分别有 9 和 8 轮配对更新。历史进程从第 500 轮持续运行，短测从第 6000 轮重建仿真，采集状态与进程峰值统计周期不同，不能据此断言整体加速。短测跨过原故障轮次，未覆盖下一次第 6499 轮周期审计及后续热重载。

短测后进一步合并 TensorBoard 标量写入与诊断同步。用第 6017–6046 轮 19,391 条按迭代记录的标量回放，写入与每轮刷新合计均值从 60.8 ms 降至 8.2 ms，按顺序读回的标签、步数与数值相同，同一批共享写入时间戳。该单项收益未计入上表。

### 2026-12-23 · v1.13 优化后对照

`triview_v1.13_time_check` 在 GPU 8、9 从 `triview_v1.13_speed_final/rank_{rank}/model_5999.pt` 恢复到第 6032 轮，`--max_iterations=6033 --archive-iterations 6033`。会话名 `triview_v1_13_time_check`。与上面的 mem_check 对齐第 6003–6031 轮，排除重载轮 6015 后共 28 轮，单轮墙钟均值 3.238 → 2.947 s，WM 1.136 → 1.119 s，Actor-Critic 1.528 → 1.288 s。完整窗口另见 `logs/triview_v1.13_time_check/speed_6000_33.json`。

### 2026-12-23 · v1.14 区域注册与末子步冲量短测

使用 `p-sonic-wm`、种子 42、动作库 `.local/motion_library_v9/train` 和完整地形。输出在 `logs/<运行名>/`，双卡按 `rank_0` 和 `rank_1` 分目录，控制台见 `logs/tmux/<运行名>.log`。tmux 会话把运行名中的点换成下划线。均为独立短测，未加入正式看板。

GPU 8、9 从头验证三组。沿用 v1.13 命令，启用 `--prefetch-motions`、两类 CUDA Graph 和 `PYTORCH_ALLOC_CONF=expandable_segments:True`，每卡 1,024 环境、2,048 条动作，WM 512×8 每轮 10 次，Actor 全局 2,048，H=32。三组共同参数为 `--max_iterations=14 --buffer_steps=200 --warmup_steps=200 --wm_only_iters=0 --motion_reload_interval=10 --archive-iterations 1 10 14 --stumble_coef=2.0 --response-coef=.1 --response-epsilon=.03`。基线来自提交 `96b7837`，仅换 Actor 的对照在隔离代码副本中运行。三组 `--v1-audit-every` 分别为 10、0、14。

统计 rank 0 同一组轮次的墙钟间隔，剔除预热与图捕获、存档、重载、审计。普通轮取第 2–7、11、12 轮，共 8 轮。配对更新指动作价值配对，第 8 轮只有 1 个样本。每 8 个采集步的 Newton 正负扰动按原频率保留在普通轮中。WM 与 Actor-Critic 两列为普通轮均值，显存列为两卡整个短测的整卡采样极值，包含各自的审计开销。

| 运行名 | 普通轮 s | 配对轮 s | WM s | Actor-Critic s | 峰值 / 最低余量 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `triview_v1.14_control_base` · v1.13 | 2.878 | 3.264 | 1.086 | 1.297 | 22,773 / 1,309 |
| `triview_v1.14_control_large` · v1.13 换十帧 Actor | 2.937 | 3.275 | 1.068 | 1.498 | 18,130 / 5,952 |
| `triview_v1.14_last` · 默认双足 | 2.973 | 3.366 | 1.080 | 1.497 | 18,450 / 5,632 |

v1.13 在 8 个普通轮里有 6 轮保留第二张 Actor 图。两组大 Actor 的可用空间未达到 7.25 GiB，沿用分批重计算。含配对更新的 9 轮墙钟均值分别为 2.921、2.975、3.017 秒。各组每卡完成 WM 140、Actor 14、Critic 280 次更新。v1.14 的首末轮审计通过，常规回放每卡实际占用约 2.37 GiB。短窗口不代表长训吞吐。

GPU 3 的 `triview_v1.14_regions` 首次检查发现采集器初始化顺序问题，修复后 `triview_v1.14_regions2` 以 64 环境、128 动作、48 步回放和预热、WM 32、Actor 64、双足双膝双腕运行两轮，未修改非期望接触奖励。默认双足从全身 117 组中精解 7 组，六区域检查精解 59 组。使用 v1.13 第 5999 轮固定主干和 1,024 个实采转移，增量、积分终点、踝加速度、未覆盖通道逐值一致。

默认双足第 0 轮检查点在 RTX 4090 上比较 eager 与 CUDA Graph，批量 16。WM 四次对照、Actor 两次对照、三路配对梯度对照均通过，含空批和十帧历史梯度。普通与可选价值修正导出均通过连续输入重载验证。完整普通控制器单样本预热 50 步、计时 500 步，eager 和 CUDA Graph 的 P99 分别为 3.282 和 0.447 ms，均无超过 20 ms 的样本。只计设备上控制器，不含真实相机和通信。报告见 `logs/analysis/v1_14_1223/last_0/`。

#### 断点恢复、显存和早期接触信号

同日 GPU 8、9 使用 `triview_v1_14_last_resume`，运行名 `triview_v1.14_last_resume`。沿用上面的双足配置，改为 `--resume "$output/triview_v1.14_last/rank_{rank}/model_13.pt" --max_iterations=34 --archive-iterations 34 --v1-audit-every=0`。两卡从第 14 轮恢复，跨过第 20、30 轮动作库重载，生成 `logs/triview_v1.14_last_resume/rank_{0,1}/model_33.pt`。每卡追加 WM 200、Actor 20、Critic 400 次更新。无 OOM、非有限损失、无效深度或数值重置。12 个普通轮均值 2.957 秒。第 16 轮包含恢复后的首次配对采集和图捕获，共 33.83 秒。第 30 轮等待动作预取，rank 0 重载耗时 43.17 秒。

第 15 轮两卡在剩余 7.68、7.72 GiB 时捕获第二张 Actor 图，最低空闲量降至 301 MiB，触发释放。续训峰值为 23,781 MiB。短测后仅将十帧 Actor 的准入余量调至 9.5 GiB，保留两批重计算和主图。此调整已用实测余量做边界测试，未重跑完整双卡续训。三组 14 轮和追加 20 轮的分项报告见 `logs/analysis/v1_14_1223/triview_v1.14_*.json`。

第 33 轮固定 776 个单脚正例中，742 个有侧向候选。原始量中位数 −0.000272，最大值 −0.000026，解码侧向冲量均值为零，门控前后均为零命中。侧向冲量代理梯度范数均值约 5.9×10⁻⁶，水平合力范数和磕碰奖励对动作的梯度在 768 个步上仍全部为零。两卡自然普通组共 307,200 条转移，42 个磕碰脚正例全部漏掉，21 个真实侧向载荷组中有 2 个缺候选，双卡竖直力偏差分别为 −165.0、−166.1 N。按当前结果，侧向响应与支撑力均未通过有效性检查。未启动正式训练，未做完整 Newton 任务测评。

#### 2026-12-23 · v1.14 负例 Hinge 与第二张 Actor 图准入复测

`triview_v1.14_hinge` 在 tmux 会话 `triview_v1_14_hinge` 使用 GPU 8、9。沿用上述双足短测的种子 42、动作库 `.local/motion_library_v9/train`、完整地形、每卡 1,024 环境和 2,048 条动作、WM 512×8 每轮 10 次、Actor 全局 2,048、H=32、预取及每 10 轮动作重载。仅改变 v1.14 分组冲量头的 WM 磕碰辅助损失，负例使用 `relu(pred)`，保留正例 4 倍项及 `--stumble_coef=2.0`。门控、奖励、配对、初始化和十帧 Actor 保持不变。沿用十帧 Actor 的 9.5 GiB 第二张图准入门槛。

两段均使用 `--v1-audit-every=0 --checkpoint_keep=0`。从零运行 `--max_iterations=34 --archive-iterations 1 11 34`，成功退出并确认两卡均写出第 33 轮存档后，在同目录执行 `--resume "$output/triview_v1.14_hinge/rank_{rank}/model_33.pt" --max_iterations=100 --archive-iterations 100`。续训恢复训练状态和回放，重建仿真环境。到第 99 轮自然结束。控制台见 `logs/tmux/triview_v1.14_hinge{,_resume33}.log`。双卡存档与逐秒整卡显存采样见 `logs/triview_v1.14_hinge/`。独立会话 `triview_v1_14_hinge_audit` 按第 0、10、33、99 轮存档更新 `logs/analysis/v1_14_hinge/report.md`，普通组按双卡满回放统计，固定队列按同一份 776 个正例统计。短测不加入正式训练看板。

旧第 33 轮离线样本的输出偏置加 0.0003 时，rank 0 的 Hinge 梯度范数从 28.0965 降至 0，冲量直接监督仍为 0.2004。新短测第 0 至 10 轮，普通组平均预测竖直力由 0.54 升至 65.35 N，有载支撑冲量 MAE 由 1.4324 降至 1.0482 N·s。第 10 轮空载脚预测合力均值为 51.00 N，28 个真实磕碰中门控前命中 15、误报 290，门控后命中 0、误报 7。第 1 轮准入检查剩余 6.79 GiB，第 10 和 20 轮重载后为 6.50–6.64 GiB，双卡均跳过第二张图。此阶段的接触精度仍不足以支持正式长训。

第 33 轮已完成，双卡均写出 `model_33.pt`。固定队列门控前后命中 324 / 35，768 条转移中 303 条奖励动作梯度范数低于 1e-8。普通组 614,400 个脚样本中，预测与真实竖直力均值为 142.01 / 164.29 N，支撑 MAE 为 0.5816 N·s，空载脚预测合力均值为 45.75 N。39 个真实磕碰中，门控前命中 31、误报 298，按概率大于 0.5 统计则命中 0、误报 3。真实正例门控概率中位数为 0.0948，连续罚分覆盖为 7.19%。同一检查点重算普通组配对回放，冲量与水平力差分同向比例分别为 64.72% 和 12.19%。前 34 轮跨过三次动作重载，未启用第二张图，整卡逐秒采样最低余量为 5,236 MiB，无非有限主损失、递归异常、无效深度或数值重置。

固定旧第 33 轮两卡的同一批 614,400 个脚样本做对照，旧、新第 33 轮模型的竖直力 MAE 分别为 165.58、83.35 N，支撑 MAE 分别为 1.5148、0.6181 N·s。42 个磕碰正例中新模型门控前命中 24、误报 288，门控后命中 1、误报 10。旧模型两项均为零。两次训练的恢复时点不同，此对照固定了评估样本，训练轨迹仍有差异。详见 `logs/analysis/v1_14_hinge/33_matched.json`。

两卡从第 34 轮恢复，第 35 轮检查空闲量为 7.549 和 7.583 GiB，均介于旧门槛 7.25 GiB 与新门槛 9.5 GiB 之间，实际均跳过第二张 Actor 图，保留主图和分批重计算。第 36 轮完成了恢复后的首次配对更新。

#### 2026-12-23 · v1.14 外部接触回归

GPU 8 的 `triview_v1_14_external_check` 会话在 `p-sonic-wm` 中从头运行 `triview_v1.14_external_check`，使用种子 42、动作库 `.local/motion_library_v9/train`、完整地形、默认双足、WM 和 Actor CUDA Graph。沿用上面的 Hinge 短测配置，单卡去掉分布式参数和动作预取，改为 `--num_envs=64 --max-motions=128 --buffer_steps=48 --warmup_steps=48 --wm_batch=32 --pi_batch=64 --max_iterations=2 --archive-iterations 1 2 --v1-audit-every=10`。保留 H=32、WM 窗口 8、每轮 10 次更新和 Newton 配对。控制台见 `logs/tmux/triview_v1.14_external_check.log`，存档与实采校验见 `logs/triview_v1.14_external_check/`。

新接触布局 `external_group_impulse_v2` 从原始接触点分离外力和自碰撞。两轮 3,200 条转移正常结束，共 20 次 WM 更新。无数值重置、递归异常或无效深度。主 Replay 每步 28 个冲量，配对存档每侧 28 个，精解双足 4 组。独立记录自碰撞点 3,176 个。外力和自碰撞力相加后对照 Newton 原生传感器，总力和法向力最大误差分别为 0.000244 和 0.000488 N。首批实测输入复算磕碰、滑移、非预期接触三项误差均为零。用 FK 重建的分阶段校验中，滑移最大奖励误差约 4.33×10⁻⁶。历史 776 个磕碰脚中剔除 24 个非纯地形样本，保留 752 个。

第 1 轮检查点在 GPU 8 用批量 16 做 eager 与 CUDA Graph 对照，结果见 `logs/analysis/v1_14_external_check/{wm,actor}.json`。控制器导出后重载验证通过。旧版 v1.14 允许单独加载控制器，禁止恢复混合接触监督的训练状态。此回归只验证采集、更新和奖励一致性，未进行正式长训或任务收益评测。


### 2026-12-23 · v1.14 外部接触正式长训

21:10 CST 在 GPU 8、9 上启动 `triview_v1.14_b2048_seed42`，tmux 会话为 `triview_v1_14_b2048_seed42`。使用 `p-sonic-wm`、动作库 `.local/motion_library_v9/train`、种子 42 和完整地形。从头训练 30,000 轮，轮次 0–29,999。沿用本页 v1.12 双卡命令，替换为 `--architecture=v1 --v14` 和上述运行名，指定 `--archive-iterations 1 34 100 500 1000 2000 5000 10000 15000 20000 30000`。额外保存第 0、33、99 轮。每 500 轮存档、同步审计及重载动作，`--checkpoint_keep=0` 保留全部存档。

每卡 1,024 环境、2,048 条动作，初始采集 9 步，设备回放容量 200 步，`--wm_only_iters=0`。WM 每卡 512×8、每轮 10 次更新，全局 Actor 批量 2,048，H=32，UTD 0.4。使用外部接触布局、双足 4 组精解、十帧 Actor、在线 Critic、WM 和 Actor CUDA Graph。控制台见 `logs/tmux/triview_v1.14_b2048_seed42.log`，存档、逐轮指标和事件见 `logs/triview_v1.14_b2048_seed42/rank_{0,1}/`。正式看板通过 `logs/formal/triview_v1.14_b2048_seed42` 读取。

启动验收已核对两个 rank 的 `model_0.pt`，布局均为 `external_group_impulse_v2`，组表哈希一致，首轮实际预采 9 步。两卡均已执行至第 23 轮，每卡 240 次 WM 更新，两种 CUDA Graph 均已启用。递归异常、无效深度、数值重置均为零。TensorBoard 的 6006 端口已加载两个 rank，每个 rank 各 874 个标量标签。

### 2026-12-24 · v1.15 双卡验收

GPU 8、9，环境 `p-sonic-wm`，动作库 `.local/motion_library_v9/train`，种子 42，完整地形，均使用上方 v1.15 配置与两个训练图，`--checkpoint_keep=0`。输出通过 `logs/<运行名>` 指向外部盘，控制台在 `logs/tmux/`，短测不加入正式看板。

- `triview_v1.15_check` 在会话 `triview_v1_15_check` 从头运行两轮。覆盖参数为 `--num_envs=64 --max-motions=128 --buffer_steps=48 --warmup_steps=48 --wm_batch=32 --pi_batch=128 --motion_reload_interval=2 --checkpoint_every=2 --max_iterations=2 --archive-iterations 2`。首轮两卡分别有 22、25 对有效安全标签。用 `triview_v1_15_check_resume` 在原目录指定 `--resume "$output/$run_name/rank_{rank}/model_1.pt" --max_iterations=4 --archive-iterations 4 --v1-audit-every=4`。第 2 轮重载动作，第 3 轮两卡周期审计均通过，见各 rank 的 `audit_3.json`、`paired_3.json` 和 `iterations.jsonl`。
- 第 1 轮检查点在批量 16 做 eager 与图执行对照，Actor 梯度相同，WM 最大相对误差 5.4e-11。三条配对响应分支含空批的梯度一致。GPU 7 上用同一检查点测试单机器人 500 周期。完整控制器捕图预热后，仅评分 P50/P99 为 1.40/1.52 ms，有界修正为 3.35/3.40 ms。输入已在设备，含 SONIC、适配器、缓存交接和同步，排除采集传输和首次捕图。见 `logs/analysis/v1_15_check/`。
- `triview_v1.15_batch_check` 在会话 `triview_v1_15_batch_check` 从头跑正式批量，改用 `--max_iterations=24 --archive-iterations 24`。每卡 1,024 个环境、2,048 条动作、WM 512×8 每轮 10 次，全局 Actor 批量 2,048，回放容量 200，首次采集 9 步。

两卡均完成第 0–23 轮并保存 `model_23.pt`。每卡完成 240 次 WM、24 次 Actor 和 480 次 Critic 更新。非有限损失、数值重置、递归异常和无效深度均为零。两版使用相同的外部接触组表。对照 `triview_v1.14_b2048_seed42` 同轮数据，详见 [短测统计](../logs/analysis/v1_15_check/)。

| 指标 | v1.14 | v1.15 |
|---|---:|---:|
| 第 19 轮普通组探索前残差绝对均值 | 1.7067 | 0.0723 |
| 第 0–23 轮上述均值的最大值 | 1.7067 | 0.0795 |
| 第 17–22 轮平均墙钟耗时 | 2.792 s | 3.000 s |
| 同期 WM / Actor-Critic | 1.020 / 1.428 s | 0.961 / 1.366 s |
| 同期动作价值训练 / Actor 更新幅度诊断 | 22 / 0 ms | 51 / 31 ms |
| 单卡 PyTorch 峰值分配 / 保留 | 8.39 / 11.89 GiB | 8.32 / 13.57 GiB |
| 采样时设备最小空闲显存 | 6.01 GiB | 0.63 GiB |

残差在两卡普通组有效转移和 29 个关节上平均，取加噪前的 `proposed_residual`。墙钟每轮取两卡较慢值，阶段时间取两卡平均，诊断时间已计入训练。第 19 轮 rank 1 释放第二张 Actor 图，当轮耗时 4.20 s，已计入均值。正式批量只积累 66 步回放，满回放和动作重载由 48 步小批量短测覆盖。尚需在正式批量下复核满回放显存、长期耗时、策略稳定性和 Newton 实际收益。

### 2026-12-24 · v1.15 正式长训

15:50 CST 在 GPU 8、9 启动 `triview_v1.15_b2048_seed42`，tmux 会话为 `triview_v1_15_b2048_seed42`。使用 `p-sonic-wm`、动作库 `.local/motion_library_v9/train`、种子 42 和完整地形，从第 0 轮训练到第 29,999 轮。沿用本页 v1.12 双卡命令，改用 `--architecture=v1 --v15` 和上述运行名，指定 `--archive-iterations 1 34 100 500 1000 2000 5000 10000 15000 20000 30000`。额外保存第 0、33、99 轮，每 500 轮存档、审计及重载动作，`--checkpoint_keep=0` 保留全部存档。

每卡 1,024 个环境、2,048 条动作，WM 每卡 512×8、每轮更新 10 次，全局 Actor 批量 2,048，H=32，UTD 0.4。回放容量 200 步，初始采集 9 步。启用 WM 和 Actor CUDA Graph，从首轮联合训练，单帧 Actor 初始学习率 1e-4。独立训练四步安全价值头，实采关闭推理修正。

控制台见 `logs/tmux/triview_v1.15_b2048_seed42.log`。两卡存档、指标和事件见 `logs/triview_v1.15_b2048_seed42/rank_{0,1}/`，正式看板入口为 `logs/formal/triview_v1.15_b2048_seed42`。

两卡首轮各完成 10 次 WM 更新，WM 和 Actor 图均已启用。两个 `model_0.pt` 均通过 v1.15 布局校验，回放各 9 步。首轮数值重置、递归异常及无效深度均为零。6006 端口的 TensorBoard 已加载两个 rank，启动核对时各 727 个标量标签。

### 2026-12-25 · v1.15 基线归档与 v1.16 正式训练

v1.15 经授权在完成 25,500 次迭代的检查点写入后停止。两卡最新的 `model_25499.pt` 均可读且通过布局校验，各含 200 步回放。两卡 `iterations.jsonl` 最后一条均为 25498，末轮审计和逐轮指标未确认完整。

启动 v1.16 前清理训练盘 `/mnt/disk_2/zikunzhuang/triview_logs` 的 TriView 旧训练检查点，删除 1,069 个路径（含里程碑硬链接），释放约 2.15 TiB。v1.15 正式训练两卡各留 0、33、99、499、999、1499、3499、4999、9999、14999、20499、22999、23499、23999、25499。含 L6 录像用的 23499、各次测试与诊断用权重和最新权重。另保留 v1.15 测试运行，详见[本机清单](../logs/analysis/v1_16_launch/cleanup.json)。旧版日志、视频和评测结果仍在，重跑已清理权重的历史评测需要另找备份。

- [v1.16](triview_v16_wm_plan.md) 先以 `triview_v1.16_check` 做 10 轮双卡启动检查，每卡 64 个环境、128 条动作、WM 32×8，全局 Actor 批量 128。两卡均完成更新和第 9 轮存档，辨识矩阵范数 18.8446、关节衰减 0.2083。第 9 轮 rank 0 适配器已通过导出和多步回读。CPU 全仓回归 413 项通过。
- 15:08:49 CST 在 GPU 8、9 从头启动 `triview_v1.16_b2048_seed42`，会话 `triview_v1_16_b2048_seed42`。使用 `p-sonic-wm`、动作库 `.local/motion_library_v9/train`、种子 42 和完整地形。沿用 v1.12 双卡命令，使用 `--architecture=v1 --v16` 和上述运行名，归档参数为 `--archive-iterations 1 34 100 500 1000 2000 5000 10000 15000 20000 30000`。每 500 轮保存并重载动作，`--checkpoint_keep=0`。
- 每卡 1,024 个环境、2,048 条动作、200 步设备回放，预热 9 步。每轮每卡 10 次 WM 更新，每次 512 条 8 步窗口。全局 Actor 批量 2,048，H=32，UTD 0.4，基础学习率 2e−4，Actor 初始 1e−4。关闭额外动作纠正。
- [正式控制台](../logs/tmux/triview_v1.16_b2048_seed42.log)、[两卡存档和指标](../logs/triview_v1.16_b2048_seed42/)、[正式看板目录](../logs/formal/triview_v1.16_b2048_seed42/)。首批实测输入核对每卡覆盖 1,024 个环境，总奖励最大绝对误差 2.98×10⁻⁸。该检查未覆盖完整落脚窗口和长期策略效果。
- 两卡 `model_0.pt` 均通过 v1.16 布局校验，实采 9 步。普通组每级恰好 64 个，纯 SONIC 组全部位于 0 级。首批辨识矩阵范数 19.0737，衰减 0.2407，两卡一致，尚在校准。前 10 轮每卡完成 WM 更新 100 次、Actor 更新 10 次，数值重置 0 次。两张 CUDA Graph 均已启用。启动核对时 GPU 8、9 进程分别占用约 18,222、19,316 MiB，6006 的正式看板已加载 rank 0 的 825 个标量标签。
