# TriView V1 单步残差、连续记忆与递归观测监督

本文是基于当前 V6 的实施方案。单步对照可直接用现有代码运行。连续记忆和递归观测监督是待实现的训练改动。下文建议用 V7 标识新增 Replay 格式，算法名称保持 TriView V1。

## 1. 先固定实验边界

| 量 | 建议首轮取值 | 用途 |
|---|---:|---|
| N | 1 | 每 20 ms 输出一次 29 维绝对残差 |
| H | 32 | Actor 在 WM 中闭环重规划 32 次，优化未来 640 ms 的回报 |
| W | 8 | WM 每个训练窗口使用 8 个有真实标签的转移 |
| SONIC 历史 | 10 帧 | 冻结基础策略原有的输入协议 |
| RSSM 状态 | 同一环境的整段连续轨迹 | 跨采集轮次传递，物理轨迹中断才清零 |
| K | 建议先取 32 | 从历史状态用当前参数重新过滤的最大步数，控制旧状态误差和开销 |

保持 V6 的观测、奖励、Critic、折扣、学习率、数据采集频率、探索、课程和 300 轮 WM 预热。保留全闭环残差能量 0.25、仅按有效平坦样本归一的 Flat Identity 0.03、上身与腰部正则 0.01。训练校正保持关闭。首轮不同时引入时序融合、硬限幅、Critic 梯度缩放或新的奖励项。

## 2. 单步残差可以先单独验证

在 [训练文档](training.md) 的 V1 绝对残差训练命令中，使用下列参数替换相应选项。另取新运行名，从头训练。这里仅列参数差异。

~~~text
--architecture=v1 --residual-head=absolute --train-correction=none
--forecast-steps=1 --chunk-consistency=0 --nominal-coef=0
--wm_window=8 --horizon=32
~~~

当前入口保留默认的 action_chunk=True。传入 --no-action-chunk 会被 V1 配置校验拒绝。--forecast-steps=1 已足以令绝对头只输出一帧。--wm_window、--horizon、命令的 10 帧窗口和 frame_skip 各自独立。V6 续训时要复用原损失系数，不能假设 CLI 自动恢复全部非默认参数。

### 2.1 执行与训练

每个控制周期都重新计算残差和最终动作。

$$
x_t=[o_t^{93},a_t^{base,29},e(c_t)^{64},h_t^{192},z_t^{48}],\quad
r_t=f_\theta(x_t)\in\mathbb R^{29},\quad
a_t=a_t^{base}+r_t .
$$

保留 426 → 256 → 256 的共享网络与零初始化的 256 → 29 输出层。按现有缩放处理输入。删除四帧残差输出与四帧 Nominal 预测后，少 232 个输出单元，减少 59,624 个参数。内部允许继续使用 [B,1,29]，控制边界使用 [B,29]。每一步仍从冻结的 SONIC 计算当前基础动作。

实采在 r_t 上叠加 AR(1) 偏移，σ=0.1、ρ=0.95。传入下一时刻本体和 RSSM 的是实际执行动作。想象、评测和部署不加探索。奖励记忆保留 previous_residual，继续计算低速残差变化惩罚。Actor 不重新接入显式残差或速度。

每个想象步执行一次单步策略。训练保留物理回报、末端 Critic、折扣能量、Flat Identity、上身与腰部正则。删除单步模式下的 Nominal MSE 与 Chunk Consistency。保留已有三组 Reward Head 的独立监督和梯度隔离。

### 2.2 代码清单

| 位置 | 已有能力与建议改动 |
|---|---|
| [train.py](../scripts/rsl_rl/train.py)、[runner.py](../triview/sim/runner.py) | 新 V1 absolute 运行默认 N=1，按 N 解析两项辅助系数。N=1 默认均为零，显式冲突参数给出明确错误。N>1、旧二次头和 FiLM 保留历史语义。CLI 先区分未指定值，再根据检查点或新运行解析。 |
| [controller.py](../triview/rssm/controller.py)、[decoders.py](../triview/rssm/decoders.py) | 复用现有 N=1 的 nominal=None 分支。以实际 N 判断是否启用尾帧，统一策略、配置和导出。不要全局更改旧模型的默认头宽。 |
| [physical_rollout.py](../triview/training/physical_rollout.py) | 单步路径直接收集 d.residual，按 [H,B,29] 堆叠。跳过 forecasts、尾帧配对和未使用的内层打分。N=1 时需要 H+1 个 context，包括末端 Critic 的参考。检查 H=32 不会变成 31。 |
| [compact_trainer.py](../triview/training/compact_trainer.py)、[runner.py](../triview/sim/runner.py) | 保留 nominal_batch 仅在 N>1 时提供的逻辑。单步跳过无意义的尾帧梯度、chunk MSE 和 nominal 指标。若共享返回元组需要占位，使用同设备标量零。保留各正则独立的跨卡分母。 |
| [v1.py](../triview/sim/logging/v1.py)、[actor_graph.py](../triview/rssm/actor_graph.py) | 检查单步没有空切片求均值，也不依赖 nominal 参数存在。统计首帧输出梯度及裁剪前总梯度。保持图返回结构固定。 |
| [export.py](../scripts/export.py)、[eval_v1.py](../scripts/diagnostics/eval_v1.py) | 保留控制器输入输出和 reset 协议。兼容字段 previous_base、last_residual 可以保留，不送回 Actor。V6 五帧检查点按原形状加载，单步实验不直接复用五帧优化器状态。 |

### 2.3 已完成的离线核验

用 tv1_abs_v6_check 的 rank 0、model_3.pt，在 CPU 上取 16 个真实 Replay 起点，固定随机噪声、WM、Critic、命令和共享特征。将旧头前 29 行权重与偏置复制给测试用单步头。排除旧版两个辅助损失后，两条路径在 H=32 下同有 477 个有效转移，逐步奖励、有效掩码、第一层权重梯度及首帧输出权重梯度的最大绝对差均为 0。这只验证路径等价性，不代表训练结果或泛化能力。

## 3. 跨 rollout 保留 RSSM 状态

### 3.1 统一时间索引

[runner.py](../triview/sim/runner.py) 中实采的 sensor_memory 已跨 collect 调用保留。当前差异来自 [RSSMReplay](../triview/rssm/replay.py) 和 [BeliefFilter.burn_in](../triview/rssm/model.py) 从零开始过滤最多 9 个转移，Actor 侧还与 SONIC 的 10 帧历史绑定。

每个环境独立维护记忆。帧下标以执行动作的时刻为准。

~~~text
h_t                         处理当前观测前的 GRU 状态
z_t = posterior(h_t, o_t)   当前观测后验的均值
a_t                         经过探索和执行端处理的真实动作
h_{t+1} = GRU(h_t, z_t, a_t / 3)
~~~

在 observe 之前保存 h_t，采集完成后将它与同一行的 sensor[t]、action[t] 一起写入 Replay。只保存 h_t 即可，z_t 用当前参数与当前观测重新计算。不得用 h_{t+1} 初始化第 t 帧，也不得重复消费 o_t。部署缓存仍按现有 observe/commit 顺序运行。

### 3.2 推荐实现

采用按环境连续的前向记忆、带状态的随机训练窗口和截断反向传播。保留随机 Replay 采样，绝不把上一个随机 minibatch 的最终状态传给下一个 minibatch。

1. 给 V7 Replay 增加 rssm_h_in，形状 [memory_dim]，FP32，采集时停止梯度。额外记录采集时的 WM 更新序号，统计状态陈旧程度。200 步、1024 个环境、192 维 FP32 每卡增加 150 MiB，另计序号。沿用现有字节预算重算可用步数并记录。
2. 对训练起点 t，向前找最多 K 个有效、相邻且同环境同 episode 的转移。设最早可用帧为 s。以已保存的 h_s 为初值，用当前参数重新过滤 s 到 t−1 的真实观测与实际动作，再用 o_t 计算当前后验。s 是真实新回合起点时 h_s 必须为零。若环形缓冲已覆盖更早数据，使用最早可用行的状态。若 t 没有可用前缀，直接使用可信的 h_t。
3. 以固定形状存前缀、初始状态和逐步布尔掩码。左侧补齐帧不更新 GRU。每对相邻行都检查 valid、continuation、episode_id 与 episode_step。不得从断点另一侧取前缀。新版本缺失必要状态应报错，避免把错误静默变成零初始化。
4. WM、Actor、审计共享同一取前缀函数。SONIC 单独拿最近 10 帧，沿用 episode 起始帧补齐规则。当前帧可作为前缀末行，burn_in 只消费末行之前的转移。
5. 历史锚点不接旧计算图。建议先对较早的 K−9 步使用 no_grad，WM 最近最多 9 步保留现有可微过滤，再对 W 步损失反传。这样可单独检验连续记忆。Actor 从真实起点恢复状态时不追溯真实历史的梯度，进入 H 步想象后保留闭环 BPTT。想象末状态永不覆盖真实状态。

K 是当前参数重新过滤的长度。比如回合第 600 步，可从第 568 步保存的 h 开始，重算 32 步。h 已经携带之前的历史。固定权重时应与从回合起点连续过滤相同。训练期间权重会改变，因此这是近似恢复。若误差持续偏大，先对照 K=64 与更频繁的状态刷新，再评估保存整段原始观测重算的开销。

### 3.3 何时清零

| 事件 | 处理 |
|---|---|
| 普通采集段结束、迭代切换、参数更新、Replay 环形覆盖 | 连续状态保留。跨优化器更新不保留旧计算图。 |
| 随机取出另一段 WM 或 Actor 样本 | 从该样本自己的历史恢复。 |
| 跌倒、真实超时重置、短动作播放结束后重置 | 终止步保留真实终点标签。下一个回合首帧清零，只重置对应环境。 |
| 数值无效、物理状态跳变、continuation=False | 切断该环境的前后轨迹，不能把无效历史带到下一帧。 |
| 动作重载导致环境重建、当前续训逻辑重置仿真器 | 保留旧 Replay 的历史锚点，新的在线状态清零并分配新 episode ID。 |
| 想象到达 H、WM 监督窗口结束 | 结束局部计算图，真实环境状态不变。 |

超时是否允许 Critic bootstrap 与下一回合是否需要清空 RSSM 是两个独立判断。沿用当前超时价值处理。保持既有 RSI、运动起点、20 秒回合与评测起点协议。

### 3.4 受影响的代码

- [runner.py](../triview/sim/runner.py)、[compact_collector.py](../triview/training/compact_collector.py) 负责保存与当前传感器严格对齐的 h_t 和更新序号。保持 reset 与 replay continuation 一致。
- [compact_replay.py](../triview/training/compact_replay.py)、[rssm/replay.py](../triview/rssm/replay.py) 按版本分配字段。给 WM 和想象起点提供相同的过滤前缀接口。保留 SONIC 自己的 history。
- [model.py](../triview/rssm/model.py)、[compact_loss.py](../triview/training/compact_loss.py)、[compact_trainer.py](../triview/training/compact_trainer.py) 为 burn_in、CompactBatch、CompactStart 增加可选初始状态与有效前缀信息，并更新 V1 所有调用点。旧版仍走原路径。
- [actor_graph.py](../triview/rssm/actor_graph.py) 目前硬编码了前缀和 context 的输入下标。新增张量需同步调整打包、解包、签名及 warmup。避免把某一批的 h 捕获到闭包中。[dynamics_graph.py](../triview/training/dynamics_graph.py) 按 dataclass 字段复制，需要检查新增字段在不同批次正确刷新。
- [audit_v1.py](../scripts/diagnostics/audit_v1.py) 当前从最老行开始，通常没有历史可过滤。增加中段起点、靠近 reset 起点和不同 K 对照，分别报告样本量。

## 4. WM 增加递归观测监督

### 4.1 目标与数据来源

[v1_loss.py](../triview/training/v1_loss.py) 当前含真实传感器后验、特权后验与开环先验。Actor 在 [physical_rollout.py](../triview/training/physical_rollout.py) 中会重建下一物理状态，并据此重新生成 93 维本体与 144 维深度，再进入下一次 posterior。新增分支复用该反馈过程，共享 WM 参数，无新增部署网络。

第一版使用 **真实执行动作序列 + 递归生成的观测**。给定真实起点，用 Replay 的 action[t] 保证动力学输入和标签对应。未来动作来自同一采集轨迹，未来真实观测只用于监督或独立的 teacher-forced 分支。若改成当前 Actor 重新选择动作，原轨迹 next_state 将不再是该动作的正确标签。

### 4.2 单个窗口的前向流程

~~~text
belief = 由连续记忆和起点真实观测恢复的后验
state  = 窗口起点的真实物理状态
对 j = 0 … W-1：
    action = replay.action[:, j]
    h_next = sensor.advance(belief, action)
    prop67 = sensor.proprio(h_next)
    state_next = reconstruct(state, prop67, defaults)
    对齐同一行的 next_state、next_depth、body_contact 等监督标签
    若仍有未来有效步：
        frame93 = provider.proprio(state_next, action)
        torso_pose = FK(state_next, physics)
        depth144 = terrain.camera(torso_pose)
        belief = sensor.observe(h_next, frame93, depth144)
    state = state_next
~~~

- 第一步与现有真实后验转移相同，复用结果。新增损失从第 2 步开始。每一步的输入只能依赖起点、已执行动作、预测状态和训练环境固定的场景信息。
- 67 维预测含基座线速度。进入 Actor 和传感器后验的仍是 93 维本体，其中包含上一实际动作。使用同一套关节默认值、坐标变换、噪声和深度裁剪。不要将仿真真值线速度拼入部署观测。
- 首版按预测躯干位姿查询同一个地形相机。当前 [TorsoDepth](../triview/sim/terrain/mesh.py) 在 no_grad 下工作。保留通过 GRU、本体预测、状态重建与后验的梯度。深度预测头继续直接拟合真实 next_depth。将深度头输出作为反馈会改变输入分布，留作后续对照。
- 真实轨迹结尾和任何断点之后均不计损失。沿用 batch.mask()。先防止无效行进入网络、FK 和相机，再做损失掩码。额外统计预测非有限值与无效查询，避免仅过滤误差大的预测。CUDA Graph 内用固定形状循环和张量掩码。
- 保持真实后验、特权后验、先验、三者 KL 和 Reward Head 现有训练路径。递归分支只更新 WM。不要重复计入奖励头监督，也不要将预测奖励接入 Actor。

### 4.3 损失与多卡

建议先复用当前的本体、深度、接触、运动学与根位姿重建损失及各自单位。递归接触直接用共享 contact 和 ankle 解码器在 h_next 上计算。原有损失保持不变。新增项与原有损失共用整个窗口的有效转移总数 M 作为分母。

$$
L_{\rm WM}=L_{\rm old}+\lambda_{\rm rec}
\frac{\sum_{b}\sum_{j=1}^{W-1}m_{b,j}\,\ell_{\rm rec}(b,j)}
{\max(1,M)},\qquad M=\sum_b\sum_{j=0}^{W-1}m_{b,j}.
$$

这里按零起始下标跳过第一步。保留同一分母后，现有按有效步数跨卡加权仍成立。单独记录按递归有效步数计算的 MAE。若改用递归有效步数作为优化分母，需单独跨卡合并该分子与分母，不能复用原 WM 的单一权重。

建议增加 wm_recursive_coef，0 表示完全绕过新增分支。实验初值可用 0.25，尚未调参。先在 W=8 的每次 WM 更新里训练，验证资源开销。需要更长时域时再单独对照 W=16。第 16、32 步先做独立回放审计，不将 8 步监督描述为覆盖了 32 步。

### 4.4 工程落点

1. 从 [physical_rollout.py](../triview/training/physical_rollout.py) 提取预测状态到下一观测的共享逻辑。允许 WM 仅做所需的 FK 和相机查询，避免引入整套奖励计算。显式传入 provider 或同等配置，核对训练噪声和物理参数。
2. 在 [v1_loss.py](../triview/training/v1_loss.py) 实现独立递归分支。将现有解码误差计算提取为可复用函数，保持原分支的均值维度、权重与名称不变。系数为 0 时跳过额外随机采样。
3. [compact_loss.py](../triview/training/compact_loss.py)、[dynamics_graph.py](../triview/training/dynamics_graph.py)、[runner.py](../triview/sim/runner.py) 同步配置和 CUDA Graph 输入。可在捕获外准备固定形状的观测噪声并随 batch 刷新。核对 eager 和 graph 梯度、峰值显存、每轮耗时。
4. 记录相同起点、动作与有效样本上的 prior 和 recursive 误差。优先看第 2、5、8、16、32 步的线速度、根位置、足位置、深度与接触。分别报告解码器深度与重建位姿再投影深度。

## 5. 兼容、测试与实验顺序

### 拟新增的训练选项

这些选项尚未接入 CLI。建议将状态恢复模式和重算长度分开，避免把零步重算误解为零记忆。

| 建议选项 | 行为 |
|---|---|
| `--rssm-history-mode=zero_prefix` | 复现 V6 的零初始状态和最多 9 步历史 |
| `--rssm-history-mode=episode` | 使用对应环境和历史帧的连续记忆锚点 |
| `--rssm-refilter-steps=32` | episode 模式下最多重算 32 个转移。设为 0 时直接取当前帧保存的 h，供陈旧状态消融 |
| `--wm-recursive-coef=0.25` | 启用额外递归监督，第一轮与现有 WM 窗口共用 W。设为 0 完全关闭 |

训练日志保存解析后的有效配置。加载旧检查点时，按旧版行为恢复并剔除无关新字段。新实验的状态模式、过滤长度、损失权重不能在普通续训时静默切换。

### 检查点和部署

只启用 N=1 的现有路径仍可保存为 V6。新增回放字段后建议 runner_version=7。元数据保存 N、K、WM 监督步数、记忆恢复模式、递归系数与传感器协议。更新配置解析、版本白名单、schema、恢复校验、审计和导出。旧版加载时保留原配置字典形状与 Replay 字段集合。不能将 V6 的缓存缺失默认为已具备连续记忆。新版本从头训练，旧版本保留续训、评测与导出。

线上只维护每个环境的当前 RSSM 状态和原 SONIC 历史。历史锚点、仿真地形查询、监督标签和长前缀重算均为训练侧能力。

### 应补充的回归

| 测试 | 通过条件 |
|---|---|
| 单步头 | 无 nominal 参数和尾帧损失。零输出回到 SONIC。H=32 重规划 32 次。相同首帧权重下，去除辅助目标的物理梯度与原路径一致。 |
| 跨段过滤 | 固定权重，将同一轨迹分成多个采集段、窗口与随机起点。恢复的 h、z、首步残差与连续运行一致。包含长于 Replay 容量的轨迹。 |
| 多环境断点 | 仅部分环境跌倒、超时、换动作、无效或重置。其他环境状态连续。旧回合的最后有效标签保留。 |
| 递归因果性 | 修改未来真实 sensor，不影响递归预测。修改未来动作只影响使用该动作及之后的预测。修改终止后数据不影响损失与梯度。 |
| 反向传播 | 末步递归损失能传至早期 h、posterior、GRU 和 proprio_head。Actor、Critic、冻结 SONIC 与独立 Reward Head 无新增梯度。 |
| 双卡与 CUDA Graph | 一卡无递归有效步、两卡分母不同、连续更换前缀与初始 h 时，对齐合并批次的 eager 梯度。验证不同次 graph replay 会使用新输入。 |
| 续训与导出 | 新旧版本各自载入。新物理环境不会接上旧的在线 h。导出控制器多帧实测含 reset 与执行偏差，输出与 eager 逐帧对齐。 |

建议覆盖 tests/test_triview_v1.py、tests/test_triview_rssm.py、tests/test_training_distributed.py、tests/test_entrypoint.py，并扩展 scripts/diagnostics/audit_graph.py 和 audit_v1.py。

### 推荐实验

| 顺序 | N | 记忆恢复 | 递归监督 | 要回答的问题 |
|---|---:|---|---|---|
| A | 1 | V6 原方式 | 关闭 | 移除未来动作辅助任务后能否稳定训练 |
| B | 1 | 连续状态加 K=32 重算 | 关闭 | 训练起点与连续过滤差异是否缩小 |
| C | 1 | 同 B | W=8，建议系数 0.25 | 递归预测误差和 Newton 闭环表现能否一起改善 |

保留 V6 的 N=5 作为历史或同期对照。A 与 N=5 的差异包括 Nominal 和一致性两项辅助任务。若只跑两组，先 A 和 C，可测组合效果，无法归因到单项。

每 500 轮固定样本比较状态恢复误差、模型版本年龄、递归预测漂移、想象与实采残差、Actor 梯度及 Critic 末端回报。V1 目前没有进入 switch_cuts 下的 actor_prefix_stats，建议将回报分解独立启用。跨卡成功率、平地成功率和跌倒率按对应结束回合数加权。

先完成小规模闭环、图捕获和续训验收，再观察第 500、1000、2000、3000、5000 轮及更长训练。用相同动作、起点、地形和种子做无探索 Newton 配对评测，保留 base 与 none，分别报告完整回合和截断。短测只判断链路正确性。

### 离线原型的验证边界

在同一份 V6 短测 Replay 上，固定 WM 参数从缓冲起点重新过滤，保存中间 h 再从第 64 帧之前 9 或 32 步恢复。两种恢复与连续计算的状态最大绝对差均为 0。该结果不覆盖训练中 WM 权重漂移，也未测试真实跨环覆盖。

另以 16 条序列、8 个有效转移做本体递归监督原型。第 2 至第 8 步的损失向首步 h、后验网络、GRU 和本体解码器均传回非零梯度。该原型未接入正式训练，没有验证完整多任务损失、CUDA Graph 性能或长训效果。
