# TriView 的 DynaMimic 物理世界模型适配方案

2026-12-22 · 基于 v1.13 · 设计阶段，未改训练代码

**只替换特权物理动力学模型及其监督。** 冻结 SONIC、现有 Residual Actor、深度感知、RSSM 后验与先验、任务奖励、Critic 及部署接口继续使用 TriView。第一轮要回答的问题是，在相同策略结构和任务目标下，用接触力驱动的刚体动力学替换速度增量预测，能否改善 Newton 闭环跟踪。

本地对照为 `~/humanoid/Dynamimic`，提交 `635a385`。下文所称上游路径均相对 `supermimic/src/supermimic/`。采用其中的 `phys` 后端。上游训练的是 A3，本文仅复现其 WM 方法在 G1 上的实现，不以 A3 论文成绩作为本项目验收指标。

## 1. 固定策略与任务

| 部分 | G1 基线保持的行为 |
|---|---|
| [Residual Actor](../triview/rssm/controller.py#L29) | 522 → 256 → 256 → 29，单步绝对残差，零初始化输出层。输入为当前本体 93、SONIC 动作 29、task_command 编码 64、RSSM 记忆 192、后验 48 和深度特征 96。SONIC 继续使用自己的 10 帧历史 |
| [感知和部署](../triview/rssm/decoders.py) | 保留 Student 深度预处理、遮挡、噪声、相机时序、跨 rollout 记忆、三视角对齐及递归感知监督。Actor 和部署控制器都不增加高度图、真值线速度或接触力输入 |
| [奖励与终止](../triview/training/compact_task.py#L251) | 保留原有跟踪、地形交互、足部事件、稳定性、终止、动作平滑与残差代价，保留 Flat Identity 和 Upper Waist。权重、时间单位、掩码和奖励分组不变。继续用原有平滑代理梯度 |
| [策略学习](../triview/training/compact_trainer.py) | 完整 H=32 闭环 BPTT、在线 Critic、γ=0.99、λ=0.95、原有价值上界计算、梯度裁剪及更新顺序。保持原本的动作价值头隔离和默认关闭推理修正 |
| [采集](../triview/sim/runner.py) | 保留 Newton、完整地形及动作库、RSI、25% 纯 SONIC 平地采集、AR(1) 探索 σ=0.1、ρ=0.95、现有批量和训练调度 |

每帧仍执行 `a = a_SONIC + r_actor`。实采拟合用实际执行动作，含探索。想象用当前策略的最终动作。新 WM 内部的 35 维广义力残差只进入动力学方程，不是 Actor 的 29 维动作残差，也不传给执行器。

## 2. 对齐上游 phys 后端

| 环节 | v1.13 当前物理路径 | 目标物理路径 |
|---|---|---|
| 状态转移 | [ExplicitDynamics](../triview/rssm/decoders.py#L151) 直接预测 35 维速度增量，接触另行解码 | 预测各部位的四子步六维接触载荷和一份 35 维广义力残差。刚体方程计算下一状态 |
| 动力学输入 | 474 维，含上一动作、当前动作、扫描和接触几何 | 上游 `phys_backend/model.py` 的 `inputs`、`foot_features`。当前状态特征 71、实际动作 29、物理上下文 33、每部位 7 维、地形编码 64。K=14 时主干输入为 295 维 |
| 特权地形 | 原有 16×16 扫描供现有路径使用 | 仅物理 WM 新增上游 `tasks/terrain_heightmap.py` 与 `terrain_encoder.py` 的 21×21 局部高度图，间隔 0.1 m，中心为根位置，按根 yaw 对齐，相对根高度裁到 ±2 m。原扫描仍供 Critic 等现有使用方使用 |
| 网络输出 | 速度增量与任务辅助量 | 三层 1024、LayerNorm、SiLU，输出层零初始化。物理输出维度为 4×K×6+35。A3 的 K=15 对应 395，当前 G1 的 K=14 对应 371。按实际连杆表构建，任务读出另计 |
| 物理求解 | 由速度端点积分位姿 | 按上游 `heads` 和 `integrate`，法向分量非负，切向力受摩擦锥约束，力矩按力臂限幅。四份 5 ms 预测按相邻子步取均值，执行两次 10 ms 模型积分。Newton 实采仍为四次 5 ms |
| 时间监督 | 当前 8 个动作各自带 next_state，监督 8 次转移 | 上游 `learners/phys_learner.py` 使用 8 帧、7 次递归转移。只为物理损失取连续的 7 个动作和对应终点。感知分支保留原 8 步，Actor 仍为 32 步 |

可微物理求解按下式检查各项单位和方向。实际离散形式沿用上游隐式阻尼、执行器限矩和旋转积分。

$$
M(q)\dot v = \tau_{\mathrm{act}}+\tau_{\mathrm{passive}}-b(q,v)
 +\sum_{i=1}^{K}J_i(q)^\top W_i+\tau_{\mathrm{res}}.
$$

- 以本仓库的 G1 关节序、动作尺度、默认姿态、编码器偏置、摩擦、质心、惯量、阻尼、armature、PD 和限矩为准。按名字对齐连杆和关节，显式转换根角速度坐标系。先用 [actuator_target](../triview/training/compact_task.py#L178) 对照 Newton 实际关节目标，避免重复加入偏置。
- 上游 `phys_backend/dynamics.py` 含 A3 特定的关节和刚体假设。旧版 [ArticulatedStep](../triview/rssm/mechanics.py#L216) 的惯量与偏置计算有 no_grad，且接触映射针对足部。移植时以全身映射和保留矩阵、右端项梯度的求解为准。先用可微稠密求解对照上游 `fixed_spd.py`，再接缓存和图捕获。
- 物理 WM 每一步从**当前预测状态**重新查询地形和连杆几何。预测接触参与本步积分，不能套用 v1.13 先滚完速度再合批解码接触的优化。可按时间合批计算已经得到的监督误差。

## 3. 采集与监督

### 3.1 为物理转移保留原始四子步载荷

[BodyRecorder](../triview/sim/backend/wrench.py#L202) 已在 Newton 子步记录世界系力和关于连杆原点的力矩。目前 [桥接层](../triview/sim/bridge/compact.py#L370) 调用 [contact_targets](../triview/rssm/contact.py#L7) 压缩为 15 通道。为物理分支在聚合前另存 `[B,4,K,6]` 的地形接触标签，同时保留原有摘要与传感器真值。

按上游 `tasks/phys_contacts.py` 只累计机器人与地形的接触。若同一连杆同时发生地形接触与自碰，应在逐接触点累加时分流，来源位图无法拆开已经相加的力。原奖励路径仍接收原口径。Newton 记录的力矩已经移到连杆原点，不能重复加力臂项。核对世界系与起始根 yaw 系转换、作用力方向、N 和 N·m、子步次序及 reset 前后边界。

在 [Replay](../triview/rssm/replay.py) 标记字段版本、连杆有序表、坐标系和子步时长。K=14、FP32、每卡 1024 环境和 200 步时，仅新增载荷约 262.5 MiB/卡。旧摘要不能还原该字段。新实验从头采集，旧版保留加载、评测和部署导出能力。

### 3.2 物理 WM 的主损失

按上游 `learners/phys_learner.py`、`learners/wm_learner.py` 和 `phys_backend/model.py::contact_loss` 实现。

$$
L_{\mathrm{phys}} =
 L_{\mathrm{state}} + L_{\mathrm{wrench}}
 + 0.001\,\operatorname{mean}[(\tau_{\mathrm{res}}/5)^2].
$$

- [state_error](../triview/training/v1_loss.py#L37) 已与上游 GenCoord 对齐，直接复用。根位置、旋转、关节位置和关节速度分别使用 0.01、0.02、0.1 和 3.14 的尺度，旋转矩阵平方误差乘 0.5，按 70 个通道归一化。接触力误差除以 mg，原点力矩误差除以 0.1mg，每个部位把六维平方误差求和，再对部位、子步和有效转移求平均。按 `s_t, a_t, W_t, s_{t+1}` 对齐。禁止跨终止或重置拼窗口。
- 不再独立回归速度增量。为保留现有审计接口，可从相邻状态计算真实含义相同的速度增量。传感器 RSSM 原有感知监督独立保留。
- **WM 基线关闭正负差分训练**，沿用 `--response-coef=0`，同时关闭显式动力学和传感器两路 Newton Response Loss。保留独立评测。此选项不关闭 AR(1) 实采探索，也不改变独立 Action Value Head 的训练。若只想比较两种物理转移的因果效果，v1.13 对照也应关闭相同的响应项。
- 物理分支按上游优化器分组核对中间线性矩阵的 Muon 和其他参数的 Adam，沿用学习率 0.0002 和梯度范数上限 1。若拆分优化器，确保动力学参数不再被原 WM Adam 重复更新。感知、Actor 和 Critic 的优化器不动。

## 4. 本仓库特有的奖励适配

上游的地形合力包含切向摩擦。TriView 的足部法向力、接触事件及部分峰值还涉及自碰和传感器时序。仅凭地形六维合力矩无法唯一还原这些量。保留现有奖励所需的最少读出，与物理状态推进分开。

| 下游消费量 | 处理方式 |
|---|---|
| 跟踪、姿态、关节限位、身体位置和速度 | 从新状态做原有 FK，继续走 [TrackingTask.step](../triview/training/compact_task.py#L251) |
| foot_stumble、foot_slip | 保留双足末子步世界系合成法向力读出和现有阈值、门控。禁止把含摩擦的地形合力或单个竖直分量代入 |
| 触地时钟、支撑、落脚 | 保留双足四子步接触概率和载荷标志。保持真实采集的事件定义、历史和 reset 顺序 |
| undesired_contacts、feet_acc | 保留原峰值与踝关节加速度读出，按现有 Newton 标签监督。不能用 20 ms 平均加速度默认替代传感器值 |
| 动作变化、残差能量、平地与腰部正则 | 基于最终动作与 Actor 残差按原代码计算一次，不向这些项传入 WM 广义力残差 |

优先复用 [现有解码器](../triview/rssm/decoders.py#L217) 和 [足部法向力读出](../triview/rssm/contact_decoder.py#L111)。后者需要的 1024 维特征取自主干末层，35 维增量从积分前后速度按原坐标约定求差，禁止直接填入同维的广义力。物理主干的状态推进只使用上游的载荷与广义力。保留奖励必需的标签和损失，独立记录。

建议在拟合奖励读出时对输入的主干特征、预测状态和速度差停止梯度，使物理主干只接受三项主损失。Actor 想象时冻结网络参数，保留奖励对动作和预测状态的导数。WM 不追加磕碰阈值监督，Actor 的 foot_stumble 奖励完整保留。

## 5. 实施与验收顺序

1. **先验证物理接口。** 在 [runner](../triview/sim/runner.py#L360) 独立选择新物理后端，避免借用 action_value、dual_response 或 stumble_coef 控制其他路径。固定 Actor 输入与权重，对比两版动作输出。向同一奖励函数注入相同 Newton 状态、时钟和传感器真值，逐项核对奖励、终止和记忆更新。
2. **再做真实载荷回灌。** 先令广义力残差为零，用 Newton 动作和真实子步载荷检查静立、腾空、落脚、楼梯及非足接触。分开记录积分器、接触预测和奖励读出误差。对平滑样本核对动作、惯量矩阵和右端项的自动微分与中心差分。
3. **接通完整闭环。** [WM 损失](../triview/training/v1_loss.py#L48)、[想象](../triview/training/physical_rollout.py#L15)、诊断和动作价值配对共用同一物理转移。保持原来的 sensor.advance、后验更新、相机和 SONIC 历史。验证 eager 与图重放、两卡有效样本计权、断点恢复、旧版兼容及导出。零 Actor 残差时仍精确回到 SONIC。
4. **一组 G1 主实验。** 按 [v1.13 训练规模](training.md)保留每卡 1024 环境、2048 动作、512 个 WM 窗口、全局 Actor 2048、每轮 10 次 WM 更新、9 步预采和 seed 42。先看相同起点与动作下的 1、7、32 步漂移、接触切换和奖励误差。长训按相同轮次与墙钟比较，报告显存、稳态和含审计的耗时，不能直接沿用 v1.13 的速度。
5. **最终用 Newton 评测。** 沿用 [20,758 回合协议](evaluation.md)，比较原生 Actor 的成功率、硬终止、进度失败、MPJPE-L 和分地形表现。v1.11 第 5999 轮为 81.52%，Depth Student 89.88%，Teacher F 90.30%。同评测清单的 v1.13 成绩单独列出，不能用短测代替。
