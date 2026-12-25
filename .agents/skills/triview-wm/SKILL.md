---
name: triview-wm
description: 在 TriView-WM-RL 仓库修改 RSSM、残差策略、Newton 实采和想象训练，启动或恢复 GPU 实验，检查训练健康，评测、导出控制器及记录实验时使用。
---

# TriView WM

默认用中文沟通，保留参数、指标和文件名原文。下文代码路径相对仓库根目录。

- 环境、资产与动作库见 [docs/setup.md](../../../docs/setup.md)。
- 启动、续训和导出命令见 [docs/training.md](../../../docs/training.md)。先核对运行记录对应的版本，历史命令可能覆盖现行默认值。
- 启停实验、管理日志和恢复检查点时读 [训练操作](references/training.md)。遵循 [AGENTS.md](../../../AGENTS.md) 的启动、RSI 和回合采样约定。
- 回放审计、梯度与性能验证见 [诊断工具](../../../scripts/diagnostics/README.md)。

## 版本标注

- TriView WM 当前属于 **v1 大版本**。当前实现为 **[v1.15](../../../docs/triview_v15_wm_plan.md)**，训练使用 `--architecture=v1 --v15`，检查点标记为 `runner_version=15`。版本号按主次版本两段处理，保留末尾的 0。用户沿用旧简称 V10 时按 v1.10 理解。
- 对外回复、实验记录、训练目录和 TensorBoard 标签统一写完整版本号，例如 `triview_v1.12_b2048_seed42`。tmux 会话名将点替换为下划线，例如 `triview_v1_12_b2048_seed42`。
- 正式 TensorBoard 默认只展示主实验的 `rank_0` 曲线。每个主实验只保留一个看板入口 `logs/formal/<运行名>/rank_0`，指向 `../../<运行名>/rank_0`。短测、诊断和独立对照分支默认不加入。所有 rank 的原始事件、指标与检查点照常保留，健康检查仍逐卡进行。详见[看板操作](references/training.md#正式-tensorboard)。
- 保留现有 CLI、文件名、旧实验路径和检查点字段。v1.12 对应 `--architecture=v1 --v12` 和整数 `runner_version=12`，v1.11 对应 `--architecture=v1 --v11` 和整数 `runner_version=11`，v1.10 保留 `--v10` 与 `runner_version=10`，引用这些标识时使用原文。

## 研究与方案决策

### TriView WM 技术路线（项目原则）

- 架构设计、性能诊断和改进建议都以 TriView WM 为主线。Actor 通过可微世界模型进行闭环想象，利用预测物理回报与价值尾项，经 BPTT 直接取得策略梯度。保留冻结 SONIC 和可部署的深度残差策略。
- 不提出或实施回退到 PPO、PPO 微调、用实采策略梯度替代 WM 梯度，或关闭想象梯度的训练方案。Newton 实采用于学习和校准 WM、校准 Critic、验证动作干预收益与独立评测。遇到模型偏差，优先改进动作条件动力学、接触预测、闭环多步监督和尾值校准。
- 优先保留 WM 直接梯度和训练耗时优势。方案要说明计算开销，并在相同硬件、批量和评测协议下记录每轮耗时、显存及达到目标成功率的墙钟时间。历史加速比只作项目经验，不作为新配置的实测结论。
- [v1.10 方案](../../../docs/triview_v10_wm_plan.md)以原仓库 Depth Student `model_29999.pt` 的训练快照为准，对齐相机、遮挡、噪声、裁剪、分辨率、归一化和历史时序。在实采、回放、WM 想象、评测与导出逐项核验。感知对齐不要求引入 Teacher 或改变策略优化算法。

### 基础策略可替换性（项目原则）

- 从 v1.15 开始，Residual Adaptor 必须独立于基础策略的任务命令、内部网络结构和参考运动表示。基础策略自行处理 `task_command` 和私有输入。适配器只通过标准化的感知与动作接口交互，允许接收当前 `base_action` 和上一实际执行动作。禁止传入命令、编码后的命令、参考轨迹、跟踪误差、基础策略私有 latent，或把它们藏入观测和缓存。
- 该边界覆盖 Residual Actor、在线 RSSM 状态更新、传感器后验、先验和任何部署侧价值或动作修正路径。RSSM 用本体、外部感知和自身记忆估计状态，用实际执行动作推进记忆，预测时可使用候选动作。训练专用奖励、Critic 和独立诊断可读任务参考，其特征不得进入适配器。历史版本按原契约恢复。
- 实采、回放、想象、评测和导出使用相同的适配器接口。固定观测、基座动作、执行反馈和缓存，单独改变参考命令，适配器的残差和记忆必须不变。独立部署包不依赖 SONIC 权重或命令格式。更换机器人本体时另行核对关节顺序、维度、尺度和控制语义。

### 方案决策

- 有可靠的论文原文、消融实验或官方实现支持，且适用于当前任务的做法，直接纳入本轮主方案。不要把“先跑完当前版本，失败后再考虑”设为前提。已有明确依据时给出首选方案，把对照和验证安排在同一轮。
- 简明说明证据、与当前代码的关键差异、具体改动和验收指标。区分文献结论与本仓库的工程选型。只有真实依赖或证据冲突影响方案时才说明取舍。
- 用户要方案时直接交付方案。修改训练代码、启动实验按用户授权范围执行。

## 修改代码

- 从 `scripts/rsl_rl/train.py` 追到 `triview/sim/runner.py`，核对 CLI、配置解析、按 rank 拆分后的实际批量和检查点元数据。v1 需显式传 `--architecture=v1`，入口默认是 FiLM。保留旧检查点的架构和归一化语义。
- Newton 传感器和仿真状态由 `triview/sim/` 与桥接层读取。模型、策略和损失接收张量。部署按上面的基础策略可替换性原则隔离参考命令和特权信息。
- [v1.15 方案](../../../docs/triview_v15_wm_plan.md)采用 458 → 1024 → 1024 → 512 → 256 → 29 单帧残差 Actor，四个隐藏层均用 LayerNorm 和 SiLU。Actor 初始学习率 1e-4，随原调度按 0.5 倍衰减，其余优化器不变。仅在 WM 拟合时隔离特权接触监督到运动主干的梯度。Actor 想象时冻结 WM 权重，保留接触奖励到动作的完整可微路径。
- v1.15 方案中在线 RSSM 每周期从真实后验闭环预测 4 步。首步用候选动作，第 2–4 步按各分支预测本体、视觉和先验调用真实基座预演与同一 Residual Actor 重算动作。基座私有命令和历史只在基座侧处理。禁止保持旧动作、复用其他分支的未来动作或递归调用修正。在线求导保留后续策略对预测输入的导数，修正后从同一快照完整重算。只执行首步，推演不写回真实记忆。见 [四步闭环方案](../../../docs/triview_v15_wm_plan.md#31-四步闭环预测与动作重算)。
- 509 维安全价值头用第 4 步先验评估首动作，监督为 32 步 Interaction 与 Stability 折扣回报。保留依赖参考动作的组内奖励，参考可用于训练计算标签，禁止作为适配器和安全头的输入。安全标签排除 Tracking 和任务 Critic 尾值，当前步控制代价独立解析。Actor 与训练 Critic 继续优化完整任务。
- 历史实验 v1.12 从头训练用 `--architecture=v1 --v12 --stumble_coef=2.0 --response-coef=.1 --response-epsilon=.03`。仅对齐深度的对照用 `--response-coef=0`。双卡每卡 1024 环境、2048 动作、512 个 8 步 WM 窗口，全局 `--pi_batch=2048`，200 步 GPU 回放，两张 CUDA Graph。预采 9 步计入第 0 轮，此后交替采 2、3 步。每轮先做 10 次 WM 更新再更新独立传感器动作价值头、Actor 和 Critic，`--wm_only_iters=0`。
- [v1.12 方案](../../../docs/triview_v12_wm_plan.md)用完整 H=32 BPTT。24 GB 卡每卡按两批 512 个起点重计算，共用全局有效起点、步数和平地步数，保留一次参数更新。前 100 次有效正动作梯度 P99 的中位数固定为后续阈值。检查 `prefix/`、`action_grad/` 和 `norm/`。Critic 以 0.01 更新统计，在两网等价变换首层后回归。
- v1.12 末子步冲量只替换双足 7:10 通道。保留两条 Newton 响应监督，另用实采净回报和每 8 轮每卡最多 32 对想象干预独立训练传感器动作价值。检查 `action_value/`、`audit/stumble/` 和 `audit/paired/action_value/`。默认原生动作，`--value-step bounded` 仅推理时启用，按检查点标定并单独导出、评测。命令见[测评](../../../docs/evaluation.md)。禁止用 v1.11 权重部分初始化 v1.12。
- [v1.11 方案](../../../docs/triview_v11_wm_plan.md)沿用 v1.10 感知及部署接口。训练中 Actor 在 H=32 上分为 4 个 8 步段，逐步裁剪动作梯度，前 100 次有效更新标定阈值。保留参数裁剪。Critic 混合完整想象 λ-return 与近期普通环境 Newton 净回报，目标网络每轮有效更新后做一次 EMA。仅想象绊脚项使用末子步接触概率逐脚加权。
- v1.11 的特权动力学、传感器后验和先验共用单步 Newton 正负响应对。后验与先验等权，查看 `wm_sensor_response/`、`audit/paired/response`、`audit/paired/gradient`、`audit/paired/along_gradient`、`audit/paired/value`、`audit/stumble`。部署保持原生单步残差。
- v1.10 至 v1.12 共享 96 维视觉特征，Actor 每步由 522 维输入预测 29 维绝对残差。冻结 SONIC，无硬限幅、Nominal Head、尾帧一致性和显式残差历史。v1.9 保持 426 维输入。历史检查点按原配置恢复、评测和导出。
- v1.10 至 v1.12 每 8 个实采控制步用独立 Newton 分支生成配对标签，先核对同动作副本与主环境，再按全局有效对数合入响应梯度。检查 `pairs/`、`wm_response/`、`audit/paired/response` 和 `audit/paired/first_action`。区分首步扰动诊断与四档残差对照。
- v1.9 至 v1.12 训练用 `dynamics_step` 以当前状态、上一帧和本帧实际动作、DR、扫描和双足几何预测 35 维速度增量，按 Newton 子步积分。以 70 通道缩放状态误差、全身接触和踝加速度监督，感知和显式动力学分别汇总有效样本梯度并独立裁剪。感知记忆只走 `sensor.advance` 和 `sensor.observe`，动力学主干不导出。
- 每卡编号为 4 的倍数的环境固定在平地第 0 级，只执行 SONIC，不加残差、噪声或地形课程。其余环境沿用完整地形、课程与 AR(1) 探索。两组保留动作库、域随机化，重载及续训保持分组。WM 分层采样约 25% 纯 SONIC 窗口，想象起点取自两组。
- H=32，保留 Critic Bootstrap。v1.8 至 v1.12 的 `--real-residual-coef=.01` 为每步残差平方和代价，Actor 与 Critic 共用扣减后的奖励。v1.11 及之前的 WM 奖励头仅监督物理奖励。保留 Flat Identity 0.03 与 Upper Waist，不使用 v1.7 独立能量损失。
- v1.7 至 v1.12 回放保存观测前的 `rssm_h_in` 和 `wm_update_id`。WM 与 Actor 从同一段真实轨迹最多重滤 32 步，WM 仅回传最近 9 个历史转移。SONIC 独立取 10 帧。真实环境按回合与物理连续性清零，想象状态不得写回。WM 使用真实执行动作推进，递归监督第 2 至 8 步，权重 0.25。见 `triview/rssm/replay.py` 和 `triview/training/v1_loss.py`。
- v1.8 至 v1.12 分开读 `global/train/` 和 `global/sonic/`、`wm_train/` 和 `wm_sonic/`。v1.9 至 v1.12 第 499、999、1499… 轮执行验收，配合每 500 轮动作重载。检查 `audit/integration`、`audit/fixed` 和 `audit/paired`，报告 0、0.25、0.5、1 倍残差在 WM 与 Newton 上的相对收益方向、近零数、控制代价和尾值。核对 `audit/sonic/h{8,16,32}` 的预测和 Newton 折扣物理回报、终止率、端点样本数与根、足、基座线速度误差。见 `scripts/diagnostics/audit_v1.py`。
- 调整奖励时对齐实采和想象的单位、坐标系、权重、时间步缩放、终止与有效掩码。避免重复计分和无效分支产生非有限梯度。热路径保持张量化，避免逐环境 Python 循环及不必要的 GPU 同步。

## 验证与诊断

- 针对变更加回归。优先检查 `tests/test_triview_v1.py`、`tests/test_triview_rssm.py`、`tests/test_entrypoint.py`。完整回归用 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q`，双进程测试需要本机 Gloo 通信。
- 采集或图捕获变化可用文档中的独立小规模 Newton 检查。覆盖受影响的训练阶段，核对实际更新、回放、重置和显存。部署接口变化需验证 `scripts/export.py` 重载后多步动作及缓存一致，包括重置与执行偏差。
- 健康检查默认只读。逐 rank 核对 `launches.jsonl`、`iterations.jsonl`、控制台、TensorBoard 和已保存检查点。看轮次连续性、非有限值、数值重置、WM 和 Actor 更新、梯度尖峰、显存及 CUDA Graph 状态。结合预热和采样周期判断异常。
- 比较同阶段窗口，标注轮次、地形难度、探索噪声和样本数。成功率、跌倒率按有效结束回合数加权。分开看执行残差与提案、平坦与崎岖区域、旧阈值超出率与实际约束饱和率。估算总耗时优先用覆盖重载和存档的 `previous_iteration_wall_s`。
- v1 闭环对照用 `--v1-eval`，固定种子、动作子集、起点和地形，保留 `none` 配对基准。区分截断与完整回合，分别报告在线训练趋势、离线回放误差和独立闭环结果。
