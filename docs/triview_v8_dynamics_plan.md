# TriView V1｜基于 V8 的显式动力学改造方案

**本轮直接改 Actor 想象使用的状态转移。** 训练时用已知物理状态、几何和域随机化参数预测运动。部署时继续用本体、深度和执行动作更新 RSSM，再结合参考命令执行冻结 SONIC 加单步残差。本方案对应 `runner_version=9`，启动和验收命令见[训练指南](training.md#v9-正式双卡命令)。

## 1. 先解决哪条误差链

V7 第 1499 轮在 128 个匹配起点上，完整残差相对纯 SONIC 的 32 步折扣物理回报差，WM 为 +1.76，Newton 为 −1.38。该比较未加入 Critic。V8 增加了纯 SONIC 采集组，但 [动力学入口](../triview/rssm/decoders.py#L107) 仍由 `sensor.advance(belief, action)` 的隐状态解码运动。[特权分支](../triview/training/v1_loss.py#L200) 参与监督，Actor 想象时没有直接使用它的物理输入。

[TGI 表 IV–V](https://arxiv.org/pdf/2611.41771#page=5) 在 G1 上移除 WM 几何输入后，成功率从 86.5% 降至 15.8%。[Super Visual Mimic §3.2](https://arxiv.org/pdf/2612.23596#page=4) 将几何提供给 WM 和 Critic，视觉策略只看可部署观测。[SuperMimic §4.3](https://arxiv.org/pdf/2610.28480#page=8) 支持保留 H=32 和 Critic。[DynaMimic 附录 A.2](https://arxiv.org/pdf/2611.32944#page=11) 对比了速度增量和刚体积分。本轮选速度增量，复用仓库已有地形查询与运动学。下面的维度和权重是本仓库的实现选择。

## 2. 两条路径，各自只更新一次

| 路径 | 输入和输出 | 实现 |
|---|---|---|
| 训练用动力学 | 当前状态、上一帧和当前帧动作、DR、当前局部几何 → 速度增量、全身接触、踝加速度 | 在 `triview/rssm/decoders.py` 增加独立的 `dynamics_step(state, previous_action, action, xi, task)`。WM 拟合、Actor 想象、审计共用 |
| 部署用感知 | 93 维本体和 144 维深度更新后验，执行动作推进记忆 | 保留 `SensorModel`、跨 rollout 记忆和最多 32 步重滤。Actor 仍为 426→256→256→29，不新增真值输入 |

**动力学输入共 474 维。** 复用 [invariant_features](../triview/training/state.py#L59) 的 71 维状态、上一帧和当前最终动作各 29 维、归一化 DR 33 维、躯干相对高度扫描 16×16、[双足接触几何](../triview/rssm/mechanics.py#L63) 56 维。调用 `task.terrain_contact_observation` 在当前状态做一次查询，复用 FK 和网格结果。离地时空接触集合有效，越界或非有限样本按有效前缀处理。禁止输入下一帧真值、测得的未来接触或策略组别。

**动力学输出。** 用三层 1024 宽 MLP，LayerNorm + SiLU。对齐 [SuperMimic GenCoord](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L351-L427)，主头输出一个控制周期内的 **35 维广义速度增量**，包括当前基座坐标系下的线速度增量 $\Delta v_b$、角速度增量 $\Delta\omega_b$ 各 3 维，以及关节速度增量 $\Delta\dot q$ 共 29 维。主头通过可微积分后的状态误差学习，取消增量直接监督。全身接触和踝加速度辅助头读取同一主干，沿用 V8 的 `BodyContact` 区域定义、每区域 15 通道、力单位和奖励接口。与 RSSM 辅助头分开参数。

**按仿真子步积分。** 在 [state.py](../triview/training/state.py) 新增 35 维积分函数，WM 训练、Actor 想象和审计共用。保留旧版 70 维 `integrate_state`。按 [SuperMimic 的子步公式](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L82-L85)，从实际仿真配置读取每个控制周期的物理步数 $n$ 和物理步长 $h$，计算 $\Delta t=nh$、$c=(n+1)/(2n)$。[当前 Newton 配置](../triview/sim/backend/scene.py#L24-L36) 为 $n=4$、$h=0.005$ s，得到 $\Delta t=0.02$ s、$c=0.625$。

令 $R_t$ 将当前基座系向量转到世界系，$p,v,\omega$ 均用世界系表示。先将两项基座增量转到世界系，得到 $\delta v=R_t\Delta v_b$、$\delta\omega=R_t\Delta\omega_b$。速度加完整增量，位姿和关节角使用系数 $c$。

$$
\begin{aligned}
v_{t+1} &= v_t+\delta v, & p_{t+1} &= p_t+(v_t+c\,\delta v)\Delta t, \\
\omega_{t+1} &= \omega_t+\delta\omega, & R_{t+1} &= \operatorname{Exp}_{SO(3)}((\omega_t+c\,\delta\omega)\Delta t)R_t, \\
\dot q_{t+1} &= \dot q_t+\Delta\dot q, & q_{t+1} &= q_t+(\dot q_t+c\,\Delta\dot q)\Delta t.
\end{aligned}
$$

下一步用 $R_{t+1}^{\mathsf T}$ 将基座速度和重力投影回新基座系，并通过 FK 更新全身运动学。上述系数来自恒加速度下的半隐式子步近似，需用 Newton 真值轨迹验证接触阶段的积分偏差。

**闭环更新。** 在 [physical_rollout.py](../triview/training/physical_rollout.py) 只用回放真值初始化。每步用最终动作推进显式动力学，从预测状态计算奖励、终止、Critic 输入和下一帧本体，按预测位姿渲染深度。另以同一动作执行一次 `sensor.advance`，将其结果与新观测送入 `sensor.observe`。明确区分动力学特征与 `p.hidden` 的感知记忆，禁止把特权特征写入 RSSM。冻结 WM、SONIC、Critic 权重，保留动作经预测状态、反馈策略和尾值的梯度。深度渲染沿用停止梯度。

## 3. 训练与兼容

- **WM 更新** 在 [v1_loss.py](../triview/training/v1_loss.py) 保留 V8 感知监督，包括 67 维本体、深度、接触、KL、奖励头和 0.25 递归项。新增独立的 8 步动力学损失。真值只作起点和标签，逐步输入回放实际动作，重算预测状态下的几何。首步历史动作取回放 memory，其后用上一步实际动作。
- **损失** 采用 `L_WM = L_sensor_v8 + L_state + L_contact + L_ankle_acc`。显式动力学以积分后的 `L_state` 为主损失，全身接触和踝加速度沿用 V8 标签、单位和有效掩码。感知与动力学分支分别裁剪梯度。Actor 使用显式动力学的物理奖励，奖励预测头仅作辅助监督。
- **保留 V8 配置** H=32 和 Critic Bootstrap，每步控制代价 0.01，Flat Identity 0.03。完整地形组保留原有平地比例。训练和部署的 Actor 都不接收高度图。
- **版本** 在 `runner.py`、`train.py` 和 `scripts/export.py` 中将新权重记为 `runner_version=9`，沿用 V8 的采集、回放和控制代价语义。新主实验从头训练。V4–V8 按原架构续训、评测和导出。导出仍只加载 `sensor.*` 与策略参数。无需新增实验切换开关。

### 3.1 积分状态监督

对齐 SuperMimic GenCoord 的 [状态分组](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L440-L449)、[旋转误差](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L121-L128) 和 [Bryson 权重](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/wm_learner.py#L29-L63)。每次积分后与同一时刻的回放真值比较，梯度穿过整个递归窗口。四组误差使用固定尺度。

| 状态组 | 误差 $e_g$ | 通道数 | 标称误差 $\sigma_g$ |
|---|---|---:|---:|
| 世界系基座位置 | $\hat p-p$ | 3 | 0.01 m |
| 世界系基座姿态 | $(\hat R-R)/\sqrt{2}$，展平旋转矩阵 | 9 | 0.02 rad |
| 关节位置 | $\hat q-q$ | 29 | 0.1 rad |
| 关节速度 | $\hat{\dot q}-\dot q$ | 29 | 3.14 rad/s |

按[官方逐通道均方误差](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/wm_learner.py#L154-L176)计算。令 $m_{ik}$ 表示样本 $i$ 的第 $k$ 步仍在同一回合的有效前缀内。分子、分母按双卡全局有效转移汇总，使用 FP32 计算。

$$
L_{\mathrm{state}} =
\frac{\sum_{i,k} m_{ik}\sum_g \lVert e_{ik,g}\rVert_2^2/\sigma_g^2}
{70\,\max(1,\sum_{i,k}m_{ik})}.
$$

70 是四组误差的通道总数。显式动力学分支只记录基座线速度、角速度和 35 维增量误差作为诊断指标，不再为它们单独加损失。RSSM 分支的 67 维本体监督保持不变。

### 3.2 双卡主实验

使用 `--distributed --nproc_per_node=2`。全局环境数和 Actor 想象起点批量均为 **4096**。按 [训练入口](../scripts/rsl_rl/train.py) 和 [分卡逻辑](../triview/sim/runner.py#L73-L85) 设置以下参数。

| 项目 | 每卡 | 双卡合计 | 参数或分配方式 |
|---|---:|---:|---|
| 并行环境 | 2048 | 4096 | `--num_envs=2048` |
| 动作库容量 | 2048 | 4096 | `--max-motions=2048`，跨卡可能有重复动作 |
| 纯 SONIC 平地环境 | 512 | 1024 | 每卡 25% |
| 完整地形环境 | 1536 | 3072 | 每卡 75% |
| Actor 想象起点 | 2048 | 4096 | `--pi_batch=4096`，按全局传入 |
| WM 每次更新的 8 步窗口 | 1024 | 2048 | `--wm_batch=1024`，按单卡传入 |

### 3.3 按 SuperMimic 的节奏启动联合训练

**取消独立 WM 预训练，设 `--wm_only_iters=0`。** 对齐 SuperMimic 的 [WM 默认配置](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/wm_learner.py#L23-L27)、[调度器](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/runners/supermimic_runner.py#L191-L206) 和 [训练循环](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/runners/supermimic_runner.py#L534-L572)。设 `--wm_window=8 --wm_updates=10 --utd=0.4`，其中每个采集步对应的联合更新次数为 `4096 × 16 / (10 × 2048 × 8) = 0.4`。

1. **首次更新** 回放至少需要 8 步。官方调度在从零计数的第 0、3、5、8 步触发，前三次因数据不足跳过。V9 设 `--warmup_steps=9`，每个环境累计采集 9 步后立即执行第 0 轮，全局共 36,864 条转移。先更新 WM 10 次，随即更新 Actor 和 Critic。
2. **后续更新** 每轮交替采集 2、3 步，再按相同顺序联合更新。在 [runner.py](../triview/sim/runner.py) 中将首次采集计入第 0 轮，首轮跳过常规 `collect_steps()`，保留累加器初值。续训恢复采集计数和累加器，避免重复预热。
3. **启动校验** 仅对 V9 将预采集下限改为 WM 窗口长度，保留回放容量检查。SONIC 历史不足时用本回合首帧左填充，RSSM 仅重滤已有的同回合历史。H=32 想象使用参考命令缓存。同步修改 `train.py` 的周期审计校验和 `runner.py` 的首轮触发条件，H=32 回放审计只在数据充足后执行。

## 4. 本轮验收

**Newton 真值积分验证。** 用相同的 Newton 连续轨迹和起点，绕过网络，从相邻真值提取世界系速度差，逐步转到积分器当前基座系，关节速度直接作差。仅首帧初始化位姿，分别以自动计算的 $c=0.625$ 和原梯形积分 $c=0.5$ 回放。对 H=1/8/16/32 报告根位置、姿态和关节角误差的均值与 P95，分平地、障碍和触地切换统计。该对照只用于分离积分误差与模型误差。

1. **启动检查** 核对两卡环境、动作库和批量。前四轮更新前每个环境应累计采集 9、11、14、16 步。第 0 轮确认 10 次 WM 更新全部成功，Actor 和 Critic 均已更新。
2. **每完成 500 轮联合训练** 在 `scripts/diagnostics/audit_v1.py` 同时报告固定动作回放和纯 SONIC 闭环的 H=8/16/32 误差。分别看根、足、基座速度、接触、物理回报偏差和误判终止率。额外在完整地形固定起点复核，按平地和障碍分开统计。
3. **同期策略评测** 复用 `scripts/diagnostics/eval_v1.py` 的相同起点，冻结权重、关闭探索，比较残差倍率 0、0.25、0.5、1。主指标为 WM 与 Newton 对相对纯 SONIC 的折扣物理收益差是否同向，单列近零差、有效起点数与绝对回报。尾值及控制代价另报。同步核对 Newton 跌倒率、跟踪误差和残差，避免仅凭排序改善判断策略成功。
4. **工程检查** 增加零增量与已知运动积分、未来标签扰动不影响预测、感知记忆与动力学特征的隔离、终止掩码、跨卡梯度和旧版恢复测试。对齐 eager / CUDA Graph 的损失及动作梯度，检查导出控制器多帧一致性和训练峰值显存。
