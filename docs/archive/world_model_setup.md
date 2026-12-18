# Perceptive SONIC world-model runtime

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../training.md)。

## v18 逐帧旋转目标、Teacher F 残差正则与 WM 图捕获

见[诊断与测量报告](wm_v18_audit.md)，其中包含历史分桶、TensorBoard、相同动作的多步回放、接触监督配对实验、性能和复现方法。v18 沿用冻结 SONIC 与 FootQ、4 cm 地形栅格、软支撑 −5、8 步拟合和 32 步想象。没有新增奖励网络。

实采和想象的上下身朝向目标逐帧更新。Actor 的 `--flat_identity_coef=.03`、`--upper_waist_coef=.01` 分别作用于全图方差低于 1e−4 的样本和 17 维腰部与上肢残差。`--force_calibration=.25` 作用于同一接触冲量分支，监督法向力模长、水平分量模长和 15 N 门限错分。三项均可单独设为 0。`--no-compile --wm-graph` 为默认 GPU 路径，`--no-wm-graph` 可回退。图只捕获每卡固定形状的 WM 前反向。

训练状态严格检查 runner 版本、任务定义、地形网格指纹和配置。v17 检查点仍可做离线诊断，不能直接作为 v18 的完整续训状态。未启动 v18 正式长训。

## v17 台阶踏面和棱边的接触法向

v16 双卡整链 smoke 走通，但台阶残余 21 个实采正例仍全部漏报。用同一全地形 seed 和 1024 个环境逐条查看碰撞，复现了一个水平法向力为 208.57 N 的下台阶异常样本。静态接触见证点距离原始平踏面约 1.5 µm，原法向为 `[0, 0, 1]`，Newton 候选法向为 `[-0.972, -0.001, 0.233]`。11 个定向采集正例的主要冲量均来自类似的法向不匹配，见证点在对应踏面或斜面 5 µm 内，想象侧没有这类位置的陡面。 v16 原始接触与足底查询记录（归档路径 `../logs/tmux/perceptive-wm-v16-full-scale-stair-witnesses.log`）

v17 在求解前同时检查近水平候选和朝下候选。若相邻三角面都朝上，归一化后的非负法向组合，其竖直分量至少为相邻面竖直分量的最小值。检查以真实静态见证点为中心，附近陡面可以保留合法棱边接触。Teacher F 的 `foot_stumble` 比值 3、水平力门限 1 N 以及软支撑权重 −5 沿用原值。Checkpoint 与 replay 使用 v17 接触定义。

定向 Newton 对照保留平地与近边踩踏的 +5.962 N 竖直峰值和零惩罚，真立面 −5.610 N 水平峰值和 3/3 惩罚帧均保留。0.60 坡比斜面仍有 3 个接触帧，峰值为 `[-2.013, 0, 3.353] N`。以诊断用阈值 0.5 检查有 2 帧触发。末帧剔除错误的近水平重复接触后，真实水平载荷为 0.564 N，低于 1 N 门限。两个背面接近用例仍无有效接触。 GPU 定向接触对照（归档路径 `../logs/tmux/perceptive-wm-v17-controlled-contact.log`）

同种子全地形复测使用 1024 个环境，采集 72 个控制步。台阶正例由 v16 的 11 个降至 0 个，数值重置为 0，随机格地形有 1 个触发。定向对照验证了真实立面的检测链路，台阶自然采样中没有正例可估计拟合召回率。 完整实采日志（归档路径 `../logs/tmux/perceptive-wm-v17-full-scale-contact-audit.log`）

## v16 Newton 足部地形背面接触

Teacher F 实采在 Newton 窄相碰撞之后、求解之前过滤足部与静态地形网格的接触候选。对朝下的候选，按形状顺序取得地形一侧的世界坐标接触点，查询原始三角面的朝向。如果法向与最近的向上地形面相背，且接触点附近没有与候选方向一致的三角面，则跳过这条接触。相邻面检查覆盖踏面与立面的交界，保留有几何依据的侧撞。求解、传感器、实采状态和 replay 使用同一次碰撞结果。接触定义进入 replay 指纹和 runner v16 元数据，旧接触标签不能用于 v16 配对验证或断点续训。

定向 Newton 对照中，平地和近边踩踏的峰值竖直法向力为 5.962 N，均未触发 `foot_stumble`。撞垂直立面的峰值水平法向力为 5.610 N，立面和 0.60 坡比斜面各有 3 个有效接触步，均触发该项。过滤前后这些对照结果一致。世界模型在相同几何上通过四组奖励触发判定，立面和斜面的水平法向力对沿撞击方向的脚位置梯度分别为 1628.16 和 12.22 N/m。该对照使用固定接触参数验证几何和梯度。 Newton 原生对照（归档路径 `../logs/tmux/perceptive-wm-v16-controlled-contact-baseline.log`） · 过滤与世界模型对照（归档路径 `../logs/tmux/perceptive-wm-v16-controlled-contact-filtered.log`）

同种子全地形复测采集了 66 个环境各 64 步，过滤 6,980 个朝下候选中的 6,890 个。台阶触发从旧版的 36 次降至 0 次，散落障碍仍有正例。台阶自然采样没有正例时，召回率未定义。 全地形实采日志（归档路径 `../logs/tmux/perceptive-wm-v16-full-terrain-contact-audit-final.log`）

## v15 台阶侧碰诊断与斜面法向修正

足底 `5×3` 接触采样在每个外推物理子步直接查询原碰撞三角网格。向上面和陡侧面按 `n_z` 分区，支撑力沿命中面的真实法向计算。反传使用选中面的有符号平面间隙，原有足部扳手、4 cm 高度图、`foot_stumble` 和软支撑公式保持原口径。检查点元数据版本为 15。v14 的状态和法向力数据可供只读诊断，完整训练状态不能直接恢复到新接触定义。

在实际 L0 生产网格的 0.60 坡比上楼斜面中心，用固定接触参数从原竖直法向的 `[0, 0, 33.64] N` 得到 `[-17.31, 0, 28.85] N`，可以触发原 0.5 比值阈值，平面间隙梯度指向真实法向。双 rank 的 v14 smoke replay 几何覆核中，5,408 个上台阶正例里有 165 个可由新支撑面的单个法向超过原阈值，1,132 个下台阶正例中仍为 0。这是几何表达能力对照，与拟合后召回率不同。

GPU 8 上以正式全地形、66 个环境做 64 个控制步的无优化器采集。按 Newton 的接触法向和逐项受力重建足部传感器结果，36 个台阶正例均匹配聚合标签，均由地形接触主导，且均有向下的地形法向分量。诊断性剔除向下分量后，36 个正例均低于原触发条件。生产奖励与采集仍使用原生力。优先检查求解前网格背面、棱边和穿透候选的朝向，并验证清理后平地支撑与真实侧撞。GPU 8/9 的 v14 基线由用户停止，v15 未启动正式训练。

另以相同种子、66 环境和 64 个控制步做隔离的求解前筛除对照。临时跳过施加给足部的 `n_z < -0.2` 地形候选，共跳过 7,746 个接触槽；观察到的台阶触发次数由 36 降到 0，散落障碍仍有 1 次来自近水平接触的触发。该对照改变了仿真后续轨迹，因此只证明候选方向对原异常触发影响显著。正式求解配置及奖励还未采用此筛选，后续需用受控撞立面与正常踩踏正负例验证真实侧碰保留率，再重做独立召回对照。

## v14 足底支撑与侧碰共用接触扳手

世界模型保留 Teacher F 的躯干 `16×16` 扫描和 4 cm 高度场。每脚分别查询 `5×3` 脚底支撑和原始地形网格的陡面。侧碰使用当前 G1 URDF 中脚部碰撞胶囊的轴端和轴中点。Warp 在仅含陡面的 BVH 上选候选，选定后用 Torch 对脚部位置计算带梯度的距离。

同一个 TGI 接触头为支撑、侧碰分别预测载荷及切向摩擦。每处力都由非负法向载荷和局部摩擦锥组成，通过各自力臂合成扳手，进入原 `B(JᵀW)` 动力学。控制步内以当前脚部线速度与角速度外推四个子步，平均扳手监督动力学。末子步法向合力由同一组参数计算，使用 Newton 末子步法向合力监督，并用于原 `foot_stumble`、`foot_slip` 等足部奖励。`foot_stumble` 保留原公式与地形阈值，想象反传仍用原 sigmoid 代理。非足部的 `undesired_contacts` 和踝关节加速度仍使用辅助物理量。

软支撑及落脚截断使用支撑分支的概率。`unsupported_touchdown` 权重为 `-5`。实采的任何接触标签为末子步总力模长大于 1 N，支撑标签以向上的法向合力超过 1 N 为代理。日志新增 `wm_contact/stumble` 真阳性、假阳性和假阴性计数。Checkpoint 版本为 14，接触参数和 replay 标签有变化，旧 WM 完整续训与新结构不兼容。

### 训练前原生验收（2026-12-08）

有限台阶立面只对投影命中面内的脚部胶囊使用有符号穿透距离。越过立面边缘时使用到边缘的距离，侧碰载荷在间隙达到 15 mm 时归零。脚底深穿透且无可用侧碰的想象状态被剔除。航向在前向轴接近竖直时改用左轴确定，避免反传发散。WM 摩擦锥读取每个环境实采的随机摩擦系数。关闭软支撑奖励的地形同步关闭落脚回报截断。

超时上限取自环境配置。有效转移的当步奖励参与回报。物理失败与动作结束的后续值为零，时间上限向下一状态的 Critic 估值，落脚事件只截断 Actor 的后续想象回报。多 rank 对非有限目标统一报错。WM 和 Actor 日志记录实际 WM 更新次数与有效转移数，所有 rank 均无有效 WM 数据时跳过 Actor。

通过正式 CLI 在 GPU 5 验证 16 个环境、24 条动作，收集 65 个向量步。前 64 步自然运行，额外一步定向检查时间上限和动作片段结束。使用 BF16、WM BPTT 8 和想象 32，执行一次 WM、一次 Actor 及 20 个 Critic minibatch 的正反向，optimizer.step 只验证梯度，所有网络参数保持原值。WM 窗口含 128 条有效转移，Critic 使用 481 条有效转移，首动作梯度范数为 0.00611，未触发数值重置。

原生奖励共 28 项，端到端逐项重算覆盖腾空、落脚、站立、物理失败、动作结束及时间上限。物理失败、动作结束及时间上限各覆盖 1 个样本。首个有效实采步的原生奖励标量与加权分量之和最大误差为 `5.96e-8`。用实测状态和传感量走想象奖励的原公式分支，`foot_stumble` 最大绝对误差为 `5.96e-8`，足底支撑最大为 `0.00862`，摆脚净空最大为 `0.000302`。软落脚惩罚仍按设定用连续支撑度，属于不同训练目标。

原生验收验证了调用链和梯度。双卡大规模的耗时、显存和拟合后的侧碰检出率仍待验证。接触几何用竖直支撑和陡面侧碰近似，缓斜台阶边的真实法向可能超出模型可表达范围。

### v14 训练链路性能优化

WM 拟合与想象 rollout 共用每个状态的一次 URDF 运动学遍历，复用刚体位姿速度与接触雅可比。WM 拟合直接读取 replay 的地形类别，Actor/Critic 仍会重建完整动作参考。参考组装按所需的根朝向和脚部 XY 读取，避免展开所有身体的未来帧。MotionLib 仍使用原采样、50 Hz 重采样、增强与接触 sidecar，四元数 SLERP 改为调用同一个上游算子批处理整段帧。

| 对照 | 修改前 | 修改后 |
| --- | ---: | ---: |
| RTX 4090，1024 状态的 FK 前向 | 59.98 ms | 30.28 ms |
| RTX 4090，1024 状态的 FK 前向与反向 | 213.17 ms | 110.64 ms |
| RTX 4090，1024 个起点、32 步的参考组装 | 2.10 ms | 1.50 ms |
| 同一参考组装的分配峰值增量 | 627.7 MiB | 299.1 MiB |
| CPU，同种子换入 128 条实际训练动作 | 13.70 s | 4.67 s |
| 同批动作的 SLERP 时间 | 6.80 s | 0.20 s |

FK 前向输出逐位一致，梯度通过数值对照。动作参考组装逐位一致，同批 62,047 帧的位姿、速度、关节量与接触 sidecar 逐位一致。以上为分项基准。整轮耗时、双卡通信和显存峰值仍需在正式规模下采样。运行日志记录 `motion_reload_time` 与 `collection_without_reload_time`，原 `collection_time` 延续含换批的口径。

## v13 单平面投影与训练耗时（历史记录）

动力学与想象奖励共用 TGI 接触力。用有效接触面的单位法向 `n` 从世界系总力 `F` 提取受压分量 `max(F·n, 0)n`。独立辅助传感头只预测其他量，实采法向力保留在 replay 中，供奖励重算和误差审计使用。新的 `wm_contact` 指标按腾空、落脚及侧向受力代理记录样本数、TGI 载荷分类错误率和法向力模长误差。

当前 TGI 2.5D 有效平面的法向固定竖直，足底总力的水平分量表示模型中的切向摩擦。使用投影法向后，想象 `foot_stumble` 为零。真实仿真仍使用 Newton 报告的法向合力计算该项。软支撑 `unsupported_touchdown` 继续使用 TGI 载荷概率与 `-5` 权重，落脚回报截断规则保持原样。Checkpoint 训练版本升级到 13，v12 的模型和优化器不能完整恢复。

想象 rollout 在每步共用一份完整的刚体运动学结果，供地形有效性、奖励、FootQ 与 Critic 特征使用，省去两次重复重建。v12 双卡 smoke 常规轮的中位耗时为 18.42 秒，其中 WM 更新 7.71 秒、想象 Actor/Critic 10.18 秒。含换批的轮次耗时 127.09 秒。[GPU 5/6 smoke 记录](teacher_train_log.md)

稳态吞吐优先对照 `--compile` 与 `--no-compile`，单列首次编译时间和峰值显存。当前编译入口覆盖动力学、想象策略及 Critic 特征。TGI 还编译了整步想象与 WM 多步 loss，适合在定形状和显存预算验收后逐段对齐。换批开销单独对照，可在训练期间预读下一批 CPU motion，在原边界再切换并 reset 仿真状态。当前 Newton 已启用求解器 CUDA Graph，启动使用 `--headless --viz none`。[Isaac Lab 3.0 Newton 配置](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab_newton/isaaclab_newton.physics.html#isaaclab_newton.physics.NewtonCfg.use_cuda_graph) · [Isaac Lab 3.0 迁移与调参指南](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/migrating.html)

## v12 审核修订

- 冲量总力和 Teacher 法向力继续使用各自实采标签。实采末子步总力不超过 1 N 时，以低预测载荷概率加权，抑制法向力头预测的超额载荷。WM 日志按腾空、落脚及侧向受力代理分组报告两个接触分支的分歧率。侧向受力代理是法向合力的水平模长大于垂向模长的三倍。
- 世界模型只对有效 replay 前缀做监督。想象侧要求躯干扫描有效且左右脚各有有效足底采样。几何失效的转移和后续状态不计入奖励损失或 Critic 拟合，回报从最后有效状态 bootstrap。
- 每个 checkpoint 同目录的 `reward_sequence_audit.json` 按实采腾空、落脚、支撑、物理失败、动作结束和墙钟超时汇总。每组最多 128 条有效转移，记录全部 28 项真实均值、硬公式重算误差及在相同实采量上计算的软支撑版本均值。软支撑暂用原配置权重，等分阶段统计有覆盖后再判断是否调整。
- Critic 保留有效前缀及其终止 transition。物理失败和动作片段结束的后续值为零，时间上限从下一有效状态 bootstrap。TGI 不可靠落脚切换为 Critic bootstrap 的规则只用于 Actor。
- 默认 WM BPTT 8 步、想象 32 步、每轮 8 次 WM 更新、全局 WM/Actor batch 各 2048、64 步预填、300 轮 WM-only、200 行 replay、WM 隐藏层 `1024×3`。学习率从 `2e-4` 在 100k 轮内余弦衰减到 `0.1×`。CLI 的 `--pi_batch` 是全局 batch，`--wm_hidden` 接收三层宽度。Checkpoint 训练元数据版本为 12，模型宽度和目标函数均有变化。

## 2026-12-08 TGI 软支撑与落脚回报截断

想象轨迹中的 `unsupported_touchdown` 使用 TGI 软支撑。每脚在 `5×3` 足底网格上用最近格点高度做前向、双线性插值做反向，以 3 cm 为中心、1 cm 为尺度的 sigmoid 计算支撑不足比例。惩罚为左右脚各自的接触概率乘以支撑不足比例与平滑支撑场缺口之和，再使用 Teacher F 对应项的权重及地形开关。真实仿真奖励保留 Teacher F 原定义。

Actor 从实采起点的接触状态计算软落脚概率。每步若任一脚的软落脚概率乘支撑不足比例超过 `0.3`，保留当步奖励，后续回报用下一状态的 Critic 估值。Critic 自身继续使用原 TD(λ) 目标。Checkpoint 训练元数据版本为 11，回放结构仍与 v10 相同。完整恢复会校验训练元数据。

使用下方单卡 smoke 命令，将运行名和日志名替换为 `teacher_f_tgi_touchdown_smoke_20261208_01`。GPU 9 完成 184 个实采环境步、3 次世界模型更新和 2 次 Actor/Critic 更新，退出状态码 0。两次更新的截断比例为 0，定向测试验证了触发截断时保留当步奖励及估值梯度，并切断后续想象奖励梯度。控制台日志（归档路径 `../logs/tmux/teacher_f_tgi_touchdown_smoke_20261208_01.log`）

## 2026-12-08 Teacher F 对齐 TGI 2.5D G1

当前 `scripts/rsl_rl/train.py --world-model` 使用 `teacher_f_tgi_impulse_v10`。地形和接触冲量参考本地 TGI 提交 `3772044`。Teacher F 保留冻结 SONIC、FootQ、地形 CNN、Cross-Attention、Actor-L 和原有 28 项奖励公式及权重。v10 使用新模型和 replay，需从冻结 SONIC 重新开始训练。

- 从 Newton 三角网格一次性用 Warp 栅格化 4 cm 全局高度场。真实采样和想象轨迹共用 Torch 高度查询。Teacher F 躯干输入仍为前移 0.25 m、点距 0.10 m 的 16×16 网格。高度场双线性插值得到高度，硬足底支撑几何使用最近格点的前向值和双线性梯度。Native 射线保留给真实奖励及新旧扫描比较。
- 两脚各查询 5×3 足底地形点。世界模型读取足底相对高度、净空以及当前和上一拍关节目标。足地间隙门控接触载荷，摩擦锥和足底尺寸约束接触力与力矩。URDF 关节雅可比将接触扳手映射为广义力，下一步状态增量由自由增量和学习到的接触响应 `B(JᵀW)` 相加。
- 冲量模型用四个物理子步平均的世界系总接触力和末子步 `>1 N` 接触标签监督。Teacher F 奖励使用原法向力口径，想象步从辅助传感量、地形和轨迹参考显式计算奖励。生产 replay 每次只存轨迹和传感量，扫描随状态重查。

本机 `p-sonic-wm`、资产及冻结权重的准备步骤见下文环境节。

### v10 单卡 smoke 命令

在命名的 tmux 会话中执行以下命令。本次从冻结 SONIC 启动，使用 8 个环境、16 条 v9 动作和 2×8 小地形网格。预填 16 个实采步，第 0 轮仅更新世界模型，第 1、2 轮联合更新世界模型、Actor 和 Critic。

```bash
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=9
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export WARP_CACHE_PATH="$PWD/.cache/world_model_native_scene/warp"
export MPLCONFIGDIR="$PWD/.cache/world_model_native_scene/matplotlib"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled
mkdir -p logs/tmux
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --device cuda:0 --small-terrain \
  --num_envs=8 --max-motions=16 --max_iterations=3 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_tgi_impulse_smoke_20261208_02 \
  --buffer_steps=32 --replay_device=cpu --warmup_steps=16 --wm_only_iters=1 \
  --wm_window=4 --wm_updates=1 --wm_batch=8 --pi_batch=8 --horizon=4 \
  --amp=none --no-compile --checkpoint_every=3 --checkpoint_keep=1 \
  2>&1 | tee logs/tmux/teacher_f_tgi_impulse_smoke_20261208_02.log
```

GPU 9 以状态码 0 退出。184 个实采环境步完成 3 次世界模型更新和 2 次 Actor/Critic 更新。首动作梯度范数分别为 `0.0031` 和 `0.00349`，冻结 SONIC 权重核对一致。已读回 checkpoint，确认接触头和响应矩阵已更新。92 项回归测试通过。

对同一组 24 个姿态及模型输出与 TGI 直接计算结果比较，下一状态最大误差 `5.96e-8`，接触力最大误差 `7.63e-6 N`。首个有效实采步的 8 个环境中，16×16 高度图与三角网格射线结果的平均绝对差为 `0.22 mm`，最大绝对差为 `5.97 cm`。4 cm 高度场的插值会改变陡变附近的前向高度值。

小地形高度场为 603×2103，replay 为 3560 字节/transition，PyTorch 峰值 allocated / reserved 为 543 / 562 MiB。控制台日志（归档路径 `../logs/tmux/teacher_f_tgi_impulse_smoke_20261208_02.log`） · 每轮指标（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_tgi_impulse_smoke_20261208_02/iterations.jsonl`） · 运行报告（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_tgi_impulse_smoke_20261208_02/run_report.json`）

## 2026-12-07：Teacher F 地形约束世界模型（v9 历史记录）

本阶段以本地 Terrain-Grounded Imagination 的 G1 训练路径（提交 `3772044`）为参考。真实交互进入 replay，世界模型拟合多步动力学和物理传感量，Actor 在短想象轨迹上通过动力学反传，Critic 提供终点回报。保留本项目的冻结 SONIC、Teacher F FootQ、地形 CNN、Cross-Attention、Actor-L、真实奖励和权重。

- 想象步用当前预测姿态在同一个 Newton 地形网格上重算躯干和足端扫描。射线高度取真实三角面交点，反传使用该三角面的平面梯度。
- 世界模型输出状态增量、接触和关节加速度等传感量。Teacher F 奖励按现有定义从这些量、运动参考、运动学和地形交点计算。接触和终止等离散项在前向使用硬判断，在反传使用平滑梯度。
- Newton 接触数据按传感器名称对齐左右脚。实采的原奖励与 replay 统一读取法向力和历史缓冲，与 Isaac Lab 2 的 Teacher 输入口径一致。
- 使用 `scripts/rsl_rl/train.py --world-model` 进入此版本。下文早期日志中的 `--world-model-smoke` 和 v8 checkpoint 对应历史架构。新的 checkpoint 使用 `teacher_f_terrain_grounded_v9`，需要独立训练。
- 地形射线和奖励编排使用 eager，`--compile` 只编译纯 Torch 动力学、Actor 及 Critic 特征。小批量 smoke 使用 eager 和 FP32。

### 本机环境

`p-sonic-wm` 使用独立的 Python 3.12 Conda 前缀。环境内通过 `isaaclab3_runtime.pth` 复用同机 `isaaclab-3.0` 的重型运行库（Isaac Lab 3.0.0、Newton 1.6.1、PyTorch 2.11.0+cu130），项目依赖安装在 `p-sonic-wm`。保留对基础 `isaaclab-3.0` 环境的依赖。此路径使用 Newton 无可视化模式。

在已有 `isaaclab-3.0` 的机器上可用同一 Conda 包清单创建 Python 前缀，并引入基础环境的 site-packages：

```bash
conda list -n isaaclab-3.0 --explicit > /tmp/teacher-wm-conda.txt
conda create -n p-sonic-wm --file /tmp/teacher-wm-conda.txt
conda activate p-sonic-wm
base_wm_prefix="$(conda run -n isaaclab-3.0 python -c 'import sys; print(sys.prefix)')"
python - "$base_wm_prefix" <<'PY'
from pathlib import Path
import sys
import sysconfig

base = Path(sys.argv[1]).resolve()
site = Path(sysconfig.get_path("purelib"))
(site / "isaaclab3_runtime.pth").write_text(str(base / "lib/python3.12/site-packages") + "\n")
PY
python -m pip install joblib easydict lxml loguru 'wandb==0.26.1' \
  'vector-quantize-pytorch==1.22.15' 'einx==0.3.0' pytest
```

转换 G1 资产使用 Isaac Lab 3 的独立 MJCF 导入器。转换器装入独立目录，训练直接读取生成的 USD。官方 SONIC 检查点只导出 G1 所需的冻结张量。

```bash
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
wm_importer="$(mktemp -d)"
python -m pip install --no-deps --target "$wm_importer" \
  'isaacsim-asset-isolated==6.2.0.0' 'isaacsim-robot-schema==6.2.0.0' \
  'mujoco-usd-converter==0.6.1' 'urdf-usd-converter==0.3.2' \
  'numpy-stl==4.1.4' 'python-utils==5.0.0' 'tinyobjloader==2.0.0rc13'
PYTHONPATH="$wm_importer" python scripts/perceptive_sonic/prepare_world_model_native_asset.py \
  --sonic-root "$GEAR_SONIC_ROOT"
python scripts/perceptive_sonic/export_world_model_sonic.py \
  --checkpoint "$GEAR_SONIC_ROOT/models/gear_sonic_official/sonic_release/last.pt"
```

### 单卡 smoke 命令

在命名的 tmux 会话中执行以下命令。本次从冻结 SONIC 启动，使用 8 个环境、16 条 v9 动作和 2×8 小地形网格。预填 16 个实采步，第 0 轮仅更新世界模型，第 1、2 轮联合更新世界模型、Actor 和 Critic。

```bash
conda activate p-sonic-wm
export CUDA_VISIBLE_DEVICES=9
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export WARP_CACHE_PATH="$PWD/.cache/world_model_native_scene/warp"
export MPLCONFIGDIR="$PWD/.cache/world_model_native_scene/matplotlib"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled
mkdir -p logs/tmux
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --device cuda:0 --small-terrain \
  --num_envs=8 --max-motions=16 --max_iterations=3 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_grounded_smoke_20261207_04 \
  --buffer_steps=32 --replay_device=cpu --warmup_steps=16 --wm_only_iters=1 \
  --wm_window=4 --wm_updates=1 --wm_batch=8 --pi_batch=8 --horizon=4 \
  --amp=none --no-compile --checkpoint_every=3 --checkpoint_keep=1 \
  2>&1 | tee logs/tmux/teacher_f_grounded_smoke_20261207_04.log
```

GPU 9 上以状态码 0 退出。共采集 184 个环境步，完成三次世界模型更新和两次 Actor/Critic 更新，没有触发数值重置。两次联合更新均记录了 28 项有限的想象奖励，首动作梯度范数分别为 `0.00575` 和 `0.00542`。已读回 `model_2.pt` 并校验 checkpoint schema，冻结 SONIC 参数逐项相同。

首个有效实采步中，8 个环境的躯干高度扫描重算最大绝对误差为 `5.72e-06` 米，七项奖励公式代入实采状态和传感量时，与原奖励管理器的最大绝对误差为 `5.12e-08`。

CPU replay 下 PyTorch CUDA 峰值 allocated 为 433 MiB，reserved 为 452 MiB。该统计只覆盖 PyTorch 分配器。与原训练的速度、算力和显存差异还需同规模对照。控制台日志（归档路径 `../logs/tmux/teacher_f_grounded_smoke_20261207_04.log`） · 每轮指标（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_grounded_smoke_20261207_04/iterations.jsonl`） · 运行报告（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_grounded_smoke_20261207_04/run_report.json`）

## 2026-11-17：v8归约/特征对齐与replay、精度、编译

此节更新下方早先的源码比较结论；Paper baseline 1真实28项奖励、资产/PD/RSI链路保持原定义。

- WM每个监督项按参考仓库反传`sum(mask*error)/B`；打印与TensorBoard再除窗口K。
  DDP按sequence batch数B加权，不再按valid transition数加权。无效后缀仍置零，六个监督头相对权重不变。
- Critic按源实现用robot XY与reference Z作为锚点，`yaw(robot_R @ ref_R.T)`对齐reference body，
  body/root误差均转入robot yaw坐标系；orientation误差仍为完整`robot_R.T @ ref_R`。
  root平移不再重复计入14个body误差。feature仍1173维；这不是更改Teacher真实body reward。
- Replay保存reference generation/motion/frame、origin和65维种子（orientation56、terrain8、completed1），
  WM/Actor使用时从保留的reference generation重建其余字段。raw HM、真实transition和493维memory仍保留FP32。
  数据从8712降为5424 bytes/transition（不含另存的motion cache）；GPU为默认位置，CPU保留可选。
  `--buffer_steps`为期望上限，按显式`--replay_budget_gib`解析有效rows并输出元数据。
  8192 env/rank、8GiB预算时1000自动解析为193行；4096 env/rank时为386行。
  GPU分配前另检查12GiB预留，给出明确失败信息；该预留是容量检查而非生产峰值保证。
  checkpoint按连续ring片段直接复制CPU，避免先在GPU高级索引复制整份replay。
- 采用参考`run_mlp`做法：MLP matmul bf16，输出转FP32；状态积分、FK、reward、FSQ量化和normalizer保留FP32。
  新CLI默认`--amp bf16 --tf32 --compile`，可用`--amp none --no-tf32 --no-compile`分别关闭。
- `torch.compile(fullgraph=True)`覆盖WM张量loss/unroll、Actor决策、WM单步、task reward与Critic feature。
  sampling/normalizer/optimizer/环境不编译。Actor action作为独立图边界，保留完整dynamics梯度诊断。
  编译可调用对象，不替换nn.Module，因此参数名/optimizer引用不变；编译错误不静默回退。
  首次WM/Actor迭代会包含编译冷启动，不应用其估计稳态iter耗时。
- 新schema `teacher_f_reference_dr_bounded_v8` / runner_version8，checkpoint记录critic_frame与归约语义。
  旧checkpoint保留诊断加载，按旧critic frame解释；禁止直接作为新配置完整resume。

验证：`test_world_model_teacher_v8_alignment.py`覆盖重锚/平移隔离、65维seed完整重建、ring保存恢复，
以及AOT完整图的loss/参数梯度一致性与Actor-Critic梯度隔离。旧loss回归明确验证`N_valid/B`反传缩放。
真实checkpoint的512条有效transition重建误差最大1.91e-6，
`logs/runtime_checks/world_model_v8_replay_parity.json`保留逐字段结果。
全部WM回归84项（含宿主Gloo复测）通过；GPU Inductor/bf16原始报告见
`logs/runtime_checks/world_model_v8_execution.json`：GPU3、real replay B4/K2/H2、小MLP、官方SONIC，Inductor FP32与eager一致，
bf16 loss相对误差1.39e-6、参数梯度相对L2误差0.00494；Actor首action梯度0.0209，冻结权重不变且WM梯度隔离。
峰值allocated约230MiB；首次compiled WM FP32/bf16各约72秒，首次联合约271秒，均是冷启动，
不能用其估计稳态速度；该检查不含仿真，也没有验证生产8192env峰值/吞吐。
`wm_first_compiled_update` / `actor_first_compiled_update`标出每个runner的首次compiled更新（resume新进程也会重新标记）。

本轮不恢复长训。所有GPU已有其他训练，未更改这些session；未做8192-env稳态速度或收敛承诺。
复用`profile_world_model_updates.py --amp bf16 --tf32 --compile`可在空闲GPU时量测算法路径，
该工具使用保存起点和重复context，只做计算剖析，不代替真实reference rollout校准。


## 2026-11-17：当前WMRL与参考supermimic_vibed的源码对照

对照参考HEAD a1508d4与本仓库HEAD daf36bf的当前working tree，不只沿用历史设计说明。
本轮仅查码/记录，未更改训练算法或启动任务。快照哈希及完整矩阵：
`logs/runtime_checks/world_model_reference_comparison_20261117.json`。

总体：当前是SuperMimic更新框架＋Teacher F任务/策略适配，**不只是给原网络增加HM**。

已基本对齐：physical state71 / invariant71 / increment70、xi33及范围/采样时机、
WM2048³ SiLU+LayerNorm、W8/H32、WM10updates、UTD.4、prefill64、WM-only500，
gamma.99、lambda.95、Critic256/128与5×4更新、Adam及Actor clip norm/value、
新真实transition统计normalizer、Actor起点不看未来真实是否存活。

| 方面 | 参考仓库 | 当前Teacher F分支 | 变化性质 |
|---|---|---|---|
| 策略 | 可训练goal encoder＋decoder；tanh32；输出29动作 | 冻结官方SONIC＋FSQ，额外训练delta-a Actor | 有意沿用Teacher，但改变容量、初始化与输入梯度路径 |
| policy输入 | obs99×history10，goal73×10=730 | SONIC obs93×10＋G1 goal64×10=640；residual输入93＋base29＋HM256=378 | 接口内容与部分可观测性不同，不能只比维度 |
| future目标时间 | f+1..f+10，每.02s，覆盖.02–.20s | 当前帧起，每.1s，共10帧，覆盖0–.9s；保留官方ALL-q|ALL-qd布局 | Teacher接口语义，不能直接改成参考排列 |
| WM | 133→70，物理状态增量 | 389→343：核心70＋HM256，另contact2/timers8/reward7 | 新增自回归感知/事件与预测奖励链 |
| 奖励 | 6tracking＋2cost，全解析 | 原28项，21解析＋7预测，新增真实符号/范围/门控 | 最大额外模型误差/利用风险；真实奖励必须保持项目定义 |
| Critic | 输入914；局部重锚body/root误差＋xi＋goal | 输入1173；另HM、action/sidecar/timer/clock/path摘要，goal不同 | 特征维度和几何均不同，见下文 |
| 任务 | 平地、源G1资产/PD、10s episode | Paper terrain/curriculum、本项目资产/PD/RSI mesh snap，20s episode | 本项目任务要求，不能为了曲线一致随意替换 |
| motion | 预加载LAFAN；按return自适应frame-bin采样 | v9 MotionLibRobot；4096/rank active subset，每250轮换批；原Teacher horizon start，adaptive关闭 | 数据难度、分布、换批行为均改变 |
| 终止 | root高度差/重力tilt差与对应sigmoid | 原Teacher姿态角、anchor朝向、path进展＋已知timeout；想象采用平滑版本 | survival指标含义不同 |
| 物理step/contact | dt.02＋4内部substeps，use_mujoco_contacts=True | dt.005×4外层step，内部substep1，use_mujoco_contacts=False | 为原Teacher decimation与凹地形native三角接触适配，不等于完整物理等价 |
| replay实际命令 | GPU1000行 | 当前已测CPU64行；代码支持device和可配置rows | 工程/内存选择，影响采样开销与数据多样性，不是Teacher必需 |
| 精度/编译 | MLP bf16、显式TF32、compile rollout/error/imag_step/reward/critic_input | 当前已验FP32/eager，未接入同组合加速路径 | 未完成的工程对齐项 |

xi33已对齐不代表资产物理相同：mass/inertia、PD与contact ke/kd保留本项目常量并严格检查；
两边均无push、无mass/restitution随机化，mu每env共享、q-offset每episode、COM每env。
源state位置减env_origins，平地env_spacing0；当前保留world位置及RSI/terrain坐标，
动力学输入消去XY/yaw但保留高度，数据的height/坐标分布仍不同。
冻结SONIC约14.42M＋residual约3.95M；源Policy约9.12M。冻结参数仍需对输入反传，
且源goal来自reference本身，当前G1 goal含robot-relative orientation，增加state→encoder→FSQ反馈梯度。

**新核实、值得优先对齐的两处实现差异：**

1. WM loss归约。源 `_wm_err` 反传 `Σ(mask·e)/B`，只在wm_update返回用于日志时再除K；
   当前每个监督项反传 `Σ(mask·loss)/N_valid`，随后多头相加。
   全有效K8时，源state梯度在clip/Adam之前约为当前8倍，但两边打印的state均值可能相同。
   有reset/invalid时，源日志分母B×K、当前N_valid，数值也不可直接比。
   clip/Adam可能弱化全局倍数影响，不能据此断言根因；应相同数据单独对齐/消融。
   同时当前有state/HM/edge/reward/timer MSE＋contact BCE，多任务相对权重是额外设计，源只有state loss。
2. Critic误差几何。源先按robot XY/yaw重锚reference body（Z保留ref），再以yaw frame计算body/root误差。
   当前 `CompactTeacherTask.critic_features` 直接用raw ref world body−FK body，再乘完整robot R^T；
   root误差还单独输入，因此整体root平移会重复进入14个body特征。
   这不是HM的必然要求，也不应称完全同源feature。建议将global root error与符合Teacher reward语义的local body error分开，
   注意本项目body-pos reward为robot-root XYZ anchoring，不能机械复制源reference Z。
   该差异可能影响价值梯度，但尚无因果消融结果。

其他操作接口/指标差异：

- 源有 `--no_critic`；当前生产trainer固定使用terminal Critic，只有只读objective probe，未接入同款开关。
- 源real collect把动作clip到[-20,20]；本项目Teacher F原agent.yaml为clip_actions:null，当前只做宽松外层数值健康检查。
  这是Teacher动作语义差异，不在本轮盲目改动。
- WM省略参数时，当前global2048自动均分；显式WM与Actor参数按rank解释，Actor默认4096/rank。
  已跑正式双rank命令显式WM1024/Actor2048，global2048/4096，数值正确；接口语义仍值得统一说明。
  上轮质量检验刻意使用512/512，不是生产默认。
- 源imag reward为survival-weighted回报/H再除.1，sim reward也除.1，CSV每50轮；当前mean_imagined_reward是raw R.mean，
  JSONL每轮，episode指标按原PPO lived-second/20s两口径。源Critic loss记最后minibatch，当前平均全部20次。
  不先转换单位/平均方式，不能直接比两边曲线。
- 当前checkpoint包含rank-local replay/reference generations/DR/RNG/episode日志窗口，源last.pt不存raw replay。
  我们恢复算法/数据状态后重新RSI，不恢复精确物理状态；checkpoint I/O明显更重。

后续建议分离验证：先对齐Critic特征几何并接源no_critic/terminal-bootstrap消融；
再比较同批数据上的state loss归约/多头权重；之后处理replay历史深度/数据布局及bf16/compile/device性能。
不要为追求同源而替换Paper真实reward或本项目RSI/资产，也不能把源1秒级与当前多头/感知/策略任务直接等同。


## 2026-11-16：新配置校准与联合稳定性检验，reward约束补全

用户要求验证上一轮修复，并检查reward预测是否需要约束。本轮仅受控检验，旧v6长训保持停止。

实验：A/B均为单GPU512env/512条v9 motion、完整Paper terrain、WM/Actor batch512、H32，
500轮WM-only＋100轮联合，seed42、250轮换批；DR33、无push、独立reference采样、真实transition norm更新保持相同。
A采用符号/正向上界及确定性正奖励门控，B仅用旧线性无约束reward输出。两组600轮均正常结束。
另外C从A model_499原权重迁移，补上有限负向下界及禁用terrain touchdown门控，
清空WM optimizer moments并fresh-reset physics，续跑iteration500–599共100轮，正常结束。
C不是严格匹配的因果A/B；迁移记录保留，原checkpoint不改。

独立验证：新seed31415、相同terrain mesh seed42、512env/128 motion、256步，
冻结模型/normalizer/策略，禁用policy观测与探索噪声，物理RSI噪声/DR保留，固定terrain level且不推进课程。
每个512×256集合包含131072个新transition，未被optimizer拟合；用于选择约束，所以不是模型选择后的独立最终test。
不保证motion clip完全与训练不重叠；完整episode均值被有限256步窗口censor，需同时看dense reward与终止事件。

| 新数据固定地形 | 冻结基座（warmup末） | A联合末 | B无约束联合末 | C完整约束联合末 |
|---|---:|---:|---:|---:|
| level0真实每步reward | .12244 | .10234 | .11441 | .10455 |
| level2真实每步reward | .11516 | 未测 | 未测 | .10009 |

A/B/C短期都没有旧版巨大负reward/梯度暴涨式崩塌，但真实独立reward没有提升；
这不支持“约束已经解决收敛”或“约束必然优于无约束”的结论。新DR等共享修复可能是稳定改善的重要因素。
A最后50轮training real reward中位.09756、imagined.10908、soft survival.97574、grad norm8.90；
B为.08340/.08320/.97190/15.99；C为.09732/.10611/.97372/9.89。
这些training窗口的motion/terrain分布不同，不将上述差异当作显著性因果结论。

reward约束结论：**需要按每项真实公式约束，不是只clamp总reward。**

| 分量 | weighted×dt真实范围 | 本轮补全 |
|---|---|---|
| foot_stance_support | [0,.04] | sigmoid；无参考合法接触质量时严格0，支持上界乘预测soft contact的参考权重均值 |
| foot_swept_clearance_gaussian | [0,.04] | sigmoid；原cfg禁用terrain严格0 |
| undesired_contacts | [−1.68,0] | 按已resolve的28个body计数上界，negative softplus后平滑tanh饱和 |
| foot_stumble | [−.6,0] | 两脚计数最大2，同上有限下界 |
| unsupported_touchdown | [−.2,0] | 两脚二值计数上界；原cfg禁用terrain严格0 |
| foot_slip | [−.04,0] | 原gated_sum max_penalty=1推导的有限下界 |
| feet_acc | (−∞,0] | 仅negative softplus；不凭经验添加一个虚假的有限最低惩罚 |

范围由真实reward cfg、selection数量和dt解析，不改真实reward/权重。
没有把总力contact confidence当作swept的竖直力swing gate，也没有用不确定contact抹掉negative cost。
旧A只有negative cost符号约束时，独立warmup数据foot_slip约1.2%低于−.04；A599约.54%。
冻结权重补finite bounds的敏感性probe将违例降为0，foot_slip RMSE .01108→.01105，仅微小改善，
所以值域合法不等于拟合准确。完整C模型在自己的新数据上7项所有范围违例均为0；
2061个无参考stance样本无support奖励、6270个禁用swept样本为0、4381个禁用touchdown样本为0。

同一独立warmup数据，A499一步MAE/RMSE：feet_acc .00844/.02738、foot_slip .00741/.01122、
support .00388/.00696、swept .00188/.00453。B499 feet_acc RMSE .02615略低，
但约17.9%预测为正，no-reference stance1983/1984非零，禁用swept6226/6238非零。
A/B可相互补偿降低标量MSE，不能只用一个总loss验收物理一致性。

H32仍有实质误差：同一warmup验证集，A root RMSE .128m（499）→.143m（599），
B .130→.150m；C599 .151m。C在自己策略的新数据为root .157m、HM .0559m、total reward RMSE .0715。
因此没有证明模型已足够可靠地支撑全规模长训练。
终端Critic只读梯度probe（不是配对真实value校准）中，A bootstrap梯度范数为reward回报梯度2.50×，
cosine−.314；B为3.88×/−.217。V最大均未超过理论上界24，故再随意加一个V上界clamp不能自动解决该问题；
此probe也不能单独证明Critic错，只说明下一步应验证价值梯度和较短horizon/参考no_critic消融。

当前生产默认开启完整reward约束，旧A/B快照通过保存的model config维持原解码，C迁移显式记录。
80项回归通过。原奖励函数、Teacher RSI、HM输入及PPO支线未改。
全部有界训练与采集任务已自然结束，未恢复旧长训，也未修改其他用户新启动的训练会话。

汇总：`logs/runtime_checks/world_model_v7_calibration_review.json`；
协议：`world_model_v7_calibration_protocol.json`；独立数据/校准原始报告均为`v7_holdout_*`和`v7_calibration_*`。
A/B run分别为`teacher_f_v7_calib_w500_j100_e512_m512_g1_20261116`、
`teacher_f_v7_calib_unbounded_w500_j100_e512_m512_g2_20261116`；
C为`teacher_f_v7_full_caps_joint100_e512_m512_g1_20261116`（都在logs/rsl_rl/world_model/teacher_f下）。
B的后处理最初误指A目录，已改为B自己的600条记录重生成；原始训练、checkpoint、独立数据不受影响。


## 2026-11-16：v7首轮修复完成，WM随机化对齐参考xi33，push禁用

本轮按用户要求修复，旧v6长训保持停止。真实Teacher F的28项reward、权重、RSI/XY重基/Z贴地、
原始16×16 height map以及观测/RSI噪声保持本项目链路；不照搬参考资产初始化。
仅WMRL分支的**动力学domain randomization**采用参考方案，原PPO事件配置不改。

| 随机量 | v7配置 |
|---|---|
| 摩擦 | 每env一次U(.3,1.2)，该env所有robot碰撞几何共享；ground=.3、equal priority/max pair friction |
| 默认关节位置偏移 | 29维，每episode U(−.01,.01)；reset/resume区分，恢复后首次RSI保留保存的offset |
| torso COM | 3维，每env一次：x±.025m、y/z±.05m |
| mass/inertia | 原资产固定值，不随机化 |
| restitution/contact ke/kd | 原资产固定值，不随机化；不再用随机restitution映射solref |
| interval push | 禁用；无timer、无额外RNG消费、无velocity写入 |

Physics codec按参考顺序为mu1＋q-offset29＋COM3＝**33维**，替代v6的99维；
每次DR revision严格检查省略量固定、mu在各shape共享，并绑定常量hash。
WM输入由455降为**389＝state71＋action29＋xi33＋rawHM256**，即参考133＋HM256；
输出仍326 core＋17辅助＝343。Critic由1239降为1173。
Replay新增motion generation/id/frame及reference origin元数据，数据本体约8712B/transition。
schema `teacher_f_reference_dr_bounded_v7` / runner_version7，旧v6 checkpoint不直接resume，保留诊断读取兼容。

其他修复：

- 2个positive learned reward用sigmoid映射到真实weighted×dt上界（当前各.04），
  5个negative cost用negative softplus映射到非正域，scale用真实reward std。
  未对总reward做硬clamp，未修改环境奖励。范围正确仍不保证校准准确。
- Actor未来context由冻结的generation级MotionLib帧缓存按motion/frame重建，保留原SONIC
  ALL-q|ALL-qd reshape、orientation cache、sidecar、RSI origin及terrain语义。
  不再依赖未来真实episode存活，也不再从小eligible池反复抽样填batch；仅检查当前/历史有效及已知clip/episode horizon。
  初始之后真实reset不改变已经选定motion的虚拟reference。
- Replay保留当前与仍被引用的旧generation；换批后按replay引用prune。
  checkpoint保存必要的reference帧缓存；resume为新加载的live subset分配新generation，旧replay仍解析旧refs。
- SONIC历史只在physical terminated/timeout时重铺；WM连续性断点不再等同策略episode reset。
- WM normalizer改为每个**新真实transition**更新一次，不在10个replay minibatch中重复计数。
- 增加imagined reward各分项、各分项范围违例、total超上界比例、Actor起点unique fraction，
  以便下次直接定位model exploitation；原PPO可比TB指标保持。

验证：

1. 78项回归通过，覆盖DR33编码/重建/参考归一化、极端logit下reward符号/上界及梯度、
   sampler对未来episode_end/continuation独立、batch重复率、无真实future轨迹的reference推进。
2. Native4env×32step oracle共128 transition：原解析与GT混合奖励最大误差5.96e-8，
   exact任务memory误差0，reference生成H0与原command一致；
   solver读取mu/mass/contact-solref固定误差均0。
3. 双GPU每rank8env/8条v9 motion，3轮H32联合更新、真实motion reload、checkpoint保存成功，
   另一个新进程双rank恢复并完成iteration3。没有push或数值健康reset；这只是小规模短测。
4. 新旧reference generations覆盖所有保存replay，H0 parity最大误差1.91e-6，resume后3.81e-6（浮点origin重结合）。
   两rank所有module/normalizer与optimizer逐tensor相同，DR各自不同；
   WM norm count1600，resume后1920，恰等于新真实global transition数量。
   frozen SONIC不变。没有做8192规模的新耗时或长期收敛验收。

有界验证run `teacher_f_v7_repair_ddp_g12_20261116` 和
`teacher_f_v7_repair_resume_g12_20261116`，均位于 `logs/rsl_rl/world_model/teacher_f/`，
任务均已自然结束。报告 `logs/runtime_checks/world_model_v7_training.json`，
oracle `world_model_v7_oracle.json`。
当前尚未以held-out H1/H8/H32误差/奖励校准证明新模型ready，不把范围约束与3轮可运行等同发散已解决；
下一步应做新DR下受控的模型质量与短联合训练验证，**不自动恢复旧长训**。

本轮H32有界验证实际命令：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --num_envs=8 --max-motions=8 --max_iterations=3 --headless --small-terrain \
  --run_name=teacher_f_v7_repair_ddp_g12_20261116 \
  --buffer_steps=64 --replay_budget_gib=1 --replay_device=cpu \
  --warmup_steps=40 --wm_only_iters=0 --utd=0.05 \
  --wm_window=8 --wm_updates=3 --wm_batch=16 --pi_batch=4 --horizon=32 \
  --motion_reload_interval=2 --checkpoint_every=1 --checkpoint_keep=3 \
  2>&1 | tee logs/tmux/wm_v7_repair_ddp_g12_20261116.log
```

恢复验证：同配置、新run_name，`--max_iterations=4`，
`--resume=logs/rsl_rl/world_model/teacher_f/teacher_f_v7_repair_ddp_g12_20261116`。

## 2026-11-16：Teacher F WMRL v6正式长训，GPU1/2，500轮WM-only，每250轮换批

### 已按用户要求停止：参考仓库对照与checkpoint实测审计（2026-11-16）

训练已仅通过精确tmux session停止；两rank最后iteration952，GPU1/2释放，其他会话（含wm_tb）保留。
model_499.pt两份及原日志未删除。没有iteration952 checkpoint，因此对最新坏Actor的逐项归因仍受限。
本轮没有修改生产训练算法、真实reward、仿真初始化或恢复训练；只新增只读审计工具与报告。

**参考仓库不是预测reward的实现。** `supermimic/train.py` 的WM只拟合物理state增量；
`MDP.reward`每步由FK、reference和action history解析计算Gaussian tracking/negative costs，
`soft_termination`同样解析。Actor最大化discounted reward＋terminal Critic，
Critic TD(lambda)、gamma=.99、lambda=.95、5epoch×4minibatch、grad clipping与当前实现一致。
其WM输入/输出norm只在真实collect中更新一次，而当前实现在每个replay minibatch更新；
源replay1000、当前64；源Actor起点只检查reference clip剩余长度，不检查未来真实episode是否失败。

只读工具 `scripts/perceptive_sonic/audit_world_model_checkpoint.py`：
对两rank pre-Actor model_499和其保存的真实replay分别抽512条、最长32步window，
检查一步reward校准、GT辅助组成、真实动作open-loop误差、采样和梯度。
这些replay已经参与训练，不是held-out数据；比“泛化评估”更弱，但仍能检出以下不合格项。

| 确认问题 | 实测证据（rank0 / rank1） | 与参考的关系 |
|---|---|---|
| 学习reward不满足真实符号/范围 | 一步feet_acc约27.0% / 27.7%预测为正；初始512样本总reward13.5% / 16.4%超.24上界，rank0最大3.19 | 参考没有reward head，解析公式天然保留正奖励上界与negative cost符号 |
| reward问题不只来自预测next state | 将reward条件中用到的next-state/contact/timers换成GT后，feet_acc RMSE仍4.78 / 29.65级；符号错误持续 | 真实中间物理量缺乏约束时，affine reward head可以外推到不可能的奖励 |
| Actor起点有未来幸存偏差 | 同一buffer中，历史有效且reference足长有442434 / 434478个起点，当前仅43808 / 60272个 | 当前要求未来真实H32无失败/无干预，参考只看外部reference长度 |
| Actor batch大量重复 | batch2048实际不同起点约632–665 / 831–845个，余者重复 | 当前从小eligible候选池重抽填满；参考继续收集新候选到足量 |
| H32尚不可用 | 同真实动作rollout，H32 root RMSE .338 / .312m，HM RMSE .213 / .140m | 源也是训练W8/想象H32，但不能据此认定当前任务500轮就ready |
| WM断点与策略reset混用 | 保存的63步有效邻接中有2645 / 2692个非terminal干预断点；Runner对所有continuation断点重铺SONIC history | 推力需要切断WM监督窗口，但不等于Teacher策略episode reset |

GT oracle排除项：真实next state、真实contact/timers和真实learned labels代入外部task组合后，
总reward RMSE仅1.74e-5 / 1.28e-6，各解析项RMSE均小于1e-4；大幅值cost上的最大绝对差主要是float32加法顺序。
对参考原函数的随机状态检查：state_error最大差0；独立复算H32 TD(lambda)最大差0。
奖励dt只乘一次，Actor目标符号正确，终止/discount与输入梯度冻结方式未发现写反。
checkpoint499的WM norm count为71.2M；按每iter最大采样数推算到952仍小于200M，因此提前冻结不是本轮失稳原因。
HM标量loss虽小，但一个真实minibatch的trunk grad norm约1.20（state2.08、reward1.63），
所以不能仅据loss数值断言HM完全没训练。

重要的有意差异：源collect会clip动作到[-20,20]，本项目原Teacher F保存的agent.yaml为clip_actions:null，
因此本轮没有盲目照搬该动作限幅，也没有采用源资产初始化；两者仍以本项目Teacher链为准。
修正此前参数计数笔误：源Policy实际obs99、goal730，9,116,477参数；
先前helper误用了本项目93/640输入得出8.81M。它不是本次奖励越界的原因。

建议按可归因顺序修复，不仅给总reward硬clamp：

1. 对现有7个learned component按真实定义参数化：2个positive reward各在[0,.04]，5个cost非正；真实reward函数和权重完全不改。
   另用配对数据检查校准/尾部误差，因为满足范围仍不等于预测准确。
2. 像参考按motion id/frame生成未来外部reference，保存generation与RSI anchor等必要信息，
   不再依赖“未来真实轨迹存活”的context window；足量抽样，避免eligible池重复填充。
3. 分开物理episode reset、数值reset、外部push的WM断点；恢复Teacher的真实观测history语义。
4. 对齐真实collect时的normalizer更新，增加held-out H1/H8/H32物理单位误差、reward符号/范围违例和分项预测日志。
   启用Actor应有质量验收，不能只看500轮计数/单步normalized MSE。
5. 从pre-Actor checkpoint或fresh scratch进行分阶段短测，不恢复已退化Actor。
   不直接将buffer改成1000：8192env下约68GiB/rank及巨大checkpoint I/O，需先拆分外部reference存储职责。

总报告 `logs/runtime_checks/world_model_long_v6_reference_failure_audit.json`；
两rank原始审计 `world_model_long_v6_checkpoint499_audit_rank{0,1}.json`；
数学对照 `world_model_reference_math_parity.json`；history/normalizer数据 `world_model_reference_buffer_history_audit.json`。
训练继续保持停止。


### 长训约900轮时只读诊断：联合阶段已明显退化（2026-11-16）

本次用户询问曲线是否发散。最新状态快照两rank均至iteration910，前500轮WM-only完成，
已于250/500/750换批三次。进程/GPU仍正常运行，没有停训、改参数或重启。
最新已落盘checkpoint为model_499.pt；模型训练机械链路有效，但联合学习表现退化，不能视作正常收敛。

采用相同50轮窗口中位数，pre-Actor450–499对比latest840–889（rank0 / rank1）：

| 指标 | WM-only末期 | 最近50轮 |
|---|---:|---:|
| WM loss | 2.094 / 1.699 | 5.359 / 3.580 |
| state MSE | .869 / .466 | 3.433 / 1.856 |
| learned reward MSE | .523 / .492 | 1.387 / 1.201 |
| 完整episode回报 | −45.18 / −28.81 | −76.03 / −52.66 |
| episode长度（步） | 22.82 / 32.97 | 11.39 / 12.96 |
| bad_orientation最近episode比例 | .977 / .941 | 约1.0 / 1.0 |
| deterministic residual绝对均值 | 0 / 0 | 2.49 / 2.58 |

联合早期500–549的Critic loss中位39.2/43.3，最近219.6/199.8；
Actor裁剪前梯度最近中位约757.6，单轮超过1000。它们仍被原规则裁剪，不能等同“千级梯度直接step”。
所有已读取JSONL标量有限，无NaN/Inf数值溢出；问题是策略/世界模型联合训练失稳。
750轮换批之后退化加剧，但500启用Actor后残差与真实episode长度已经明显变化，
因此不能只归咎于换批或logger口径。

明确的模型奖励越界证据：Paper baseline1正奖励均<=1，正权重总和12.000001，
所有惩罚非正，dt=.02，故真实每步total reward上界约.24000002。
最近50轮imagined per-step mean reward中位.608/.796；其中30/32个iteration的均值已超上述上界。
这与实际每步reward中位−6.45/−4.10相反；两者state分布不同，不能直接当作配对reward预测误差，
但超过理论上界本身已证明预测奖励不满足真实任务约束。
当前compact_model.interaction_rewards是unconstrained linear输出经RunningNorm反归一化，
没有约束5项negative cost非正，也没有约束2项positive reward各自上界。
因此“Actor利用模型错误/奖励外推过度乐观”有强证据；具体哪项head及HM/state外推的贡献尚需配对诊断。
本轮没有直接改reward或输出激活，以免在运行中改变实验。

真实代价变化也符合退化：rank0每存活秒feet_acc由−264.0→−573.6，
anti_shake由−30.1→−79.9，低速参考残差变化惩罚由−.68→−79.3；rank1同向恶化。
地形平均等级从约.017/.052降到0，说明课程退回最简单等级。
当前耗时又受collection中12.4s量级峰值影响，最近50轮双rank总耗时中位约29.6s，
另一rank的WM时间含同步等待，不能当作WM计算突然变慢。

建议先暂停该实验并保留pre-Actor model_499；优先核验/约束learned reward的真实符号与上界，
再用配对验证及H32误差诊断评估Actor是否利用模型；WM单步MSE低或Actor loss变得更负均不足以验收。
**当前未执行停训，仍持续运行。**
证据：`logs/runtime_checks/world_model_teacher_f_long_v6_diagnosis_iter889.json`（窗口840–889，文件内另记latest_observed）。


用户授权开启长训；fresh scratch，不继承短smoke末期策略。
双rank同步共享模型，每rank8192env/4096条v9 train motion，global env16384，
完整12×33 Teacher F / Paper baseline1地形与原28项奖励；raw HM＋已验证的计算去冗余修复。

| 项目 | 设置 |
|---|---|
| WM warmup | iteration0–499仅更新WM，iteration500开始联合Actor/Critic；启动另有64个真实step预填 |
| Motion换批 | 每250 iteration触发一次，各rank4096 active motion，重置边界/history |
| 总训练目标 | 320000 iteration，沿用此前正式长训目标 |
| WM batch | 1024/rank，global2048（参考复现同款） |
| Actor batch | 2048/rank，global4096，H32 |
| WM训练 | window8、每iter10 updates、UTD.4 |
| 优化器 | LR2e-4，cosine decay250000，真实探索noise.1 |
| replay | CPU64，约4.37GiB raw数据/rank，预算8GiB/rank |
| CPU线程 | OMP/MKL8 |
| checkpoint | 每500轮保存，保留最近2份/rank；第一份model_499.pt覆盖WM-only完成点 |
| precision | 仍是当前已验证FP32/eager，不在此启动中引入AMP/compile/GPU replay |

session：`wm_teacher_f_v6_v9_e8192_m4096_w500_r250_g12_20261116`；
run：`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v6_rawhm_v9_e8192_m4096_warm500_reload250_g12_20261116/rank_{0,1}`；
console：`logs/tmux/wm_teacher_f_v6_v9_e8192_m4096_w500_r250_g12_20261116.log`。
tmux实时显示并tee落盘；每rank JSONL/TB保留原PPO可比标签、WMRL专属损失与分段时间。
状态报告：`logs/runtime_checks/world_model_teacher_f_long_v6_launch.json`。
仅验收启动，不等待长训结束；先前smoke已完成，其他会话保留。

命名tmux内实际命令：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=8192 --max-motions=4096 --max_iterations=320000 --headless --full-terrain \
  --run_name=teacher_f_wm_v6_rawhm_v9_e8192_m4096_warm500_reload250_g12_20261116 \
  --buffer_steps=64 --replay_budget_gib=8 --replay_device=cpu \
  --warmup_steps=64 --wm_only_iters=500 --utd=0.4 \
  --wm_window=8 --wm_updates=10 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --lr=0.0002 --lr_decay_iters=250000 --action_noise=0.1 \
  --motion_reload_interval=250 --checkpoint_every=500 --checkpoint_keep=2 \
  2>&1 | tee logs/tmux/wm_teacher_f_v6_v9_e8192_m4096_w500_r250_g12_20261116.log
train_exit=$?
printf '%s\n' "$train_exit" > logs/runtime_checks/wm_teacher_f_long_v6_exit_code.txt
```

## 2026-11-16：单rank4096env／4096motion的30轮耗时对照

### 单rank4096测试完成（2026-11-16）

单rank30轮完整完成，exit0；0–9仅更新WM，10–29联合更新均成功；各轮标量有限，
冻结SONIC不变，model_29.pt已保存约2.5GiB。tmux自然退出，GPU1释放，未启动下一路。

| 指标 | 单rank4096env/4096motion | 前次双rank8192env/rank |
|---|---:|---:|
| WM-only中位/平均 | 2.370 / 2.370s | 2.257 / 7.199s |
| 联合中位 | 5.836s | 5.385s |
| 联合平均 | 7.396s | 10.038s |
| 联合learning中位 | 5.551s | 4.899s |
| WM10次更新中位 | 2.008s | 1.745s |
| 起点采样中位 | .737s | .362s |
| Actor/Critic中位 | 2.736s | 2.708s |
| 常态collection中位 | .265s | .461s |

全局WM/Actor batch均2048/4096，H32一致；单rank每GPU承担完整batch，旧双rank分摊。
单rankglobal env4096、旧双rankglobal16384，不能由此精确隔离NCCL通信成本。
单rank常态联合轮没有明显更快；平均下降主要对应采集尖峰减少。
仍有iteration27/29的collection约12.51/12.59s尖峰，说明该现象不要求双rank/NCCL存在。
末轮checkpoint额外约4.30s，使最后一轮总耗时22.79s。尖峰根因尚未定位。

WM loss5.906→3.034、state MSE3.526→1.197、HM像素MSE.0929→.0223。
联合首轮到末轮Critic loss67.79→14.50；H32 imagined soft survival .492→.155，
Actor裁剪前grad norm12.42→133.34。最近100个完整episode回报从iteration10的−26.87到末轮−195.10，
episode长度24.60→25.36步，bad_orientation最近结束比例.942→.962。
这些短窗口的motion/terrain分布会变化，但末期真实回报与想象稳定性指标仍值得排查；
只能认为机械链路通过，不能据此判定策略已学好。累计数值健康重置125次（预填后iteration0为72），无效transition已排除。

结果文件位于run根目录：smoke_summary.json、smoke_review.json、iterations.csv、per_iteration.csv。
状态报告 `logs/runtime_checks/world_model_smoke30_single4096_launch.json` 已标记completed。


用户要求单rank耗时测试。空闲GPU1，fresh scratch，单进程（无distributed/torchrun），
4096env/4096条v9 train motion，Teacher F完整地形与原奖励。
保持上一轮全局训练工作量：WM batch2048、Actor4096、WM10updates×window8、H32、UTD.4；
前10轮WM-only，后20轮联合；OMP/MKL8，CPU raw replay64、预算8GiB，原始HM＋已验证的计算去冗余修复。
仅env/rank/GPU数量改变；bf16/TF32/compile仍未启用。

注意：旧双rank为8192env/rank（global16384），此轮为global4096；
env总数减少4倍，不能把差异全归因于NCCL。全局WM/Actor batch相同，便于拆分比较学习阶段。

session：`wm_smoke30_opt_wmb2048_e4096_m4096_g1_20261116`；
run：`logs/rsl_rl/world_model/teacher_f/teacher_f_smoke30_opt_wmb2048_e4096_m4096_g1_20261116`（单rank没有rank_0子目录）；
console：`logs/tmux/wm_smoke30_opt_wmb2048_e4096_m4096_g1_20261116.log`。
逐轮JSONL/TB同时记录；结束后自动输出iterations.csv、per_iteration.csv、smoke_summary.json。
初始化与64步预填单独于iteration耗时，不计入30轮。

命名tmux内实际启动命令：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=4096 --max-motions=4096 --max_iterations=30 --headless --full-terrain \
  --run_name=teacher_f_smoke30_opt_wmb2048_e4096_m4096_g1_20261116 \
  --buffer_steps=64 --replay_budget_gib=8 --replay_device=cpu \
  --warmup_steps=64 --wm_only_iters=10 --utd=0.4 \
  --wm_window=8 --wm_updates=10 --wm_batch=2048 --pi_batch=4096 --horizon=32 \
  --checkpoint_every=30 --checkpoint_keep=1 \
  2>&1 | tee logs/tmux/wm_smoke30_opt_wmb2048_e4096_m4096_g1_20261116.log
train_exit=$?
printf '%s\n' "$train_exit" > logs/runtime_checks/wm_smoke30_single4096_exit_code.txt
if [ "$train_exit" -eq 0 ]; then
  python -u scripts/perceptive_sonic/summarize_world_model_smoke.py \
    logs/rsl_rl/world_model/teacher_f/teacher_f_smoke30_opt_wmb2048_e4096_m4096_g1_20261116 \
    --iterations=30 --wm-only-iters=10 \
    2>&1 | tee logs/runtime_checks/wm_smoke30_single4096_summary.log
fi
```

## 2026-11-16：修复后重跑30轮smoke，恢复参考全局WM batch2048

### 本轮30 iter smoke完成验收（2026-11-16）

两rank均完成iteration0–29，退出码0，前10轮无Actor更新、后20轮Actor/Critic均实际更新。
model_29.pt已保存；mmap只读逐tensor检查两rank全部module/normalizer及optimizer状态完全一致，
SONIC权重冻结未变。tmux自然退出，GPU1/2释放。

| 阶段（双rank较慢者） | 轮数 | 中位耗时 | 平均耗时 | 最大耗时 |
|---|---:|---:|---:|---:|
| WM-only | 10 | 2.257s | 7.199s | 27.193s |
| WM＋Actor＋Critic | 20 | 5.385s | 10.038s | 26.505s |

与停止的旧run联合阶段中位10.889s相比，新run约2.02×快；learning中位从10.414降至4.899s。
新联合阶段分段中位：WM10次1.745s、想象起点采样.362s、Actor/Critic2.708s；
collection多数约.46s。iteration0/1/8/11/14/17/18/23/24/29的至少一rank collection超过5秒，
常见为12.5–12.8秒，较常态多约12.4秒，另一rank可能在同步阶段等待。
末轮checkpoint另耗8.6–8.8秒，均计入seconds；不能用“5.39秒中位数”掩盖10.04秒的平均成本。
尖峰仍需单独对真实reset/backend路径计时，未确定根因。

WM loss rank0由5.874→3.317，rank1由5.453→2.843；HM像素MSE也下降。
但从首个联合iteration10到末轮，H32 imagined soft survival约.54/.56→.020/.021，
Actor裁剪前grad norm10.76→478.15；数值均有限且梯度已按原规则裁剪，不代表478范数直接用于更新。
真实episode长度同段由20.0/27.27步→24.57/35.71步；完整episode回报略有改善，
所以不能仅凭imagined survival断言真实策略变差。此处应排查长想象rollout误差、
模型/Actor相互作用和仅10轮warmup的影响，不把链路通过当作收敛或长期稳定性结论。
数值健康重置最终rank0/1为286/97（含预填）；无效transition已排除。

逐轮指标/耗时：run根目录iterations.csv（60行rank数据）、per_iteration.csv（30行配对数据）；
机械验收smoke_summary.json；详细复核smoke_review.json。
状态报告 `logs/runtime_checks/world_model_smoke30_reference_batch_launch.json` 已更新completed。
未启动任何后续训练。


用户最新指令撤销“默认batch等于env数”。现在默认WM batch为参考的**全局2048**，
自动按world_size均分；单rank2048、双rank1024/rank。显式正数仍按rank解释，
`--wm_batch=0` 只保留为手动选择env同数模式，不再是默认。

本轮fresh scratch，每rank8192env/4096条v9 train motion，GPU1/2双rank共享模型，
完整Teacher F地形/奖励，前10轮WM-only、iteration10起联合更新，总30轮自动退出。
WM batch1024/rank（global2048），Actor2048/rank（global4096），H32；
已启用经损失/梯度等价验证的WM批量FK与Critic特征去冗余修复。
OMP/MKL8对齐参考线程设置；CPU replay64、8GiB/rank，其余保持；
本轮没有引入bf16/TF32/全图compile或更改真实仿真奖励。

session：`wm_smoke30_opt_wmb2048_e8192_m4096_g12_20261116`；
run：`logs/rsl_rl/world_model/teacher_f/teacher_f_smoke30_opt_wmb2048_e8192_m4096_g12_20261116/rank_{0,1}`；
console：`logs/tmux/wm_smoke30_opt_wmb2048_e8192_m4096_g12_20261116.log`。
tmux终端与console文件同时实时输出。每rank JSONL/TB逐轮记录，
额外有wm_update_time/imagination_sample_time/actor_critic_time；
结束后自动生成iterations.csv、per_iteration.csv和smoke_summary.json。

命名tmux内实际启动命令：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=8192 --max-motions=4096 --max_iterations=30 --headless --full-terrain \
  --run_name=teacher_f_smoke30_opt_wmb2048_e8192_m4096_g12_20261116 \
  --buffer_steps=64 --replay_budget_gib=8 --replay_device=cpu \
  --warmup_steps=64 --wm_only_iters=10 --utd=0.4 \
  --wm_window=8 --wm_updates=10 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --checkpoint_every=30 --checkpoint_keep=1 \
  2>&1 | tee logs/tmux/wm_smoke30_opt_wmb2048_e8192_m4096_g12_20261116.log
train_exit=$?
printf '%s\n' "$train_exit" > logs/runtime_checks/wm_smoke30_opt_wmb2048_exit_code.txt
if [ "$train_exit" -eq 0 ]; then
  python -u scripts/perceptive_sonic/summarize_world_model_smoke.py \
    logs/rsl_rl/world_model/teacher_f/teacher_f_smoke30_opt_wmb2048_e8192_m4096_g12_20261116 \
    --iterations=30 --wm-only-iters=10 \
    2>&1 | tee logs/runtime_checks/wm_smoke30_opt_wmb2048_summary.log
fi
```

## 2026-11-16：按用户要求停止smoke，诊断更新开销并调整WM batch

已只停止精确session `wm_teacher_f_smoke30_wm10_e8192_m4096_g12_20261116`，
两rank最后均为iteration28，即完成29轮（10轮WM-only、19轮联合），未到最终checkpoint。
GPU1/2已释放，其他session保留。已生成实际完成部分的CSV与summary，标记stopped_by_user、planned30/actual29。
**本轮没有重启训练。** 后续GPU调用均是无模拟器的有界算法诊断。

实跑rank0中位：WM-only每轮7.073s（collection .458、learning6.423），联合每轮10.889s
（collection .467、learning10.415）。多数真实采集只占.3–.5s；另有若干轮collection出现约12.4s附加峰值，
iteration27达到24.89s。峰值的reset/backend细分尚未实测，不把它直接归咎于solver warning。

对照参考 `supermimic_vibed/supermimic/train.py` 与真实复现args：4096env、WM batch2048、Actor4096，
WM窗口8、每轮10次WM更新、H32、Critic5×4；WM batch是独立参数，不自动等于env数。
参考使用MLP bf16、TF32、compiled WM rollout/error、imag_step、reward、critic_input、GPU replay和OMP/MKL8。
本次移植仍是FP32/eager、CPU replay、OMP1；并且冻结SONIC14.42M＋residual3.95M约18.37M参数，
参考Policy为9.12M（原计数已按99/730输入纠正）。冻结基座参数不更新，但其输入梯度仍需沿 imagined state/history 反传。
两边场景、策略与DR不同，不能用单一env数解释吞吐差异。

已修复两处已实测的冗余，保留原奖励与目标：

1. WM先递归预测state/HM/contact/timers，再将B×K摊平一次计算FK和小reward head。
   不再调用Actor用的完整task.step去算未进入WM loss的21项解析reward、path窗口、sidecar计数。
   WM每次更新FK由9次变2次（1次normalizer GT＋1次预测batch）。
2. Actor只对终点Critic value保留输入梯度，其余Critic特征按参考在Actor更新后no_grad批量重建。
   每个联合更新FK由65次降到34次，减少无用计算图；终点价值梯度、真实SONIC/Actor链不变。

同一小规模真实checkpoint、生产计算形状WM1024/Actor2048/H32、单GPU、无仿真/NCCL诊断：

| 算法段 | 修复前 | 修复后 |
|---|---:|---:|
| 10次WM更新合计 | 6.132s | 1.421s |
| Actor＋Critic平均 | 3.264s | 2.596s |
| WM forward/loss每次（代表值） | .237s | .030s |
| WM backward每次（代表值） | .272s | .064s |

这不是新8192-env端到端速度承诺。诊断的Actor起点来自保存的真实状态，context重复以隔离计算，
不声称是完整v9想象轨迹/收敛评估。Critic本身20次优化约.04s，主要Actor开销是H32前反向。
新的正常JSONL/TB额外记录wm_update_time、imagination_sample_time、actor_critic_time及有效batch。

按用户要求修改默认WM batch：CLI `--wm_batch=0`（默认）自动解析为**本rank num_envs**，
config直接使用同一规则；因此8192env/rank→WM8192/rank→双rank全局16384。
仍支持显式正数用于受控消融。启动会打印local/global batch，checkpoint保存解析后的值。
它比本次旧WM1024/rank大8倍，是增加WM训练数据量，不是直接提速手段。
GPU已通过8192 batch前反向/优化器有界验证。CPU replay采样成为更明显成本：
OMP1时该batch一次更新约.693s，其中sample .352、copy .076；OMP8为.448s，其中sample .0875、copy .0908。
余下bf16/TF32/完整rollout编译和GPU replay未接入生产，本轮未宣称达到参考1秒级。

后续完整规模命令应明确使用以下参数（本轮未执行新训练）：

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
# 激活supermimic、设置GPU/motion lib后，在命名tmux内保持python -u + tee + pipefail。
# --num_envs=8192 --max-motions=4096 --wm_batch=0 --pi_batch=2048
# --wm_window=8 --wm_updates=10 --horizon=32
```

74项回归通过，包含旧/新多步WM各分项损失、参数梯度、Actor目标/首动作梯度及更新参数等价，
也覆盖非零预测权重、跨episode/invalid mask与batch自动匹配。
总报告：`logs/runtime_checks/world_model_smoke30_diagnosis.json`；分段原始报告
`world_model_update_profile{,_optimized,_8threads}.json`；已停止run中的CSV保留逐轮全部指标。


## 2026-11-16：WMRL TensorBoard 对齐指定 Teacher F PPO run

参考：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-11-03_14-54-41_paper_baseline1_f_nohref_actiondyn_v9_Fterrain_env8192_motion4096_28500_scratch_g67`。
实际读取前1000个learning iteration（时间轴事件不作为迭代边界），共705个标签；
其中162个可比指标已在WMRL双rank有界验收中全部出现。历史events未改写。

| 标签 | 与原PPO一致的口径 |
|---|---|
| `Episode_Reward/*` | 28项原奖励，先累计weighted×dt，再逐episode除实际存活秒数，reset batch内平均 |
| `Episode_Reward_MaxNorm/*` | 同一episode奖励累计除固定20秒，保留原Isaac统计 |
| `Train/mean_reward` / `Train/mean_episode_length` | 最近100个真实结束episode的累计回报/步数；不是单步奖励均值 |
| `Train/*/time` | 上述episode指标，横轴为累计collection+learning秒数 |
| `Metrics/motion/*` | anchor/body位置、旋转、线/角速度与关节误差；原command reset的缓存采样顺序；phase-A/TCRS关闭标志为0 |
| `Episode_Termination/*` | 每个env最近一次真实结束原因，全env平均，可同时命中多个原因 |
| `Curriculum/terrain_levels` / `Diagnostics/*` | 地形等级、实际存活时间/20秒比例、motion reload边界 |
| `Authority/*` / `Waist/*/mu_abs` | 真实采集的确定性/带探索残差幅度、分joint group/地形、SONIC动作夹角；固定action scale逐关节记录 |
| `Reward/*` / `Reward/Terrain/*` | 与PPO共享原奖励诊断函数及有效mask，按地形分组；没有有效样本时不伪造0 |
| `Loss/learning_rate` / `Loss/value_function` | 当前LR及Critic MSE；WMRL的Critic监督来自imagined TD(lambda)，数据来源属于算法差异 |
| `Perf/total_fps` / `Perf/collection time` / `Perf/learning_time` | 本轮实际全局transition数除collection+learning时间，collection与learning分开计时 |

WMRL专属指标统一 `WMRL/*`：WM总损失及state/height/height-edge/reward/contact/timer分项、
Actor BPTT目标与梯度、imagined reward/survival、warmup启用状态、真实单步reward、
local/global sim_steps、数值reset与探索std等。JSONL保留原字段以兼容既有分析。
PPO的surrogate、KL、clip、policy std、PPO auxiliary/regularization权重和梯度拆分不伪造对应值。
`Authority/mag_weight/*`是PPO residual regularizer权重，WMRL没有该目标，故归为算法差异。

Episode日志与原PPO一致按rank本地环境统计，各rank独立TB目录；FPS包含world_size。
健康episode终止前捕获原始reward；数值失效行不记为task outcome；motion reload/外部RSI丢弃未完成片段。
已完成episode的100条窗口及累计训练时间写入checkpoint，新进程恢复后继续；当前物理episode仍重新RSI。

验证：每rank8env/8条v9 motion、GPU1/2、3轮共享更新及motion reload；新进程恢复至iteration3完成一轮。
各rank事件文件中162个可比标签无缺失；实际episode均值与checkpoint窗口一致。
73项算法/日志回归通过，含归一化、数值失效排除、events解析及共享PPO奖励诊断mask。
报告：`logs/runtime_checks/world_model_tensorboard_alignment.json`；参考标签清单
`logs/runtime_checks/world_model_tb_reference_tags.json`。
测试run：`logs/rsl_rl/world_model/teacher_f/teacher_f_tb_aligned_allterrains_g12_20261116/rank_{0,1}`，
恢复run：`teacher_f_tb_aligned_resume_g12_20261116/rank_{0,1}`。均已自然退出，长训仍停止。


## 2026-11-16：当前生产 v6，原始 HM 直接预测与监督

用户要求：HM编码不降维时移除AE。核实原图16×16=256，旧latent16×4×4=256，
两者维度相等；没有压缩收益。当前生产入口已移除AE encoder/decoder、AE optimizer、
重建阶段及re-encoding。只用 `height.unsqueeze(channel)` 保留原扫描网格逐像素数值，
原来的相对高度、裁剪和点序保持Teacher F输入口径不变。

- 动力学输入455＝invariant state71＋executed action29＋实际xi99＋raw HM256。
- 核心输出326＝物理增量70＋下一步raw HM256；另17维辅助输出，合计343。
- raw-HM监督为 `MSE(predicted_next_h, real_next_h) + 两轴相邻差分MSE`，edge_weight=1。
  不再存在AE重建损失。Actor imagined rollout连续使用预测HM，Critic同样直接读取网格。
- 更新顺序：真实采集 → 多步WM拟合 → Actor BPTT → TD(lambda) Critic；三组optimizer。
  冻结SONIC保持不变。原28项仿真reward及21解析/7预测拆分不变。
- schema为 `teacher_f_compact_raw_hm_v6`、runner_version=6；旧AE checkpoint显式不兼容。
  v5及更早的AE代码保留历史诊断用途，不再出现在生产runner模块或optimizer中。

DR维度对照：

| 参数 | 参考仓库 | Teacher F |
|---|---:|---:|
| 关节默认位置偏移 | 29 | 29 |
| torso COM偏移 | 3 | 3 |
| 质量倍率（torso、左右wrist yaw） | 0 | 3 |
| 动摩擦系数 | 1，各几何共享 | 32，各碰撞几何独立 |
| 有效接触阻尼比（原restitution映射） | 0 | 32 |
| 总计 | **33** | **99** |

新增66＝质量3＋摩擦多31＋阻尼32；属于Teacher F原DR作用于当前native物理的实际变化，
不是重复输入整套资产属性。static friction与restitution原始标签没有重复输入；
固定PD/惯量基值等留在常量和checkpoint hash。push是间隔外部扰动，其断点切断连续监督窗口，
不把未知随机冲量当作确定性转移。DR本身本轮没有改变。

本轮仅执行有限验收：GPU1/2、每rank4env/4条v9 motion、3轮共享更新及motion reload，
另一次新进程恢复只完成下一轮；原奖励/状态oracle32步。报告为
`logs/runtime_checks/world_model_raw_hm_{oracle,training}.json`。
最终69项回归通过；逐像素replay保真测试保证没有隐藏编码或插值。
两rank网络/normalizer/三组optimizer状态逐tensor相同，DR各自独立；SONIC保持冻结。
恢复验收rank0曾触发1次既有数值健康重置，失效样本已排除，后续完成更新。
run为 `teacher_f_raw_hm_v6_ddp_g12_20261116` 与 `teacher_f_raw_hm_v6_resume_g12_20261116`，
位于 `logs/rsl_rl/world_model/teacher_f/`。长训仍停止；未验证8192规模吞吐和收敛。
下文v5/AE状态及其报告为历史记录。


## 2026-11-13：历史生产架构 v5，精简动力学与外部任务职责

**长训仍停止；未恢复8192env/rank训练。** 当前 `train.py --world-model` 已切换到
`CompactTeacherAdapter → TeacherFWorldModelRunner → CompactWorldModel`。
下文早期v4启动/验收均为历史记录，不能作为v5性能证明；旧checkpoint因schema改变不兼容。

| 项目 | 旧v4 | 当前v5 |
|---|---:|---:|
| 动力学核心输入 | 6893 | **455** |
| 核心输出 | 大输出共3066 | **326**（Δstate70 + next HM latent256） |
| 全部回归/事件输出 | 3066 | **343**（核心326 + 接触2 + 足部计时8 + 学习奖励7） |
| Critic输入 | 6835 | **1239** |
| raw replay字节/transition | 39892 | **8940** |
| 外部参考context | 3771 | **887**，不送动力学trunk |
| 外部任务memory | 2728 | **493**，不作为动力学回归目标 |

动力学输入明确为 `invariant_state71 + executed_action29 + actual_xi99 + AE_latent256`。
对照参考仓库 `supermimic_vibed/supermimic/{networks,mdp,train}.py`：
参考输入133＝71+29+33，输出70；我们的额外项为latent256及Teacher F多出的DR自由度66。
xi99仅保留default q偏移29、三个随机body的质量倍率3、torso COM偏移3、
32个碰撞几何的实际mu32和有效阻尼比32。固定PD、默认姿态基值、惯量等作为常量保存，
每次DR刷新验证可从xi重建实际mass/inertia/COM/default；其余固定属性严格检查并绑定checkpoint hash。
因此不会为了降维删掉真实改变动力学的参数，也不重复输入整套资产常量。

职责划分：

- **AE**：raw height map → z(16×4×4)。raw HM只留在replay供AE训练与重新编码，WM不接收raw HM或额外足部/未来地形scan。
  AE仍为height MSE + edge_weight×两轴相邻差分MSE，edge_weight=1；WM/Actor不反传更新AE。
- **动力学**：MLP 455→2048→2048→2048，SiLU+LayerNorm；预测局部物理增量70与下一步latent256。
  全局位姿由现有积分器维护，FK由URDF及真实COM计算，不预测全部body位置/旋转/速度副本。
- **外部参考**：887维context包含当前14-body ref、orientation target、SONIC未来关节/root ref、swept reward未来foot XY、
  contact参考、地形level/family和motion完成标志。供冻结SONIC、解析tracking和小reward分支使用；不让物理模型预测已知ref。
- **外部状态**：previous action/residual、sidecar接触状态、足部计时、101帧path窗口和episode时钟共493维。
  action历史、sidecar计数、path窗口、clock按显式规则更新；无memory_head、无数千维历史回归。
  接触2维由小head预测；计时8维head只额外读取旧计时8及预测contact2，保留其必要历史依赖。
- **奖励/结束**：原28项Teacher F仿真奖励不变。21项用解析公式，包括17项原解析项、is_terminated及3项sidecar接触时序奖励；
  remaining 7项网络预测：foot_stance_support、undesired_contacts、feet_acc、foot_stumble、unsupported_touchdown、foot_slip、foot_swept_clearance_gaussian。
  小reward head读取trunk hidden和67维任务条件（预测足部状态、future foot XY、contact ref、地形标签、预测contact/timers、world root/heading），
  不输入完整context/memory。原朝向/anchor/path终止规则外置，timeout来自已知时钟/参考完成；无神经termination_head。
  接触时序解析项仍依赖预测contact，不能把“解析项”误解为不含模型误差。
- **Actor/Critic**：冻结SONIC基座不变；每一步用预测物理状态重建proprio、更新短history，并由外部ref供SONIC。
  Actor沿预测动力学、解析/预测混合奖励BPTT；Critic使用紧凑tracking误差、latent、xi、任务摘要及SONIC目标，不拼完整memory。

更新顺序保持参考：真实采集 → AE重建MSE更新 → 当前AE重编码 → 递归WM多步拟合
（state/latent/reward/timer MSE + contact BCE）→ 冻结WM/AE/Critic参数的Actor imagined BPTT
→ detached imagined轨迹TD(lambda) Critic更新。双rank同步四组optimizer梯度及全部RunningNorm；replay/DR/RNG各rank独立。
旧JointWorldModel/full-snapshot smoke仅保留历史诊断；v5验收用正常入口限制max_iterations，不用旧smoke代表当前架构。

验收：原Teacher F真实128条transition，21项解析最大误差3.58e-7，GT混合奖励误差3.82e-6，
外部任务状态转移误差0；这验证组成公式，不代表学习head已经准确。
GPU1/2每rank4env/4条v9 motion完成3轮AE/WM/Actor/Critic更新及实际motion reload，
新进程双rank从model_2恢复并完成iteration3；所有网络参数、归一化buffer和optimizer逐tensor一致，rank-local DR不同。
原SONIC权重不变；最终68项回归通过，含原始swept-query坐标可重建检查。
报告 `logs/runtime_checks/world_model_compact_{oracle,training}.json`。
此小规模验收不证明8192规模吞吐或长期收敛，AMP/compile和大规模数据搬运优化仍需单独测量。



## 当前状态：长训已按用户要求停止，性能诊断完成首轮

停止于iteration557，未达到首次2000轮checkpoint；后续未恢复训练。仅有界性能测试。
参考真实复现约.53s/iter；当前Actor阶段中位18.43s、均值31.57s，存在明显可避免开销。
已修复metadata-first Actor起点采样及重复clone，完整输入信息保留，66项回归通过。
生产shape微基准旧采样9.88s→1.52s（同为单线程），8线程.299s；非端到端训练速度保证。
另外确认缺失bf16/TF32/整段torch.compile，WM input/output与critic/replay宽度过重，后续恢复前需分段验收。
更长预热的8192 fixture采集中，physics仅44.5ms/control、原reward15.9ms、height encoder1.24ms，
CPU replay写入/D2H约359ms、整个采集约523ms；fixture动作分布不同，不当作真实v9完整吞吐。
首轮冷启动结果明显偏高，不用于稳态归因。
完整数据与范围限制：`logs/runtime_checks/world_model_performance_comparison.json`；详情见Teacher train log顶部。


## 历史：GPU1/2正式长训（已停止），每rank8192env／4096 v9 motions

历史session `wm_teacher_f_v9_e8192_m4096_v3_g12_20261113`（已停止）；两rank共享模型，完整Paper baseline1地形与原奖励，
总env16384、目标320000轮、WM-only500。两rank均通过iteration0并继续推进，启动验收时loss/reward均有限。
CPU raw replay64（约19.48GiB/rank），全局WM/Actor batch2048/4096；其他正式超参及最新可复用命令见Teacher train log顶部。
当前run `logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v9_e8192_m4096_ddp2_v3_20261113/`，
子目录rank_0/rank_1分别保存TensorBoard、JSONL与rank-local checkpoint。
启动证据`logs/runtime_checks/world_model_teacher_f_formal_launch.json`；只验收启动，不在此轮等待长训完成。
此前v1异常清理阻塞和v2有限爆炸尝试均停止并保留记录，当前fresh scratch，不继承其数据/normalizer/optimizer。


## 8192规模有限数值爆炸包络

仅isfinite不足：实际8192启动出现有限但1e17级reward的数值爆炸。现以宽松外层数值有效性
界限排除该类物理/观测数据：state/reference/action绝对值1e4、joint acceleration1e6、通用数据1e12。
这些是远超G1正常工作范围的数值健康检查，绑定training contract；不裁剪原reward值或改其函数。
失效行padding并标invalid，只重置对应env，不进入AE/WM/Actor监督、不决定课程输赢。
检查覆盖真实快照和动作，防止失效输入先污染Actor RunningNorm；capture后的失效标记同步flags/reward，
不产生与step返回不一致的标签。NaN与有限1e8 joint velocity注入均已恢复实测；CPU65passed。
首次正式v1/v2失败日志均保留；当前v3使用fresh scratch，不继承异常数据的normalizer或optimizer。


## 8192规模数值失效行与distributed失败路径

正式8192env/rank启动暴露个别非有限robot_bodies。旧错误路径在finally销毁NCCL时等待peer，
导致异常日志被清理阻塞遮蔽。现在worker异常先打印并失败退出，正常完成才destroy，
由torchrun处理同任务peer；没有对其他job或PID做批量清理。

NativeEnv检测物理状态/reward非有限行，标为invalid，原始有效监督完全不变；
仅为保持批张量形状对invalid行作neutral padding并清零reward标签，绝不将其作为真实样本训练。
这些行单独Teacher RSI reset，不作为课程输赢；其reset world mask会清除MJWarp warm-start。
collector只对valid transition检查动作时/奖励时context一致性，invalid边界切断window/history；
Actor RunningNorm也排除无效输入行，global moments支持各rank不等或零有效行。
日志数值计数`numerical_resets`和采集进度可用于追踪真实失效率。

实测4env主动注入NaN qd：该行invalid/结束/reset，后续恢复valid，其他行原奖励oracle通过。
报告`logs/runtime_checks/world_model_teacher_f_numerical_recovery.json`；CPU回归64passed。
重新正式启动使用v2独立run/session，8192env/4096motion/rank保持。


## 2026-11-13：双GPU共享模型正式训练

入口新增 `--distributed --nproc_per_node=2`，仍通过多行`python scripts/rsl_rl/train.py --world-model`启动；
内部torch distributed launcher启动两个rank。每rank有独立模拟器、v9 active subset、DR、replay和RNG；
六个网络中的可训练参数通过同步梯度共同更新，非两次独立实验。

所有RunningNorm合并各rank的count/mean/variance；AE/WM梯度按实际有效样本数加权，
Actor/Critic梯度在裁剪前归约。Actor缺少有效起点时所有rank同步跳过，避免collective不匹配。
模型初始化广播；两rank地形用共同seed构建，生成过程与motion loader的独立随机流隔离；
强校验reward/terrain mesh/observation schema一致。两GPU三轮NCCL实测包含真实reload，
checkpoint中的全部网络参数与归一化buffer逐tensor一致，环境DR参数不同。
证据：`logs/runtime_checks/world_model_teacher_f_distributed.json`；CPU回归63passed。

按用户指定，正式规模为每rank8192env/4096motion，总16384env；完整12×33 Paper地形，Teacher F原奖励不变。
WM batch1024/rank、Actor2048/rank，全局保持2048/4096。64步CPU raw replay约19.48GiB/rank，
保留H32和history10的连续窗口；1000步原默认会达到304GiB/rank，故按资源显式调整。
CPU replay只将被采样的训练数据搬到GPU；历史观测保留样本自身joint_defaults。

`--checkpoint_keep=2`滚动保留最近两个rank-local checkpoint，每份仍含raw replay、RNG、DR和课程。
`--resume=<共同run目录>`自动选择全部rank都写完的最新共同轮次，分rank恢复本地状态；
模型、optimizer、UTD计数共同恢复，物理环境重新RSI并切断replay边界。
正式启动命令/状态/进程对应关系见Teacher train log顶部；warmup64、WM-only500、总320000轮。


## AE 损失更新：高度和边缘差分均使用 MSE（2026-11-13）

按用户澄清，保留原来的高度与边缘差分两项，仅将各项L1算子替换为MSE：
`L_AE = MSE(h_hat,h) + edge_weight * (MSE(diff_x(h_hat),diff_x(h)) + MSE(diff_y(h_hat),diff_y(h)))`。
各MSE对batch、时间维及对应网格单元取均值；target detach；edge_weight默认仍为1.0，差分不除网格分辨率。
encoder/decoder仅由此重建损失更新，AE更新后重新编码WM监督目标的步骤保持不变。
此前验收记录中的AE loss来自旧目标，不能直接与MSE数值比较。


## 2026-11-13：Teacher F 观测噪声、显式 DR 条件与地形课程全部接通

本节替代此前“observation noise/DR/curriculum待接”的状态。
标准入口仍为 `python scripts/rsl_rl/train.py --world-model`，仅支持Teacher F / Paper baseline1。
现在默认启用完整12×33地形、原观测噪声、startup随机化、interval推扰动和原Paper课程。
`--small-terrain`仅用于2×8有限诊断。原28项reward函数/参数/权重未改，仍17解析+11预测。

新增 `world_model_training_contract.py` 读取原 `PerceptiveSonicEventCfg` 和观测声明，
source SHA256写入checkpoint metadata；不把SuperMimic的33维参数表硬套到Teacher F。
沿用参考实现的参数条件原则：真实step的实际参数→raw replay→WM多步拟合/想象rollout与Critic。

| 项目 | Teacher F采用的配置 | 生效时机 |
|---|---|---|
| joint defaults | 每关节原默认位置加U(-.01,.01)，同时更新PD action offset | startup一次 |
| torso COM | x±.025m、y/z±.05m | startup一次 |
| torso/wrist-yaw mass | U(.8,2.5)倍率；inertia同比缩放 | startup一次 |
| material | 原64个bucket，读取原static/dynamic/restitution范围 | startup一次 |
| root-COM velocity push | 原6维velocity range，以增量加入当前COM velocity | 每环境4–6s，跨episode计时 |
| terrain curriculum | timeout+1；hard failure且非timeout−1；原边界clamp/recycle | 真实episode reset前 |

Newton材质映射是显式近似：采样dynamic mu作为单Coulomb系数，采样恢复系数映射到
contact damping ratio/time constant（2×physics_dt）；robot-ground priority保证随机mu实际生效。
原static-mu目标和palette/assignment保留provenance；无法独立表达PhysX静/动摩擦，也不声称
接触恢复/混合规则逐项等价。**不会只写MJWarp不使用的restitution字段然后把它当作已生效DR**：
WM physics context包含实际mass/inertia/COM、mu、ke/kd、关节默认位姿与PD参数。
直接读回MJWarp solver验证mu/mass误差0、solref误差5.96e-8。

context新增 `joint_defaults`（2×29），schema升到`paper_baseline1_wm_policy_v4`。
重建真实历史和想象proprio均用replay各自保存的defaults，而非当前env值；Actor没有直接拼入
mass/friction等特权参数，它们显式供WM/Critic使用。解析FK/reward使用实际body_com。
adapter支持physics_context callable，读取实际当前值，避免reset/restore后沿用旧快照。

观测噪声读取原Teacher声明：angular±.2、q±.01、qd±.5、gravity±.05、future orientation6D±.05，
action与future q/qd不加该传感噪声。真实采集、真实history重建和每一步想象obs均应用；
Policy history与Actor当前proprio使用独立采样，对应原policy/proprio_seq观测组。
物理state、WM监督标签、奖励参考和height scan保持clean。
AE输入改为原Teacher的`(scanner attachment z − terrain hit z − .5).clip(-1,5)`，
绝对world hit与validity仍留在memory供reward/WM使用。sensor view改为动态访问native.data，
修复缓存对象绕过lazy refresh、reset后扫描不更新的问题，并有独立回归。

外部push发生在reward/pre-reset capture之后：保持物理transition的真实端点，不让WM拟合
缺少随机冲量输入的跳变；collector切断continuation并更新segment identity/history。
课程调用原`terrain_levels_motion_horizon`及被动gate logger，无easy replay；motion reload和resume
的管理性reset不升降级。terrain level/type/origin、DR参数和push timer均进入environment checkpoint。
resume先恢复实际参数和课程，再重新Teacher RSI并建立新replay边界；不恢复仿真物理状态。

GPU1完成64env、完整12×33地形、三轮联合训练和新进程追加一轮：
29,696条真实transition、916次课程reset、77次推扰动；warmup阶段不更新Actor，后续Actor/Critic
与motion reload均成功；恢复后的Adam step为AE4/WM8/Actor3/Critic60，冻结SONIC不变。
检查了旧replay suffix不变、实际mass/COM/defaults进入context、新episode IDs与continuation边界，
并验证恢复的随机参数/课程/计时器。CPU回归 **62 passed**。

权威报告：`logs/runtime_checks/world_model_teacher_f_complete.json`；
原奖励/physical DR数值对照：`world_model_teacher_f_training_features_v2.json`；
可运行性汇总：`world_model_teacher_f_ready.json`。完整命令、run/session/GPU与恢复点见Teacher train log。
此前v3 fixture/单轮报告保留为历史，不代替本节v4配置和感知验收；旧WM checkpoint不能直接恢复到新schema。

配置现已完成，可进入native WM正式训练。此结论不代表长训已收敛、大batch吞吐已优化或PhysX完全等价。
正式默认仍warmup64、WM-only500、UTD.4、horizon32等参考架构设置；本轮仅有限诊断覆盖，未开长训。


## 2026-11-13：持续训练 runner、warmup、motion reload 与 resume（已验收）

新增标准入口 `python scripts/rsl_rl/train.py --world-model`，task显式限定
`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel`。原单轮
`--world-model-smoke`保留；PPO/Student入口不变。runner在任务侧读取env并组装tensor，
`rsl_rl/world_model_teacher`只负责网络、loss、replay和不依赖模拟器的schedule。

本轮优先参考 `supermimic_vibed/supermimic/train.py` 的现成训练节奏：

- 初始真实采集64 vector steps；默认前500轮仅AE/WM，随后BPTT Actor和TD(lambda) Critic。
  Actor正常参与采集并更新真实输入统计，WM-only期间不执行其optimizer。
- UTD默认.4，使用带余数的采集累加器（2/3步交替），余数保存在checkpoint。
- 每轮先真实采集，再AE更新、最新latent重编码、独立WM minibatch多步拟合，最后想象Actor/Critic。
  默认WM window8、10updates、batch2048，Actor batch4096/horizon32。
- real collection探索噪声.1加在残差上，保持`action=base+scale*residual`及reward的残差历史一致；
  想象更新使用无探索噪声的策略输出。当前默认scale1，对应参考实现action-space噪声幅度。
- Actor Adam betas .9/.95；cosine LR到250000轮后为初始LR的.03；其他优化配置沿用现有移植。

motion subset reload来自本项目原Teacher runner（默认每250轮），并非参考仓库的仿真逻辑。
reload同步原sidecar、全env Teacher RSI/cache reset、collector episode IDs和proprio history。
保留旧replay原始输入/标签，切断continuation，不伪造终止reward；可微输入不依赖失效的旧motion slot。
现在`NativeTeacherFEnv.reload_motions()`是协调入口；直接外部改bank后step仍有generation保护。

网络、四组optimizer和RunningNorm跨iteration持久保留。checkpoint保存raw replay、RNG、
UTD余数、真实仿真步数、warmup状态和reload计数；CLI `--resume=<path>`恢复算法状态，
物理环境重新RSI并切断新旧数据边界。`--max_iterations`是绝对目标轮次。
不声称仿真状态、同一active subset或后续轨迹逐步精确恢复。
metadata绑定Teacher F reward/mesh schema、布局、网络基座SHA、motion root及训练配置；
不把临时采样的clip keys误用成恢复时必须相同的schema。

GPU1有限诊断：3轮依次通过WM-only、Actor/Critic更新、真实motion reload。
保存的WM Adam步数2/4/6，warmup时Actor optimizer state为空，冻结SONIC不变。
随后新进程从`model_1.pt`的iteration2恢复，完成2/3轮，最终AE/WM/Actor/Critic Adam步数
4/8/3/60，sim_steps400；旧replay标签保留，新物理episode IDs增大且continuation切断。
报告 `logs/runtime_checks/world_model_teacher_f_loop.json`；完整命令、run/session及首次layout
初始化失败修复记录在Teacher train log。逐轮JSONL和TensorBoard均写入run目录。
CPU回归 **59 passed**，含UTD余数resume、window/history跨reload拒绝、ring覆盖与部分reset。

目前仍 `full_production_training_ready=false`：尚缺原Teacher observation noise、
startup/interval domain randomization和terrain curriculum。默认大batch/长horizon尚未做吞吐、
显存或收敛验收；本次只用小规模诊断配置，未开长训。28项原奖励和17解析+11预测分区未变。


## 2026-11-13：Teacher F 真实 MotionLib、horizon RSI 与 reset noise（已验收）

`world_model_motion.TeacherMotionBank` 直接复用原 SONIC `MotionLibRobot`，读取实际
v9/train catalog（18,562 条）及原 `ReferenceContactEventCatalog/TensorBatch`。
body/joint convention 显式复用本项目原 mapping 和14个跟踪 body，保持冻结官方 SONIC 的
canonical joint order。未引入参考仓库的仿真资产或 spawn 高度规则。

- 每个环境独立维护 motion ID、clip长度和起始帧；长 clip 原样调用
  `sample_episode_horizon_start_frames(T,1000)`，短 clip从0播放。
- root/关节 reset noise 的范围读取原 `PerceptiveSonicCommandsCfg`，旋转乘法使用原
  Isaac2 wxyz 数学；顺序保持 noise → 原关节clip → XY rebase → mesh Z snap。
  正常运动和零DoF standing carrier 分支保留 Teacher 原处理。
- `TeacherFReferenceState` 支持原 MotionLib 的当前/未来 p/q/v/w、未来关节q/qd、
  变长边界和原 sidecar offsets。部分重置只更新被选环境的参考身份、anchor与cache。
- 当前禁止在存活 env 下静默替换 active motion subset（generation检查报错）；
  多 iteration runner 将来必须显式协调全环境reset与collector边界，不能直接reload后继续拼window。

GPU1实测报告 `logs/runtime_checks/world_model_native_teacher_f_live_rewards.json`：
4env ×16steps，4条真实采样动作，覆盖短 clip和1014帧长clip（起始3/11帧均在允许范围）。
额外主动partial reset验证未选环境的物理状态和motion identity不变；受控failure/timeout各1次。
17项解析reward累计最大误差 `7.45e-9`；完整FK混合ground-truth composition误差
`7.45e-8`；28项加和与env返回误差 `5.96e-8`。11项 learned head 在该oracle中使用
真实分项标签，验收的是分区/组合，不代表预测已收敛。
真实AE更新、re-encode、WM拟合通过；AE loss `.04753689`、WM loss `6.45109272`。

随后通过标准 `train.py --world-model-smoke --live-motion --max-motions=4`，
在 named tmux `wm_teacher_f_live_smoke_g1_20261113` 完成一个完整 iteration0：
20步真实Base+Residual采集 → AE → WM10次 → imagined Actor horizon4 → Critic → checkpoint回载。
AE `.03365773`、WM `1.75980186`、Actor `-.82184446`、Critic `1.13621509`；
基座不变、Actor有有限梯度、WM/AE梯度隔离、回载动作误差0。
run为 `logs/rsl_rl/world_model/teacher_f_smoke/teacher_f_wm_live_smoke_g1_20261113/`，
命令和GPU/PID验收已写入Teacher train log。报告的sampling字段从已保存checkpoint metadata补录，
未改动训练数值或checkpoint。CPU回归 **56 passed**。

`supermimic`已补齐原MotionLib所需easydict/loguru/lxml/wandb（在线logging禁用），
未替换torch/Isaac。保持 `full_production_training_ready=false`：下一步仍需多iteration
runner/warmup/reload、原observation noise、startup/interval DR、原terrain curriculum。
原28项环境奖励和17解析+11预测分区均未改动；没有启动长期训练。

## 2026-11-12：Actor/Critic BPTT 接入与 iteration 0 smoke

GPU1 已按用户授权使用。一轮真实架构 smoke 经 `python scripts/rsl_rl/train.py
--world-model-smoke`、`supermimic`、named tmux session 完成并自然退出。完整命令、
路径、优化器和验收记录见 Teacher train log 文首。新 flag 在 legacy Kit imports
之前分派；不带该 flag 的 PPO/Student 路径不变。仅接受明确的 WM Smoke task，
固定 `--max_iterations=1`，不会把确定性 fixture 误当生产长训。

本轮复用：

- `FrozenSonicBase` 直接使用现有 SONIC `BaseModule` 与原 `vector-quantize-pytorch
  ==1.28.2` FSQ，官方 `sonic_release` tensor由现有
  `export_perceptive_onnx._load_sonic_release_state` 提取，无另写 checkpoint loader。
  checkpoint原有 TRL trainer metadata 无需装入训练runtime；纯tensor严格加载。
  **不是**旧 `artifacts/sonic_wm/frozen_sonic.pt`（其来源为Student run）。
- 官方encoder/dynamic decoder共14,415,453个冻结参数，仍保留对input的梯度。
  对照已有 `UniversalTokenModule` 的同权重 g1 路径，随机输入输出最大误差0，
  对 proprio 的梯度非零。没有复用PPO的no_grad动作映射来切断BPTT。
- Critic的MLP `[256,128]`、RunningNorm、imagined return / survival、BPTT、Actor
  gradient clipping、TD(λ)及critic fitting公式来自 `supermimic_vibed` 的
  `networks.Critic` / `train.policy_update`。minibatch用tensor_split保留尾样本，
  freeze context异常退出时也恢复requires_grad flags。

Teacher F IO对齐：

- native articulation的public `joint_ordering`显式使用本仓库
  **`G1_29DOF_JOINT_ORDER`**。它是原Teacher/SONIC articulation order，不能与
  importer's SDK/DFS order混淆。动作库q/qd按joint name映射；FK仍使用对应命名轴。
- proprio frame为93维 `[angular_b, q-default, qd-default, previous_action, gravity_b]`，
  history newest-last。给SONIC decoder的是原 **term-major** 930维；Residual Actor
  使用latest proprio + base action +空间latent，输出29维Δa。
- G1 reference保留原 `command_multi_future` 的 `[ALL future q | ALL future qd]`
  flatten后reshape(10,58)，再逐帧concat6D relative orientation；不凭语义擅改排序。
  orientation根据 **predicted** root state重新生成；future joint/body reference是
  外生时间表，不读取future real robot/sensor memory。
- context新增具名 `future_joint_reference`，schema为
  `paper_baseline1_wm_policy_v3`；先前v2 replay/model layout不可混用。
- action/residual history和episode clock函数式推进；其余memory、geometry由WM
  预测。初始真实history从replay按episode/step连续性重建，不跨reset或缺帧；
  buffer已覆盖必要history时拒绝start，不用伪造帧补齐。

本轮 `teacher_f_wm_actor_smoke_g1_20261112` 使用4env、20 real steps、horizon4，
官方冻结SONIC + 初始zero residual参与真实采集；AE1次 → latest re-encoding →
WM10次 → imagined Actor1次 → Critic5epoch/4minibatch。网络使用当前默认Actor/
WM/Critic结构，没有用线性base替代SONIC。无reset/observation/exploration noise，
无生产随机化或课程；这些必须另行接入，不能用此smoke宣布策略质量达标。

`logs/rsl_rl/world_model/teacher_f_smoke/teacher_f_wm_actor_smoke_g1_20261112/smoke_report.json`：

| 项目 | 本次结果 |
|---|---|
| iteration | 0 完成，已保存 `model_0.pt` |
| AE / WM loss | `.04154085` / `1.9798402`（随机初始化诊断值） |
| Actor / Critic loss | `-1.3187028` / `.29862356` |
| Actor grad norm（裁剪前）/ first action grad norm | `2.5778518` / `.00659639`，有限且非零 |
| frozen base / WM / encoder边界 | base逐tensor不变，WM/encoder不接收Actor参数梯度 |
| checkpoint | modules、四组optimizer、Torch/Python/NumPy/CUDA RNG、raw replay保存/回载 |
| 回载后action误差 | **0**，恢复iteration计数1 |

checkpoint不保存/恢复物理仿真现场；生产resume仍须重建live collector/reference/
history，不能宣称整条sim轨迹bitwise恢复。完整FK混合奖励oracle也已在GPU1补跑，
真实transition上的误差约 `5.96e-8`（11个interaction项用真实标签作composition
oracle，仍不代表网络预测精度）。新增CPU回归后为 **54 passed**。

当前还缺：生产motion库与稳定identity/reload、horizon sampler及noise、startup domain
randomization、Teacher F课程、可持续多iteration runner/Gym task、基于WM误差的Actor
warmup门禁及正式评测。外生context schedule当前取自连续真实window，只用于这次
集成诊断；生产imagined reference provider不能依赖未来真实episode/sensor状态。
**full_production_training_ready=false**；未启动长训。

## 2026-11-12：Teacher F 真实 28 项奖励、终止/reset 和 AE/WM 更新

本轮 native 集成仍固定 **Teacher F / `Paper_baseline1EnvCfg`**。`NativeTeacherFEnv`
从当前源文件的 `PaperBaselineRewardsCfg` 和 `PerceptiveSonicTerminationsCfg`
声明解析参数，直接调用原 task reward functions；没有另维护权重/std 配置表。
为避开无关旧相机导入，MDP exports 改为 lazy，原所有公开名字和目标有回归校验。

版本边界做了显式固定：

- 原 `sonic` 的 Isaac2 wxyz quaternion helpers 与 stock scalar functions 保留在
  `teacher_legacy_math.py` / `teacher_legacy_rewards.py`，附原 BSD 许可。
  GEAR anti-shake helper保持原实现与 Apache 许可。native tensor view 提供旧
  Teacher 的 wxyz link pose、COM velocity 和 Tensor 接口。
- 新版 Isaac 的同名 `undesired_contacts` 改读 normal-force history；Teacher F
  需要原 **total-force history**。本分支明确沿用后者，测试包含只有切向历史力
  超阈值而 normal force 为零的情形，防止版本升级静默改变奖励。
- `PersistentPathNoProgress` 的原状态机共享到 `TeacherPathNoProgressState`；
  旧 manager term仍保留原类名/接口，native manager 使用同一数学。它拥有独立
  **101 帧**历史；不是 command 的 32 帧 path history。回归验证 101 帧窗口和
  `ceil(.75/.02)=38` 步 persistence，stationary robot / moving reference 从
  zero-indexed step 137 开始终止，并与原完整类逐值对照。

真实 step 顺序：apply action → 四个 5ms physics step / contact history →
episode counters → 原 termination → 原 reward → **pre-reset capture** →
仅重置 ended rows（原 RSI 几何、reference/sidecar cache、termination state、
action/residual history）→ command reference advance。root/joints reset writer
现在支持子集，未终止行的物理状态和 episode counter 有实测隔离检查。

实测报告：`logs/runtime_checks/world_model_native_teacher_f_rewards.json`。
GPU 3、4 env、16 控制步，同源缩小地形 bank、真实 v9 reference/sidecar，
持有 RSI target 的确定性集成 fixture，未使用训练中的 Actor。

| 检查 | 结果 |
|---|---|
| 原 Teacher F rewards | 28 项全部执行且有限 |
| 17 项解析公式 vs 原 reward functions（真实 body tensors） | 最大绝对误差 `5.59e-9` 以下 |
| 解析项 + **11 项真实标签** vs real total | `5.97e-8` 以下 |
| 全部分项之和 vs env total | `1.20e-7` 以下（float32 累加） |
| 受控 physical failure / episode timeout | 各 1 次，flags 分开；timeout 无 termination penalty |
| reset 前终态、只 reset ended rows | 已验证，其他 env state / counter / continuation 保留 |
| 真实 replay → AE update → latest re-encoding → WM update | 已运行，各 gradient 有限 |
| WM backward 到 AE | 无泄漏（AE grads 为 None） |
| 有效 WM window transitions / replay allocation | 本次 32 / 2,373,376 bytes |

本次 AE loss 约 `.05796`、WM loss 约 `6.3786` 仅为一次随机初始化诊断值，**不是
收敛/策略效果结论**。混合 composition oracle 用真实交互标签，只验证分区、权重
和 dt，不代表 11 个 learned heads 已准确预测奖励。完整 FK-composed hybrid oracle
增加为 `--check-hybrid-fk` 选项；新增选项尚未在本轮真实场景执行（之后 8 卡已有
其他评测），默认值不将它记为已通过。此前独立 FK/native state 与合成 BPTT 测试
不能代替这项联合检查。

回归 **50 passed**，包含原 Teacher termination oracle、total/normal force 区别、
native link/COM/wxyz view、所有旧 lazy export mapping，以及既有 WM/hybrid/reset
合同。真实场景 Actor/Critic 尚未训练；生产 sampler/noise、startup randomization、
curriculum、完整 Gym/task/runner 与 checkpoint/resume 仍未接通，
`full_teacher_ready=false`。legacy raw-native collector guard 仍保留，只有明确转换
过的 Teacher tensor view 可用于当前集成测试。

```bash
CUDA_VISIBLE_DEVICES=<free_gpu> PYTHONPATH=$PWD/rsl_rl UNITREE_RL_TASK_SCOPE=perceptive_sonic \
  ~/miniconda3/envs/supermimic/bin/python scripts/perceptive_sonic/check_world_model_native_rewards.py
# 另行验收完整 FK-composed hybrid oracle 时，增加 --check-hybrid-fk。
```

## 2026-11-12：Teacher F reference/path/sidecar 状态接入

本分支明确锁定 **Teacher F = `Paper_baseline1EnvCfg`**。保持
`PaperBaselineRewardsCfg`（四帧 swept clearance、`soft_landing=None`、保留三个
sidecar contact cost）和 `PaperBaselineCurriculumCfg`（无 easy replay）。没有
切换到 NoSwept、NoSidecarCosts 或原始 PerceptiveSonicTeacher 的另一套目标。

本轮复用本项目原链路：

- `tracking_z.py` 的十个 reference/path 方法原样移入无 Isaac 依赖的
  `TeacherPathReferenceState`：512 点 reference path、32 帧 robot history、路径投影
  与带 arclength band 的投影、time-step target、一次 step 一次 commit/sync、
  原始绝对帧 sidecar lookup。原 Teacher 通过 mixin 使用同一实现，方法行为不变。
- `_refresh_body_relative_buffers` 的原数学也共享，旧 Teacher 继续使用旧数学
  callbacks；native adapter 明确使用同一 GEAR-SONIC 的 wxyz quaternion helpers。
  姿态 target 仍是 reset 时缓存，不随着每个 reference step 重算。
- 原 sidecar/anchor recovery 的状态清零移到 `teacher_reset_state.py`，原 reward
  模块保留原名导出；`tracking_z` 和 native reference adapter 共用原先的 cache
  invalidation 顺序。未改变任何 reward 公式或权重。
- exporter 使用原 `MotionLibRobot` 的完整 857 帧序列，并调用原
  `ReferenceContactEventTensorBatch` 加载 **真实 v9 sidecar manifest**，严格校验
  frame count。没有重新估计接触标签，没有用实际 Fz 替代 reference sidecar。
- `TeacherFReferenceState` 固定原 14 个 tracked bodies，保存
  `reference_anchor_z_offset`，重建 path、初始化 robot history / progress baselines，
  清除对应 env 的 sidecar 累计量。支持原十帧、0.1s 间隔的 future body p/q/v/w
  查询，并在 clip 尾部 clamp；参考推进保持在 current-step reward 之后。

验证：`logs/runtime_checks/world_model_native_teacher_rsi.json`，GPU 3、8 env、
同源缩小地形 bank、16 控制步；初始化仍由前一节 Teacher RSI 公式完成。

| 项目 | 结果 |
|---|---|
| Teacher profile | `Paper_baseline1EnvCfg` |
| tracked body count | 14，与原 cfg 一致 |
| reference path 起点误差 | **0** |
| reference path 点数 | frame-0 为 512，mid-clip 为 429 |
| robot history 长度 | 初始 1 + 16 步 = 17 |
| orientation cache | 16 步 reference advance 后不变 |
| sidecar 绝对帧 | `0/428 → 16/444`，使用原 mask/confidence |
| RSI / PD / body mass 对照 | 继续通过 |

**46 项回归通过**：冻结的原 Teacher 实现 oracle 与共享路径/投影/sidecar lookup
逐值对照；部分 env reset 不影响其他 env 的 history/累计量；同 step 不重复
commit/sync；native future reference 的首帧/clip-tail 查询；拒绝 NoSwept fixture。

边界：这次完成的是原 reference/path/sidecar **状态协议和 reset cache** 的
接入。32 帧 command path history 不是 `PersistentPathNoProgress` 的 101 帧
termination history，不能混用。后者、完整 CommandTerm 采样/噪声/逐环境自动
reset、可选 TCRS/metric hook、28 项真实 reward manager 和 collector 联合验收
仍待接入。当前仍不启动 WM 长训，`full_teacher_ready=false`。

## 2026-11-12：按本项目 Teacher 对齐 native RSI 初始化

用户明确限定参考边界：**WM/replay/BPTT/critic 训练架构优先复用
`supermimic_vibed`；仿真、资产和初始化以本项目原 Teacher 为准**，特别是
`mdp/tracking_z.py`。前一阶段仅靠 default standing 的 `.025` sole lift probe
不是原 Teacher 初始化验收，已由下述真实 RSI probe 替换；旧报告保留为历史记录。

当前 native simulation cfg 不再调用外部仓库 `make_sim`。它显式使用本项目
Teacher 的 `physics_dt=.005`、decimation=4，并为凹地形选择原生 triangle contacts。
先前 MuJoCo mesh-contact convex hull 路径上的异常抬升已定位；保留同一三角网格
切换 native contacts 后消失。它与初始化语义对齐是两个独立检查，不互相替代。

初始化以当前 Teacher 为唯一语义来源：

1. 通过原 `sonic` 环境的 **MotionLibRobot** 读取本仓库 v9 PKL，使用原有 50Hz
   resampling、FK 和速度计算。`export_teacher_rsi_probe.py` 只导出验证 fixture，
   不另写 CSV/motion loader，也不改变训练的 episode-horizon sampler。
2. 原 `tracking_z.py` 的 XY 重锚、reference-height snap、zero-DoF standing snap
   三段纯 tensor 公式抽取到 `world_model_spawn.py`，原 Teacher 和新 adapter
   共用，回归测试与抽取前完整函数 oracle 逐值比较。
3. 普通 RSI：写选定 frame 的 root/joints/velocities，缓存**同一 frame**的
   `rsi_xy_anchor`，XY 减该 anchor（保留训练 pose noise，eval 则 pin origin），
   root XY 处查询真实 mesh，然后
   `z = mesh_z + clamp(ref_anchor_z - min(ref_foot_z), .35, 1.2) + .02`。
4. zero-DoF carrier 才 reseed 默认站姿和零 joint velocity，按实际两脚中心查询
   mesh，取较高 terrain Z、较低 ankle Z，使用 **`.06` ankle clearance**，
   可升也可降 root。普通 motion 不执行这个分支，不再用 lift-only sole heuristic。
5. 原 `write_root_state_to_sim` 的 layout 是 link pose + **COM velocity**。
   新 backend 只在 I/O 边界将 wxyz 转 xyzw，并写 COM velocity，未把原参考速度
   偷换成 link velocity 或零速度。

`NativeTeacherMeshQuery` 从已经导入的真实 USD terrain 三角形创建查询 mesh，
保留 `terrain_height_query.py` 的 ray start `mean(origin_z)+2.5`、max distance 8m
和默认 miss fallback 语义。没有用 foot/torso scan max 替代 root/foot-center 查询，
也没有用重生成的 heightfield 替代 mesh。

实测报告：`logs/runtime_checks/world_model_native_teacher_rsi.json`。物理 GPU 3，
8 env，缩小的 2×8 同源 PaperBaseline 地形 bank，交替使用 v9 walking clip 的
frame **0 / 428**（共 857 帧），无 reset noise，初始化后保持 RSI joint target
运行 16 个控制步。这是初始化验证，不是训练 sampling 或完整 Teacher policy。

| 检查 | 结果 |
|---|---|
| XY origin / Teacher root Z / q / qd / root COM velocity 写入误差 | 全部 **0** |
| 原 Teacher stiffness / damping / armature / effort / velocity limits 对照 | 全部 **0** |
| 原资产合并固定 link 后 body mass 对照 | **0** |
| FK position / rotation 最大误差 | `7.63e-6 m` / `1.96e-6` |
| FK COM linear / angular velocity 最大误差 | `1.72e-5` / `3.82e-6` |
| root 峰值速度 / Z 位移 | `0.934 m/s` 以下 / `0.085 m` 以下，无异常抬升 |
| torso + L/R foot scanner 有效覆盖 | 全部 `1.0` |
| 真实 contact / 3-frame force history | 已产生，峰值约 `1208 N` |

回归：WM 组件 + 原 episode-horizon/strip-frame 合同共 **42 passed**，包含抽取前
Teacher 两种 Z snap 逐值对照和 frame-0/mid-clip XY+noise 测试。资产转换/启动机械
流程仍可借鉴外部工具，但 model-12 PD、URDF/capsules、fixed-link merge 和 spawn
数值以本项目配置为准；原 PPO reward/curriculum/随机化参数没有因本轮更改。

尚未完成：完整 `_finalize_reset_geometry` 的 cached orientation / reference anchor
offset、trajectory projection、sidecar/contact cache，以及可选 TCRS post-reset hook；
production 的采样/噪声/逐环境 reset 生命周期；28 项真实奖励与 collector 的联合验证。
legacy collector 的 backend guard 仍保留，`full_teacher_ready=false`，没有启动长训。

```bash
# 用原 Teacher provider 导出验证状态（其 Manager 需要本机 IPC 权限）。
OMP_NUM_THREADS=1 ~/miniconda3/envs/sonic/bin/python \
  scripts/perceptive_sonic/export_teacher_rsi_probe.py
# supermimic 是用户指定的 WM runtime 环境；初始化语义取自本项目。
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD/rsl_rl UNITREE_RL_TASK_SCOPE=perceptive_sonic \
  ~/miniconda3/envs/supermimic/bin/python scripts/perceptive_sonic/check_world_model_native_scene.py \
  --num-envs 8 --steps 16
```

## 2026-11-12：真实训练就绪检查

本轮实际执行 `scripts/perceptive_sonic/check_world_model_readiness.py --cuda`，
报告位于 `logs/runtime_checks/world_model_readiness.json`。**当前不能启动真实 WM
Teacher 训练**；已有的是算法组件与模拟生命周期验证，不是已接通的训练系统。

| 链路 | 当前证据/状态 | 还缺什么 |
|---|---|---|
| 硬件 / PyTorch | 宿主机 GPU 0 的 CUDA kernel 实测通过；未改动或停止任何现有 tmux session | 硬件不是本轮首个阻塞 |
| 当前 Teacher task | task 注册成功；`Paper_baseline1EnvCfg` import **失败** | 补装本地 `instinctlab==0.1.0` 后，进一步暴露其 grouped ray caster 对已移除 `isaaclab.sensors.ray_caster.ray_cast_utils` 的依赖；不是简单缺 pip 包 |
| Isaac 后端边界 | 当前任务/MDP/adapter 按旧 `wxyz` 编写；Isaac Lab 3 Newton 原生 state 为 `xyzw`，且原生 view/sensor/randomization API 已变化 | 需要 WM Teacher 专属 backend 配置和完整 state/reference/sensor/reward 适配；不能只改 WM root quaternion，更不能用源 SuperMimic 的平地环境代替当前任务 |
| 真实 collector / 解析 reward | 目前只有 fake manager/sensor/autoreset fixture 与离线 FK/oracle | 真实 terrain/contact/sidecar 的 reset 前采集；17 项解析 reward 对 env term 的逐项误差；11 项预测标签的权重、dt、顺序；参考时序与随机化实值验证 |
| Frozen SONIC + Residual Actor | 当前 WM 命名空间没有完成 Actor 绑定 | 从预测状态函数式重建 SONIC proprio history/reference/tokenizer；冻结基座参数但保留输入梯度。旧 PPO Teacher forward 对 base decode 使用 no_grad，`residual_to_joint_actions` 本身也在 no_grad 中，不能直接搬进 imagined BPTT |
| Imagined reference / replay identity | replay 保存了真实 window context，但没有可复现的 motion 库 identity/generation 与 imagined-time provider | 根据稳定 motion key、start/time、原始 sidecar/缓存 orientation target 和预测状态生成每个 imagined step 的参考；motion reload 后不能用已重新分配的 motion index |
| Critic / 六阶段 trainer | 尚未实现 WM 专用 critic 接线、TD(λ)、actor update 与完整 iteration orchestrator | AE → reencode → WM warmup/fit → imagined BPTT → critic；冻结/梯度边界、优化器、LR、日志和 checkpoint/RNG/replay 恢复 |
| 正式入口 | `scripts/rsl_rl/train.py` 没有 WM runner 分派，也没有对应 task/agent cfg | 独立 task + runner cfg、seed/motion/backend 设置和 resume；最后才跑真实一个 iteration 与 reload |

本轮只补装 `supermimic` 中的本地 InstinctLab editable 包（`--no-deps`），没有替换
Isaac Lab、PyTorch 或上游 RSL-RL，也没有修改共享 InstinctLab 源码。配置探测使用
`INSTINCTLAB_LIBRARY_ONLY=1`，仍在上述 ray-caster API 处失败。

防误读检查：`PaperBaselineSnapshotAdapter` 现在主动拒绝尚未验证的 Isaac3
`newton/physx` native data，明确报出 xyzw/wxyz 边界问题，避免“成功跑出 tensor
但奖励语义错误”。这不是后端适配已经完成的标志，适配和对照通过后再解除。

下一步优先解决 **Teacher 专属 Isaac3 task/sensor 边界**，先让少量 env 真正
reset/step 并通过 collector + hybrid reward parity；随后再接 Actor/Critic/trainer。
目前不启动长训、不将源仓库的训练成功作为本任务训练成功，也不改 PPO 环境来
绕过这些缺口。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/rsl_rl \
  /home/S9064229/miniconda3/envs/supermimic/bin/python \
  scripts/perceptive_sonic/check_world_model_readiness.py --cuda
```

## 2026-11-12：当前奖励架构为解析 + 预测混合

用户进一步指定：简单 tracking 等项采用可微解析计算；需要地形/接触交互的项
保留网络预测。环境仍使用 **`Paper_baseline1EnvCfg` 原 28 项 reward、权重与 dt**，
没有修改 env reward 的定义。下面早先阶段中的“total scalar reward head”已被
本节的逐项交互预测替代。

| 分支 | 项数 | 内容 |
|---|---|---|
| 可微解析 | **17** | 12 项 anchor/upper/lower tracking；`action_rate_l2`、`residual_rate_low_ref_vel_xy`、`joint_limit`、`anti_shake_ang_vel`、`foot_ref_stance_gate` |
| WM 逐项预测 | **11** | `foot_stance_support`、`undesired_contacts`、`feet_acc`、`foot_stumble`、`unsupported_touchdown`、`illegal_out_of_window`、`contact_duration_shortfall`、`extra_contact_rising_edge`、`foot_slip`、`is_terminated`、`foot_swept_clearance_gaussian` |

`feet_acc` 仍预测：env 读取物理子步的 `joint_acc`，控制周期的 `(qd_next-qd)/dt`
不是同一个量。`is_terminated` 仍预测：它包含接触/姿态/路径停滞等组合终止结果；
termination probability head 单独供 survival/bootstrapping 使用，不重复叠加终止罚。
lower tracking 中 terrain level 对 deadzone 的影响可以解析计算，不必因含 terrain
metadata 就将整个 tracking 项交给 reward head。

想象阶段：

```text
prediction = WM(state, geometry, action, context, memory=memory, control=residual)
mixed = HybridReward(prediction, context, memory, action, residual)
reward = mixed.total
next_memory = mixed.next_memory
reward = sum(17 项解析 weighted×dt) + sum(11 项预测 weighted×dt)
```

`prediction.learned_reward_components` 只含 11 项交互奖励，`learned_reward` 只代表
它们的和；没有容易被误认为 total 的 `prediction.reward` 属性。解析分支使用
**WM 预测的下一物理状态**，通过当前 G1 URDF 的可微 FK 得到 body p/R/v/w，
与当前 transition 的奖励时刻 reference 比较，保留 reward → FK → WM → Actor
的图。`HybridReward` 不读取 env，也不依赖网络预测的 `robot_bodies` memory
来代替 FK。真实仿真依旧调用原 reward manager，作为数据来源和数值 oracle。

关键语义：

- `PaperBaselineSnapshotAdapter.build_hybrid_reward(urdf_path)` 从实际 reward cfg
  解析权重、std、deadzone、body/joint selection 与 `step_dt`；不会在模型里写另一套
  任务权重，也不使用 SuperMimic 的 LAFAN1 reward 数值或 MJCF。
- body position tracking 保留 robot-root 全 XYZ 重锚，heading 使用原
  `get_heading_q(q_robot × inverse(q_ref))` 的 quaternion 投影。mean body distance、
  mean body angle 和 mean squared body velocity error 的聚合方式分别保持原语义。
- body orientation tracking 实际读取 command 的 **`body_quat_relative_w` 缓存**，
  不是每一步重新对齐 raw reference。新 context 字段
  `reference_body_orientation_target` 显式保存这份缓存，解析时使用它；没有顺手
  修改原命令的缓存更新时间。
- `body_lin_vel_w` 为 COM 速度，而物理状态使用 pelvis link-origin 速度。
  `DifferentiableKinematics` 支持 URDF fixed/revolute links，并通过新 context
  字段 `body_com` 使用实际随机化 COM offset，计算 `v_COM = v_link + ω × R·COM`。
- residual rate 使用当前 `control` 与 pre-step `previous_residual`；total action
  rate 则使用 `action` 与 pre-step `previous_action`，两者不能混淆。混合输出的
  `next_memory` 将这两个历史字段用当前已知 action/residual 精确推进，保留梯度；
  imagined runner 应用它，不能用网络猜测的历史值规避解析 rate penalty。
- sidecar gate 和低参考速度 gate 由外部 reference 决定，保留原条件；joint limit
  和 lower deadzone 使用原 ReLU。没有为追求全局光滑而改变奖励曲线。

监督与兼容性：

- replay 继续保存 28 项原始 weighted×dt reward，并保存**具名列顺序**。
  `WorldModelBatch` 必须携带 per-term labels 和 names；不给标签时报错，不能退回
  total reward supervision。
- WM reward head 变为 11 维，每项有独立 mean/std，loss 只选择 learned partition，
  返回每项 `reward_mse/<name>`；解析项和 total 不参与 reward head 归一化/拟合。
- 预测项已经含 env 权重与 dt，混合时直接求和；解析项乘权重与 dt 各一次，避免
  双计数。real total 仍保留作诊断。
- schema 为 `paper_baseline1_wm_hybrid_v2`；旧 scalar-head / v1 replay 不兼容，
  本分支尚无正式训练 checkpoint，不做含糊的旧权重迁移。WM/FK/hybrid state_dict
  显式绑定 reward 顺序、布局、资产 SHA256、body/joint 顺序和 reward 配置。

验证：`supermimic` 环境 **32 passed**，包括逐项解析数值与当前 task 原函数 AST
oracle 的对照、COM velocity 有限差分、解析 tracking 经冻结 WM 的 action 梯度、
交互标签隔离、混合权重/dt、配置解析、checkpoint 安全加载和奖励列顺序拒绝检查。
另外直接读取当前 G1 的 `main_nodex.urdf`，29 个 moving joints、40 links：与
移除 visual/collision 的同 URDF MuJoCo FK 对照，最大绝对误差
`p=1.43e-8, R=8.40e-8, v_COM=1.25e-8, ω=1.56e-8` 以下。
这次对照验证运动学，不代表真实 Isaac 交互 reward 或完整 Teacher 训练已验收。

## 2026-11-12：重新开始，privileged height-map Teacher 分支

本次用户指令重新启动移植，**以下历史的 depth / 解析奖励路线不适用于新分支**。
新方案使用 `supermimic` Conda 环境；原 `sonic` 环境不变。训练环境的奖励函数、
权重和终止规则不因算法移植改变；当前奖励计算使用文首定义的解析/预测混合分支。

来源审阅：`~/humanoid_oppo/supermimic_vibed`，commit
`a1508d42c9d1699a52e8233ab16d08c488441ab9`。其 `supermimic/train.py` 的主循环是
真实采集 → replay 多步 WM 拟合 → 冻结 WM/critic 参数的 BPTT → TD(λ) critic。
源 WM 使用 frame-local 增量与 SO(3) 姿态积分，源 reward/termination 是解析计算。
后续迁移保留其物理状态表达、窗口连续性和 BPTT 机制，并按用户方案增加
geometry / reward / termination heads，不能把源环境及奖励复制进当前任务。

第一步已实现（尚未接通仿真训练）：

- 独立算法命名空间 `rsl_rl.world_model_teacher`，不导入 PPO、Isaac 或 SONIC。
- `GeometryAutoencoder` 包含独立 encoder / decoder，默认空间 latent 为
  `16×4×4`；支持 `(B,H,W)` 和 `(B,T,H,W)`，高度图尺寸显式配置。
- 当前训练损失为 height MSE + `edge_weight` × 两个网格轴的相邻高度差 MSE；保留原分项结构，仅替换L1算子。
  使用原始高度单位，边缘项按格点差计算，未除 scanner resolution。
- `reencode_transitions` 必须在 AE optimizer step **之后**调用，同时重新编码
  current / next height，输出无梯度目标。WM/actor 不得反向更新 encoder。
- 组件测试验证 AE 参数更新、更新后 latent 刷新、下游梯度隔离及台阶边缘损失。
  这不是训练效果验收。

环境初查：`supermimic` 为 Python 3.12.13 / torch 2.11.0+cu130，已含 Isaac Lab
及上游 `rsl-rl-lib==5.5.1`。**不得直接用本仓库 2.3.1 fork 覆盖该发行版**；
组件验证用 `PYTHONPATH=$PWD/rsl_rl` 选择本地算法。旧入口使用 `AppLauncher`，
上游采用 `add_launcher_args/launch_simulation`（保留 deprecated `AppLauncher` adapter）；
后续仍须检查启动参数和任务 API 的兼容性，
不能把“模块存在”当作当前任务已能运行。

本轮已安装 `pytest==9.2.0`、`argcomplete==3.7.2`、`toml==0.10.2`，并通过
`pip install --no-deps --no-build-isolation -e source/unitree_rl_lab` 安装任务包。
未替换 torch、Isaac Lab 或上游 RSL-RL。实际仿真依赖兼容性留待 collector 阶段验收。
第一步测试命令（3 passed）：

```bash
PYTHONPATH=$PWD/rsl_rl OMP_NUM_THREADS=1 \
  /home/S9064229/miniconda3/envs/supermimic/bin/python -m pytest -q \
  rsl_rl/tests/test_world_model_teacher_geometry.py
```

第二步已实现（物理 WM + 联合预测 + 多步拟合接口，仍未接仿真）：

- `state.py` 迁移源物理表示：`PhysicalState(p,R,v,w,q,qd)`；序列化为
  71 维 wxyz quaternion 状态，内部旋转用矩阵；预测 70 维局部增量
  `(dp,dtheta,dv,dw,dq,dqd)`。位置增量用 heading frame，速度增量用 body frame，
  姿态用 `R @ exp(dtheta)`，每控制步增量不再乘 dt。
- `JointWorldModel` 复用源 SiLU/LayerNorm MLP 和 RunningNorm，新增独立
  geometry/reward/termination heads。输出下一时刻完整空间 latent、环境原始
  weighted/dt-scaled reward 标量、物理失败 logit。它们不是解析 reward 的复刻。
- `WorldModelBatch` + `world_model_multistep_loss` 使用真实 action 递归预测，
  不用中间真实 state/latent 替换预测。损失包含归一化 state/geometry/reward MSE
  与 termination BCE，按有效 transition 数平均；另返回原始 `reward_mse`。
  state error floor 沿用源配置；geometry/reward 的 std floor 默认为 `1e-3`，
  可通过 `WorldModelLossConfig` 调整。这些只是初始默认值，尚未训练调参。
- `update_world_model_normalizers` 仅在显式调用时使用有效真实数据更新统计，
  forward 不更新。模型各 head 沿用源 WM 的零初始化；拟合前不能据此检查
  action sensitivity，BPTT 测试使用非零 head 权重模拟拟合后的模型。
- `SUPERMIMIC_LICENSE` 保留源 MIT 声明，并加入 package data。迁移代码来源为
  上述固定 commit 的 `networks.py`、`mdp.py` 中的物理状态函数和 `rotations.py`；
  未引入源环境、LAFAN1 数据、解析 reward 或解析 termination。

第二步 tensor 契约（runner/collector 负责组装，算法层不读取 env）：

| 字段 | 合同 |
|---|---|
| `PhysicalState` | pelvis **link origin** 的世界系位姿、线/角速度，关节 q/qd；单位 m/rad/s。不能混用 COM 线速度；runner 必须显式对齐关节顺序 |
| `geometry`, `next_geometry` | 同一最新 AE 编码器产生的空间 latent；训练接口会 detach 初始值和监督标签 |
| `action` | 实际送入环境的 29 维 base + scaled residual command，包含必要 clipping，保留环境 action 单位；不是单独 residual 或另算的 PD torque |
| `context` | 显式 `context_dim`；包含奖励所需运动参考/参考误差、历史动作或速度和域随机化信息。字段布局待 collector 接入时按当前任务逐项确定，不能省略后假设模型已完整 Markov |
| `reward` | 当前 transition 的真实环境 total reward，不改权重、不重复乘 dt |
| `terminated` | 物理失败标签；timeout / clip end 不置 1 |
| `episode_end` | 物理失败或 timeout / clip end；用于切断窗口 |
| `valid` | collector 标记的可用 transition；遇到第一个 invalid 或 episode_end 后不再展开 |
| `next_state`, `next_geometry` | 独立保存 auto-reset **前**终态；有效终止那一步仍参与监督，之后的 padding 在运算前被排除 |

当前物理特征移除 global XY/heading，但保留 world Z；context 必须提供当前
任务 reward 所需的参考相对关系。想象阶段须根据预测状态、运动参考和动作历史
逐步重新构造 context；不能复制固定的 replay context 当完整 imagined rollout。
当前 SONIC 基座还依赖 motion tokenizer，不能仅凭 proprio history 重建动作；
后续真实和想象 rollout 都须提供一致的参考动作条件，并保留输入梯度。

验证：在 `supermimic` CPU 上运行两组组件测试，**14 passed**；并直接导入源仓库做固定随机样本
数值对照，物理积分、local targets/errors、invariant features、RunningNorm 统计
均通过零容差对照。组件测试覆盖零角/近 π 旋转梯度、终止/超时与 NaN padding
屏蔽、归一化与模型 state_dict 恢复、递归预测、WM 参数更新，以及冻结 WM
后的三步 Actor 梯度链。这里的 Actor 是测试用线性网络，**不是已经接入的 SONIC
Teacher**；测试未使用真实 Isaac rollout，不能据此宣布完整训练或模型质量达标。

```bash
PYTHONPATH=$PWD/rsl_rl OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/S9064229/miniconda3/envs/supermimic/bin/python -m pytest -q \
  rsl_rl/tests/test_world_model_teacher_geometry.py \
  rsl_rl/tests/test_world_model_teacher_dynamics.py
```

### 第三步：PaperBaseline1 奖励依赖审计与 collector/replay

用户确认基线为 **`Paper_baseline1EnvCfg`**，包括 swept clearance，原样保留
28 个有效奖励 term。原先任意维度的 `context_dim` 只是接口占位，**不足以证明
reward 输入齐全**。本步将这些依赖改为 `RewardInputLayout` 的具名字段，并修复
仅使用 invariant physical features 时丢失 global XY/heading 的问题。

奖励依赖审计（对应 `reward_contract.py` 的逐 term 清单）：

| 奖励组 | 必需信息 | 本步输入 |
|---|---|---|
| anchor XY、relative Z、orientation、velocity tracking | 原始参考 anchor/body 位姿与速度，实际机器人 body 状态；relative Z 使用旋转后的 sole offset | `reference_anchor`、`reference_bodies`、`robot_bodies`；物理输入额外保留世界位置和 6D orientation |
| upper/lower body tracking | 当前原始参考 body p/q/v/w，实际 body p/q/v/w；位置重锚与姿态的 heading 对齐不能只给参考关节 q | 同上；lower pos/ori 另有 `terrain_metadata` 中的 level |
| stance support / unsupported touchdown | sidecar 期望接触与置信度、实际接触力、**2 cm 足底扫描**、contact/air timers、实际足底位置、terrain disable 路由 | `reference_contact`、`foot_scans`、`contact_forces`、`contact_timers`、`robot_bodies`、`terrain_metadata` |
| swept clearance | **当前奖励参考时刻起的四帧**足部路径（含当前帧）、ref/robot anchor、路径点上的真实 mesh 高度、实际 swing Fz、sole Z、地形禁用路由 | `future_reference` 保留完整 future body p/q/v/w；`future_path_terrain` 含四帧 XY/Z/valid；另有 anchor/body/contact/terrain 字段 |
| action-rate | 当前与上一时刻实际 env action | `action` + `previous_action` |
| residual-rate at low ref speed | 当前 **residual** 与上一次 residual、参考 anchor 平面速度 | 单独 29-D `control` + `previous_residual` + `reference_anchor`；不能仅从 total action 推断 residual |
| joint limits / ankle acceleration | 实际 soft limits、关节加速度、terrain level | `joint_limits`、`joint_acceleration`、`terrain_metadata`；q/qd 仍在物理状态中 |
| slip / stumble / undesired contact / anti-shake | body 速度、当前全身接触力、传感器三帧 force history | `robot_bodies`、`contact_forces`、`contact_force_history` |
| illegal contact / duration / rising edge | 期望接触、实际接触、上次期望状态、累计 actual/ref contact duration、去抖 on/off 计数、rising 计数、trace 状态、episode end | `reference_contact`、接触字段、完整九组 `sidecar_memory`；终止上下文见下行 |
| is_terminated | 相对参考倾角、机器人倾角；persistent no-progress 还读 **101 帧** robot/reference XY 环和 persistence counter；timeout 不算失败奖励 | `path_progress` 保存按时间排序的环与 valid/persistence 计数；`episode_clock` 保存 episode step、horizon、clip 剩余步数；另有当前 body/ref |
| 物理预测的条件 | 实际随机化材质、mass/inertia/COM、默认关节位置、PD/armature/friction/effort/velocity limits、action scale/offset | `physics`，从实际实例读取，不能使用随机化范围或 nominal 值替代 |

`future_reference` 必须至少四帧，字段必须存在、维度一致且有限；未知奖励名称或
与审计不同的 reward function 会报错。静态回归检查当前 cfg 的 28 个名称及
函数对应关系，以及 sidecar 的全部内部状态名；奖励变更需要重新审计。

WM 状态闭合调整：`context` 现在存 raw reference、terrain metadata/origin、physics
和 joint limits 等外部条件；新增可递归预测的 **`memory`/`next_memory` head**，
承载 body/contact/acceleration、原始 torso/foot scans、路径 terrain samples、动作与
sidecar/path 历史。它仍是同一个 Joint WM 内的 head，不是新增独立第七个网络。
`world_model_multistep_loss` 增加 memory 监督，之后的步使用**预测 memory**，
禁止把未来真实 contact/history 作为固定 context 喂回 imagined actor。

原始扫描（含 hit validity）直接进入 WM memory，不能仅凭 `16×4×4` AE latent
宣称所有 2 cm 边缘信息都保留下来。geometry AE/latent 仍用于感知表示与联合预测。
地形生成后固定；`terrain_metadata` 含 tile origin，物理输入含 world pose，场景
由真实 mesh SHA256 绑定到 schema，防止相同 level/type/origin 但不同网格的 replay
混在一起。当前网络可据固定场景中的位置条件学习地形函数，但**这不是跨场景的
几何泛化保证**，也不表示有限扫描覆盖了任意未来落点。

采集与 replay 实现：

- `world_model_bridge.py` 是显式安装在新 runner 专属 env 上的 adapter；包装
  `reward_manager.compute`，只调用原计算一次，在 reward 之后、auto-reset 之前
  clone state/scan/history/term flags 和逐项 weighted×dt reward；可卸载恢复。
  它不改 reward cfg，不修改原 PPO/Student 路径。
- **奖励参考时序**：当前 Isaac env 先 termination/reward，再 command advance。
  collector 校验 action-time context 与 reward-time context 一致；不能拿返回的
  post-step/post-reset reference 配旧 reward。继续行的 next memory 使用 command
  advance 后的观察；终止行保留真实终态 memory，不混入 reset 后 episode。
- `WorldModelReplay` 迁移源 time×env tensor ring/window 机制，保存 raw height，
  不缓存 latent；采样后用更新后的 AE 同时重编码两端。保存每项奖励，且验证
  其和等于 total env reward，防止 dt/权重被重复处理。
- 物理失败与 timeout 分开保存；终止那一步参与监督。episode identity/step gap、
  invalid 或 reward 后 interval push 会切断后续递归预测，不能静默跨 reset/push。
- 容量和字节预算必须显式指定，分配前计算并拒绝超预算；完整 privileged memory
  比源仓库 replay 大得多，不直接照抄 8192 env × 1000 steps。
- schema 绑定字段布局、reward function/weight/params、body/joint 顺序、场景 mesh。
  actor 专用 SONIC proprio history/tokenizer 的重建、运动库重载时的稳定 motion identity
  和 checkpoint/replay 恢复仍留给下一步完整 runner 接入，当前不启动训练。

验证：`supermimic` 环境下 **26 passed**。新增检查包括缺 ref/原始地形/history
时拒绝输入；相同 latent 下更换 ref/足底扫描/history/world XY/current residual
会改变 WM 输入；raw ring wrap、episode/gap/push 截断、AE 更新后重编码、memory
head 梯度；以及使用真实 capture hook 的模拟 autoreset/command-advance 生命周期。
snapshot adapter 的 tensor 来源由模拟 manager/sensor fixture 验证。
**还没有在真实 Isaac 环境验收这套 adapter**，也没有证明输入是 PhysX 完整隐状态的
充分统计量；不能把具名字段覆盖或这些组件测试等同于严格确定性/奖励精度证明。
特别是有限感知范围、接触求解器隐状态和 representation drift 仍需真实数据检查。

```bash
PYTHONPATH=$PWD/rsl_rl OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/S9064229/miniconda3/envs/supermimic/bin/python -m pytest -q rsl_rl/tests
```

后续分步验收：

1. 先用小规模真实 `Paper_baseline1EnvCfg` 运行 adapter，补齐 Isaac Lab 3 后端
   property/ProxyArray 的兼容性，核对随机化实值、ref 时刻、地形覆盖与各项 reward。
2. 接六阶段更新、SONIC proprio/tokenizer 与稳定 motion identity、imagined context
   schedule、BPTT / survival / TD(λ)、checkpoint 和独立 Teacher task / runner；
   复用当前任务 reward 配置，不改 PPO 分支。
3. 在 `supermimic` 做真实环境短程 smoke，核验采集、各 loss 和 actor 梯度后，
   再按多行 `python scripts/rsl_rl/train.py` + tmux 约定启动训练。

> 2026-11-05：世界模型研究已停止，新增完整实现、配置与研究记录封存于本地 `wm` 分支（提交 `c524b07`）。当前主线进入最终收尾，不继续扩展或自动重启训练。下文仅保留原有历史说明。

## 主线调整：以原始 SuperMimic 安装和训练框架为基线

用户纠正实现方向：先按 `~/ws_build_0001/supermimic_vibed` 原指引安装并验证
Isaac Lab 3.0，再复用其世界模型、replay、BPTT和训练框架，只补本项目必需接口。
下文 `sonic_wm` / lab01 内容是先前原型记录，暂停扩展，不作为后续主线。
已实现文件和环境暂保留，未删除，也不将组件测试视为完整训练验收。

已完成：在 `~/ws_build_0001/supermimic_vibed/IsaacLab` 独立克隆并检出
`46d6cc3d7b115906fad12efd372fbf69f4e3d3ed`，`VERSION=3.0.0`，未改动源码。
原 `~/ws_build_0001/IsaacLab` 的2.3.2 checkout保持不动。
用户最终指定不使用Docker，按官方 **Isaac Lab Python package** 路径安装。
已核对固定源码的 `docs/source/isaaclab/installation.rst`：指定Git revision可以
经 `tools/wheel_builder` 构建包含全部Isaac Lab模块和运行资源的aggregate Python包。

用户进一步明确：以现有 **sonic Conda环境** 为依赖基线，仅替换SuperMimic
训练框架必需的组件；训练使用本仓库的动作库和任务，不要求复现LAFAN1。
新的目标环境为 `/opt/ci/ws0001/miniconda3/envs/sonic_supermimic`。
原sonic为Python3.11.15，Isaac Lab3要求3.12，因此新环境使用Python3.12，
重新安装兼容wheel，不能将cp311二进制目录直接复制到cp312。

`prepare_sonic_supermimic_env.py` 用原sonic Python读取包版本及来源，输出到
`artifacts/sonic_supermimic/`；保留原Git commit依赖，使用版本偏好和
`lowest-direct`解析尽量保持其余版本。显式排除旧Isaac Lab/Isaac Sim、
重叠USD provider、CUDA12运行库；editable工程保持原源码，后续按任务接口接入。
用户工具目录 `/opt/ci/ws0001/.local/share/supermimic-tools/bin/uv` 固定uv0.12.9。
安装目标为原commit的aggregate Python包 `tools/wheel_builder[importers,ovrtx]`，
采用上游 `uv-overrides.txt`，不再强制套用原仓库整套第三方版本或无关RL extras。
新安装日志：`/tmp/sonic_supermimic_install.log`；安装/运行验收尚未完成。

此前独立 `.venvs/supermimic_isaaclab3` 安装器已中断，保留下载缓存。
此前已下载的LAFAN1和G1资产只作为原型文件保留，不作为后续训练数据要求。
任务参考环境仍为10-23指定run，动作库仍为本仓库v9/train；以后写代码优先复用
SuperMimic原世界模型/replay/BPTT/critic，只新增Tok10深度策略及地形/深度接口。

## 早期 lab01 原型（暂停作为主线）

独立 Conda 环境：`sonic_wm`，路径 `/opt/ci/ws0001/miniconda3/envs/sonic_wm`。
从现有 `ws_env_0001` 克隆，未修改源环境。Python 3.11、PyTorch 2.14.0+cu130、
lab01 1.2.0、MuJoCo / MuJoCo-Warp 3.5.0、Warp 1.12.1；额外安装 pytest。
完整依赖快照在 `artifacts/sonic_wm/{conda-environment.yaml,pip-freeze.txt}`。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic_wm
cd ~/ws_build_0001/oppo_grail
python -m pytest -q tests/test_terrain_depth_world_model.py
CUDA_VISIBLE_DEVICES=0 python scripts/perceptive_sonic/check_world_model_runtime.py \
  --policy-config logs/config_snapshots/depth_world_model_no_tcrs_20261025/depth_policy.yaml \
  --sonic-weights artifacts/sonic_wm/frozen_sonic.pt \
  --output logs/runtime_checks/sonic_wm.json
```

GPU 需按运行时空闲情况调整。验收脚本会自动退出，不启动长训。
Conda 环境变量 `PYTHONPATH` 指向本仓库 `rsl_rl/`，以加载自定义网络；
lab01 的发行版依赖元数据仍保留 `rsl-rl-lib==5.0.1`，不要在此环境用 pip
安装本仓库 2.3.1 fork 来替换发行版。执行 `conda activate` 后导入实际来自本仓库。
MuJoCo 深度测试目前复用本机 `/opt/ci/ws0001/humanoid/perceptive_ws_env_0001` 的
G1 资产和深度相机实现；验收脚本通过 `--lab01-root` 可显式指定来源。

Tok10 策略采用实际运行的堆叠 CNN：10×18×32、16×64 tokens、
ProprioQ (`cross_attn_query=proprio_only`)、Actor-L `[2048,1024,1024]`、
`trunk_input=h_ctx_a_proprio`。不启用 temporal attention、Flow、RSSM 或策略预测头。
冻结 SONIC 权重来自现役 Tok10 `model_29999.pt` 的
`student_module.sonic.sonic.*`，提取后仅保存 44 个张量。
加载采用 `weights_only=True` / `strict=True`；来源和 SHA256 在
`artifacts/sonic_wm/frozen_sonic_provenance.json`，新环境无需 TRL/Transformers。

新线路不接 TCRS。参考 Teacher 环境以原始 `source_env.yaml` 和 SHA256 保留，
其历史 TCRS 字段仅为来源记录，不是新线路的配置要求。
基线配置清单位于 `logs/config_snapshots/depth_world_model_no_tcrs_20261025/`。

验收范围：两个 G1 环境在 CUDA 上进行物理步进、36×64 原始深度渲染、
Tok10 CNN 反传、世界模型优化以及真实 Tok10 策略经过两步世界模型展开的 BPTT。
结果写入 `logs/runtime_checks/sonic_wm.json`。
梯度验收使用短时合成 rollout 条件和相机历史更新，不作为正式训练的相机时序实现。

当前运行依赖及架构组件已就绪，**完整训练任务仍未接通**。
验收用的是现有 G1 深度 play fixture，尚未迁移参考 Teacher run 的全部地形、
reward、终止、域随机化和课程配置。正式训练还需要状态/运动/地形适配、
replay collector、相机时序展开、critic 更新及 checkpoint/训练入口。
不能用该验收报告代替环境配置等价性或训练效果结论。

## 2026-10-25 后续实现与已确认决定

用户确认：想象 rollout 使用参考环境解析奖励，世界模型预测接触等所需物理量；
相机固定物理子步驱动30Hz。模型中的学习型 reward/termination head 已移除，
`imagine_return` 必须显式接收解析 `evaluate` 回调，不提供学习型奖励回退。
`auxiliary_shapes` 支持按身体排列的接触力等监督输出，损失屏蔽 reset 后的
NaN 输入/标签。验收脚本的解析回调仅用于梯度测试，不是参考任务的奖励实现。

新增 `TransitionReplay`：固定容量 tensor ring、容量字节预算、episode/step 连续性、
终止/截断后的窗口掩码、schema 校验和 replay 保存/恢复。
新增 critic lambda-return / minibatch fitting：物理失败不 bootstrap；超时使用
真实 reset 前的终态价值且切断跨集 lambda 链；无效样本不进入梯度。
新增 `PhysicsDepthHistory`：整数相位200Hz→30Hz、Tok10/skip3、每环境0/1帧延迟、
reset 行单独填充、可微函数式 ring。两秒400个物理步恰好采集60帧，
帧间隔30/35ms；delay0的Tok10首尾差0.9秒。

用户进一步确认：真实仿真侧保留硬门控，想象 rollout 侧采用平滑门控。
`ReferenceRewards` 覆盖快照中的26个有效奖励名称，统一使用快照参数、权重和dt；
缺失特征/未知奖励报错。接触阈值初始平滑宽度2N、支撑几何宽度5mm，
作为显式 `GateWidths` 配置；尚未经训练调参。原始奖励参数固定在
`configs/perceptive_sonic_world_model/reference_rewards_20261023.json`，含来源SHA256。
当前数值oracle覆盖非法接触、合法支撑、软着陆、跟踪高斯及dt权重；
其余奖励项仍须在真实环境适配后做逐项对照，不能将名称覆盖当成全量数值验收。

新增 `DifferentiableKinematics`：从已编译 MuJoCo 拓扑提取hinge/固定link和关节枢轴，
生成可微身体位置、姿态、线速度、角速度；已在离原点的关节枢轴测试中与MuJoCo核对。
新增 `WorldModelTrainer`：采样、模型warmup/多步拟合、解析奖励BPTT、soft-survival
lambda-return critic更新，保存三个网络/优化器、采样比例余数、RNG和可选replay。
`adapter` 协议仍需真实G1训练环境实现；测试中的toy adapter只用于生命周期回归。

CPU回归目前19项通过。新版GPU组件验收报告：
`logs/runtime_checks/sonic_wm_analytic_components.json`；使用合成解析回调检查梯度，
不代替26项参考奖励或完整环境验收。
真实环境全量迁移、collector与训练CLI仍未完成。
用户已批准材质近似迁移：滑动摩擦按动摩擦[.3,1.2]采样，64个startup
bucket按身体分配、同一身体的碰撞geom共用。restitution目标[0,.5]通过
二阶阻尼比近似到solref，时间常数.01s（两倍physics dt）。静摩擦不独立表达。
robot-ground采用robot更高接触优先级，避免MuJoCo默认max friction将小于1的
样本被地面摩擦1覆盖；robot-robot仍采用MuJoCo混合规则，属于后端偏差。
材质上下文仅供世界模型，深度策略不可见。

材质验证：`scripts/perceptive_sonic/check_world_model_materials.py` 的CPU
滑动fixture测得切向/法向冲量比等于mu；restitution目标0/.1/.25/.5
对应实测0/.01349/.09233/.37452，保留误差，不宣称等价。该fixture为球落地，
不推断所有G1接触都具有相同回弹系数。报告：`logs/runtime_checks/sonic_wm_materials.json`。
`check_world_model_scene.py` 在GPU0的4个G1深度场景验证材质event、每世界展开的
Warp字段、碰撞优先级和10步物理/相机推进；报告
`logs/runtime_checks/sonic_wm_g1_materials.json`。尚不是完整训练环境。

新增 `TrackingRewardFeatures`：共享身体选择、robot-root重锚、真实旋转sole offset、
跟踪误差和物理量到26项奖励的组装。测试覆盖整套特征与整体机器人平移不改变
相对身体跟踪项；anti-shake按原SONIC交集规则只选择实际跟踪身体。

地形核对：参考run为8类、12×35格（不是旧lab01 play的33列）。
`world_model/terrain.py` 读取原NumPy高度生成函数和散落箱体函数，保留快照
参数/比例；8类均已在CPU生成并编译为MuJoCo模型，散落箱体逐个凸体导入。
当前heightfield候选不含Isaac slope_threshold的陡边顶点位移，不能宣称几何等价。
楼梯/离散障碍是重建box竖边还是接受heightfield斜边，待用户选择；完整训练入口
仍未接通，不在该选择之前启动长训。
当前CPU回归23项通过。
