# Perceptive SONIC Teacher 训练日志

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../training.md)。

## 2026-12-18 TriView-RSSM 冻结 SONIC 历史反馈消融

[诊断和独立验证](triview_rssm/gradient/README.md) · [运行命令](triview_rssm/gradient/commands.md)

冻结第 1599 轮，在同一 1499 场景中测得两批极端首动作梯度 4879.21 → 1.57、108.96 → 3.50，主要放大路径为 SONIC 对本体历史的反馈。修正离线动作缩放的舍入顺序。固定 1297 条轨迹，直接重跑世界模型正负扰动的 8 步奖励变化方向与 Newton 一致率仅 51.0%。

GPU 8、9 从 split12 第 1499 轮分叉，统一接触原版对照只改变 `--detach-sonic`。triview_detach_sonic_1515_1218 双卡 16 轮完成，全局 WM batch 2048，每卡 1024 环境和 motion，500 轮换批。rank 0 常规轮中位耗时 1.858 → 1.809 秒，无数值重置。独立 303、404 两批 Newton G448 从 12.1071 降至 11.9976，滑脚和支撑变差。开关保留为消融，默认关闭。日志在 logs/tmux，重放在 logs/runtime_checks/triview_gradient_1218。未启动正式长训。

## 2026-12-18 TriView-RSSM 足端和小腿统一求解与 Newton 策略验证

[完整结果](triview_rssm/unified/README.md) · [真实接触与误报逐帧对照](triview_rssm/unified/review.html) · [启动与评测指令](triview_rssm/unified/commands.md)

从 split12 第 1499 轮按 P0 分叉，GPU 8、9 各 1024 环境和 motion，WM global batch 2048，500 轮换批。首次图捕获因累乘反传失败，固定四步展开后在 triview_unified_graph_1515_1218 独立复跑 16 轮，退出码 0。rank 0 常规轮次中位 1.858 秒。旧版对照为 triview_support_adjoint_1515_1218。固定动作的独立重置组错误穿透 170 → 110，虚假小腿支撑 107 → 57，真实小腿承重命中 102 → 101。运动中真实承重召回下降。两批同起点 Newton G448 为 12.1586 → 12.1071，终止率 31.64% → 33.94%。保留可选分支，未启动正式长训。日志在 logs/tmux，物理回放和梯度对照在 logs/runtime_checks/triview_unified_1218。

## 2026-12-18 TriView-RSSM 地形与 Newton 同动作重放、小腿支撑及接触反传

[完整结论](triview_rssm/physics/README.md) · [逐步曲线](triview_rssm/physics/review.html) · [可复现命令](triview_rssm/physics/commands.md)

GPU 8、9 从 split12 第 1499 轮独立分叉两次，每次只验证 1500–1515。WM 全局 batch 2048，每卡 1024 环境、1024 条动作、500 轮换批。保留 P0。triview_support_check_1515_1218 直接反传产生极大梯度，不作续训起点。triview_support_adjoint_1515_1218 复用接触反传，Actor 梯度峰值降至 3.87。两次均正常退出。相关路径在 logs/rsl_rl/triview_rssm/teacher_f 和 logs/tmux，物理重放在 logs/runtime_checks/triview_physics_1218。

金字塔楼梯正常下楼的 300 个运动窗口保留约 19 cm 的真实下降。冻结 state 第 1599 轮模型，32 步重置骨盆高度 MAE 从 16.64 降至 3.03 cm，运动中从 4.24 降至 1.54 cm。重放旧版 425 条和新版 460 条报警，Newton 未复现对应速度和两项状态惩罚越限。小腿支撑仍有误报，保持可选。没有开启长训。

## 2026-12-18 TriView-RSSM 实采价值、接触门控、状态偏离及侧碰独立消融

[独立消融结果](triview_rssm/ablation/README.md) · [支撑与漂移曲线](triview_rssm/ablation/review.html) · [启动命令](triview_rssm/ablation/commands.md) · [前序联训结果](triview_rssm/refine/README.md)

北京时间 12:23，wm-based / 4ae1486 加工作区修改。任务 Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel，p-sonic-wm，.local/motion_library_v9/train，每卡 1024 环境与 1024 动作，全局批量 2048，500 轮换批。均从 triview_split12_gpu89_1600_r500_20261218 各 rank 的 model_1499.pt 恢复网络、优化器、回放、课程和随机状态，物理重置，P0 保持开启。每组续跑 100 轮。

|运行和 tmux 名|GPU|进程|相对上一行增加的项|
|---|---|---|---|
|triview_ab_real_1599_1218|6、7|3148841、3148842|相对 P0 增加实采 32 步，系数 0.5|
|triview_ab_contact_1599_1218|1、4|3148867、3148868|接触门控|
|triview_ab_state_1599_1218|8、9|3148857、3148858|标准化状态 RMS 阈值 1.5|

前三组均核对 tmux、GPU 和第 1500 轮。每组两个 rank 均捕获 Actor 图、完成更新，分别接受 1012 和 1014 个实采价值样本。三组于 12:29 完成，各 100 轮均退出码 0。

北京时间 12:29 另启 triview_ab_strong_1599_1218，GPU 8、9，进程 3159065、3159066。起点和训练配置同 contact，唯一改动为碰撞前导数系数 0 → 0.4。前序联训组为对应的 0.04 权重。核对 tmux 和首轮两卡更新，侧碰风险大于 0.01 的步数为 116 和 126。

12:41 四组续跑与冻结复测全部完成，退出码 0。对照采用此前 guard、weak 同场景结果。实采监督使固定真实状态 MAE 从 2.534 降至 2.244，固定想象 H32 误差从 15.71 升至 17.87。state 的无噪声 G448 为 12.290，P0 为 12.235，差值区间含零。strong 相对 contact 的无噪声侧碰从每千步 6.440 降至 5.833，P0 为 5.759。未开始正式长训。

## 2026-12-18 TriView-RSSM 1499 分叉续跑与真实接续价值验收

[完整对照](triview_rssm/refine/README.md) · [交互曲线](triview_rssm/refine/review.html) · [训练及冻结复测命令](triview_rssm/refine/commands.md) · [方法](triview_rssm/refine/method.md)

北京时间 12:06 启动。分支 wm-based，4ae1486 加工作区改动，环境 p-sonic-wm。两组均从原 1499 恢复至 1599，各 100 轮。每卡 1024 环境、1024 动作、全局批量 2048，32 步想象，500 轮换批。GPU 6、7 的 P0 对照（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_guard_gpu67_1599_1218/`） 和 GPU 8、9 的 实采价值、接触门控及碰撞前导数联训（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_refine_gpu89_1599_1218/`） 均以 0 退出，零数值重置。GPU 1 另做两项冻结干预。

固定真实接续状态的估值误差降低。无噪声 448 步折扣回报 12.205 对 12.235，带噪声单步奖励 0.130993 对 0.132388，侧碰频率未下降。保留 1499，暂不按联训配置长训。事后增加的状态偏离门控只做了离线排序复查，未用于这两次训练。192 项回归测试通过。

## 2026-12-18 TriView-RSSM 第 1499 轮异常截断、Newton 梯度与 Critic 校准

[完整报告](triview_rssm/guard_fd/README.md) · [交互曲线](triview_rssm/guard_fd/review.html) · 双卡短测（归档路径 `../logs/runtime_checks/triview_guard_1218/tvguard_gpu89_smoke12_1218/`） · 冻结 Newton 评测（归档路径 `../logs/runtime_checks/triview_fd_1218/`）

GPU 6–9。保留 1499 原权重和优化器。新 TriView 训练默认启用异常分支截断及两倍 Huber（δ=2），严格恢复沿用原配置。冻结 524,288 条想象轨迹，额外剔除 0.0179% 有效步。两卡最坏批次的实际更新已在副本上验证。GPU 8、9 以原三路 Wrench 配置从头单独做 12 轮集成短测，Global batch 2,048，WM 预热和 FiLM 延迟各 2 轮，退出码 0，零数值重置。该检查不作为长训启动模板。

真实状态复位显示局部滑脚与支撑方向有用，侧碰硬奖励变化稀少。Critic 在重置后走满 32 步的想象状态上严重低估。真实回放监督的副本降低了接续误差，但 Adam 单次更新的真实收益仍不明确。未将副本写回，未改长训的想象长度或启动正式训练。

## 2026-12-18 TriView-RSSM 三路 Wrench 双卡验证，GPU 8、9，1,600 轮

已完成，退出码 0，末检查点 model_1599.pt。[训练稳定性与冻结复测](triview_rssm/split1600/README.md) · [曲线](triview_rssm/split1600/training.png) · [异常记录](triview_rssm/split1600/spikes.csv)。未复现首训坍塌。GPU 6–9 上用 1499 的场景快照对四份 rank 0 检查点和零残差控制器分别冻结复采 400 步，保留训练噪声。策略对照首选 1499，实采奖励接近基座但终止仍偏多。1599 的 32 步窗口侧碰 F1 最高。Critic MSE 的极端尖峰与想象防抖惩罚同时出现，建议先核验尾部状态和价值目标，暂缓延长训练。

启动核验通过。GPU 8 / rank 0 为 PID 1367108，GPU 9 / rank 1 为 PID 1367109。第 0 轮各完成 8 次 WM 更新，损失分别为 11.1525 和 10.5996，三路载荷损失均有记录，数值重置均为 0。两卡 WM CUDA Graph 均已启用，Actor 和 FiLM 尚未到启用轮次。两个 rank 已生成 TensorBoard 事件文件。

北京时间 01:02:54，分支 `wm-based`，基于 `4ae1486` 和当前工作区改动。tmux 和运行名均为 `triview_split12_gpu89_1600_r500_20261218`。本机未安装 sonic 环境，沿用 p-sonic-wm。冻结 G1 SONIC 基座，其他模块从头训练，未恢复第一次长训权重或优化器。

采用[长训前复查](triview_rssm/readiness/README.md)的候选配置。每卡 1,024 环境、1,024 条动作，WM 和 Actor 全局批量均为 2,048。三路 Wrench，幅值权重 12，残差限幅 0.2，实采起点正则 0.25。关闭实验性冲击响应。0–299 只训练 WM，第 300 轮加入 Actor，第 600 轮加入 FiLM。每 500 轮换批并保存，保留全部检查点。本次只启动候选组，1,600 轮后结束。

运行目录（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/`） · 控制台（归档路径 `../logs/tmux/triview_split12_gpu89_1600_r500_20261218.log`） · rank 0（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_0/iterations.jsonl`） · rank 1（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218/rank_1/iterations.jsonl`）

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_split12_gpu89_1600_r500_20261218"
test ! -e "logs/tmux/triview_split12_gpu89_1600_r500_20261218.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_split12_gpu89_1600_r500_20261218 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=1600 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_split12_gpu89_1600_r500_20261218 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=300 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --split-wrench --side-amplitude=12 \
  --residual-limit=.2 --real-residual-coef=.25 \
  2>&1 | tee logs/tmux/triview_split12_gpu89_1600_r500_20261218.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_split12_gpu89_1600_r500_20261218.log
exit "$status"
'
tmux list-panes -t triview_split12_gpu89_1600_r500_20261218 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## 2026-12-18 TriView 第二次长训前复查

[诊断与训练建议](triview_rssm/readiness/README.md) · [复现命令](triview_rssm/readiness/reproduce.md) · [8 步](triview_rssm/readiness/c600_h8.json) · [32 步](triview_rssm/readiness/c600_h32.json)

在 p-sonic-wm 用 CPU 做固定回放拟合和检查点干预。冲击版 600 次更新，批量 128 × 8。延续接触门值未改变 8 步控制判定。仅在评估中用真实足端位姿与速度重算接触，侧碰 F1 从 17.84% 提至 36.77%。对第 379 轮残差修复组的三批共同起点复查显示，完整目标的净增长依赖 Critic 接续项。增加 Actor 前缀回报、接续回报和前缀每步奖励标量，未改默认训练目标。178 项相关测试通过。暂缓 30,000 轮，建议先验证正式规模的跨换批稳定性。未启动仿真作业。

## 2026-12-17 TriView 冲击幅值和接触时序短测

[完整报告](triview_rssm/impact_timing/README.md) · [复现与命令](triview_rssm/impact_timing/reproduce.md) · 联调日志（归档路径 `../logs/tmux/tvcheck_impact6_1217.log`）

新增实验开关 `--impact-timing`，包含三路分解、压入量与接近速度调制、子步接触时序监督。GPU 6–9 离线筛选与复核，1,800 次更新下，单步正例幅值 MAE 从 492.5 降至 451.3 N，15 N 接触起点 F1 从 23.98% 提至 26.49%。8 步窗口侧碰 F1 基本持平，5 ms 侧碰起点和根位置误差回退。GPU 6 的 tmux 会话 tvcheck_impact6_1217（PID 1036283）完成 6 轮原生联调，保存 model_5.pt 并正常退出。保留原三路默认行为，未启动正式长训。

## 2026-12-17 TriView 三路 Wrench 短测

[完整结果及运行命令](triview_rssm/split_wrench/README.md) · 集成测试目录（归档路径 `../logs/runtime_checks/triview_split_1217/tvcheck_split6_1217/`） · 控制台（归档路径 `../logs/tmux/tvcheck_split6_1217.log`）

新开关 `--split-wrench`。GPU 8、9 对统一课程快照实采回放进行 600 次离线更新，种子 73、74 的单步侧碰召回均比双脚分支高约 4.6 个百分点。收益主要来自脚与对侧小腿，递推第 8 步 F1 下降。GPU 6 上的独立 tmux 会话 tvcheck_split6_1217（PID 1006172）完成 6 轮小规模联训，验证 WM、策略、FiLM 和 CUDA Graph，保存 model_5.pt 并正常退出。未启动正式长训。

## 2026-12-17 TriView 冻结策略 Newton 碰撞对象复采

[报告与逐组数据](triview_rssm/contact_sources/README.md) · [命令、字段与复现](triview_rssm/contact_sources/reproduce.md) · 原始回放（归档路径 `../logs/runtime_checks/triview_sources_1217/`）

原长训 Wrench 6+2 的 rank 0 检查点只读。使用 p-sonic-wm 环境和独立 tmux 会话，按 `tvcheck_source<轮次><组别>_1217` 命名，控制台记录在 `logs/tmux/<会话名>.log`。每次 1,024 环境、1,024 条动作、400 步，seed 42。组 b 从默认课程起步，组 c 统一读取 499 轮 rank 0 地形和物理参数，随后正常 RSI 与课程更新。首次无后缀的三次采集因重置前捕获钩子未安装而在首步退出，已修复并剔除。没有学习、续训或更新检查点。

| 冻结轮次 | GPU | 组 b PID | 组 c PID |
|---|---:|---:|---:|
| 499 | 8 | 975371 | 980891 |
| 1499 | 6 | 975195 | 980741 |
| 2499 | 9 | 975373 | 980851 |

## 2026-12-17 TriView 侧碰幅值与历史基座动作离线消融

沿用首轮 Wrench 6+2 固定回放，无仿真采集、策略更新或续训。已核验 Teacher F 平地与上肢腰部辅助项。使用 p-sonic-wm 在空闲 GPU 分别跑离线拟合，主对照 seed 73、512 × 8 步、1,200 次更新，训练用 499、2499 的 rank 0，验证用 rank 1，额外留出 1499。新增可选参数 `--foot-pair --local-side --side-amplitude 12`，需配合监督版 Wrench 6+2，尚未设为长训默认。1499 单步侧碰召回从 1.9% 提至 41.7%，正例幅值 MAE 从 394 N 降至 331 N。仍有误报、峰值低估和长时递推退化。[分布、消融、复现方式与限制](triview_rssm/side_fit/README.md)。

## 2026-12-17 TriView 首轮长训停止与残差控制短测

用户手动停止下方 Wrench 6+2 长训。两个 rank 均记录至 2685，最后保存于 2499。原训练目录和检查点保持原样，没有续训或另开长训。[曲线、梯度检查和短测报告](triview_rssm/collapse/README.md)。

短测均使用独立 tmux，名称和 run_name 均为 `tvcheck_<组别>_1217`。数据目录（归档路径 `../logs/runtime_checks/triview_collapse_1217/`） 下按运行名保存，控制台在 `logs/tmux/<运行名>.log`。已核验各会话、GPU 进程及第 0 轮，均完成 4 次 WM 更新。

| 组别 | GPU | PID | --residual-limit | --real-residual-coef | --wm_only_iters |
|---|---:|---:|---:|---:|---:|
| ref | 3 | 864948 | 0 | 0 | 100 |
| bound20 | 6 | 864974 | 0.2 | 0 | 100 |
| bound10 | 7 | 864990 | 0.1 | 0 | 100 |
| frozen | 5 | 865004 | 0 | 0 | 380 |
| cost25 | 3 | 872102 | 0 | 0.25 | 100 |
| both25 | 6 | 872109 | 0.2 | 0.25 | 100 |
| both60 | 7 | 872117 | 0.2 | 0.60 | 100 |

基于下方长训命令，从冻结 SONIC 基座全新初始化，不恢复优化器、网络或回放。均用 `p-sonic-wm`，`PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.local/motion_library_v9/train`，`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel`，全地形、seed 42、Wrench 6+2、5 帧动作块、双 CUDA Graph。去掉分布式参数，单卡覆盖 `--num_envs=256 --max-motions=256 --max_iterations=380 --motion_reload_interval=200 --film-delay=80 --wm_updates=4 --wm_batch=256 --pi_batch=256`，使用表中参数和对应输出路径。前四组运行时还未加入残差代价，复现时需显式设为 0。旧长训命令按历史保留，复现当时行为须补 `--residual-limit=0 --real-residual-coef=0`。

## 2026-12-17 TriView-RSSM Wrench 6+2 正式长训，GPU 8、9，30,000 轮

北京时间 19:28:00 启动，分支 `wm-based`，基于 `4ae1486` 和当前工作区改动。tmux 和运行名均为 `triview_wrench62_gpu89_30k_r500_20261217`。本机没有 `sonic` 环境，沿用双卡短测的 `p-sonic-wm`。从冻结 G1 SONIC 基座新训，WM、残差策略、FiLM、Critic、优化器和回放均未恢复旧检查点。

沿用 [Wrench 6+2 双卡短测](triview_rssm/wrench/README.md) 的直接六维载荷和两类网格法向力大小预测，子步监督系数 1，五帧动作块，双 CUDA Graph。每卡 1,024 个环境和 1,024 条动作，WM 与策略全局 batch 均为 2,048。编号 0 至 299 只训练 WM，300 起加入策略，500 起联合 FiLM。每 500 轮换动作并保存两卡检查点，保留全部。

运行目录（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217`） · 控制台日志（归档路径 `../logs/tmux/triview_wrench62_gpu89_30k_r500_20261217.log`） · rank 0 指标（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217/rank_0/iterations.jsonl`） · rank 1 指标（归档路径 `../logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217/rank_1/iterations.jsonl`）

启动验收通过。GPU 8 / rank 0 进程 810708，GPU 9 / rank 1 进程 810709。均完成 64 步预采和编号 0 的 8 次 WM 更新，WM CUDA Graph 捕获成功，数值重置均为 0。首轮 WM loss 分别为 11.0896 和 9.9939，子步 Wrench 损失分别为 0.3164 和 0.3035。

~~~bash
set -eo pipefail
test -d logs/tmux
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217"
test ! -e "logs/tmux/triview_wrench62_gpu89_30k_r500_20261217.log"
nvidia-smi -i 8,9 --query-gpu=index,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s triview_wrench62_gpu89_30k_r500_20261217 -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --triview-rssm \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=30000 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --output=logs/rsl_rl/triview_rssm/teacher_f --run_name=triview_wrench62_gpu89_30k_r500_20261217 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 --film-delay=200 \
  --wm_window=8 --wm_updates=8 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=2.0 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --no-compile --checkpoint_every=500 --checkpoint_keep=0 \
  --wm-graph --actor-graph --view-kl=.1 --side-envelope --amp=none --no-tf32 \
  --forecast-steps=5 --action-chunk --chunk-consistency=.05 --direct-wrench --surface-normals \
  2>&1 | tee logs/tmux/triview_wrench62_gpu89_30k_r500_20261217.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/triview_wrench62_gpu89_30k_r500_20261217.log
exit "$status"
'
tmux list-panes -t triview_wrench62_gpu89_30k_r500_20261217 -F '#S #{pane_pid} #{pane_current_command}'
~~~

## 2026-12-17 TriView 足端 Wrench 短测

[实验报告和原始数据](triview_rssm/wrench/README.md) · [复现命令](triview_rssm/wrench/reproduce.md)。仅限短测。p-sonic-wm，运动库 v9/train，GPU 3、6，Global batch 2048，完整地形，双图，五帧动作块，seed 42。输出在 `logs/runtime_checks/triview_wrench_1217/<运行名>/rank_{0,1}`，控制台在 `logs/tmux/<运行名>.log`，保留全部保存点。

| 运行名 | 内容 | 双 rank 结果 |
|---|---|---|
| tw_base96_1217 | 原方案加记录，进程加载期间预测接口变化 | 预采后首轮前失败，退出 1，排除 |
| tw_ref96_1217 | 原方案仅记录载荷 | 0 至 95，退出 0 |
| tw_direct96_1217 | 直接预测 Wrench 和三维法向合力 | 0 至 95，退出 0 |
| tw_surface96_1217 | 直接预测 Wrench 和两种表面的法向力大小 | 0 至 95，退出 0 |

## 2026-12-17 TriView-RSSM 双卡短测和长训准备

独立路线，未发起正式长训。[阶段数据及长训命令](triview_preflight.md)。本机使用与 v19 相同的 `p-sonic-wm` 环境，`PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.local/motion_library_v9/train`。GPU 3、6 各 1,024 环境及 1,024 motions。任务为 `Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel`，入口 `python -u scripts/rsl_rl/train.py --triview-rssm`，全地形、seed 42、FP32、无 compile、UTD 0.4、预采 64、8 次 WM 更新、窗口 8，WM 和 Actor 全局批量均为 2,048，H=32。下表同名 tmux 会话及运行目录位于 实验根目录（归档路径 `../logs/runtime_checks/triview_preflight_20261217`），各 rank 的 `launches.jsonl` 保存完整参数，控制台在 `logs/tmux/<run>.log`。未注明者均从冻结的 release SONIC 和随机新模块开始，Adam 无历史状态。下列前五次短测仅在最后一轮存盘，原命令指定保留最近一个，各次均无旧文件被清理。

| 运行名 | 关键变化 | 双 rank 验收 |
|---|---|---|
| tv_base36_1217 | 原两步恒定提议，eager，WM 1 + Actor 1 轮 | 0 到 8，退出 0 |
| tv_klgraph36_1217 | 直连 KL 0.5，首次捕获 WM | 预采后捕获失败，未完成第 0 轮 |
| tv_wmgraph36_1217 | 修复线性求解和图内操作后复测 | 捕获时仍有同步，未完成第 0 轮 |
| tv_pairgraph36_1217 | WM 与 Actor 分开捕获，侧面包络开启，WM 2 + Actor 3 轮 | 0 到 21，退出 0 |
| tv_chunk36_1217 | 同上，提议改为 5 帧，重规划一致性 0.05 | 0 到 39，退出 0，导出校验通过 |
| tv_plan36_1217 | 正式时序预演 550 轮，WM 300 + Actor 200，双图、五帧、直连 KL 0.1、侧碰 1.0、融合 Adam，500 轮保存与刷新，保留全部 | 17:50 已核对 tmux、进程 735817/735818、GPU 3/6 和第 0 轮，550 轮完成，数值重置 0，退出 0 |
| tv_eager5_07_1217 | GPU 0、7，WM 2 + Actor 3，16 轮五帧同算法对照，关闭两张图，其他沿用 tv_plan36_1217 | 已核验会话、进程 742203/742204 及第 0 轮，16 轮通过，退出 0 |
| tv_graph5_07_1217 | GPU 0、7，除启用两张图外与 tv_eager5_07_1217 同参数，分离捕获流梯度叶子 | 已核验会话、进程 746300/746301 及第 0 轮，16 轮通过，退出 0 |
| tv_resume36_1217 | GPU 3、6，以上述正式时序参数从 tv_plan36_1217 的双 rank model_549.pt 续跑，恢复优化器及回放，环境重置 | 已核验会话、进程 748309/748310 及第 550 轮，至 565，退出 0 |
| tv_side2_36_1217 | GPU 3、6，最终参数短测 36 轮，WM 2 + Actor 3，侧碰监督提高到 2.0，双图和五帧不变 | 已核验 tmux、进程 752904/752905 及第 0 轮，36 轮零数值重置，退出 0 |

## 2026-12-15 Teacher F WM v19 正式长训，GPU 8、9，30,000 轮

北京时间 17:42:04 启动，分支 `wm-based`，基于 `4ae1486` 和工作区 v19 改动。tmux `psonic-wm-v19-gpu89-30k`，rank 0 使用 GPU 8，rank 1 使用 GPU 9。本机没有名为 `sonic` 的 Conda 环境，沿用 v18 和 v19 短测的 `p-sonic-wm`。从冻结的 G1 SONIC 基座开始，新建 WM、残差 Actor、优化器和回放缓存，未恢复旧检查点。

与 v18 长训相比，本次启用按新接触事件计分的落脚惩罚，增加承重足水平速度、接触相位和侧碰监督，系数依次为 0.5、0.25 和 0.5。实采奖励权重保持不变。全地形，每卡 1,024 个环境和 1,024 条动作，WM 和策略的全局 batch 均为 2,048。前 300 轮仅拟合 WM，编号 300 起联合更新策略。每 500 轮换动作并保存双卡检查点，保留全部。

启动验收通过。两卡各完成 64 步预采集和编号 0 的 8 次 WM 更新，CUDA Graph 已启用，数值重置均为 0。两卡首轮 WM loss 分别为 9.9283 和 9.8340，三项新增损失均有非零有限值。启动时用实测输入核对，落脚支撑不足、滑脚和绊脚三项误差均为 0，持续支撑项最大绝对误差为 0.00916。该检查只验证启动样本，策略表现待独立测评。

运行目录（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215`） · 控制台日志（归档路径 `../logs/tmux/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215.log`） · 中期健康检查（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215/health_15000.md`） · v19 接触奖励回放对照（归档路径 `../logs/runtime_checks/wm_v19_contact_20261215/report.md`）

~~~bash
set -eo pipefail
test -f .cache/world_model_training/sonic_release_g1.pt
test -d .local/motion_library_v9/train
test ! -e "logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215"
test ! -e "logs/tmux/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215.log"
test -z "$(nvidia-smi -i 8,9 --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s psonic-wm-v19-gpu89-30k -c "$PWD" bash -lc '
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm || exit 1
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=30000 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_wm_v19_gpu89_tgi30000_r500_20261215 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 \
  --wm_window=8 --wm_updates=8 --wm_hidden 1024 1024 1024 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --event-touchdown --foot_velocity_coef=.5 --contact_phase_coef=.25 --stumble_coef=.5 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --amp=bf16 --tf32 --no-compile --wm-graph --checkpoint_every=500 --checkpoint_keep=0 \
  2>&1 | tee logs/tmux/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215.log
status=$?
echo "training_exit_status=$status" | tee -a logs/tmux/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215.log
exit "$status"
'
~~~

独立 tmux `wm-v19-health-15000` 通过 CPU 检查进度。双卡完成第 15,000 轮后，检查编号 14999 的权重，比较最近两个相邻的 500 轮窗口，写入中文报告与 TensorBoard。

~~~bash
set -o pipefail
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 ~/anaconda3/envs/p-sonic-wm/bin/python -u scripts/perceptive_sonic/watch_world_model_health.py \
  logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215 \
  --target 15000 --window 500 --session psonic-wm-v19-gpu89-30k \
  2>&1 | tee logs/tmux/teacher_f_wm_v19_gpu89_tgi30000_r500_20261215_health.log
~~~

### 2026-12-15 v19 启动前短测

GPU 8 单卡 `wm19_check_g8_20261215` 与长训使用相同任务、动作库、冻结基座和 v19 系数，未加载旧检查点或优化器。短测使用 256 个环境、128 条动作、96 步缓存，预热 64 步，WM 和策略 batch 均为 256，`wm_only_iters=1`、`wm_updates=2`、`max_iterations=3`。完成 6 次 WM 更新、2 次 Actor 更新，数值重置为 0，正常退出。逐轮记录（归档路径 `../logs/runtime_checks/wm_v19_contact_20261215/wm19_check_g8_20261215/iterations.jsonl`） · 控制台日志（归档路径 `../logs/tmux/wm19_check_g8_20261215.log`）

## 2026-12-13 Teacher F WM v18 正式长训，GPU 8、9，30,000 轮

分支 `wm-based`，tmux `psonic-wm-v18-gpu89-30k`。采用 v18 最终短测配置，从冻结 SONIC 和新的残差 Actor 开始，未恢复旧检查点。全地形，每卡 1024 env 和 1024 motion，全局 WM 与策略 batch 都为 2048。总目标含前 300 轮仅拟合 WM，编号 300 起联合更新。每 500 轮换动作批、保存两卡检查点，保留全部。启动后双卡都完成前 47 轮，每轮 8 次 WM 更新，数值重置为 0。

本次运行目录（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v18_gpu89_tgi30000_r500_20261213`） · 控制台日志（归档路径 `../logs/tmux/teacher_f_wm_v18_gpu89_tgi30000_r500_20261213.log`） · 第 15,000 轮健康报告（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v18_gpu89_tgi30000_r500_20261213/health_15000.md`）

~~~bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=30000 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_wm_v18_gpu89_tgi30000_r500_20261213 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 \
  --wm_window=8 --wm_updates=8 --wm_hidden 1024 1024 1024 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --amp=bf16 --tf32 --no-compile --wm-graph --checkpoint_every=500 --checkpoint_keep=0 \
  2>&1 | tee logs/tmux/teacher_f_wm_v18_gpu89_tgi30000_r500_20261213.log
~~~

独立 tmux `wm-v18-health-15000` 使用 CPU 每 30 秒检查一次进度。两卡完成第 15,000 轮后，读取编号 14999 的两个检查点和历史日志，比较最近相邻两个 500 轮窗口，写入中文报告与 TensorBoard 的 `health` 子目录。检查进程不会修改训练或权重。若训练会话提前结束，写明最后进度。

~~~bash
set -o pipefail
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 ~/anaconda3/envs/p-sonic-wm/bin/python -u scripts/perceptive_sonic/watch_world_model_health.py \
  logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v18_gpu89_tgi30000_r500_20261213 \
  --target 15000 --window 500 --session psonic-wm-v18-gpu89-30k \
  2>&1 | tee logs/tmux/teacher_f_wm_v18_gpu89_tgi30000_r500_20261213_health.log
~~~

## 2026-12-13 Teacher F WM v18 诊断与性能验证

v17 两个 v8n8 评测均已按要求在最后一批中途停止。各自完成 20,480 回合，结果写在对应 `partial_20480/summary.json`，未把未完成的 278 回合当作失败或成功。28999 成功率 49.53%，29499 为 58.59%。参见[分桶、TB、逐步实采回放与模型修正](wm_v18_audit.md)。

GPU 8、9 上三次独立 8 轮 smoke 使用 `wm_v18_audit_gpu89_20261213`、`_r2`、`_r3`。第一轮检查逐帧朝向、上肢正则、运动学和 WM CUDA Graph，第二轮加入平地约束，第三轮加入 15 N 门限监督。仅缩短此次验证的 WM 预热为 1 轮。最终双卡各完成 64 次 WM 更新、7 次 Actor 更新，数值重置为 0。中间 5 轮均值 4.78 秒，尚无收敛表现结论。下方记录第三轮验证命令，不能用该预热值替代正式默认的 300 轮。v17 长训仍停止。

~~~bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export GEAR_SONIC_ROOT="$PWD/.local/dependencies/GEAR_SONIC"
export PERCEPTIVE_SONIC_MOTION_LIBS="$PWD/.local/motion_library_v9/train"
export PYTHONPATH="$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$GEAR_SONIC_ROOT"
export UNITREE_RL_TASK_SCOPE=perceptive_sonic PERCEPTIVE_SONIC_MOTION_ENCODER=g1 PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off CUDA_VISIBLE_DEVICES=8,9 OMP_NUM_THREADS=4
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=8 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=wm_v18_audit_gpu89_20261213_r3 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=1 \
  --wm_window=8 --wm_updates=8 --wm_hidden 1024 1024 1024 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --flat_identity_coef=.03 --upper_waist_coef=.01 --force_calibration=.25 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --amp=bf16 --tf32 --no-compile --wm-graph --checkpoint_every=500 --checkpoint_keep=0 \
  2>&1 | tee logs/tmux/wm_v18_audit_gpu89_20261213_r3.log
~~~

## 2026-12-13 Teacher F WM v17 停训和 v8n8 评测

按要求停止 12 月 8 日的长训。两个 rank 的最后一条记录都是 iteration 29745（从 0 开始），最后保存的是 29499 和 28999。后续 WM 训练使用默认值 `--checkpoint_keep=0`，保留每次保存的文件。下方历史命令中的 `--checkpoint_keep=2` 仅用于复现旧设置。仓库根目录 `logs` 已软链接到 `/mnt/disk_2/zikunzhuang/perceptive_sonic/Perceptive-SONIC-private/logs`。

GPU 8 评测 29499，GPU 9 评测 28999。两者均使用 v8n8 的 `.local/eval/v8n8_full_motion/batch_manifest.json` 和 v8_compat/test 动作库，每份 10 × 2048 + 278 = 20758 回合。使用原 Teacher F 的 Isaac 评测入口、确定性动作、完整动作时长和全指标。WM 两个 rank 的策略张量一致，导出 G1 编解码器与残差 Actor 到评测用权重，保留原始 WM 训练文件。

评测目录为 `logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v17_gpu89_tgi30000_r500_20261208/evals/v8n8_full_20261213/`，其中 `policies/` 存放评测权重，`m29499/` 与 `m28999/` 各自存放逐批日志和结果。

## 2026-12-08 Teacher F WM v17 正式训练，GPU 8/9，30,000 轮

会话 `psonic-wm-v17-gpu89-30k`，运行名 `teacher_f_wm_v17_gpu89_tgi30000_r500_20261208`，在 `wm-based` 使用 v17 台阶接触修复。从冻结 SONIC 初始化 Teacher F，优化器和 replay 从空状态开始。使用 `p-sonic-wm`、全地形、`.local/motion_library_v9/train` 和 G1 encoder，动作有放回抽样。GPU 8、9 各 1024 env、1024 motion，WM 和想象 Actor 全局 batch 均为 2048。

共 30,000 轮。预填 64 个向量步，前 300 轮只拟合 WM，编号 300 的轮次起加入想象 Actor/Critic。WM BPTT 8、每轮拟合 8 次，想象 32 步。换批和保存间隔均为 500 轮，首个换批在编号 500 的轮次采集前，保留最近两个 checkpoint。

启动时确认 GPU 8、9 各有一个正式训练进程。两 rank 已完成前 3 轮。首轮各执行 8 次 WM 更新，损失为有限值，数值重置均为 0，处于 WM-only 阶段。

```bash
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=30000 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_wm_v17_gpu89_tgi30000_r500_20261208 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 \
  --wm_window=8 --wm_updates=8 --wm_hidden 1024 1024 1024 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --amp=bf16 --tf32 --no-compile --checkpoint_every=500 --checkpoint_keep=2 \
  2>&1 | tee "logs/tmux/teacher_f_wm_v17_gpu89_tgi30000_r500_20261208.log"
```

控制台日志（归档路径 `../logs/tmux/teacher_f_wm_v17_gpu89_tgi30000_r500_20261208.log`） · rank 0 指标（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v17_gpu89_tgi30000_r500_20261208/rank_0/iterations.jsonl`） · rank 1 指标（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v17_gpu89_tgi30000_r500_20261208/rank_1/iterations.jsonl`）

## 2026-12-08 Teacher F WM v17，GPU 8/9 双卡联合 smoke

会话 `psonic-wm-v17-smoke89`，运行名 `teacher_f_wm_v17_gpu89_contact_smoke12_20261208`，从冻结 SONIC 重新初始化。与 v16 的 12 轮联合 smoke 使用相同配置，每卡 1024 env、1024 motion，WM 与 Actor 的全局 batch 均为 2048。预填 64 个向量步，WM BPTT 8、每轮 8 次拟合，想象 32 步，换批间隔 500。此会话完成 smoke 后退出。

双卡退出码 0，各完成 96 次 WM 拟合和 12 次 Actor/Critic 更新。累计 192,512 条实采 transition，数值重置为 0，奖励、损失和梯度通过有限性检查。两个 `model_11.pt` 均可读取，检查点与 replay 的 v17 指纹一致。常规轮中位 14.35 秒，双卡实采吞吐为 359.50 transitions/s。GPU 8、9 的整卡峰值为 17.37、17.23 GiB。

每轮最后一个 WM minibatch 的原生 `foot_stumble` 台阶正例从 v16 的 21 个降为 1 个，下台阶为 0。剩余 1 个样本来自 rank 1、环境 223 的右脚撞左膝下方小腿胶囊。按保存动作重新实采时，Newton 的右脚受力只有该形状对，地形侧碰分支没有有效候选。因此这批抽样没有可计算地形侧碰召回率的台阶正例。定向验证中的真实立面触发为 3/3。正式训练继续停止。 剩余样本的 Newton 形状对（归档路径 `../logs/tmux/perceptive-wm-v17-self-contact-replay.log`）

[修复与定向验证](world_model_setup.md#v17-台阶踏面和棱边的接触法向) · 控制台（归档路径 `../logs/tmux/teacher_f_wm_v17_gpu89_contact_smoke12_20261208.log`） · 双卡显存采样（归档路径 `../logs/tmux/teacher_f_wm_v17_gpu89_contact_smoke12_20261208.gpu.csv`） · 联合 smoke 汇总（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v17_gpu89_contact_smoke12_20261208/smoke_summary.json`）

## 2026-12-08 Teacher F WM v16，GPU 8/9 双卡联合 smoke

会话 `psonic-wm-v16-smoke89`，运行名 `teacher_f_wm_v16_gpu89_contact_smoke12_20261208`，使用 `p-sonic-wm`。全地形、每卡 1024 env 和 1024 条抽样动作，WM 和 Actor 全局 batch 均为 2048。预填 64 个向量步后执行 12 个实采、WM 拟合、想象 Actor/Critic 完整周期。WM BPTT 8，每轮拟合 8 次，想象 32 步。使用 BF16 eager、TF32、GPU replay 和 `--motion_reload_interval=500`，首轮即启用 Actor/Critic。与 v14 下方命令相比，设置 `--max_iterations=12 --wm_only_iters=0 --checkpoint_every=12 --checkpoint_keep=1` 并更新运行名。此会话完成 smoke 后退出。

两 rank 状态码为 0，各完成 96 次 WM 更新、12 次 Actor/Critic 更新，数值重置均为 0，保存 `model_11.pt`。常规轮中位 18.02 秒，双卡实采吞吐约 287 transitions/s，GPU 8、9 峰值为 17.37、17.75 GiB。每轮最后一个 WM minibatch 的台阶正例比 v14 从 2,023 个降至 21 个，其中上台阶 11 个、下台阶 10 个，模型仍全部漏报。正式训练继续暂停，复核剩余碰撞见证点和源三角面。

[碰撞修复与定向验证](world_model_setup.md#v16-newton-足部地形背面接触) · 控制台（归档路径 `../logs/tmux/teacher_f_wm_v16_gpu89_contact_smoke12_20261208.log`） · 双卡显存采样（归档路径 `../logs/tmux/teacher_f_wm_v16_gpu89_contact_smoke12_20261208.gpu.csv`） · 联合 smoke 汇总（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v16_gpu89_contact_smoke12_20261208/smoke_summary.json`）

## 2026-12-08 Teacher F WM v14，GPU 8/9，正式换批间隔 500

tmux `psonic-wm-v14-gpu89`，`p-sonic-wm`。每卡 1024 env 和 1024 条抽样动作，MotionLib 保持有放回采样，WM 和想象 Actor 全局 batch 均为 2048。完整地形、BF16 eager、TF32、GPU replay，沿用冻结 SONIC。GPU 5/6 的第一次启动在导入 `unitree_rl_lab` 时退出，尚未开始实采，改用用户指定的 8/9 后显式使用该工作树的 `PYTHONPATH`。

先从头执行同规模 12 轮联合 smoke，`--wm_only_iters=0 --checkpoint_every=12 --checkpoint_keep=1`，覆盖实际 Actor/Critic 峰值。双方都完成第 0 轮且确认 WM batch 后进入持续采样。Smoke 成功退出后同一会话从冻结 SONIC 重新初始化正式训练，新建优化器。正式配置使用 TGI G1 的 40,000 轮总预算及前 300 轮 WM-only，首个 Actor/Critic 轮为编号 300。每完成 500 个完整训练周期后，在下一轮实采前更换动作，首个换批轮编号 500。每 500 轮保留 checkpoint。正式进程已在 GPU 8、9 连续产出双 rank 日志，每 rank 每轮 8 次 WM 更新，已验证处于 WM-only 阶段。

激活 `p-sonic-wm`，将 `CUDA_VISIBLE_DEVICES` 设为 `8,9`，`GEAR_SONIC_ROOT` 指向 `.local/dependencies/GEAR_SONIC`，`PERCEPTIVE_SONIC_MOTION_LIBS` 指向 `.local/motion_library_v9/train`，`PYTHONPATH` 包含当前工作树的 `rsl_rl` 和 `source/unitree_rl_lab`。其余公共环境同下文 v10 smoke 命令。

```bash
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=40000 --motion_reload_interval=500 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_wm_v14_gpu89_tgi40000_r500_20261208 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=300 \
  --wm_window=8 --wm_updates=8 --wm_hidden 1024 1024 1024 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --utd=.4 --lr=2e-4 --lr_decay_iters=100000 --amp=bf16 --tf32 --no-compile --checkpoint_every=500 --checkpoint_keep=2 \
  2>&1 | tee logs/tmux/teacher_f_wm_v14_gpu89_tgi40000_r500_20261208.log
```

台阶指标按实采侧碰正例数汇总 `FN/(TP+FN)`，来源为各 rank 每轮最后一个 WM replay minibatch。低难度组定义为归一化课程等级 ≤ 0.25。显存同时记录 nvidia-smi 的整卡用量和每轮 PyTorch allocator 历史峰值。联合 smoke 控制台（归档路径 `../logs/tmux/teacher_f_wm_v14_gpu89_diag12_20261208.log`） · 联合 smoke 两卡显存采样（归档路径 `../logs/tmux/teacher_f_wm_v14_gpu89_diag12_20261208.gpu.csv`） · 正式训练控制台（归档路径 `../logs/tmux/teacher_f_wm_v14_gpu89_tgi40000_r500_20261208.log`）

联合 smoke 状态码为 0，两个 rank 完成全部 12 轮，数值重置均为 0。去掉首轮和保存轮，10 个完整周期的双卡墙钟中位为 11.95 秒/轮，双卡吞吐 415.84 次实采 transition/s。WM 和 Actor/Critic 分段中位均以两 rank 每轮较慢者算，分别为 6.05 秒和 5.39 秒。GPU 8、9 整卡峰值为 17.38、17.23 GiB，PyTorch allocated 峰值为 12.30、12.14 GiB。

台阶组共 2,023 个 Newton 侧碰正例，漏报 2,023 个。后 6 轮仍为 918/918，预测水平法向力之和为 0。这是训练 replay 的短期诊断。用与训练相同的地形配置生成第 0 级台阶，12 个上、下台阶块均没有三角面通过侧面筛选 `abs(n_z)≤0.35`，各块最陡面的 `abs(n_z)` 在 0.762–0.816。支撑法向固定竖直，这些地形面在当前参数化里无法提供水平法向力。正式训练沿用当前接触模型作为基线。该会话随后由用户停止，最后记录到第 106 轮，仍在 WM-only 阶段。 联合 smoke 完整统计（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v14_gpu89_diag12_20261208/smoke_summary.json`）

## 2026-12-08 v12 双卡 20 轮 smoke

GPU 5、6，`p-sonic-wm`。全地形，BF16 eager、设备 replay，GPU 各采样 1024 个环境和 1024 条 motion。预填 64 个向量步后执行 20 轮，每轮包含真实采集、8 次 WM 拟合和一次想象 Actor/Critic 更新。完成前 10 轮后换批，轮次日志从 0 开始计数。运行名为 `teacher_f_wm_v12_gpu56_smoke20_20261208`。

在下文 smoke 环境变量基础上使用 `CUDA_VISIBLE_DEVICES=5,6`，然后在命名 tmux 会话内运行。

```bash
set -o pipefail
python -u scripts/rsl_rl/train.py --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --headless --viz none --full-terrain --distributed --nproc_per_node=2 \
  --num_envs=1024 --max-motions=1024 --max_iterations=20 --motion_reload_interval=10 --seed=42 \
  --sonic-root="$GEAR_SONIC_ROOT" --run_name=teacher_f_wm_v12_gpu56_smoke20_20261208 \
  --buffer_steps=200 --replay_device=device --warmup_steps=64 --wm_only_iters=0 \
  --wm_window=8 --wm_updates=8 --wm_hidden 1024 1024 1024 --pi_batch=2048 --horizon=32 \
  --utd=.4 --amp=bf16 --tf32 --no-compile --checkpoint_every=10 --checkpoint_keep=2 \
  2>&1 | tee logs/tmux/teacher_f_wm_v12_gpu56_smoke20_20261208.log
```

两 rank 均完成 20 轮并保存 `model_19.pt`，状态码 0，数值重置均为 0。含预填共 233,472 个实采环境步。显卡总占用的 1 秒采样峰值为 GPU 5 的 17.99 GiB、GPU 6 的 17.94 GiB。排除首轮、换批及保存轮后，周期中位 18.42 秒，双卡合计 242.4 个实采 transition/s。换批所在轮 127.1 秒，含更新。

最后一个 WM minibatch 按实测接触阶段汇总。两路接触判定分歧率为腾空 27.05%、落脚 22.67%、侧向受力代理 19.40%。同实测输入的软支撑惩罚在落脚和支撑组均值分别为 -0.00652 和 -0.00624，两个组均为 256 个样本，原事件惩罚均值均为 0。该结果量化了当前权重下的逐步惩罚幅度，最佳权重需靠落脚效果对照。短跑没有覆盖动作结束和时间上限组。完整汇总（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v12_gpu56_smoke20_20261208/smoke_summary.json`） · 控制台日志（归档路径 `../logs/tmux/teacher_f_wm_v12_gpu56_smoke20_20261208.log`）

## 2026-12-08 TGI 软支撑与落脚截断 smoke

GPU 9，`p-sonic-wm`，8 个环境、16 条动作，2×8 小地形，CPU replay 和 FP32 eager。完成 184 个实采环境步、3 次世界模型更新和 2 次 Actor/Critic 更新，以状态码 0 退出。此短跑的落脚截断比例为 0，触发路径另经定向梯度测试。[配置](world_model_setup.md#2026-12-08-tgi-软支撑与落脚回报截断) · 控制台日志（归档路径 `../logs/tmux/teacher_f_tgi_touchdown_smoke_20261208_01.log`）

## 2026-12-08 `p-sonic-wm` TGI v10 单卡 smoke

tmux `teacher_f_tgi_impulse_smoke_20261208_02`，GPU 9，8 个环境、16 条动作、2×8 小地形。CPU replay，FP32 eager。地形使用 4 cm 高度场，动力学使用 TGI 足底冲量。[配置与完整命令](world_model_setup.md#v10-单卡-smoke-命令)

状态码 0，共采集 184 个环境步，完成 3 次世界模型更新及 2 次 Actor/Critic 更新。实采总接触力四子步均值和二值标签读回一致，checkpoint 已校验。控制台日志（归档路径 `../logs/tmux/teacher_f_tgi_impulse_smoke_20261208_02.log`） · Checkpoint（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_tgi_impulse_smoke_20261208_02/model_2.pt`）

## 2026-12-07 `p-sonic-wm` 单卡 smoke

tmux `teacher_f_grounded_smoke_20261207_04`，GPU 9，任务 `Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel`。`wm-based` 使用 Isaac Lab 3.0 Newton、8 个环境和 16 条 v9 动作。预填 16 步，batch 和想象 horizon 分别为 8 和 4，CPU replay，FP32 eager。[环境与完整命令](world_model_setup.md#单卡-smoke-命令)

状态码 0，采集 184 个环境步，完成三次世界模型更新及两次 Actor/Critic 更新。实采奖励公式比对的最大绝对误差为 `5.12e-08`，躯干高度图最大绝对误差为 `5.72e-06` 米。PyTorch 峰值 allocated 为 433 MiB，reserved 为 452 MiB。控制台日志（归档路径 `../logs/tmux/teacher_f_grounded_smoke_20261207_04.log`） · Checkpoint（归档路径 `../logs/rsl_rl/world_model/teacher_f/teacher_f_grounded_smoke_20261207_04/model_2.pt`）

## 2026-12-02 `p-sonic` 续训验证

tmux `p_sonic_teacher_resume_smoke`，GPU 3，任务 `Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1`。本次用 `p-sonic` 验证历史 F 的续训入口，`--resume --checkpoint=model_28500.pt`，`agent.resume_load_optimizer=true`。通过 `agent.experiment_name=g1_perceptive_sonic_teacher_delta_a_intent` 和 `--load_run=2026-10-14_17-35-53_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_actorscale2048_1024_1024_env8192_motion4096_dist2_g0g1` 解析历史权重。

使用 `.local/motion_library_v9/train`、G1 encoder、family manifest off，`--num_envs=2 --max_iterations=1 --seed=42 --headless --logger=tensorboard`，`env.commands.motion.max_num_load_motions=16`，`env.scene.terrain.terrain_generator.use_cache=false`。进程加载优化器后完成迭代 28500 和 48 个仿真步，以状态码 0 退出。本次权重另存于 `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-12-02_18-21-41_p_sonic_teacher_resume_smoke/model_28500.pt`。控制台日志（归档路径 `../.local/validation/p-sonic/teacher-resume-verified.log`）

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

启动验收：两rank均完成iteration0（约2.36s，Actor关闭，WM loss9.355/6.372且所有记录有限），
随后已继续推进；GPU1/2 worker364471/364472，配置文件已核对500轮WM-only、250轮换批、8192env/4096motion/rank。
第一轮预填后的累计数值健康重置117/59，异常行按既有协议排除；solver警告保留。
验收证据 `logs/runtime_checks/world_model_teacher_f_long_v6_launch.json`。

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

启动验收：单rank已完成iteration0，全部指标有限；前10轮Actor未更新，iteration10联合更新成功。
WM-only10轮中位2.370s，首个联合iteration10为6.376s（不代表稳态/最终统计）。
状态报告 `logs/runtime_checks/world_model_smoke30_single4096_launch.json`；30轮结束后自动汇总。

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

启动验收：两rank均完成iteration0，WM batch均1024、Actor关闭、loss有限，tmux实时输出可见。
首轮rank0/1总耗时14.88/27.19s，collection均约12.6s；WM阶段2.20/14.56s包含首轮尖峰/跨rank等待，
不作为稳态速度。状态与原始分段记录：`logs/runtime_checks/world_model_smoke30_reference_batch_launch.json`。
只验收启动，达到30轮自动退出并汇总。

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


## 2026-11-16：30轮全规模 WMRL smoke（每rank8192env/4096 v9 motion）

按用户纠正后的规模执行；此前64env启动在工具执行前已中断，没有小规模任务遗留。
GPU1/2、双rank同步共享模型，Teacher F / Paper baseline1完整地形、v6 raw HM、原28项reward不变。

- iteration0–9：WM-only；iteration10–29：WM＋Actor＋Critic联合更新。
- 每rank WM batch1024、Actor batch2048，全局2048/4096；H32、WM window8、updates10、UTD0.4。
- 预填64个真实control step后开始iteration0；此预填不是额外64个学习iteration。
- CPU replay64、预算8GiB/rank，实际raw数据约4.37GiB/rank；末轮保存checkpoint，避免中间checkpoint干扰耗时。
- 每rank `iterations.jsonl` 实时记录seconds、collection_time、learning_time及完整loss/梯度/奖励指标；TensorBoard使用已对齐标签。
- 正常退出后自动输出根目录 `iterations.csv`（60行rank记录，含TB指标）、`per_iteration.csv`（30行，双rank较慢耗时及平均loss）、`smoke_summary.json`（warmup/联合阶段耗时统计及更新状态验收）。
- seconds包含当轮checkpoint等额外开销，collection/learning单独计时；进程初始化及预填不计入iteration耗时，末轮checkpoint须单独识别。
- run：`logs/rsl_rl/world_model/teacher_f/teacher_f_smoke30_wm10_e8192_m4096_g12_20261116/rank_{0,1}`。
- session：`wm_teacher_f_smoke30_wm10_e8192_m4096_g12_20261116`；
  console：`logs/tmux/wm_teacher_f_smoke30_wm10_e8192_m4096_g12_20261116.log`。

启动验收：两rank均完成iteration0；rank0/1耗时7.34/7.32秒，WM loss6.03/5.42，Actor均关闭，所有指标有限。
初始化预填后的累计数值健康重置130/73次，失效行按既有协议排除；solver iteration-limit警告保留记录。
状态报告 `logs/runtime_checks/world_model_smoke30_launch.json`；此处只验收启动，不等待30轮完成。

本次原启动使用文件重定向，已给当前session增加并选中 `live-log` 窗口实时显示原日志，未重启训练。
后续启动命令已修正为下列 `python -u + tee + pipefail`（终端与文件同时输出，保留失败退出码；达到30轮自动退出）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=8192 --max-motions=4096 --max_iterations=30 --headless --full-terrain \
  --run_name=teacher_f_smoke30_wm10_e8192_m4096_g12_20261116 \
  --buffer_steps=64 --replay_budget_gib=8 --replay_device=cpu \
  --warmup_steps=64 --wm_only_iters=10 --utd=0.4 \
  --wm_window=8 --wm_updates=10 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --checkpoint_every=30 --checkpoint_keep=1 \
  2>&1 | tee logs/tmux/wm_teacher_f_smoke30_wm10_e8192_m4096_g12_20261116.log
train_exit=$?
printf '%s\n' "$train_exit" > logs/runtime_checks/wm_smoke30_e8192_exit_code.txt
if [ "$train_exit" -eq 0 ]; then
  python -u scripts/perceptive_sonic/summarize_world_model_smoke.py \
    logs/rsl_rl/world_model/teacher_f/teacher_f_smoke30_wm10_e8192_m4096_g12_20261116 \
    --iterations=30 --wm-only-iters=10 \
    2>&1 | tee logs/runtime_checks/wm_smoke30_e8192_summary.log
fi
```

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

本轮有界双rank验收命令（在命名tmux中执行；原始console位于
`logs/tmux/wm_compact_final_ddp_g12_20261113.log`）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
python scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --num_envs=4 --max-motions=4 --max_iterations=3 --headless --small-terrain \
  --run_name=teacher_f_compact_final_ddp_g12_20261113 \
  --buffer_steps=64 --replay_budget_gib=1 --replay_device=cpu \
  --warmup_steps=20 --wm_only_iters=0 --utd=0.05 \
  --wm_window=4 --wm_updates=3 --wm_batch=8 --pi_batch=4 --horizon=4 \
  --motion_reload_interval=2 --checkpoint_every=1 --checkpoint_keep=3
```

恢复验收使用相同配置、`--max_iterations=4`、新run名
`teacher_f_compact_final_resume_g12_20261113`，额外传
`--resume=logs/rsl_rl/world_model/teacher_f/teacher_f_compact_final_ddp_g12_20261113`。
两次任务均已自然退出，未启动长训。


### 2026-11-13：按用户要求停止WM长训并对照参考复现定位性能

已仅停止session `wm_teacher_f_v9_e8192_m4096_v3_g12_20261113`，最后iteration557；
worker286764/286765退出，原有所有其他session保留。未到每2000轮checkpoint点，没有正式训练checkpoint，
保留TensorBoard/JSONL/console。之后只执行有界profiling，未恢复长训，诊断进程已自然退出。

参考复现 `supermimic_vibed/logs/lafan1_g6_20261112/`：4096env单GPU6、bf16、TF32、
compiled rollout/reward/critic-input、GPU replay、OMP/MKL8。实测WM-only中位.221s/iter，
稳定Actor阶段约.530s/iter。当前8192/rank×2的对应中位5.529/18.435s，Actor后均值31.57s。
规模不同不能直接同比，但额外开销显著超出简单规模增幅。

已实测CPU Actor起点采样旧路径9.88s（单线程，B2048/H32/真实tensor尺寸）：
先复制所有候选window的大量state/next_state/scans/context/memory，再筛选，再重复clone。
修复为先仅取metadata筛选、只读取最终需要的数据，advanced indexing后去掉重复clone；
单线程1.52s，8线程.299s。相同seed下必要输出/起点/mask逐tensor一致、无storage别名；66项回归通过。
这是采样微基准，不是新端到端iter速度；没有降低env/motion数或删除必要因果输入。

MLP-only B1024 forward/backward微基准：旧参考结构8.82M params，当前28.81M；
当前FP32 4.48ms→bf16+compile 2.25ms。单此项不能解释几十秒。
更长预热后的8192单rank fixture采集：.523s/control step，其中CPU replay写入/D2H .359s，
4次physics合计.0445s、原reward .0159s、5次snapshot合计.0536s、height encoder .00124s。
冷启动测量明显更高，不将首次3s reward测量当稳态；fixture结果不代表真实v9动作接触分布。

确认移植遗漏了参考的AMP/TF32/整段compile；当前WM6893→3066（含2728D memory）较参考133→70膨胀，
CPU raw replay约39.9KB/transition（参考949B），critic6835维（参考914）。
应继续对齐高效更新路径、拆开可解析历史/外部条件与需预测动态量，并保持ref/terrain/实际DR信息充分。
不以关闭solver warning或直接增加iterations作为提速方案。报告
`logs/runtime_checks/world_model_performance_comparison.json`；可复现有界脚本
`profile_world_model_compute.py`、`profile_world_model_environment.py`。正式训练保持停止。


### 2026-11-13：正式WM v3，2×8192env／4096motion/rank（GPU1/2）

session `wm_teacher_f_v9_e8192_m4096_v3_g12_20261113`；run
`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v9_e8192_m4096_ddp2_v3_20261113/rank_{0,1}/`。
rank0 PID286764→GPU1，rank1 PID286765→GPU2；实查各约21GiB，8192env构建和4096motion加载均通过。
状态：启动验收通过，两个rank均完成iteration0并继续至iteration9；
GPU1/2约21686/21644MiB，tmux存活，其他全部原有session保持。初始WM loss为11.757/5.60876；
验收时最新real_reward约-1.60062/-0.81622，全部记录的loss/reward有限，未再出现先前的巨大有限值爆炸。
当前为前500轮AE/WM-only；完成启动验收后不继续守候。无v1/v2模型/optimizer继承，fresh scratch。
实际命令（当前v3 named tmux内，无`.sh` wrapper；保留v9 train、8192env/4096motion/rank及原正式超参）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PYTHONPATH=$PWD/rsl_rl
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
python scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=8192 --max-motions=4096 --max_iterations=320000 \
  --headless --seed=42 --full-terrain \
  --buffer_steps=64 --replay_device=cpu --replay_budget_gib=24 \
  --warmup_steps=64 --wm_only_iters=500 --utd=0.4 \
  --wm_window=8 --wm_updates=10 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --lr=0.0002 --lr_decay_iters=250000 --action_noise=0.1 \
  --motion_reload_interval=250 --checkpoint_every=2000 --checkpoint_keep=2 \
  --run_name=teacher_f_wm_v9_e8192_m4096_ddp2_v3_20261113
```

启动证据：`logs/runtime_checks/world_model_teacher_f_formal_launch.json`。

console `logs/tmux/wm_teacher_f_v9_e8192_m4096_v3_g12_20261113.log`。

数值有效性使用state/reference/action1e4、joint_acceleration1e6、通用数据1e12的宽松外层包络，
用于排除非物理数值溢出，不是reward clipping；健康样本原奖励不变，失效行不监督、不决定课程输赢。
捕获阶段检查到的数值失效会同步到terminated/invalid flags，保持capture与step返回一致；
Actor统计过滤超界基座动作和无效输入。界限绑定在training contract metadata中。
主动注入1e8有限速度恢复实测通过；CPU65passed（最终capture/输入传播针对性回归20passed）。


### 2026-11-13：8192规模有限幅度爆炸保护补充（正式v3准备）

v2虽通过iteration0，但rank0真实reward在后续出现约-4.9e17，属于有限浮点数爆炸，
不能让这些样本污染WM/normalizer。已仅用精确tmux session停止v2，无其他job变动。
新增外层数值包络：物理状态/参考/动作绝对值1e4、joint acceleration1e6、通用数据1e12，
均远超G1正常范围，写入training contract。超界行与非有限行同样invalid/padding/reset，
不裁剪健康reward、不改原28项函数和权重；Actor输入统计排除失效行。

主动注入1e8有限joint velocity的4env实测，通过该行排除与恢复、健康reward FK oracle；
报告`logs/runtime_checks/world_model_teacher_f_finite_recovery.json`。CPU回归65passed。
第三次正式启动仍保持8192env/4096motion/rank、2卡共享模型和全部原正式超参，fresh scratch。


### 2026-11-13：正式WM v2重启，2×8192env／4096motion/rank（GPU1/2）

session `wm_teacher_f_v9_e8192_m4096_v2_g12_20261113`，run
`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v9_e8192_m4096_ddp2_v2_20261113/rank_{0,1}/`；
rank0 PID267519→GPU1，rank1 PID267520→GPU2。scratch，无checkpoint/optimizer warm-start。
命令完全沿用下方正式长训完整block，仅将run_name改为
`teacher_f_wm_v9_e8192_m4096_ddp2_v2_20261113`，session/console追加v2。
仍为每rank8192env/4096v9 motions、共16384env、320000轮，CPU replay64，WM-only500，
全局WM/Actor batch2048/4096；没有降低用户要求规模。

状态：两rank已通过iteration0并推进至后续轮次，但发现rank0真实reward存在1e17级有限数值爆炸；仅NaN/Inf保护不足。已只停止此精确session，未将其作为有效正式训练结果，全部旧日志保留。console `logs/tmux/wm_teacher_f_v9_e8192_m4096_v2_g12_20261113.log`。
出现solver iteration100和nefc/njmax500警告，目前非阻塞，记录但不以此停止正在推进的训练。
数值失效单行不进入监督/课程，健康样本reward不变。其他session保持。


### 2026-11-13：8192规模数值失效恢复与分布式失败退出修复

本次正式启动的有效规模检查已确认每rank8192env/4096motions，motion loader加载
4096条共约1.77/1.80百万帧；两卡约21GiB resident。rank0实际Python异常类型/消息经只读
py-spy+GDB检查为ValueError `Invalid/nonfinite reward input: robot_bodies`；其finally中的
`destroy_process_group`阻塞，另一rank停在global_moments，因而无及时traceback。
已仅停止精确session `wm_teacher_f_v9_e8192_m4096_g12_20261113`，框架退出子进程；无其他任务变动。

修复：分布式致命异常先打印并使本worker失败退出，由torchrun收拢同任务peer；正常完成才destroy。
NativeEnv检测非有限物理状态和reward，记numerical_resets；失效行capture标invalid并padding，
reward标签清零且不参与任何监督，reset仅限这些env，不作为课程输赢；健康行原28项reward不变。
原Native写状态/forward的world mask会清除对应MJWarp warm-start，避免NaN永久污染该world。
collector参考一致性仅对valid transition检查，真实历史与loss mask不跨失效边界。

4env实测主动注入NaN qd：仅该行invalid/终止/reset，后续恢复valid，原reward FK oracle仍通过；
报告 `logs/runtime_checks/world_model_teacher_f_numerical_recovery.json`。CPU回归64passed。
重启将用v2新run/session，仍8192env/4096motion/rank与原正式超参，不降低用户要求规模。


### 2026-11-13：Teacher F WM v9 正式长训，2rank ×8192env/4096motion（GPU1/2）

- session：`wm_teacher_f_v9_e8192_m4096_g12_20261113`。
- run：`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_v9_e8192_m4096_ddp2_20261113/rank_{0,1}/`。
- rank0 PID247513→物理GPU1（UUID2503bf46…）；rank1 PID247514→物理GPU2（UUIDd24032ad…）。
- 状态：未到iteration0；rank0在warmup遇到`Invalid/nonfinite reward input: robot_bodies`，异常被NCCL destroy等待遮蔽，rank1等待collective。已只用精确tmux session停止该次失败任务，两卡释放，其他session不变。原日志和只读stack/异常诊断保留。
- scratch，新模型/optimizer；官方冻结SONIC；无warm-start。Teacher F原28项reward不变。
- v9/train绝对路径如下；每rank4096 active motion slots，各rank独立seed42/43采样与DR；共同terrain seed42，完整12×33地形。
- 两rank同步更新同一组AE/WM/Actor/Critic，梯度按全局有效样本数加权，RunningNorm按全局充分统计合并。
- 总env16384；WM batch1024/rank（全局2048），Actor2048/rank（全局4096）；H32、WM window8/10updates。
- warmup64，WM-only500，UTD.4；目标320000 iterations；Adam LR2e-4，cosine250000后.03×；Actor betas .9/.95。
- AE为height MSE + edge MSE，edge_weight1；不是纯height MSE。
- raw replay放CPU，64steps/rank（约19.48GiB/rank；24GiB预算）；原1000步需约304GiB/rank，不适用现有资源。
- checkpoint每2000轮，每rank保存本地replay/DR/课程/RNG；滚动保留最近2个，避免磁盘被大replay checkpoint填满。
  resume目录选取所有rank已完成的最新共同iteration，不会混用不同轮次。
- console：`logs/tmux/wm_teacher_f_v9_e8192_m4096_g12_20261113.log`。其他所有session保留。

实际命令（上述精确named detached tmux中，无`.sh` wrapper）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1,2
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PYTHONPATH=$PWD/rsl_rl
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
python scripts/rsl_rl/train.py \
  --world-model --distributed --nproc_per_node=2 \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=8192 --max-motions=4096 --max_iterations=320000 \
  --headless --seed=42 --full-terrain \
  --buffer_steps=64 --replay_device=cpu --replay_budget_gib=24 \
  --warmup_steps=64 --wm_only_iters=500 --utd=0.4 \
  --wm_window=8 --wm_updates=10 --wm_batch=1024 --pi_batch=2048 --horizon=32 \
  --lr=0.0002 --lr_decay_iters=250000 --action_noise=0.1 \
  --motion_reload_interval=250 --checkpoint_every=2000 --checkpoint_keep=2 \
  --run_name=teacher_f_wm_v9_e8192_m4096_ddp2_20261113
```


### 2026-11-13：WM 双rank NCCL／CPU replay 有限联测（GPU1/2，通过）

session `wm_teacher_f_ddp_check_v2_g12_20261113`，run
`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_ddp_check_v2_g12_20261113/rank_{0,1}/`；
2rank×4env/4motion、CPU replay64、3iter，WM-only0/horizon4；seed42+rank、共同terrain seed42。
rank0/1均完成iteration0/1/2，自然退出；GPU1/2已释放，其他session保留。
两个rank都执行AE+WM+Actor+Critic更新，iteration2真实reload；checkpoint逐tensor比较：
geometry12、WM38、policy35、critic9、hybrid3个tensor均完全一致（包含RunningNorm）；
环境DR default offsets不同，证明数据独立且模型共享。rank-local checkpoint/replay为CPU，
原MotionLib的reload在NCCL初始化后也已通过。报告
`logs/runtime_checks/world_model_teacher_f_distributed.json`；CPU回归63passed。
正式训练将使用每rank8192env/4096motion，不沿用该联测的小规模参数。


### 2026-11-13：正式WM双rank起训准备／首轮联测发现地形种子隔离问题

按用户要求，计划GPU1/2共享模型，每rank8192 env/4096 v9 motions。硬件两卡空闲、各49140MiB；
现有所有其他tmux session保留。原WM runner仅支持单进程，已补四组梯度同步和全局RunningNorm统计，
rank独立sim/replay/checkpoint。原1000步raw replay超资源，正式配置CPU64步（约19.5GiB/rank），
保留H32与history10；主机244GiB available。全局WM batch2048/Actor batch4096按2rank分摊。
AE使用用户最终指定height MSE + edge MSE，edge_weight1；原reward不变。

首次有限联测session `wm_teacher_f_ddp_check_g12_20261113`，4env/4motion/rank、3iter、
CPU replay64、WM-only0/horizon4、reload2，scratch/supermimic；在迭代前的schema guard退出，
没有训练checkpoint。motion loader消耗不同rank随机流，影响原地形函数使用的全局随机源；
现已隔离terrain seed42并恢复各rank的独立worker RNG，保持全rank mesh一致。
CPU 63项回归通过（含两进程Gloo的有效样本加权gradient、全局mean/var与collective skip）。
失败session自然结束，没有杀其它任务；后续用新名重验。


### 2026-11-13：完整 noise/DR/curriculum 的新进程 resume（GPU1，通过）

session `wm_teacher_f_complete_resume_g1_20261113`，PID212779（event），`supermimic`、
显式GPU1/v9 train，64env、完整12×33 Paper地形；有限任务自然退出，GPU1已释放，其他session保留。
命令完全沿用下一条完整配置 block，仅修改以下参数：

```text
--max_iterations=4
--resume=logs/rsl_rl/world_model/teacher_f/teacher_f_wm_complete_g1_20261113/model_2.pt
--run_name=teacher_f_wm_complete_resume_g1_20261113
```

从iteration3恢复并完成该轮；恢复全部模块、4组optimizer、RNG、raw replay、UTD计数，
同时恢复实际startup DR参数（joint defaults、COM、mass/inertia、material bucket palette/assignment）、
terrain levels/types、课程计数和interval push剩余时间。加载后的各张量逐项exact核对，
物理环境重新RSI，并切断replay边界；不声称物理仿真状态恢复。

最终sim_steps29,696、curriculum resets916、push count77；AE/WM/Actor/Critic Adam step为4/8/3/60，
没有重做warmup。旧replay在ring中保留的suffix与旧checkpoint状态/reward/flags/context逐tensor一致，
新段episode IDs更大；replay joint_defaults/body_com/mass与实际已应用DR参数一致，height在[-1,5]。
冻结SONIC不变，Actor/Critic均更新且梯度有限；新 `model_3.pt` next_iteration=4。

权威联合报告 `logs/runtime_checks/world_model_teacher_f_complete.json`；
恢复逐项检查 `logs/rsl_rl/world_model/teacher_f/teacher_f_wm_complete_resume_g1_20261113/resume_environment_report.json`。
完整配置已可运行，CPU回归62passed；readiness报告 `logs/runtime_checks/world_model_teacher_f_ready.json`。
这里的ready仅指native WM训练链路与配置完成，不代表大batch吞吐/长训收敛或PhysX材质逐项等价。
此次仍为有限验收，没有开启长期训练。正式默认WM-only500轮，不沿用诊断覆盖的1轮。


### 2026-11-13：Teacher F WM 完整训练配置联合验收（GPU1，通过）

session `wm_teacher_f_complete_g1_20261113`，PID208570；物理GPU1实查UUID
`GPU-2503bf46-f2e1-e17f-0697-ac5e9c4cadad`、初始化占用2510MiB。
run `logs/rsl_rl/world_model/teacher_f/teacher_f_wm_complete_g1_20261113/`；
`supermimic`、官方冻结SONIC、显式v9/train active16；scratch，无optimizer warm-start。
Teacher F原28项reward及17解析+11预测分区不变。

启用原Policy/G1-reference观测噪声，Teacher相对height_scan，启动时的关节默认位姿/torso COM/
torso及wrist mass+inertia/material buckets随机化、4–6s原root-COM速度推扰动，
原Paper baseline curriculum（timeout升、hard fail降、无easy replay）。参数实际值进入
WM/Critic context及raw replay；新字段joint_defaults保证重建历史时不读取当前环境参数。
material使用Newton单动态mu+恢复系数→阻尼近似，非PhysX静/动摩擦和碰撞恢复系数逐项等价。

64env，完整Paper地形库，warmup64、WM-only1（仅诊断；正式默认500）、UTD.01每轮100steps；
replay256步/2GiB预算、WM window4/2updates/batch8、pi_batch2/horizon4；reload2、checkpoint1。
iteration0/1/2通过，Actor更新False/True/True；第2轮真实motion reload。
累计23,296 transitions、710次课程reset、64次实际interval push；terrain mean由0升至.046875后.03125。
Actor/Critic梯度有限，冻结SONIC不变；checkpoint `model_0/1/2.pt`、JSONL和TensorBoard已写入。
有限任务自然退出，未启动长训。

实际命令（上述named tmux内，console `logs/tmux/wm_teacher_f_complete_g1_20261113.log`）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PYTHONPATH=$PWD/rsl_rl
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
python scripts/rsl_rl/train.py \
  --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=64 --max_iterations=3 --headless --seed=42 --full-terrain \
  --max-motions=16 --buffer_steps=256 --replay_budget_gib=2 \
  --warmup_steps=64 --wm_only_iters=1 --utd=0.01 \
  --wm_window=4 --wm_updates=2 --wm_batch=8 --pi_batch=2 --horizon=4 \
  --motion_reload_interval=2 --checkpoint_every=1 \
  --run_name=teacher_f_wm_complete_g1_20261113
```

独立环境验收（4env16steps）权威报告
`logs/runtime_checks/world_model_teacher_f_training_features_v2.json`：
直接读回求解器mu误差0、mass误差0、solref误差5.96e-8，受控timeout/failure课程升降与
post-reward push边界通过，解析+GT interaction组合误差<1e-6，AE→WM拟合通过。
首版height对照失败揭示sensor view绕过native .data懒更新，已修复动态读取并加入回归；
初始`training_features_verified.log`失败记录保留，不将其当作通过报告。
当前schema为paper_baseline1_wm_policy_v4，旧v3 smoke不能替代这轮新的感知/DR联合验收。


### 2026-11-13：Teacher F WM 新进程 resume（GPU1，通过）

session `wm_teacher_f_resume_g1_20261113`，run
`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_resume_g1_20261113/`，PID180483（event filename）；
`supermimic`、显式GPU1/v9 train，task和全部训练配置同下方三轮runner命令。
named tmux启动后确认存活，诊断结束自然退出；GPU1释放、其他session保持。

命令仍为下条完整 `python scripts/rsl_rl/train.py --world-model` block，仅有以下更改：

```text
--max_iterations=4
--resume=logs/rsl_rl/world_model/teacher_f/teacher_f_wm_loop_v2_g1_20261113/model_1.pt
--run_name=teacher_f_wm_resume_g1_20261113
```

加载全部模块、四组optimizer、RNG、raw replay、schedule；从iteration2恢复，再完成2/3轮。
`--max_iterations`是包含已完成轮次的绝对目标。没有warmup重采；sim_steps最终400，
新 `model_3.pt` next_iteration=4。Adam step：AE4、WM8、Actor3、Critic60，
确认没有每轮或恢复时重建optimizer。iteration2发生真实motion reload，两个Actor更新均有有限梯度。

恢复物理环境重新Teacher RSI；保留旧replay内容和原reward/termination标签，
只切断最后continuation并分配更大的episode IDs，防止history/window跨接。
不是仿真状态精确恢复；也不声称恢复相同active motion subset或相同物理轨迹。
原run中Warmup阶段Actor optimizer为空；WM步数2/4/6；冻结官方SONIC逐tensor不变。
联合报告 `logs/runtime_checks/world_model_teacher_f_loop.json`，CPU回归59passed。
这些是有限诊断，正式WM-only默认仍500轮；未开长训，observation noise/DR/curriculum仍待接入。


### 2026-11-13：Teacher F WM 三轮 runner（GPU1，通过）

session `wm_teacher_f_loop_v2_g1_20261113`，run
`logs/rsl_rl/world_model/teacher_f/teacher_f_wm_loop_v2_g1_20261113/`；
Python PID178042（TensorBoard event），`supermimic`、`CUDA_VISIBLE_DEVICES=1`；
初始化输出cuda:0。named tmux启动成功，复核时有限3轮已经完成并自然退出，GPU1释放；
其他session保留。首次失败session及其layout修复见下一条，未覆盖。

scratch、官方冻结SONIC、v9/train（显式18,562条catalog/active4）；Teacher F原28项reward不变。
4env，warmup20，WM-only1（诊断覆盖，正式默认500），UTD .05（每轮20步），
buffer128/1GiB预算；WM window4/2updates/batch8、pi_batch2/horizon4；
collection residual探索噪声.1；reload每2轮、checkpoint每轮、seed42。

iteration0/1/2均完成：Actor更新False/True/True，reload False/False/True。
WM loss `6.04876/5.60976/9.17701`，真实仿真步数160/240/320（含warmup）；
第2轮新motion keys确实变化。保存 `model_0.pt`、`model_1.pt`、`model_2.pt`，
JSONL/TensorBoard逐轮写入，状态保留 `runner_state`（UTD余数、步数、reload计数）。
尚非收敛实验；observation noise、DR、terrain curriculum仍缺，未开长训。

实际命令（在该named tmux内；console `logs/tmux/wm_teacher_f_loop_v2_g1_20261113.log`）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PYTHONPATH=$PWD/rsl_rl
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
python scripts/rsl_rl/train.py \
  --world-model \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel \
  --num_envs=4 --max_iterations=3 --headless --seed=42 \
  --max-motions=4 --buffer_steps=128 --replay_budget_gib=1 \
  --warmup_steps=20 --wm_only_iters=1 --utd=0.05 \
  --wm_window=4 --wm_updates=2 --wm_batch=8 --pi_batch=2 --horizon=4 \
  --motion_reload_interval=2 --checkpoint_every=1 \
  --run_name=teacher_f_wm_loop_v2_g1_20261113
```


### 2026-11-13：Teacher F WM 多 iteration 接入诊断（初始化修复）

首次 session `wm_teacher_f_loop_g1_20261113`，GPU1，Python PID177003，`supermimic`；
`--world-model` task `Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel`，
scratch、官方冻结SONIC、v9/train active4、4env，目标3轮；warmup20、WM-only1、UTD.05、
WM window4/2updates/batch8、pi_batch2/horizon4、motion reload2、checkpoint每轮。
启动后原motion、场景、接触传感器均成功；runner在首次快照前读取尚未resolve的layout而退出，
未到iteration0，无checkpoint、无optimizer恢复。已将layout绑定移到adapter首次read之后。
session自然退出，没有杀进程；后续用新run/session重验，避免覆盖失败记录。


### 2026-11-13：Teacher F WM live MotionLib 单 iteration（GPU1，通过）

真实接入原 SONIC `MotionLibRobot`（v9/train catalog 18,562 条，诊断 active subset 4 条），
复用本项目 horizon RSI sampler、原 contact sidecar 和 `tracking_z` 重置噪声/几何。
Teacher F `Paper_baseline1EnvCfg` 28 项奖励保持不变（17 解析 +11 网络预测）。
本次没有使用导出的固定 frame0/mid-clip NPZ 作为训练参考。

- task：`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel-Smoke`。
- session：`wm_teacher_f_live_smoke_g1_20261113`；物理 GPU1；`supermimic`。
- run：`logs/rsl_rl/world_model/teacher_f_smoke/teacher_f_wm_live_smoke_g1_20261113/`。
- scratch；官方冻结 SONIC；无恢复/optimizer warm-start；4env ×20 real steps，AE1次、WM10次、imagined horizon4、critic5epoch/4minibatch；seed42。
- 已确认 named tmux、Python PID156034 分配 GPU1，`Learning iteration 0` 完成并自然退出，GPU1释放；其他 session 保持。
- AE `.03365773`，WM `1.75980186`，Actor `-.82184446`，Critic `1.13621509`；Actor grad norm `2.76781416`，first-action grad `.00653090`。
- `model_0.pt` 保存并回载全部模块、4组optimizer、RNG和raw replay；恢复计数1、动作误差0；冻结基座不变，WM/encoder梯度隔离通过。不声称恢复仿真状态。

实际命令（精确命名的 detached tmux 内；stdout 在 `logs/tmux/wm_teacher_f_live_smoke_g1_20261113.log`）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PYTHONPATH=$PWD/rsl_rl
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
python scripts/rsl_rl/train.py \
  --world-model-smoke \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel-Smoke \
  --num_envs=4 --max_iterations=1 --headless --seed=42 \
  --live-motion --max-motions=4 \
  --run_name=teacher_f_wm_live_smoke_g1_20261113
```

单 iteration 仍是架构验收，不是收敛结论。尚待多 iteration runner/warmup/reload、
原 observation noise、startup/interval domain randomization、terrain curriculum。
没有启动长训。缺失依赖已补入 `supermimic`：easydict1.14、loguru0.8.0、lxml6.1.3、
wandb0.31.0及其依赖；W&B在线日志禁用，未改动torch/Isaac版本。


### 2026-11-12：Teacher F WM 分支单 iteration smoke（GPU1，通过）

| 项目 | 记录 |
|---|---|
| 架构 / 环境语义 | world-model Base+Residual BPTT + TD(λ)；Teacher F `Paper_baseline1EnvCfg` 28 项原奖励，17 解析 + 11 预测 |
| task / session / GPU | `Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel-Smoke` / `wm_teacher_f_actor_smoke_g1_20261112` / GPU1 |
| run | `logs/rsl_rl/world_model/teacher_f_smoke/teacher_f_wm_actor_smoke_g1_20261112/` |
| 状态 / checkpoint | `Learning iteration 0` 完成，自然退出，GPU1释放；`model_0.pt`，恢复计数1 |
| Runtime / data | `supermimic` Conda；显式 v9/train motion lib；验证 fixture 来自原 `sonic` MotionLibRobot + 原 sidecar，frame0/mid-clip，非生产 sampler |
| scratch/resume | scratch；无 optimizer warm-start。末尾保存并回载四组 optimizer、全部模块、RNG 和 raw replay，验证动作误差0；不声称恢复物理仿真状态 |
| 规模 / 超参 | 4env ×20 real steps；AE更新1次、WM更新10次；imagined horizon4、critic5epoch/4minibatch；seed42、gamma .99、lambda .95、Adam LR2e-4（Actor betas .9/.95） |
| 冻结基座 | official `sonic_release`，由已有ONNX导出loader提取纯tensor；未使用Student/Teacher residual权重，也未解冻base |

这是训练架构接线诊断，不是策略质量或收敛结论。生产 motion sampler、reset/obs noise、
domain randomization、curriculum、多 iteration 标准 runner 尚未接通；不转成长训。
native 对外 joint order 显式复用 `G1_29DOF_JOINT_ORDER`，防止 importer SDK order
与原 SONIC articulation order 混淆。proprio history 与 G1 q/qd reference 保留原布局。

结果：AE loss `.04154085`、WM loss `1.9798402`、Actor loss `-1.3187028`、Critic loss
`.29862356`；Actor grad norm `2.5778518`（裁剪前）、first action grad norm
`.00659639`，均有限；frozen SONIC逐tensor不变，Actor有更新；WM/encoder梯度隔离通过。
报告 `smoke_report.json`；console `logs/tmux/wm_teacher_f_actor_smoke_g1_20261112.log`。

实际命令（在上述精确 named tmux session 内，未创建 `.sh` wrapper）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/home/S9064229/humanoid_oppo/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export UNITREE_RL_TASK_SCOPE=perceptive_sonic
export PYTHONPATH=$PWD/rsl_rl
export WARP_CACHE_PATH=$PWD/.cache/world_model_native_scene/warp
export MPLCONFIGDIR=$PWD/.cache/world_model_native_scene/matplotlib
python scripts/rsl_rl/train.py \
  --world-model-smoke \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel-Smoke \
  --num_envs=4 --max_iterations=1 --headless --seed=42 \
  --run_name=teacher_f_wm_actor_smoke_g1_20261112
```

### 2026-11-09：main保留实验重构及工程smoke验收

仅整理代码与兼容入口，未重开长训。旧KB/R2–R5、TCRS修复、RSSM等实现移除，
Teacher场景／观测／奖励和agent配置扁平化；Paper F改为显式Python配置，取消运行时JSON spec。
SuperMimic经用户确认继续归档在`wm`，原logs和权重不删除。
详见保留范围及验收（归档路径 `main_retained_experiments.md`）。

18个任务的训练、测评、录制和runner配置逐项对照，仅4个Student默认标签路径字段
改为保留的Teacher F m28500；其余一致。12个残差checkpoint严格加载，含Student查询案例共
13组／78个输出张量与重构前逐元素相等。NoHRef+ActionDynamics、FiLM、盲视checkpoint
与新smoke checkpoint的state key顺序／shape／dtype、优化器分组尺寸均一致。
Teacher F跑完2回合full-clip，FiLM与NoHRef+ActionDynamics各完成2env×64步完整指标测评。
CPU回归353 PASS；未重新跑全量正式benchmark。

三条scratch smoke均为32env、1iter，seed42，完成iteration0并保存model_0.pt：

| 条件 | session / GPU | run |
|---|---|---|
| NoHRef+ActionDynamics | `main_refactor_actiondyn_smoke_g2_20261109` / GPU2 | `logs/rsl_rl/diagnostics/main_refactor_20261109/2026-11-09_16-52-52_main_refactor_actiondyn_acceptance` |
| Decoder FiLM | `main_refactor_ft_train_g3_20261109` / GPU3 | `logs/rsl_rl/diagnostics/main_refactor_20261109/2026-11-09_16-54-40_main_refactor_film_acceptance` |
| 盲视原生plane | `main_refactor_blind_smoke_g4_20261109` / GPU4 | `logs/rsl_rl/diagnostics/main_refactor_20261109/2026-11-09_16-55-45_main_refactor_blind_acceptance` |

Teacher两项使用v9/train、load4motion，smoke地形暂设2行／7列；盲视保持原生无限plane，
无地形课程。独立命令经`sonic`环境、显式`CUDA_VISIBLE_DEVICES`和motion lib启动，
共有overrides为`--num_envs=32 --max_iterations=1 --headless --seed=42`和
`agent.experiment_name=diagnostics/main_refactor_20261109`；两个Teacher额外设置
`env.commands.motion.max_num_load_motions=4`、`terrain_generator.num_rows=2`、`num_cols=7`。
无resume、无optimizer恢复；smoke目录与原run隔离。验收报告与完整控制台日志：
`logs/diagnostics/main_refactor_20261109/acceptance_summary.json`及同目录`*_train.log`。


### 2026-11-05：SuperMimic世界模型研究停止并封存到wm分支

按用户要求停止`sm_hm_nohref_long_g01_20261104`（GPU0/1，PID312160/312161）。
最后记录iteration14691；最后完整checkpoint为`model_14499.pt`（恢复迭代计数14500），未保存的后续更新不伪造恢复。
模型与TB日志保留原目录；其他PPO训练未操作。相关代码、配置、测试与研究记录归档到`wm`分支，
当前主线进入最终收尾，停止继续扩展世界模型研究，不自动恢复或新开训练。
实验目录：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-11-04_00-19-51_supermimic_hm_nohref_fterrain_v9_env4096_motion4096_netbf16_h32_pib4096_nomicro_substepclockfix_dist2_g0g1`。

### 2026-11-03：Teacher F NoHRef + ActionDynamics 预测分支 scratch（GPU6/7，运行中）

以`2026-11-02_20-31-50_paper_baseline1_f_nohref_only_v9_Fterrain_env8192_motion4096_28500_scratch_g45`为直接对照，新增独立task
`Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoHRef-ActionDynamics`。
Actor仍为`ctx_a_proprio`三路输入、原FootQ/冻结SONIC/残差控制；只在网络和PPO中启用既有ActionDynamics预测分支与辅助loss，并为监督增加只读的`foot_future_path_height`（含物理状态）及`proprio_velocity_target`观测组。
**未加入anchor角速度奖励**；train/eval/record均继承冻结Teacher F的28项reward、旧F地形、课程与其余控制设置。
与GPU4/5 NoHRef run的实际配置快照核对：28项reward权重、地形和课程完全一致，`trunk_input=ctx_a_proprio`，GroupedGAE奖励列表一致；Policy差异仅预测字段，PPO差异仅预测系数与随类型带入的零系数平滑字段。两组run均从零训练，seed42/43、v9/train、双rank各8192 env/4096 motion、20s回合、28500更新。

GPU6上64 env×2 iter smoke完成，预测梯度非零、无训练异常；CPU配置合同测试2 PASS。
正式session=`paper_f_nohref_actiondyn_scratch28500_g67_20261103`，实体run=
`2026-11-03_14-54-41_paper_baseline1_f_nohref_actiondyn_v9_Fterrain_env8192_motion4096_28500_scratch_g67`，
stdout=启动日志（归档路径 `../logs/launch/paper_f_nohref_actiondyn_scratch28500_g67_20261103.log`）。
双rank进入iteration 0并至少推进至3/28500；GPU6/7约39.9/37.1GiB；GPU2/3 FT-UW与GPU4/5 NoHRef继续运行。

```bash
export CUDA_VISIBLE_DEVICES=6,7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoHRef-ActionDynamics \
  --num_envs=8192 --max_iterations=28500 --seed=42 --headless \
  --run_name=paper_baseline1_f_nohref_actiondyn_v9_Fterrain_env8192_motion4096_28500_scratch_g67 \
  --logger=tensorboard agent.resume=false agent.resume_load_optimizer=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-11-02：Teacher F 目标的 NoHRef 单变量 scratch（GPU4/5，运行中）

按用户要求停止ActionDynamics+AnchorAngVel的NoHRef续训，改用独立task
`Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoHRef`。
train/eval/record环境均直接复用冻结的`Paper_baseline1` Teacher F配置；
Runner直接继承F的FootQ、冻结SONIC、Actor-L、奖励分组与PPO超参，
仅`policy.trunk_input: h_ctx_a_proprio → ctx_a_proprio`，移除残差网络对
`h_ref`的直接投影。SONIC本身仍使用参考运动生成`a_SONIC`。
不加入ActionDynamics预测头、anchor角速度奖励或其它新奖励。
这是**配置/训练目标上的单变量**；历史F m28500来自E→F续训，
本实验从scratch，因此与该历史checkpoint比较仍包含训练起点差异。

取消旧续训的session=`paper_f_actiondyn_nohref_resume17749_g45_20261102`，
最后保存`model_18000.pt`，未作正式结果；GPU4/5释放后重新开训。
新session=`paper_f_nohref_only_scratch28500_g45_20261102`；实体run=
`2026-11-02_20-31-50_paper_baseline1_f_nohref_only_v9_Fterrain_env8192_motion4096_28500_scratch_g45`；
stdout=启动日志（归档路径 `../logs/launch/paper_f_nohref_only_scratch28500_g45_20261102.log`）。
v9/train、family off、seed42/43、双rank各8192环境/4096 motion、20s回合，
`resume=false`、`resume_load_optimizer=false`、预算28500更新。
CPU F配置测试8 PASS；GPU4上64环境×2iter smoke通过。
该smoke实际dump的28个活动reward及权重与冻结F spec完全一致，
policy/algorithm标量除`trunk_input`外无差异；checkpoint Actor第一层
`(2048,768)`，无`h_proj`或预测头参数。
正式训练双rank均进入iteration0并推进到至少3/28500，
GPU4/5约35.5/32.8GiB；GPU1盲视策略、GPU2/3 FT-UW和GPU6/7旧FT未受影响。

启动命令关键项：

```bash
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoHRef \
  --num_envs=8192 --max_iterations=28500 --seed=42 --headless \
  --run_name=paper_baseline1_f_nohref_only_v9_Fterrain_env8192_motion4096_28500_scratch_g45 \
  --logger=tensorboard agent.resume=false agent.resume_load_optimizer=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-11-02：修复Upper-body/Waist约束的Decoder FiLM FT scratch（GPU2/3，运行中）

用户指定重新从头训练FT。task仍为
`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-DecoderFineTune-F`，
与2026-10-31的Decoder FiLM F-scratch对照保持同一F奖励、地形/课程、网络、
优化配置、v9/train动作库、seed42/43、双rank各8192环境/4096 motion和28500更新。
唯一训练语义修复是把原有`upper_waist_residual_magnitude_coef=0.01`真正接入
`absolute_a`：在Isaac策略顺序的3个腰关节和14个上肢关节上，惩罚
`mean((a_cmd_mean-stopgrad(a_SONIC_original))²)`；flat identity仍为0.03。
从官方SONIC初始化，`resume=false`、`resume_load_optimizer=false`，不继承旧FT权重或优化器。
session=`paper_decoderfilm_uwscratch_g23_20261102`；实体run=
`2026-11-02_19-29-29_paper_baseline1_decoderfilm_F_upperwaist001_s42_28500_scratch_env8192_motion4096_g23`；
stdout=启动日志（归档路径 `../logs/launch/paper_decoderfilm_uwscratch_g23_20261102.log`）。
启动命令复用本日志2026-10-31的F-scratch块，只将GPU改为`2,3`、run_name改为上述名称，
显式`--seed=42 agent.resume=false agent.resume_load_optimizer=false`；
保留`--distributed --distributed_motion_shard --num_envs=8192 --max_iterations=28500`、
`env.commands.motion.max_num_load_motions=4096`、20s回合、v9/train、family off和无adaptive sampling。
双rank完成iteration 0并推进至11；GPU2/3约36.8/34.0GiB，GPU6/7旧FT仍运行。
TB原始`Loss/upper_waist_residual_magnitude`在iter0为`3.62e-6`、iter10约`3.09e-5`，
证明新分支有非零训练信号；控制台仅显示四位小数的`0.0000`不代表关闭。

### 2026-11-02：ActionDynamics NoHRef 从m17749热续训（GPU4/5，已停）

按用户要求恢复本日志2026-10-31停止的NoHRef单变量消融，
task=`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel-NoHRef`。
父run=`2026-10-31_17-57-17_paper_f_actiondyn_anchorangvel_nohref_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g2g3`；
`--resume --load_run=<父run> --checkpoint=model_17749.pt`，
`agent.resume_load_optimizer=true`，Actor LR显式与checkpoint对齐为`2.2500002160086296e-5`。
追加`--max_iterations=10751`，由保存的iter17749对齐原定总目标28500；
其余task、奖励、地形/课程、网络、seed42/43、双rank各8192环境/4096 motion、
v9/train、20s回合、family off和无adaptive sampling均沿用父run。
session=`paper_f_actiondyn_nohref_resume17749_g45_20261102`；实体run=
`2026-11-02_19-30-31_paper_f_actiondyn_anchorangvel_nohref_v9_Fterrain_noeasy_resume17749_to28500_env8192_motion4096_g45`；
stdout=启动日志（归档路径 `../logs/launch/paper_f_actiondyn_nohref_resume17749_g45_20261102.log`）。
双rank均报告加载指定checkpoint和`resume_load_optimizer=True`，
训练从iteration17749连续推进至17754/28500；GPU4/5约40.0/37.2GiB。
随后用户要求换成F奖励、无预测头和无角速度跟踪的严格配置消融；
已通过精确session停止，最后保存`model_18000.pt`，不再续训此路线。

### 2026-11-02：FT 上肢/腰部动作偏差约束接通（仅代码，未重启训练）

审计发现 Decoder FiLM FT 的 agent 配置虽保留 `upper_waist_residual_magnitude_coef=0.01`，
但 PPO 索引解析此前只接受 `residual_mode=delta_a`；FT 使用 `absolute_a`，
故该项实际返回零，TB `Loss/upper_waist_residual_magnitude` 一直为0。
现让 `absolute_a` 使用与 flat identity 相同的动作差
`delta=a_cmd_mean-stopgrad(a_SONIC_original)`，按 Isaac/G1 策略29关节顺序
严格校验并选择3个腰关节与14个肩/肘/腕关节，复用现有
`mean(delta_upper_waist²)` 损失及原0.01系数；腿部维度不进入该项。
`delta_a` 原路径、flat identity、环境奖励及网络结构未改。
`tests/test_paper_decoder_finetune.py` 5 PASS、
`tests/test_perceptive_sonic_joint_residual.py` 12 PASS；验证顺序错误会报错，
且该项梯度只流向选中维度。
**运行中的** `paper_decoderfilm_Fscratch_g67_20261031` 进程未停止或重启，
因此其当前及随后在该进程中保存的checkpoint仍按旧代码训练，
不应称为已加入此约束。新代码只对后续新启动的训练进程生效。

### 2026-10-31：ActionDynamics + Anchor AngVel 移除直接 h_ref 的单变量消融（GPU2/3，已停止）

参考 run：
`2026-10-28_18-07-21_paper_f_actiondyn_anchorangvel_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g4g5`。
新 task=`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel-NoHRef`。
唯一结构变量：移除残差网络直接使用的 `h_ref` 及其投影分支，
pre-trunk 从四路1024D变为 `[terrain_ctx; a_SONIC; proprio]` 三路768D；
Actor-L仍为2048→1024→1024→29，动作条件预测头输入从1053D改为797D，输出仍280D。
冻结SONIC仍编码/量化/解码产生 `a_SONIC`；奖励、地形、课程、辅助损失系数及优化设置沿用参考task。
CPU相关回归59 PASS；扩展检查另有原有future-path配置断言遗漏
`next_contact_transition_weight`（未修改该断言或训练数值）。

按用户指定GPU2/3，Conda=`sonic`，DDP双rank各8192env/4096 motion，seed42/43，
v9/train、family off、分布式motion shard，20s回合、28500更新。
scratch，`resume=false`，不加载训练checkpoint或optimizer state（冻结官方SONIC权重照常加载）。
session=`paper_f_actiondyn_nohref_scratch28500_g23_20261031`；
run_name=`paper_f_actiondyn_anchorangvel_nohref_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g2g3`。
stdout=启动日志（归档路径 `../logs/launch/paper_f_actiondyn_nohref_scratch28500_g23_20261031.log`）。
启动验收通过：双rank已完成iteration 0，日志继续推进至iteration 2；
首轮KL=.0061、mean reward=1.41，iteration 2 KL=.0062、mean reward=8.87。
实际run=`2026-10-31_17-57-17_paper_f_actiondyn_anchorangvel_nohref_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g2g3`。
GPU2/3显存约39.0/36.2GiB，rank PID=292752/292753；tmux存活。
2026-11-02按用户要求通过精确会话名停止此训练，为后续FT系列消融释放GPU2/3；
最后保存的checkpoint为`model_17749.pt`，未训练至28500，尚未据此作正式测评结论。
停止后核对GPU2/3显存分别约7/6MiB，GPU6/7的Decoder FiLM训练会话仍在。
`model_0.pt`中Actor首层权重=(2048,768)，动作条件预测首层=(2048,797)，没有`h_proj`参数。
`params/env.yaml`与参考run逐字段完全一致；参考`agent.yaml`中已有的policy/algorithm字段
除`trunk_input`外完全一致；新版本额外序列化的`foot_terrain_fusion=cross_attention`、
`foot_terrain_mlp_hidden_dim=128`及decoder/FiLM LR倍率1.0均为默认值，不启用额外结构。
启动前GPU2/3空闲；验收时GPU4/5参考ActionDynamics（548165/548166）与
GPU6/7 Decoder FiLM（181977/181978）训练仍保持运行。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=2,3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel-NoHRef \
  --num_envs=8192 --max_iterations=28500 --seed=42 --headless \
  --run_name=paper_f_actiondyn_anchorangvel_nohref_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g2g3 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-31：FootQ FiLM 解码器微调，完整F目标scratch长训（GPU6/7，运行中）

按用户确认的Geometry-Conditioned Decoder Fine-tuning方案，使用独立task
`Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-DecoderFineTune-F`。
F奖励、旧地形/课程、v9/train动作库、双rank各8192环境/4096 motion、seed42、20s训练回合、
28,500次更新均与论文F对照目标对应；**从官方SONIC初始化，resume=false**，
不继承此前取消的E→F训练或任何smoke checkpoint。
SONIC编码器/FSQ及固定参考副本冻结；高程CNN/FootQ、零初始化FiLM及原始`g1_dyn`解码器参与PPO。
FiLM注入在`g1_dyn`最后一个512D hidden SiLU之后，原始994D解码器输入/权重保持不变。

PPO主干沿用F的24步、5 epochs/4 minibatches、clip .2、γ .99、GAE λ .95、
目标KL .01、critic LR `1e-3`、entropy `.0015`、grad norm 1.0；
结合GRAIL的actor初始LR与历史F实际续训LR，actor起始`2e-5`、自适应范围`1e-5–5e-5`。
新FiLM组为actor LR的0.10倍（初始`2e-6`），SONIC解码器组为0.05倍（初始`1e-6`）。
没有照搬GRAIL的entropy `.01`或grad norm `.1`，以免给结构对照同时引入额外目标变化。

验收顺序：CPU相关20 PASS；官方SONIC真实`g1_dyn`的零FiLM输出逐元素相同（max差0）；
单GPU32env×2iter确认task/奖励/加载链路；双GPU各8192env×10iter首次把FiLM与Actor同LR，
首轮KL `.1919`、clip fraction `.5812`；单独把FiLM LR降至actor的0.1倍后，
首轮KL `.0195`、clip fraction `.2076`，其后9轮KL约`.0086–.0153`，
回报约`1.28→31.63`、flat identity有限。
末checkpoint的优化器组为`actor/actor_film/actor_decoder/critic`，
原始`g1_dyn`首层输入仍994D，冻结SONIC编码参数未改变，trainable decoder与FiLM已更新，
模型状态无非有限张量。

正式session=`paper_decoderfilm_Fscratch_g67_20261031`；
run=`2026-10-31_01-18-56_paper_baseline1_decoderfilm_Fscratch_s42_28500_env8192_motion4096_g67_20261031`；
控制台见正式启动日志（归档路径 `../logs/launch/paper_baseline1_decoderfilm_Fscratch_g67_20261031.log`）。
已核对`agent.yaml`中的`resume=false`、`architecture=intent_decoder_footq_film`、
两个LR倍率和28500次更新，以及`env.yaml`的8192环境、20s回合与swept奖励。
首轮已进入`Learning iteration 0/28500`，KL `.0195`、flat identity `.0001`；
GPU6/7显存约36.8/34.0GiB，未影响GPU4/5训练或GPU0–3评测。

启动命令（Conda `sonic`，session内显式设置CUDA与motion库）：

```bash
export CUDA_VISIBLE_DEVICES=6,7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-DecoderFineTune-F \
  --num_envs=8192 --max_iterations=28500 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=paper_baseline1_decoderfilm_Fscratch_s42_28500_env8192_motion4096_g67_20261031 \
  --logger=tensorboard env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  agent.resume_load_optimizer=false
```

### 2026-10-31：直接解码器对照改为最后hidden层零初始化FiLM（仅代码，未训练）

用户指出先前1024D拼接至`g1_dyn`首层会改变预训练Decoder输入接口，要求改为
Geometry-Conditioned Decoder Fine-tuning。F-scratch仍**未启动**，GPU6/7空闲。
独立`intent_decoder_footq_film`架构复用F的16×16高度图空间CNN、16×64 tokens、
左右脚历史共享Foot Query、双脚Cross-Attention与门控融合，得到256D地形上下文`c_t`。
冻结SONIC motion encoder/FSQ；保留原始`g1_dyn`的994D输入、全部原始层宽与官方权重，
只在最后一个512D hidden SiLU之后、最终29D线性输出之前加入
`(1+γ(c_t))*h+β(c_t)`；FiLM仿射权重和偏置严格零初始化。
可训练项为高度CNN、FootQ/门控、FiLM与SONIC `g1_dyn`原权重，
另一份固定SONIC副本持续提供`a_SONIC`作为正则零点。
因此初始均值动作与原始SONIC一致，且不走关节动作空间残差叠加。
F-scratch task仍为`...-PaperBaseline1-DecoderFineTune-F`，当前配置默认28500更新、无resume；
正式训练未启动。早先E→F烟测使用的`intent_decoder_footq`输入拼接架构仅保留历史复现，不作为新对照。

CPU合同测试4 PASS；用官方SONIC checkpoint的真实13层`g1_dyn`权重独立核对：
FiLM零初始化时同一输入的29D输出逐元素完全相等（max abs diff=0），
调制权重改为非零后输出发生变化。GPU场景/优化器验收和PPO超参选择仍待完成。

### 2026-10-31：解码器微调计划更正（F scratch 尚未启动）

用户取消E→F两阶段方案，要求从官方SONIC直接以完整F配置scratch训练。
已按精确session名停止`paper_decoder_ft_EF_g67_20261031`；
旧Stage E仅运行至约iteration 41，checkpoint和优化器**不会**作为新实验初始化。
GPU6/7确认空闲。`PaperBaseline1DecoderFineTuneFRunnerCfg`已改为默认
`resume=False`、`max_iterations=28500`，但**没有启动新的F-scratch训练**。
用户随后要求先审核PPO超参并对照GRAIL论文，因此启动保持暂停；
下节E→F启动记录仅保留为已取消方案的历史审计，不是当前正在运行的任务。

PPO审核：GRAIL附录报告actor LR `2e-5`、critic LR `1e-3`、目标KL `0.01`、
`gamma=.99`、`lambda=.95`、clip `.2`、entropy `.01`、5 epochs/4 minibatches；
其发布的scene terrain-tracking配置将rollout设24步、最大梯度范数设`.1`。
Paper baseline 1已有相同的critic LR、目标KL、gamma/lambda、clip、24步、5/4，
但actor LR为`1e-4`、entropy为`.0015`、最大梯度范数为`1.0`。
历史F的实际optimizer从E `model_22249.pt`继承actor LR `3.375e-5`，
到F `model_28500.pt`降至约`1e-5`；因此dump中的`1e-4`不是F续训起始实值。
解码器同LR smoke在真实规模首轮KL `258.58`、clip fraction `.95`；
decoder LR单设Actor的`.01`倍后，首轮KL `.0645`、后续约`.007–.014`。
该10iter smoke的末checkpoint自适应actor LR已升至`2e-4`，
decoder为`2e-6`，显示长期训练还需监控LR是否持续贴近上限。
GRAIL的scene-aware方法还训练motion encoder/FSQ并使用重建损失，
当前对照仅解冻SONIC G1 decoder、无该重建头，故不能称GRAIL复现。
主对照应优先保持F的entropy、梯度裁剪、回报和采样预算；
actor初始LR可考虑GRAIL的`2e-5`（比F dump的`1e-4`更接近F实际续训LR），
同时用decoder倍率维持已验收的约`1e-6`初始有效LR，并先做同规模短训。
若照搬GRAIL的entropy/梯度裁剪或加入重建损失，应作为另一配置，
不能把其超参和目标差异并入单一结构比较。未得到最终超参决定前不启动F-scratch。

### 2026-10-31：已取消的E→F解码器微调方案（历史摘要）

早期曾测试在`g1_dyn`首层拼接1024D融合特征的绝对动作解码器路径。
同学习率的正式规模10iter smoke出现KL 258.58、clip fraction 0.95；
把解码器初始有效学习率降至约`1e-6`后，后续KL约0.007–0.014。
随后开启E→F两阶段正式训练，但用户改为**完整F奖励直接scratch**，
已在约iteration 41按精确session停止，未启动第二阶段。
用户进一步将首层拼接改为最后hidden层的零初始化FiLM；
当前有效训练仅为上方的FiLM F-scratch run。
根据本次日志清理指示，以上取消方案与所有10-31 smoke的run目录和对应启动控制台已删除，
只在此保留必要的失败模式与设计决策摘要；不可再以删除的checkpoint作评测来源。

### 2026-10-29：原始冻结SONIC（29关节残差全零）v8n8正式测评启动

论文第一版新增必要的无地形残差对照。使用Teacher F `model_28500.pt`作为**相同冻结SONIC权重、G1参考/本体观测及动作映射的载体**，评测任务为`Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1`。
评测入口复用`eval_cross_attn.py --_worker_mode normal`及其`--zero_residual_joints`推理干预；
将`G1_29DOF_JOINT_ORDER`的**全部29个**名称明确列出，在每步Actor均值推理之后、环境执行之前，把所有归一化关节目标恢复到同一步的`a_sonic`。因此Teacher网络可被计算，但其残差不进入机器人，执行动作是原始SONIC基础动作；没有调零高度图或更换motion指令。只用确定性策略，不采样PPO Gaussian残差。

固定池为`v8n8_test_unseen_seed42`原schedule SHA256 `95349050…d18394`，20,758回合/6批、每回合最多300步；unseen旧地形、G1编码器、family off、FULL_METRICS=1，保留与Teacher F/Student同版Sidecar、晃动、落脚力、跟踪指标。输出目录：
`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-14_17-35-53_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_actorscale2048_1024_1024_env8192_motion4096_dist2_g0g1/evals/v8n8_m28500_frozen_sonic_zero_residual_metricsv4_20261029/`。
协议及29关节列表见该目录`protocol.json`；session=`paper_frozen_sonic_v8n8_m28500_metricsv4_g0_20261029`，GPU0、独立TMPDIR。批次顺序6→1→2→3→4→5：先用278集小批验证接口，其余每批4096集；每批按manifest完整行校验后，自动合并`merged/`。GPU4/5 ActionDynamics训练及GPU6/7 WM训练未操作。

完成验收：六批全部完成、按原schedule合并20,758回合。逐回合`policy_action=deterministic_mean_residual_ablation`、`zero_residual_joints`长度29、`mean_joint_offset_from_sonic_l2=0.0`；合并后`mean_delta_a_norm=0.0`，Sidecar覆盖率1.0，五组指标协议与Teacher F/Student `metricsv4`逐项一致。源schedule SHA也一致。原始SONIC成功率63.11%、硬失败34.41%，相应Teacher F为91.31%/3.55%，Student为91.47%/3.51%。平地原始SONIC仍达96.24%，但inverse pyramid stairs仅10.35%（F 89.99%），随机网格32.32%（F 92.14%）。逐回合schedule身份/29关节零偏移及12,494个三者共同成功回合的MPJPE-L审计存于本eval目录`analysis/paired_teacher_student_audit.json`，脚本`analyze_paper_baseline1_frozen_sonic.py`。完整通行、接触、晃动与限制分析已写入`docs/paper_baseline1_teacher_f_student_m29999_detailed.md`第10.11节。

### 2026-10-29：Paper F无三项Sidecar cost，m28499同版正式测评

GPU2/3已空闲，冻结已完成的scratch run
`2026-10-26_15-17-42_paper_baseline1_f_no3sidecar_actorl_legacy33_noeasy_v9_env8192_motion4096_28500_scratch_g2g3/model_28499.pt`。
使用独立task `Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSidecarCosts`，
复用Teacher F/Student m29999已完成的`metricsv4`固定schedule：v8n8 20,758集/6批、
v9 slow 4,096集/4批，unseen旧地形、确定性均值、FULL_METRICS=1、G1编码器、family off。
各批分别在新Isaac进程运行，独立TMPDIR；不覆盖旧测评，不更新checkpoint。

| suite | GPU | tmux | 输出目录 |
|---|---:|---|---|
| v8n8 | 2 | `paper_no3_m28499_v8n8_metricsv4_g2_20261029` | `evals/v8n8_m28499_no3sidecar_stability_landing_metricsv4_20261029` |
| v9 slow | 3 | `paper_no3_m28499_slowv9_metricsv4_g3_20261029` | `evals/slowv9_m28499_no3sidecar_stability_landing_metricsv4_20261029` |

完成验收：v8n8六批20,758回合、slow四批4,096回合均合并完成，Sidecar诊断覆盖率100%，
与新版F/Student的五组指标协议字典及各自schedule SHA一致。为缩短v8n8等待，独立批次5/6
分别在空闲GPU0/1运行，校验4096/278行完整后主会话自动跳过；第4批仍只由原GPU2执行，
无目录竞争。GPU4/5的F奖励ActionDynamics和GPU6/7的WM训练未操作。

同版F vs 无三项：v8n8成功率91.31→91.12%、硬失败3.55→3.79%；slow成功率75.12→73.56%、
硬失败1.68→2.20%。无三项踢碰/有效回合略低（v8n8 1.296→1.268；slow 1.198→1.101），
但额外落脚/已观察参考区间增多（.0984→.1077；.1669→.1820），碎裂区间与时序误差也升高，
完整参考接触时长覆盖率下降（92.11→91.25%；91.04→89.93%）。
落脚支撑/滑移/首帧落地力接近，基座频段晃动没有一致优势；不能只凭少踢碰宣布收益。
F历史经E续训、此run从零scratch，训练路径混杂，不把差异严格归因于三项cost。
详细六策略表、Student对照、地形分桶及原始summary链接见
`docs/paper_baseline1_teacher_f_student_m29999_detailed.md`第10.10节。

### 2026-10-29：补齐旧版完整适用TB指标，原目录resume m2999

按用户指令精确停止`pecp_wm_hm_env4096_motion4096_bf16_fixed_g67_20261029`，其他GPU2/3、4/5训练未操作。
最后落盘checkpoint为m2999；停止时指标已到3151，3000–3151未保存模型更新需回退，未伪造恢复。
历史args、initial sync、完整旧JSONL及原始TB压缩备份保存于当前run的
`provenance/tb_logging_resume_20261029_102851/`，原始event文件保留；JSONL当前有效分支截至2999，
SummaryWriter purge_step=3000使TB隐藏回退分支的尾段，旧有效曲线保持。

新增`rsl_rl/rsl_rl/runners/supermimic_logging.py`，恢复旧RSL-RL同名适用图表：
- Train/mean_episode_length（控制步）、mean_episode_length_s、mean_reward（完整回合累计回报）、time轴。
- Episode_Reward 29项：每个真实完成episode的累计加权term / 实际存活秒数；MaxNorm保留旧max20s分母。
- Episode_Termination原5项＋numerical_failure；回合终止flags在自动reset前捕获，不读reset后的错误状态。
- 原生extras.log的Metrics/motion等，Curriculum/terrain_levels，Perf采样/学习/重载耗时与真实全局FPS。
- 复用原Teacher Runner的Reward/Event、Terrain分桶、Authority及Waist诊断函数，不创建PPO或教师模型。
- 固定探索噪声的Policy/mean_noise_std及std组/关节图表；Diagnostics/exploration_std_is_learned=0，
  不伪造learned std_param、KL、entropy、PPO surrogate或已移除预测分支的loss。
- 值函数诊断记录原Optimizer同名return统计、target std和prefit explained variance，目标为当前imagined lambda return。
所有新增值诊断均detach/no_grad，不改变loss/optimizer；原SuperMimic/*保留。
回合reward/length沿用每rank最近100个完成回合，DDP按实际样本数池化；重载强制reset不计作自然完成。
分项奖励/终止按本次日志间隔的真实完成回合聚合；没有新结束回合时不重复使用Native extras中旧log。
非有限诊断标签跳过并单独计数，不污染TB；原学习数据隔离/finite保护和Warp缓存交接修复保留。

验证：47项相关回归通过；新增值诊断后针对logging/DDP/微分batch等价性的6项复验通过。
真实MuJoCo-Warp 2步超时验证通过：mean_episode_length=2、mean_episode_length_s=.04、timeout=1，
分项奖励、运动跟踪、诊断共137标量（plane fixture），原奖励/FK/WM测试同时通过；结果在
`logs/runtime_checks/supermimic_tb_logging_native.json`。
正式恢复后实测TB新增254条标量，含29项奖励＋29项MaxNorm、6项终止、12项运动指标、
Reward 23、Authority 47、Waist 11、std 36、Perf 5、Optimization 6及Train 7，具体随有效事件可增加。
记录=`logs/runtime_checks/supermimic_fulltb_resume_verified.json`。

Session=`pecp_wm_hm_env4096_motion4096_bf16_fulltb_g67_20261029`，GPU6/7双rank各4096env/4096motion，
sonic_supermimic、v9/train分片、family off、seed42/43、仅网络BF16、Actor4096/H32/micro0、WM2048×3/window8/10×2048、
Critic5×4、UTD.4、LR2e-4/cosine250000、warmup/replay64、motion6000控制步/interval0、save500、总预算320000不变。
完整恢复m2999模型、normalizer、3个optimizer及各rank RNG；仿真/replay与episode统计窗口按常规resume重新建立。
原run目录不变：`2026-10-29_02-41-04_supermimic_hm_fterrain_v9_env4096_motion4096_netbf16_h32_pib4096_nomicro_safetyfix_dist2_g6g7_resume619`。
stdout=`logs/tmux/pecp_wm_hm_env4096_motion4096_bf16_fulltb_g67_20261029.log`。
启动：命名tmux中多行`python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py --world-model`，
保留上述正式参数，显式CUDA_VISIBLE_DEVICES=6,7、PERCEPTIVE_SONIC_MOTION_LIBS为v9/train，
`--resume <当前run>/model_2999.pt --log-dir <当前run> --run_name supermimic_hm_fulltb_resume2999_g6g7`。
启动验收：两rank PID581764/581765与session正常，已完成恢复首轮3000并推进到3008，所有训练指标有限；
TB实测Train/mean_episode_length、分项奖励、终止、课程、跟踪、Authority、std与explained_variance均有新数据。
其他4个原训练PID仍存活，未操作。历史缺失的episode数据不回填，不等待长训结束。


### 2026-10-28：Paper F 目标严格复刻 + Anchor AngVel + ActionDynamics scratch

按用户实机视频反馈，精确停止 `paper_actiondyn_Fterrain_scratch28500_g45_20261026`；
其训练目录、checkpoint 与视频证据保留。GPU2/3 的 NoSidecarCosts 训练未操作。
此前 OneSided 目标包在参考双脚支撑时仍出现持续左右轻微抬腿，因此此轮**不沿用**
OneSided/frag12/contact transition5/soft landing/Rate010/两帧 swept 等目标改动。

新独立任务 `Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel`：
从冻结的 `paper_baseline1_spec.json` 恢复 Teacher F 的 28 项活动 reward、旧 33 列地形、
原课程、无 easy25、Actor-L/FootQ、冻结 SONIC、本体与参考输入、控制和优化数值。
F 的 `action_rate_l2=-0.05`、四帧 swept(+2, target 0.02m)、三项 Sidecar 约束
以及正向支撑与 unsupported touchdown 均保留。**唯一新增的 reward** 为
`track_sonic_anchor_ang_vel`：骨盆 xyz 角速度相对参考的 Gaussian 跟踪，
`std=1, maha_coef=1, weight=+1`（与 F 线速度跟踪权重一致），列入 style/foothold GAE。
网络增加 ActionDynamics 1053→280 的动作条件预测与既有当前速度辅助估计，
预测目标只在训练观测组使用；Actor-L 动作主干输入不变。
预测辅助系数沿用普通 ActionDynamics：path height .5、next sole1、
next contact1、next height scan .2、当前速度1、下一步足位移1、下一步基座速度变化1，
`next_contact_transition_weight=1`，不使用 OneSided 的5。
除这一新增 reward 与辅助预测网络/损失及必要标签外，配置以 F 冻结快照为准。
本轮是 scratch（不加载 F 或前一支路 checkpoint/optimizer）；
因此与历史 E→F 续训路径不同，结果不是严格的双因素因果消融。

Session=`paper_f_actiondyn_angvel_scratch28500_g45_20261028`；GPU4/5，
双rank各8192 env/4096 motion；v9/train，seed42/43，28500更新；
stdout=`logs/launch/paper_f_actiondyn_angvel_scratch28500_g45_20261028.log`。
配置与 Python 语法核查通过；实体run为
`2026-10-28_18-07-21_paper_f_actiondyn_anchorangvel_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g4g5`。
双rank均完成 iteration 0 并继续更新，GPU4/5 分别约40/37GiB；模型日志打印29维动作及
足位移/基座速度变化预测与 persistence baseline。实际 env dump 对 F 冻结spec的全部 reward
权重逐项一致，唯一新增活动项为 `track_sonic_anchor_ang_vel=+1`；
`soft_landing=null`，`action_rate_l2=-0.05`，三个 Sidecar cost 均在。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel \
  --num_envs=8192 --max_iterations=28500 --seed=42 --headless \
  --run_name=paper_f_actiondyn_anchorangvel_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g4g5 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-28：正式基线 Teacher F m28500 新版指标重测

冻结 Teacher F `model_28500.pt`；task=`Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1`。
v8n8 20,758 集/6批在 GPU6，session=`paper_f_v8n8_metricsv4_g6_20261028`，
输出 `evals/v8n8_m28500_teacherf_sidecar_stability_metricsv4_20261028`；
v9 slow 4,096 集/4批在 GPU7，session=`paper_f_slowv9_metricsv4_g7_20261028`，
输出 `evals/slowv9_m28500_teacherf_sidecar_stability_metricsv4_20261028`。
各自使用固定 schedule、unseen 地形、确定性均值、FULL_METRICS=1、G1、family off，
独立 TMPDIR；新指标包含 Sidecar 接触事件、基座晃动和首帧落脚力。
启动验收：两路各进入 batch_0001，已加载 F checkpoint 与 Sidecar；
slowv9 已过 step 200/300，v8n8 已过 step 1/300，未见阻塞性异常。

### 2026-10-28：NoSwept m28500完整v8n8＋v9 slow，新增Sidecar接触指标

用户要求开启完成训练的两个对照；分别固定最终checkpoint，不更新模型参数。
task=`Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSwept`；checkpoint=`/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-26_11-44-13_paper_baseline1_noswept_E_hotresume24748_to28500_env8192_motion4096_g6g7/model_28500.pt`。
正式固定池：v8n8 20,758集/6批，每批最多4096env/load4096，v8/test；
v9 slow 4,096集/4批，1024env/load1024，v9/train低速池（非独立未见motion测试）。
deterministic mean、FULL_METRICS=1、unseen legacy discrete、G1 encoder、family off。
保留已有tracking/behavior/stability/landing，默认追加contact_events：左右脚当前Sidecar合法性、
完整参考接触区间的首次落脚时序、漏接触、覆盖率、连续时长；观察到的二次落脚/中断含截断区间下界。
当前15N、双向两帧确认、时间回标到首个采样点、提前匹配100ms，不记录空间落点偏移。
逐事件JSON写episodes.csv，汇总/地形/难度/split/motion类别均挂contact_events。
采用已有generated batched runner，每批新Isaac进程并自动merge；独立TMPDIR与新输出，未覆盖旧评测。

| suite | GPU | session | 本run的evals子目录 |
|---|---|---|---|
| v8n8 | 6 | `paper_eval_noswept_v8n8_sidecar_g6_20261028` | `v8n8_m28500_noswept_sidecar_stability_landing_metricsv4_20261028` |
| slowv9 | 7 | `paper_eval_noswept_slowv9_sidecar_g7_20261028` | `slowv9_m28500_noswept_sidecar_stability_landing_metricsv4_20261028` |

完整启动变量与schedule路径见`logs/evals/paper_ablation_eval_launch_20261028.json`；
stdout=`logs/tmux/<session>.log`。GPU2/3 NoSidecar与GPU4/5 ActionDyn训练不操作。
NoSwept沿用F四点swept的关闭版本与原网络/奖励，其command原有Sidecar加载，首启正常推进。
启动验收：GPU6 v8n8首批已推进step100/300，Sidecar loaded=405；GPU7 slow首批1024集完成并开始batch_0002。
首批summary的contact_events测量覆盖率1.0，时序/身体合法性/重复落脚/时长字段均生成，
这是新Sidecar模块首次真实仿真输出验收，不把首批结果提前当作全池消融结论。

### 2026-10-28：NoSwept匹配预算支路m28500完成验收

GPU6/7的`2026-10-26_11-44-13_paper_baseline1_noswept_E_hotresume24748_to28500_env8192_motion4096_g6g7`
已执行至iter28500/28501，最终`model_28500.pt`（177,463,419 bytes）CPU完整读取成功，
iter=28500，模型/optimizer/课程状态存在，对应tmux/训练rank已退出，GPU6/7空闲。
日志末尾两条CUDA/PhysX“no suitable CUDA GPU”出现在目标末轮之后；未见训练中途traceback，
最终checkpoint可完整读取，因此按训练预算完成记录，保留退出阶段报错，不把它当作未完成证据。
可用于后续与F m28500的同起点、匹配累计预算Swept对照；本轮仅验收，不启动评测。
GPU2/3 NoSidecarCosts与GPU4/5 F地形ActionDynamics仍运行，未操作其进程。

### 2026-10-26：归档已停止的frag12续训支路

确认`2026-10-26_09-56-08_actiondyn_onesided_contacttrans5_frag12_v9_hotresume20749_plus20k_env8192_motion4096_g4g5`已无训练进程与对应tmux session；此前按用户要求停掉并改开F地形scratch。
本次将其整体移动到`logs/rsl_rl/archive_logs/2026-10-26_09-56-08_actiondyn_onesided_contacttrans5_frag12_v9_hotresume20749_plus20k_env8192_motion4096_g4g5/`，最新保存`model_21248.pt`；
checkpoint/TB/参数均保留，归档清单同步更新。当前GPU4/5的F地形scratch继续运行。
Teacher顶层现保留6个run（3个Baseline E/F历史run、3个10-26 run）。


### 2026-10-26：Teacher历史run目录归档

按用户要求整理`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/`：
顶层保留全部4个2026-10-26 run，以及Baseline E原始run（10-07_01-12-21）、
strict-E无Swept续训（10-14_10-18-43）和Baseline F（10-14_17-35-53），合计7个run。
其余38个历史run整体移动到`logs/rsl_rl/archive_logs/`，checkpoint、参数、TB与eval均随目录保留。
下文历史启动命令和来源路径按当时位置保留；归档run的当前路径为`logs/rsl_rl/archive_logs/<原run名>/`。
逐项新旧路径映射见`logs/rsl_rl/archive_logs/relocation_manifest_20261026.json`。未创建旧路径软链接。
用户随后明确归档目的地为此公共目录；已移除误建的Teacher目录内archive。
公共归档中有1个同名历史run，逐文件完整字节比较完全一致后合并，其余37个直接移动，无内容覆盖。
所有活跃训练写入目录均在保留范围内，归档过程未停止或重启训练。


### 2026-10-26：Baseline F移除三项sidecar cost，GPU2/3从零28,500更新

用户确认本次只关闭`illegal_out_of_window`（原−3）、`contact_duration_shortfall`（原−6）、
`extra_contact_rising_edge`（原−12），同步从physics/safety GAE列表移除；
不改原F task，新增`Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSidecarCosts`，
train/eval/record均继承冻结Paper_baseline1后移除三项，Runner同步分组。
保留F原FootQ Actor-L，无预测网络/辅助loss；action rate−.05，无新增anchor angvel或soft landing，
四帧swept+2/target .02，原positive stance support+2、unsupported touchdown−5、
旧non-foot undesired_contacts−3均保留。故不是取消全部sidecar信号或所有接触时序依赖。
F旧33列discrete obstacles、原课程、无25%easy reset、域随机化与观测均保持。

用户要求scratch，不加载E/F/其它Teacher；仅冻结官方SONIC作为公共运动骨干。
模型、critic、std、optimizer和课程新初始化，Actor LR1e−4、Critic .001。
v9/train，family/adaptive off、catalog shard、seed42/43；双rank每rank8192env/4096motion。
28500次更新，预计最后保存索引m28499。与历史F（E基础续训）比较存在初始化/优化历史混杂，
能作为消融配置实验，但不能把与历史F差异全部归因于三项cost；严格归因需同预算F scratch控制组。

session=`paper_f_no3sidecar_scratch28500_g23_20261026`；
stdout=`logs/launch/paper_f_no3sidecar_scratch28500_g23_20261026.log`。
启动验收通过：实体run为
`2026-10-26_15-17-42_paper_baseline1_f_no3sidecar_actorl_legacy33_noeasy_v9_env8192_motion4096_28500_scratch_g2g3`。
已完成iter0并推进至30/28500，约8.9s/iter，无训练traceback。
实际dump核对：环境除三项cost外与F一致（忽略None课程占位及tuple/list表示），
policy仅有新增关闭的proprio预测默认False与无效patch目标默认字段；算法新增辅助系数为0，
原算法字段除删除三项safety membership外一致。回归7 PASS、diff-check通过。
启动前GPU2/3为7/6MiB，无需停止其它任务；GPU0/1 Blind、4/5 ActionDyn、6/7 NoSwept保持。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=2,3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSidecarCosts \
  --num_envs=8192 --max_iterations=28500 --seed=42 --headless \
  --run_name=paper_baseline1_f_no3sidecar_actorl_legacy33_noeasy_v9_env8192_motion4096_28500_scratch_g2g3 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```


### 2026-10-26：ActionDynamics新版目标包改为F地形，从零训练28,500（GPU4/5）

用户要求停止frag12 m20749续训支路，重新scratch以避免继承OneSided早期接触习惯。
已精确停止session `pecp_teacher_onesided_frag12_resume20749_20k_g45_20261026`，保留原run与checkpoint。
新增独立task `Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact-FTerrain`；
不改原任务。继承frag12当前网络与reward：1053→280辅助预测、当前速度估计、contact transition5，
全身体单向illegal−3、合法实际接触支撑缺口−1、soft landing−.003、同参考接触区间二次落脚−12，
anchor三轴角速度跟踪+1、action rate−.1、两帧swept/target0、下楼梯stumble ratio.5。
不恢复旧正向支撑、unsupported touchdown、shortfall或旧illegal-window项。

训练地形和课程从跟踪的F冻结spec恢复：旧33列discrete obstacles配置、原terrain competence课程，
关闭25%随机低难度reset及对应统计项；不使用新版square35 scattered boxes。
移除F没有且当前奖励/监督不使用的edge guard scanner；保留实际足底scanner供支撑和预测标签。
Actor-L、FootQ、本体与参考策略输入、冻结SONIC、域随机化、控制周期保持；
增加的观测仅为辅助监督标签。PPO Actor LR回到scratch默认1e−4、Critic .001，
模型/critic/std/optimizer/课程全部重新初始化，`agent.resume=false`，不加载旧Teacher。
v9/train、catalog shard、family/adaptive off、seed42/43；双rank各8192env/4096motion。
预算28500次更新，按当前保存索引惯例最终为m28499（不把迭代索引误称额外训练预算）。

这是相对F的“网络预测辅助 + reward目标包”方案比较，尚不能保证更优；
F历史为E预训练后续训，与本次scratch的优化路径不同，不能称严格两变量因果消融。
验收要求：实际dump核对地形/课程与F一致，reward与frag12一致，首轮完成后返回。
Session=`paper_actiondyn_Fterrain_scratch28500_g45_20261026`；
stdout=`logs/launch/paper_actiondyn_Fterrain_scratch28500_g45_20261026.log`。

启动验收通过：实体run为
`2026-10-26_11-57-29_paper_actiondyn_onesided_frag12_contacttrans5_Fterrain_noeasy_v9_actorl_env8192_motion4096_28500_scratch_g4g5`。
已完成iter0–1/28500，初始std .05；双rank183932/183933占用GPU4/5。
实际保存配置递归核对（tuple/list统一后）：地形生成器与F逐项一致，活动课程与F一致；
reward、全部观测、policy及除恢复LR外的algorithm与frag12逐项一致。
其余非reward/课程/观测环境字段及非地形scene字段与F一致；未误改域随机化/动作/仿真配置。
新增配置回归6 PASS，diff-check通过；GPU0/1 Blind与GPU6/7 NoSwept原rank均存活。
旧frag12停止前最后保存checkpoint保留，未删除任何训练产物；验收后不等待长训。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact-FTerrain \
  --num_envs=8192 --max_iterations=28500 --seed=42 --headless \
  --run_name=paper_actiondyn_onesided_frag12_contacttrans5_Fterrain_noeasy_v9_actorl_env8192_motion4096_28500_scratch_g4g5 \
  --logger=tensorboard agent.resume=false agent.algorithm.learning_rate=0.0001 \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```


### 2026-10-26：Swept等累计预算对照——无Swept支路m24748恢复至m28500（GPU6/7）

用户确认补齐既有strict-E no-swept continuation，而不是重开scratch。
两支共同起点为E m22249，F为swept+2至m28500；本次继续其无swept支路10-14_10-18-43的
最新完整m24748。CPU完整读取模型/optimizer/课程状态通过，Actor LR保存为
`0.000015000001440057531`、Critic .001，完整hot resume不重置std/optimizer。
原无swept日志曾到24973，但仅m24748已保存；不把未保存更新计入恢复进度。

新增独立task `Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSwept`，继承冻结F数值合同后
只关闭swept RewTerm并从physics GAE移除其名字；保持旧33列discrete、无easy25、原接触约束、
action_rate−.05、无soft landing、无新增base-angvel项、FootQ Actor-L且无预测辅助。
v9/train，双rank各8192env/4096motion，catalog shard、family/adaptive off、seed42/43。
本段3753次更新（RSL-RL从24748开始重算保存索引），末点应为m28500，显示总目标28501；
论文按相同初始E与匹配累计更新预算描述，同时复现记录保留恢复来源与实际执行索引。
中途恢复不等于完整仿真/RNG状态逐步复现，不声称两支后续样本轨迹严格相同。

session=`paper_noswept_E_resume24748_to28500_g67_20261026_retry2`；
stdout=`logs/launch/paper_noswept_E_resume24748_to28500_g67_20261026_retry2.log`；
run_name=`paper_baseline1_noswept_E_hotresume24748_to28500_env8192_motion4096_g6g7`。
GPU6/7启动前均7MiB无compute，保留GPU0/1 Blind Student、GPU2 Depth-zero评测、GPU4/5补救Teacher。
尚未完成训练或评测，不预设swept消融结论。原E m25249不同预算结果仅作旁证，
此前“排除单纯继续训练解释”的文字不能代替本次匹配预算对照。
首启在配置构建时报motion_lib_cfg为dict、不支持属性访问；未进入环境/训练更新即退出。
修复Paper_baseline1对motion-lib dict与对象两种表示的兼容，补充测试后共5 PASS；
以相同参数重启retry会话，已通过配置构建并创建双rank场景。失败首启原日志保留，不记为训练进度。
retry在环境初始化后查找checkpoint时发现CLI的experiment_name没有应用，默认paper_baseline1目录不存在；
未加载模型/执行更新。NoSwept Runner现固定历史Teacher日志根，retry2重新启动；
两次启动失败均保留日志，不涉及停止其他会话或损失已有训练更新。
启动验收（11:47，UTC+8）：实体run为
`2026-10-26_11-44-13_paper_baseline1_noswept_E_hotresume24748_to28500_env8192_motion4096_g6g7`。
已完成iter24748–24749/28501（首轮12.26s，随后8.13s），无optimizer降级重载或运行traceback。
课程恢复level_mean7.3032、std mean.1128且reset=False、Actor/Critic LR1.5e−5/.001。
实际新旧env参数逐项一致（忽略新增None占位及tuple/list序列表示差异）；
agent仅恢复路径/编号/剩余预算、保存LR，以及新增但关闭的预测兼容字段不同。
确认无swept、无soft landing、无easy replay；启动验收后返回，不等待训练结束。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=6,7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSwept \
  --num_envs=8192 --max_iterations=3753 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=paper_baseline1_noswept_E_hotresume24748_to28500_env8192_motion4096_g6g7 \
  --logger=tensorboard --resume \
  --load_run=2026-10-14_10-18-43_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_squarediscrete_hotresume22249_actorscale2048_1024_1024_env8192_motion4096_30k_dist2_g0g1 \
  --checkpoint=model_24748.pt agent.resume_load_optimizer=true \
  agent.algorithm.learning_rate=0.000015000001440057531 \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-26：论文第一版Teacher F配置独立冻结为Paper_baseline1（未启动）

新增独立task `Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1`，
train/eval/record/runner统一指向`paper_baseline1_cfg.py`中的独立配置。
保存F原run env/agent数值与来源hash至跟踪文件`paper_baseline1_spec.json`，运行不依赖logs。
按F恢复完整reward inventory，旧33列地形、无easy25、4帧/target2cm swept、action_rate−.05、
原接触约束、FootQ Actor-L及无辅助预测网络；排除后来公共默认的soft landing和2帧/0cm swept漂移。
未改旧task或当前训练。4项CPU合同测试通过；未运行Isaac场景smoke，不标记闭环验收完成。

谱系核对：F由**E m22249完整hot resume至m28500**，不是G后训练；G是后续独立scratch。
论文第一版可采用F→DAgger m29999，称“基础教师训练→前瞻净空继续优化→视觉蒸馏”，
不必沿用E/F/G工程命名，但必须披露初始化/optimizer继承/实际预算/选点；
不可将历史F结果写成全程同reward scratch。额外scratch不是开始写作前置条件，后续可作初始化敏感性补充。
复现合同与示例命令见`docs/paper_baseline1_reproduction.md`；未启动训练。

### 2026-10-26：ActionDynamics m34999完整双suite——接触更干净，但后期鲁棒性/跟踪退化

固定`2026-10-25_01-10-13_actiondyn1053_280_v9_rewardhot_resume25500_to35k_env8192_motion4096_g2g3/model_34999.pt`。
v8n8 6批20758集、slow 4批4096集均完整，stability/landing/behavior coverage=1；
逐集identity hash与本线路m24249、m14000及Baseline G完全一致，均为deterministic mean。
本条只比较同schedule Isaac结果；m34999尚无完整clip与同身份MjLab，不能继承G既有门禁。

| suite / ckpt | success%↑ | hardfail%↓ | collision-free success%↑ | kick/ep↓ | support↑ | slip m/s↓ | MPJPE mm↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v8n8 m14000 | 91.203 | 3.849 | 34.069 | 1.256 | .8098 | .05749 | 36.925 |
| v8n8 m24249 | **92.051** | **3.483** | 34.945 | 1.241 | .8303 | **.05524** | **36.636** |
| v8n8 m34999 | 91.353 | 4.153 | **35.744** | **1.192** | **.8331** | .05553 | 37.465 |
| v8n8 G m38999 | **92.572** | **2.910** | 34.271 | 1.222 | .8209 | .05650 | 37.492 |
| slow m14000 | 77.710 | 2.100 | 35.962 | 1.070 | .8245 | .04355 | **35.529** |
| slow m24249 | **80.371** | **1.221** | 36.841 | 1.057 | .8408 | .04230 | 35.679 |
| slow m34999 | 79.443 | 2.124 | **38.013** | **.967** | **.8495** | **.04186** | 36.979 |
| slow G m38999 | 77.051 | 1.904 | 35.254 | 1.113 | .8174 | .04387 | 36.712 |

#### 相对本线路早期checkpoint

m34999相对m24249：v8n8 success −.699pp、hardfail +.670pp；slow success −.928pp、hardfail +.903pp。
按motion分组配对bootstrap（4000次、seed42；综合2048、slow128独立motion），v8n8 success差95%区间
[−1.011,−.372]pp、hardfail差[+.410,+.940]pp，属于明确退化；slow success区间
[−2.979,+1.245]pp跨零，但hardfail区间[+.391,+1.489]pp仍明确退化。

退化集中在难训练几何：相对m24249，v8n8 long_slope −2.92pp、long_stair −1.12pp、rough −3.03pp，
pyramid_stairs（下楼）−1.12pp；slow rough −3.71pp、random_grid −2.15pp、
random_inverse_pyramid_stairs（随机上楼）−2.93pp。v8n8 L11 −.62pp，seen geometry −.88pp；
unseen random-stairs split基本持平（+.02pp）。说明不是统一能力提升，而是接触风格与鲁棒性的再权衡。

接触指标继续变好：相对m24249，m34999的kick/ep、kick/min、touchdown support和slip均改善，
slow collision-free success +1.17pp；但身体稳定/运动质量变差。v8n8 root-angvel error .669→.689，
roll/pitch去均值RMS 2.385/2.303→2.391/2.434°，omegaXY 5–20Hz .366→.380rad/s；
slow相应.458→.502、2.055/2.092→2.099/2.223°、.286→.295rad/s。
首接触力也整体变重：v8n8 mean318→334N、p992582→2781N；slow223→234N、p991532→1675N。
因此m34999不是本线路的新最佳点，**m24249仍是完成率、硬失败、跟踪与晃动更均衡的checkpoint**。

相对更早m14000，m34999仍保留一些累计训练收益：slow success +1.73pp、接触支撑、踢碰和滑移改善；
但v8n8 success仅+.15pp且hardfail更高，MPJPE综合+0.54mm、slow+1.45mm。
总体可概括为：14k→24k是真正有效阶段，24k→35k主要继续优化接触代理，并发生困难地形/跟踪退化。

#### 相对Baseline G

m34999在接触代理上优于G：综合kick/ep 1.222→1.192、support .8209→.8331、slip .05650→.05553；
slow success +2.393pp、collision-free success +2.759pp、support +3.21pp、kick/ep和slip也更好。
共同口径root-angvel error显著低于G（综合.689 vs .915，slow.502 vs .607）；但G没有新版频段/姿态去均值指标，
不能声称所有晃动维度已严格胜出。

另一方面，m34999综合success比G低1.219pp、hardfail高1.243pp；motion-cluster bootstrap区间分别
[−1.567,−.872]pp/[+.979,+1.510]pp，明确不如G。long_slope −4.90pp、long_stair −6.71pp、
rough −4.30pp、pyramid下楼 −2.78pp；严重净空不足.0950→.1439。
slow success点估计高2.393pp，但区间[−.098,+5.029]pp贴近/跨零，hardfail也比G高.220pp；
slow上楼明显强（inverse +9.57pp、random inverse +12.30pp），下楼pyramid仍−2.73pp。

**选型结论**：不将m34999晋升为最强Teacher或替换G。G仍是综合成功/硬失败与长困难地形基线；
m24249继续作为ActionDynamics最佳折中候选。m34999适合研究“少踢碰/高支撑”方向，不适合作为默认蒸馏源。
后期训练TB并未数值失稳：m24249前1001 iter vs m34999末1000 iter，KL .01487/.01479、
terrain 5.731/5.729、competence 7.329/7.331、mean reward61.82/62.11，LR均正常波动；
residual magnitude .0558→.0615（约+10%）、anchor-angvel reward .677→.694、slip/stumble penalty变轻，
而eval hardfail/跟踪变差，符合“更大地形修正换接触代理、牺牲鲁棒性”的结构性解释，非训练炸掉。
本轮仅分析并更新日志，不恢复训练、不启动额外评测；正式基线保持G。

### 2026-10-26：m20500完整评测——确认接触碎裂；soft landing主要削尾、未降低平均力

读取OneSidedContact/contacttrans5 m20500完整v8n8（20758集）和slowv9（4096集），
对照未加入soft landing且保留旧接触约束的ActionDynamics m24249；两者逐集identity hash完全一致。
该对照同时改变接触reward、contact transition 5×监督和训练谱系，故可检验完整方案现象，
不能把差值单独因果归于某一个reward。

| suite / ckpt | success% | hardfail% | touchdown/min | repeat kicks | slip m/s | root angvel err | omegaXY 5–20Hz RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| v8n8 m24249 | 92.051 | 3.483 | 131.18 | 1645 | .05524 | .6693 | .36598 |
| v8n8 m20500 | 92.475 | 3.835 | **144.54** | **1218** | .06251 | .7137 | .37314 |
| slow m24249 | 80.371 | 1.221 | 102.22 | 262 | .04230 | .4584 | .28583 |
| slow m20500 | **85.742** | 1.929 | **121.50** | 265 | .04742 | .5132 | .29844 |

m20500完成率显著改善，尤其slow +5.37pp；kick代理也有部分改善。但落脚频率v8n8 +10.2%、
slow +18.9%，滑移、root角速度误差及高频omegaXY均变差，说明“更多小步/碎接触换通行”的模式存在。
聚合指标本身不包含“参考静止时重复抬脚”，因此进一步用逐集landing事件与相同v8/v9 sidecar离线对齐：
排除episode最初0.1s及参考contact边界±40ms，仅在参考双脚连续支撑至少0.5s的内部帧统计。
m20500在稳定参考双支撑时实际首接触频率为v8n8 **125.87/min**、slow **127.98/min**；
m24249为44.07/min、40.36/min，约为**2.86×/3.17×**。
同一参考contact island内第二次及以后首接触代理事件，m20500为27863/8695，
m24249为9138/2887；发生此类重复事件的episode为10161/2818 vs 4746/1394。
该代理使用50Hz sidecar mask和控制步first-contact，仍受15N门限、接触传感器去抖差异及失败暴露时长影响；
但方向、量级与用户MjLab视频一致，足以确认原方案确实放大了参考支撑期接触碎裂。
离线明细位于本run
`analysis/landing_contact_review_20261026/{reference_repeat_proxy.json,onesided_m20500_tb.csv,actiondyn_m24249_tb.csv}`。

#### soft landing效果与权重判断

落地力并非完全不变，而是“中心更重、极端尾部更轻”：

| suite | ckpt | mean / p50 N | p95 / p99 N | max N | first-contact/min |
|---|---|---:|---:|---:|---:|
| v8n8 | m24249无soft landing | 318.2 / 194.5 | 970.9 / 2581.5 | 16764 | 121.20 |
| v8n8 | m20500，w=−.003 | 320.1 / 224.4 | 970.3 / **1892.1** | 16139 | **133.82** |
| slow | m24249无soft landing | 223.0 / 145.1 | 659.2 / 1531.7 | 7012 | 93.87 |
| slow | m20500，w=−.003 | 244.8 / 179.7 | 754.7 / **1389.5** | **4512** | **114.00** |

因此−.003可能已经压低最重的尾部落地（尤其p99/max），但没有降低典型落脚力度；
新增的落脚次数还使每控制步raw landing cost从12.85→14.28（v8n8）、6.98→9.30（slow）。
这是完整方案对照，不能把尾部变化独立归因soft landing；但也不能说该项完全无效。

TB按1000-iter窗口读取：m20500的`Metrics/landing_force_mean`约
280.94N（9k–10k）→285.48N（15k–16k）→283.19N（19.5k–20.5k），未形成下降趋势；
`Episode_Reward/soft_landing`约−.0559→−.0554→−.0547，稳定有信号但不强。
同期foot_slip约−.190→−.180→−.175，undesired contacts约−.473→−.436→−.422，
action_rate约−.249量级；soft landing只有slip约三成、非法接触约八分之一。
训练最后一个20500点跨保存/退出边界含异常episode统计，窗口均值保留但不以单点作判断。

权重结论：**−.003对极端冲击可能有帮助，但对平均落脚力偏弱。** 当前已先恢复
`extra_contact_rising_edge=-12`直接约束接触碎裂，这是视频问题的更匹配修复；本轮续训保持−.003，
避免同时改变两个变量。若恢复碎裂项后2–5k probe仍显示landing mean/p50不降，下一档建议单独试
**−.006**：按原TB分布会把该项从约−.055提升到约−.11，接近foot_stumble、仍弱于slip/action-rate，
不建议直接跳到−.01以上。还需注意当前soft landing读取控制步首次观察的net force，
并非5ms物理子步峰值、冲量或足底压力；视频“重踏”若主要来自持续支撑冲击，单纯加权也未必解决。

### 2026-10-26：恢复extra-contact-rising后，从m20749追加20k（GPU4/5）

用户明确要求在补回同参考接触区间二次落脚惩罚后，接着最新checkpoint再训练20k。
父run=`2026-10-25_00-59-20_actiondyn_onesided_contacttrans5_v9_resume9000_to35k_env8192_motion4096_g4g5`，
固定最新`model_20749.pt`，CPU完整读取通过；恢复模型/critic/std/optimizer/课程/优化诊断。
Actor LR继承保存值`0.00003375000233063474`，Critic .001；不重置优化器或策略标准差。
仍用OneSidedContact task、GPU4/5双rank各8192env/4096motion、v9 train/catalog shard/family off，seed42/43。
本段`max_iterations=20000`是追加预算，累计目标索引40749（RSL-RL末保存通常40748）。
唯一主动训练目标变化：恢复`extra_contact_rising_edge=-12`及其safety GAE membership；
原contact transition BCE weight5、支撑缺口−1、soft landing−.003、全身体非法接触−3等保持。
短缺支撑时长约束仍关闭，允许提前抬脚；本轮目的是补救碎裂接触，效果待后续配对评测，不提前保证。

session=`pecp_teacher_onesided_frag12_resume20749_20k_g45_20261026`；
run_name=`actiondyn_onesided_contacttrans5_frag12_v9_hotresume20749_plus20k_env8192_motion4096_g4g5`；
stdout=`logs/launch/pecp_teacher_onesided_frag12_resume20749_20k_g45_20261026.log`。
启动前GPU4/5均7MiB无compute；保留GPU6的m34999测评，不操作其它session。
启动验收：实体run=`2026-10-26_09-56-08_actiondyn_onesided_contacttrans5_frag12_v9_hotresume20749_plus20k_env8192_motion4096_g4g5`；
双rank83914/83915，已连续完成iter20749–20752/40749，稳定约8.9s/iter，无traceback。
RewardManager与实际TB均出现`extra_contact_rising_edge`，iter20752值约−.0098，确认新增项接线生效；
该早期量级不代表静止片段症状已纠正。模型与optimizer/课程恢复成功；验收后返回，不等待20k结束。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact \
  --num_envs=8192 --max_iterations=20000 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=actiondyn_onesided_contacttrans5_frag12_v9_hotresume20749_plus20k_env8192_motion4096_g4g5 \
  --logger=tensorboard --resume \
  --load_run=2026-10-25_00-59-20_actiondyn_onesided_contacttrans5_v9_resume9000_to35k_env8192_motion4096_g4g5 \
  --checkpoint=model_20749.pt agent.resume_load_optimizer=true \
  agent.algorithm.learning_rate=0.00003375000233063474 \
  agent.algorithm.next_contact_transition_weight=5.0 \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-26：停止OneSidedContact/contacttrans5；恢复同参考接触区间的二次落脚惩罚（仅代码）

用户在MjLab视频中发现：参考相对静止、双足参考持续支撑时，策略仍偏好交替轻抬脚、原地晃动。
该定性现象来源为用户观看反馈；本次没有重新分析视频轨迹，不据此宣称已证明唯一因果。
按要求仅执行`tmux kill-session -t pecp_teacher_onesided_contacttrans5_resume9000_g45_20261025`，
停止`2026-10-25_00-59-20_actiondyn_onesided_contacttrans5_v9_resume9000_to35k_env8192_motion4096_g4g5`。
停前stdout iter20883/35000，最新落盘`model_20749.pt`，保留已测m20500与全部结果；
20749之后未保存更新不保留。rank101694/101695已退出，GPU4/5释放至7MiB；
仍在GPU6的m34999 v8n8 worker72047及其session保留，不停止测评。

核对10-23设计记录及代码：OneSidedContact移除了extra_contact_rising_edge和接触时长shortfall，
又以实际接触门控支撑缺口，故参考支撑期主动离地既不受非法接触惩罚，也不支付支撑缺口。
扫掠净空项还按实际低载荷门控，并不要求参考处于swing，可能提供额外的抬脚激励；
这构成参考静止时反复抬落脚的合理解释，但尚无单变量实验确认其贡献。

用户进一步确认复用旧代码，以“惩罚同一参考contact事件内二次落脚，同时允许提前抬脚”作为目标。
在`PerceptiveSonicActionDynamicsOneSidedContactRewardsCfg`移除禁用覆盖，恢复继承的
`extra_contact_rising_edge=-12`，函数`extra_contact_rising_edge_penalty`；GroupedGAE safety同步恢复该项。
参数沿用旧实现：force_threshold15N、force_soft_scale5N、debounce_on/off各2步（50Hz为40ms）、
`use_event_trace=False`。左右脚独立计数，raw cost为双足confidence加权额外落脚脉冲的均值；
例如一脚一次额外落脚、confidence1时raw=.5，乘−12及dt=.02得到单次回报−.12。
不将历史稀疏权重−12改成每步持续扣罚。

语义：在一个sidecar参考支撑区间内，第一次实际接触允许；第二次及以后经去抖确认的
实际接触段起点各罚一次。起始已接触的脚在去抖确认后算第一次；参考区间重开或reset后清计数。
提前离地本身不罚；若此后跨入参考swing，再在下一个参考stance第一次落脚，不受本项惩罚。
延长swing进入当前参考stance、随后第一次落脚也不罚；当前参考stance未结束却抬起又落回才罚。
因此“按接触事件计数”和旧额外rising edge在这里等价，不能把on/off两个边沿都算接触事件。
原单向全身体非法接触−3、支撑缺口−1、soft landing−.003、contact transition监督weight5均保留；
`contact_duration_shortfall`和旧`illegal_out_of_window`继续关闭，不恢复参考支撑持续时长要求。
本项不惩罚一次离地后始终不再接触，这正是允许提前抬脚的边界；不声称能独立解决所有晃动。

回归新增四种序列：提前离地/延长swing第一次落脚/同区间二次落脚/跨区间首次落脚，
并验证无拖尾仅一次脉冲。接触及配置测试25 PASS；1项既有过期foot_ref_stance_gate文本测试未运行，
py_compile及diff-check通过。本次只改下一次启动读取的配置，没有重启训练、没有改旧run快照。

### 2026-10-26：ActionDynamics续训末点m34999，GPU6/7双suite测评

用户指定已结束的`2026-10-25_01-10-13_actiondyn1053_280_v9_rewardhot_resume25500_to35k_env8192_motion4096_g2g3`。
固定最新保存点`model_34999.pt`，CPU完整读取通过，iter34999；按同目录agent.yaml构建ActionDynamics，
contact transition weight1、原run soft_landing=None，不混用OneSidedContact网络/奖励配置。
task=`Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010`。
deterministic mean、G1、family off、FULL_METRICS=1、unseen；复用原冻结schedule，
采集完整stability/landing/behavior指标，不重采样、不截短窗口。

| suite | GPU / env / motion load | session | 本run的输出目录 |
|---|---|---|---|
| v8n8，6批20758回合，v8/test | 6 / 4096 / 4096 | `pecp_eval_actiondyn_m34999_v8n8_g6_20261026` | `evals/v8n8_m34999_actiondyn_stability_landing_metricsv3_20261026` |
| v9 slow，4批4096回合，v9/train | 7 / 1024 / 1024 | `pecp_eval_actiondyn_m34999_slowv9_g7_20261026` | `evals/slowv9_m34999_actiondyn_stability_landing_metricsv3_20261026` |

启动前GPU6/7均7MiB、无compute；GPU2仍在OneSidedContact m20500 v8n8测评，GPU4/5训练继续。
两个新session直接运行既有`logs/evals/schedules/v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`
及`logs/evals/schedules/v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`，
后者错峰25秒。显式传入CKPT/TASK/GPU/MAX_LOAD_MOTIONS/FULL_METRICS/TERRAIN_PACK/MOTION_LIBS/OUT_ROOT，
并export现有libgomp LD_PRELOAD、HYDRA_FULL_ERROR=1、G1和family off。
stdout=`logs/tmux/<session>.log`，输出不覆盖m24249或m20500结果。
仅启动用户指定Isaac双suite；完整结果及MjLab对照尚未完成，不提前判断续训收益或晋升基线。
启动验收：两个session存活，GPU6/7首批worker52469/53877均已初始化并加载指定m34999；
v8n8正在4096 motions加载，slow同样进入首批，无traceback。GPU2旧测评及GPU4/5训练保留。

### 2026-10-26：OneSidedContact/contacttrans5最新m20500，GPU2/3双suite测评

用户指定10-25_00-59-20恢复run最新checkpoint；启动时固定`model_20500.pt`，
已CPU完整反序列化验证iter20500、ActionDynamics启用及contact transition weight5。
实体run=`2026-10-25_00-59-20_actiondyn_onesided_contacttrans5_v9_resume9000_to35k_env8192_motion4096_g4g5`，
根目录`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/`；评测不追随后续保存点。
task=`Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact`，
使用对应EvalEnvCfg并overlay本run agent.yaml，保留1053→280网络及完整训练奖励合同。
确定性mean、G1 encoder、family off、unseen、FULL_METRICS=1；采集stability/landing新版指标。
复用与G/m24249相同冻结schedule，不重采样或截短窗口；每批新进程。

| suite | GPU / env / motion load | session | run下输出目录 |
|---|---|---|---|
| v8n8，6批20758回合 | 2 / 4096 / 4096，v8/test | `pecp_eval_onesided_m20500_v8n8_g2_20261026` | `evals/v8n8_m20500_onesided_contacttrans5_stability_landing_metricsv3_20261026` |
| v9 slow，4批4096回合 | 3 / 1024 / 1024，v9/train | `pecp_eval_onesided_m20500_slowv9_g3_20261026` | `evals/slowv9_m20500_onesided_contacttrans5_stability_landing_metricsv3_20261026` |

启动前GPU2/3为7/6MiB无compute。两个session直接执行既有schedule批处理入口，slow错峰25秒；
stdout=`logs/tmux/<session>.log`，不改GPU4/5现有OneSidedContact训练。
关键启动合同：export现有libgomp LD_PRELOAD、HYDRA_FULL_ERROR=1、encoder=g1、family manifest=off；
显式env CKPT/TASK/GPU/MAX_LOAD_MOTIONS/FULL_METRICS/TERRAIN_PACK/MOTION_LIBS/OUT_ROOT。
RUN_SCRIPT分别为`logs/evals/schedules/v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`
和`logs/evals/schedules/v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`。
尚未完成测评，不提前给出优劣结论；本轮仅按用户要求启动双Isaac suite，MjLab对照未启动。
启动验收（09:25，UTC+8）：两session存活，GPU2/3 worker34110/35197；
v8n8首批已完成4096 motions加载，slow首批已推进step100/300（active1009/1024），
暂无traceback；原GPU4/5 rank101694/101695保持运行。验收后返回，不等待全套结束。

### 2026-10-25：ActionDynamics m24249评测后，恢复最新m25500至累计35k（GPU2/3）

用户确认旧ActionDynamics路线值得续训，恢复
`2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/model_25500.pt`。
m24249仍为最新已测点，m25500为最新完整可读保存点；不是从m24249回退重算。
保持原task `Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010`，
GPU2/3双rank，各8192env/4096motion，v9/train、catalog shard、family off、seed42/43。
完整恢复模型/critic/std/optimizer/课程/优化诊断；Actor LR取checkpoint的
`0.000022500002160086296`，Critic LR=.001，额外9500 iter，对应原累计35k目标。

配置保真：旧run EnvCfg与当前AST比较，仅公共RewardsCfg新增soft_landing有差异；
显式`env.rewards.soft_landing=null`后RewardsCfg AST完全一致。
旧正向stance+2、unsupported touchdown−5、三项时序接触约束保留；
未套用OneSidedContact的非法接触/支撑合并配置，也不引入soft landing。
接触BCE保持普通等权`next_contact_transition_weight=1.0`，不是新路线的5×切换权重。
网络1053→280、Actor-L、BaseAngVel/Rate010、swept2/target0、stumbledown.5、square35/easy25均继承。
GPU4/5正在运行的OneSidedContact/contacttrans5训练不动；PathHeight旧路线仍不恢复。

session=`pecp_teacher_actiondyn_resume25500_to35k_g23_20261025`；
stdout=`logs/launch/pecp_teacher_actiondyn_resume25500_to35k_g23_20261025.log`。
新run_name=`actiondyn1053_280_v9_rewardhot_resume25500_to35k_env8192_motion4096_g2g3`。
实体run=`2026-10-25_01-10-13_actiondyn1053_280_v9_rewardhot_resume25500_to35k_env8192_motion4096_g2g3`。
启动前GPU2/3为7/6MiB，无compute；双rank111233/111234已连续完成iter25500–25503/35000，
稳定约9.3s/iter，无traceback或optimizer降级重载。课程level_mean=5.7640、std mean=.1072，reset=False。
原OneSidedContact rank101694/101695继续存活。实际新旧dump差异仅为恢复路径、run名、剩余预算，
env增加显式None的soft_landing、algorithm增加显式等权1.0；原LR与其余训练参数一致。
验收后返回，不等待累计35k结束。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=2,3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010 \
  --num_envs=8192 --max_iterations=9500 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=actiondyn1053_280_v9_rewardhot_resume25500_to35k_env8192_motion4096_g2g3 \
  --logger=tensorboard --resume \
  --load_run=2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23 \
  --checkpoint=model_25500.pt agent.resume_load_optimizer=true \
  agent.algorithm.learning_rate=0.000022500002160086296 \
  agent.algorithm.next_contact_transition_weight=1.0 \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  env.rewards.soft_landing=null
```

### 2026-10-25：磁盘清理后恢复OneSidedContact/contacttrans5；两条旧Teacher仅分析

用户要求只恢复10-23_17-39-48的OneSidedContact正式训练。原stdout最后为iter9230/35000，
最新完整checkpoint为`model_9000.pt`，已CPU完整反序列化验证模型/optimizer/课程/优化诊断均存在。
恢复原GPU4/5，双rank各8192env/4096motion，v9/train、catalog shard、family off、seed42/43。
task保持`Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact`；
包含接触切换监督weight5、支撑缺口−1、soft_landing−.003、全身体非法接触−3。
当前EnvCfg源文件与父run保存的快照逐字一致；新旧env.yaml无差异。
模型/critic/std/optimizer及地形课程完整恢复，Actor LR显式取保存值
`0.000010000000656873453`，Critic LR=.001；避免默认Actor LR=.0001覆盖恢复值。
标准差继承mean=.1128、reset=False；课程恢复level_mean=5.7201。
原目标累计35k，runner将max_iterations视为额外预算，故本段设26000，显示9000/35000，
沿用RSL-RL保存索引惯例（恢复点索引会重算一次）；未保存的9000之后约230次更新不冒充已恢复。

新run=`2026-10-25_00-59-20_actiondyn_onesided_contacttrans5_v9_resume9000_to35k_env8192_motion4096_g4g5`。
session=`pecp_teacher_onesided_contacttrans5_resume9000_g45_20261025`；
stdout=`logs/launch/pecp_teacher_onesided_contacttrans5_resume9000_g45_20261025.log`。
启动前GPU4/5均7MiB无compute；验收已连续完成iter9000–9003/35000，双rank101694/101695，
无optimizer降级重载或traceback。只恢复此路；旧ActionDynamics与PathHeight不恢复。
复核已推进至iter9013，稳定约9s/iter，GPU4/5分别约40.1/36.9GB。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact \
  --num_envs=8192 --max_iterations=26000 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=actiondyn_onesided_contacttrans5_v9_resume9000_to35k_env8192_motion4096_g4g5 \
  --logger=tensorboard --resume \
  --load_run=2026-10-23_17-39-48_actiondyn_onesided_support1_softlanding003_contacttrans5_v9_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5 \
  --checkpoint=model_9000.pt agent.resume_load_optimizer=true \
  agent.algorithm.learning_rate=0.000010000000656873453 \
  agent.algorithm.next_contact_transition_weight=5.0 \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

#### 最新双suite结果及续训判断

ActionDynamics m24249修复补测已完整结束（v8n8 6批20758集，slow 4批4096集）；
PathHeight m30248也完整。逐集identity/motion/start/terrain/level/variant/seed/quota hash一致，
两套新评测的stability/landing coverage均1，behavior协议一致；m14000未采集新稳定性/落地指标，
不将其缺失值补零。下表support为behavior touchdown support，kick为每有效回合次数。

| 路线/保存点 | v8n8 success% | hardfail% | support | kick/ep | slip m/s | slow success% | hardfail% | support | kick/ep | slip m/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ActionDynamics m14000 | 91.203 | 3.849 | .80984 | 1.25619 | .05749 | 77.710 | 2.100 | .82449 | 1.07007 | .04355 |
| ActionDynamics m24249 | 92.051 | 3.483 | .83027 | 1.24116 | .05524 | 80.371 | 1.221 | .84082 | 1.05713 | .04230 |
| PathHeight m20248 | 91.054 | 3.897 | .81775 | 1.19983 | .05693 | 76.855 | 2.002 | .83693 | 1.01294 | .04334 |
| PathHeight m30248 | 91.102 | 3.459 | .82612 | 1.21813 | .05580 | 76.270 | 2.173 | .83540 | 1.06201 | .04269 |

ActionDynamics续约10k后：综合success +.848pp、slow +2.661pp，hardfail分别−.366/−.879pp；
支撑、滑移及kick/min（15.986→15.756、11.455→11.238）同步改善。
slow普通上楼75.78→81.84%、随机上楼76.37→83.79%、普通下楼63.67→71.09%；
但rough success综合94.04→93.31%、slow80.27→78.32%，长楼梯仅66.04→66.38%，
hardfail仍16.42%；严重净空不足综合.1341→.1445、slow.2140→.2366。
不能称全面变好，低速通行和接触质量的增益仍有价值。
按motion分组配对bootstrap（2000次、seed42；综合2048、slow128个独立motion）success差95%区间为
[+.535,+1.167]pp / [+.732,+4.712]pp，支持固定评测池内正向趋势，不覆盖训练seed方差。

PathHeight续约10k后：综合success仅+.048pp，slow−.586pp；bootstrap区间
[−.255,+.361]pp / [−2.441,+1.367]pp，不能认为通过率继续改善。
综合hardfail下降、MPJPE37.98→36.43mm、长楼梯64.49→68.01%是实在收益；
但slow普通**下楼**64.26→58.40%、随机**下楼**75.98→71.88%，踢碰与重复踢碰增加。
此前10-24条目将这两桶误称上楼，本次纠正：pyramid_stairs及random_pyramid_stairs为下楼。

后期训练日志（与TB同源的runner stdout，末1001 iter）也未见数值发散：
ActionDynamics至iter25617的KL均值.01489、mean_reward61.26、terrain5.724、competence7.329；
PathHeight至iter31748分别为.01498、61.10、5.715、7.322。
两者m25500/m30248保存点Actor LR均2.25e−5、Critic .001；近500次诊断LR-floor占比约2.0%/2.6%，
没有长期钉死LR地板的证据，不能把PathHeight评测平台简单归因为优化器不再更新。
ActionDynamics的next-foot displacement归一化MSE约.00317、next-base变化约.04162，
接触切换准确率约.845（PathHeight约.811）；这说明新增监督可学习，但不能单独证明其导致通行提升。

当前两路线横比：ActionDynamics m24249比PathHeight m30248综合success高.949pp、
slow高4.102pp；综合MPJPE36.64 vs36.43mm略差，slow35.68 vs35.74mm接近。
综合高频omega_xy误差RMS .36598 vs .37579rad/s较低，slow .28583 vs .28264略高，
综合roll去均值RMS 2.385 vs2.240°也略差；不能声称所有晃动指标均优。
首接触力综合mean318.15 vs330.79N、p992581.54 vs2896.11N较低；
slow mean222.99 vs220.68N、p991531.66 vs1546.52N大致相当。

建议：旧PathHeight路线不优先恢复；旧ActionDynamics仍有续训价值，可保留为受控追加预算候选，
但先关注已恢复的OneSidedContact/contacttrans5路线，避免把所有旧路线无条件续满。
若后续决定恢复ActionDynamics，应从最新完整m25500继续，并设约3–5k评测节点；
其最新已测点为m24249，m25500尚未测，不将两者混称同一结果。
PathHeight最新文件m31748经CPU读取报`failed finding central directory`，属于磁盘写满后的损坏保存；
最新已验证完整可读保存点为m30248（模型/optimizer均成功加载），也是最新已测点。
损坏文件保留原状，不覆盖或删除；不能据文件名宣称可从m31748恢复。
两条旧路线本轮均未恢复；未启动任何额外eval或MjLab。
新点MjLab同身份对照尚未完成，正式基线保持G，不因本次Isaac结果自动晋升。

### 2026-10-24：m30248评测诊断；m24249缺批补跑

m30248两套merged完整：v8n8 n20758、slow n4096，stability episode coverage均1。
对m20248：v8n8 success 91.054→91.102%，hardfail 3.897→3.459%，MPJPE 37.98→36.43mm；
slow success 76.855→76.270%，hardfail 2.002→2.173%，MPJPE 36.32→35.74mm。
长楼梯success64.49→68.01%，长坡66.12→68.19%；slow普通下楼64.26→58.40%，随机下楼75.98→71.88%。
踢碰/min v8n8 15.26→15.47、slow10.84→11.37；严重净空不足0.1194→0.1393 / 0.2071→0.2166。
高频omega_xy误差RMS v8n8 .3891→.3758rad/s，slow .2930→.2826；跟踪/部分稳定性有改善，
没有转化为总体通过率明显提高，slow上楼退步；非全面优于m20248。
v8n8首接触力mean326.35→330.79N、p992720→2896N；slow mean220.65→220.68N，未见软着陆改善。

检查发现m24249并未完整完成：v8n8 batch0002因Robot USD unresolved reference / No contact sensors
初始化失败，其余五批已完成；merge缺episodes.csv报错导致后续slow未启动，禁止以部分集宣布整体表现。
已启动`pecp_eval_actiondyn_m24249_dual_g7_20261024_repair`，复用原checkpoint/schedule/output，
自动跳过完整批、补batch0002后合并，再跑原定slow；stdout=`logs/tmux/pecp_eval_actiondyn_m24249_dual_g7_20261024_repair.log`。
只使用GPU7，不停止GPU0–5训练。两模型最终横比与MjLab门禁仍待完整结果，不晋升基线。


### 2026-10-24：两路Teacher最新checkpoint，GPU6/7双suite评测

按用户要求固定启动时最新落盘checkpoint，不追随训练继续保存：
- PathHeight/BaseAngVel/Rate010：10-22_12-26-45 run，`model_30248.pt`，GPU6。
- ActionDynamics1053→280/BaseAngVel/Rate010：10-22_12-27-20 run，`model_24249.pt`，GPU7。

每GPU独占一个评测worker，各自顺序执行v8n8（6批20758集、4096env/load、v8/test）→
v9 slow（4批4096集、1024env/load、v9/train），复用冻结schedule、不重采样。
使用生成的run_eval_batches.sh，terrain_pack=unseen、FULL_METRICS=1、G1、family off、
mean policy；新进程采集stability/landing新版指标，不截短schedule窗口。
对应task与各自训练一致，加载本run agent.yaml。原GPU0–5三路训练未停止或修改。
启动验收：两侧batch_0001均完成并写summary，进入batch_0002；已核对checkpoint与agent overlay。
本次仅启动用户指定Isaac双suite；MjLab同身份对照尚未完成，正式晋升仍需补齐。

session=`pecp_eval_pathheight_baseangvel_m30248_dual_g6_20261024`；stdout=`logs/tmux/pecp_eval_pathheight_baseangvel_m30248_dual_g6_20261024.log`。
输出：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/evals/v8n8_m30248_pathheight_baseangvel_stability_landing_metricsv3_20261024/merged/summary.json`。
输出：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/evals/slowv9_m30248_pathheight_baseangvel_stability_landing_metricsv3_20261024/merged/summary.json`。

```bash
set -euo pipefail
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
env CKPT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/model_30248.pt TASK=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-BaseAngVel-Rate010 GPU=6 MAX_LOAD_MOTIONS=4096 FULL_METRICS=1 TERRAIN_PACK=unseen PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/test OUT_ROOT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/evals/v8n8_m30248_pathheight_baseangvel_stability_landing_metricsv3_20261024 bash /opt/ci/ws0001/ws_build_0001/oppo_grail/logs/evals/schedules/v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh
env CKPT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/model_30248.pt TASK=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-BaseAngVel-Rate010 GPU=6 MAX_LOAD_MOTIONS=1024 FULL_METRICS=1 TERRAIN_PACK=unseen PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train OUT_ROOT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/evals/slowv9_m30248_pathheight_baseangvel_stability_landing_metricsv3_20261024 bash /opt/ci/ws0001/ws_build_0001/oppo_grail/logs/evals/schedules/v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh
```

session=`pecp_eval_actiondyn_m24249_dual_g7_20261024`；stdout=`logs/tmux/pecp_eval_actiondyn_m24249_dual_g7_20261024.log`。
输出：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/evals/v8n8_m24249_actiondyn_stability_landing_metricsv3_20261024/merged/summary.json`。
输出：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/evals/slowv9_m24249_actiondyn_stability_landing_metricsv3_20261024/merged/summary.json`。

```bash
set -euo pipefail
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
env CKPT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/model_24249.pt TASK=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010 GPU=7 MAX_LOAD_MOTIONS=4096 FULL_METRICS=1 TERRAIN_PACK=unseen PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/test OUT_ROOT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/evals/v8n8_m24249_actiondyn_stability_landing_metricsv3_20261024 bash /opt/ci/ws0001/ws_build_0001/oppo_grail/logs/evals/schedules/v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh
env CKPT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/model_24249.pt TASK=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010 GPU=7 MAX_LOAD_MOTIONS=1024 FULL_METRICS=1 TERRAIN_PACK=unseen PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train OUT_ROOT=/opt/ci/ws0001/ws_build_0001/oppo_grail/logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23/evals/slowv9_m24249_actiondyn_stability_landing_metricsv3_20261024 bash /opt/ci/ws0001/ws_build_0001/oppo_grail/logs/evals/schedules/v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh
```


### 2026-10-23：清理当日废弃实验run目录

按用户要求删除 `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/` 下当日3个废弃run：
15-59-32慢速smoke、16-28-32重试smoke、16-56-46未加切换权重的中止长训，包含各自checkpoint/TB/params。
当日仅保留17-39-48的`contacttrans5`正式35k scratch长训目录。
本次不删除历史日期run中的eval子目录，不清理logs/launch与logs/tmux，未操作任何训练进程。
下文旧run路径/验收记录保留为历史事实，其实验目录已删除。


### 2026-10-23：OneSidedContact 接触切换5×监督，GPU4/5重新scratch（35k）

按用户指令，精确停止旧session `pecp_teacher_actiondyn_onesided_support1_softlanding003_v9_35k_dist2_g4g5_20261023`。
停止时stdout iter234/35000、92405760 transitions；仅已保存m0，不把未保存进度当checkpoint。
旧run实验目录已按用户后续清理要求删除（见文首清理记录）；GPU0–3四rank PID138390/138391/139925/139927仍存活。

唯一新增学习目标改动：ActionDynamics下一步左右脚contact BCE按脚独立加权。
`e_i=1[c_i(t+1)!=c_i(t)]`，切换权重5、稳定权重1；loss=`sum(mask*w*BCE)/sum(mask*w)`。
权重只在当前与下一帧标签均有效、连续且无reset/seek/motion切换时识别；当前脚标签无效时，
保留有效下一帧的普通权重监督。未来标签detach，未新增actor输入或网络参数。
OneSidedContact PPO默认 `next_contact_transition_weight=5.0`，其它任务默认1（保持原等权）。
新增TB辅助统计：`next_contact_touchdown_accuracy`、`next_contact_liftoff_accuracy`、
`next_contact_stable_false_flip_rate`、`next_contact_transition_loss_fraction`，保留原切换占比/准确率。
CPU相关测试19 PASS（含左右脚独立权重、归一化梯度、reset与无效前帧mask），diff-check通过。

重新scratch，不加载旧Teacher/optimizer state；冻结官方SONIC。
保持Actor-L [2048,1024,1024]、1053→280动作条件预测、双rank各8192env/4096motion，
v9/train、catalog shard、family off、seed42/43、35000 iteration，以及原reward/地形/RSI合同。
新session=`pecp_teacher_actiondyn_onesided_contacttrans5_v9_35k_dist2_g4g5_20261023`。
启动验收（2026-10-23 17:44，UTC+8）：已推进iter0–5/35000，iter5约9.00s，
Total timesteps=2359296（每iter393216）；rank PID182786/182787分别主占GPU4/5。
实体run=`2026-10-23_17-39-48_actiondyn_onesided_support1_softlanding003_contacttrans5_v9_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5`。
参数dump确认max_iterations=35000、resume=false、next_contact_transition_weight=5.0；
启动未见Traceback，原GPU0–3四rank保留。
iter5辅助统计：touchdown accuracy≈0.660、liftoff≈0.838、稳定帧误翻转≈0.063、
切换帧加权BCE贡献≈0.492；仅作为接线/数值验收，不据此宣称长期性能改善。
完成启动验收后返回，不等待35k训练完成。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact \
  --num_envs=8192 --max_iterations=35000 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=actiondyn_onesided_support1_softlanding003_contacttrans5_v9_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5 \
  --logger=tensorboard agent.resume=false \
  agent.algorithm.next_contact_transition_weight=5.0 \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_teacher_actiondyn_onesided_contacttrans5_v9_35k_dist2_g4g5_20261023.log
```


### 2026-10-23：OneSidedContact Actor-L 双rank正式scratch（GPU4,5，35k）

用户指定正式起训：task=`Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact`，
Actor-L（adaptor hidden [2048,1024,1024]）、1053→280动作条件辅助预测，双rank各8192env/4096motion，
合计16384env，每update 393216 transitions；v9/train、catalog shard、family off、seed42/43。
预算35000 iteration，**scratch**：`agent.resume=false`，不加载旧Teacher checkpoint或optimizer state，
冻结官方SONIC基座；不是从smoke m29续训。
继承已通过30iter smoke的新版接触合同：全身体单向非法接触−3、合法支撑平方缺口−1、
soft_landing−0.003，旧三项时序接触/正向stance support/unsupported touchdown关闭；
保留BaseAngVel/Rate010、两帧swept/target0、stumbledown0.5、square35/easy25。
RSI XY rebase、20s horizon sampling及tcrs_max_horizon=1000保持。

session=`pecp_teacher_actiondyn_onesided_support1_softlanding003_v9_35k_dist2_g4g5_20261023`；
stdout=`logs/launch/pecp_teacher_actiondyn_onesided_support1_softlanding003_v9_35k_dist2_g4g5_20261023.log`。
启动前GPU4/5均7MiB、无compute进程；原GPU0–3 rank PID138390/138391/139925/139927保留。
**启动验收（2026-10-23 17:00，UTC+8）**：已完成iter0–2/35000；iter2约9.93s，
Total timesteps=1179648（每iter393216）。rank PID147353/147354分别主占GPU4/5，
两rank各9281条候选motion、成功加载4096条，参数同步已完成，无Traceback。
实体run=`2026-10-23_16-56-46_actiondyn_onesided_support1_softlanding003_v9_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5`。
实际env/agent dump核验：35000/resume=false、adaptor_hidden_dims=[2048,1024,1024]、
enable_action_conditioned_prediction=true、8192env/4096motion、20s/rebase/horizon/H1000，
接触−3/支撑−1/落地−.003及五项关闭合同均一致。
首轮通过后不等待训练结束；原GPU0–3训练保持存活。

实验假设：放松参考接触时序的双向约束，保留非法接触、支撑质量及落地冲击约束，改善地形适应与稳定性。
后续以冻结v8n8/v9 slow评测联合success/hardfail、踢碰、支撑/滑移、风格、stability/landing，
并补完整clip与同身份MjLab；若稳定性/风格明显退化不晋升。此次scratch与旧hot-resume历史不同，
不冒充严格单变量归因；正式基线保持G，不切换Student标签或部署权重。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact \
  --num_envs=8192 --max_iterations=35000 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=actiondyn_onesided_support1_softlanding003_v9_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_teacher_actiondyn_onesided_support1_softlanding003_v9_35k_dist2_g4g5_20261023.log
```


### 2026-10-23：OneSidedContact smoke 慢速排查后重开（GPU4）

前次`…15-59-32_*onesided*smoke30*g4` collection≈171–177s/iter（对照 ActionDynamics g23 ≈5s collection），
learning仍≈4s，GPU util≈0–1%。已停该session。

根因判断：OneSided 独有热路径`sidecar_undesired_contacts`每控制步两次`torch._assert_async(isfinite…)`；
参考run走Isaac`undesired_contacts`无此路径。启动日志大量`CUDA being in bad state`，
异步CUDA assert在该状态下会把collection拖到分钟级。已改为：CPU仍fail-loud（单测），
CUDA训练去掉per-step assert/sync，非有限值按无接触/无许可fail-safe；并缓存全身体阈值张量与
`soft_landing`的`find_bodies`结果。

重开session=`pecp_actiondyn_onesided_support1_smoke30_g4_20261023_retry`，仍GPU4/8192/30iter/scratch；
run_name加`_retry`以免覆盖前次dump。启动日志`logs/launch/pecp_actiondyn_onesided_support1_smoke30_g4_20261023_retry.log`。
验收：iter0 collection 14.6s（冷启动），iter1/2 collection **5.4/5.5s**、learning≈4.3s，
Iteration time≈9.7s，已回到与 g23 参考同量级（此前≈170s）；26 RewTerm、无traceback。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact \
  --num_envs=8192 --max_iterations=30 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=actiondyn_onesided_support1_softlanding003_v9_env8192_motion4096_smoke30_scratch_g4_retry \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-23：OneSidedContact合并支撑奖励，GPU4单卡30 iter smoke（已停@慢速）

run=`2026-10-23_15-59-32_actiondyn_onesided_support1_softlanding003_v9_env8192_motion4096_smoke30_scratch_g4`，
位于`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/`。
session=`pecp_actiondyn_onesided_support1_smoke30_g4_20261023`（已kill），物理GPU4，单rank；
8192env/4096 motion、v9 train、seed42、scratch。启动日志`logs/launch/pecp_actiondyn_onesided_support1_smoke30_g4_20261023.log`。
验收曾过：8192 env、4096 motions、26 RewTerm；但iter0–3 collection≈170s（异常），已停并见上条重开。

### 2026-10-23：下一版ActionDynamics单向接触约束（仅实现，未启动）

基于`2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23`配置，
新增独立task `Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact`，
train/eval/record均使用独立EnvCfg子类；旧任务和已运行进程不修改、不重启。
继承ActionDynamics的1053→280辅助网络、Actor-L、BaseAngVel/Rate010、地形/课程及其余奖励；
soft_landing显式保留用户纠正后的−0.003。尚未选择scratch/resume、checkpoint、GPU或启动预算。

移除`contact_duration_shortfall`、`illegal_out_of_window`、`extra_contact_rising_edge`三个RewTerm。
`undesired_contacts`仍为−3，按用户进一步要求统一为**全身体**当前步
`sum((1-c_ref)*c_actual)`，不再额外调用旧non-foot undesired_contacts函数。
sidecar标签按`sidecar_body_names`逐列映射到sensor身体名称，未列出的身体`c_ref=0`；
当前标签来自`reference_contact_mask()>0.5`，读取当前绝对motion/RSI帧，默认列名为左右ankle_roll。
所有身体的actual统一读取当前`norm(net_forces_w)`，不使用旧非足历史峰值；
阈值保持原量级：默认20N，通用名称override指定双足15N。无去抖、无时长要求、无事件拖尾。
不取平均、不乘置信度；身体名称重复/缺失、标签列数不符或非有限数据报错。
可通过增加对应sidecar列与body name允许手部接触，无须新增手/脚奖励分支；
但现有motion sidecar读取链路仍是双足数据，真正扩展手部需同步扩展数据生成/加载及command接口，不能仅改名称冒充已有手标签。
GroupedGAE safety列表同步移除三旧项及`unsupported_touchdown`，加入
`legal_contact_support_deficit`与`soft_landing`，保持网络/优化超参数不变。

语义：参考接触但实际离地不罚；未被当前sidecar允许但实际触地，每身体罚1（乘−3及dt）。
允许延长swing进入参考支撑期；提前落脚若仍处参考摆动期仍罚，故不称完全取消时序约束。
后续按用户确认，将正向`foot_stance_support=+2`与事件型`unsupported_touchdown=-5`
在本task内同时关闭，合并为dense负项`legal_contact_support_deficit=-1.0`（用户最终确认）：
`cost=sum(c_ref*c_actual*relu(1-rho)^2)`，RewardManager再乘负权重及dt。
`c_actual`沿用当前步`norm(F)>15N`硬门；不乘sidecar confidence、不归一化、不要求最小腾空时间，
也不再只在touchdown上升沿触发。`rho`明确复用旧`unsupported_touchdown`的**硬几何支撑比例**：
以当前实际ankle位置加`sole_z_offset=-0.035m`得到足底平面，9×4 scanner中
`abs(z_sole-z_terrain)<support_eps=0.02m`的射线占比；非有限/缺失射线视为不支撑。
它不复用旧正向项的soft sigmoid比例，也不是Gaussian质量值。

因此参考支撑但实际离地、整脚swing、合法且满支撑均为0；合法接触但部分支撑才连续受罚；
非法接触仍只交给全身体`undesired_contacts`。该设计消除了正向归一化带来的单脚奖励偏置，
也不再因延长swing而少拿该项正奖励。原拟−5撤回，−0.5估算后用户最终选择−1.0。
单脚rho=0.9/0.8/0.5时，乘权重后的reward rate分别为−0.01/−0.04/−0.25，
20ms控制步实际回报为−0.0002/−0.0008/−0.005；完全无支撑且合法接触时单脚为−1.0/s。
旧−5单帧二值touchdown已移除，不将稀疏事件权重直接迁移给持续stance代价。
`stumble`、`slip`保留；`foot_edge_margin`继承本路线原有关闭状态；旧task实现不变。

**按ActionDynamics m14000测评重新标定（2026-10-23）**：读取本run的v8n8与v9 slow
`cross_attn_{v8n8,slowv9}_m14000_actiondyn_rewardhot_metricsv2_20261023/merged/{summary.json,episodes.csv}`。
采用full-metrics的`stance_support_ratio`，其15N门控、9×4扫描、足底−0.035m与2cm高度差
均与新cost一致；不使用behavior的3×3旋转足底支撑指标，也不使用touchdown成功比例。
summary的回合等权均值为0.85814/0.91446；按回合时长及单/双支撑比例重加权后，
实际接触脚数/帧约1.22349/1.36624，接触样本加权rho约0.88366/0.92445。
令d=1-rho，利用每回合`mean(d)^2 <= mean(d^2) <= mean(d)`估算，
**未加sidecar合法门的全接触**raw平方缺口率区间约[0.03114,0.14234]/[0.02329,0.10321]。
因此−0.5对应平均代价率约[0.01557,0.07117]/[0.01165,0.05161]，
6s窗口累计约[0.0934,0.4270]/[0.0699,0.3096]；−5会放大十倍。
这些区间由已汇总/舍入的episode统计近似计算；加入合法性门后只会降低代价，
上述下界不再是新合法接触cost的下界，不能冒充新reward的精确回放值。
旧文件没有逐帧rho平方矩或sidecar合法接触联合统计，−0.5为最初估算候选，最终权重为−1.0，
不能宣称已经测得最优权重。rough回合平均rho约0.65261/0.67764，
新项按统一公式在rough也生效，训练后需特别检查其代价占比与通过率。

**最终权重−1.0的TB预期**：当前`Episode_Reward/*`为逐回合累计奖励除以实际存活秒数，
采用回合等权估算而非上文时长加权。假设90%的stance样本合法且合法性与支撑缺口近似独立，
m14000评测分布下`Episode_Reward/legal_contact_support_deficit`约为
v8n8 [−0.14044,−0.03596]、v9 slow [−0.09890,−0.02561]；
这些是平方矩未知情况下的估算区间，不是实际训练TB观测或精确最优标定。
本版只调整奖励合同；网络、监督标签、地形、课程与优化器配置继承原ActionDynamics路线。
尚未启动smoke/训练，scratch或resume、checkpoint及GPU仍待后续指定。

**训练前审核（2026-10-23）**：逐文件对照目标run保存的
`params/perceptive_sonic_env_cfg.py`与当前源文件，差异仅为已确认的`soft_landing` RewTerm和本次独立
OneSidedContact task；ActionDynamics 1053→280、Actor-L、BaseAngVel/Rate010、两帧swept/0 cm、
`pyramid_stairs` stumble ratio 0.5、terrain35/easy25、RSI rebase和20 s horizon均未漂移。
新task的train/eval/record三个入口及Runner指向各自独立子类，旧task不被替换。

sidecar数据生成器明确按`left_ankle_roll_link`后`right_ankle_roll_link`提取，manifest也以
left/right作为第0/1列；EnvCfg的`_FOOT_BODY_NAMES`顺序完全一致。奖励运行时再次按body name映射，
不依赖ContactSensor内部索引顺序。ContactSensor本身覆盖`Robot/.*`且`track_air_time=True`；
新版`SceneEntityCfg(body_names=".*")`因此覆盖全身体，未列入sidecar的身体默认参考接触为0。
本次reward只读rigid-body contact名称，不读joint索引；Actor与ActionDynamics继承原run完整29-DoF
Isaac articulation action合同，未改`G1_29DOF_JOINT_ORDER`、action scale/offset或residual scatter。

非法接触公式复核为逐身体`(~expected) & actual`后求和：参考1/实际0不罚，参考0/实际1罚1；
双足阈值15 N、其余身体20 N，严格大于阈值才视为接触。合法接触的支撑质量改为上述硬几何比例
的平方缺口惩罚，不再存在正向归一化。需保留的语义边界是：它允许实际swing延长进参考stance，
但参考已进入swing而实际仍接触仍会受罚；这与用户给定的单向公式一致，并非完全自由的相位时序。

热路径非有限检查改为CUDA异步断言，保持坏sidecar/坏force fail-loud，同时避免每控制步Python读取
CUDA标量造成同步。新增真实左右脚列顺序、身体乱序映射、未列出身体非法、手部标签扩展、task注册、
阈值边界/非有限数据、硬几何支撑比例及GroupedGAE列表合同。针对本task及未改网络/关节链路的
聚焦测试共51 PASS；扩展接触/reward回归150项中149 PASS、1项为既有过期
`foot_ref_stance_gate`文本断言；该断言要求基类源码块包含实际位于LegacyV6子类的term，属于既有测试不一致，
未跨范围修改。`py_compile`与`git diff --check`通过。尚未启动Isaac仿真smoke或任何训练；
正式起训前仍应以小env smoke确认RewardManager
解析后的全身体body list及首个rollout有限值。

### 2026-10-23：m20248重跑晃动＋soft landing诊断（进行中）

固定`2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/model_20248.pt`。
按用户要求停止其旧v8n8 GPU6与slowv9 GPU7评测会话，旧两目录从原路径移至
`logs/.trash/m20248_eval_replaced_20261023_65644377/`，可恢复；保留fullclip、其他ckpt结果和全部训练。

MDP新增`soft_landing`可用函数，**未挂入训练reward、未改变任何权重**。
默认仅两足ankle_roll_link，raw cost为首触地门控下两足净接触力范数之和（N），不乘dt或权重。
使用Isaac `net_forces_w`与`compute_first_contact(step_dt)`，必须开启track_air_time。
记录的是控制步检测首触地时读取的力，不是5ms物理子步首帧/峰值，也不是足底压力；
不额外使用15N或最小腾空时长门控。motion任务不使用速度command门控。
评测排除终止后自动reset状态及非有限力；不将初始支撑状态记作一次落地。

逐集CSV增加`landing_*`及首触地事件JSON（左右足、时间、世界系Fx/Fy/Fz）；
summary各桶增加`landing`，包括raw cost均值/RMS/峰值、dt积分、首触地力均值/p50/p95/p99/max及左右足分解。
顶层`landing_protocol`明确口径，缺失历史值不补零，协议不一致禁止合并。
同时保留新`stability`晃动指标，原成功率、reward与终止定义不变。

| suite | GPU / session | 新输出目录（该run的evals下） |
|---|---|---|
| v8n8 20758回合 | 6 / `pecp_eval_m20248_stabilitylanding_v8n8_g6_20261023` | `cross_attn_v8n8_m20248_baseangvel_rate010_stability_landing_metricsv3_20261023` |
| v9 slow 4096回合 | 7 / `pecp_eval_m20248_stabilitylanding_slowv9_g7_20261023` | `cross_attn_slowv9_m20248_baseangvel_rate010_stability_landing_metricsv3_20261023` |

复用原冻结schedule、deterministic均值、full_metrics、unseen地形、G1 encoder、family off；不启动MjLab。
CPU回归42 PASS（含环境适配、解析力、事件掩码、dt积分、汇总分位数及晃动/原有eval合同）。
`pecp_m20248_landing_calibration_20261023`等待两份merged summary后输出
`evals/m20248_stability_landing_calibration_20261023.json`，脚本为
`scripts/perceptive_sonic/analysis/calibrate_soft_landing.py`。
以平均reward-rate代价预算0.02/0.05/0.1换算候选负权重，并报告乘dt后的平均/峰值影响；
这些预算是量级参考，不是最优权重结论。当前尚无新版完整结果，不能提前给出标定值或宣称改善。

### 2026-10-23：常规Isaac eval新增anchor晃动诊断（不改变训练/成功率）

新增纯torch `eval/stability_metrics.py`，接入Teacher/Student共用EpisodeMetricAccumulator，
默认随基础tracking采集（不依赖full_metrics）；不增加策略观测、不改reward/终止/success、不重启现有任务。
新启动的评测进程输出逐集CSV字段`stability_*`，summary的overall及各terrain/level/split/category桶
增加`stability`，顶层写`stability_protocol=anchor_stability_v1`。

| 指标 | summary中`stability`字段 | 口径 |
|---|---|---|
| 相对参考roll/pitch均值与RMS | `roll_error_mean_deg`、`roll_error_rms_deg`及pitch同名 | world ZYX Euler角的robot−reference差，wrap到[−π,π]；不是相对四元数的Euler分解 |
| roll/pitch去均值RMS | `roll_error_centered_rms_deg`及pitch同名 | 先在各episode内去均值，再汇总残差平方和/有效帧；不把不同episode的固定偏置当晃动 |
| 分轴角速度误差 | `omega_{x,y,z}_error_mae_rad_s`、`omega_{x,y,z}_error_rms_rad_s` | 世界系robot−reference角速度差旋转至当前参考yaw轴；不是Euler角导数 |
| 频段功率/RMS | `omega_{x,y,z}_band_{0p5_3,5_20}_mean_square_rad2_s2`及`*_rms_rad_s`；另报`omega_xy_band_*_rms_rad_s` | [0.5,3)、[5,20)Hz，功率为带内均方值(rad/s)²，不是时间积分能量 |

谱使用连续、非重叠2s窗，50Hz时100帧；逐轴去均值、矩形窗、单边rFFT按Parseval归一化，
不补零，不跨inactive/无效帧/终止复位拼接，末尾不足窗丢弃。短片段无完整窗输出NaN，不能算0。
保留frame0和失败前有效片段，终止后auto-reset状态排除；报告valid_frames、invalid_frames、
spectral_windows/samples、spectral_frame_coverage和eligible episodes。
频率分辨率为0.5Hz；Euler奇异点/±π附近的分支不连续、窗口泄漏及正常步态误差都可能影响数值，
这些指标不独立证明“不良晃动”、风格保留或安全性，须结合参考动作、接触与hardfail。

合并按有效帧矩和完整窗功率汇总，不直接平均各批RMS；拒绝不同stability协议混池。
旧CSV缺项只降低episode_coverage，不补零或回填历史数据。已启动的worker不会热更新；
正在运行的one-process-per-batch任务后续新worker可能加载本版，故同一次merge可能只有部分回合含新字段，
必须查coverage，不把部分覆盖值与全池指标混比；需要全覆盖时另行授权重测，不自动重跑旧批次。
原`mean_root_angvel_error`世界系三维模长/回合均值口径保持，不与新分轴RMS混称同一指标。

验证：CPU解析信号/四元数符号与wrap/yaw轴/并行mask/NaN断窗/短片段/CSV缺项与加权合并/协议冲突，
加原SONIC、behavior、success与batching回归共39 PASS。未启动新GPU闭环评测，MjLab独立eval未在本次修改，
不能宣称两引擎已自动共享本版新增协议。源代码与文档检查通过，不触碰训练进程。

### 2026-10-23：m20248先跑v8n8＋v9 slow，暂缓MjLab

用户追加要求先完成正式双suite，不急于MjLab。本轮检查时：ActionDynamics m14000双suite已结束，
m20248 Isaac fullclip已写summary并关闭；唯一活跃测评为此前排队自动启动的m20248 MjLab（PID398401）。
按用户最新指令，仅精确停止`pecp_lab01_baseangvel_rate010_m20248_fullclip64_g6_20261023`，
保留已有日志/部分输出，不当作完整MjLab验收、不自动再排队；其他训练不动。

固定`2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/model_20248.pt`，
task=`Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-BaseAngVel-Rate010`，按本run agent dump加载。
确定性mean、FULL_METRICS=1、unseen、G1、family off，沿用与G/m33000/ActionDynamics相同固定schedule。

| suite | GPU / env及motion load | motion / RUN_SCRIPT（前缀`logs/evals/schedules/`） | 本run下输出 |
|---|---|---|---|
| v8n8 | 6 / 4096 | v8/test；`v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`，6批20758集 | `evals/cross_attn_v8n8_m20248_baseangvel_rate010_metricsv2_20261023/` |
| v9 slow | 7 / 1024 | v9/train；`v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`，4批4096集 | `evals/cross_attn_slowv9_m20248_baseangvel_rate010_metricsv2_20261023/` |

新session：`pecp_eval_baseangvel_rate010_m20248_v8n8_g6_20261023`、
`pecp_eval_baseangvel_rate010_m20248_slowv9_g7_20261023`（错峰25秒）。日志`logs/tmux/<session>.log`。
命令沿用现有batch runner，显式export CKPT/TASK/GPU/MAX_LOAD_MOTIONS/FULL_METRICS/TERRAIN_PACK、
motion绝对路径、family off、encoder g1、唯一OUT_ROOT和现有libgomp preload，runner激活sonic/项目环境。
未修改reward/网络、未缩短窗口，未覆盖先前完整clip数据；正式基线保持G，无H编号。

**11:07启动复核（UTC+8）**：两个新session存在，首批均进入Isaac初始化；
GPU6/7出现新worker406605/407697，尚未观察到rollout step，不标记已完成评测。
MjLab PID398401已退出，原三路训练六PID全部存活；不等待整套测评完成。

### 2026-10-23：彻底撤销H编号与m33000补测，转测BaseAngVel/Rate010 m20248

**当前正式Teacher基线保持Baseline G m38999。m33000不再保留H或H候选编号，放弃晋升。**
用户已在MjLab配对视频中观察到m33000稳定性明显不足，且被
`2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01/model_20248.pt`
超越；据此取消m33000进一步补测，改为验证上述固定m20248，不取该run后续最新点。
用户反馈支持action_rate_l2 −.1＋anchor_ang_vel跟踪组合改善运动稳定性的判断；
作为定性工程证据记录，尚不替代同池量化结果或独立多seed因果验证。
未自动将m20248命名为新基线，未切换Student标签、Runner默认路径或实机权重。

视频根`/opt/ci/ws0001/humanoid/perceptive_ws_env_0001/outputs/videos/`下已确认存在：

- `v6_brisk_L6_inverse_teacher_m33000_heightmap_paired_20261023`
- `v6_brisk_L6_inverse_teacher_m20248_baseangvel_heightmap_paired_20261023`

本轮没有重新观看/计算视频轨迹，稳定性结论来源明确为用户观看反馈；
inverse_pyramid_stairs为上楼梯，不将单条配对视频外推成所有动作/地形全面优胜。

**取消动作**：分别精确`tmux kill-session -t`停止
`pecp_eval_hcandidate_m33000_fullclip64_g7_20261023`与
`pecp_lab01_hcandidate_m33000_fullclip64_g6_20261023`；后者仍在等待GPU6、未进入MjLab物理测评。
Isaac worker387881已退出，GPU7回落7MiB；旧日志/部分输出保留，标记取消，不当作完整测评或失败成绩。
ActionDynamics m14000的v8n8测评继续；原训练六PID138390/138391、139925/139927、331227/331228存活。
下方m33000补测计划及“H”命名仅作已取消历史，不再执行、不作为当前选型。

**替换补测**：复用下节G/F同池64集、8条motion的完整clip及对应MjLab progress-v2 schedule，
不重新抽样，不缩短quota。Isaac task改为
`Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-BaseAngVel-Rate010`，
对应m20248同目录agent.yaml；CPU源码未改，不热更新训练参数。
网络保持旧PathHeightPred而非ActionDynamics，奖励包含action_rate_l2 −.1和anchor角速度跟踪。

| 补测 | GPU / session | m20248实体run下输出 |
|---|---|---|
| Isaac完整clip64 | GPU7 / `pecp_eval_baseangvel_rate010_m20248_fullclip64_g7_20261023` | `evals/fullclip_slow64_m20248_metricsv2_20261023/modes/normal/` |
| MjLab完整clip64 | GPU6排队 / `pecp_lab01_baseangvel_rate010_m20248_fullclip64_g6_20261023` | `evals/lab01_fullclip64_m20248_progressv2_20261023/` |

日志均`logs/tmux/<session>.log`。命令沿用下节补测合同，仅替换checkpoint、Isaac task与out_dir；
Isaac为sonic/v9 train/G1/family off/64env/64motion/full_metrics/unseen/确定性mean，
MjLab为ws_env_0001/teacher/batch64/unseen/原v9接触sidecar。
GPU6仍等待ActionDynamics v8n8完整merged且无compute，每30秒检查、最多6小时；不抢卡、不杀其它任务。
这次替换的是刚取消的完整clip＋MjLab补测，不是另开m20248的v8n8/v9 slow全池评测。

**10:57启动验收（UTC+8）**：Isaac已推进step100/3694，active64/64；
新两个session存活，旧m33000补测两个session均已取消；MjLab仍排队，未写为完成或通过。

### 2026-10-23：撤回H正式晋升并拟补齐m33000（历史计划，随后取消）

用户重新审慎选型：**当前正式Teacher研究基线仍为Baseline G m38999**（10-15_09-58-52 run）；
当时撤回m33000正式晋升、暂保留“H候选”；随后用户已彻底撤销该编号及本节计划，见文首最新决定。
此前“用户指定Baseline H”条目仅保留为决策历史，不表示已替代G或通过完整门禁。
既有训练默认Teacher路径、Student标签和实机权重均未改动。

按G/F既有协议补测m33000：Isaac完整clip64集，及对应MjLab progress-v2 64集。
复用`logs/automation/project_autopilot/fullclip_slow64_seed42_schedule.json`，SHA256
`5c39b453217c31b2d0c0c46a07ee6b1a11c24c46b0a28e8d47bc902866b637ad`；
MjLab复用`logs/automation/project_autopilot/lab01_fullclip64_20261018/schedule.json`及已有8条NPZ，
source hash一致、64个episode identity/start/terrain/level/variant/seed/quota不重新抽样。
该池只有8条独立motion，覆盖rough及普通/随机上下楼梯等8类，不含正式long_stair_course桶；
后者已有v8n8短时证据，不将此64集补测描述成覆盖所有长楼梯诊断。
两引擎mesh未认证逐点一致，不能把跨引擎差异直接归因网络。

计划GPU7运行Isaac完整clip，GPU6待ActionDynamics v8n8完整结束且无compute后运行MjLab；
不抢占、不停止正在进行的ActionDynamics评测或任何训练。输出均在H候选实体run的evals下，
使用`fullclip_slow64_m33000_metricsv2_20261023/modes/normal/`和
`lab01_fullclip64_m33000_progressv2_20261023/`，不覆盖G/F原结果。
评估目标包括完成/hardfail、kick/min与重复踢碰、support/slip、tracking及基座角速度/姿态误差，
不只看success；这些聚合误差不等价于专门的晃动频谱测量。待启动/结果验收后再下结论。

**启动安排（10:50，UTC+8）**：已创建Isaac session
`pecp_eval_hcandidate_m33000_fullclip64_g7_20261023`（GPU7）与MjLab session
`pecp_lab01_hcandidate_m33000_fullclip64_g6_20261023`（GPU6排队）。日志`logs/tmux/<session>.log`。
后者每30秒检查ActionDynamics m14000 v8n8的merged/summary.json存在且GPU6无compute，
才启动MjLab，最长等待6小时后报QUEUE_TIMEOUT退出；不杀现有评测，也不在忙卡并发执行。
原Teacher GPU0/1、GPU2/3及Student GPU4/5保持运行。

Isaac在sonic环境、显式GPU7/v9 train/G1/family off/现有libgomp preload下执行：

```bash
python scripts/perceptive_sonic/eval_teacher_general.py \
  --mode eval \
  --task Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance-PathHeightPred \
  --checkpoint <H候选run绝对路径>/model_33000.pt \
  --schedule logs/automation/project_autopilot/fullclip_slow64_seed42_schedule.json \
  --num_envs 64 --max_num_load_motions 64 --terrain_pack unseen --full_metrics --headless \
  --out_dir <H候选run绝对路径>/evals/fullclip_slow64_m33000_metricsv2_20261023/modes/normal
```

MjLab在`/opt/ci/ws0001/humanoid/perceptive_ws_env_0001`、ws_env_0001环境执行，
显式GPU6、MUJOCO_GL=egl、WARP_CACHE_PATH=/tmp/lab01_autopilot_cache/warp，
PYTHONPATH包含本仓库rsl_rl及MjLab根：

```bash
python -u scripts/eval.py --role teacher \
  --checkpoint-file <H候选run绝对路径>/model_33000.pt \
  --schedule /opt/ci/ws0001/ws_build_0001/oppo_grail/logs/automation/project_autopilot/lab01_fullclip64_20261018/schedule.json \
  --batch-size 64 --terrain-pack unseen --device cuda:0 \
  --contact-sidecar-manifest /opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train/reference_contact_events_manifest_v1.json \
  --out-dir <H候选run绝对路径>/evals/lab01_fullclip64_m33000_progressv2_20261023
```

64条转换schedule逐行identity/quota已核对一致，8条NPZ均存在。Teacher高度图策略不受Student深度时钟变更影响；
MjLab按本run agent.yaml重建并strict-state加载，保留预测参数但推理不要求训练标签。
尚未得到本轮完整结果；排队创建不等于MjLab已经完成物理验收，不提前写“门禁通过”。

### 2026-10-23：ActionDynamics hot-resume最新m14000双suite测评启动（GPU6,7）

用户指定`2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23`，
启动前最新已保存为`model_14000.pt`（另有13999/13749），固定本点评测，不追随训练后续保存。
本run仍在GPU2/3训练，未停训/恢复/改参数；GPU0/1另一Teacher及GPU4/5 F线DAgger也不动。
启动前GPU6/7均7MiB且无compute；上次H测评已结束，原会话保留，不清理服务或其它session。

task：`Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010`，
使用对应EvalEnvCfg及本run agent dump overlay，保留1053→280预测网络，不退回旧PathHeightPred。
确定性mean、FULL_METRICS=1、unseen、G1 encoder、family off，不修改原schedule/窗口。

| suite | GPU / env与motion load | motion及RUN_SCRIPT（前缀`logs/evals/schedules/`） | 本run下`evals/`输出 |
|---|---|---|---|
| v8n8 | 6 / 4096 | v8/test；`v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`，6批20758集 | `cross_attn_v8n8_m14000_actiondyn_rewardhot_metricsv2_20261023/` |
| v9 slow | 7 / 1024 | v9/train；`v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`，4批4096集 | `cross_attn_slowv9_m14000_actiondyn_rewardhot_metricsv2_20261023/` |

会话`pecp_eval_actiondyn_rewardhot_m14000_v8n8_g6_20261023`与
`pecp_eval_actiondyn_rewardhot_m14000_slowv9_g7_20261023`，后者错峰25秒。
日志`logs/tmux/<session>.log`。会话显式export CKPT/TASK/GPU/MAX_LOAD_MOTIONS/FULL_METRICS/
TERRAIN_PACK、motion绝对路径、family off、encoder g1、唯一OUT_ROOT及现有libgomp LD_PRELOAD，
直接运行现有batch脚本（其激活sonic与项目环境），未新增训练wrapper、未覆盖旧结果。

**与Baseline H的归因边界**：递归核对实际快照，terrain/curriculum一致；但reward并非完全一致：
action_rate_l2 −.05→−.1，新增track_sonic_anchor_ang_vel。网络同时新增raw action条件输入和
next-foot displacement/next-base velocity change两个6D输出（coef各1，尺度.02m/.1m/s/.5rad/s），
不是“只把action接入同一个旧头”的单变量。H累计33000更新、本点累计14000；
分别从25500/6500切换新swept/stumble reward，虽本阶段各约7500更新，总预算与早期reward历程不同。
两者保留相同Actor-L/FootQ/冻结SONIC及其余公共配置；LR dump差为各自hot-resume恢复值，非额外新调参。
后续可回答完整ActionDynamics方案是否接近/超过H，不能单凭胜负证明action输入的独立贡献。

当前只启动指定双Isaac suite，不宣称已改善；MjLab对照未完成，不能作为部署/跨引擎晋升结论。

**10:38启动复核（UTC+8）**：两个session存活，worker364771/365686分别在GPU6/7；
均确认overlay本run agent.yaml并打印m14000路径，slow已推进step100/300，
v8n8已完成4096 motions加载、仍在初始化，尚未观察到rollout step，不写成已完成评测。
原三路训练六PID138390/138391、139925/139927、331227/331228均保持存活。

### 2026-10-23：用户曾指定m33000为Baseline H（随后撤回，见文首）

**当时决定（已撤回）：Teacher研究基线更新为Baseline H**：
`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-22_12-28-44_pathheight_original_v9_swept2_target0_stumbledown05_hotresume25500_g67/model_33000.pt`，
网络构建以同目录`params/agent.yaml`为准；G m38999保留为历史基线与对照。
本次为用户明确的综合选型决定：优先低速通行、落脚支撑与少磕碰，认可H在这些方面的实际价值。
H的v8n8/slow success为92.273%/80.298%，touchdown support为.8422/.8501，kick/valid ep为1.1372/1.0283。

**“稳定性更好”的适用范围**：H两套短时评测的平均落脚支撑、无踢碰成功proxy及平均踢碰频率优于G；
不解释为所有稳定性指标全面领先。综合hardfail仍为3.507%（G2.910%），长楼梯和跟踪误差仍有退化；
完整clip与MjLab验收待补。保留下节原始横评及限制，不因命名晋升改写数值或宣称已通过未完成门禁。

此记录取代下文较早“暂不替换G”的选型状态。仅更新研究基线命名与日志，
不重命名run、不改历史快照、不切换现役Student实机权重、不追改已钉住G/F标签的训练，
也不自动修改Runner默认Teacher路径或启动H蒸馏；具体使用H的新训练仍应显式钉住上述checkpoint。

### 2026-10-23：m33000与Baseline E/F/G同协议横评——接触质量与低速领先，尚非全面最强

本条checkpoint为`2026-10-22_12-28-44_pathheight_original_v9_swept2_target0_stumbledown05_hotresume25500_g67/model_33000.pt`。
对照E为10-07_01-12-21 m22249、F为10-14_17-35-53 m28500、G为10-15_09-58-52 m38999。
统一采用metricsv2；E综合成功率为新版91.16%，不混用旧测评91.03%。
四者逐集episode身份、motion/start、terrain/level/variant、spawn/seed、scheduled steps和实际quota均一致，
均为deterministic_mean，behavior及SONIC tracking协议相同。
v8n8完整6批20758集，slow完整4批4096集；source schedule SHA256分别为
`953490508987850467fa73ae45952c4b8a8a7e170e4bef4db3baae75a0d18394`、
`295317ef738fa03d5d0c6dafd7052a3ebf4282d0a5cee7c0f775b263b2688151`。

| suite / Teacher | success %↑ | hard fail %↓ | 无踢碰成功proxy %↑ | kick/valid ep↓ | touchdown support↑ | slip m/s↓ | MPJPE-L mm↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v8n8 E m22249 | 91.160 | 3.411 | 30.222 | 1.3779 | .8016 | .05839 | 37.090 |
| v8n8 F m28500 | 91.671 | 3.319 | 32.007 | 1.2948 | .8137 | .05803 | 37.666 |
| v8n8 G m38999 | 92.572 | 2.910 | 34.271 | 1.2224 | .8209 | .05650 | 37.492 |
| v8n8 新m33000 | 92.273 | 3.507 | 37.650 | 1.1372 | .8422 | .05660 | 40.657 |
| slow E m22249 | 67.725 | 1.904 | 29.492 | 1.2283 | .8116 | .04523 | 35.276 |
| slow F m28500 | 75.391 | 1.758 | 31.543 | 1.2036 | .8169 | .04491 | 35.487 |
| slow G m38999 | 77.051 | 1.904 | 35.254 | 1.1125 | .8174 | .04387 | 36.712 |
| slow 新m33000 | 80.298 | 2.051 | 38.721 | 1.0283 | .8501 | .04379 | 37.756 |

**相对G的收益**：综合集support +2.13pp、kick/ep约−7.0%、无踢碰成功proxy +3.38pp；
repeat kicks1517→1345，kick/min15.50→14.48（按有效暴露时间，非仅回合分母变化）。
slow success +3.247pp，多完成133集，support +3.27pp、kick/ep约−7.6%；kick/min11.90→11.01。
slow普通上楼梯72.46→80.86%、随机上楼梯68.55→77.54%、random_grid75.98→81.84%。

**未补足的稳定性与运动质量**：综合success −.299pp，hardfail604→728（+ .597pp）；
长楼梯success71.97→68.44%、hardfail10.66→14.19%，rough success94.58→92.58%，L11 success91.86→90.91%。
综合MPJPE +8.4%，Vel/Acc误差7.400/2.338→7.919/2.530（mm/frame、mm/frame²）；
基座角速度误差.915→.988。平均倾角5.383→5.258°不能证明晃动已解决。
slow hardfail78→84，repeat kicks303→315，Vel/Acc4.739/1.378→5.047/1.465。

behavior complete：E/F/G/新综合分别20568/20589/20609/20558；slow均4096。
无踢碰proxy仅在完整behavior回合统计，kick按valid episode计，tracking按有效帧汇总，不能混淆分母。
配对motion-cluster bootstrap（3000次、seed42；综合2048 motions、slow128 motions）给出新−G的
success差95%区间：综合[−.64,+.03]pp、slow[+.81,+5.81]pp；综合hardfail差[+.35,+.86]pp。
这些区间仅描述固定策略/评测池的不确定性，不覆盖训练随机种子差异。

**选型结论**：m33000是本次四者中低速通行、平均落脚支撑和少踢碰的领先候选；
但综合硬失败、长楼梯与跟踪质量退化，暂不宣布全面最强，不自动替换G默认标签源。
完整clip及MjLab同池门禁尚未完成，不能继承G/F的既有验证。本轮仅分析/记录，未开新训练或测评。

来源：本run `evals/cross_attn_{v8n8,slowv9}_m33000_pathheight_rewardhot_metricsv2_20261023/merged/`；
E `cross_attn_{v8n8,slowv9}_m22249_metricsv2_20261019/merged/`；
F `cross_attn_v8n8_normal_m28500_baselinef_metricsv2_20261017/merged/`及
`cross_attn_slow_v9trainpool_0p2_0p6_m28500_baselinef_metricsv2_20261017/merged/`；
G `cross_attn_{v8n8,slowv9}_m38999_final_metricsv2_20261018/merged/`，各位于对应Teacher实体run下。

#### m33000是否可视为预测头消融？——忽略地形后仍不能做单变量归因

实际G与m33000的`params/{env,agent}.yaml`递归核对：

| 维度 | G m38999 | 新m33000 |
|---|---|---|
| 主策略 | FootQ、四路1024D、Actor-L、29维残差、冻结SONIC | 主动作接口/容量保持；新增辅助预测及共享表征监督 |
| 辅助监督 | 未启用这些预测项 | 当前参考路径高度coef .5；下一步sole height/contact/height scan分别1/1/.2；另有当前本体线速度估计coef1 |
| 地形（用户允许暂忽略） | 33列、旧boxes | 35列、修订boxes、新增discrete及比例变化 |
| 课程 | 无easy replay | reset时25%独立L0–2 replay，不驱动能力课程升降 |
| swept reward | 全程4帧、target .02m | 父run至25500为原合同；此后2帧、target 0m，weight仍+2、std .06 |
| stumble reward | ratio3，无地形路由 | 此后pyramid_stairs下楼梯ratio .5；其余3，weight −15、min_xy_force1不变 |
| 训练历程 | scratch谱系，m9000完整hot resume，末38999 | 独立scratch谱系，m25500完整hot resume并改reward，评测33000 |

本条**没有**新增anchor_ang_vel reward，也没有action_rate_l2提升至−.1；它们属于其它BaseAngVel/Rate010路线。
agent dump的LR .0001→.00003375是不同阶段与hot-resume恢复值，不能直接当作独立LR设计消融；
新增mean_smoothing两个coef均0，亦不记作有效损失变化。

因此可以称为“含预测辅助的完整方案与无预测基线的工程对比”，不能称为严格、或可因果解释的
“仅增加预测头消融”。即使暂忽略地形，easy replay、两项reward变化和不同训练预算/历程仍在；
特别是更严格的下楼梯stumble与更温和的swept本身就可能影响踢碰和落脚支撑。
如需更接近架构归因，父run改reward前的checkpoint对G更合适，但仍需明确课程/预算差异；
真正预测辅助消融须固定地形、课程、reward、训练预算和初始化协议，仅开关整套预测监督（多seed更稳妥）。
本条未授权/未启动该控制组。

### 2026-10-23：原PathHeightPred新reward阶段停训，m33000双suite测评启动

用户要求停止`2026-10-22_12-28-44_pathheight_original_v9_swept2_target0_stumbledown05_hotresume25500_g67`。
已核对精确session `pecp_teacher_pathheight_original_rewardhot_m25500_g67_20261022_retry2`，
仅使用`tmux kill-session -t`停止该会话；停前stdout为33138/35000，最新已落盘`model_33000.pt`。
未触发额外保存，33000之后未保存的更新未保留。rank143826/143827已退出，GPU6/7均回落至7MiB。
其余三路rank138390/138391、139925/139927、331227/331228存活，未停止或恢复任何其它训练。

父run为`2026-10-19_12-08-50_*pathheightpred_square35_easy25*scratch_dist2_g6g7`，
本阶段从其m25500 hot resume，故33000是继承后的累计迭代编号，不再额外相加25500。
保存点累计约33k更新，本阶段约7.5k；跨阶段曾修改swept与stumble reward，不能作为全程同reward训练。

固定评测本run的`model_33000.pt`，不使用父run末点，也不滚动追踪其它checkpoint。
task保持`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance-PathHeightPred`，
按同目录agent dump overlay，不切换ActionDynamics/BaseAngVel网络。
确定性mean、FULL_METRICS=1、TERRAIN_PACK=unseen、family off、G1 encoder，沿用历史固定schedule，未缩短评测窗口。

| suite | GPU / env与load | motion / RUN_SCRIPT（前缀`logs/evals/schedules/`） | OUT_ROOT（本run的`evals/`下） |
|---|---|---|---|
| v8n8 | 6 / 4096 | v8/test；`v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`，6批20758集 | `cross_attn_v8n8_m33000_pathheight_rewardhot_metricsv2_20261023` |
| v9 slow | 7 / 1024 | v9/train；`v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`，4批4096集 | `cross_attn_slowv9_m33000_pathheight_rewardhot_metricsv2_20261023` |

分别启动唯一会话`pecp_eval_pathheight_rewardhot_m33000_v8n8_g6_20261023`与
`pecp_eval_pathheight_rewardhot_m33000_slowv9_g7_20261023`，后者错峰25秒。
日志`logs/tmux/<session>.log`；会话内显式设置CKPT、TASK、GPU、MAX_LOAD_MOTIONS、FULL_METRICS、
TERRAIN_PACK、motion绝对路径、family off、encoder g1和OUT_ROOT，再直接运行对应现有batch launcher；
launcher激活sonic及项目环境，沿用现有libgomp的LD_PRELOAD，不安装依赖、不新增训练脚本。
结果尚未完成，不能据停训或训练步数判断性能；后续同m8000/m18749及G比较需标注reward阶段差异。
本次按用户要求先跑双Isaac suite；无额外空闲卡，MjLab对照未完成，不继承其它checkpoint的sim2sim门禁。

**09:52启动复核（UTC+8）**：两个唯一session均存活，worker318611/319495分别占GPU6/7，
显存约14.3/8.0GB；均打印本run `model_33000.pt`。
slow已推进step200/300；v8n8已完成4096 motions加载，仍在初始化，尚未观察到rollout step，
不将其写成已完成物理评测。其余三路六rank仍存活；保留原TB与其它会话，不等待全套结束。

### 2026-10-22：三端相机时序遗留问题审计与视觉重训记录

完整成因、三仓库实现位置、共同观测合同、验证层级与剩余差异见
Student日志：IsaacLab / MjLab / Deploy相机时序对齐（归档路径 `perceptive_sonic_student_train_log.md#camera-timing-alignment-20261022`）。
关键修正：旧`lazy_sensor_update=true`、camera period=1/30s在仅50Hz控制步访问数据的路径中，
CPU源码复现为每40ms刷新（25Hz），不是名义30Hz；这不是历史进程逐帧实测，额外访问可能改变实际节拍。
新Isaac/MjLab时钟由物理子步驱动并保留相位，CPU两秒均60帧，Tok10/skip3首尾约.9s。
部署仍经latest-frame→控制循环入队，卡顿可能丢中间帧；MjLab人工delay1与预处理差异也尚待闭环，
不能宣称三端已完成完整运行时或实机验收。旧文案“30Hz”应按名义配置理解。

HM Teacher不直接使用深度输入；Depth RSSM的Actor/干净深度监督则需遵循新时序合同，
标签仍保留自遮挡、仅关闭噪声，不因时钟修复改变监督定义。源码更新不会热更新已有进程。
下方12:32四路hot-resume表是当时状态，不表示GPU4/5目前仍由RSSM占用；
后续16:02已验收F线scratch DAgger在GPU4/5启动，详见Student对应记录。
本条仅补文档，不启停训练，不更新历史快照或评测结果，不将相机问题认定为实机不稳定的唯一原因。

### 2026-10-22：四路Teacher切换新reward并hot resume（已验收）

**12:32左右启动验收**：四路双rank均已加载指定checkpoint，`resume_load_optimizer=True`，
没有optimizer加载失败回退或Traceback；新旧env.yaml各仅3处差异：swept帧数、目标净空、stumble地形路由。
agent.yaml除resume/run/预算/checkpoint和将Actor LR设为ckpt原值外无差异，网络及辅助监督配置无差异。
GPU2/3新m6500的Adam最大step为130040（旧130020），GPU6/7新m25500为510040（旧510020），
进一步验证优化器不是从零开始。GPU4/5干净深度监督、自遮挡、噪声隔离配置不变；raw reward监督值自然随新reward变化。

| GPU | 新run（共同根 `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/`） | 已观察迭代 | rank PID |
|---|---|---:|---|
| 0,1 | `2026-10-22_12-26-45_pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01` | 12764/35000 | 138390/138391 |
| 2,3 | `2026-10-22_12-27-20_actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23` | 6511/35000 | 139925/139927 |
| 4,5 | `2026-10-22_12-28-07_depth_rssm_clean_v9_swept2_target0_stumbledown05_hotresume249_g45` | 251/35000 | 141783/141784 |
| 6,7 | `2026-10-22_12-28-44_pathheight_original_v9_swept2_target0_stumbledown05_hotresume25500_g67` | 25504/35000 | 143826/143827 |

四个session均存活、8个rank对应原GPU，三个TensorBoard服务及其他非目标会话保留。
仅启动验收，未等待训练完成，不宣称reward改动已有性能收益。

用户批准停止原四个精确tmux会话，并在原GPU续训；旧目录/快照保留，新建hot-resume目录以区分奖励阶段。
共同变化仅reward：swept帧4→2（0–0.1s）、target_clearance .02→0；stumble精确pyramid_stairs路由0.5，其余ratio3。
网络及辅助监督保持各路原合同，v9/train、地形35列/easy25、motion4096/rank、20s/horizon/RSI不变。
恢复模型/critic/std/optimizer及优化诊断，显式resume_load_optimizer=true，并将已有algorithm.learning_rate字段设为checkpoint保存的Actor LR，防止加载后默认值覆盖。
仿真状态/RNG/在途rollout不在checkpoint恢复合同内，不能当逐步完全连续；未落盘更新会丢失。
预算维持原35000总上限，CLI max_iterations=35000−checkpoint.iter，而非追加35000。

| GPU | 源run时间 | checkpoint | 每rank env/motion | 本次追加更新 |
|---|---|---|---|---|
| 0,1 | 2026-10-20_23-38-46 | model_12749.pt | 8192/4096 | 22251 |
| 2,3 | 2026-10-21_17-11-14 | model_6500.pt | 8192/4096 | 28500 |
| 4,5 | 2026-10-22_11-24-52 | model_249.pt | 4096/4096 | 34751 |
| 6,7 | 2026-10-19_12-08-50 | model_25500.pt | 8192/4096 | 9500 |

#### GPU01：pecp_teacher_pathheight_baseangvel_rewardhot_m12749_g01_20261022_retry2

源run：`2026-10-20_23-38-46_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_pathheightpred_baseangvel_rate010_square35_easy25_actorscale2048_1024_1024_env8192_motion4096_35k_scratch_dist2_g0g1`；launch log：`logs/launch/pecp_teacher_pathheight_baseangvel_rewardhot_m12749_g01_20261022_retry2.log`。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export 'PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train'
export 'LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0'
export 'PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off'
export 'CUDA_VISIBLE_DEVICES=0,1'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  '--distributed' \
  '--distributed_motion_shard' \
  '--task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-BaseAngVel-Rate010' \
  '--num_envs=8192' \
  '--headless' \
  '--experiment_name=g1_perceptive_sonic_teacher_delta_a_intent' \
  '--logger=tensorboard' \
  'env.episode_length_s=20.0' \
  'env.commands.motion.max_num_load_motions=4096' \
  'env.commands.motion.motion_family_sampling=null' \
  'env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false' \
  'env.scene.terrain.terrain_generator.use_cache=false' \
  '--max_iterations=22251' \
  '--run_name=pathheight_baseangvel_v9_swept2_target0_stumbledown05_hotresume12749_g01' \
  '--resume' \
  '--load_run=2026-10-20_23-38-46_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_pathheightpred_baseangvel_rate010_square35_easy25_actorscale2048_1024_1024_env8192_motion4096_35k_scratch_dist2_g0g1' \
  '--checkpoint=model_12749.pt' \
  'agent.resume_load_optimizer=true' \
  'agent.algorithm.learning_rate=0.00003375000233063474' \
  2>&1 | tee 'logs/launch/pecp_teacher_pathheight_baseangvel_rewardhot_m12749_g01_20261022_retry2.log'
```

#### GPU23：pecp_teacher_actiondyn1053_280_rewardhot_m6500_g23_20261022_retry2

源run：`2026-10-21_17-11-14_postrack_d2cv9_footq_pathprog050_sweptw2_pathheight_actiondyn1053_280_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g2g3`；launch log：`logs/launch/pecp_teacher_actiondyn1053_280_rewardhot_m6500_g23_20261022_retry2.log`。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export 'PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train'
export 'LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0'
export 'PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off'
export 'CUDA_VISIBLE_DEVICES=2,3'
export 'PERCEPTIVE_SONIC_MOTION_ENCODER=g1'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  '--distributed' \
  '--distributed_motion_shard' \
  '--task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010' \
  '--num_envs=8192' \
  '--seed=42' \
  '--headless' \
  '--logger=tensorboard' \
  'env.episode_length_s=20.0' \
  'env.commands.motion.max_num_load_motions=4096' \
  'env.commands.motion.motion_family_sampling=null' \
  'env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false' \
  'env.scene.terrain.terrain_generator.use_cache=false' \
  '--max_iterations=28500' \
  '--run_name=actiondyn1053_280_v9_swept2_target0_stumbledown05_hotresume6500_g23' \
  '--resume' \
  '--load_run=2026-10-21_17-11-14_postrack_d2cv9_footq_pathprog050_sweptw2_pathheight_actiondyn1053_280_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g2g3' \
  '--checkpoint=model_6500.pt' \
  'agent.resume_load_optimizer=true' \
  'agent.algorithm.learning_rate=0.000022500002160086296' \
  2>&1 | tee 'logs/launch/pecp_teacher_actiondyn1053_280_rewardhot_m6500_g23_20261022_retry2.log'
```

#### GPU45：pecp_teacher_depth_rssm_clean_rewardhot_m249_g45_20261022_retry2

源run：`2026-10-22_11-24-52_depth_rssm_teacher_v9_tok10stack_cleanlabels_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_35k_scratch_dist2_g4g5`；launch log：`logs/launch/pecp_teacher_depth_rssm_clean_rewardhot_m249_g45_20261022_retry2.log`。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export 'PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train'
export 'LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0'
export 'PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off'
export 'CUDA_VISIBLE_DEVICES=4,5'
export 'PERCEPTIVE_SONIC_MOTION_ENCODER=g1'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  '--distributed' \
  '--distributed_motion_shard' \
  '--task=Unitree-G1-29dof-Perceptive-Sonic-Depth-RSSM-PPO-Tok10Stack' \
  '--num_envs=4096' \
  '--seed=42' \
  '--headless' \
  '--logger=tensorboard' \
  'env.episode_length_s=20.0' \
  'env.commands.motion.max_num_load_motions=4096' \
  'env.commands.motion.motion_family_sampling=null' \
  'env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false' \
  'env.scene.terrain.terrain_generator.use_cache=false' \
  '--max_iterations=34751' \
  '--run_name=depth_rssm_clean_v9_swept2_target0_stumbledown05_hotresume249_g45' \
  '--resume' \
  '--load_run=2026-10-22_11-24-52_depth_rssm_teacher_v9_tok10stack_cleanlabels_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_35k_scratch_dist2_g4g5' \
  '--checkpoint=model_249.pt' \
  'agent.resume_load_optimizer=true' \
  'agent.algorithm.learning_rate=0.000050625003495952114' \
  2>&1 | tee 'logs/launch/pecp_teacher_depth_rssm_clean_rewardhot_m249_g45_20261022_retry2.log'
```

#### GPU67：pecp_teacher_pathheight_original_rewardhot_m25500_g67_20261022_retry2

源run：`2026-10-19_12-08-50_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_pathheightpred_square35_easy25_actorscale2048_1024_1024_env8192_motion4096_35k_scratch_dist2_g6g7`；launch log：`logs/launch/pecp_teacher_pathheight_original_rewardhot_m25500_g67_20261022_retry2.log`。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export 'PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train'
export 'LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0'
export 'PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off'
export 'CUDA_VISIBLE_DEVICES=6,7'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  '--distributed' \
  '--distributed_motion_shard' \
  '--task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance-PathHeightPred' \
  '--num_envs=8192' \
  '--headless' \
  '--experiment_name=g1_perceptive_sonic_teacher_delta_a_intent' \
  '--logger=tensorboard' \
  'env.episode_length_s=20.0' \
  'env.commands.motion.max_num_load_motions=4096' \
  'env.commands.motion.motion_family_sampling=null' \
  'env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false' \
  'env.scene.terrain.terrain_generator.use_cache=false' \
  '--max_iterations=9500' \
  '--run_name=pathheight_original_v9_swept2_target0_stumbledown05_hotresume25500_g67' \
  '--resume' \
  '--load_run=2026-10-19_12-08-50_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_pathheightpred_square35_easy25_actorscale2048_1024_1024_env8192_motion4096_35k_scratch_dist2_g6g7' \
  '--checkpoint=model_25500.pt' \
  'agent.resume_load_optimizer=true' \
  'agent.algorithm.learning_rate=0.00003375000233063474' \
  2>&1 | tee 'logs/launch/pecp_teacher_pathheight_original_rewardhot_m25500_g67_20261022_retry2.log'
```

GPU0/1与2/3首启因Hydra未声明字段的override语法退出，未进入训练；日志保留。
retry1追加字段仍被Isaac配置类拒绝，亦未进入训练。实际retry2使用已有 `agent.algorithm.learning_rate` 字段传入ckpt原LR；不新增配置字段，不修改算法源码。GPU4/5与6/7直接使用此已修正命令，未运行前两次失败命令。

### 2026-10-22：stumble按地形类型路由（未重启训练）

Teacher/Student 的 `foot_stumble` 新增显式 `terrain_ratio_overrides={"pyramid_stairs":0.5}`。
仅普通下楼梯使用 `||F_xy|| > 0.5*|F_z|`；其他地形仍为3倍，包括inverse及random楼梯。
保留严格大于、1N横向力抗抖门槛、逐足计数、原奖励权重和当前步接触力口径。
函数未传路由时保持旧行为；网络监督和评测kick事件定义未改。36项相关回归PASS。
未热更新或重启现有训练；后续启动读取新配置。

### 2026-10-22：收窄 swept clearance 奖励（仅源码配置，未重启训练）

按用户要求，Teacher/Student 的 swept clearance 奖励统一由4帧 `[t,t+0.1,t+0.2,t+0.3]`
缩为2帧 `[t,t+0.1]`，`target_clearance` 由0.02m降至0m；足底达到查询路径最高地面即可获得完整Gaussian分数。
weight=+2、std=0.06、实际摆动载荷门控、地形屏蔽和其余reward保持不变。
仅改奖励配置及函数默认值：网络路径高度监督仍为4帧/8维，RSSM及其他重建/预测标签、损失与网络不改。
新增奖励/监督隔离回归，连同奖励数学和路径标签测试共47 PASS。
未修改历史run快照，未停止、重启或热更新任何活动训练；已运行进程仍使用启动时配置，新默认在后续启动时生效。

### 2026-10-22：干净监督视觉depth_rssm_teacher长训（GPU4,5）

用户批准双rank、每rank4096env/4096motion，从零训练视觉RSSM单阶段PPO；v9/train、seed42、预算35000更新。
不resume旧smoke/HM RSSM/Teacher/DAgger模型或优化器；仅加载官方冻结SONIC。
reward/terrain/curriculum/主PPO沿用之前HM RSSM `2026-10-22_01-56-50_*rssm_wmloco_v1*dist2_g4g5`，
规模按用户指定由每rank8192env改4096env。视觉采用Tok10 stack CNN/ProprioQ，h256/xi128/feedback64，Actor-L输入1088D。
Actor/WM输入保留原噪声；监督为干净raw depth576、本体真值93、raw reward/contact，不回退带噪观测。
同一相机自遮挡mesh保留，目标仅绕过噪声/blur/随机delay，保留crop/normalize。
24真实steps/update、TBPTT5+5+5+5+4、35列square/easy25、20s/horizon/RSI rebase不变。
启动前GPU4/5均空闲，GPU0/1、2/3、6/7六个训练PID均存活；没有新停止或重启其他会话。
session：`pecp_depth_rssm_teacher_clean_v9_env4096_motion4096_35k_dist2_g4g5`；
stdout：`logs/launch/pecp_depth_rssm_teacher_clean_v9_env4096_motion4096_35k_dist2_g4g5_20261022.log`。
实际dump及首次更新验收待补，不把仅创建tmux当成功。

**启动验收通过**：实际run为
`2026-10-22_11-24-52_depth_rssm_teacher_v9_tok10stack_cleanlabels_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_35k_scratch_dist2_g4g5`。
已完成iteration0–2/35000并保存`model_0.pt`，两个rank均打印676D `rssm_labels`；首更新全局196608 transitions（4096×24×2），
iter0/1/2约14.11/10.92/11.22s。rank PID67204/67205分别主用GPU4/5，主进程显存采样约35044/32372MiB。
实际env/agent dump对照HM run：有效rewards零差异（仅额外显式null的旧swing项）、terrain generator与curriculum全字段一致；
algorithm字典完全相同，init/min/max std及可学习std设置一致。各4096env/4096motion、双rank分片、v9/train、
resume=false、35000预算、RSI rebase/horizon sampling均通过断言检查。
标签配置`rssm_clean_reconstruction_targets`、geometry=depth、sensor=camera、noise=None、enable_corruption=false；
同一相机31个mesh路径保留机器人自遮挡，Actor原noised history保持10帧skip3，不取消其噪声。
iter2 WM深度/本体/contact损失约.0428/.4157/.2434，PPO KL=.0092，已进入实际联合更新、非仅dump配置。
启动前RSSM/干净标签专项16 PASS；本次首次更新同时验收修正版GPU标签通路。
GPU0/1、2/3、6/7原六训练PID均存活；不等待训练结束、不恢复HM RSSM、不改部署。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Depth-RSSM-PPO-Tok10Stack \
  --num_envs=4096 --max_iterations=35000 --seed=42 --headless \
  --run_name=depth_rssm_teacher_v9_tok10stack_cleanlabels_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_35k_scratch_dist2_g4g5 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_depth_rssm_teacher_clean_v9_env4096_motion4096_35k_dist2_g4g5_20261022.log
```

### 2026-10-22：RSSM监督噪声审计与干净标签修正（未启动训练）

用户要求所有WM重建/预测监督无噪声。审计确认此前视觉smoke将Actor的带噪深度和本体输入detach后当作目标；
高度图RSSM的本体目标也带观测噪声。detach并不去噪，因此此前smoke仅代表工程链路通过，不代表干净监督通过。
已在环境侧新增`mdp/rssm_targets.py`独立真值通道，经`rssm_labels/foot_scans`仅供loss存储；
Actor/WM输入的噪声和相机延迟保持不变，不向编码器泄漏干净目标。
深度标签从同一camera原始`distance_to_image_plane`读取，跳过全部噪声/blur/随机delay，只做确定性crop/resize/clip/normalize；
标签为最新30Hz相机采样，不假称每个50Hz控制步重新采样。93D本体标签从仿真实际状态/实际last action直接构造，
顺序与PolicyCfg一致；HM来自真实scanner，contact/reward仍为原真实力阈值/原始过渡回报。
视觉676D/高度图356D标签均detach、无效mask；缺失/旧7D标签立即报错，绝不fallback到带噪输入。
WM encoder接口不再返回可被误用的带噪“targets”；Actor/WM网络尺寸、奖励、课程、动作时序不改。
34项CPU回归PASS，含raw深度确定性、本体真值/重力坐标、干净标签不影响Actor、无噪声fallback、真实PPO更新。
本次不启停任何训练；此前checkpoint/TB/params均保留原样，不追改旧实验合同。
修正版尚未追加GPU smoke，后续正式训练前需重验环境标签通道。完整合同见RSSM架构文档10.1节。

### 2026-10-22：停止高度图RSSM，视觉depth_rssm_teacher单rank smoke10（GPU4）

按用户明确要求，停止精确会话`pecp_teacher_v9_rssm_wmloco_v1_env8192_motion4096_35k_dist2_g4g5`，
约3051/35000，最新已保存`model_3000.pt`；原run、TB和checkpoint保留，不恢复该训练。
GPU4/5释放，GPU0/1、2/3、6/7原六PID均复核存活。
视觉RSSM单阶段Teacher改用统一Teacher日志根`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/`，
默认run_name=`depth_rssm_teacher`；配置默认值已修改，后续训练无需依赖软链接或手动迁移目录。
本次仅GPU4单rank，v9/train、4096env/4096motion、10次更新，scratch、resume=false；
仅加载官方冻结SONIC，不加载任何Teacher/DAgger/PPO权重或优化器。
task=`Unitree-G1-29dof-Perceptive-Sonic-Depth-RSSM-PPO-Tok10Stack`，
Tok10堆叠CNN/ProprioQ与RSSM h256/xi128/feedback64/TBPTT5；奖励/35列/easy25沿用当前RSSM配置。
session=`pecp_depth_rssm_teacher_env4096_motion4096_smoke10_g4`，
stdout=`logs/launch/pecp_depth_rssm_teacher_env4096_motion4096_smoke10_g4_20261022.log`。
run_name=`depth_rssm_teacher_v9_tok10stack_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_smoke10_scratch_g4`。
启动验收待补；本次须完整验证iter0–9、finite损失、checkpoint与自然退出，不自动转长训。日志配置修改后CPU专项3 PASS。

首启在加载官方冻结SONIC时退出，未进入更新：官方release含未配置的teleop encoder，
新strict加载器误判为策略恢复。修正为要求当前启用SONIC参数完整，仅忽略多余encoder命名空间，
视觉Actor/Critic/RSSM恢复仍必须完整；加入多余teleop回归，相关CPU30 PASS。
首启日志虽打印`SMOKE_TRAIN_EXIT=0`，实际含Traceback且无iteration，明确判失败，不以退出码代替学习验收。
确认GPU4自然释放后同参数scratch retry1：session/log/run_name均增加`_retry1`（log为`..._retry1_20261022.log`），
不resume失败run；以下命令为首启合同，retry1仅上述名称后缀不同。其他训练不操作。

**smoke最终验收通过**：有效run为
`2026-10-22_11-01-38_depth_rssm_teacher_v9_tok10stack_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_smoke10_scratch_g4_retry1`。
完整执行iter0–9共10次更新，总983040 transitions；保存`model_0.pt`和`model_9.pt`。
stdout无Traceback，记录`SMOKE_TRAIN_EXIT=0`；PID49236随后自然退出，GPU4/5均回到约7MiB。
其他GPU0/1、2/3、6/7原六训练PID仍存活；不自动重启高度图RSSM或开启视觉长训。
实际dump核验：4096env/4096motion、v9/train、resume=false、10通道/no-temporal、ProprioQ；
depth帧skip3/相机延迟0–1保留。Actor首层[2048,1088]、depth首卷积[32,10,3,3]、WM decoder末层[672,256]。
有效reward逐字段与高度图RSSM一致，唯一旧字段差异是显式null的`foot_swing_clearance_gaussian`；
terrain generator/curriculum完全一致。未引入Teacher动作或latent标签。
CPU读取ckpt0/9：所有浮点参数有限，冻结SONIC44个tensor逐项不变，RSSM31个tensor变化，depth CNN也已更新。
TB中25个WM/核心PPO标量均有连续step0–9、全部finite；证据
`logs/automation/depth_rssm_smoke10_retry1_20261022_summary.json`。

| smoke指标 | iter0 | iter9 |
|---|---:|---:|
| WM深度MSE（归一化） | .210568 | .014701 |
| WM本体MSE | .523772 | .115657 |
| WM原始reward MSE | .028074 | .006051 |
| WM contact BCE | .650770 | .183646 |
| WM KL（非PPO KL） | .106866 | .464656 |
| 接触accuracy / 切换时accuracy | .60483 / .58852 | .92774 / .60060 |
| PPO KL | .010739 | .013206 |
| feature gate | .04916 | .04225 |

Actor LR约2e−4；末次约10.82s/iter。iter0首minibatch PPO→GRU梯度为0（动作输出层零初始化），
iter9为3.47e−4，WM辅助为.1096，比例约315.9（rank-local首minibatch、clip前探针）。
说明动作反馈和联合训练链路有效；总体接触accuracy不能代替切换时能力，短smoke不证明长期控制或泛化优胜。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Depth-RSSM-PPO-Tok10Stack \
  --num_envs=4096 --max_iterations=10 --seed=42 --headless \
  --run_name=depth_rssm_teacher_v9_tok10stack_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env4096_motion4096_smoke10_scratch_g4 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_depth_rssm_teacher_env4096_motion4096_smoke10_g4_20261022.log
smoke_exit=${PIPESTATUS[0]}
printf 'SMOKE_TRAIN_EXIT=%s\n' "$smoke_exit" | tee -a logs/launch/pecp_depth_rssm_teacher_env4096_motion4096_smoke10_g4_20261022.log
exit "$smoke_exit"
```

### 2026-10-22：v9 RSSM高度图Teacher双rank scratch长训（GPU4,5）

按用户指令，仅停止GPU4的v7 ActionDynamics会话
`pecp_teacher_v7_actiondyn_baseangvel_rate010_env8192_motion4096_g4`；停止前约3216/35000，
最新已保存`model_3000.pt`，原run及所有产物保留。GPU4随后释放；GPU0/1、2/3、6/7原六个训练PID均存活。
新开RSSM WM-LOCO v1高度图Teacher，不resume v7、ActionDynamics或smoke权重/优化器。
对照`2026-10-21_17-11-14_*actiondyn1053_280*dist2_g2g3`，使用相同v9/train、双rank各8192env/4096motion、
seed42、35000更新、Actor-L隐藏层、BaseAngVel/Rate010奖励、35列square/easy25和20s/RSI/horizon合同。
唯一实验包是RSSM架构及其必要的时序训练/重建目标：Actor输入1088、h256/xi128/feedback64、TBPTT5保留尾段；
替代旧PathPred/ActionDynamics损失。原随机打散梯度诊断关闭，采用RSSM时序GRU梯度诊断；不改主PPO超参。
session：`pecp_teacher_v9_rssm_wmloco_v1_env8192_motion4096_35k_dist2_g4g5`；
stdout：`logs/launch/pecp_teacher_v9_rssm_wmloco_v1_env8192_motion4096_35k_dist2_g4g5_20261022.log`。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4,5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-RSSM-WMLoco-V1 \
  --num_envs=8192 --max_iterations=35000 --seed=42 --headless \
  --run_name=postrack_d2cv9_footq_pathprog050_sweptw2_rssm_wmloco_v1_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_teacher_v9_rssm_wmloco_v1_env8192_motion4096_35k_dist2_g4g5_20261022.log
```

**启动验收**：实际run为`2026-10-22_01-56-50_postrack_d2cv9_footq_pathprog050_sweptw2_rssm_wmloco_v1_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5`，
已完成iteration0–2/35000并保存`model_0.pt`；两rank PID189254/189255，GPU4/5总显存约39.1/35.9GB。
首次更新全局393216 transitions（8192×24×2）；iter0/1/2约12.47/9.73/9.80s。
实际params与指定ActionDynamics run递归比对：env仅三组训练监督观测不同；rewards、curriculum、terrain全字段相同。
agent除RSSM网络/辅助损失/时序诊断和run_name外无差异，预算35000、resume=false、主PPO参数不变；
v9目录18562motion按rank切为9281/9281目录池，各载4096motion，未混入v7。
iter2归一化重建height/proprio/reward/contact损失约.0358/.4114/.0075/.2345，PPO KL=.0069，均有限。
启动阶段GRU辅助梯度仍明显强于PPO梯度（iter1约2019.6倍，rank-local首minibatch探针），
只记录为长期训练观察项，不据此擅自改权重，也不将启动通过视作控制性能提升。
GPU0/1、2/3、6/7原六PID均复核存活；初始化图形Foundation错误未阻塞实际CUDA仿真/学习，无中途重启。
按用户授权开始长训，验收后返回，不等待训练完成，不切换部署。

### 2026-10-22：RSSM WM-LOCO v1实现与10 iter smoke（GPU5）

用户要求按 `docs/perceptive_sonic_rssm_teacher_wmloco_v1.md` 实现并以8192env/4096motion跑10次更新。
GPU4原v7训练仍活跃，用户明确改选空闲GPU5；不停止GPU4或其余Teacher。
独立task `Unitree-G1-29dof-Perceptive-Sonic-Teacher-RSSM-WMLoco-V1`，
保留当前BaseAngVel/Rate010奖励/TripleGAE Critic、35列square/easy25/20s/RSI/horizon合同，v9/train。
仅新增Teacher RSSM，不实现Student视觉RSSM或直接真机导出；不声称复现原论文数值。
独立WM encoder256、h256、Gaussian xi128、LayerNorm feedback64/gate初值.05，Actor-L输入1088、隐藏层[2048,1024,1024]。
过去已执行PD目标与过去参考条件驱动转移；后验均值驱动记忆，decoder-only采样。
重建当前HM/proprio/上一过渡raw reward/contact，四项权重1、RSSM KL .01；替代原PathPred辅助项，不额外叠加。
连续24步真实序列按5+5+5+5+4 TBPTT，不打散时间、不丢尾段、不生成虚拟PPO轨迹；联合Adam无重复参数。
CPU回归49 PASS，覆盖两轮真实TripleGAE更新、reset/reload、raw reward时序、old mean重算一致、梯度截断和checkpoint roundtrip，
另覆盖训练标签不进入Actor与Runner最终PD目标条件化。
session：`pecp_teacher_rssm_wmloco_v1_env8192_motion4096_smoke10_g5`；
stdout：`logs/launch/pecp_teacher_rssm_wmloco_v1_env8192_motion4096_smoke10_g5_20261022.log`。
初始化已创建8192env并加载v9的4096motion；最终10次更新及退出状态验收待补，不把仅启动当成功。

首启在首次act前向退出：WM reference encoder误把配置字典中未选用的通道计入维度（1480 vs实际640）。
修正为仅按 `motion_ref_names` 计算，新增含未选通道的回归；失败run/log保留，无学习更新，不resume其状态。
确认GPU5进程自行退出并释放后，以相同参数scratch retry1：session原名加`_retry1`，stdout原名加`_retry1_20261022.log`；
run_name原名加`_retry1`。其他训练未停止或重启。

**smoke最终验收**：有效run为 `2026-10-22_01-44-05_postrack_d2cv9_footq_sweptw2_rssm_wmloco_v1_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_smoke10_scratch_g5_retry1`。
完整执行step0–9共10次更新（总1966080 transitions），保存 `model_0.pt`、`model_9.pt`；随后进程自然退出、GPU5释放。
原GPU0/1、2/3、4、6/7训练均保留。smoke PID177752，更新中主显存约37.3GiB，末次约10.02s/iter。
逐字段dump比对BaseAngVel/Rate010：rewards/curriculum/terrain零差异；单rank8192env/4096motion、v9/train，Actor首层实际[2048,1088]。
CPU读取ckpt0/9：全部浮点模型tensor有限；冻结SONIC的44个tensor逐项完全相同，RSSM有31个tensor更新。
TB核验所有记录的WM与核心PPO标量均有连续10个finite样本，证据：`logs/automation/rssm_smoke10_20261022_summary.json`。
采样重建HM MSE .24482→.01158、proprio MSE .52251→.10568、reward MSE .02686→.00565、contact BCE .63475→.15685；
RSSM KL .12723→.51902（全程不等同policy KL），PPO KL .00786–.01095、actor LR2e−4。
HM RMSE .2424→.05381m、contact accuracy .62987→.93860，但接触切换accuracy仅约.6263，不能以overall准确率代替事件能力。
首次minibatch的PPO→GRU梯度为0（Actor输出层零初始化），后续非零；iter9 GRU的PPO梯度范数2.89e−4、
WM辅助6.24e−2、比值约216。说明反馈参与联合优化，但辅助梯度在该参数块明显更强，长期训练前需复核loss平衡，
不能把10步数值通过当作已解决KL坍缩、长期稳定或控制优胜。门控末值约.04344，RSSM KL活跃维比例1.0只是短窗信号。
不启动后续长训、不跑正式策略eval、不切换部署。训练入口退出码仅打印在临时pane、未写入tee日志，
故不伪造持久化的EXIT=0证据；最终checkpoint/TB完整与进程自然退出已独立验证。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-RSSM-WMLoco-V1 \
  --num_envs=8192 --max_iterations=10 --seed=42 --headless \
  --run_name=postrack_d2cv9_footq_sweptw2_rssm_wmloco_v1_h256_xi128_feedback64_tbptt5_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_smoke10_scratch_g5 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-21：旧/新PathHeight预测方案同期TB对照（共同step0–1719）

按用户要求CPU-only导出，不停止或修改训练。新run `2026-10-21_17-11-14_*actiondyn1053_280*dist2_g2g3`，
旧run `2026-10-20_23-38-46_*pathheightpred_baseangvel_rate010*dist2_g0g1`。
实际params递归比较：env仅 `observations.foot_future_path_height.targets.params.include_physical_state` 不同；
agent仅run_name、新预测开关及两项loss/三个归一化尺度不同。奖励、地形、课程、v9/train、seed、每rank8192env/4096motion、
双rank分片、rollout24、PPO优化超参与预算均相同。属于“旧预测方案 vs 新动作条件+扩展监督方案”的受控对照，
不是单独检验动作输入、某个输出或loss的消融。单训练seed、不同GPU/并发负载，不声称统计确定性或wall-time单变量收益。

导出使用 `scripts/perceptive_sonic/analysis/export_tb_scalars_csv.py <run> --step-stride 1
--start-step-tag Train/mean_reward --end-step-tag Train/mean_reward --raw-tag-names --out <run>/tb_export/<以下文件>`：
新 `tb_scalars_stride1_actiondyn_new_step1719_20261021.csv`（711 tags，1720连续行step0–1719）；
旧 `tb_scalars_stride1_pathheight_old_step7845_20261021.csv`（671 tags，7846连续行step0–7845）。
只比较共同0–1719，主reward/KL/LR/transition-valid均1720项finite；活跃event导出为读取时快照，后续新增step不混入本结论。
CSV按既有工具对低频项前值填充；以下控制与预测指标为250-update均值，不拿稀疏梯度填充值当独立样本。

| window / 指标 | 旧预测 | 新预测 |
|---|---:|---:|
| 0–249 reward / terrain | 48.284 / 2.5819 | 47.907 / 2.5829 |
| 500–749 reward / terrain | 45.056 / 4.2830 | 45.975 / 4.3004 |
| 1000–1249 reward / terrain | 48.014 / 5.0864 | 49.323 / 5.1957 |
| 1470–1719 mean reward | 50.0930 | 50.9123 |
| 同窗 mean episode length（step） | 337.9436 | 340.4502 |
| 同窗 terrain / competence | 5.6734 / 7.3737 | 5.7205 / 7.4016 |
| 同窗 bad_orientation | .06906 | .06767 |
| 同窗 no-progress termination | .10697 | .08557 |
| 同窗 anchor linear / angular velocity error | .45211 / 1.12008 | .44242 / 1.11838 |
| 同窗 action_rate reward | −.33781 | −.32078 |
| 同窗 KL / actor LR / std-min | .01500 / 4.6e−5 / .10716 | .01473 / 5.0e−5 / .10941 |
| 同窗 learning time（s） | 4.2991 | 4.6478 |

控制端为轻微正向：后续三个窗口reward略高、课程略快；末窗no-progress降低2.1404pp（约20%相对降幅），
bad-orientation仅降低.1389pp，基座角速度误差几乎持平，尚不能叫显著稳定性提升。训练终止率不等于正式eval失败率。
reward记录不是固定状态分布指标；两策略已访问不同状态、不同课程难度，因此不把训练reward差直接当泛化提升。

原辅助任务末250-update比较：

| 指标 | 旧 | 新 |
|---|---:|---:|
| 路径高度MSE（归一化） | .03321 | .04321 |
| next sole RMSE / persistence（m） | .01290 / .01254 | .01528 / .01303 |
| next scan RMSE / persistence（m） | .03155 / .01238 | .03552 / .01275 |
| 接触F1 / 切换时accuracy | .98310 / .73510 | .98369 / .74571 |
| 当前速度估计RMSE（m/s） | .08487 | .08704 |

新网络并非所有预测都更好：路径、足下高度、高程图与当前速度误差更高；足下高度和高程图仍不及persistence。
这些是各自on-policy状态上的误差，尚未用共同冻结状态集隔离解码质量，不能仅据loss变大证明任务梯度冲突。

新增物理预测末250-update：有效率99.5105%；足位移归一化MSE .008252 vs零变化 .548109；
基座速度变化MSE .089102 vs零变化 .890296。

| 物理量RMSE | 新预测 | 零变化persistence |
|---|---:|---:|
| 双足XY位移（m） | .001903 | .017023 |
| 双足Z位移（m） | .001624 | .008830 |
| 基座线速度变化（m/s） | .021840 | .063952 |
| 基座角速度变化（rad/s） | .180228 | .585029 |

显著变化子集的对应RMSE为.002821m/.002306m/.026115m/s/.185082rad/s，变化分量比例
38.78/41.73/61.55/91.14%；因此不是仅预测零获得低MSE，但不由此保证Actor会主动避免晃动。

结论：新方案早期有轻微控制收益和明确的新增动力学可学习信号，值得继续观察；尚无全面优于旧方案的证据。
KL/std/LR未显示当前已贴地失效，但这不是长期健康保证。后续在同训练预算下正式v8n8/slow评测并联看接触/风格，
再用共同状态集对照原辅助任务和预测损失的真实共享梯度；本次不改loss、不启停任务、不新增GPU评测。

### 2026-10-21：v9新版动作条件PathHeight Teacher（GPU2,3，双rank）

用户指定与GPU4 v7新版训练完全同任务，仅改v9/train与双rank；每rank8192env/4096motion。
task：`Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010`。
Actor-L与1053D→280D统一辅助预测、当前原始动作detach、原3D速度估计、BaseAngVel/Rate010奖励、
35列square与easy25课程全部沿用GPU4；scratch35k，不继承checkpoint/optimizer。
双rank总16384env，每update交互量为v7单rank两倍，不能视作等交互预算的数据集单变量消融。
session：`pecp_teacher_v9_actiondyn_baseangvel_rate010_env8192_motion4096_dist2_g2g3`；
stdout：`logs/launch/pecp_teacher_v9_actiondyn_baseangvel_rate010_env8192_motion4096_dist2_g2g3_20261021.log`。
启动前GPU2/3无compute，不清理已完成评测shell、不停止其他训练。

**启动验收（17:14）**：实体run `2026-10-21_17-11-14_postrack_d2cv9_footq_pathprog050_sweptw2_pathheight_actiondyn1053_280_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g2g3`。
已完成iter0、1/35000，首次新增足位移loss .3792、基座速度变化loss1.8425，iter1分别.1075/.4689；
单步约9.13s，辅助目标已进入真实update，不只存在于dump。
与GPU4实际params逐字段比对：reward/curriculum/terrain完全一致，agent仅run_name不同；
env仅v7→v9路径与rank0/world2分片字段不同。两个rank各9281条motion候选，各加载4096条，seed42/43。
GPU2/3 rank PID33055/33056；原GPU0/1、4、6/7训练保留。此前headless图形插件警告未阻塞学习，未因此重启。
预算35000、scratch、SONIC冻结、20s horizon/RSI rebase保持；首存周期500，当前不宣称已有checkpoint。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=2,3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010 \
  --num_envs=8192 --max_iterations=35000 --seed=42 --headless \
  --run_name=postrack_d2cv9_footq_pathprog050_sweptw2_pathheight_actiondyn1053_280_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g2g3 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-21：v7新版动作条件PathHeight Teacher（GPU4，单rank）

用户批准：对齐10-20_23-38-46 BaseAngVel/Rate010 run的全部奖励、35列square地形与25% easy课程，
仅更换v7/train和新版辅助预测网络，按指定单rank8192env/4096motion启动scratch，沿用35k更新预算。
Actor-L仍为1024D融合输入、[2048,1024,1024]、29维残差；辅助MLP输入1053D（融合特征+
当前原始SONIC+采样残差，scale/clip前detach），统一输出280D，新增真实双足位移6D和基座速度变化6D；
原3D当前速度估计保留，原辅助loss系数不变，新两项系数各1，物理量归一化.02m/.1m/s/.5rad/s。
不resume旧网络或optimizer。单rank使每update总transitions减半，不能把同iter当同交互预算对照。
新独立Env继承BaseAngVel奖励任务，仅替换571D训练标签；PPO保留角速度reward的style分组。
`action_rate_l2=-.1`、pelvis三轴角速度跟踪w1/std1，其余奖励、地形/课程不主动修改。

session：`pecp_teacher_v7_actiondyn_baseangvel_rate010_env8192_motion4096_g4`；stdout：
`logs/launch/pecp_teacher_v7_actiondyn_baseangvel_rate010_env8192_motion4096_g4_20261021.log`。
相关CPU回归40 PASS。

**启动验收（16:49）**：实体run为 `2026-10-21_16-46-40_postrack_d2cv7_footq_pathprog050_sweptw2_pathheight_actiondyn1053_280_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_g4`。
已完成iteration0、1/35000，单步约10.11s；新足位移与基座速度变化loss、原路径/状态与当前速度loss均实际记录，
新增persistence和changed子集指标已输出。PID635913仅GPU4，主显存约36.4GiB；原两路Teacher PID377655/377656、213887/213888存活。
实际env.yaml与指定10-20_23-38-46逐字段比对：`rewards {}`、`curriculum {}`、`scene.terrain {}`，完全一致。
env仅v9→v7路径、双rank→单rank分片字段、附加真实物理标签不同；agent仅run名、新预测开关和新增loss系数/归一化字段不同。
明确scratch，保存周期500；尚未到首存点，不写为已有checkpoint。仅验收运行与配置，不据早期loss判断性能优胜。

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=4
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v7/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export LD_PRELOAD=/opt/ci/ws0001/miniconda3/envs/sonic/lib/python3.11/site-packages/scikit_learn.libs/libgomp-e985bcbb.so.1.0.0
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PathHeightPred-ActionDynamics-BaseAngVel-Rate010 \
  --num_envs=8192 --max_iterations=35000 --seed=42 --headless \
  --run_name=postrack_d2cv7_footq_pathprog050_sweptw2_pathheight_actiondyn1053_280_baseangvel_rate010_square35_easy25_actorl_env8192_motion4096_35k_scratch_g4 \
  --logger=tensorboard agent.resume=false \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

### 2026-10-21 16:35：PathHeightPred Teacher最新m18749双suite测评启动

用户要求检查10-19_12-08-50 PathHeightPred run较m8000与Baseline G是否改善。
启动前最新落盘为 `model_18749.pt`，固定评测此点，不随训练后续保存滚动换checkpoint。
GPU2/3无compute，分别启动v8n8六批20758集、v9 slow四批4096集；GPU6/7本run训练不停止，GPU0/1新Teacher也不动。
task：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance-PathHeightPred`，
不是新ActionDynamics或BaseAngVel变体。采用原agent overlay、确定性mean、FULL_METRICS=1、unseen legacy discrete评测地形，
family off、G1 encoder；v8/test+load4096与v9/train+load1024均显式设置。
现有launcher `scripts/perceptive_sonic/launch_eval_teacher_batched_tmux.sh`，RUN_SCRIPT分别为
`logs/evals/schedules/v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`、
`logs/evals/schedules/v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`。
两者与m8000、G固定schedule相同，未缩短窗口或覆盖旧结果。
session：`pecp_eval_teacher_pathheightpred_m18749_v8n8_g2_20261021` 与
`pecp_eval_teacher_pathheightpred_m18749_slowv9_g3_20261021`；日志位于logs/tmux，分别后缀
`_20261021_163547.log`、`_20261021_163550.log`。
本run输出：`evals/cross_attn_{v8n8,slowv9}_m18749_pathheightpred_metricsv2_20261021/`。
启动验收：worker608267/608509占GPU2/3并进入初始化，原Teacher213887/213888与377655/377656仍在。
当前尚无完整结果，待全批check/merge后比较success/hardfail、踢碰/支撑/滑移和tracking；
不能从训练迭代数推断提升。本次仅双Isaac测评，m18749的MjLab未做，不继承其他checkpoint门禁。

> 记录每次 run 的结果、原因、针对性改动与关键配置。  
> **命名约定**：章节用 `YYYY-MM-DD` + 简短实验名（与 `RUN_NAME` / log 目录后缀对齐）；旧序号仅作备注，不以 `#N` 作标题。  
> 正文两大分支：**Direct Locomotion**（平铺 residual Teacher）与 **Hierarchical Intent–Control**（分层意图）。
> 新 run：对应分支末尾追加；索引表始终放在两大分支之外的文首。

---

## TensorBoard 曲线导出规范

用于横向比较 run 时，优先导出按真实训练 iteration 对齐的 train-step CSV，而不是直接按所有 scalar 的最大 step 截断。原因是部分 wall-clock 辅助 tag（如 `Train/mean_reward/time`、`Train/mean_episode_length/time`）的 step 不是 PPO iteration，直接全量导出会把 CSV 拉到远超实际训练步数。

推荐命令：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic

python scripts/perceptive_sonic/analysis/export_tb_scalars_csv.py \
  logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-25_21-48-21_pecp_kb_guidance_quantile_frontier_curr_20k_scratch_g2 \
  --out logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-25_21-48-21_pecp_kb_guidance_quantile_frontier_curr_20k_scratch_g2/tb_scalars_stride10_trainstep.csv \
  --step-stride 10 \
  --end-step-tag Curriculum/terrain_levels
```

---

说明：

- 输出为宽表 CSV：第一列 `step`，后续每列对应一个 scalar tag。
- `--step-stride 10` 表示每 10 个 PPO iteration 保存一次。
- 每个采样 step 使用该 tag 在当前 step 或之前的最新值，因此能对齐不同 logging cadence 的 tag。
- `--end-step-tag Curriculum/terrain_levels` 用真实训练 iteration 截断导出范围，避免 `/time` 类 tag 污染横轴。
- 若只想导出部分曲线，可追加 `--tag <完整tag>` 或 `--tag-prefix <前缀>`。
- **Lived 口径回填（2026-09-09）**：若 run **没有** `Diagnostics/mean_lived_episode_length_s`（旧 Isaac `Episode_Reward = mean(sum)/max_s`），导出时默认追加 `Episode_Reward_LivedApprox/* ≈ Episode_Reward * max_steps / Train/mean_episode_length`（即 `mean(sum)/mean(lived_s)` 近似；非 per-env `mean(sum_i/lived_s_i)`）。可用 `--no-lived-reward-approx` 关闭。已带 lived 诊断的新 run 会跳过回填。

---

## 正式评测口径（2026-08-20 起默认）

训后诊断 / 选 ckpt / Teacher↔Student 对照 **默认**走：

`logs/evals/schedules/v4_test_unseen_seed42/`  
（v4 **test** 分层 2,560 clips × 9 地形 = 23,040 ep；10×2304 env；`--terrain_pack unseen`）

- Mesh：`PECP_SONIC_UNSEEN_TERRAIN_CFG`。`by_split.unseen_terrain` = **`random_pyramid_stairs` / `random_inverse_pyramid_stairs`**（训练未见的随机级高），**不是**把均匀楼梯加难。
- `seen_geometry` = 其余 7 种训练 PECP（同一 unseen mesh）。
- Motion：`…/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/test`；`PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off`。
- 重建：`python scripts/perceptive_sonic/write_v4_test_eval_schedule.py --pack unseen --n-batches 10`
- 启动模板见该目录 `README.md` 或工程 skill §8.2。

**禁止**把本口径的 success 与下列旧数字混称同一 benchmark：`loco_seed42_v2`（loco 库、无 random-rise；如 `12-01-55@12948` 0.536）、`v4_test_seed42`（仅 7 种训练几何）。ACCAD 仍是动作 OOD 补充。

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/test
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
TERRAIN_PACK=unseen \
CKPT=/path/to/model.pt \
TASK=<与训练 task 族一致> \
GPU=2 MAX_LOAD_MOTIONS=256 FULL_METRICS=1 \
SESSION=pecp_eval_v4_unseen_<tag> \
RUN_SCRIPT=$PWD/logs/evals/schedules/v4_test_unseen_seed42/schedule_batches_2304/run_eval_batches.sh \
  bash scripts/perceptive_sonic/launch_eval_teacher_batched_tmux.sh
```

---

## 现行主线门控设计入口（KeyBody V3.1 Compact）

当前在训任务（`…V31-Compact-ClosedLoop[-Fixed1]-LegsOnly` + TripleGAE）的**完整门控逻辑**见文末：

**[KeyBody 现行门控逻辑设计（V3.1 Compact / 2026-09-01）](#keybody-现行门控逻辑设计v31-compact--2026-09-01)**

该节覆盖 Phase-A 置信度、TCRS relevance credit、课程 promote-only quality、expected-stance
物理门、反向 identity / low-relevance 保形、Compact 三桶与 TripleGAE 分区，以及「明确不是门控」
的边界。历史 R3a soft+level / FootholdActual path-safe 门控仍保留在各自实验节，不再当作现行契约。

**[TCRS hotpath 工程默认（2026-09-01 冻结）](#tcrs-hotpath-工程默认2026-09-01-冻结)** — 批量 metadata / 缓存 / 静默日志 / retries=0；Fixed1 collection ≈25 s。

---

## 实验索引

当前 Teacher 基线仍为 **Baseline G `model_38999.pt`**（2026-10-23用户彻底撤销H编号，m33000不晋升且补测已取消；改测BaseAngVel/Rate010 m20248，见文首）。PPB legs-only不晋升。
2026-10-19 已启动 PathHeightPred 四任务辅助预测 scratch，详见分支末尾。
索引状态为实验结果或注明日期的验收读数，不作实时进程看板。
Student 实验另见 Student 训练日志（归档路径 `perceptive_sonic_student_train_log.md`）。

| 日期 | 短名 | 状态 | 日志目录（摘要） | 备注 |
|------|------|------|------------------|------|
| 2026-10-23 | ActionDyn-OneSided scratch | 已过iter0–2，训练中 | `…/*actiondyn_onesided_support1_softlanding003_v9_square35_easy25_actorl_env8192_motion4096_35k_scratch_dist2_g4g5` | GPU4/5；Actor-L；双rank各8192env/4096motion；35k；接触−3/支撑−1/落地−.003 |
| 2026-10-20 | **PathHeightPred × BaseAngVel + rate−0.1 reward 消融 scratch**（GPU0,1） | **训练中**（iter 0 已过） | `…/2026-10-20_23-38-46_*pathheightpred_baseangvel_rate010_square35_easy25*35k_scratch_dist2_g0g1` | 相对 10-19 PathHeightPred：**仅** `action_rate_l2 −0.05→−0.1` + 新增 `track_sonic_anchor_ang_vel`（pelvis 三轴，w=1.0=线速度同权）；规模/网络/地形/课程/辅助loss 对齐；scratch 35k；task `…-PathHeightPred-BaseAngVel-Rate010`。preflight vs 12-08-50：**PASS**。 |
| 2026-10-19 | **SweptClearance + PathHeightPred + ProprioVelocity scratch；MeanSmooth暂缓** | **训练中**（10-19 15:28：iter 1178/35000；最新保存 `model_1000`）；每rank **8192 env / 4096 motion** | `g1_perceptive_sonic_teacher_delta_a_intent/2026-10-19_12-08-50_*pathheightpred_square35_easy25*dist2_g6g7` | Actor-L 独立辅助MLP四头（path8/next_sole2/next_contact2 BCE/next_scan256）+独立proprio速度头；35列boxes+discrete、25% easy replay；reward对齐G（29项不变），PPO新增5辅助loss 0.5/1.0/1.0/0.2/1.0；两平滑loss关闭。motion每rank **4096**（与G一致，非初稿2048）。 |
| 2026-10-16 | **PPB Stage-1 + E lower + swept/sidecar · legs-only scratch**（GPU6,7） | **已停**；末 `model_28749`；双suite验收完成，不晋升 | `g1_perceptive_sonic_teacher_delta_a_intent/2026-10-16_14-58-49_*ppbstage1_lower_sweptw2_sidecar_flatid03_legs*dist2_g6g7`（旧路径软链接） | 独立目标包：PPB Stage-1 11 项 + Baseline-E lower 4 项 + swept + 三项 sidecar，共 19 reward；Actor-L/FootQ/TripleGAE；12 腿关节残差、17 腰臂直接用冻结 SONIC；flat identity `.03` / 全图 variance `<1e-4`；strict-E 方格 discrete 地形；v9 train，每 rank **8192 env / 2048 motions**，scratch 30k。 |
| 2026-10-14 | **strict-E terrain × swept clearance w2 热 resume**（GPU0,1） | **已停**（末 `model_28500`；历史Baseline F，现由G接替） | `…/2026-10-14_17-35-53_*baselinee_sweptclr_w2_hotresume22249_15k*dist2_g0g1` | 对刚停的 strict-E hot resume 做真正单变量对照：从 E `model_22249` **完整 hot resume**（含 actor/critic/std/optimizer/LR/iteration），方格+`discrete_obstacles` 历史 E terrain 不变；**唯一**新增 `foot_swept_clearance_gaussian=+2.0`。`model_28500`：v8n8 **91.67%**（E@22249 **91.03%**），v9 slow-pool **75.39%**（**67.72%**）；尽管右踝 std 已坍缩，评测未退化，说明该信号表示后期优化瓶颈而非充分的策略失效判据。 |
| 2026-10-14/15 | **简化 swept clearance w2 scattered scratch continuation**（GPU2,3） | **已完成**；末 `model_38999`，选为 **Baseline G**；v8n8 92.57% / slow 77.05% | 首启 `…/2026-10-14_10-32-58_*sweptclr_w2*scratch*dist2_g2g3`；现行 `…/2026-10-15_09-58-52_*sweptclr_w2*scratch*dist2_g2g3` | 首启相对 GPU4,5 `clearancew2`：**仅** clearance 换成 future-4 re-anchor max-terrain gaussian（`foot_swept_clearance_gaussian` w=+2，`h_target=0.02`/`std=0.06`/`|F_z|<15`）；其余 PathProg050/FootQ/scattered 方格/Actor-L/8192·4096/scratch 同合同。现行 run 从 `model_9000` 完整 hot resume，task `…-SweptClearance`。 |
| 2026-10-14 | **Baseline-E 严格 mesh 热 resume**（GPU0,1） | **已主动停**（末 `model_24748`） | `…/2026-10-14_10-18-43_*baselinee_squarediscrete_hotresume22249*dist2_g0g1` | `model_22249` hot opt；地形钉回历史 E：`TerrainGenerator` 33 方格列 + `discrete_obstacles`（比例/键序与 `01-12-21` dump 一致）；**无** MixedAspect strip。跑至 step 24973 仍 `std/min=0.0913`（区间最小 0.0886），已越过 scattered-box hot-resume 首次 `<0.07` 的 step 24884，故停止并确认：**热续训时 terrain distribution 的切换本身足以改变稳定性**。此前误启 `…09-58-05…legacydiscrete…`（MixedAspect+strip）已停并删 log。`PECP_SONIC_BASELINE_E_TERRAIN_CFG` 已改方格-only。 |
| 2026-10-13 | **PatchRecon wide10cm clip50**（GPU6,7） | **已不运行**（最新落盘 `model_27500`；两项评测已合并） | `…/2026-10-13_16-54-26_*patchreconwide10cm_clip50*scratch_dist2_g6g7` | m27500：v8n8 **90.58%**，v9 slow-pool **68.75%**；E 合同 + 宽低分辨率 foot patch recon 辅损失；`max/clip=±5.0`（`height_scale=0.1` → ±50 cm）。误启 `…16-43-23…patchreconwide10cm…`（上界 clip=1.0≡10 cm）已停并删 log/launch。 |
| 2026-10-13 | **四臂：clean-clr scratch**（GPU4,5） | **已主动停** | `…/2026-10-13_15-55-09_*clearancew2*scratch*dist2_g4g5` | 与同日 GPU2,3 `clearancew2` 热 resume 使用完全相同的 ray SwingClearance task/奖励/采样/Actor-L 合同；唯一轴为初始化（scratch vs E `model_22249` 热恢复）。已由更贴近未来落足路径、且在 strict-E 热续训上获得 v8n8/slow-pool 双提升的 `sweptclr_w2` scratch 上位替代，不再投入算力。 |
| 2026-10-13 | **四臂：clean-clr 热 resume**（GPU2,3） | **已停**（≈同日晚；见 TB） | `…/2026-10-13_15-53-02_*clearancew2*resume22249_hotopt*dist2_g2g3` | 相对 GPU0,1 current-E 热 resume，运行时 agent dump 仅新增 `foot_swing_clearance_gaussian`；同 E `model_22249` 热恢复（含 critic/std/optimizer/LR 状态）。 |
| 2026-10-13 | **四臂：current Baseline-E 热 resume**（GPU0,1） | **已停**（由 10-14 squarediscrete 接替） | `…/2026-10-13_15-34-45_*baselinee_hotresume22249*dist2_g0g1` | `model_22249` 全状态热恢复；mesh 为当时 default 方格+`scattered_boxes`（非历史 E discrete）。 |
| 2026-10-13 | **消融 A：纯参考门控 + fixed h_target + w5**（GPU0,1） | **已停**（≈2356x；末 `model_23500`） | `…/2026-10-13_11-58-22_*baselinee_resrate30_refclr_fixedh_w5*resume22249_coldopt_scattered*dist2_g0g1` | **结论：w=+5 下仅去掉 F_z / actual-air 门无用。** 仍出现 `right_ankle_pitch_joint`（KL top1 dim=14）选择性 std 下降（TB `0.090→0.061` @23562），与带 F_z 的 w5 病症同型。固定 `h_target=0.05`、纯 `in_flight` 门亦不能排除该坍塌。 |
| 2026-10-13 | **E×Baseline-E resrate−3 + sidecarphaseclr w2**（GPU0,1） | **已停**（≈2265x；末 `model_22500`） | `…/2026-10-13_10-47-41_*baselinee_resrate30_sidecarphaseclr_w2*resume22249_coldopt_scattered*dist2_g0g1` | 变量过多（w=2 + phase-shaped target）；为做干净消融 A 停训，由上行 `refclr_fixedh_w5` 接替 |
| 2026-10-13 | **v8n8 @ D0Align-FootQ-PathProg050 `model_36748`**（GPU6） | **已合** overall **89.14%** / hard **5.27%**（n=20758） | `…/2026-10-08_16-50-31_*d0align*edgemargin05*g1/evals/cross_attn_v8n8_normal_m36748_d0align_edgemargin_20261013` | CrossAttn `v8n8` + legacy `discrete_obstacles` pack |
| 2026-10-13 | **v8n8 @ RefEMA-clearance w5 `model_10249`**（GPU7） | **已合** overall **90.18%** / hard **3.94%**（n=20758） | `…/2026-10-11_*refema1s012*w5*g6g7/evals/cross_attn_v8n8_normal_m10249_*_20261013` | 同口径 `v8n8`；merged 已写 |
| 2026-10-12 | **E×Baseline-E resrate−3.0·instant&lt;0.10 + clearance package**（GPU2,3） | **已停**（last `model_26500`；停于≈26552） | `…/2026-10-12_*baselinee_resrate30*swingclr_actualair_w5*dist2_g2g3` | Baseline-E `model_22249` model warm-resume + cold optimizer；相对原 E 同时加入 corrected SwingClearance actual-air w5、`foot_edge_margin=-5`，且训练几何从 `discrete_obstacles` 换为 `scattered_boxes`。仍出现选择性 joint-std 坍缩，故停止；它排除「scratch / EMA gate / rate 权重改动」是必要前提，但**不能**把因果唯一归给 w5 clearance。TB stride1 已导出。 |
| 2026-10-12 | **E×global resrate−0.1 + corrected clearance w5**（GPU0,1） | **已停** | `…/2026-10-12_11-50-56_*globalrate01*resume4000_scattered*dist2_g0g1`（旧 scratch：`…/2026-10-12_00-47-48_*scratch*g0g1` 末 `model_4000`） | 与 GPU6,7 RefEMA 对照：每步全局 `−0.1·\|Δa_t−Δa_{t−1}\|²`，无速度/地形门控；其余 v9 E、`flat_identity`、PathProg050、w5 clearance 合同一致。2026-10-12 按实验收敛策略停训；GPU0,1 其后曾跑 phaseclr_w2 / 消融 A，现已空闲。 |
| 2026-10-09 | **E×bounded path-progress deficit**（GPU2,3） | **已停**（末 `model_24500`） | `…/2026-10-09_18-17-41_*pathdeficit*30k*dist2_g2g3` | 冻结的 10-09 E 合同上只新增参考弧长滞后稠密负项（`w=-1`）；TB 与 E 基线近乎重合、无可辨收益，2026-10-12 停训；不作为后续有效 reward。 |
| 2026-10-11 | **E×resrate−1.0·RefEMA1s012 + corrected clearance w5**（GPU6,7） | **已停**（right-ankle-pitch std 坍塌）；**v8n8@10249 已合 90.18%** | `…/2026-10-11_*refema1s012_resrate10_swingclr_actualair_w5*dist2_g6g7` | 虽已恢复 `residual_rate`（−1.0、1s RefEMA gate），仍出现 `right_ankle_pitch_joint` 单维 policy std 坍塌；2026-10-12 紧急停止，不能作为稳定性有效配方。2026-10-13 对该 run 末段 `model_10249` 补跑 `v8n8`（见上）。 |
| 2026-10-10 | **E×noresrate + flight-swing clearance w5**（GPU6,7） | **已停** | `…/2026-10-10_18-27-54_*noresrate_swingclr_refflight_w5*dist2_g6g7` | 无 residual-rate 约束导致逐关节 std 分布病态，KL / adaptive LR 随之失稳；不再续训，改用 10-11 EMA-resrate scratch。 |
| 2026-10-09 | **v9 slow-pool lowresrate05**（GPU4） | **已停**（末 `model_1000`） | `…/2026-10-09_09-53-06_*slowpool*lowresrate05*scratch_g4` | slow-pool + `residual_rate` weight −0.5；2026-10-09 为 Student DAgger 腾 GPU4 停训；见正文 |
| 2026-10-08 | **v9 slow-pool FootQ×pathprog050 Actor-L**（GPU6） | **已停**（末 `model_10249`） | `…/2026-10-08_11-02-13_*slowpool*r0*actorscale2048_1024_1024*scratch_g6` | 3,387 条 v9 train slow-walk；单卡 8192/4096；对齐 E Actor-L；2026-10-09 为 Student DAgger 腾 GPU6 停训 |
| 2026-10-07 | **v6 D0Align·ProprioQ×pathprog050**（GPU4） | **已停/被 slow-pool 占卡后未续** | `…/2026-10-07_00-06-11_*d0align*r0*d2cv6*pathprog050*scratch_g4` | 单卡 4096；ProprioQ；GPU4 后被 slow-pool/lowresrate 占用；非当前主线 |
| 2026-10-07 | **v9 FootQ×pathprog050 Actor-L dist2**（GPU2,3） | **已停**（末 `model_25249`） | `…/2026-10-07_01-12-21_*d2cv9*footq*actorscale2048_1024_1024*dist2_g2g3` | actor `[2048,1024,1024]`；`v8n8`@`model_22249` overall **91.03%**（当前综合基线 E；Student 标签钉此 ckpt）；22k 后 TB 课程/核心质量平台，2026-10-09 停训；见正文 |
| 2026-10-07 | **v9 FootQ×pathprog050 Actor-XL dist2**（GPU0,5） | **已停；v8n8 已合**（末 `model_20000`） | `…/2026-10-07_01-13-25_*d2cv9*footq*actorscale4096_2048_2048_1024_1024_512*dist2_g0g5` | actor `[4096,…,512]`；同口径 `v8n8`@20000 overall **89.70%**（−1.33 pp vs Actor-L）→ **印证 TB：扩大网络无提升**；见正文 2026-10-09 Actor-XL 节 |
| 2026-10-04 | **主横评默认关 eval-side pathprog** | **源码** | `prepare_eval_env_cfg` | 正式 CrossAttn 强制 `persistent_path_no_progress=null`（与既有 `anchor_pos_xy_persistent_drift=null`）；pathprog 只作训练轴，勿再造成 D0 式口径差 |
| 2026-10-04 | **D0Align-FootQ**（GPU2） | **训练中** | `…/2026-10-04_14-19-57_*d0align_*footq_*30k_scratch_g2` | 相对 GPU1 D0Align：**仅** ProprioQ→FootQ；v6；pathprog=null；30k |
| 2026-10-04 | **D0Align-FootQ-PathProg050**（GPU3） | **训练中** | `…/2026-10-04_14-20-42_*d0align_*footq_*pathprog050_*30k_scratch_g3` | 相对 GPU2：+pathprog ρ&lt;0.50；其余同；30k |
| 2026-10-04 | **v9 FootQ×pathprog050 dist2**（GPU4,6） | **训练中** | `…/2026-10-04_14-22-15_*d2cv9_*footq_*pathprog050_*30k_scratch_dist2_g4g6` | 对照 `21-45-50` FootQ dist2：**仅**开 pathprog050；v9；30k（非 50k） |
| 2026-10-04 | **D0Align**：v6·R0-D2c·resrate0.10·horizon（GPU1） | **训练中** | `…/2026-10-04_14-13-05_*d0align_r0_d2cv6_*scratch_g1` | task `…-R0-D2c-D0Align`；相对 D0R0 **仅** resrate 0.18→0.10 + horizon 关→开；≡ g0g1 合同换 v6 单卡；30k ProprioQ |
| 2026-10-04 | **停 dist2 三组；默认改为 30k + FootQ** | **政策** | 见正文「2026-10-04：停 50k 双 rank；默认 30k + FootQ」 | 30k 后无明显收益；后续默认 `max_iterations=30000`、task 默认 **FootQ**（`…-R0-D2c-FootQ`），不再默认 ProprioQ / 50k |
| 2026-10-04 | **v8n8 四组对照**：D0-v6-PQ / v8-PQ / v9-PQ / v9-FQ | **定稿** | 见正文「2026-10-04：v8n8 四组正式对照」 | n=20758；success **D0 88.51% > v9-FQ 86.04% > v9-PQ 85.57% > v8-PQ 84.66%**；D0 hard-fail 含 pathprog 1.16%（其余仅 bad_ori） |
| 2026-09-30 | **R0×D2c clean 双 rank 长训三组** | **已停**（~49–50k；eval 已合） | `…/21-41-30_*d2cv8_*g0g1`（末`model_49000`）；`…/21-43-20_*d2cv9_*g2g3`（末`model_49000`）；`…/21-45-50_*footq_*g4g6`（末`model_49999`） | 用户停训：30k 后无清晰收益。正式对照见 2026-10-04 四组节；后续政策见「默认 30k + FootQ」。 |
| 2026-09-30 | **09-30 干净对照矩阵**（vs D0R0） | **审计定稿** | 见正文「D0R0 对齐与 09-30 干净对照」 | motion lib / FootQ / pathprog 干净消融；`family=null`；lower=`level_deadzone`≡D0 当时 deadzone（非 Δh）；接受 horizon=true vs D0 false |
| 2026-09-30 | R0×D2c fam=null 对照 G5（GPU7） | **训练中** | `…/2026-09-30_15-23-31_*d2cv8_*r0_square_*nofam_scratch_g7` | ProprioQ×v8×pathprog=null；对齐 G5 其余；前 `15-10-32`/`fam_scratch_g7` 作废；tmux `…_nofam_g7` |
| 2026-09-30 | 默认 `motion_family_sampling=null` | **源码** | — | PosTrack / D2b/D2c / TrackingCommand / KB base / Student PosTrack 默认关；HardPair 仍显式开 |
| 2026-09-30 | v9 FootQ×R0×square（GPU1） | **训练中**（fam=null 重开） | `…/2026-09-30_14-58-27_*d2cv9_*footq_*scratch_g1` | 对照 G2；v9；`pathprog=null`；**`motion_family_sampling=null`**（对齐 D0）；前 `13-54-09` 作废；tmux `…_footq_square_g1` |
| 2026-09-30 | v9 R0×square 对照 G5（GPU6） | **训练中**（fam=null 重开） | `…/2026-09-30_15-00-59_*d2cv9_*r0_square_*scratch_g6` | 对照 G5；v9；`pathprog=null`；**`motion_family_sampling=null`**；前 `13-54-09`/`13-46-08` 作废；tmux `…_square_nohp_g6` |
| 2026-09-30 | v9 R0×square（GPU6，误开 pathprog） | **已停/作废** | `…/2026-09-30_13-46-08_*d2cv9_*scratch_g6` | 未传 `=null`，R0-D2c 默认仍挂 pathprog；已 kill 重开 |
| 2026-09-30 | v9 mixed R0×pathprog050 smoke30（GPU6） | **已停**@~24（smoke 通过） | `…/13-34-16_*d2cv9_*pathprog050_mixed_smoke30_g6` | task `…-R0-D2c`；v9 G1+SMPL；`MOTION_ENCODER=mixed`；ρ&lt;0.50；`motion_resample_interval=5`；修 `encoder_index` dims；无 Traceback；obs 含 SMPL+`encoder_index`；末 `model_24.pt`；tmux 已 kill |
| 2026-09-30 | 无名 PosTrack 基 cfg/agent → R0 同款 | **源码** | — | lower=`*_level_deadzone`；`flat_identity_gate_mode=variance`；R2→R5 仍显式钉 local_Δh；见正文 |
| 2026-09-30 | ProprioQ×R0×pathprog050（GPU4） | **训练中**（fam=null 重开） | `…/14-58-29_*r0_square_*pathprog050_*scratch_g4` | ρ&lt;0.50；**`motion_family_sampling=null`**；前 `10-33-26` 作废；见正文 |
| 2026-09-30 | FootQ×R0×D2c（T·5 query）±pathprog050 | **训练中**（fam=null 重开） | `…/14-58-29_*footq_*scratch_g2`；`…/14-58-30_*footq_*pathprog050_*g3` | **`motion_family_sampling=null`**；前 `10-25-04`/`10-22-30` 作废；对照 G5/G4；见正文 |
| 2026-09-30 | **停 R5 系；后续默认 R0×D2c** | **政策** | 见正文 | TB error 三训练横评后：停 G1/G4/G6 R5/R5b；**保留** G5 R0；新实验默认 task `…-PosTrack-R0-D2c`；R0 相对 R5/R5b **全面领先** |
| 2026-09-30 | FootQ G2/G3（旧 query=仅 foot XY） | **已停**；ckpt 已删 | `…/16-33-55_*footq_*pathprog045_*g2`（~9980）；`…/14-20-07_*footq_*g3`（~11000） | 早中期稳性优于 ProprioQ、中后期贴平；缺 base vx/vy/ωz → 停训清 ckpt；**已用 T·5 + R0 重开** |
| 2026-09-29 | `postrack_d2cv8_r5_square_nohp_flatid05_oldnet_pathprog045_scratch_g1` | **已停**@9500 | `…/2026-09-29_16-02-27_*r5_square_*pathprog045_*scratch_g1` | ProprioQ×R5×D2c + pathprog ρ<0.45；2026-09-30 随 R5 系一并停 |
| 2026-09-29 | `postrack_d2cv8_r5_square_nohp_flatid05_oldnet_pathprog_scratch_g2` | **已停**@~661；末 `model_500` | `…/2026-09-29_15-17-49_*r5_square_*pathprog_*scratch_g2` | pathprog 默认 ρ<0.20；TB 该 term env 占比≈0.01 几乎不起作用 → 2026-09-29 停 |
| 2026-09-29 | `postrack_d2cv8_r0_square_nohp_flatid03_oldnet_scratch_g5` | **训练中**（保留） | `…/2026-09-29_11-32-41_*r0_square_nohp_*scratch_g5` | **当前默认基线 R0×D2c**；末见 `model_12249`；TB→`tb_export/…stride10…`；三训练 error 横评见正文 2026-09-30 |
| 2026-09-29 | FootQ（源码）`…-PosTrack-R0-D2c-FootQ` / `…-R5-D2c-FootQ` | **已落地** | — | dual foot query + torso-yaw PE；T·5 含 base `(v_x,v_y,ω_z)`；**默认挂 R0**（`R0FootQRunnerCfg`）；R5-FootQ 仅消融 |
| 2026-09-29 | `postrack_d2cv8_r5_square_nohp_flatid05_oldnet_scratch_g4` | **已停**@12249 | `…/2026-09-29_10-59-51_*r5_square_nohp_*scratch_g4` | R5×D2c；TB stride10 已导出；2026-09-30 停（error 劣于 R0） |
| 2026-09-29 | `postrack_d2cv8_r5b_global_square_nohp_flatid05_oldnet_scratch_g6` | **已停**@11749 | `…/2026-09-29_11-47-28_*r5b_global_square_nohp_*scratch_g6` | R5b×D2c；TB stride10 已导出；2026-09-30 停（error 劣于 R0） |
| 2026-09-29 | R5/R5b/FSQ × D2b long bank | **已停** | `…/2026-09-28_10-46-18_*r5_*g3`（末 `model_12000`）；`…/15-10-50_*r5b_global_*g2`（`model_9749`）；`…/15-58-54_*r5b_global_noflat_*g1`（`model_9249`）；`…/17-40-06_*r5_*fsqpred_*g0`（`model_8500`） | 含 long-stair/long-slope 10% bank；D0R0 未训 long 但 eval 不弱于 R4+D2b，未见预期正迁移且疑似训练干扰，2026-09-29 停止 |
| 2026-09-29 | `postrack_d2bv8_r4b_hardpair_flatid05_push_oldnet_scratch_g5` | **已停**@~16000；v8n8 eval 已合 | `…/2026-09-27_23-38-44_*r4b_hardpair_flatid05_push_*scratch_g5` | `v8n8`@`model_15749` overall **0.839** ≈ R4 **0.825**，仍 ≪ D0R0 **0.886**（−4.7 pp）；见正文 |
| 2026-09-29 | `postrack_d2bv8_r4c_nohardpair_flatid05_oldnet_scratch_g4` | **已停**@~12000 | `…/2026-09-28_10-08-42_*r4c_nohardpair_flatid05_*scratch_g4` | TB 主负向奖励与正向 tracking 项相对 R5 系**无实质差别** → 停；见正文 |
| 2026-09-29 | `postrack_d2bv8_r4_hardpair_flatid_nodrift_oldnet_scratch_g6` | **已停**@~15500；v8n8 eval 已合 | `…/2026-09-27_23-16-03_*r4_hardpair_flatid_nodrift_*scratch_g6` | R4×D2b×HardPair；`v8n8`@`model_15249` overall **0.825** ≪ D0R0 `12-05-34`@v8full **0.886**（−6.1 pp）；见正文 |
| 2026-09-24 | `postrack_d2bv8_r3_hardpair_anchor1_flatid_nogate_scratch_g1` | **起训**@≥8 | `…/2026-09-24_15-27-06_*flatid_nogate_*scratch_g1` | **对照 g0**：仅开 `flat_identity_coef=0.03`；其余同 `10-07-03` |
| 2026-09-24 | `postrack_d2bv8_r3_nohardpair_anchor1_noflat_nogate_scratch_g2` | **起训**@≥13 | `…/2026-09-24_15-26-35_*nohardpair_anchor1_noflat_nogate_*scratch_g2` | **对照 g0**：仅 `hard_pair.enabled=false`；其余同 `10-07-03` |
| 2026-09-24 | `postrack_d2bv8_r3_hardpair_anchor1_noflat_nogate_scratch_g0` | **起训** | `…/2026-09-24_10-07-03_*hardpair_anchor1_noflat_nogate_*scratch_g0` | **保留**：HardPair + anchor_xy w=1 + noflat/nogate；TB 已见 Q↑D↓、XY term 先升后降；TB CSV `tb_export/tb_scalars_stride1_trainstep.csv`；**Student PPO twin scratch** GPU4 `…15-57-24_*ppo_scratch_g4` |
| 2026-09-24 | 停中间 HardPair / R2 对照 | **已停** | 见下节 | 仅留 D2bR3@g3 + 本条 g0；中间变体相对 D2bR3 无实质差异 |
| 2026-09-23 | `postrack_d2bv8_r3_hardpair_hp07_cataloguniform_oldnet_scratch_g6` | **已停**@~10500 | `…/2026-09-23_15-39-21_*hardpair_hp07_*scratch_g6` | hard70/base30；相对 D2bR3 无清晰增益 → 2026-09-24 停 |
| 2026-09-23 | `postrack_d2bv8_r3_hardpair_cataloguniform_oldnet_scratch_g5` | **已停**@~10249 | `…/2026-09-23_15-17-41_*r3_hardpair_*scratch_g5` | hard_prob=0.5 / T_target D；相对 D2bR3 无清晰增益 → 2026-09-24 停 |
| 2026-09-23 | `postrack_d2bv8_r3_hardpair_q60_anchor1_cataloguniform_oldnet_scratch_g7` | **已停**@~6249 | `…/2026-09-23_19-06-08_*hardpair_q60_anchor1_*scratch_g7` | anchor_xy w=1 中间变体 → 2026-09-24 停 |
| 2026-09-23 | HardPair 合同升级（源码） | **已落地** | — | ``Q=ep_sum/(w·T_target)``；window_bin；clear-on-reload；**task** `…-R3-D2b-HardPair`（原 `…-R3-D2b` 仍关 hard-pair） |
| 2026-09-23 | `postrack_d2bv8_r3_cataloguniform_oldnet_scratch_g3` | **起训**；v8 eval 已合 | `…/2026-09-23_11-44-40_*d2bv8_r3_*scratch_g3` | **保留**：R3×D2b 无 HardPair 基线；v8 unseen@`model_11000` → `evals/batched_schedule_20260924_095725` |
| 2026-09-23 | PosTrack-R3（源码） | **已落地；GPU3 起训中** | 见上 `…d2bv8_r3_*scratch_g3` | R2 + σ 归一化混合 L1/L2²；task `…-PosTrack-R3-D2b` |
| 2026-09-23 | D2b（源码） | **已落地；GPU3 起训中** | 见上 | 关 slow boost；long 10%（45+5；3 stair+2 slope） |
| 2026-09-23 | `postrack_d2v8_r2b_cataloguniform_oldnet_resume8749_kpar2_g1` | **已停**（作废 catch-up） | `…/2026-09-23_10-30-04_*r2b_*resume8749_kpar2_g1` | 曾热启 `k_parallel=2.0`/`clip=0.50`；同日取消 correction vel，停训；源码已删 R2b/catch-up |
| 2026-09-22 | `postrack_d2v8_r2b_cataloguniform_oldnet_scratch_g1` | **已停**@8749；**eval 进行中** | `…/2026-09-22_17-15-27_*r2b_*scratch_g1` | **R2b×D2 scratch（历史）**：末 `model_8749`；v8 unseen@`model_8500` GPU7 `evals/batched_schedule_20260923_095040`；R2b task 已从源码移除 |
| 2026-09-22 | `postrack_d2v8_r2b_cataloguniform_oldnet_resume7749_g3` | **已停**（作废 catch-up） | `…/2026-09-22_16-18-42_*r2b_*resume7749_g3` | R2b 热启；同日取消 correction vel，停训 |
| 2026-09-22 | `postrack_d2v8_r2b_cataloguniform_oldnet_coldopt_resume7500_g3` | **已停**@batch2 | `…/2026-09-22_15-36-27_*d2v8_r2b_*coldopt_resume7500_g3` | **R2b×D2 coldopt**：父 D2R0 `model_7500`；catch-up vel；对照 G2 R2；GPU3；family reload 断言崩 |
| 2026-09-22 | `postrack_d2v8_r2_cataloguniform_oldnet_coldopt_resume7500_g2` | **已停**@34749 | `…/2026-09-22_11-08-21_*d2v8_r2_*coldopt_resume7500_g2` | R2×D2 coldopt；2026-09-24 与中间 HardPair 一并停 |
| 2026-09-22 | `postrack_d2v8_r2_cataloguniform_oldnet_scratch_g2` | **已停**（误开 scratch） | `…/2026-09-22_10-44-39_*d2v8_r2_*scratch_g2` | 让位 coldopt resume7500 |
| 2026-09-21 | `postrack_d2v8_r0_cataloguniform_oldnet_scratch_g5` | **已停**@19749；**eval 进行中** | `…/2026-09-21_20-18-39_*d2v8_r0_cataloguniform_oldnet_scratch_g5` | **R0×D2**：末 `model_19749`；TB→`tb_export/…stride10…`（0..19980）；v8 unseen GPU5 `evals/batched_schedule_20260923_100759` |
| 2026-09-21 | `postrack_d2v8_r1b_cataloguniform_oldnet_scratch_g6` | **已停**@19249；**eval 进行中** | `…/2026-09-21_20-18-37_*d2v8_r1b_cataloguniform_oldnet_scratch_g6` | **R1b×D2**：末 `model_19249`；TB→`tb_export/…stride10…`（0..19450）；v8 unseen GPU6 `evals/batched_schedule_20260923_100824` |
| 2026-09-21 | `postrack_squarev6_r1b_yawfix_oldnet_scratch_g1` | **已停**@~9999 | `…/2026-09-21_16-49-58_*squarev6_r1b_yawfix_oldnet_scratch_g1` | **R1b×D0**：TB 与 R0×D0（`12-05-34`）相近 → **R1 不伤同分布**；tmux 停；GPU1 改挂 R2b×D2 scratch |
| 2026-09-21 | `postrack_v7long_r1b_yawfix_oldnet_scratch_g2_retry1` | **起训** | `…/2026-09-21_16-57-41_*v7long_r1b_yawfix_oldnet_scratch_g2_retry1` | **R1b×D1 正式格**：PosTrack + MixedAspect/v7/slow/strip 合同；Hydra 钉 oldnet；GPU2；30k |
| 2026-09-21 | `postrack_v7long_r0_yawfix_oldnet_scratch_g3_retry2` | **起训** | `…/2026-09-21_16-58-03_*v7long_r0_yawfix_oldnet_scratch_g3_retry2` | **R0×D1 正式格**：`LegacyV6Objective-MixedV7`（level-gate + variance flat-id）；Hydra 钉 oldnet；GPU3；30k |
| 2026-09-21 | `postrack_v7_long_newobj_oldnet_scratch_g2` | **已让位** | `…/2026-09-21_14-57-04_*long_newobj_oldnet_scratch_g2`（目录已删） | 上午 R1×D1 试跑；由 `…r1b_yawfix…g2_retry1` 接替 |
| 2026-09-21 | `postrack_v7_long_legacyv6obj_oldnet_levelgate_scratch_g3` | **已让位** | `…/*long_legacyv6obj_oldnet_levelgate*`（目录已删） | 上午 R0×D1；由 `…r0_yawfix…g3_retry2` 接替 |
| 2026-09-21 | `postrack_squarev6_newobj_oldnet_scratch_g1` | **已让位** | `…/2026-09-21_11-44-06_*squarev6_newobj_oldnet_scratch_g1`（目录已删） | 上午 R1×D0；由 `…r1b_yawfix…g1` 接替 |
| 2026-09-21 | `postrack_v7_long_legacyv6obj_oldnet_scratch_g3` | **作废** | `…/2026-09-21_12-03-02_*long_legacyv6obj_oldnet_scratch_g3` | legacy config 误调用已重构的 local-Δh lower helper，未复现 R0 的 curriculum-level deadzone；不纳入矩阵。 |
| 2026-09-20 | `postrack_v7_nohardpair_noh_ahist10_mixedpecp_scratch_g2` | **探索性，非主对照** | `…/2026-09-20_18-08-05_*nohardpair_noh_ahist10_mixedpecp_scratch_g2` | GPU2；`ctx_a_proprio`+`ahist=10` 的额外架构改动。起训时**尚无**长条专用横移受限动作抽样与 reference/robot +X heading 对齐，故不纳入 R×D 消融矩阵，也不用于长条泛化结论。 |
| 2026-09-18 | `postrack_v7_hardpair_nobadori_noh_ahist10_scratch_g1` | **对照基线** | `…/2026-09-18_18-56-50_*hardpair_nobadori_noh_ahist10_scratch_g1` | GPU1；方块 PECP + hard-pair streak；`ctx_a_proprio`+`ahist=10`；末见 `model_19500`；`nobadori`=hard-pair `w_bad_ori=0`（仍有 `bad_orientation` term） |
| 2026-09-20 | `postrack_v6_noh_ahist10_anchorvel05_scratch_g2` | **起训** | `…/2026-09-20_11-35-11_*noh_ahist10_anchorvel05_scratch_g2` | 无 hard-pair；网络对齐 `18-56-50`（`ctx_a_proprio`+`a_hist=10`）；`std_v=0.5`；v6/train；GPU2；50k scratch |
| 2026-09-15 | `r3a_postrack_v5_familyA_uwmag01_scratch_30k` | **起训** | `…/2026-09-15_18-30-06_*v5_familyA*uwmag01_scratch*` | **scratch** GPU1；**v5** + family 方案A；其余对齐 `12-05-34` |
| 2026-09-15 | `r3a_postrack_uwmag01_uns7_norough_resume3249_30k` | **已停**@~3250+ | `…/2026-09-15_18-10-18_*uns7_norough_uwmag01_resume3249*` | 仅 −5→−7；用户判意义不大；让位 v5+family |
| 2026-09-15 | `r3a_postrack_flat10_softcontact_uwmag01_scratch_30k` | **完成**@29999；nogaps eval 进行中 | `…/2026-09-15_12-05-34_*uwmag01_scratch*` | softcontact+uwmag01；正式 `v6_nogaps` @1024；另跑 §8.6 slow-walk / flat-residual |
| 2026-09-15 | `r3a_postrack_flat10_softcontact_resrate3_coldopt_resume14749_30k` | **起训** | `…/2026-09-15_11-42-34_*resrate3_uns5_contactsoft_coldopt_resume14749*` | 父 flat10@14749；contact −3/−6/−12；`unsupported`−5；`residual_rate`−3；**coldopt**；GPU3；**+30k**→44749 |
| 2026-09-14 | `r3a_postrack_resume2500_v6unseen_eval` | **评测完成** | `…/16-21-22_*resume2500_30k/evals/batched_schedule_20260914_094852` | `model_32499`；**v6_test_unseen** overall **0.938**；主残 **gaps soft**（见正文） |
| 2026-09-14 | `r3a_postrack_flat10_nogaps_resrate6_flatid03_30k` | **已停**@~14809 / 盘上 `model_14749` | `…/2026-09-14_10-46-08_*flat10_nogaps_resrate6*` | scratch；后期 LR 高频贴地 + entropy≈−30；让位 softcontact coldopt |
| 2026-09-14 | `r3a_postrack_flat10_resrate6_flatid03_30k` | **已停**（紧急；改 nogaps 重开） | — | 曾 flat10+rate−6，仍含 gaps |
| 2026-09-14 | `r3a_postrack_resume32499_flat25_flatid03_coldopt_30k` | **起训** | `…/*flatid03_coldopt*` | 父 `16-21-22@32499`；**不**载 optimizer/LR-floor；flat25；aux `flat_identity=0.03`；rate−10；`std_v=1.0`；+30k |
| 2026-09-14 | `r3a_postrack_resume32499_flat25_30k` | **已停**（热启动让位 coldopt） | `…/*resume32499_flat25_stdv10*` | 曾载 optimizer；约 ~几十 iter 后停 |
| 2026-09-11 | `r3a_postrack_resume2500_30k` | **完成**@32499；**实机部署反馈** | `…/2026-09-11_16-21-22_*resume2500_30k` | Student `…11-26-42…@7999` 部署见高抬腿/低速卡地形；补 §8.6 诊断评测 |
| 2026-09-11 | `r3a_postrack_flat25_resrate10_velstd05_30k` | **完成**@30k；效果弱于 resume/ent15 | `…/*flat25_resrate10_velstd05_30k*` | scratch；flat25+rate−10+std_v0.5 |
| 2026-09-11 | `r3a_postrack_flat25_resrate05_30k` | **已停**（权重过弱后重开） | `…/*flat25_resrate05*` / `…/*resrate10*` | 中间探针；rate −0.5→−10 后用户再收紧 vel std |
| 2026-09-11 | `r3a_kb_unified_sidecar_postrack` | **训练中**@~2.5k / 5k | `…/2026-09-11_11-16-04_*sidecar_postrack_v6_5k_video` | GPU5；全 29-D Δa、正高斯 tracking + 下肢 deadzone、raw-sidecar 接触；当前 source 后续加重的 illegal/TD 项尚未进入该进程 |
| 2026-09-10 | `r3a_kb_unified_sidecar_lowerpreserve` | **已让位** | `…/2026-09-10_16-37-57_*sidecar_lowerpreserve_corrtrack_5k_video` | GPU7；下肢 deadzone + TripleGAE 重排 |
| 2026-09-10 | `r3a_kb_unified_sidecar` | **已让位** | `…/2026-09-10_15-39-56_*sidecar_v6_corrtrack_5k_video` | GPU6；correction+冻Δp+need |
| 2026-09-10 | `r3a_balanced_v6_terrain_preserve` | **已让位** | `…/2026-09-10_15-39-30_*terrain_preserve_corrtrack_5k_video` | GPU5；已由 09-11 PosTrack 接替 |
| 2026-09-10 | `r3a_balanced_lwrp14_cleover_resume1000` | **完成**@4999；**不续** | `…/2026-09-09_18-05-30_*cleover_resume1000*` | 末 100：floor100=1.0、KL̄≈0.036；看门狗判不健康停 loop |
| 2026-09-09 | `r3a_balanced_proprioq_lwrp14_currsoft_5k` | **已停**@`model_1000` | `…/2026-09-09_15-25-44_*lwrp14_currsoft_5k_video` | 父 run；让位 cleover resume；14D + proprio-Q + TripleGAE + currsoft |
| 2026-09-09 | `r3a_balanced_proprioq_triplegae_currsoft_5k` | **已停**@早 | `…/2026-09-09_15-06-09_*proprioq_triplegae_currsoft_5k_video` | 15D；用户停；让位 lwrp14 |
| 2026-09-09 | `kb_v31_unified_simplehier_capl` | **训练中**@~6.9k / 23.5k | `…/2026-09-10_14-51-35_*capl_actor_currsoft_resume3500_20k_g3`、`…/14-52-01_*capl_actorcritic_currsoft_resume3500_20k_g4` | GPU3/4；从 `model_3500` 恢复，actor-only / actor+critic Capacity-L |
| 2026-09-09 | `kb_v31_unified_eventcurr_v6_currsoft_resume2249` | **已让位** | `…/11-36-06_*_nogate_…_g5`、`…/11-37-11_*_gate_…_g6`、`…/11-38-18_*_simplehier_…_g2` | 仅 **gate g6** LR 贴地（主因 `waist_pitch`@floor=0.02，非 yaw 垄断）；**未**整批改 14D |
| 2026-09-08 | `kb_v31_footonly_unified_eventcurr_v6` | **已停**@`model_2249` | `…/2026-09-08_16-33-07_*_nogate_5k_g5`、`…/16-33-08_*_gate_5k_g6` | 父 run；旧门槛 streak=3 / oow≤0.25；让位 currsoft resume |
| 2026-09-08 | `kb_v31_unified_nogate_simplehier` | **已停**@`model_2249` | `…/2026-09-08_17-20-18_*_nogate_simplehier_5k_g2` | 父 run；让位 currsoft resume；亦作 CapL 基线对照 |
| 2026-09-08 | `r3a_balanced_full_eventcurr_v2_5k` | **完成**@4999 | `…/2026-09-08_15-13-53_*eventcurr_v2*…_5k_video` | GPU4；EventCurr v2 对照已满 5k |
| 2026-09-08 | `r3a_balanced_full_sidecar_lw_2k` | **已停**（~1.2k） | `…/2026-09-08_11-54-47_…sidecar_frag_lw_stumble_…_2k_video` | 旧 TightCurr+稀疏 illegal；诊断后由 EventCurr v2 取代 |
| 2026-09-08 | `r3a_legs_waist` + `foot_stumble`（代码） | **已落地**（叠入上条） | — | R3A 默认 Δa=legs+waist；`foot_stumble` 替代 lateral |
| 2026-09-08 | `r3a_sidecar_contact_v1`（代码） | **已落地**（叠入上条） | — | event-level stance+illegal(+frag)；illegal 课程门 0.12/0.35；TB 诊断 gates |
| 2026-09-07 | `r3a_balanced_kbfoot_fixed1` / `r3a_balanced_kbfoot_full` | **训练中**（旧 29D+lateral 配方） | `…/2026-09-07_17-09-56_…kbfoot_fixed1_…`、`…/17-10-21_…kbfoot_full_…` | GPU0/7；TB F1@2500 terr≈6.1 / full@2246 terr≈0.18；**不含** 09-08 合同 |
| 2026-09-07 | `r3a_balanced_fixed1` / `r3a_balanced_full` | **完成**@4999 / `model_4999` | `…/2026-09-07_17-04-24_…balanced_fixed1_…`、`…/17-04-50_…balanced_full_…` | F1 terr≈6；**09-09 录 inverse L4：抬脚明显、无磕碰/滑步**（见正文）；full terr≈0.68 + LR 贴地 |
| 2026-09-07 | `r3a_soft_fixed1_fullclip_rsirebase` | **完成**@4999 / `model_4999` | `…/2026-09-07_14-34-29_…_resume0` | GPU5 已空；dump 仍 `terminate=false`（motion_time_out≡0）；terr≈6.7 reward≈125 bad_ori≈0.18 |
| 2026-09-07 | FootSig015 Fixed1/train | **训练中** | `…/2026-09-07_14-33-30_…fixed1_…_resume0`、`…/14-34-00_…train_…_resume249` | GPU2/3；TB F1@2854 terr≈3.3 / train@2748 terr≈0.11 |
| 2026-09-07 | `r3a_tightcurr_fixed1` / `r3a_tightcurr_full` | **已停**（让位 Balanced） | `…/2026-09-07_16-10-*` / `…_currv2` | 中间 TightCurr-only 探针；已由 Balanced 取代 |
| 2026-09-07 | `…densephys25_…_rsirebase`（G4） | **已停**@~2667 / 盘上 `model_2500` | `…/2026-09-07_14-28-02_…densephys25_…_resume2500`（父链 `09-06_17-41-59`→`resume2000`） | 用户停：课程提升过快、PPO 来不及学；见「停训 G4/G6」 |
| 2026-09-07 | `…train_sonicfoot_…_rsirebase`（G6） | **已停**@~2367 / 盘上 `model_2248` | `…/2026-09-07_14-35-00_…train_sonicfoot_…_resume2248`（父链 `09-06_18-08-49`→`resume1749`） | 同上；tmux `…sonicfoot_train_g6` |
| 2026-09-06 | `…_rsirebase` 五路 Fixed1 重跑 | **已停**（仅 G4/G6 曾续训后亦停） | `…/2026-09-06_17-4*_…_*_rsirebase` | 09-07 先停 G0/2/3/5；G4 DensePhys + G6 SonicFoot-train 续训后再因课表过快停 |
| 2026-09-03 | `reward_weight_watchdog` | **调度中** | `artifacts/reward_weight_watchdog/` | 4h tmux；tick0=HOLD；GPU5 预留 candidate |
| 2026-09-03 | `…_sonicfoot_…_densephys25_5k_video` | **完成** | `…/2026-09-03_15-54-55_…densephys25_5k_video` | 原 GPU3；已由 09-06 rsirebase 重跑取代为对照基线 |
| 2026-09-03 | `…_sonicfoot_…_foot20sp25_5k_video` | **完成** | `…/2026-09-03_15-55-16_…foot20sp25_5k_video` | 原 GPU4；同上 |
| 2026-09-03 | `kbv31footonly_…_fixed1_sonicfoot_nogate_simplehier_foot25sp15_5k_video` | **完成** | `…/2026-09-03_15-21-59_…foot25sp15_5k_video` | 原 GPU7；同上 |
| 2026-09-03 | `kbv31footonly_…_fixed1_sonicfoot_nogate_simplehier_5k_video` | **完成** | `…/2026-09-03_14-57-01_…sonicfoot_…` | 原 GPU6；同上 |
| 2026-09-03 | `kbv31footonly_…_fixed1_pathprog_simplehier_5k_video` | **已停**@~560 / `model_500` | `…/2026-09-03_11-42-47_kbv31footonly_corridor_v5_fixed1_pathprog_simplehier_5k_video` | GPU5；无向好信号（reward 平台、terr≈0.4、phys/KB≈0.11）；2026-09-03 停 |
| 2026-09-03 | `kbv31footonly_…_fixed1_pathprog_r3acurr_5k_video` | **已停**@~550 / `model_500` | `…/2026-09-03_11-31-52_kbv31footonly_corridor_v5_fixed1_pathprog_r3acurr_5k_video` | GPU4；同上；terr≈0.22；2026-09-03 停 |
| 2026-09-03 | `kbv31footonly_…_fixed1_pathprog_5k_video` | **已停**@~550 / `model_500` | `…/2026-09-03_11-31-26_kbv31footonly_corridor_v5_fixed1_pathprog_5k_video` | GPU3；同上；terr≈0.32；2026-09-03 停 |
| 2026-09-03 | `kbv31footonly_…_fixed1_expl_5k_video` | **完成** | `…/2026-09-03_11-31-02_…expl_5k_video` | 原 GPU2；同上；已由 09-06 rsirebase 重跑 |
| 2026-09-03 | `kbv31footonly_…_frontiercurr_currsoft_v2_resume1000` | **失败停训**@`model_2000` | `2026-09-03_02-50-08_…_currsoft_v2_resume1000` | GPU2；见文末「Foot-only 批失败结论」 |
| 2026-09-02 | `kbv31footonly_…_frontiercurr_currsoft_v1_resume500` | **已停**@~1280 | `…/2026-09-02_20-51-31_kbv31footonly_corridor_v5_fixed1_frontiercurr_currsoft_v1_resume500` | GPU2；watchdog tick1 判定课程过严→currsoft_v1；resume 父 `16-55-26`/`model_500`；已让位 v2 |
| 2026-09-02 | `kbv31footonly_…_frontiercurr_5k_video` | **已停**@~500 | `…/2026-09-02_16-55-26_kbv31footonly_corridor_v5_fixed1_frontiercurr_5k_video` | 原 FrontierCurr scratch；tick1：frontier=0、physics_ok=0；已让位 currsoft resume |
| 2026-09-02 | `kbv31footonly_…_nogate_5k_video` | **失败停训**@`model_2500` | `…/2026-09-02_14-43-07_kbv31footonly_corridor_v5_fixed1_nogate_5k_video` | GPU3；reward+PPO identity 双关；见文末失败结论 |
| 2026-09-02 | `kbv31footonly_…_fixed1_5k_video_resume0` | **失败停训**@`model_2500` | `…/2026-09-02_14-30-07_kbv31footonly_corridor_v5_fixed1_5k_video_resume0` | GPU4 主 Fixed1；见文末失败结论 |
| 2026-09-02 | `kbv31footonly_…_train_10k_video_resume0` | **失败停训**@`model_2000` | `…/2026-09-02_14-32-07_kbv31footonly_corridor_v5_train_10k_video_resume0` | GPU5 train pool；课表过快+bad_ori↑；见文末失败结论 |
| 2026-09-02 | `kbv31footonly_…_norewardgate_5k_video` | **失败停训**@`model_2500` | `…/2026-09-02_14-26-10_kbv31footonly_corridor_v5_fixed1_norewardgate_5k_video` | GPU6；仅关 reward relevance；见文末失败结论 |
| 2026-09-02 | `kbv31footonly_…_folite_…_resume0` | **失败停训**@`model_3000` | `…/2026-09-02_14-34-09_kbv31footonly_folite_v5_fixed1_5k_video_resume0` | GPU7；Phase-A=`foot_only_lite`；见文末失败结论 |
| 2026-09-01 | `…lwrp_pbfm_fixed1_5k` | **训练中**@22 | `…/2026-09-01_17-06-56_kbv31compact_corridor_v5_triplegae_lwrp_pbfm_fixed1_5k` | GPU3；14D Compact Fixed1 + TripleGAE；**PBFM intent/action gate**；scratch 重启以加载 hotpath 加速；显式 `retries=2`；it22 collection=25.4s、KL=0.0046 |
| 2026-09-01 | `…_hotpath_noretry_40it` | **完成**@40 | `…/2026-09-01_15-36-54_kbv31compact_corridor_v5_triplegae_lwrp_fixed1_hotpath_noretry_40it` | GPU7；工程优化+retries=0；last20 collection≈25.9s；Fixed1 invalid≈0 |
| 2026-09-01 | `…_hotpathperf_80it` | **已停**@32 | `…/2026-09-01_15-15-05_kbv31compact_corridor_v5_triplegae_lwrp_fixed1_hotpathperf_80it` | GPU7；工程优化（仍 retries=2 代码路径）；last20≈24.6s；相对旧≈33s |
| 2026-09-01 | `kbv31compact_corridor_v5_triplegae_lwrp_fixed1_5k` | **训练中** | `…/2026-09-01_11-52-18_kbv31compact_corridor_v5_triplegae_lwrp_fixed1_5k` | GPU0；Compact Fixed1 + **14D**（legs+waist_roll/pitch）；TripleGAE；waist identity=stance-risk∪tilt；5k 探针；**旧 hotpath 代码** collection≈33s |
| 2026-09-01 | `kbv31compact_corridor_v5_triplegae_stum3_crit1024_train_50k` | **训练中** | `…/2026-09-01_10-49-43_kbv31compact_corridor_v5_triplegae_stum3_crit1024_train_50k` | GPU6；对照 GPU5；仅三 critic `1084→1024→512→512→1`；其余同 TripleGAE+stum3；已过 iter 0 |
| 2026-09-01 | `kbv31compact_corridor_v5_triplegae_stum3_fixed1_50k` | **已让位** | `…/2026-09-01_10-36-45_kbv31compact_corridor_v5_triplegae_stum3_fixed1_50k` | 原 GPU2 Compact Fixed1；现 GPU2 改挂 Foot-only FrontierCurr |
| 2026-09-01 | `kbv31compact_corridor_v5_triplegae_stum3_train_50k` | **训练中** | `…/2026-09-01_10-36-44_kbv31compact_corridor_v5_triplegae_stum3_train_50k` | GPU5；Compact full v5 + corridor；TripleGAE + stumble−3；scratch；已过 iter 0 |
| 2026-08-31 | `kbv31compact_corridor_v5_fixed1_50k` | **已停**@~1.1k | `…/2026-08-31_22-08-25_kbv31compact_corridor_v5_fixed1_50k` | 单 critic；为 TripleGAE/stumble−3 scratch 让路 |
| 2026-08-31 | `kbv31compact_corridor_v5_train_50k` | **已停**@~1k | `…/2026-08-31_22-08-38_kbv31compact_corridor_v5_train_50k` | 单 critic；同上 |
| 2026-08-30 | `kbv31_compact_fixed1ent5e3_50k_resume1500` | **训练中** | `…/2026-08-30_15-22-52_kbv31_compact_fixed1ent5e3_50k_resume1500` | GPU7；V3.1 Compact 三桶；resume 父 Fixed1 `model_1500`；已过 it1500/1501 |
| 2026-08-30 | `kbv31_stancevelpin_fixed1ent5e3_50k_scratch` | **训练中** | `…/2026-08-30_14-33-29_kbv31_stancevelpin_fixed1ent5e3_50k_scratch` | GPU6；V3.1 Fixed1 + expected-stance sole v_xy/\|v_z\|/ω pin；scratch；iter0 已过 |
| 2026-08-30 | `kbv31_relup_lw_fixed1ent5e3_50k_scratch` | **训练中** | `…/2026-08-30_13-39-33_kbv31_relup_lw_fixed1ent5e3_50k_scratch` | GPU2；RelUpright+LegsWaist 15D；scratch；TCRS mean-identity 腿维豁免后重开 |
| 2026-08-30 | `kbv31_relup_fixed1ent5e3_50k_resume1500` | **训练中** | `…/2026-08-30_13-23-01_kbv31_relup_fixed1ent5e3_50k_resume1500` | GPU0；RelUpright Fixed1；resume 父 Fixed1 `model_1500`；未停 g3 |
| 2026-08-29 | `kbv31fixed1ent5e3_50k` | **训练中** | `…/2026-08-29_21-44-53_kbv31fixed1ent5e3_50k` | GPU3；V3.1 Fixed-1 基线；最新盘上 ckpt `model_1500.pt` |
| 2026-08-29 | `kbv31ent5e3_50k` | **训练中** | `…/2026-08-29_21-45-40_kbv31ent5e3_50k` | GPU5；V3.1 全量 v4 train；最新盘上 `model_1749.pt` |
| 2026-07-23 | `kl_slow_curr` | 参考基线 | `…/2026-07-23_16-22-32_pecp_delta_h_kl_slow_curr` | 旧称 #1 |
| 2026-07-24 | `keepstd_resume` | 已停 | `…/2026-07-24_17-12-58_pecp_delta_h_kl_slow_curr_resume_keepstd` | 旧称 #2 |
| 2026-07-27 | `std05_nocap` | 旧探索产物 | `…/2026-07-27_11-49-13_pecp_delta_h_std05_nocap_kl02` | 旧称 #3 |
| 2026-07-27 | `hoi_ppo` | 中间试跑 | `…/2026-07-27_15-27-35_pecp_delta_h_hoi_ppo` | 门控重写前 |
| 2026-07-27 | `layered_success` | 平台锁死 | `…/2026-07-27_17-52-21_pecp_delta_h_layered_success` | 旧称 #4 |
| 2026-07-28 | `delta_a_ablation` | 已停/平台 | `…_delta_a/2026-07-28_09-55-38_pecp_delta_a_ablation` | 旧称 #5；entropy=0.01 偏大 |
| 2026-07-28 | `delta_a_taskstd_ent5e4` | 已停@17500 | `…_delta_a/2026-07-28_17-17-02_pecp_delta_a_taskstd_ent5e4` | 逐维 std + ent 5e-4 + lr 1e-4 |
| 2026-07-29 | `adapt_lead_calibsoft` | 已停/平台 | `…_delta_a/2026-07-29_17-33-04_pecp_delta_a_adapt_lead_calibsoft` | path 作 hinge → terrain≈1.2 锁死 |
| 2026-07-30 | `adapt_lead_pathpos` | 已停极早 | `…_delta_a/2026-07-30_10-45-37_pecp_delta_a_adapt_lead_pathpos` | 正项 path 主导；未抬 style 即停 |
| 2026-07-30 | `adapt_lead_pathpos_s075` | **完成**@~30k | `…_delta_a/2026-07-30_10-54-36_pecp_delta_a_adapt_lead_pathpos_s075` | **R2**；path 正项 + style −0.75；ckpt 目录缺失（仅 TB） |
| 2026-07-30 | `pecp_delta_a_intent` | **完成**@29880 | `…_delta_a_intent/2026-07-30_18-06-07_pecp_delta_a_intent` | **R3** Intent Actor；同 AdaptLead；`model_29880.pt` |
| 2026-07-30 | `pecp_delta_a_constrained` | **完成**@29880 | `…_delta_a_constrained/2026-07-30_18-18-17_pecp_delta_a_constrained` | **R4** Constrained PPO；`model_29880.pt` |
| 2026-08-03 | `r3a` scratch | **完成**@7719 | `…_intent/2026-08-03_20-01-11_pecp_delta_a_intent_r3a` | 原 R3a reward；KL↑ / terrain≈3.5；`model_7719.pt` |
| 2026-08-03 | `r3a_resume29880` | **完成**@42330 | `…_intent/2026-08-03_20-07-03_pecp_delta_a_intent_r3a_resume29880` | 正式测过 `model_38595`；后继续至 42330 暂停 |
| 2026-08-04 | `r3b_hires8x8` | 旧硬已停@10209 | `…_intent/2026-08-04_10-14-02_pecp_delta_a_intent_r3b_hires8x8` | 已被 soft 重开替代 |
| 2026-08-04 | `r3e_capacity` | 旧硬已停@10707 | `…_intent/2026-08-04_11-52-06_pecp_delta_a_intent_r3e_capacity` | 已被 soft 重开替代 |
| 2026-08-04 | `r3d2_single_query` | 旧硬已停@7000 | `…_intent/2026-08-04_18-02-37_pecp_delta_a_intent_r3d2_single_query` | 已被 soft 重开替代 |
| 2026-08-04 | `r3d_footscan_motionref` | 旧硬已停@6723 | `…_intent/2026-08-04_18-02-38_pecp_delta_a_intent_r3d_footscan_motionref` | 已被 soft 重开替代 |
| 2026-08-04 | `r3c_priv_foothold` | 旧硬已停@5727 | `…_intent/2026-08-04_18-02-39_pecp_delta_a_intent_r3c_priv_foothold` | 已被 soft 重开替代 |
| 2026-08-04 | `hierarchical_oracle_h1` | 旧硬已停@7221 | `…/g1_perceptive_sonic_hierarchical_teacher/2026-08-04_18-02-41_hierarchical_oracle_h1_sole_footprint_gpu7` | 已被 soft 重开替代 |
| 2026-08-05 | `r3a_soft` | **平台停训**@~13640 | `…/2026-08-05_11-24-24_*` + resume `…/2026-08-06_09-44-18_*` | soft-only 基线平台；对照保留 |
| 2026-08-05 | `r3a_soft_deltah` | **已停**@10000 | `…_delta_h_intent/2026-08-05_15-13-45_pecp_delta_h_intent_r3a_soft` | **断言劣于 Δa** |
| 2026-08-06 | `r3a_soft` | **已停**@~54033（+bad_ori） | `…/12-01-55_*` → `…/17-50-49_*_badori` | 平台期；08-10 TB+评测确诊 |
| 2026-08-06 | `r3b_hires8x8_soft` | **已停**@11500 | `…/2026-08-06_12-01-31_pecp_delta_a_intent_r3b_hires8x8_soft` | 架构消融；停时≈iter 11582 |
| 2026-08-06 | `r3c_priv_foothold_soft` | **已停**@8964 | `…/2026-08-06_12-02-20_pecp_delta_a_intent_r3c_priv_foothold_soft` | 输入信息消融；停时≈iter 8996 |
| 2026-08-06 | `r3d_footscan_motionref_soft` | **已停**@9000 | `…/2026-08-06_12-02-45_pecp_delta_a_intent_r3d_footscan_motionref_soft` | 早先让卡给 mag001 |
| 2026-08-06 | `r3e_capacity_soft` | **已停**@12500 | `…/2026-08-06_12-03-11_pecp_delta_a_intent_r3e_capacity_soft` | 容量消融；停时≈iter 12581 |
| 2026-08-06 | `r3d2_single_query_soft` | **已停**@8715 | `…/2026-08-06_12-03-36_pecp_delta_a_intent_r3d2_single_query_soft` | 结构消融；停时≈iter 8921 |
| 2026-08-06 | `hierarchical_oracle_h1_soft` | **已停**@12000 | `…/hierarchical_teacher/2026-08-06_12-04-01_hierarchical_oracle_h1_soft` | 分层对照；停时≈iter 12119 |
| 2026-08-06 | `r3a_noarms_soft` | **已停**@~15500 | `…/2026-08-06_12-04-27_pecp_delta_a_intent_r3a_noarms_soft` | TB：late KL≈0.135（desired 0.01）+ LR floor；08-07 停 |
| 2026-08-07 | `r3a_soft_mag001` | **已停**@~39500（+bad_ori） | `…/14-15-35_*` → `…/17-50-50_*_mag001_badori` | P0 单变量；08-10 评测未过关 |
| 2026-08-10 | `r3a_lift_pack` | **已停**@~197（SIGINT） | `…/2026-08-10_10-51-39_pecp_delta_a_intent_r3a_lift_pack` | 早相异常锁死；见 §9.1 |
| 2026-08-10 | `r3a_lift_basecurr` | **已停**@~91（SIGINT） | `…/2026-08-10_11-02-34_pecp_delta_a_intent_r3a_lift_basecurr` | 同上 |
| 2026-08-10 | `r3a_lift_pack_v2` | **已停**@`model_16434` | `…/2026-08-10_11-27-20_*_lift_pack_v2` | 旧关节语义；hard_boost；中期粗评见 §9.3 |
| 2026-08-10 | `r3a_lift_basecurr_v2` | **已停**@`model_16500` | `…/2026-08-10_11-27-44_*_lift_basecurr_v2` | 旧关节语义；原课程；§9.3 |
| 2026-08-10 | `r3a_lift_nobadori` | **已停**（早） | `…/2026-08-10_11-28-09_*_lift_nobadori` | 确认非 bad_ori 问题后关 |
| 2026-08-10 | `r3a_lift_basecurr_nobadori` | **已停**（早） | `…/2026-08-10_11-28-34_*_basecurr_nobadori` | 同上 |
| 2026-08-10 | `r3a_lift_legchain_v1` | **已停**（设计纠错） | `…/2026-08-10_17-25-50_*_legchain_v1` | 首刀未拆 upper hinge；§9.4 |
| 2026-08-10 | `r3a_lift_legchain_v2` | **已停**@`model_12699` | `…/2026-08-10_17-48-39_*_legchain_v2` | 旧关节语义：LegChain mag/action-rate 未真正覆盖全部 ankle；§9.4 |
| 2026-08-11 | `r3a_lift_legchain_klsafe` | **已停**@iter 3974（ckpt 3735） | `…/2026-08-11_10-33-10_*_legchain_klsafe` | 2026-08-11 发现关节语义错配后主动停止；§9.6 |
| 2026-08-11 | `r3a_lift_legchain_klsafe_refadv_jointfix` | **已停**@iter≈221 | `…/2026-08-11_17-27-39_*_klsafe_refadv_jointfix` | 正确关节语义 RefAdv 首版；动态 raycast 密集，优化后 scratch 重启；§9.6 |
| 2026-08-11 | `r3a_lift_legchain_klsafe_refadv_jointfix_sparse` | **已停**@`model_10209` | `…/2026-08-11_18-04-57_*_klsafe_refadv_jointfix_sparse` | GPU2；RefAdv 稀疏版未带来决定性突破，当前主线转向 reward 结构调整；§9.6 |
| 2026-08-11 | `r3a_lift_legchain_klsafe_jointfix_control` | **已停**@`model_12699` | `…/2026-08-11_17-43-57_*_klsafe_jointfix_control` | 正确 joint order + 原 Lift-LegChain reward 对照；曲线无明显突破；§9.6 |
| 2026-08-12 | `terrainadv_v2_5050` | **已停/收敛** | `…/2026-08-12_10-43-29_*_terrainadv_v2_5050` | GPU5；safe-progress + hard-focus RefAdv + frontier replay + 正向 reward 50/50；已收敛，后续以 eval/对照分析为主；§9.7 |
| 2026-08-12 | `terrainadv_v2_privobs_5050` | **已停** | `…/2026-08-12_15-32-28_*_terrainadv_v2_privobs_5050` | GPU6；PrivObs 未与 5050 明显拉开差距；§9.7 |
| 2026-08-12 | `terrainadv_v2_privobs_combined_ep20` | **已停** | `…/2026-08-12_20-41-48_*_terrainadv_v2_privobs_5050_combined_train_ep20` | GPU4；旧 combined lib 过大且含可能舞蹈动作，旧课程暂不适配复杂动作；§9.7 |
| 2026-08-12 | `terrainadv_v2_resume_r3_5050` | **已停/评测中**@`model_39591` | `…/2026-08-12_16-31-49_*_terrainadv_v2_resume_r3_5050` | GPU0；从 R3 `model_29880.pt` resume 到 08-12 reward 结构；后期 KL 激增后停训并跑 loco eval；§9.7 |
| 2026-08-12 | `terrainadv_v2_badori10_5050` | **已停** | `…/2026-08-12_16-27-11_*_terrainadv_v2_badori10_5050` | GPU1；`bad_orientation.limit_angle=1.0`，未与 5050 明显拉开差距；§9.7 |
| 2026-08-12 | `terrainadv_v2_frontier10_5050` | **已停**@~7.9k | `…/2026-08-12_16-27-13_*_terrainadv_v2_frontier10_5050` | GPU2；`frontier_frac=0.10` 过于保守，terrain 与旧 R3a-soft 拉不开；§9.7 |
| 2026-08-12 | `terrainadv_v2_frontier30_5050` | **训练中** | `…/2026-08-12_16-27-10_*_terrainadv_v2_frontier30_5050` | GPU3；`frontier_frac=0.30`；§9.7 |
| 2026-08-12 | `terrainadv_v2_feet60_5050` | **训练中** | `…/2026-08-12_19-17-36_*_terrainadv_v2_feet60_5050` | GPU7；loco motion lib；Path/Feet 正向权重约 40/60；§9.7 |
| 2026-08-13 | `terrainadv_v2_feet60_topplane_5050` | **训练中** | `…/2026-08-13_11-37-00_*_terrainadv_v2_feet60_topplane_5050` | GPU2；Feet60 + simple top-plane foothold selector；§9.7 |
| 2026-08-13 | `foothold_actual_v3_feet60_ep20_combined_v3` | **已停/重启前版本** | `…/2026-08-13_15-48-15_*_foothold_actual_v3_feet60_ep20_combined_v3` | GPU0；旧 motion-lib 处理方式下的 v3 首版，已由 GPU1 family-sampling fixed 版替代；§9.8 |
| 2026-08-13 | `foothold_actual_v3_feet60_ep20_family_g1` | **已停/语义修复前** | `…/2026-08-13_17-22-25_*_foothold_actual_v3_feet60_ep20_family_g1` | GPU1；motion family sampling 生效，但发现 20s episode 会在 motion 完成后 command 自动换 motion，已停止等待 motion-complete timeout fixed 版重启；§9.8 |
| 2026-08-13 | `foothold_actual_v3_feet60_ep20_motiondone_cursorfix_g1` | **已停/待 failure-sampling fixed 重启** | `…/2026-08-13_18-36-36_*_foothold_actual_v3_feet60_ep20_motiondone_cursorfix_g1` | GPU1；已越过 motion cursor 崩点，但发现 adaptive failure sampling 归因/刷新链路漏洞，已停止并修复；§9.8 |
| 2026-08-13 | `foothold_actual_v3_feet60_ep20_failurefix_g1` | **已停/二次审核前版本** | `…/2026-08-13_19-06-03_*_foothold_actual_v3_feet60_ep20_failurefix_g1` | GPU1；首次 failure fix 后启动，随后因 active-episode sampling/checkpoint/multi-GPU 等链路二次审核而停止；§9.8 |
| 2026-08-13 | `foothold_actual_v3_feet60_ep20_adaptive_fullclip_g1` | **已停/采样时长修复前** | `…/2026-08-13_19-50-24_*_foothold_actual_v3_feet60_ep20_adaptive_fullclip_g1` | GPU1；adaptive full-clip 首版，发现约一成 sampled reference 不足 2s，早期停止；§9.8 |
| 2026-08-13 | `foothold_actual_v3_feet60_ep20_minref5_g1` | **已停** | `…/2026-08-13_20-16-29_*_foothold_actual_v3_feet60_ep20_minref5_g1` | 原 GPU1；卡已让给 v4 正式长训 |
| 2026-08-14 | `foothold_actual_v4_g1` | **已停**（无 cursorfix） | `…/2026-08-14_15-28-34_*_foothold_actual_v4_g1` | 几何审计前紧急停止 |
| 2026-08-14 | `foothold_actual_v4_cursorfix_g1` | **训练中** | `…/2026-08-14_16-56-03_*_v4_cursorfix_g1` | GPU1；v4 train+sidecar；active-or-next + 不误跳 cursor；scratch 50k |
| 2026-08-17 | `v6_contactpred_imag3_2k_g2` | **已停**（用户停） | `…/2026-08-17_*_v6_contactpred_imag3_2k_g2` | GPU2；g_pred 1500it 版；未训完 |
| 2026-08-17 | `v6_contactpred_imag3_g800_2k_g2` | **已停**@iter7 | `…/2026-08-17_17-36-21_*_g800_2k_g2` | Family 诊断 4095 vs 4096 |
| 2026-08-17 | `v6_contactpred_imag3_g800_diagfix_2k_g2` | **完成**@2000 | `…/2026-08-17_17-46-53_*_g800_diagfix_2k_g2` | GPU2；`g_pred` 全程 0；recall 卡 ~0.22 |
| 2026-08-18 | `v6_contactpred_stumble_2k_g1` | **已停**@iter~1310（ckpt `model_1249`） | GPU1 scratch 2k；闪 gate，imagined 未真正进 PPO | 多头+ρ* world Z+两层 query+干净 proprio+stumble−2 |
| 2026-08-18 | `v6_contactpred_stumble_2k_g1_gatelatch` | **已停**@iter 1947（ckpt `model_1748`） | `…/2026-08-18_14-52-25_*_g1_gatelatch` | sticky gate **过关**：latch@1293、ramp 一次到 1、此后不闪；imagined 仍偏弱 ≈−0.023 |
| 2026-08-18 | `rw_ctrl_2k` | **已停**@~1565（ckpt `model_999`） | `…/2026-08-18_15-43-10_*_rw_ctrl_2k` | GPU0；deficiency w3；1500 横评只拉开记账 |
| 2026-08-18 | `rw_imag_pos_2k` | **已停**@~1601（ckpt `model_999`） | `…/2026-08-18_15-43-34_*_rw_imag_pos_2k` | GPU2；support w3 |
| 2026-08-18 | `rw_imag_pos_w44_2k` | **已停**@~1619（ckpt `model_999`） | `…/2026-08-18_15-43-59_*_rw_imag_pos_w44_2k` | GPU3；support w4.402；imagined 贴 0.28 |
| 2026-08-18 | `rw_imag_pen_w9_2k` | **已停**@~1587（ckpt `model_999`） | `…/2026-08-18_15-44-25_*_rw_imag_pen_w9_2k` | GPU4；deficiency w9；\|imagined\|≈3×ctrl |
| 2026-08-18 | `rw_stumble_w8_2k` | **已停**@~1617（ckpt `model_999`） | `…/2026-08-18_15-44-51_*_rw_stumble_w8_2k` | GPU5；stumble−8；该项≈4×ctrl |
| 2026-08-18 | `rw_pack_pos_2k` | **已停**@~1557（ckpt `model_999`） | `…/2026-08-18_15-45-16_*_rw_pack_pos_2k` | GPU6；pos w4.4+stumble−6；imagined 同 G3 |
| 2026-08-18 | `rw_imag_ssrexp_w006_2k` | **已停**@~1471（ckpt `model_999`） | `…/2026-08-18_16-03-55_*_rw_imag_ssrexp_w006_2k` | GPU7；`ssr_exp` w=0.06；eplen 略高，gaps 未拉开 |
| 2026-08-18 | `ssrexp_w006_auth_g1` | **已停**@~2750（ckpt `model_2747`） | `…/2026-08-18_17-09-43_*_ssrexp_w006_auth_g1` | GPU1；auth 过关；`ssr_exp` 未与 stance 合并 |
| 2026-08-18 | `ssr_phase_w24_g1` | **已停**@~2770（未存新 ckpt） | resume auth `model_2747` | GPU1；w=2.4 短跑；gate 关时 stance \(r^f\)≈0.50 |
| 2026-08-18 | `ssr_phase_w32_g1` | **已停**（短跑，未当对照） | resume auth `model_2747` | GPU1；w=3.2 先 2k，后改 1e4 重开 |
| 2026-08-18 | `ssr_phase_w32_10k_g1` | **已让卡**（GPU1 现跑 V7-A） | `…/2026-08-18_21-38-39_*_w32_10k_g1` | 单 critic \(r^f\) w=3.2；08-19 TB ~6740 |
| 2026-08-18 | `ssr_phase_w32_groupedgae_g0` | 见目录 | `…/2026-08-18_21-36-03_*_groupedgae_10k_g0` | V6 双头 GAE；GPU0 现空闲 |
| 2026-08-19 | `phaseA_pred_action_sens` | **诊断完** | `artifacts/predictor_action_sensitivity/…_model_7000/` | GPU1 `model_7000`；\(R_\rho=0.019\)，\(S_\mu=0.066\)；\(r^f\)≈state-risk |
| 2026-08-19 | `phaseB_horizon_sens` | **不作断言** | `artifacts/predictor_action_sensitivity/…_model_7246_phaseB/` | 95 帧 salvage **不作为路线标准**；下一刀改 Δa 序列一致性 |
| 2026-08-19 | `delta_a_seq_consistency` | **诊断完** | `v4_test_seed42` + g0 `model_9000` | GPU5；C1 中位 0.89，\(R_{\mathrm{coh}}\) 0.77；**排除「Δa 自己抖掉」**；unsafe 桶作废 |
| 2026-08-19 | `sonic_residual_tug` | **诊断完** | `…_model_9000_sonic_residual_tug/` | GPU2；\(C_{\mathrm{restore}}\) 中位 **−0.44**，\(K_{\mathrm{foot}}\) 中位 **−0.01**；不是 restoring |
| 2026-08-20 | `sonic_flat_ik_tug` | **诊断完（v1+v2）** | `…/sonic_flat_ik_tug_formal_256x1500_g3/` + `…/v2split_128x120_g3/` | A：\(C_{\mathrm{restore}}\) **−0.69**（不对消）；B：\(C_{\mathrm{pd}}\) **−0.24**，\(C_{\tau,d}\) **+0.91**（阻尼≠setpoint restoring） |
| 2026-08-19 | `v6_diag_summary` | **阶段结论** | 见文末「V6 诊断阶段结论」 | Phase A / Δa 序列 / tug + flat IK tug；Phase B 与 IK overlay **不引用** |
| 2026-08-19 | `task_space_authority` | **否决，不作断言** | `…_task_space_auth/` | 外加 +5cm intent overlay ≠ residual 会跟 intent；足部跟踪约束低 |
| 2026-08-19 | `task_space_servo` | **否决，不作断言** | `…_task_space_servo/` | 同上；hold/servo 数字 **一律不引用** |
| 2026-08-18 | `action_authority_diag` | 代码 | V6 `Event/auth/*` | 四层动作权威诊断 |
| 2026-08-19 | `v7_eventgru_groupedgae_20k_scratch_g2` | **已停**（value 炸） | `…/2026-08-19_22-12-19_*_groupedgae_20k_scratch_g2` | 双头 GAE + recurrent 1D return bug；it≈11 vf→1.4e5 |
| 2026-08-20 | `v7_eventgru_contactpred_20k_scratch_g1` | **已停**@~8110 | `…/2026-08-20_09-57-21_*_contactpred_20k_scratch_g1` | GPU1 **A**；08-21 停；中期 KL/LR 病态见下文 |
| 2026-08-20 | `v7_eventgru_groupedgae_smoke20_g2` | **完成**@20 | `…/*_groupedgae_smoke20_g2` | B 修复后 smoke：vf~0.29–0.36，KL 0.008→0.014 |
| 2026-08-20 | `v7_eventgru_groupedgae_20k_scratch_g2` | **已停**@~7860 | `…/2026-08-20_10-21-59_*_groupedgae_20k_scratch_g2` | GPU2 **B**；08-21 停；**勿 resume** 08-19 坍塌目录 |
| 2026-08-20 | `v7_eventgru_triplegae_smoke20_g4` | **完成**@20 | `…/2026-08-20_10-54-33_*_triplegae_smoke20_g4` | C smoke：vf 0.19–0.21，三头 adv 全有；未炸 |
| 2026-08-20 | `v7_eventgru_triplegae_20k_scratch_g4` | **已停**@~7440 | `…/2026-08-20_11-07-53_*_triplegae_20k_scratch_g4` | GPU4 **C**；08-21 停 |
| 2026-08-20 | `v7_eventgru_triplegae_idrew_smoke20_g3` | **完成**@20 | `…/2026-08-20_15-00-10_*_triplegae_idrew_smoke20_g3` | C idrew smoke：**通过**；vf 0.19–0.20，KL 0.009→0.014；aux=0 + identity∈safety |
| 2026-08-20 | `v7_eventgru_triplegae_idrew_20k_scratch_g3` | **已停**@~5940 | `…/2026-08-20_15-20-39_*_triplegae_idrew_20k_scratch_g3` | GPU3 **C-idrew**；08-21 停；~3k 已先入持续高 KL |
| 2026-08-20 | `v7_asonic_bypass_smoke20_g5` | **完成**@20 | `…/2026-08-20_16-31-02_*_asonic_bypass_triplegae_smoke20_g5` | **通过**：vf 0.19→0.22，KL 0.008→0.012；三头正常；数据流 dim 已核 |
| 2026-08-20 | `v7_asonic_bypass_20k_scratch_g5` | **已停**@~5630 | `…/2026-08-20_16-40-40_*_asonic_bypass_triplegae_20k_scratch_g5` | GPU5 **C-bypass**；08-21 停 |
| 2026-08-20 | `v7_rewardv1_triplegae_smoke20_g0` | **完成**@20 | `…/2026-08-20_18-55-35_*_rewardv1_triplegae_smoke20_g0` | **通过**：path −22.8%；imagined=0.304；TD outcome 非零；KL p90=0.0138 |
| 2026-08-20 | `v7_rewardv1_triplegae_20k_scratch_g0` | **已停**@4749（ckpt `model_999`） | `…/2026-08-20_19-22-00_*_rewardv1_triplegae_20k_scratch_g0` | RewardV1 基线；停时 KL≈0.031、LR 地板、path≈0.65 |
| 2026-08-20 | `v7_rewardv1_exptrack_20k_scratch_g6` | **已停**@4530（ckpt `model_999`） | `…/2026-08-20_19-44-56_*_rewardv1_exptrack_20k_scratch_g6` | ExpTrack 消融；停时 KL≈0.025、LR 地板 |
| 2026-08-20 | `v7_rewardv1_feet60path40_20k_scratch_g7` | **已停**@4649（ckpt `model_999`） | `…/2026-08-20_19-45-31_*_rewardv1_feet60path40_20k_scratch_g7` | Feet60/Path40；停时 imagined≈0.62、path≈0.39 |
| 2026-08-21 | `v7_rewardv1_legsonly_fixedbatch_20k_g0` | **已停**@1824（ckpt `model_1500`） | `…/2026-08-21_10-25-34_*_legsonly_fixedbatch_20k_scratch_g0` | 12D+固定批；**未改善** KL/LR；legs std 大降；terrain≈1.95 未拉开 |
| 2026-08-21 | `v8_causal_balancedadv_2k_probe_g1` | **已停/坍塌**@1222（ckpt `model_1000`） | `…/2026-08-21_11-48-48_*_v8_causal_balancedadv_2k_probe_scratch_g1` | 原 V8 负 Path；mean_reward≈−43；bad_ori≈0.51；**判为训练坍塌** |
| 2026-08-21 | `v8_positivepath_1k_probe_g0` | **重开**@GPU0（修 motion_time_out） | `…/2026-08-21_16-51-48_*` 旧跑作废；新 run `*_motto_scratch_g0` | 训练 termination 曾漏挂 `motion_time_out`；已改 MotionCompletion + 重启 |
| 2026-08-25 | `keybody_guidance` v1 | **已停/结论**@`model_1249` | `…/2026-08-25_21-48-21_pecp_kb_guidance_quantile_frontier_curr_20k_scratch_g2` | Phase-A 链路成立；PPO 健康优于旧 V8；curriculum 过严锁 L0；foot/pelvis 早平台；见文末 |
| 2026-08-26 | `keybody_guidance` v2.1 | 已停，保留 source `model_249` | `…/2026-08-26_15-37-55_kbv21` | V2.1 quality-gated curriculum 的恢复源；后续诊断从此点开始 |
| 2026-08-27 | `kbv21diag2` | **在训**@GPU2 | `…/2026-08-27_14-35-33_kbv21diag2` | 从上述 `model_249` resume 至目标 5249；第二轮 state-conditional diagnostic |
| 2026-08-27 | `fixed32l5` | **在训**@GPU3 | `…/2026-08-27_14-49-40_fixed32l5` | 32 条固定稳态 locomotion × fixed inverse-pyramid-stairs L5 |
| 2026-08-27 | `fixed1l5` | **在训**@GPU4 | `…/2026-08-27_14-50-27_fixed1l5` | 单条 normal-walk × fixed inverse-pyramid-stairs L5；保留随机 RSI |
| 2026-08-27 | `kbent5e3` | **在训**@GPU5 | `…/2026-08-27_14-55-57_kbent5e3` | V2.1 scratch；唯一算法差异为 entropy `5e-4→5e-3` |
| 2026-08-27 | `kbresinit01` | **在训**@GPU6 | `…/2026-08-27_14-56-42_kbresinit01` | V2.1 scratch；残差均值头随机零均值初始化，输出 RMS≈0.1 |
| 2026-08-27 | `kbv2c70ent` | **在训**@GPU7 | `…/2026-08-27_15-34-12_kbv2c70ent` | path-only V2 curriculum：70% up / 30% down / 3 streak，entropy `5e-3` |
| 2026-08-27 | `kbv2c70l5ent` | **在训**@GPU0 | `…/2026-08-27_15-50-57_kbv2c70l5ent` | 同 GPU7，但首批 episode 强制 L5；之后回归正常 V2 curriculum |
| 2026-08-28 | `kbv3fixed1` | **在训**@GPU3 | `…/2026-08-28_17-12-30_kbv3fixed1` | KB-v3 ClosedLoop scratch；单 motion `neutral_walk_ff_180_R_002__A534`；无 reload/failure sampling；V2.1 PECP curriculum |

> **2026-08-06**：断言旧 `r3a_soft` 进入平台期后，落地 **soft + terrain-level 软门控**（dual-pass 验证）。正式日志为 **12:01 起 soft+gate scratch 批**。  
> **2026-08-07**：§7 / mag001；停架构消融与 noarms；Teacher 补 loco 同款 `bad_orientation(0.8)`，两路 **resume**（soft@16434、mag001@1992）。  
> **结论（2026-08-07）**：**当前主要瓶颈在 reward 与 loss 的塑造，不在网络结构、参数量或输入信息量**（见 Soft+gate 节「架构批结论」）。  
> **2026-08-10**：两路 badori **停训**；TB 平台确认；loco 部分 batch 正式对照 → **P0（mag 0.05→0.01）未过关**（见 §8）。  
> **2026-08-10**：首批 Lift 早夭后重开 **2×2**：课程×bad_ori；v2 早相 ep_len 正常爬升（见 §9.2）。  
> **2026-08-10**：Lift 中期粗评 **baseCurr ≫ hardBoost**（§9.3）；开 **LegChain** 整链松绑（§9.4，v2 在训）。
> **2026-08-11**：Lift 高 KL 收紧为 **σ 膨胀 / mean residual 不涨**（§9.5）；落地 **LegChain-KLSafe**；优先 stoch vs det eval。
> **2026-08-11**：审计发现 Teacher 的逐关节 std / reduced-action mask / LegChain mag 与分组 action-rate 使用了 SDK 顺序，而实际 action 是 Isaac articulation 顺序；停止所有仍在运行的旧语义 Teacher，scratch 重开 `refadv_jointfix`（§9.6）。
> **2026-08-11**：GPU3 scratch 重开正确关节顺序的原始 Lift-LegChain-KLSafe reward，作为 GPU2 `refadv_jointfix` 的干净 reward 对照（§9.6）。
> **2026-08-11**：RefAdv profiling 确认额外耗时全部位于 rollout collection；停止 GPU2 密集 raycast 首版，scratch 重启 `refadv_jointfix_sparse`（§9.6）。
> **2026-08-12**：停止 08-11 `jointfix_control` 与 `refadv_jointfix_sparse`。结论：joint-order 修复是必要的语义修正，但单独并非 terrain/progress 平台主因；RefAdv 首版/稀疏版也不是决定性突破。启动 **reward 结构调整** run：GPU5/GPU6 主对照 + GPU0–4/7 targeted ablations / data ablation（§9.7）。
> **2026-08-13**：为复杂动作轨迹引入前置改造：path projection / curriculum 改为 arclength band-limited；FootholdActual v3 改成 contact-event state machine，并以 Feet60 默认权重在 GPU0 启动 combined v3 train split、episode 20s（§9.8）。
> **2026-08-13**：停掉已收敛/无明显增益的 08-12 分支：`terrainadv_v2_5050`、`privobs_5050`、`privobs_combined_ep20`、`badori10_5050`。当前仍在跑：GPU7 Feet60、GPU2 Feet60 top-plane、GPU3 frontier30，以及 GPU1 FootholdActual-v3 minref5 正式版（§9.7–§9.8）。
> **2026-08-14**：GPU1 scratch 开 FootholdActual **v4 正式长训**（v4 train lib + sidecar、gatefix `track_path_short_safe`）；课程门槛不改。
> **2026-08-14 晚**：零残差几何审计后，用 **cursorfix**（active 飞行段不跳下一跳）scratch 重开 GPU1。
> **2026-08-18 晚**：8 路 imagined/stumble sweep 在 ~1500 只拉开记账、不拉开课程/gaps；停 7 路 scratch。GPU1 auth 确认 Δa 有事件选择性、无地形选择性；`ssr_exp` 并未与 stance 合并。V6 改为论文式一项 \(r^f\)（`kind=ssr_phase`）；swing 仍由 `g_pred` 开关，w 用 GPU1 `model_2747` 重标为 **3.2**。GPU0 对照：落脚组单独 critic + 组分 GAE。
> **2026-08-20**：V7 Event-GRU scratch 三路对照（同一 V7 env / 33 项 reward，**不 resume** V6）。A 单 critic（GPU1）、B 双 critic GroupedGAE（GPU2，recurrent 多头 return 已修）、C 三 critic TripleGAE（GPU4）。C 的 20 it smoke 已过。Actor / GRU 输入输出 / hidden 更新见文末「V7 Event-GRU」。
> **2026-08-20 晚**：V7 关 PPO residual aux；env 加 level-gated `residual_flat_identity_l2`（→ TripleGAE **safety**）。GPU3 C `idrew` smoke 通过后起 **idrew 2w scratch**（A/B/旧 C 长训不停、不 resume）。
> **2026-08-20 傍晚**：落地 **V7-AsonicBypass**（`a_SONIC` 不进 CrossAttn query；`a_feat`→GRU；出头 `MLP([f_t;z_e;a_SONIC])`）。GPU5 smoke@20 **通过**后起 **bypass 2w scratch**（与 idrew / 旧 C 对照）。
> **2026-08-20 评测**：默认分桶改为 **`v4_test_unseen_seed42`**（v4 test + 真 OOD 随机级高楼梯，10 批）。`loco_seed42_v2` / `v4_test_seed42` 仅作历史对照，勿混比。
> **2026-08-21**：停 G0–G7 全部 V7/RewardV1 长训并复盘中期 KL/LR 病态；随后起 **LegsOnly+FixedBatch**（GPU0）与 **V8 Causal balanced-adv 2k 探针**（GPU1）。
> **2026-08-21 午后**：V7↔V8 全量 TB 对照确认：causal reward 有效、KL/LR 未根治、负 Path living cost 主导 mean_reward≈−46；落地独立 **V8.1 PositivePath**（path 仿射为正、原 V8 保留），smoke@2 通过；**尚未**开 V8.1 探针长训。
> **2026-08-21 15:40**：停 GPU0 LegsOnly 与 GPU1 原 V8；断言 LegsOnly **未改善** KL/LR、腿部 std 相对全身残差大降、terrain 未拉开；原 V8 **判为训练坍塌**。  
> **2026-08-25 晚**：KeyBody Guidance 长训（quantile frontier curriculum）scratch 在 GPU2 成功起训；技术说明见 `docs/perceptive_sonic_keybody_guidance_doc.md`。
> **2026-08-26**：KB Guidance **v1 长训结论**（非彻底失败）：reward/PPO 可学且 PPO 健康度优于旧 V8；主瓶颈是 **过严 curriculum 锁 terrain≈L0** + foot/pelvis 早平台。已落地 **v2 代码**（3D sole + streak curr + adapt intent），用户自行 scratch 起长训（不可 resume v1）。
> **2026-09-03**：停全部在训 **Foot-only KB**（GPU2–7）；TB 对照 r3a_soft 后判定为本批 **训练失败**（非实现 bug）。主因：`entropy_coef=5e-3` 把 LegsOnly σ 顶到 ~0.48–0.53（r3a≈0.20）→ 视频抖动；弱 path + Foot-KB 主导 + 课程偏快 → 早平台。详见证文末「Foot-only 批失败结论」。**勿**从本批平台 ckpt 续训当新基线。
> **2026-09-03 午**：Foot-only agent **已改**探索旋钮（仅 Foot-only 族，不动 Compact 主线）：`entropy_coef` `5e-3→1e-3`；腿维 `max_noise_std` `0.65→0.35`（LWRP 变体仅腿维）。Reward / curriculum 重设计方案见下节「Foot-only 下一刀方案」——**尚未改代码**。
> **2026-09-07 晚**：起训 **R3A-Balanced**（G4/G6）与 **Balanced-KBFoot**（G0/G7）；确认 adapt-lead / TightCurr 课程分数对 RewTerm **weight 幅度不变**（`tests/test_r3a_curriculum_weight_invariance.py`），改 weight 不必重调 `support_score_up` 等阈值。
> **2026-09-08 晨**：对齐进度——Balanced Fixed1/full 与 soft Fixed1 **均已跑满 5k**（`model_4999`）；仍训：KBFoot G0/G7、FootSig G2/G3；GPU1 旧 KB Guidance v1 sibling 仍占卡。代码侧 R3A 基类已冻结 `terminate_on_motion_complete=True`（soft Fixed1 **该次** dump 仍为 false）。
> **2026-09-08 午前**：落地 **sidecar 事件级接触**（`foot_sidecar_stance_support` + `illegal_foot_contact` 罚；取消 per-frame `reference_contact_timing`）+ 课程独立 illegal 门（≤0.12 升 / ≥0.35 降）。**尚未**用新配方起训；在跑的 KBFoot/FootSig 仍是旧 reward。`motion_time_out`→GAE/PPO timeout bootstrap 按代码核对为正确（见正文）。
> **2026-09-08 近午后**：scratch 起训 **Balanced full 2k**（GPU4）：sidecar-legal stance + illegal(+fragmentation) + `foot_stumble` + Δa=`legs_waist`；课程阈值不改；新增 TB `Curriculum/r3a_gates/{legal_contact_coverage,…}`；后停于 ~1.2k。
> **2026-09-08 近午**：R3A **冻结合同**再收两刀——(1) 全部 R3A runner 默认 Δa=`legs_waist`；(2) `foot_stumble` 替代 `foot_lateral_collision`。Full-motion Balanced **LR 贴地 + 课程贴底**原因写进正文。
> **2026-09-08 下午**：落地 **EventCurr v2**；Soft/TightCurr gym 废弃；仅保留 Balanced / Balanced-KBFoot。GPU4 scratch **5k** `…eventcurr_v2…_5k_video`。
> **2026-09-08 傍晚**：Unified EventCurr-v6 主对照 G5/G6（Intent+EventGRU）已起训；GPU2 追加 **NoTCRSGate×SimpleHier** 架构消融（同 env，关 Event-GRU），run `…17-20-18_*_nogate_simplehier_5k_g2`；dump 已核 `architecture=simple_hierarchical_intent`、Δa=15、v6 合同。
> **2026-09-09**：EventCurr full-motion 软化——`success_streak` 3→**1**；`out_of_window_down` 0.25→**0.30**。三路 Unified 已 **resume `model_2249` + competence mean seed**（非 scratch）；ckpt 现亦持久化 `event_curr_curriculum_state`（旧 ckpt 用 TB mean 近似恢复）。
> **2026-09-09 午后**：GPU3/4 起训 **SimpleHier Capacity-L** 扩网 scratch（currsoft 门槛、无 EventGRU）：G3=扩 actor only、G4=扩 actor+critic；对照 G2 基线 SimpleHier。~370 it 时 competence≈2.15（currsoft 爬课明显快于旧 streak=3）；G3/G4 互差尚小。
> **2026-09-09**：**R3A-Balanced 网络改版**（gym id 不变，**不可** resume 旧 Intent ckpt）：CrossAttn Q=`proprio_hist` only；trunk=`[e_h;ctx;e_a;e_p]`→`1024-512-512`（`adaptor_embed_dim=256`）；Critic→TripleGAE task/style/physics。详见正文「R3A-Balanced proprio-Q」。
> **2026-09-09 15:06**：GPU7 scratch 起训新网 + currsoft EventCurr（对齐 KB soft）；对照 `15-13-53`；tmux `pecp_r3a_balanced_proprioq_triplegae_currsoft_g7`；已过 Learning iteration 0。
> **2026-09-09 15:25**：停 15D proprioq；Balanced Δa 改 **14D `legs_waist_rp`**（锁 `waist_yaw`→SONIC）；GPU7 scratch `…lwrp14_currsoft…`（tmux `…_lwrp14_currsoft_g7`）。
> **2026-09-09 16:07**：核对 waist std floor + 扫 KB 五路 KL/LR。KB 腰维 **min=0.02 真实生效**（`update_distribution` clamp）；Balanced LWRP14 腰维仅 **min=0.001**。KB：**无** Balanced 式 yaw≈99%→LR 贴地；仅 gate g6 贴地且 top1=`waist_pitch`（σ钉 0.02）。**未**整批改 14D scratch（4/5 健康；14D 不解 pitch@floor）。
> **2026-09-09 16:58**：`17-04-24` Balanced Fixed1 `model_4999` 定性验收（inverse stairs L4/L5，Fixed1 motion，curriculum mesh）——**走得好**：抬脚明显；**L4 inverse 无磕碰、无滑步**。视频 `…/videos/inverse_stairs_L4L5_fixed1_model4999_currmesh_20260909_164426/`。
> **2026-09-09 18:40**：TB `Episode_Reward` 改 **按实际存活秒**归一化（代码已落；**在跑 cleover 不停、本段仍用旧 Isaac 口径**）。下趟 resume/scratch 起生效。详见正文。

---

## Direct Locomotion

> 平铺残差 Teacher：Δa/Δh + PECP/AdaptLead/R3* Intent，**不经**分层 high-level intent 接口。
> 与下方 Hierarchical 线独立 task / experiment；勿把 H1 跑次混进本分支正文。

### 当前代码默认配置（Δa Teacher 主线）

> **2026-07-30**：正式主线切换为 **关节残差 Δa**。Δh（64 维 latent residual）代码保留，仅作对照 / 后续实验，不再作为默认训练入口。
> **2026-08-03**：AdaptLead 三路线（R2/R3/R4）均训满；评测优先 **R3** `model_29880.pt`。开启 R3a reward 分支。
> **2026-08-04**：删除所有训练 shell wrapper；训练统一使用多行 `python scripts/rsl_rl/train.py`。同日启动 R3b–R3e / R3d2 / H1。
> **2026-08-05**：因 R3a 族 **KL 异常增幅**，**暂停 08-03/08-04 全部相关实验**（见索引表）；启动 `r3a_soft` 验证平滑 reward + NaN 防护 + wrist std floor。确认有效后再重启暂停项。训练禁止再写 `.sh` wrapper。
> **2026-08-06**：`r3a_soft`（soft-only）TB 确认 KL 回到 R3 量级后继续训至 **平台期**（terrain≈4.4）；Δh 对照劣于 Δa 已停。随后落地 **soft+level 门控**（`gate_mode=level` + 三项 cost 衰减），dual-pass 验证后 8 路 soft+gate **scratch** 重开（含 r3a / 架构消融 / NoArms / H1）。

#### 启动

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco

# 主线：标准 PECP reward + Δa PPO
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a \
  --run_name=pecp_delta_a_taskstd_ent5e4 \
  agent.policy.residual_scale=1.0 \
  env.commands.motion.max_num_load_motions=2048

# R2：AdaptLead（path 正项 + style hinge）+ baseline Δa
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-AdaptLead \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_adapt_lead \
  --run_name=pecp_delta_a_adapt_lead_pathpos_s075 \
  agent.policy.residual_scale=1.0 \
  env.commands.motion.max_num_load_motions=2048

# R3：同 AdaptLead reward + Intent Actor 网络
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent \
  agent.policy.residual_scale=1.0 \
  env.commands.motion.max_num_load_motions=2048

# R4：同 AdaptLead 各项 + Constrained PPO（objective/constraint 拆分）
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Constrained \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_constrained \
  --run_name=pecp_delta_a_constrained \
  agent.policy.residual_scale=1.0 \
  env.commands.motion.max_num_load_motions=2048

# 备选 Δh（非主线）：把 task 改为 Unitree-G1-29dof-Perceptive-Sonic，
# experiment_name 改为 g1_perceptive_sonic_teacher，residual_scale 改为 0.1。
```

#### Env（标准 Δa / 与 PECP 共用）

| 项 | 值 |
|----|-----|
| task（主线） | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA` |
| task（AdaptLead / R2） | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-AdaptLead` |
| task（R3 Intent） | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent`（同 AdaptLead env） |
| task（R4 Constrained） | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Constrained`（同 AdaptLead env + 约束 PPO） |
| `num_envs` | 4096 |
| `max_num_load_motions` | 2048 |
| episode | 10 s，`decimation=4` → 50 Hz |
| 感知 | torso height map 1.5×1.5 m / 0.1 m；foot scanner |
| curriculum（标准） | **`terrain_levels_success`** |
| curriculum（AdaptLead） | **`terrain_levels_adapt_lead`**（path score + style hinge） |

**Termination**（仅 `anchor_ori` + timeout）：

- `bad_anchor_ori`：\|motion_g_z − robot_g_z\| > **0.6**
- 无 `anchor_pos` / 脚 ee 硬杀

**Reward**：标准 Δa 用分层 Gaussian tracking + 脚门控；AdaptLead 用 stance/clearance/path 正项 + style hinge（见下文 adapt_lead 节）。

#### PPO / Policy（Δa 主线）

| 项 | 值 |
|----|-----|
| 动作空间 | **Δa dim=29**；`a = a_SONIC + λ·Δa`（冻结 SONIC 出 `a_SONIC`） |
| `residual_scale` λ | **1.0** |
| `init_noise_std` / `max_noise_std` | **逐维 task 向量**（见 DeltaA agent cfg） |
| actor / critic LR | **1e-4** 起，KL adaptive（floor 1e-5） |
| `desired_kl` | **0.01** |
| PPO | `entropy_coef=5e-4`，`max_grad_norm=1.0` |
| residual aux | magnitude 等对 **Δa**（非整段 a） |
| motion resample | 每 250 iter |

#### 备选：Δh Teacher（代码保留）

| 项 | 值 |
|----|-----|
| 启动入口 | `python scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic ...` |
| task | `Unitree-G1-29dof-Perceptive-Sonic` |
| 动作 | Δh dim=64 → frozen FSQ/decode → 29 DoF |
| `residual_scale` | 0.1 |
| 说明 | 历史主路径；探索/平台问题见下方实验记录，**勿当当前默认** |

#### 评测 / 录制注意

- **同 GPU 不可并行** train / eval / record（易 OOM 或 Kit 冲突）
- **默认正式评测（2026-08-20 起）**：batched `v4_test_unseen_seed42`，见文首「正式评测口径」。`TASK` 与训练 task 族一致；`--terrain_pack unseen`；v4 **test** lib。
- 历史 `loco_seed42_v2` / 通用 `write_schedule` 仅用于复现旧数字或临时小 schedule，**不是**新实验验收。
- Success = 无硬终止 ∧ ρ_progress>0.85 ∧ T_stall,max<1s。详见各 run 的 `evals/*/NOTES.md`。
- 旧版 survival-only：`scripts/perceptive_sonic/eval_pecp_terrain_success.py`（勿当诊断主路径）
- 录制：`scripts/perceptive_sonic/play_gate1_record_videos.py`（`dones` 即停录）

---

### 共享设计备忘

#### 相对 `std05_nocap` 之后的代码演进（2026-07-27）

其后已对齐 HOI / 分层跟踪 / 成功课程 / 仿真标定门控；**默认配置 ≠ `std05_nocap` 产物**。

| 域 | `std05_nocap` 当时 | 当前默认 |
|----|-------------------|----------|
| `init_noise_std` / `max_noise_std` | 0.5 / 不限幅（脚本） | **0.05 / 0.5** |
| `desired_kl` / actor LR | 0.02 / 3e-4 | **0.01 / 2e-5**（`adaptive_lr_max=2e-4`） |
| `entropy_coef` / `max_grad_norm` | 0.005 / — | **0.01 / 0.1** |
| `residual_magnitude_coef` | ~1e-3 | **0.1**（HOI `latent_l2`） |
| tracking | 一体式 | **分层 A** + 脚地形门控 |
| 门控 | 无 / 曾用 var | **`max(g_spread, g_hole)`** |
| `meta_action_rate_l2` | 无 | **-0.01**（非 pnp 的 -0.1） |
| curriculum | `terrain_levels_tracking` | **`terrain_levels_success`** |

#### 地形门控（仿真标定）

脚本：`scripts/perceptive_sonic/analysis/simulate_height_scanner_gate.py`  
对照：`PECP_SONIC_TERRAIN_CFG` + Teacher scanner `1.5×1.5 @ 0.1`。

| 参数 | 值 | 含义 |
|------|-----|------|
| `clip_half` | 0.40 m | 抑制 gaps −5 m 洞污染 |
| `spread` | P95−P5（裁剪后去均值） | 几何起伏 |
| `spread_flat` / `spread_hard` | 0.03 / 0.25 m | 线性饱和 |
| `hole_rel` / `hole_flat` / `hole_hard` | 1.0 / 0.02 / 0.10 | 洞占比 |
| `gate_alpha` | 0.85 | 脚项最大衰减 |

预期：`flat→0`；`rough≈0.09`；`stairs` 易≈0.6→难=1；gaps 见洞→1。  
局限：极深 inverse stairs 也可能抬高 `hole_frac`。

#### 探索两极矛盾（2026-07-28）

| 极端 | 表现 | 误判 |
|------|------|------|
| 放宽 cap=0.5 + entropy=0.01 | `layered_success`：~400 iter 顶满，reward 贴 ~13 | 「必须大探索才能学地形」 |
| 收死 cap=0.15 + resume 已饱和 | `keepstd_resume`：平台 ~28，std 钉死 | 「一收紧就只能中等」 |

`keepstd_resume` 差，很大一块是 **resume 时 std 已饱和 + KL 压 LR**；`kl_slow_curr` 同是 ~0.15 cap，后期 MeanReward 可到 **~47–48**。  
建议下一 Δh 跑走中间：`max_noise_std∈[0.2,0.25]`，`entropy_coef=0.005`，`meta=-0.01`（已落地），可选 `desired_kl` 略抬到 0.012–0.015。

---

### 实验记录

#### 2026-07-23 `kl_slow_curr`

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher/2026-07-23_16-22-32_pecp_delta_h_kl_slow_curr` |
| **迭代** | ~1332，`model_1245.pt` |
| **后期** | MeanReward ~47–48，std 顶满 0.15 |
| **备注** | 旧称实验 #1；参考基线 |

> 后续 `keepstd_resume` 从此 ckpt resume；keepstd 后 reward 掉到 ~28 且未恢复，故不再从此续训探索。

---

#### 2026-07-24 `keepstd_resume`

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher/2026-07-24_17-12-58_pecp_delta_h_kl_slow_curr_resume_keepstd` |
| **ckpt** | 自 `kl_slow_curr` 的 `model_1245.pt` → `model_29884.pt` |
| **关键配置** | `max_noise_std=0.15`，`resume_std_reset=false`，`desired_kl=0.01` |
| **备注** | 旧称实验 #2；已停 |

##### 训练曲线（平台期）

| 指标 | 约值（iter ~2k–29k） |
|------|----------------------|
| MeanReward | ~28（`kl_slow_curr` 后期 ~47–48） |
| mean episode length | ~350（原 ~440） |
| terrain level（均值） | ~3.75 |
| `Policy/mean_noise_std` | **0.150 全程钉死** |
| KL | ~0.014–0.015 |
| actor LR | **~60% iter 贴 `1e-5`** |
| `token_change_rate` | ~0.21 |
| `residual_l2` | ~0.06（RMS Δh ~0.24） |

##### 评测（`model_29884`，2048 env × 35 cells，`anchor_ori` threshold=0.8）

**总体 cell 成功率：82.1%**（偏乐观，终止条件松）

| 地形 | 成功率 | 备注 |
|------|--------|------|
| rough / slope / obstacles / stairs↑ | 95–97% | 表面很强 |
| random_grid | 86% | L4 仅 **37%** |
| inverse_stairs↓ | 58% | L2–4 约 39–43% |
| **gaps** | **44%** | L0/L1 仅 **27–28%** |

CSV：`…/evals/pecp_terrain_success_20260727_105627.csv`

##### 原因分析

1. **探索锁死**：`max_noise_std=0.15` + resume 继承饱和 std。
2. **KL 刹车过重**：KL ~0.014 > `desired_kl=0.01` → LR 大半贴下限。
3. **Resume 起点差**：reward/ep_len 低于 `kl_slow_curr` 收敛态。
4. **任务信号**：gaps/下坡楼梯弱；`terrain_aware_sampling=false`。
5. **评测/终止偏松**：`anchor_ori` threshold=0.8。

##### 后续

→ 探索试跑见 `std05_nocap`；任务/门控/课程见「当前默认」与 `layered_success`。

---

#### 2026-07-27 `std05_nocap`

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher/2026-07-27_11-49-13_pecp_delta_h_std05_nocap_kl02` |
| **启动入口** | 直接调用 `scripts/rsl_rl/train.py` 的 Δh task（旧 launcher 已删） |
| **tmux** | `pecp_std05_nocap` |
| **resume** | 否 |
| **备注** | 旧称实验 #3；探索设定产物，**勿当当前默认配置** |

##### 相对 `keepstd_resume` 的改动

| 项 | `keepstd_resume` | `std05_nocap` |
|----|------------------|---------------|
| `init_noise_std` | 0.05（resume 后继承 0.15） | **0.5** |
| `max_noise_std` | **0.15（顶满）** | **0（不限幅）** |
| `desired_kl` | 0.01 | **0.02** |
| `anchor_ori` threshold | 0.8 | **0.6** |
| `sole_z_offset` | -0.03 | **-0.035** |
| `num_envs` | 6144→4096 | **4096** |

##### 当时待观察

- std 是否离开 0.15、是否失控
- actor LR 是否仍长期贴 `1e-5`
- MeanReward 能否超过 keepstd 平台 ~28
- `anchor_ori` 终止比例

---

#### 2026-07-27 `hoi_ppo`（中间试跑）

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher/2026-07-27_15-27-35_pecp_delta_h_hoi_ppo` |
| **说明** | HOI PPO 对齐早期试跑；**标定门控重写前**。正式分层+门控见同日 `layered_success`。 |

---

#### 2026-07-27 `layered_success`

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher/2026-07-27_17-52-21_pecp_delta_h_layered_success` |
| **tmux** | `pecp_layered_success` |
| **配置** | HOI PPO + 分层脚门控（spread/hole）+ `terrain_levels_success`；当时 **`meta_action_rate_l2=-0.1`（过重，后已改）** |
| **迭代** | 约至 **10.5k**（分析时） |
| **状态** | 平台锁死 / 基本判失败 |
| **备注** | 旧称实验 #4 |

##### 相对 `keepstd_resume` 对齐对比（TB）

对齐：`keepstd_resume` 从 resume@1245 **rezero** 后截同长相对窗口。  
Canvas：`canvases/layered-vs-keepstd-tb.canvas.tsx`  
导出：`scripts/perceptive_sonic/analysis/tb_compare_layered_vs_keepstd.json`

| 指标 | `layered_success` late | `keepstd` 对齐 late | `keepstd` 平台 15–25k |
|------|------------------------|---------------------|----------------------|
| MeanReward | **~13.2** | **~28.0** | ~28.1 |
| ep_len | ~327 | ~348 | ~350 |
| terrain level | ~3.8 | ~3.7 | ~3.75 |
| `mean_noise_std` | **0.50 钉死** | 0.15 | 0.15 |
| `anchor_ori` 终止 | **~0.43** | ~0.35 | ~0.35 |
| body_pos error | ~0.41 | ~0.41 | — |

##### 开局形态

- MeanReward 前几百步可冲 40–50，约 **iter 250** 掉到 ~15 以下，之后贴 **~13–14**。
- std：**iter ~375** 达 0.49+，此后钉 **0.5**；entropy ~46。

##### 原因分析

1. **探索失控（主因）**：`init=0.05` + `max_noise_std=0.5` + `entropy_coef=0.01`。
2. **更脆**：摔倒更多；terrain 两边都卡 ~3.8，课程非主矛盾。
3. **当时 meta=-0.1 过重**：Episode meta ≈ −2.2（约合 MeanReward −22）；`keepstd` 无此项。
4. 脚门控作用整项 XYZ——设计如此。

##### 本跑之后的代码修正

| 项 | 修正 |
|----|------|
| `meta_action_rate_l2` | **-0.1 → -0.01**（HOI term 默认） |
| 探索共识 | 中间档：`max_noise_std≈0.25` + `entropy_coef=0.005` |
| 诊断 | 开 `delta_a_ablation` |

---

#### 2026-07-28 `delta_a_ablation`

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a/2026-07-28_09-55-38_pecp_delta_a_ablation` |
| **tmux** | `pecp_delta_a` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA` |
| **目的** | 同 PECP reward/curriculum；PPO 在关节残差；**残差路径不经 FSQ/Decoder** |
| **备注** | 旧称实验 #5；进行中 |

##### 公式与模块

```text
a_SONIC = G(FSQ(h_ref))                 # frozen baseline
Δa      = Adaptor(a_SONIC, z_hm, S_skip)  # PPO 动作，29 维；参考支路=关节空间
a       = a_SONIC + Δa                  # residual_scale 默认 1.0
```

| | Δh Teacher | 本消融 |
|--|------------|--------|
| PPO 动作 | 64 维 `Δh` | **29 维 `Δa`** |
| Adaptor 参考输入 | `h_ref` | **`a_SONIC`** |
| 残差是否过 FSQ/Decoder | 是 | **否** |
| Env / reward | `PerceptiveSonicEnvCfg` | **同一套** |

##### 约束（对象 = 残差 Δa，非整段 a）

**PPO aux**（coef 同 Δh）：magnitude 0.1 → `mean(Δa²)`；vel/acc=0；flat_identity 0.01；`token_change_rate` 仅 log（基线 token，几乎恒 0）。

**Env**：`meta_action_rate_l2=-0.01` → `‖Δa_t−Δa_{t−1}‖²`；`full_latent_rate_l2=-0.01` 仍罚 FSQ(h_ref)（可后续置 0）；`action_rate_l2=-0.05` 罚最终 `a`。

同权、不同尺度：Δa 默认 `λ=1`、29 维 vs Δh `λ=0.1`、64 维。

##### 探索默认（首跑；已过时）

| 项 | 值 |
|----|-----|
| `residual_scale` | **1.0** |
| `init_noise_std` | 0.05（标量） |
| `max_noise_std` | **0.25**（标量；实际可能继承 HOI 0.5） |
| `entropy_coef` | **0.01**（偏大，易把 std 熵增顶满） |

##### 判读约定

- **很快能抬腿 / MeanReward 明显上去** → 主瓶颈偏 **latent / FSQ / 冻结 Decoder**
- **仍然学不动** → 更可能是 **reward / curriculum / 探索**

##### 中间结论（~4k iter）

MeanReward ~39（优于 `layered_success` ~14），曲线有成功趋势，但进度变慢/近平台；判断 **entropy_coef=0.01 过大** 驱动 std 膨胀，而非通路本身失效。

---

#### 2026-07-28 `delta_a_taskstd_ent5e4`

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a/…_pecp_delta_a_taskstd_ent5e4`（启动后填全） |
| **tmux** | `pecp_delta_a`（新 session，勿 resume 旧 ablation） |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA` |
| **目的** | 同 Δa 消融通路；修探索超参后重训 |

##### 相对 `delta_a_ablation` 的改动

| 项 | 旧 | 新 |
|----|----|----|
| `entropy_coef` | 0.01 | **5e-4** |
| `learning_rate` | 2e-5 | **1e-4** |
| `max_grad_norm` | 0.1 | **1.0** |
| `init_noise_std` | 标量 0.05 | **逐维任务预算中值** |
| `max_noise_std` | 标量 | **逐维 cap** |

逐维（G1-29 URDF 序；腕少动）：

| 组 | init | max |
|----|------|-----|
| hip/knee/ankle | **0.16** | **0.65** |
| waist | **0.10** | **0.40** |
| shoulder/elbow | **0.045** | **0.20** |
| wrist | **0.02** | **0.075** |

##### 启动命令

```bash
cd /home/zzk/humanoid/oppo_perceptive_sonic
# 若旧 session 仍在跑，先停：tmux kill-session -t pecp_delta_a
SESSION=pecp_delta_a
tmux new-session -d -s "${SESSION}" -c "$PWD" bash -lc '
source /home/zzk/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a \
  --run_name=pecp_delta_a_taskstd_ent5e4 \
  agent.policy.residual_scale=1.0 \
  env.commands.motion.max_num_load_motions=2048
exec bash
'
```

---

#### 2026-07-30 `adapt_lead_pathpos_s075`（R2）

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a/2026-07-30_10-54-36_pecp_delta_a_adapt_lead_pathpos_s075` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-AdaptLead` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-AdaptLead` |
| **迭代** | ~29880 / 30000（TB） |
| **ckpt** | **目录内无 `model_*.pt`**（仅 events + params；评测需找回） |
| **状态** | 完成；AdaptLead 三路线基线 |

##### 相对此前训练的差别

| 相对谁 | 网络 | Reward / 优化 |
|--------|------|----------------|
| 标准 Δa `taskstd_ent5e4` / ablation | **不变**（baseline Δa：池化 CNN + FiLM；`a_SONIC` 参考） | PECP 分层 Gaussian → **AdaptLead**：path/stance/clearance **正项** + style **hinge 罚**；课程 `terrain_levels_adapt_lead`（权重见下文「奖励草案」） |
| 07-29 `adapt_lead_calibsoft` | 同 baseline | path 从 **hinge cost** 改为 **正奖励**；style 权到 −0.75 / vel −0.35 |
| 同日早停 `adapt_lead_pathpos` | 同 | 本跑才把 style 抬到 −0.75 并训满 |

##### 晚期（25k–30k，TB）

| 指标 | 约值 |
|------|------|
| MeanReward | ~26.8 |
| terrain level | ~4.83 |
| path_progress / path_short | ~2.05 / ~1.56 |
| ep_len / ori 终止 | ~378 / ~0.287 |
| mean_noise_std / residual_l2 | ~0.198 / ~0.038 |

相对 07-29 terrain≈1.2 平台：**path 正塑形已生效**，课程可爬到 ~4.8。三路线对照见「R2 / R3 / R4 对照简表」。

---

#### 2026-07-30 `pecp_delta_a_intent`（R3）

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-07-30_18-06-07_pecp_delta_a_intent` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent` |
| **tmux / GPU** | `pecp_r3_intent` / CUDA 1 |
| **迭代 / ckpt** | 29880；**`model_29880.pt`**（共 ~180 个快照） |
| **agent** | `PerceptiveSonicTeacherIntentRunnerCfg`；`architecture=intent` |
| **状态** | 完成；**评测优先** |

##### 网络架构（相对 R2 / 标准 Δa baseline）

| 模块 | baseline（R2 / 标准 Δa） | **Intent（R3）** |
|------|-------------------------|------------------|
| Height encoder | `PerceptiveSonicTeacherEncoder`：CNN → **全局池化** → 单向量 | `PerceptiveSonicTeacherSpatialEncoder`：CNN → **4×4 token 网格** + 2D 位置编码（保留空间布局） |
| Adaptor | `PerceptiveSonicTeacherAdaptor`：FiLM；输入偏 **当前帧** proprio + `a_SONIC` | `PerceptiveSonicTeacherIntentAdaptor`：`q = MLP([a_SONIC; h_ref; proprio_hist])`，对地形 token **cross-attn**（`attn_heads=4`）→ zero-init 头出 Δa |
| 参考支路 | 主要 `a_SONIC` | **同时**喂 `a_SONIC` 与 **`h_ref`**（latent 意图） |
| Proprio | 中心帧 / 池化用法 | **整段** `proprio_seq` history 展平进 query |
| 动作空间 | Δa dim=29，`a = a_SONIC + Δa` | **相同**（intent 强制 `residual_mode=delta_a`） |

代码：`encoder.py` SpatialEncoder；`adaptor.py` IntentAdaptor；`teacher_module.py` `architecture="intent"`。

##### Reward / PPO（相对此前）

| 相对谁 | 差别 |
|--------|------|
| **R2** | **Env reward、课程、PPO 超参相同**；唯一主变量 = Intent 网络 |
| 标准 Δa PECP | 同 R2：用 AdaptLead 正项+hinge，而非分层 Gaussian PECP |
| 07-29 hinge-path | 继承 R2 的 path 正项设定，不回到 path-as-hinge |

PPO：`PerceptiveSonicTeacherPPO`，`entropy_coef=5e-4`，LR/KL 同 Δa 主线。

##### 晚期 TB（vs R2）

| 指标 | R3 | R2 | 解读 |
|------|----|----|------|
| MeanReward | **~32.6** | ~26.8 | 同奖励尺度下更高 |
| terrain | ~4.79 | ~4.83 | 持平 |
| path_progress / short | **2.15 / 1.63** | 2.05 / 1.56 | 路径更好 |
| ori 终止 | **~0.259** | ~0.287 | 更稳 |
| body / joint / anchor err | **略优** | 基准 | 跟踪全面略好 |
| KL / std | ~0.020 / ~0.197 | ~0.015 / ~0.198 | KL 略高；探索仍健康 |

**结论**：在不动 reward 的前提下，空间–时序 Intent 网络带来稳定增益 → **当前主评测候选**。

---

#### 2026-07-30 `pecp_delta_a_constrained`（R4）

| 项 | 值 |
|----|-----|
| **目录** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_constrained/2026-07-30_18-18-17_pecp_delta_a_constrained` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Constrained` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Constrained` |
| **tmux / GPU** | `pecp_r4_constrained` / CUDA 2（首启曾因 `training_type` 未识别 ConstrainedPPO 失败，已修后重拉） |
| **迭代 / ckpt** | 29880；**`model_29880.pt`** |
| **agent** | `PerceptiveSonicTeacherConstrainedRunnerCfg`；网络 **baseline**；algo `PerceptiveSonicTeacherConstrainedPPO` |
| **状态** | 完成；约束消融，**非**当前评测首选 |

##### 网络架构

与 **R2 相同**（baseline Δa：池化 CNN + FiLM）。**不**用 Intent。相对标准 Δa / R2：**网络无新结构**。

##### Reward / 优化（相对 R2 与标准 Δa）——本路线的核心差别

Env 仍挂 **同一套 AdaptLead 项**（path 正项、style hinge、reg 权重与 R2 一致），但 **PPO 看到的目标被拆开**：

```text
# runner._rewrite_constrained_step
objective = env_reward − Σ(constraint_term × dt 贡献)
GAE / surrogate ← objective          # path / stance / clearance_ok / survival 等
Lagrange 约束   ← raw cost C_i        # style hinge、slip、impact、clearance 罚、contacts…
λ̇ ∝ (C_i − limit_i)，λ ∈ [0, lagrange_max=5]
```

| 角色 | 项（默认） | limit（每步 raw） |
|------|-----------|-------------------|
| **约束** | `track_hinge_{anchor_ori,upper_ori,upper_pos,vr_upper}` | 0.20 |
| | `track_hinge_angvel` | 0.25 |
| | `foot_slip` / `foot_touchdown_impact` | 0.15 |
| | `foot_swing_clearance`（罚项）/ `foot_contact_force` | 0.20 |
| | `undesired_contacts` | 0.10 |
| **objective** | 其余正项与未列入约束的项（含 path_short/progress、stance、clearance_ok、terminate 等） | — |

超参：`lagrange_lr=5e-3`，`lagrange_init=0.1`，`lagrange_max=5`，`cost_advantage_coef=1`。

| 相对谁 | 差别摘要 |
|--------|----------|
| **R2** | 网络同；**优化器**从「加权和标量 PPO」→「objective GAE + 自适应 λ 约束」；TB 的 MeanReward = objective，**不可与 R2 直接比** |
| **R3** | 网络弱一档（无 Intent）；优化器为 Constrained；env 项集合同 AdaptLead |
| 标准 Δa PECP | 奖励形态已是 AdaptLead；再叠加约束 PPO，而非 PECP Gaussian |

##### 晚期 TB 与 λ 行为

| 指标 | R4 | R2/R3 | 解读 |
|------|----|-------|------|
| logged MeanReward | ~37.4† | 26.8 / 32.6 | † objective-only |
| terrain | **~3.99** | ~4.8 | 课程更弱 |
| path_progress | **~1.88** | 2.05 / 2.15 | 路径更差 |
| ori 终止 | ~0.306 | 0.287 / 0.259 | 更脆 |
| anchor_pos err | **~0.92** | ~0.70 / ~0.67 | 跟踪最差 |
| clearance_ok / slip | 最好 / 较好 | — | 约束压接触类有效 |
| residual_l2 | ~0.063 | ~0.038–0.040 | Δa 改写更大 |
| λ late | clearance / angvel / vr_upper **顶满 5**；slip≈4.7；force/impact/anchor_ori≈0 | — | 过紧约束挤占 path |

**结论**：约束改善了部分接触/摆动指标，但 λ 顶满后路径与课程受损。后续应松 limit / `lagrange_max`，或减少进入约束的 style 项；评测主线仍推 R3。

---

### 后续备选

- **优先评测** R3 `model_29880.pt`（对照 R4；R2 ckpt 需找回）
- R4：下调 clearance / angvel / vr_upper 的 `constraint_limits` 或 `lagrange_max`；避免 λ 顶满挤占 path
- Δa 上可选关掉 `full_latent_rate_l2`
- gaps / inverse_stairs **过采样**或分阶段课程
- `terrain_aware_sampling=true`
- 加强 swing clearance / 跨洞正奖励
- 绝对倾角 termination（`bad_orientation`）叠加
- 前期减弱 DR / push
- 门控 `g` 缓存、避免脚两项重复 `quantile`
- 脚项拆 xy/z，仅对 z 乘地形门控
- B/C：可学习门控 / 结构化 Δh
- 调 hinge：`ε_flat/hard`、`λ`、`track_cost_up/down`；看 Episode `track_hinge_*` 是否常年≈0 或顶满

---

### R2 / R3 / R4 对照简表（AdaptLead 三路线）

> 共享：Δa（29）、`residual_scale=1`、逐维 task std、`entropy_coef=5e-4`、actor LR 1e-4 + KL adaptive、
> `PerceptiveSonicAdaptLeadEnvCfg` 各项（path 正项 + style hinge + reg）、课程 `terrain_levels_adapt_lead`、
> loco 过滤 motion lib、`num_envs=4096`、`max_num_load_motions=2048`、30000 iter。
> TB 对比：`scripts/perceptive_sonic/analysis/tb_compare_r2_r3_r4.json`；Canvas：`r2-r3-r4-tb-compare`。

| 维度 | **R2** `pathpos_s075` | **R3** Intent | **R4** Constrained |
|------|----------------------|---------------|---------------------|
| task | `…-DeltaA-AdaptLead` | `…-DeltaA-Intent` | `…-DeltaA-Constrained` |
| 网络 | **baseline**：全局池化 height CNN + FiLM adaptor（当前帧 proprio；参考 `a_SONIC`） | **intent**：4×4 地形 token + 2D pos；**整段** proprio history；`a_SONIC`+`h_ref`+history → query，**cross-attn** 地形 token → Δa | **同 R2 baseline** |
| PPO | `PerceptiveSonicTeacherPPO`（标量 reward GAE） | **同 R2**（只换网络） | `PerceptiveSonicTeacherConstrainedPPO`：GAE 只吃 **objective**；style/slip/… 作 **Lagrange 约束** |
| Env 项组成 | AdaptLead 加权和进回报 | **同 R2**（env 回报形态不变） | env 仍算同一套项；runner 把约束项贡献从 GAE 目标里剥掉 |
| 相对标准 Δa PECP | reward/课程换成 AdaptLead（见下节草案） | 同左 + Intent 网络 | 同左 + 优化器拆 objective/constraint |
| late MeanReward† | ~26.8 | ~32.6 | ~37.4（**objective-only**，不可直接比） |
| late terrain | **~4.83** | ~4.79 | ~3.99 |
| late path_progress | ~2.05 | **~2.15** | ~1.88 |
| late ori 终止 | ~0.287 | **~0.259** | ~0.306 |
| late body/anchor err | 中 | **最好** | 最差（anchor_pos ~0.92） |
| ckpt | **缺失**（仅 events） | `model_29880.pt` | `model_29880.pt` |

† `Train/mean_reward`：R2/R3 = 完整 env 回报；R4 = path/stance/survival 等 objective（约束项已剥离）。

---

### 奖励草案：`adapt_lead`（2026-07-28；07-30 path 正塑形）

形式：

```text
r_t = r_adapt(stance, clearance, path_short, path_progress)
      - λ_style C_style_hinge - λ_reg C_reg

path_short     = exp(-(e_short/σ)²)                         # ∈(0,1]
path_progress  = (1-α)·exp(-(lag/σ_l)²)·exp(-(d_lat/σ_d)²)
               + α·clip(Δs_proj/Δs_ref, 0, 1.25)            # α=pace_mix
C_i            = min(ReLU((e_i−ε_i)/s_i), v_max)²           # 仅 style
ε_i(t)         = ε_flat + (ε_hard−ε_flat)·g_terrain
```

| 角色 | 项 | weight / 关键参数 |
|------|----|------------------|
| **r_adapt** | `foot_stance_support` | **+2.0**（防原地刷分） |
| | `foot_swing_clearance_ok` | **+1.5** |
| | **`track_path_short`**（A） | **+2.5**；σ 0.08→0.16 |
| | **`track_path_progress`**（B） | **+4.5**；σ_lag 0.35→0.70；σ_lat 0.20→0.45；pace_mix=0.35 |
| **C_style** | anchor_xy | **−0.2**；0.18→0.40；s=0.15 |
| | anchor_ori / upper ori / upper pos / VR upper | **−0.75**（配 path 正项抬升） |
| | linvel / angvel | **−0.35** |
| | feet / VR feet | **−0.15 / −0.2**（保持软，留给 PECP） |
| **C_reg** | clearance 罚 / slip / impact / contacts | −0.75 / −0.20 / −0.10 / −0.40 |
| | meta / action_rate / terminate | −0.01 / −0.05 / −10 |

课程：`terrain_levels_adapt_lead` —— success ∧ **path 正项分数 ≥ 0.30** ∧ style hinge mean C ≤ **0.35** 升级；
path 分数 < 0.08 或 hinge ≥ 1.50 可降级。**不再**把 path 放进 hinge cost。

07-29→07-30 变更理由：path 作 hinge 时易饱和死梯度，策略只刷 stance/clearance，terrain≈1.2 平台；
根因是 path 未进主目标。hinge 包装函数仍保留供消融。

```bash
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-AdaptLead \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_adapt_lead \
  --run_name=pecp_delta_a_adapt_lead_pathpos \
  agent.policy.residual_scale=1.0 \
  env.commands.motion.max_num_load_motions=2048
```

代码：`mdp/trajectory_track_rewards.py`；`mdp/adapt_lead_rewards.py`；env `PerceptiveSonicAdaptLeadEnvCfg`；
task `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-AdaptLead`。

正式 run 记录见上文「实验记录」中 R2 / R3 / R4；三路线对照见「R2 / R3 / R4 对照简表」。

---

### R3a：R3 Intent 的足端 reward 改进分支（从头训练；2026-08-03）

> **状态（2026-08-05）**：**暂停**（因相对 R3 的 KL 异常增幅）。  
> scratch：`2026-08-03_20-01-11_pecp_delta_a_intent_r3a` → 末 ckpt **`model_7719.pt`**。  
> resume：`2026-08-03_20-07-03_pecp_delta_a_intent_r3a_resume29880` → 正式评测过 `model_38595`，继续训至 **`model_42330.pt`** 后暂停。  
> 待 `r3a_soft` 验证后再重启；勿在旧硬门控 reward 配置上续训。

对照基线是 R3 `model_29880.pt`，但 R3a **不加载该 checkpoint**：Intent Actor、critic、
optimizer 均随机初始化并从 iteration 0 训练。网络、观测和 `residual_scale=1.0` 与 R3 相同；
冻结的官方 SONIC checkpoint 仍作为动作基座加载，不属于 PPO resume。独立 task：
`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A`。名称 R3a 表示它是 R3 的直接
reward 改进分支；R4 保留给此前的 Constrained Path–Style PPO 实验。

#### R3 基线测评：`model_29880.pt`

来源：`evals/no_disturbance_model_29880/merged/summary.json`。共 5,824 episodes，使用
deterministic policy mean action；success 同时要求无 hard termination、progress ratio >0.85
且最长 stall <1 s，而不是只看是否摔倒。

| split | episodes | success | progress ratio | orientation termination | touchdown support | clearance violation | swing collision / ep |
|---|---:|---:|---:|---:|---:|---:|---:|
| overall | 5,824 | **54.26%** | 0.785 | 12.02% | 0.589 | 39.71% | 25.88 |
| train-like | 2,688 | 57.14% | 0.770 | 8.41% | 0.613 | 40.56% | 26.87 |
| motion coverage | 896 | 62.50% | 0.894 | 6.92% | 0.619 | 40.43% | 18.68 |
| unseen terrain | 1,344 | 50.97% | 0.737 | 18.90% | 0.563 | 38.66% | 25.15 |
| cross-combination | 896 | **42.30%** | 0.794 | **17.63%** | **0.529** | 38.00% | **31.18** |

R3 没有明显“站着不走”的局部最优：stall episode rate 为 0，stall time fraction 仅
0.32%。主要瓶颈是复杂地形下落脚和提前避障不足：overall unsupported touchdown rate
41.06%、severe under-clearance rate 19.57%；gaps / inverse stairs success 仅 34.62% / 35.34%，
orientation termination 分别为 38.10% / 19.47%。因此 R3a 针对未来落脚支撑、前瞻摆动
净空和足端横向撞击做密集塑形，而不改变 R3 的 Intent Actor 表达能力。

#### R3a 改动

主要变化：

- `foot_stance_support` 扩展为 phase support：stance 使用真实 ankle scanner；swing 从 10 帧
  motion reference 中检测下一次 touchdown，并以“当前真实足端 + reference 剩余位移/转角”
  预测落脚位姿；在该位姿上复用 0.16×0.06 m、2 cm 分辨率足底网格，对 terrain mesh
  动态 raycast，使 support 在 swing 全程成为与实际足端纠正相关的密集信号；同时用预计
  touchdown sole Z 拒绝低于可达高度 25 cm 以上的深坑底，避免把平坦 gap 底误判为支撑；
  仅在真实 foot air-time ≥0.04 s 且 reference 当前同样处于 swing 时启用，防止把 reference
  下一完整 gait cycle 的远期落脚点错配给即将发生的真实 touchdown；
- touchdown 后 0.12 s 内继续给予额外足底支撑奖励，并惩罚 support fraction `<0.5`；
- touchdown 初段按 `Fxy - 0.25·Fz` 惩罚脚尖/脚侧撞击，与正常竖直承重分开；
- swing clearance 改为前瞻 swept corridor：将 motion reference 的未来足端 XY 按当前
  robot anchor 对齐，在中央 1.5 m height map 中扫描未来 0.5 s、半径 10 cm 的路径；
  目标始终是 corridor 地形高度 `+4 cm`，并以 `0.35 m/s` 可达抬升包络向当前时刻传播，
  因而障碍尚未到脚底时就会产生梯度；raw cost capped；
- 移除 `clearance_ok +1.5` 饱和正项：swept hinge 已同时覆盖当前局部净空和未来 corridor，
  避免策略通过延长 swing 或过度抬脚累计正奖励；swept 权重设为 `-0.75`，净空 margin
  设为 4 cm，达到目标后梯度归零；
- `feet_acc -5e-6→-2e-6`、`action_rate -0.05→-0.02`、meta rate `-0.01→-0.005`；
- 新增 late-swing XY settling，只限制落地前高速横移，不压制 early/mid-swing 修正；
- PPO residual magnitude `0.1→0.05`；scratch optimization 保持 R3 的 actor LR `1e-4`、
  5 epochs 和 desired KL `0.01`；
- curriculum 晋级要求提高到 path/progress `0.8`，并加入 support/contact 门槛。

默认从头训练：

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

并行的 R3 resume 对照（reward/env 与 scratch 完全相同）：

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_resume29880 \
  --resume --load_run=2026-07-30_18-06-07_pecp_delta_a_intent \
  --checkpoint=model_29880.pt \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false \
  agent.algorithm.learning_rate=3.0e-5 \
  agent.algorithm.adaptive_lr_min=1.0e-5 \
  agent.algorithm.desired_kl=0.012 \
  agent.algorithm.num_learning_epochs=3
```

训练配置：

- 无 `--resume`、`--load_run` 或 `--checkpoint`，PPO iteration 从 0 开始；
- 默认 4,096 env、每进程最多加载 2,048 motions、训练 50,000 iterations；runner 和
  launcher 的默认 `max_iterations` 均为 50,000；
- experiment root 继续使用 `g1_perceptive_sonic_teacher_delta_a_intent`，run name 为
  `pecp_delta_a_intent_r3a`；
- actor LR `1e-4`、adaptive minimum LR `1e-5`、desired KL `0.01`、5 PPO epochs，与 R3
  的 scratch optimization 一致；仅将 residual magnitude coefficient 从 `0.10` 放宽到
  `0.05`；其余 policy / Intent Actor / observation 不变；
- resume 对照继承 R3 actor/critic/optimizer/iteration，并自动切换为 fine-tune actor LR
  `3e-5`、desired KL `0.012`、3 PPO epochs；residual magnitude coefficient 同为 `0.05`；
- terrain mix：gaps 0.22、inverse stairs 0.22、stairs 0.18、rough slope 0.10、discrete
  obstacles 0.08、rough 0.10、random grid 0.10；训练时关闭 terrain cache；
- curriculum 晋级要求 path ratio / progress ≥0.80、support score ≥0.45、contact cost ≤0.20。

前瞻 swept-clearance 与 predictive phase-support 已使用 R3 `model_29880.pt` 的
deterministic mean action 做真实 rollout 复验。干净复验为 loco motion lib、无 interval
push、16 env × 300 steps：两项 reward 的 debug raw value 与 RewardManager 实际计分最大误差
均为 `1.19e-7`；当时 5 cm swept baseline 的 under-clearance 中位数为 0、P90 为 4.61 cm；
predictive support 覆盖
63.3% 的真实 swing 样本。统一 swing/stance 的 first-contact-plane 支撑定义后，落地前最后
一次预测对真实 touchdown support 的 MAE 为 0.0864、中位数为 0、相关系数为 0.720；这比
旧的混合支撑定义（MAE 0.406、相关系数 0.247）明显更连续。结果保存在
对应的 reward 诊断结果保存在该 R3 run 的 `diag/` 目录。随后统一 clearance objective：移除旧正项并将
swept 设为 4 cm / `-0.75`；4 env × 2 steps runtime smoke test 确认 RewardManager 为 28 项、
旧项不存在且 swept 计分最大误差仍为 `1.19e-7`。tensor-only 测试覆盖 corridor、未来障碍、
无效 ray、landing detection 和 footprint support，目前共 15 项通过。

#### R3a resume 正式测评：`model_38595.pt`（2026-08-04）

run：`2026-08-03_20-07-03_pecp_delta_a_intent_r3a_resume29880`。该 checkpoint 在 R3
`model_29880.pt` 上继续训练约 8.7k iterations；使用与 R3 完全相同的 5,824-episode
no-disturbance schedule、deterministic mean action 和 full metrics 评测。逐 episode ID 完全配对。

| 指标 | R3 `model_29880` | R3a resume `model_38595` | 变化 |
|---|---:|---:|---:|
| overall success | 54.26% | **56.04%** | **+1.79 pp** |
| orientation hard fail | 12.02% | **11.37%** | -0.65 pp |
| alive but progress-fail | 33.72% | **32.59%** | -1.13 pp |
| progress ratio | 0.7851 | **0.7899** | +0.0048 |
| mean / max progress lag | 0.3786 / 0.8115 | **0.3700 / 0.7858** | -2.27% / -3.17% |
| unseen-terrain success | 50.97% | **54.91%** | **+3.94 pp** |
| level 8 / 11 success | 47.95% / 47.05% | **50.80% / 49.82%** | +2.86 / +2.77 pp |
| swing collision / episode | 25.88 | **24.51** | -5.27% |
| undesired contact mean | 0.1208 | **0.1108** | -8.24% |

配对转换为：R3 失败→R3a 成功 449 个，R3 成功→R3a 失败 345 个，净增加 104 个成功
episode；双侧 exact paired test `p≈2.52e-4`。增益主要来自 random grid（+3.73 pp）、
pyramid stairs（+3.00 pp）、inverse stairs（+2.88 pp）和 gaps（+2.04 pp）；rough terrain
回退 2.28 pp，cross-combination 仅提升 1.12 pp 且 progress / orientation termination 略差。

reward 诊断结论：横向磕碰和 undesired contact 确实减少；但 overall touchdown support
仅 0.5894→0.5905，stance support 0.7636→0.7575，severe under-clearance 反而
0.1957→0.2019。接触也略激进：slip event、touchdown vertical velocity 和 contact impulse
小幅增加。因此 R3a 是可信的 hard-terrain 增量改进，但尚未证明 predictive support 在所有
terrain 上形成统一收益；该结果直接动机是进一步提高地形空间分辨率，而不是继续同时改 reward。

> 评测后 resume run 仍继续训练至 **`model_42330.pt`**，之后因 KL 异常与全族暂停一并停训（见文首索引）。

#### R3b：8×8 高分辨率空间 token（从头训练；2026-08-04）

> **状态（2026-08-05）**：**暂停**@`model_10209.pt`（共用 R3a 硬 reward；等 `r3a_soft` 确认后再重启）。

| 项 | 值 |
|---|---|
| **run** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-04_10-14-02_pecp_delta_a_intent_r3b_hires8x8` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3B` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3B` |
| **tmux / GPU** | `pecp_r3b_hires_gpu1` / CUDA 1 |
| **初始化** | scratch PPO；冻结官方 SONIC 基座照常加载 |
| **规模** | 4,096 env；最多加载 2,048 motions；50,000 iterations |
| **暂停时 ckpt** | `model_10209.pt` |

R3b 只改变 R3a Intent Actor 的空间编码分辨率，reward、curriculum、PPO 和其余 adaptor
保持不变，用于隔离“更精细 HM 表达”本身的贡献：

```text
                         R3 / R3a                R3b
height map               16×16                   16×16
CNN strides              [2, 2]                  [2, 1]
CNN spatial feature      64×4×4                  64×8×8
terrain tokens           16×64                   64×64
attention embed / heads  256 / 4                 256 / 4
critic                    单个 scalar asymmetric critic（不变）
```

第二层卷积改为 stride 1，故 8×8 token 不是把 4×4 feature 用 adaptive pool 放大，而是保留
真实的 8×8 CNN feature。空间表示数值由 `16×64=1,024` 增至 `64×64=4,096`；空间 encoder
参数仅由 24,096 增至 27,168，新增 3,072 主要来自 positional embedding。Cross-attention
仍用单个 256-d motion/proprio query 查询 terrain tokens，embed 不随 token 数放大，以避免
同时改变空间分辨率和 adaptor 容量。

R3/R3a 默认 `cnn_strides=[2,2]` 保持不变；R3b 单独通过 policy config 设置
`token_grid=[8,8]`、`cnn_strides=[2,1]`。由于 positional embedding 从 `(1,16,64)` 变为
`(1,64,64)`，旧 R3/R3a PPO checkpoint 不能 strict resume，故 R3b 强制 scratch；冻结 SONIC
checkpoint 不受影响。实际保存的 `agent.yaml` 确认为 actor LR `1e-4`、critic LR `1e-3`、
desired KL `0.01`、5 PPO epochs、residual magnitude coefficient `0.05`、
`residual_scale=1.0`。空间 encoder 及旧默认兼容测试共 15 项通过。

训练期重点观察：R3a scratch 曾在约 4k 后 KL 偏高并把 actor LR 压到下限；R3b token 数为
四倍，需特别监控 KL、entropy、policy std、residual L2 和 terrain curriculum。建议 7.5k～10k
先与 R3a scratch 做 TB 对照，再决定是否执行完整 5,824-episode schedule。

#### R3c：显式 privileged future-foothold intent（从头训练；2026-08-04）

> **状态（2026-08-05）**：**暂停**@`model_5727.pt`（共用 R3a 硬 reward；等 `r3a_soft` 确认后再重启）。  
> 有效日志：`2026-08-04_18-02-39_pecp_delta_a_intent_r3c_priv_foothold`（早前短试目录已不存在）。

R3a 的 predictive support reward 使用下一次 reference touchdown，但 actor 只能从机器人中央
height map 和 motion latent 间接反推出对应落脚区域。R3c 将这部分信息显式提供给 Teacher
actor；这是训练期特权信息实验，目标是验证“落脚 reward 隐藏/空间混叠”是否是 R3a 收益有限
的主要原因。critic 结构和 critic observation 不变。

| 项 | 值 |
|---|---|
| **run** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-04_18-02-39_pecp_delta_a_intent_r3c_priv_foothold` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3C` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3C` |
| **tmux / GPU** | （已停）原 GPU 3 |
| **初始化** | scratch PPO；不 resume R3/R3a/R3b；冻结官方 SONIC 基座照常加载 |
| **规模** | 4,096 env；最多加载 2,048 motions；50,000 iterations |
| **网络基线** | R3b 8×8 spatial feature / 64 terrain tokens；R3a reward、curriculum 和 PPO |
| **暂停时 ckpt** | `model_5727.pt` |

对左右脚分别在 10-frame、0.1 s 间隔的 reference horizon 中搜索下一次完整
stance→swing→touchdown。reference 当前帧到 touchdown 的 XY 位移和 yaw 变化被对齐到机器人的
实测足端姿态，由此得到 live predicted touchdown center；随后围绕该点直接向 terrain mesh
发射 `7×7`、5 cm 间距的竖直 rays，覆盖约 `30 cm × 30 cm` 的未来落脚区域。

每只脚输出 57 维，左右脚合计 114 维：

```text
49  landing-centered relative terrain heights（归一化并截断到 [-1, 1]）
 3  recommended safe foothold dx / dy / dz
 2  selected support score / reference-center support score
 1  normalized time-to-touchdown
 1  valid landing-and-raycast flag
 1  clearance demand
```

safe foothold 在 `7×7` patch 内的 25 个候选中心上评估其 `3×3` sole neighborhood。评分同时使用
局部平面 RMSE、坡度、期望足底高度可达性、有效支撑点比例，并以较弱的距离项避免无必要的大幅
偏移。支撑高度取邻域中位数而不是平面均值，避免深坑或台阶边缘把推荐足底高度拉进空洞；没有
完整未来 touchdown 或没有有效 mesh hits 时整只脚的 intent 置零。

actor 新增独立 `Linear(114,256) + SiLU + LayerNorm` 分支，并将
`[a_SONIC, h_ref, proprio_history, foothold_intent]` 四路 256-d embedding 融合成原有单个
256-d query，再对 R3b 的 64 个 terrain tokens 做 cross-attention。输出仍是 29-d、zero-init
joint residual。R3c adaptor 约 1.120M 参数，旧三路 R3 adaptor 约 1.025M；attention embed、
heads、reward weights 均未提高。由于 rollout observation 和 query-fuse 权重形状都改变，R3c
有意不兼容旧 PPO actor checkpoint，便于做干净的 scratch 对照。

> **2026-08-04 footprint 对齐更新**：以上是原 R3c run 使用的历史几何。当前代码已将规划
> search patch 改为 `19×14`、2 cm 间距，即 `36×26 cm`；内部形成 `11×11` 个候选中心，
> 每个候选严格使用与左右脚 scanner 相同的 `9×4` rays / `16×6 cm` 支撑 footprint。
> raycast 中心同时加入 ankle→sole center 的前向 3.5 cm offset，但输出 correction 和 H1
> touchdown target 仍以 ankle-aligned control point 表示。当前 R3c observation 因此变为每脚
> `266+8=274` 维、双脚 548 维，旧 R3c actor checkpoint 不兼容，必须 scratch。

tensor math、缺失 ray、深坑、斜坡、旧/新 observation flatten round-trip 和 R3a reward 回归
共 23 项测试通过；新旧 adaptor 都通过 batch forward，且 zero-init residual 行为保持不变。

#### R3d：raw foot scanner + explicit motion reference（从头训练；2026-08-04）

> **状态（2026-08-05）**：**暂停**@`model_6723.pt`（共用 R3a 硬 reward；等 `r3a_soft` 确认后再重启）。  
> 有效日志：`2026-08-04_18-02-38_pecp_delta_a_intent_r3d_footscan_motionref`（早前短试目录已不存在）。

R3c 把未来 touchdown 检测、落脚区域 raycast、候选点搜索和 support score 都作为 Teacher
特权输入，可能让 Teacher 依赖 Student 的 depth history 难以直接重建的手工规划结果。R3d 保留
R3c 作为上界实验，另做一个更接近蒸馏信息边界的对照：删除整组 114-d future-foothold intent，
只向 R3b adaptor 增加当前左右足底 scanner 和 SONIC 本来就需要的 motion reference。

| 项 | 值 |
|---|---|
| **run** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-04_18-02-38_pecp_delta_a_intent_r3d_footscan_motionref` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3D` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3D` |
| **tmux / GPU** | （已停）原 GPU 4 |
| **初始化** | scratch PPO；R3c 继续独立运行 |
| **规模** | 4,096 env；最多加载 2,048 motions；50,000 iterations |
| **共享配置** | R3b 64 terrain tokens；R3a reward、curriculum、PPO |
| **暂停时 ckpt** | `model_6723.pt` |

每只足底 scanner 是 ankle-yaw 对齐的 `0.16 m × 0.06 m` 网格，2 cm resolution，即
`9×4=36` rays；左右脚按固定顺序拼成 72 维。输入不是 ray 起点到地面的 20 m 距离，而是
实测 ankle 对应的 nominal sole plane 与 terrain hit 的相对间隙：

```text
gap = (ankle_z - 0.035 - terrain_hit_z) / 0.10
foot_scans = clip([left_gap_36, right_gap_36], -1, 5)
```

正值表示地形在足底下方，负值表示地形高于 nominal sole；miss ray 记为最大间隙 5。这里没有
stance/swing phase、touchdown 预测、局部平面拟合、候选 offset、support/clearance score，只有
坐标相对化、米制归一化和有限范围裁剪。

motion reference 直接复用 rollout 已保存、冻结 SONIC encoder 同时消费的
`command_multi_future_nonflat(10×58) + motion_anchor_ori_b_mf_nonflat(10×6)`，合计 640 维，
不创建新的环境信息。R3d adaptor 为 72-d foot scans 和 640-d raw motion ref 各增加一个
`Linear→SiLU→LayerNorm` 256-d branch，再与 `a_SONIC`、`h_ref`、10-frame proprio history
共同融合成一个 256-d cross-attention query。critic、reward 和 residual action 都不变。

该输入仍然是 Teacher 特权信息，因为部署时没有物理足底 raycaster；但相较 R3c，它只是局部
几何测量。Student 可利用 depth history、关节状态推导的足端位姿去近似它，不需要同时蒸馏一个
隐藏的手工 foothold planner。需注意足部自遮挡和相机视野仍会造成不可完全观测，因此后续应对比
R3b/R3c/R3d 的 Teacher 提升幅度与 Student imitation gap，而不只比较 Teacher success。

#### R3e：增大 adaptor / critic 容量（从头训练；2026-08-04）

> **状态（2026-08-05）**：**暂停**@`model_10707.pt`（共用 R3a 硬 reward / 同源 PPO；等 `r3a_soft` 确认后再重启）。

R3e 保留 R3d 的 raw 双足 scanner、显式 640-d motion reference、R3a reward/curriculum/PPO 和
motion/terrain schedule；不引入 R3c 的 future-foothold planner 信息，也不改变任何 reward。初版将
R3b 的 8×8 terrain tokens 与 512-d adaptor/大 Critic 一起使用，在 4,096 env rollout 初始化后 OOM；
因此重启版将 encoder 的空间输出恢复为 R3/R3a 的 4×4，同时保留网络容量改动。

| 项 | 值 |
|---|---|
| **run** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-04_11-52-06_pecp_delta_a_intent_r3e_capacity` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3E` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3E` |
| **初始化** | scratch PPO；因 adaptor/critic shape 改变，不兼容 R3d checkpoint resume |
| **adaptor** | `adaptor_hidden_dims=[512, 256]`；512 既是五路输入分支、query/token projection 和 cross-attention embedding 宽度，也是 trunk 第一层宽度 |
| **critic** | `critic_hidden_dims=[1024, 512, 256]`；仍是同一份 privileged critic observation，纯 value MLP |
| **terrain encoder（OOM 修正）** | `token_grid=[4,4]`，即 `AdaptiveAvgPool2d((4,4))` / 16 tokens；`cnn_strides=[2,2]` 恢复 R3/R3a 的下采样，不再使用 R3b 的 `[2,1]` 和 64 tokens |
| **不变项** | R3d 的 raw scanner/motionRef observation、reward/curriculum/PPO；4,096 env、最多 2,048 motions、50,000 iterations |
| **暂停时 ckpt** | `model_10707.pt` |

注意 `actor_hidden_dims` 是 Isaac Lab schema 兼容字段，Teacher 实际 actor 不读取它；R3e 改的是
真正传给 `PerceptiveSonicTeacherIntentAdaptor` 的 `adaptor_hidden_dims`。这会使 query/context 拼接从
512-d 变为 1024-d，再经 `1024→512→256→29` residual head 输出动作。Critic 扩宽主要是为了避免将
包含 future motion、全身状态和 15×15 privileged height map 的 value 输入立即压缩到 256 维。R3e
不再是“R3d encoder 完全不变”的严格容量消融；它测量的是“大 adaptor/critic + 4×4 terrain tokens”
这一在 48 GiB 卡上可运行的组合。

#### R3d2：single normalized query MLP（从头训练；2026-08-04）

> **状态（2026-08-05）**：**暂停**@`model_7000.pt`（共用 R3a 硬 reward；等 `r3a_soft` 确认后再重启）。

R3d2 是 R3d 的 query-fusion 架构消融。R3d 原本将 `a_SONIC`、`h_ref`、10-frame proprio、72-d
foot scanner 和 640-d motion reference 分别经过独立非线性 MLP，再将五个 256-d embedding 融合成
attention query。R3d2 删除这些逐模态 MLP，只保留每个原始输入块的 `LayerNorm`，随后将其拼接，并由
一个共享 MLP 学习所有跨模态交互：

```text
[a_SONIC(29), h_ref(64), proprio(10×93), foot_scans(72), motion_ref(640)]
  → per-block LayerNorm → concat (D=1735) → Linear(1735,512) → SiLU → LayerNorm
  → Linear(512,256) → SiLU → LayerNorm → Q(256)
  → CrossAttention(Q, 64 R3d terrain tokens, 64 R3d terrain tokens) → Δa(29)
```

| 项 | 值 |
|---|---|
| **run** | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-04_18-02-37_pecp_delta_a_intent_r3d2_single_query` |
| **task** | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3D2` |
| **启动入口** | `scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3D2` |
| **初始化** | scratch PPO；不加载 R3d checkpoint |
| **唯一结构差异** | `query_fusion_mode=single_mlp`，`query_hidden_dims=[512,256]` |
| **严格对齐 R3d** | 8×8 / 64 terrain tokens、raw scanner + motionRef、critic `[256,256,256]`、R3a reward/curriculum/PPO、4,096 env、最多 2,048 motions、50,000 iterations |
| **暂停时 ckpt** | `model_7000.pt` |

这项实验检验分支式 Q encoder 是否构成不必要的瓶颈；terrain map 不展平，仍作为 K/V token 保留空间选择能力。
实现的 tensor shape 与旧 R3d 分支路径均通过 26 项回归测试。

---

### R3a-soft：平滑 reward + NaN 防护 + wrist std floor（scratch；2026-08-05）

对照基线仍是强 R3 `model_29880`，以及此前会卡住的 R3a scratch（terrain≈3.5、KL↑、
wrist-roll std→≈0.002）。本 run **不 resume**，task 仍为
`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A`（同一 R3A env/agent 入口，reward/
std 默认值已切到 soft 版）。

#### 为何暂停 08-04 族实验

TB / checkpoint 对照表明：

- **R3** KL μ≈0.015–0.020，terrain 可爬到 ~4.5–4.8；
- **R3a scratch 及共享 R3a reward 的后续变体**（R3b/c/d/e/d2，乃至 H1 的 outcome 项）
  在中后期出现更高 KL，并常伴随 actor LR 被 clamp 到 `1e-5`、terrain≈3.5 平台；
- wrist-roll std 对称塌缩到 ~0.002，而其余 wrist ≈0.07——总 KL 对均值微扰极度敏感
  是**放大器**，上游更可能是 touchdown/clearance **reward 方波与数值尖峰**
  （甚至 NaN/`0*inf` 泄漏喂爆 value）。

因此 **2026-08-05 起暂停**：`r3a` scratch、`r3a_resume29880`、`r3b`、`r3c`、`r3d`、
`r3e`、`r3d2`、`H1`。不在旧硬 reward 配置上盲目续训/扩架构；先用 `r3a_soft` 验证
reward 平滑与数值安全是否恢复 R3 式 KL 行为。

#### 相对原 R3a 的代码改动（写入配置 / 默认开启）

**1. Swept clearance（逻辑）**

- 删除有候选数量偏差的 `aggregate=logsumexp`（`LSE=h+logN/β`，N=256 时可虚高 ~18 cm）；
- 改为 `aggregate=softmax`：软 membership `w=σ((r−d)/s_d)` +  
  `p=softmax(βh+log w)` → `required=Σ p h`（同高候选无论多少个都回到同一高度）；
- 对非有限 ray 用 `safe_h`（避免 `0*inf/nan`）；保留 **Huber(δ=0.04)** 与 **soft-cap**；
- swing/stance 用 soft contact confidence 混合。

**2. Phase support / touchdown（逻辑 + 计分去重）**

- soft landing / predictive air-time / soft footprint support；
- 分权：`w_stance=c`、`w_swing=(1−c)g_air g_valid`（去掉双重 α）；
- **关闭**正向 `foot_touchdown_support`（避免与 dense phase support 三重计分）；
- `unsupported_touchdown` 权重 `-0.75→-0.4`，触摸窗改为 `c·g_air·exp(−T_contact/τ)`。

**3. NaN / Inf 数值防护（防 value 爆炸）**

- 统一 `gated_sum`：禁止 `gate*inf→nan`（lateral / contact_force / slip / impact / late_swing）；
- soft footprint 对非法 `expected_sole_z` 置零；hierarchical `where(active,…)`；
- path / tracking Gaussian、hinge、meta/latent rate 出口 `nan_to_num`；
- phase / swept / unsupported 出口 `_finite_reward`。

**4. Wrist std floor（PPO 探索，未改网络/KL 公式）**

- 六个 wrist：`init=min=0.02`、`max=0.075`；腿/腰/臂 min 仍 `1e-3`；
- 仍用 scalar std 学习（本轮不做 `log_std` 切换）；
- TB：`std/legs_mean|waist_mean|arms_mean|wrist_mean|left_wrist_roll|right_wrist_roll|min`。

单元测试：`tests/test_perceptive_sonic_r3a_reward_math.py` **19 passed**（含无偏 softmax、
混有 `inf/nan` ray、gated_sum、lateral 非激活门）。

#### 启动（GPU1 / tmux `pecp_r3a_soft`）

```bash
tmux new-session -d -s pecp_r3a_soft -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_soft \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A` |
| experiment | `g1_perceptive_sonic_teacher_delta_a_intent` |
| run 目录 | `2026-08-05_11-24-24_pecp_delta_a_intent_r3a_soft` |
| run_name | `pecp_delta_a_intent_r3a_soft` |
| tmux / GPU | `pecp_r3a_soft` / CUDA 1 |
| 初始化 | scratch（无 resume） |
| 观察窗 | 优先 **3k–8k**：`Loss/kl`、`std/left_wrist_roll`、`std/right_wrist_roll`、terrain level；对照 R3 与旧 R3a scratch |
| 重启门槛 | soft 的 KL 行为接近 R3、wrist-roll 不再砸穿到 `≪0.02` 后，再规划重启暂停的 08-04 族 |

#### 中期 TB 对照（2026-08-06，约 iter 12.5k）

窗口均值 ±200 iter。对照：旧硬门控 R3a scratch、强基线 R3、同配置 Δh soft。

| 指标 | soft @3k | @8k | @10k | @12k | 旧 R3a @7k | R3 @12k | 解读 |
|---|---:|---:|---:|---:|---:|---:|---|
| `Loss/kl` | 0.0151 | 0.0176 | 0.0187 | 0.0205 | **0.075** | 0.0183 | soft KL 贴近 R3；旧 R3a 已失控 |
| after2k KL p90 / max | — | — | — | soft **0.020 / 0.030** | old **0.079 / 0.181** | R3 0.024 / 0.093 | soft 无尖峰 |
| `Curriculum/terrain_levels` | 4.11 | 4.39 | 4.33 | **4.44** | **3.70**（从未到 4.0） | 4.73 | soft 已越过旧 R3a 平台 |
| first terrain≥4.0 / 4.5 | 1.2k / 4.2k | | | | never / never | 0.7k / 2.0k | soft 爬坡慢于 R3，但持续 |
| `Train/mean_reward` | 29.8 | 31.9 | 32.8 | 32.9 | 31.0 | 33.1 | 与 R3 同阶段接近 |
| `Episode_Termination/anchor_ori` | 0.270 | 0.252 | 0.244 | 0.245 | 0.290 | 0.265 | soft 硬失败占比更低 |
| `std/left_wrist_roll` | 0.039 | 0.070 | 0.075 | 0.075 | （旧无拆分） | — | 贴 floor 后回升到 cap≈0.075，未塌到 ~0.002 |
| `std/min` | 0.020 | 0.020 | 0.020 | 0.020 | — | — | wrist floor 生效 |
| actor LR | 1.1e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 | ~1.0e-5 | 与 R3 一样常贴 adaptive 下限（desired_kl=0.01） |

**结论（到 12.5k）**：soft 修复达成重启门槛的核心项——KL 正常、wrist-roll 不崩、terrain 已 >4.3。相对 R3 仍慢半级地形；可继续训满再评测，并择机用 soft reward 重启原先暂停的架构消融。

#### 平台期断言（2026-08-06，停训 @~13640）

合并 resume 目录 TB（末窗 ~500 iter）：

| 指标 | ~6.3k | ~12.6k | ~13.6k（停） | 判断 |
|---|---:|---:|---:|---|
| `Curriculum/terrain_levels` | 4.28 | 4.37 | **4.42** | ~4.3–4.4 粘平台，不再爬 |
| `Train/mean_reward` | 30.4 | 31.3 | **31.1** | 奖励横盘 |
| `track_hinge_angvel` Ep | −0.328 | −0.334 | −0.333 | 三项负约束几乎钉死 |
| `feet_acc` Ep | −0.285 | −0.285 | −0.287 | 同上 |
| `track_hinge_anchor_pos` Ep | −0.237 | −0.236 | −0.229 | 同上 |
| `track_path_progress` Ep | 2.14 | 2.17 | 2.15 | 正项无进一步抬升 |
| `Loss/kl` | 0.017 | 0.021 | 0.022 | 仍健康，非 KL 爆炸停训 |

**断言**：`r3a_soft`（soft-only）**已进入平台期**（地形与总 reward 停滞；`angvel` / `feet_acc` / `anchor_pos` 三项负约束压制偏大）。停训保留 ckpt（`model_13500.pt` @ resume 目录）。随后改门控并启动 soft+gate 批（见下节）。

---

### Intent + R3a-soft + Δh（scratch；2026-08-05）

对照正在训的 Δa `r3a_soft`：同一份 R3a-soft reward / curriculum / Intent 编码，仅把 PPO
残差从关节 Δa(29) 切回 SONIC 潜空间 Δh(64)，经 FSQ+decode 得到关节动作。用来探
「soft reward 下 Δh 路由是否仍有潜力」。

#### 相对 `r3a_soft`（Δa）的差异

| 项 | Δa `r3a_soft` | 本 run Δh |
|---|---|---|
| task | `…-DeltaA-Intent-R3A` | `…-DeltaH-Intent-R3A` |
| `residual_mode` | `delta_a` | `delta_h` |
| action dim | 29 | 64 |
| `residual_scale` λ | 1.0 | **0.1**（Δh 惯用尺度） |
| noise std | 逐维 task 向量 + wrist floor | 标量 **init=0.05 / max=0.25** |
| experiment | `…_delta_a_intent` | `…_delta_h_intent` |
| env reward / Intent arch / R3a PPO | 相同 | 相同 |

代码：解除 Intent 仅允许 Δa 的硬限制；Intent adaptor `out_dim` 在 Δh 时等于
`latent_dim`；`residual_to_joint_actions` 走既有 FSQ/decode 路径。

#### 启动（GPU2 / tmux `pecp_r3a_soft_deltah`）

```bash
tmux new-session -d -s pecp_r3a_soft_deltah -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaH-Intent-R3A \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_h_intent \
  --run_name=pecp_delta_h_intent_r3a_soft \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaH-Intent-R3A` |
| experiment | `g1_perceptive_sonic_teacher_delta_h_intent` |
| run 目录 | `2026-08-05_15-13-45_pecp_delta_h_intent_r3a_soft` |
| run_name | `pecp_delta_h_intent_r3a_soft` |
| tmux / GPU | `pecp_r3a_soft_deltah` / CUDA 2 |
| 初始化 | scratch |
| 启动确认 | `PPO Δh dim=64, env joint dim=29`；iteration 0 已开始 |
| **状态（2026-08-06）** | **已停**@`model_10000.pt`（日志保留） |

#### 干净对照结论：Δh 劣于 Δa（同 R3a-soft；2026-08-06）

此前 Δh 仅在旧 reward / 旧 PPO 设定下试过，不能严格归因。本次是 **Intent + R3a-soft
reward/curriculum/PPO 对齐**，仅切换 `residual_mode`（及模式必要的 λ/std），到 ~10k 时：

| 指标 @≈10k | Δa soft | Δh soft | 差距 |
|---|---:|---:|---|
| `Loss/kl` | 0.0187 | 0.0172 | 均可；Δh 甚至略低 |
| `Curriculum/terrain_levels` | **4.33** | **3.47** | Δh 卡在旧 R3a 式 ~3.5 平台；从未到 4.0 |
| `Train/mean_reward` | **32.8** | 24.2 | Δa 显著更高 |
| `track_path_progress` | 2.23 | 1.93 | Δa 更好 |
| `anchor_ori` term 率 | **0.244** | 0.357 | Δh 更常姿态失败 |
| mean noise std | 0.176 | 0.248（贴 Δh max=0.25） | Δh 探索顶满但没用上 |

**断言**：在当前 Teacher 设定下，主线继续用 **Δa**；Δh 作为 residual 路由没有追上（即使
soft reward 修掉了 KL 尖峰）。代码保留 Δh 路径备查，默认不再开同配置长训。

---

### Soft+gate 架构批（scratch；2026-08-06）

> **状态（2026-08-07）**：架构消融 / 分层对照 **已全部停训**；仅保留  
> `r3a_soft`（GPU1）+ `r3a_noarms_soft`（GPU7）+ `r3a_soft_mag001`（GPU3）。  
> Reward = R3a **soft**（`smooth_signals` / NaN 防护 / wrist std floor）+ **terrain-level 软门控**。

相对 soft-only 平台基线的门控改动（AdaptLead/R3/R3A 共用）：

| 项 | soft-only（平台基线） | soft+gate（本批） |
|---|---|---|
| hinge / path σ 难度 | height-scanner `geometry` | curriculum **`gate_mode=level`** |
| `track_hinge_angvel` | `ε_hard=1.5`，无 cost 衰减 | `ε_hard=2.5`，`cost_atten_alpha=0.75` |
| `track_hinge_anchor_pos` | `ε_hard=0.40`，`s=0.15` | `ε_hard=0.55`，`s=0.18`，`α=0.60` |
| `feet_acc` | 裸 `joint_acc_l2` | `joint_acc_l2_level_soft`（`α=0.75`） |

Dual-pass（`model_13500` 推理、512 motions、level 0–11）：难地形三项压制明显下降（如 L11 angvel 加权约 −0.45→−0.06）；易地形仍接近满约束。预期松度，先训观后效。全部 **scratch**（不 resume 平台 ckpt）。H1 记在 Hierarchical。

| tmux | GPU | task | 状态 / 末 ckpt |
|---|---|---|---|
| `pecp_r3a_soft` | 1 | R3A soft+gate → **badori resume** | **已停** @~`model_54033`（08-10） |
| `pecp_r3a_noarms_soft` | 7 | R3A + 手臂锁定 | **已停** @~`model_15500`（late KL≈0.135；08-07 TB 诊断） |
| `pecp_r3a_soft_mag001` | 3 | R3A + mag coef=0.01 → **badori resume** | **已停** @~`model_39500`（08-10；P0 未过关） |
| `pecp_r3b_soft` | 0 | R3B 8×8 tokens | **已停** @`model_11500.pt`（≈iter 11582） |
| `pecp_r3c_soft` | 2 | R3C privileged foothold | **已停** @`model_8964.pt`（≈iter 8996） |
| `pecp_r3d_soft` | 3→撤 | R3D footscan+motionRef | **已停** @`model_9000.pt`（08-07 早） |
| `pecp_r3e_soft` | 4 | R3E capacity | **已停** @`model_12500.pt`（≈iter 12581） |
| `pecp_r3d2_soft` | 5 | R3D2 single-query | **已停** @`model_8715.pt`（≈iter 8921） |
| `pecp_h1_soft` | 6 | Hierarchical H1 | **已停** @`model_12000.pt`（≈iter 12119） |

共用：`--num_envs=4096 --max_iterations=50000`、`max_num_load_motions=2048`、
`terrain_generator.use_cache=false`。

#### 架构批结论（2026-08-07）

soft+gate 下 R3B/C/D/D2/E 与 H1 **相对基线 R3A 均未表现定性突破**（未见因「更大容量 / 更密 tokens / 更多特权输入 / 分层 intent」而稳定碾压 gaps·楼梯难例）。结合 §7 对 `12-01-55` 的失败读法（抬腿残差被 magnitude + 平滑类约束压制，表象是扫腿/uncTD）：

> **当前主要瓶颈在 reward 与 loss 的塑造，不在网络结构、网络参数量或输入信息量。**

因此停掉架构消融与 H1 长训，算力集中在 R3A 主线 + 目标函数单变量（`mag001`）+ NoArms 行为对照。日志与 ckpt 保留，后续若奖励塑形到位再回头验证「结构是否瓶颈」。

---
### §7 诊断：`12-01-55` soft+gate R3A（2026-08-07）

> 评测：`loco_seed42_v2` batched（`FULL_METRICS=1`），ckpt **`model_12948.pt`**。  
> 产物：`…/2026-08-06_12-01-55_pecp_delta_a_intent_r3a_soft/evals/batched_schedule_20260807_113427/merged/`。  
> 对照 train log：soft-only 曾因 hinge/`feet_acc`/`anchor_pos` 平台；soft+gate 松门控未改 Δa magnitude；架构消融无定性优势 → 先动 reward/loss。

| 桶 | success | 失败形态摘要 |
|---|---:|---|
| overall | 0.536 | hard≈全 `anchor_ori`；**stall=0** |
| **gaps** | **0.320** | 失败 59% hard / 41% soft；fail uncTD↑、swing↑ |
| **inverse_pyramid（出谷↑）** | **0.375** | 失败 41% hard / 59% soft；clearance/underclearance↑ |
| pyramid_stairs | 0.627 | 对照明显好于 inverse |
| 其余 | ~0.55–0.66 | |

表象（抬不稳/扫沿）+ TB：`Loss/residual_magnitude`≈0.036（coef **0.05** 进梯度）；`residual_vel/acc_coef=0`；reward `feet_acc`/`action_rate` 仍在。机制读法：策略**不敢做足够大的腿部 Δa**，扫腿/uncTD 是下游现象。

当时空闲 GPU≈1，先开 P0；其余作排队假设：

| 优先级 | 假设 | 证据 | 单变量改动 | 判据 |
|---|---|---|---|---|
| **P0** | magnitude 压住抬腿 | `mean(Δa²)` 贴小；gaps+inverse 抬腿不足；vel/acc coef=0 | `residual_magnitude_coef` 0.05→**0.01** | 两桶 success↑ 且 `Loss/residual_magnitude`↑ |
| P1 | level-soft 后 `feet_acc` 仍挡爆发抬腿 | Ep `feet_acc`≈−0.20 | 只再松 `feet_acc` 权重/α | magnitude 已升仍抬不起 |
| P2 | 净空方向偏弱 | inverse fail clearΔ 大 | 只加 `foot_swing_clearance` | 仅在 P0/P1 后或有空卡时 |

---

### `r3a_soft_mag001`：对齐 12-01-55，仅松 Δa magnitude（2026-08-07）

> **状态**：**已停**@~39500（08-10；见 §8）。parent scratch → mag001_badori resume。  
> run：`…_intent/2026-08-07_14-15-35_pecp_delta_a_intent_r3a_soft_mag001` → `…/17-50-50_*_mag001_badori`。  
> 落地方式：**Hydra CLI** 覆盖（不改仓库默认 `R3APPOCfg`），保证与基线对照干净。

#### 相对 `2026-08-06_12-01-55`（soft+gate R3A）的差异

| 项 | `12-01-55` | 本 run |
|---|---|---|
| task / env / Intent | R3A soft+gate | **相同** |
| `residual_magnitude_coef` | **0.05** | **0.01**（CLI） |
| 其余 PPO（lr / KL / epochs / entropy） | R3A 默认 | 相同（dump 已核对） |
| 初始化 | scratch | scratch |

`params/agent.yaml` 已确认 `residual_magnitude_coef: 0.01`。

#### 启动（GPU3 / tmux `pecp_r3a_soft_mag001`）

```bash
tmux new-session -d -s pecp_r3a_soft_mag001 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=3
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_soft_mag001 \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false \
  agent.algorithm.residual_magnitude_coef=0.01
'
```

Launch log：`logs/launch/pecp_delta_a_intent_r3a_soft_mag001_20260807_141519_gpu3.log`。  
观察：同阶段对比 `12-01-55` 的 `Loss/residual_magnitude`、terrain、后期用同一 `loco_seed42_v2` 评 gaps + inverse。

---

### §8 诊断：badori 两路后期 TB + loco 部分评测（2026-08-10）

> **状态**：两路 **已停训**（tmux `pecp_r3a_soft` / `pecp_r3a_soft_mag001`）。  
> soft late ckpt ≈ `model_54033.pt`（评测用过的 `model_53500` 中途误删）；mag late ≈ `model_39500.pt`（评测用 `model_39000` 亦删）。  
> 评测：`loco_seed42_v2` batched；ckpt 删除导致未跑完；**公平对照取共同完成的 batch_0002+0003（n=2048，episode_id 完全对齐）**。  
> soft 另有 batch_0004；mag 另有 batch_0001 — 组成不同，不当主对照。  
> 基线对照：同 overlap episode 上的 soft+gate `12-01-55` @`model_12948`（§7 全量评测子集）。

#### TB（badori 段）

| 信号 | soft_badori late | mag001_badori late | 读法 |
|---|---:|---:|---|
| terrain | ~4.40 | ~4.43 | 共用平台，未见破局 |
| mean_reward | ~35 | ~34.5 | 横盘 |
| `Loss/residual_magnitude` | ~0.048 | ~0.054 | P0 有小幅生效 |
| KL / LR | ~0.046 / **1e-5** | ~0.044 / **1e-5** | adaptive LR 贴地板，后期更新弱 |
| `feet_acc` | ~−0.19 | ~−0.20 | 仍绑定 |
| `bad_orientation` term 率 | ~25% | ~24% | 平坦；替掉旧 `anchor_ori` 桶 |

#### 公平评测（overlap n=2048）

| | soft@53500 | mag@39000 | base@12948 |
|---|---:|---:|---:|
| overall success | 0.585 | 0.586 | 0.576 |
| **gaps** | **0.347** | **0.384** | **0.401** |
| **inverse_pyramid** | **0.442** | **0.445** | **0.462** |
| pyramid_stairs | 0.647 | 0.644 | 0.620 |
| hard_fail rate | 0.117 | 0.107 | 0.106 |

配对（mag−soft）：gaps 净多成 11 ep（mag_only 33 / soft_only 22）；inverse 几乎打平。  
gaps+inverse **L5** mag 好于 soft（0.424 vs 0.361），但 **L8/L11 两边都差**，且均未稳超 base。

#### Fail 形态（gaps / inverse）

两模并存：

1. **Hard fail（多为 `bad_orientation`）**：早摔，`progress≈0.41`，`uncTD` 更高，`min_swing_clearance` 更负。gaps 上约占失败的 ~60%。  
2. **Soft fail**：能往前走（`progress≈0.60`），但 `swing_terrain_collision` / `clearance_violation` / `underclearance` 显著高于 success — **扫腿蹭边**。inverse 上约占失败的 ~65%。

相对 success，失败桶共性：`uncTD` Δ≈+0.16、`clear` Δ≈+0.10、`under` Δ≈+0.12、`swing_coll` Δ≈+30~40。  
mag 相对 soft：hard 桶上 clearance/under 略降、swing 略降，但 hard-fail 的 min clearance 更差 — 残差变大 ≠ 落地更稳。

#### 断言

> **P0（仅松 `residual_magnitude_coef` 0.05→0.01）未过关**：TB 上 residual 略升，正式对照 overall 打平，**gaps / inverse 未超过 §7 基线**。不宜继续在同配置上烧后期平台步数。  
> 瓶颈在 **reward/loss/curriculum/优化动力学**；下一刀用 **目标导向打包**（SKILL §7.0），接受 P1+P2 同链一起改，不再默认单变量慢磨。  
>
> **建议目标包（尚未改代码；scratch）**  
> 1. **P1+P2**：松 `feet_acc`（必要时 `action_rate`）+ 净空侧同时加强——优先**恢复正向 clearance**（R3A 现 `foot_swing_clearance_ok=None`，只剩罚），并可略加重 swept 罚。  
> 2. **优化器**：勿从 KL↑+LR=1e-5 平台 resume；新跑处理 `desired_kl`↑ 或 LR floor/阶段 fixed。  
> 3. **课程（同包或紧随）**：拉高难行曝光（mean≈4.4 → L8/L11 学不够）；审视 promote 门槛。  
> 4. gaps **硬摔**另属 placement 链，本包先吃扫腿。

#### 根本原因（高视角，2026-08-10）

| 层 | 问题 |
|---|---|
| Reward | path 正项主导；净空几乎只有罚；平滑项仍抑制爆发抬腿 → 短步蹭进度 |
| Loss | 单松 magnitude 不够；「敢动」≠「会抬对」 |
| KL/LR | late KL≈0.045≫0.01 且 LR 贴地板 → 后期学不动 |
| Curriculum | terrain≈4.4 平台，评测难例喂不够 |

产物路径：

- TB canvas：`.cursor/.../canvases/r3a-badori-tb-diag.canvas.tsx`  
- soft 评测：`…/evals/loco_seed42_v2_soft53500_20260810_100910/`（b2–b4）  
- mag 评测：`…/evals/loco_seed42_v2_mag39000_20260810_100910/`（b1–b3）

---

### R3a-NoArms：腿+腰 Δa，手臂锁定 `a_SONIC`（soft+gate scratch；2026-08-06）

> **状态**：**训练中**（GPU7 / tmux `pecp_r3a_noarms_soft`）。  
> run：`…_intent/2026-08-06_12-04-27_pecp_delta_a_intent_r3a_noarms_soft`。

在 soft+gate R3A 同一套 reward / Intent 网络上，取消**手臂与腕部**残差学习：PPO 只在
腿 12 + 腰 3 = **15** 维上采样 Δa，scatter 进 29 维后其余槽位 Δa≡0（始终跟 `a_SONIC`）。
腰保留，便于坡/楼梯 trunk lean；手锁死是针对 wrist σ 塌缩与无效上肢探索的结构先验。

#### 相对 `r3a_soft` 的差异

| 项 | `r3a_soft` | 本 run NoArms |
|---|---|---|
| task | `…-DeltaA-Intent-R3A` | `…-DeltaA-Intent-R3A-NoArms` |
| PPO Δa dim | 29 | **15**（`legs_waist`） |
| 锁定关节 | 无 | 左/右肩、肘、腕共 14 DoF → `a_SONIC` |
| 噪声 std | 29 维 task 向量（含 wrist floor） | 仅腿+腰 15 维（腿 init 0.16 / 腰 0.10） |
| env reward / Intent / R3a PPO | soft+gate | soft+gate |

实现：`rsl_rl/.../joint_residual.py`（`G1_29DOF_JOINT_ORDER` + scatter）；
`teacher_module.expand_delta_a`；agent `PerceptiveSonicTeacherIntentR3ANoArmsRunnerCfg`。
单测：`tests/test_perceptive_sonic_joint_residual.py`（5 passed）；启动确认
`PPO Δa dim=15, env joint dim=29`。

#### 启动（GPU7 / tmux `pecp_r3a_noarms_soft`）

```bash
tmux new-session -d -s pecp_r3a_noarms_soft -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=7
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-NoArms \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_noarms_soft \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-NoArms` |
| experiment | `g1_perceptive_sonic_teacher_delta_a_intent` |
| run 目录 | `2026-08-06_12-04-27_pecp_delta_a_intent_r3a_noarms_soft` |
| tmux / GPU | `pecp_r3a_noarms_soft` / CUDA 7 |
| 初始化 | scratch（soft+gate） |
| 启动确认 | `PPO Δa dim=15`；Learning iteration 0 已开始 |

---

### §9 R3A-Lift 目标包 scratch（2026-08-10）

相对默认 R3A 的连贯打包（**新建 task**，不污染 `…-R3A`）：P0 松 residual mag + P1 松 ankle/action 平滑 + P2 恢复正向 clearance / 加重 swept + 抬 `desired_kl` / LR 地板 + hard-band 课程。

| vs R3A | Lift |
|---|---|
| `residual_magnitude_coef` | `0.05 → 0.01` |
| `desired_kl` / `adaptive_lr_min` | `0.01 / 1e-5 → 0.025 / 3e-5` |
| `feet_acc` | `-2e-6 α=0.75 → -5e-7 α=0.85` |
| `action_rate_l2` | `-0.02 → -0.01` |
| `foot_swing_clearance_ok` | `None → +1.0` |
| `foot_swing_clearance`（swept） | `-0.75 → -1.0` |
| curriculum | `adapt_lead` → `adapt_lead_hard_boost`（fail_retry 0.65/0.35，mix 0.20，`hard_level_min=6`） |

```bash
tmux new-session -d -s pecp_r3a_lift -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_pack \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift` |
| run 目录 | `2026-08-10_10-51-39_pecp_delta_a_intent_r3a_lift_pack` |
| tmux / GPU | `pecp_r3a_lift` / CUDA 0 |
| 初始化 | **scratch** |
| dump 核对 | mag=0.01，kl=0.025，lr_min=3e-5，ok=+1.0，swept=-1.0，feet_acc=-5e-7，AR=-0.01，hard_boost |
| 启动确认 | Learning iteration ≥2；GPU0 ≈20 GiB |
| 早相注意 | hard_boost + 高 `bad_ori` 会把 `Curriculum/terrain_levels` 很快抬到 hard band（iter≈2 已≈8）——属设计，盯 climb 是否可持续而非立刻视为异常 |

对照：**`r3a_lift_basecurr`**（同 reward/PPO，课程不变）见下。

#### `r3a_lift_basecurr`（课程不变对照，GPU1）

仅把 curriculum 换回原 R3A `terrain_levels_adapt_lead`（无 hard_boost）；P0/P1/P2/KL·LR 与 Lift 相同。用于判断「Lift 学不动」是否由课程过硬造成。

```bash
tmux new-session -d -s pecp_r3a_lift_basecurr -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-BaseCurr \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_basecurr \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| task | `…-R3A-Lift-BaseCurr` |
| run 目录 | `2026-08-10_11-02-34_pecp_delta_a_intent_r3a_lift_basecurr` |
| tmux / GPU | `pecp_r3a_lift_basecurr` / CUDA 1 |
| curriculum | 原 R3A `adapt_lead`（`params` 无 `hard_*`） |
| 启动确认 | iter≥2；早相 `terrain_levels=0`；GPU1 ≈20 GiB |

#### §9.1 早夭诊断（已停训）

两路 `EXIT_CODE=130`（SIGINT），不是进程崩；指标病理。

| run | last | ep_len | terrain | bad_ori | reward |
|---|---:|---:|---:|---:|---:|
| `lift_pack` | ~197 | ~21 锁 | ~8.15 | ≈1.0 | ≈−6 |
| `lift_basecurr` | ~91 | ~18 锁 | **0** | ≈1.0 | ≈−7 |
| `r3a_soft` 早期（**无** bad_ori） | 0→50 | 20→**404** | 0→0.75 | （无此 tag） | →+26 |
| soft / mag001 **badori resume** | resume+几步 | 21→100+ | 重置 0 | **起始≈0.5%** | 回正 |

**不是正常初期；也不是 hard_boost 单锅。**

1. **主因**：08-07 默认 env 加了 `bad_orientation(0.8)`。soft/mag 是在会站的 ckpt 上 **resume** 加的；Lift 却是 **cold scratch + 同 term** → iter0 bad_ori≈30%，iter2≈98%+，ep≈20 永不爬起（`time_out≈0`）。
2. **对照不公平**：soft 早期 TB **没有** `bad_orientation`；mag001 曲线起点是 badori resume，不是同条件 scratch。
3. **排除硬课程**：BaseCurr `terrain≡0` 同样挂 → P0/P1/P2/KL 没机会学。
4. hard_boost 是次生伤害（几乎全 hard-fail 时灌 L≈8），不是根因。

再开建议：soft ckpt **resume** + Lift 目标，或 scratch 暂时关/放宽 `bad_orientation`。

#### §9.2 四组重开（2026-08-10 11:27，2×2：课程 × bad_ori）

复测「低 ep_len 是否仅为初期」：两组同首批（保留 bad_ori），两组 Hydra `env.terminations.bad_orientation=null`。

| GPU | tmux | task | run | bad_ori |
|---:|---|---|---|---|
| 0 | `pecp_r3a_lift_v2` | `…-R3A-Lift` | `…_lift_pack_v2` | 开 |
| 1 | `pecp_r3a_lift_basecurr_v2` | `…-R3A-Lift-BaseCurr` | `…_lift_basecurr_v2` | 开 |
| 2 | `pecp_r3a_lift_nobadori` | `…-R3A-Lift` + Hydra null | `…_lift_nobadori` | **关** |
| 3 | `pecp_r3a_lift_basecurr_nobadori` | `…-BaseCurr` + Hydra null | `…_basecurr_nobadori` | **关** |

启动确认（≈iter 5–8）：**四路 ep_len 均 ~20→120+ 爬升**；带 bad_ori 两路 term≈0.5%→20–28%（非秒锁 99%）；nobadori dump 已确认 `bad_orientation: null`。首批早夭判为异常冷启动（与配置无关）。**11:35 已停 nobadori 两路**；仅留 `lift_pack_v2` / `lift_basecurr_v2`。

#### §9.3 中期粗评（loco_seed42_v2，~2.5k–2.7k）

同 schedule `loco_seed42_v2`（n=5824），ckpt：`lift_pack_v2@model_2500` / `lift_basecurr_v2@model_2739`。对照成熟 `r3a_soft@12948` success≈0.536（非同龄）。

| run | overall | HF | gaps | inverse | random_grid |
|---|---:|---:|---:|---:|---:|
| `lift_pack_v2` (hard_boost) | **0.443** | 0.296 | 0.219 | 0.114 | 0.288 |
| `lift_basecurr_v2` (原课程) | **0.489** | 0.246 | 0.303 | 0.168 | 0.368 |
| `r3a_soft`@12948（参考） | 0.536 | 0.138 | — | — | — |

结论：

1. **baseCurr 全面优于 hardBoost**（尤其 gaps / inverse / random_grid）。
2. hard_boost 拉高 TB `terrain_levels` 均值≠难度归一化成功；不应用绝对 hinge 曲线证明课表更强。
3. 相对成熟 soft 仍有差距；失败以 hard-fail 为主（姿态类），抬腿/净空仍是主缺口。
4. **下一刀对齐 BaseCurr 课表**，不再押 hard_boost。

评测目录：

- pack：`…_lift_pack_v2/evals/batched_schedule_20260810_161439/merged/`
- base：`…_lift_basecurr_v2/evals/batched_schedule_20260810_161504/merged/`

#### §9.4 LegChain：整链松绑抬腿（对齐 BaseCurr）

动机：真正压住抬腿的是 **腿 residual 均摊 mag**、**全局 action_rate**、以及 hinge 里误含 hip/knee 的「upper」+ 全局 linvel/angvel——不是给 hip/knee 加 `feet_acc`。  
task：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain`  
课表：原 R3A `adapt_lead`（同 BaseCurr）；PPO：Lift（mag `1e-2` / KL / LR floor）+ **腿维 mag 0.25×**。

| 组件 | LegChain |
|---|---|
| `residual_magnitude_dim_weights` | 腿(hip/knee/ankle) **0.25**，腰+上半身 **1.0**（全局 coef 仍 1e-2） |
| `feet_acc` | `null`（关掉） |
| `action_rate` | 拆：`upper+腰 -1e-2` / `腿 -2.5e-3`（按 `JointPositionAction._joint_names` 的真实 Isaac articulation/action 顺序索引；SDK/deploy 顺序不同） |
| `feet_pos` / `vr_feet` | 权重减半（−0.075 / −0.1） |
| `upper_pos` / `upper_ori` | **真上半身+pelvis（8）** 保持 −0.75 |
| `leg_pos` / `leg_ori`（新） | hip+knee（4），−0.375，ε 放宽 |
| `linvel` / `angvel` | 真 upper 恢复严 −0.35 |
| `linvel_legs` / `angvel_legs`（新） | hip+knee+ankle（6），−0.175，ε 放宽 |

命名纠错：历史 `_UPPER_BODY_NAMES` = 全体非踝（**含 hip/knee**）；LegChain 用 `_TRUE_UPPER_BODY_NAMES` / `_LEG_CHAIN_BODY_NAMES` / `_LEG_VEL_BODY_NAMES`。

##### v1（已停，设计纠错）

- run：`2026-08-10_17-25-50_pecp_delta_a_intent_r3a_lift_legchain_v1`
- tmux/`CUDA_VISIBLE_DEVICES=2`；已手动停。仅有 mag/action_rate/feet 松绑 + **全局** angvel 减半；**未**拆 upper/linvel 里的腿 link。
- 注：首版曾错误考虑「扩 feet_acc 到 hip/knee」——会加罚而非松开；未采用。

##### v2（定稿在训）

```bash
tmux new-session -d -s pecp_r3a_lift_legchain_v2 -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_v2 \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| task | `…-R3A-Lift-LegChain` |
| run 目录 | `2026-08-10_17-48-39_pecp_delta_a_intent_r3a_lift_legchain_v2` |
| tmux / GPU | `pecp_r3a_lift_legchain_v2` / CUDA 2 |
| 初始化 | **scratch**（勿 resume v1） |
| dump | `feet_acc/action_rate_l2=null`；`upper_pos` bodies=pelvis+torso+臂；`leg_pos`=hip+knee；`*_legs` 速度项在；`residual_magnitude_dim_weights` 已写 |
| 启动确认 | Learning iteration ≥8；GPU2 ≈20 GiB；TB 有 `action_rate_upper_l2` / `action_rate_legs_l2` |

对照主链：**以 `lift_basecurr_v2` 为课表/目标同龄参照**；hardBoost pack 仅作负向课表对照。

#### §9.5 KL 诊断收紧：σ 膨胀 ≠ mean residual；落地 KLSafe

TB 联立（Lift vs mag001）：`mean_noise_std↑` 而 `residual_l2↓`，KL 长期 0.18–0.28、surrogate 穿越 0、LR 贴 `3e-5` floor → **更像靠扩大 σ 抽奖，而非把抬腿写进 μ**。

| 配置 | env / 自由度 | `desired_kl` | `adaptive_lr_min` |
|---|---|---|---|
| Lift / LegChain | LegChain 松绑 | **0.025** | **3e-5** |
| **LegChain-KLSafe** | **同 LegChain** | **0.01** | **1e-5** |

- task：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe`
- agent：`PerceptiveSonicTeacherIntentR3ALiftLegChainKLSafeRunnerCfg`

```bash
tmux new-session -d -s pecp_r3a_lift_legchain_klsafe -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=3
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

| 项 | 值 |
|---|---|
| run | `2026-08-11_10-33-10_pecp_delta_a_intent_r3a_lift_legchain_klsafe` |
| tmux / GPU | `pecp_r3a_lift_legchain_klsafe` / CUDA **3** |
| 初始化 | **scratch** |
| dump | `desired_kl=0.01`，`adaptive_lr_min=1e-5`，mag `1e-2` + 腿维 0.25×；LegChain reward 项在 |
| 启动确认 | Learning iteration ≥6；GPU3 ≈19.7 GiB；`action_rate_upper/legs_l2` 有值 |

优先验证（并行已完成）：同一 LegChain ckpt 做 **stochastic `a~N(μ,σ)` vs deterministic `a=μ`**；若 stoch ≫ det → 坐实「靠 σ」。

##### stoch vs det 快评（2026-08-11）

| 项 | 值 |
|---|---|
| ckpt | `legchain_v2` / `model_9213.pt`（加载时 std_mean≈0.223） |
| schedule | `loco_seed42_v2` batch0001 子集 **level≥5**，n=512 |
| out | `…_legchain_v2/evals/stoch_vs_det_lv5_20260811_101225/{deterministic,stochastic}/` |

| 模式 | success | progress | hard_fail |
|---|---:|---:|---:|
| **det (μ)** | **0.465** | **0.680** | 0.252 |
| stoch N(μ,σ) | 0.447 | 0.674 | 0.236 |

配对：`both=194 / det_only=44 / stoch_only=35`；progress(stoch−det) mean≈−0.007。

**结论：未出现 stoch ≫ det。** 当前 level‑5 能力主要在 mean 里；噪声不能额外「抽」出明显更高的完成度。这**不否定** TB 上 σ↑ + residual_l2↓ 的训练动力学问题，但说明「部署时靠 σ 过关」这条没被这块 schedule 证实；卡关更像 **mean residual 本身没学到足够大的抬腿修正**。下一步仍优先 **LegChain-KLSafe** 重训逼 μ 学，而非先押 StdCap。

### §9.6 Joint-order audit + RefAdv scratch（2026-08-11）

#### 审计结论

Teacher 的 env action / SONIC decoder 实际均为 **Isaac articulation order**，但旧的
`G1_29DOF_JOINT_ORDER` 被写成 Unitree SDK / MuJoCo order。完整 29D 的 actor mean 没有经过错误
permutation，所以旧策略仍能正常运动；错误落在依赖“关节名称→维度”的逐维机制：

- task-aware `init/min/max std`：部分 shoulder/wrist 获得腿级大探索，而 ankle 尤其 ankle-roll
  获得 upper-body 级小探索和低 max cap；
- LegChain `residual_magnitude_dim_weights`：hip/knee 大部正确，但 ankle 没有完整获得 0.25×
  松绑，waist / 部分 shoulder 反而被误松；
- split action-rate：部分 ankle 被归入 upper 严格组，waist / left-shoulder-pitch 被归入 leg 松组；
- reduced-action（如旧 NoArms）：scatter 的实际 active set 不再等于语义上的 legs+waist，影响比
  full-29D 更严重。

因此旧 full-29D checkpoint 的 mean 并非无效，但其探索与正则训练历史带有系统偏置；旧 reduced-action
checkpoint 不应直接按新语义 resume。该错配很可能放大“无关上肢 σ 推高总 KL→全局 LR 下调→关键
ankle mean 学不动”的早平台问题，尤其影响 Lift/LegChain；它不是 R3→R3a 差异的唯一原因，因为
两者都曾包含该旧语义。

修复：SDK 表只保留为来源表，通过官方 `G1_MUJOCO_TO_ISAACLAB_DOF` 构造真实 action order；
runner 启动时将 policy active name/index 与 `JointPositionAction._joint_names` 做硬断言；分组
action-rate 直接读取 action term 的 resolved joint names。相关 tensor tests：`46 passed`。

#### 停训清理

2026-08-11 17:31 检查实际进程后，仍在运行的旧语义 Teacher 只有 GPU3：

| 项 | 值 |
|---|---|
| tmux | `pecp_r3a_lift_legchain_klsafe` |
| run | `2026-08-11_10-33-10_pecp_delta_a_intent_r3a_lift_legchain_klsafe` |
| 停止点 | learning iter 3974；正常 `Ctrl-C` |
| 最后已有 ckpt | `model_3735.pt`（未因 SIGINT 额外保存） |
| 清理结果 | PID 323019 退出，GPU3 显存释放，tmux 会话退出 |

更早的 `lift_pack_v2` / `lift_basecurr_v2` / `lift_legchain_v2` 在本次清理前已经没有训练进程，
索引统一标记为旧关节语义历史产物。所有 Student DAgger 进程按要求保留；本次只清理 Teacher RL。

#### 首个 RefAdv scratch run（已由稀疏版替代）

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe` |
| run | `2026-08-11_17-27-39_pecp_delta_a_intent_r3a_lift_legchain_klsafe_refadv_jointfix` |
| tmux / GPU | `pecp_r3a_legchain_klsafe_refadv_g2` / CUDA 2（已停） |
| 初始化 | scratch；不 resume 旧关节语义 checkpoint |
| 规模 | 4096 env；motion cap 2048；50000 iterations |
| optimizer | KLSafe：`desired_kl=0.01`，`adaptive_lr_min=1e-5` |
| reward | 保留 `foot_swept_clearance=-1.0`；新增 reference-relative clearance / foothold advantage；课程不变 |
| 状态 | 2026-08-11 18:04 停止，TB 到 iter≈221；未删除日志 |
| 启动验收 | joint-order runtime assertion 通过；新 reward 均有非零值；GPU2 ≈19.7 GiB |

首轮验收重点：按 joint group 观察 std/residual，确认 ankle 探索上升而 upper/wrist 不再异常扩张；同时
监控 KL/LR、`clearance_*`、`foothold_*`、双脚腾空率以及旧平台迭代之后的 terrain/progress 增长。

#### RefAdv rollout 性能优化与 GPU2 scratch 重启

profiling 的稳定中位数显示：Control 为 collection≈4.49 s、learning≈1.73 s；首个 RefAdv 为
collection≈6.58 s、learning≈1.72 s。差异全部来自 env collection，不是 actor/critic 或 PPO update。
旧 foothold term 每个 50 Hz step 对 4096 env、双脚执行 reference footprint、actual footprint 和
`19×14` search patch，最坏为 `676 rays/env/step`。

优化保持 reference-only 防刷分边界：仅对“motion reference 当前处于 swing 且未来 touchdown 有效”的
env-foot pair 执行动态 raycast，不能由实际接触或策略状态关闭；搜索 patch 的中心 `9×4 @ 2 cm`
与 reference sole footprint 几何完全一致，直接复用其 hit heights，删除重复 reference-foot raycast。
新增 `foothold_reference_swing_rate` 与 `foothold_raycast_pair_fraction` 诊断；4096-env smoke 中实际
pair fraction≈0.53，reward 数值尺度保持正常，collection≈5.7–6.0 s，总 iter≈7.4–7.7 s。

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe` |
| run | `2026-08-11_18-04-57_pecp_delta_a_intent_r3a_lift_legchain_klsafe_refadv_jointfix_sparse` |
| tmux / GPU | `pecp_r3a_legchain_klsafe_refadv_sparse_g2` / CUDA 2 |
| 初始化 | scratch；不复用 17:27 首版的早期参数 |
| 规模 | 4096 env；motion cap 2048；50000 iterations |
| 首轮性能 | iter 1：7.42 s；iter 2：7.65 s（collection 5.92 s，learning 1.73 s） |
| 启动验收 | 两项 RefAdv 非零；joint-order assertion 通过；训练持续运行 |

#### 正确关节顺序的原 reward 干净对照（GPU3 重启）

为区分“joint-order 修复”与“RefAdv reward”本身的收益，新增独立 control env/task，不能直接复用
已经切到 RefAdv 的原 KLSafe task。control 继承完全相同的 LegChain/KLSafe/课程，只恢复改动前的
`foot_swing_clearance_ok=+1.0`，并关闭 `foot_clearance_advantage` 与
`foot_foothold_advantage`；负向 `foot_swing_clearance=-1.0` 保持不变。

| 项 | Control（GPU3） | Treatment（GPU2） |
|---|---|---|
| task | `…-Lift-LegChain-KLSafe-Control` | `…-Lift-LegChain-KLSafe` |
| run | `2026-08-11_17-43-57_*_klsafe_jointfix_control` | `2026-08-11_18-04-57_*_klsafe_refadv_jointfix_sparse` |
| tmux | `pecp_r3a_legchain_klsafe_jointfix_control_g3` | `pecp_r3a_legchain_klsafe_refadv_sparse_g2` |
| 初始化 | scratch，seed 42 | scratch，seed 42 |
| env / motion cap / iterations | 4096 / 2048 / 50000 | 4096 / 2048 / 50000 |
| joint semantics | 修复后的 Isaac action order | 修复后的 Isaac action order |
| PPO | KLSafe：KL 0.01、LR floor 1e-5 | 同左 |
| LegChain loss/action-rate/hinge | 同 | 同 |
| curriculum | 原 R3A curriculum | 同左 |
| clearance positive | 原 `foot_swing_clearance_ok=+1.0` | `foot_clearance_advantage=+1.5` |
| foothold positive | 仅继承 `foot_stance_support=+1.5` | 再加 `foot_foothold_advantage=+1.0` |
| absolute safety | `foot_swing_clearance=-1.0` | 同左 |

启动验收：control runtime joint-order assertion 通过；Reward Manager 共 32 项，确认旧 clearance 正项
存在、两项 RefAdv 不存在；learning iteration ≥4，GPU3 ≈19.8 GiB。静态/回归测试 `46 passed`。
后续比较以相同 iteration checkpoint + 同一固定 eval schedule 为准；该 pair 的主要实验变量就是
RefAdv clearance/foothold reward。

#### 08-11 pair 停训结论（2026-08-12）

两条 08-11 正确 joint-order 对照已停止：

| run | 停止状态 | 最新 ckpt | 结论 |
|---|---:|---:|---|
| `2026-08-11_17-43-57_*_klsafe_jointfix_control` | 已停 | `model_12699.pt` | joint-order 修复后语义正确，但原 Lift-LegChain reward 曲线没有出现 terrain/progress 决定性突破 |
| `2026-08-11_18-04-57_*_refadv_jointfix_sparse` | 已停 | `model_10209.pt` | RefAdv 稀疏版 reward 有值且性能可接受，但相对 control 没有足够显著的主线收益 |

工作判断：

- joint-order 修复仍然保留：它修正了 std、LegChain mag、action-rate 分组的语义，是必要卫生条件；
- 但从 08-11 两条曲线看，**joint order 不是主要瓶颈本身**，不能指望只靠这个突破 terrain level；
- RefAdv 的“reference-relative clearance / foothold”方向也不是坏的，但单独叠加在旧 path/reward
  结构上信号仍偏弱，未能解决策略过度依赖 path、腿 residual 激活不足的问题；
- 因此后续主线转向 08-12 的 reward 结构调整：safe-progress、hard-focus RefAdv、frontier replay、
  正向 Path/Feet 50/50 rebalance，并以 GPU5 / GPU6 两条 run 为当前主要观察对象。

### R3A TerrainAdv-v2 当前焦点（2026-08-12）

08-11 的 `jointfix_control` 与 `refadv_jointfix_sparse` 已停；这两条确认了 joint-order 语义修复和
RefAdv 方向的必要性/可用性，但没有明显突破 terrain/progress 平台。08-12 当时主线先收敛到两条
reward 结构调整主对照，并追加四条 targeted ablation：

- GPU5 `terrainadv_v2_5050`：safe-progress + hard-focus RefAdv + frontier replay + 正向 reward 50/50；
- GPU6 `terrainadv_v2_privobs_5050`：在 GPU5 配置基础上，为 Teacher adaptor 额外加入
  foot scans / motionRef / base lin vel 特权观测。
- GPU4 `terrainadv_v2_privobs_5050_combined_train_ep20`：同 GPU6 PrivObs 配置，motion lib 换为
  `combined_motion_foot_support_split_seed42_v2/train`，并将 episode length 从 10s 改为 20s；
  测试更大/更混合 motion 数据对 Teacher 的影响，同时避免长动作被 10s timeout 截断；
- GPU0 `terrainadv_v2_resume_r3_5050`：从 R3 `model_29880.pt` resume，判断新 reward 是否能在已有
  tracking/progress 能力上快速补 terrain adaptation；
- GPU1 `terrainadv_v2_badori10_5050`：`bad_orientation.limit_angle=1.0`，判断 0.8 是否过早截断
  大腿 residual 探索；
- GPU2/GPU3 `frontier10/frontier30`：`frontier_frac=0.10/0.30`，判断 frontier replay 20%
  是过激、过弱，还是接近最优。
- GPU7 `terrainadv_v2_feet60_5050`：保持 loco motion lib 干净对照，只把正向奖励从 Path/Feet
  50/50 改为约 40/60，判断进一步增强 feet 是否继续推有效 `δa`，还是损伤 path/progress。
- GPU2 `terrainadv_v2_feet60_topplane_5050`：与 GPU7 Feet60 权重/课程/数据对齐，只把 safe
  foothold candidate selector 从 median+plane/reachable 复杂评分改为最高点支撑面
  `support_ratio - weak distance` 简单评分，用于验证 gap/edge 落脚候选是否更干净。

观察重点：`residual_l2/magnitude` 是否伴随 terrain level、support、clearance/foothold advantage
同步增长；同时盯住 `bad_orientation`、KL、腿部 std，避免把“动作变大”误判为“有效地形适应”。

2026-08-13 状态收缩：

- `terrainadv_v2_5050` 已停：自身已收敛，后续作为 50/50 baseline 进入 eval/曲线对照；
- `terrainadv_v2_privobs_5050` 已停：Teacher 额外 foot scans / motionRef / base lin vel 特权观测没有与 5050 明显拉开差距；
- `terrainadv_v2_badori10_5050` 已停：放宽 `bad_orientation.limit_angle=1.0` 没有与 5050 明显拉开差距；
- `terrainadv_v2_privobs_combined_ep20` 已停：旧 combined motion lib 过大，且包含可能的舞蹈/复杂动作；当时课程与 path 设计尚未针对复杂轨迹改造，不作为当前 loco 主线继续投入；
- 当前仍在跑：
  - GPU7 `terrainadv_v2_feet60_5050`；
  - GPU2 `terrainadv_v2_feet60_topplane_5050`；
  - GPU3 `terrainadv_v2_frontier30_5050`；
  - GPU1 `foothold_actual_v3_feet60_ep20_motiondone_cachefix_g1`。

### R3A TerrainAdv-v2 第一刀：safety-gated short progress（2026-08-12）

基于 08-11 两条 jointfix run 与 `2026-08-06_12-01-55_pecp_delta_a_intent_r3a_soft`
TB 对照：jointfix 修复了 wrist/std 与 orientation termination，但 terrain/progress 未突破；
RefAdv 项有值但偏弱，`residual_l2` 未被推开。下一步主线不再继续松 PPO / LegChain，先堵住
“拖脚/扫边也能拿 short path reward”的 reward loophole。

第一刀只改 `track_path_short`：

- 新增 `mdp.track_reward_short_window_path_safe`；
- raw path-shape reward 仍为原 `track_reward_short_window_path`；
- 乘以 `min_safety_scale + (1-min_safety_scale) * g_safe`，默认最低保留 40% short-progress；
- `g_safe` 从 RefAdv 每步 diagnostics 读取：
  `clearance_act_underclearance`、`foothold_act_support`、`foothold_safe_distance`；
- 缺失 diagnostics 时 gate=1，便于 control / ablation 不崩；
- 额外 TB diagnostics：
  `Reward/path_short_raw`、`Reward/path_short_safety_gate`、
  `Reward/path_short_clearance_safety`、`Reward/path_short_support_safety`、
  `Reward/path_short_distance_safety`。

配置侧：

- `PerceptiveSonicR3ALiftLegChainRewardsCfg.track_path_short = None`；
- 新增 `track_path_short_safe`，权重仍为 `2.5`；
- 新增 `PerceptiveSonicR3ALiftLegChainCurriculumCfg`，课程阈值不变，仅把
  `path_reward_term_names` 改为 `["track_path_short_safe", "track_path_progress"]`；
- train / record / eval 的 Lift-LegChain 与 Control cfg 均对齐新 curriculum。

验证：`py_compile` 通过；
`pytest -q tests/test_perceptive_sonic_r3a_reward_math.py tests/test_perceptive_sonic_foothold_intent.py tests/test_perceptive_sonic_level_soft_gate.py`
为 `33 passed`。

### R3A TerrainAdv-v2 第二刀：RefAdv hard-focus weighting（2026-08-12）

目标：RefAdv 已经“有值”，但 TB 显示 `foot_clearance_advantage≈0.07`、
`foot_foothold_advantage≈0.03`，全局平均后太平，未能推开 `residual_l2` 和 terrain。
第二刀不继续松 PPO / LegChain，而是把 RefAdv 梯度集中到真正危险的窗口：

```text
effective_gate = swing_phase * reference_hazard * hard_focus
hard_focus = base + level_gain * terrain_level_gate + type_bonus + support_deficit_bonus
```

落地：

- `foot_reference_clearance_advantage_reward`：
  `gate = swing * valid * ref_hazard * hard_focus`；
- `foot_reference_foothold_advantage_reward`：
  `support_gate = phase_active * ref_hazard * foot_focus`；
- `hard_focus` 默认：
  `base=0.75`、`level_gain=1.0`、`type_bonus=1.0`；
- hard terrain types：
  `gaps`、`inverse_pyramid_stairs`、`random_grid`；
- foothold 额外按 `reference_support_threshold - support_ref` 加 deficit focus：
  `support_deficit_gain=1.25`；
- clamp：clearance `max=3.0`，foothold `max=3.5`。

新增 diagnostics：

- `Reward/clearance_hard_focus`
- `Reward/clearance_level_gate`
- `Reward/clearance_hard_type_gate`
- `Reward/foothold_hard_focus`
- `Reward/foothold_level_gate`
- `Reward/foothold_hard_type_gate`

预期观测：

- hard terrain / high level 的 `*_hard_focus` 应显著 > easy terrain；
- RefAdv episode reward 不应只全局小幅上升，而应在 gaps / inverse / random_grid 分桶明显抬高；
- 若成功，`residual_l2`/腿 residual 应随 terrain level 上升更明显，且 `path_short_safety_gate`
  不再长期贴近 1。

验证：`py_compile` 通过；
`pytest -q tests/test_perceptive_sonic_r3a_reward_math.py tests/test_perceptive_sonic_foothold_intent.py tests/test_perceptive_sonic_level_soft_gate.py`
为 `33 passed`。

### R3A TerrainAdv-v2 第四刀：frontier replay curriculum（2026-08-12）

第三刀 privileged obs 之前已试过，收益不明显，本轮跳过。第四刀改课程，但不改变
BaseCurr 的 promote/demote 语义：仍然先按原来的成功、path、安全接触、support 条件更新
terrain level，然后对一小部分 reset env 做 frontier replay。

核心逻辑：

```text
80% reset env：保留原 BaseCurr 更新结果
20% reset env：重采样到当前能力边界 [ceil(mean_level), ceil(mean_level)+2]
```

frontier replay 的 terrain type 采样：

- `frontier_frac = 0.20`；
- `frontier_span = 2`；
- `frontier_start = "ceil_mean"`；
- 75% 概率从 hard terrain columns 里采样：
  `gaps`、`inverse_pyramid_stairs`、`random_grid`；
- 25% 概率保留随机 terrain type，避免过窄过拟合。

实现位置：

- 新增 `mdp.terrain_levels_adapt_lead_frontier_replay`；
- 新增 terrain column → terrain type name 映射 helper；
- `PerceptiveSonicR3ALiftLegChainCurriculumCfg` 改用 frontier replay；
- 第一刀中的 `track_path_short_safe` 仍作为课程 path score 输入。

设计意图：

- 不像旧 hard boost 那样固定跳到 L8–L11；
- frontier 随当前平均 level 移动，策略卡在 L4 附近时就持续补充 L4–L6 的
  gaps/inverse/random_grid 难例；
- 一旦能力推进，frontier 自动上移，持续把训练样本压在能力边界附近。

验证：`py_compile` 通过；
`pytest -q tests/test_perceptive_sonic_r3a_reward_math.py tests/test_perceptive_sonic_foothold_intent.py tests/test_perceptive_sonic_level_soft_gate.py`
为 `33 passed`；代码级 `git diff --check` 通过。

### R3A TerrainAdv-v2 第五刀：positive reward 50/50 rebalance（2026-08-12）

基于第四刀后的 reward 占比复核：名义权重为 Path `7.0` vs feet `4.0`，
但 RefAdv 是 hazard-gated 稀疏信号，实际训练中 Path 仍容易占到 60–70%。
为了让 swing clearance / support 在 hard frontier 上更明显地参与决策，本轮只改
`PerceptiveSonicR3ALiftLegChainRewardsCfg`，不影响基础 R3A / control。

正向项权重改为：

| group | term | old | new |
|---|---:|---:|---:|
| Path | `track_path_short_safe` | 2.5 | 2.0 |
| Path | `track_path_progress` | 4.5 | 3.5 |
| Support | `foot_stance_support` | 1.5 | 2.0 |
| Swing RefAdv | `foot_clearance_advantage` | 1.5 | 2.0 |
| Foothold RefAdv | `foot_foothold_advantage` | 1.0 | 1.5 |

合并后名义分布：

```text
Path = 2.0 + 3.5 = 5.5
Feet = support 2.0 + clearance 2.0 + foothold 1.5 = 5.5
```

注意：`foot_stance_support` 在课程中按 term weight 归一化后作为 promotion score，
所以这次增加 weight 主要改变 PPO 的优化压力，不直接改 promotion 阈值。
实际 TB 上仍应重点看 hard terrain / high level 分桶：如果 RefAdv 仍显著低于
Path 的 10% 左右，再考虑继续提高 hard-focus 或降低 hazard 门槛。

#### TerrainAdv-v2 50/50 scratch 启动（GPU5）

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe` |
| run | `2026-08-12_10-43-29_pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_5050` |
| tmux / GPU | `pecp_r3a_terrainadv_v2_5050_g5` / CUDA 5 |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；50000 iterations |
| launch log | `logs/launch/pecp_r3a_terrainadv_v2_5050_g5_20260812.log` |

启动命令：

```bash
tmux new-session -d -s pecp_r3a_terrainadv_v2_5050_g5 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/oppo_grail/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_5050 \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

启动验收：

- motion lib：加载 43447 条，实际采样/加载 2048 motions；
- GPU5：启动后显存约 19.7 GiB，util≈74%；
- iter 2/50000 正常打印，iteration time≈7.2–7.7s；
- `foot_clearance_advantage` 与 `foot_foothold_advantage` 均非零；
- `track_path_short_safe` 与 `track_path_progress` 均正常记录。

#### TerrainAdv-v2 PrivObs 50/50 scratch 启动（GPU6）

目标：在不改变 R3A TerrainAdv-v2 reward / curriculum / PPO 主体的前提下，给 Teacher
adaptor 增加更直接的可蒸馏候选信息，验证“信息不足”是否仍是 terrain level 瓶颈之一。
冻结 SONIC 的 `policy/proprio_seq` 保持原 930D，不注入 `base_lin_vel`，避免破坏预训练
SONIC 的 proprio 语义。

新增 task：

```text
Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-PrivObs
```

新增 Teacher actor/adaptor 输入映射：

| adaptor key | observation group | shape | 说明 |
|---|---:|---:|---|
| `actor_obs` | `policy` | `(930,)` | 原 SONIC proprio history；保持不变 |
| `height_map` | `teacher_perception` | `(1,256)` | 原 torso height map |
| `proprio_seq` | `proprio_seq` | `(930,)` | 原 proprio 序列 |
| `motion_ref` | `motion_ref` | `(10,64)` | 直接给 adaptor；后续 Student 也可保留 |
| `foot_scans` | `foot_scans` | `(72,)` | 左右脚底 scanner |
| `control_intent` | `teacher_privileged` | `(3,)` | Teacher-only 真实 `base_lin_vel` |

实现注意：

- `teacher_privileged/base_lin_vel` 只作为 adaptor 的 `control_intent` 通道输入；
- `policy` 与 `proprio_seq` 不加入线速度，避免 frozen SONIC 输入分布漂移；
- 修复 rollout 组装逻辑，使 `assemble_perceptive_obs_dict` 按
  `perceptive_obs_groups` 映射读取 obs group；否则会错误查找原名 `control_intent`。

启动记录：

| 项 | 值 |
|---|---|
| run | `2026-08-12_15-32-28_pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_privobs_5050` |
| tmux / GPU | `pecp_r3a_terrainadv_v2_privobs_5050_g6` / CUDA 6 |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；50000 iterations |
| launch log | `logs/launch/pecp_r3a_terrainadv_v2_privobs_5050_g6_20260812.log` |

启动验收：

- 首次启动暴露 `control_intent` group 映射 bug，已修复后重启；
- motion lib：加载 43447 条，实际采样/加载 2048 motions；
- observation groups 确认新增 `motion_ref=(10,64)`、`foot_scans=(72,)`、
  `teacher_privileged/base_lin_vel=(3,)`；
- `Learning iteration 0/50000`、`1/50000`、`2/50000` 已正常打印；
- iter 1–2 速度约 13.8k steps/s，GPU6 显存约 7.9 GiB（启动早期读数）。

#### TerrainAdv-v2 targeted ablations 启动（GPU0–3）

目的：GPU5 `terrainadv_v2_5050` 已显示 `residual_l2/magnitude` 明显更快抬升，但早期
`bad_orientation` 偏高、path progress 尚未同步领先。追加四条 targeted ablation，用最小变量拆解
“新 reward 结构到底哪里在起作用 / 哪里在副作用”。

| ablation | GPU / tmux | run | 单变量 | 启动验收 |
|---|---|---|---|---|
| R3 resume | GPU0 / `pecp_r3a_terrainadv_v2_resume_r3_5050_g0` | `2026-08-12_16-31-49_*_terrainadv_v2_resume_r3_5050` | `--resume --load_run=2026-07-30_18-06-07_pecp_delta_a_intent --checkpoint=model_29880.pt` | **已停**@`model_39591`：后期 KL 激增；已启动 loco eval |
| bad-ori relaxed | GPU1 / `pecp_r3a_terrainadv_v2_badori10_5050_g1` | `2026-08-12_16-27-11_*_terrainadv_v2_badori10_5050` | `env.terminations.bad_orientation.params.limit_angle=1.0` | **已停**：未与 5050 明显拉开差距；`env.yaml` 确认 limit_angle=1.0 |
| frontier 10% | GPU2 / `pecp_r3a_terrainadv_v2_frontier10_5050_g2` | `2026-08-12_16-27-13_*_terrainadv_v2_frontier10_5050` | `env.curriculum.terrain_levels.params.frontier_frac=0.10` | **已停**@~7.9k：ep_len/path 好看但 terrain 明显保守，探索价值低 |
| frontier 30% | GPU3 / `pecp_r3a_terrainadv_v2_frontier30_5050_g3` | `2026-08-12_16-27-10_*_terrainadv_v2_frontier30_5050` | `env.curriculum.terrain_levels.params.frontier_frac=0.30` | iter ≥5；`env.yaml` 确认 frontier_frac=0.3 |

注意：GPU0 曾有一次 `2026-08-12_16-27-12_*_terrainadv_v2_resume_r3_5050` 误启动，原因是
使用 Hydra `agent.resume=true` 没有命中脚本级 `--resume`，实际 `params/agent.yaml` 中
`resume: false`；该 tmux 已停止，不作为有效 resume 对照。有效 resume run 是
`2026-08-12_16-31-49_*_terrainadv_v2_resume_r3_5050`。

后续早期判断窗口：

- R3 resume：terrain/progress 是否更快上升，且 KL/std 不因继承旧 std 而异常；
- bad-ori relaxed：`bad_orientation` term 是否下降、episode length/progress 是否提高；
- frontier10/30：frontier10 已确认过于保守并停止；frontier30 继续保留，用于观察高 frontier
  压力是否只是抬 terrain label，还是能在后续恢复 path/support 与 termination。

#### TerrainAdv-v2 frontier10 停训（2026-08-13）

`terrainadv_v2_frontier10_5050` 在 ~7.9k 停止。matched-window 读数显示它的
episode length、path progress、bad orientation 都较好，但 terrain level 明显低于 20%/30%
frontier 与 Feet60，整体更像旧 R3a-soft 一类安全保守平台，无法给当前“提升 terrain ceiling”
主线提供足够增量信息。

结论：`frontier_frac=0.10` 作为课程压力过弱，不再保留继续占 GPU；当前默认仍看 20% frontier
主线，30% frontier 作为激进压力上界对照。

#### TerrainAdv-v2 PrivObs + combined motion lib ep20 启动（GPU4）

与 GPU6 `terrainadv_v2_privobs_5050` 对齐，改变训练 motion lib，并将 episode length 从 10s
改为 20s。原因：combined motion lib 内包含大量超过 10s 的动作，10s horizon 会把正常长动作
截断成 timeout，污染 `time_out` 统计和训练信号。

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_split_seed42_v2/train
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-PrivObs` |
| run | `2026-08-12_20-41-48_pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_privobs_5050_combined_train_ep20` |
| tmux / GPU | `pecp_r3a_terrainadv_v2_privobs_combined_ep20_g4` / CUDA 4 |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；episode length 20s；50000 iterations |
| launch log | `logs/launch/pecp_r3a_terrainadv_v2_privobs_combined_ep20_g4_20260812.log` |

启动验收：

- 19:10 的 10s 版已紧急停止，不作为有效 combined 对照；
- motion lib root 确认：
  `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_split_seed42_v2/train`；
- motion lib 总量：加载 104870 motions；
- 实际采样/加载 2048 motions，总长度约 16611.7s / 832635 frames；
- `env.yaml` 确认 `episode_length_s: 20.0`；
- motion keys 显示包含 `bones__*`、`grail__*`、`motiondecode__*` 等混合来源；
- 已进入 `Learning iteration 0/50000` 至 `5/50000`。

#### TerrainAdv-v2 Path/Feet 40/60 clean ablation 启动（GPU7）

与 GPU5 `terrainadv_v2_5050` 完全对齐，motion lib 保持
`.cache/perceptive_sonic_motion_lib_loco`，只改正向奖励权重分配：

| group | term | 50/50 baseline | feet60 |
|---|---:|---:|---:|
| Path | `track_path_progress` | 3.5 | 2.8 |
| Path | `track_path_short_safe` | 2.0 | 1.6 |
| Feet | `foot_stance_support` | 2.0 | 2.4 |
| Feet | `foot_clearance_advantage` | 2.0 | 2.4 |
| Feet | `foot_foothold_advantage` | 1.5 | 1.8 |

合计：

```text
Path = 2.8 + 1.6 = 4.4
Feet = 2.4 + 2.4 + 1.8 = 6.6
Total = 11.0
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe` |
| run | `2026-08-12_19-17-36_pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_feet60_5050` |
| tmux / GPU | `pecp_r3a_terrainadv_v2_feet60_5050_g7` / CUDA 7 |
| motion lib | `.cache/perceptive_sonic_motion_lib_loco` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；50000 iterations |
| launch log | `logs/launch/pecp_r3a_terrainadv_v2_feet60_5050_g7_20260812.log` |

启动验收：

- motion lib root 确认：
  `/opt/ci/ws0001/ws_build_0001/oppo_grail/.cache/perceptive_sonic_motion_lib_loco`；
- 实际采样/加载 2048 motions，总长度约 13311.7s / 667636 frames；
- `env.yaml` 确认五个权重覆盖成功：`2.8 / 1.6 / 2.4 / 2.4 / 1.8`；
- 已进入 `Learning iteration 0/50000` 至 `5/50000`。

#### TerrainAdv-v2 Feet60 + top-plane selector 对照启动（GPU2，2026-08-13）

目的：在当前最有希望的 `terrainadv_v2_feet60_5050` 基础上，只替换 safe foothold candidate
selection，验证“候选落脚安全区域”是否被旧 median/plane/reachable 评分误导。旧 GPU7 Feet60
进程仍使用启动时加载的旧 selector，新 GPU2 run 使用本次修改后的代码，因此形成干净代码对照。

selector 改动：

- `select_safe_foothold_from_patch` 删除 median support plane、plane fit、slope quality、
  reachable height / expected height gate；
- 每个候选 9×4 foot window 使用最高 ray hit 作为 first-contact support plane；
- 低于最高点 `support_height_tolerance=2.5cm` 以上的 ray 计为 unsupported；
- candidate score 简化为：

```text
score = support_ratio - distance_weight * normalized_center_distance
```

影响范围：

- 直接影响 `foot_reference_foothold_advantage_reward` 的 safe candidate、
  `foothold_safe_distance` 与 distance advantage；
- `foot_stance_support`、`foot_unsupported_touchdown`、`support_ref/support_act`
  本体使用的 `footprint_support_fraction` 原本已经是最高点 first-contact plane 语义，不需要改；
- `foot_clearance_advantage` / `foot_swept_clearance` 不涉及 support candidate selection。

验证：

```text
python -m py_compile foothold_intent_math.py perceptive_rewards.py r3a_reward_math.py
pytest -q tests/test_perceptive_sonic_foothold_intent.py tests/test_perceptive_sonic_r3a_reward_math.py
→ 28 passed
```

启动记录：

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe` |
| run | `2026-08-13_11-37-00_pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_feet60_topplane_5050` |
| tmux / GPU | `pecp_r3a_terrainadv_v2_feet60_topplane_g2` / CUDA 2 |
| motion lib | `.cache/perceptive_sonic_motion_lib_loco` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；50000 iterations |
| launch log | `logs/launch/pecp_r3a_terrainadv_v2_feet60_topplane_g2_20260813.log` |
| 对照 | GPU7 `terrainadv_v2_feet60_5050` |

启动命令与 GPU7 Feet60 对齐：

```bash
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_terrainadv_v2_feet60_topplane_5050 \
  --logger=tensorboard \
  env.rewards.track_path_progress.weight=2.8 \
  env.rewards.track_path_short_safe.weight=1.6 \
  env.rewards.foot_stance_support.weight=2.4 \
  env.rewards.foot_clearance_advantage.weight=2.4 \
  env.rewards.foot_foothold_advantage.weight=1.8 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

#### TerrainAdv-v2 run 收敛/停训收缩（2026-08-13）

08-12 启动的一批 TerrainAdv-v2 对照已进入第二轮收缩：

- `pecp_r3a_terrainadv_v2_5050_g5` 已停：50/50 baseline 自身已收敛，后续以 eval 和 TB 对照为主；
- `pecp_r3a_terrainadv_v2_privobs_5050_g6` 已停：PrivObs 没有与 5050 明显拉开差距，说明在当前 reward/课程下，单纯给 Teacher 加 foot scans / motionRef / base lin vel 不是主要突破口；
- `pecp_r3a_terrainadv_v2_badori10_5050_g1` 已停：放宽 bad orientation 到 1.0 rad 没有与 5050 明显拉开差距；
- `pecp_r3a_terrainadv_v2_privobs_combined_ep20_g4` 已停：旧 combined motion lib 体量过大，且包含可能的舞蹈/非当前聚焦动作；在 complex-path curriculum 与 contact-event foothold v3 之前，不继续把它作为主线训练对象。

当前仍保留的训练：

| tmux | GPU | 目的 |
|---|---:|---|
| `pecp_r3a_terrainadv_v2_feet60_5050_g7` | 7 | loco clean 对照；Path/Feet≈40/60，观察增强 feet reward 是否继续推 terrain ceiling |
| `pecp_r3a_terrainadv_v2_feet60_topplane_g2` | 2 | 与 GPU7 对齐，只替换 top-plane safe foothold selector |
| `pecp_r3a_terrainadv_v2_frontier30_5050_g3` | 3 | 观察更强 frontier replay 压力是否能继续推高能力边界 |
| `pecp_r3a_foothold_actual_v3_motiondone_cursorfix_g1` | 1 | 正式 v3 重启；motion-family sampling fixed；contact-event cache reset；motion-complete timeout；motion cursor boundary clamp；combined no-slow/no-net v3；episode 20s |

### R3A FootholdActual-v3：contact-event foothold + complex-path robust curriculum（2026-08-13）

目标：为下一阶段引入大量复杂动作轨迹做准备。两类旧假设必须提前拆掉：

1. path / curriculum 不再假设参考轨迹是单调前进 locomotion；
2. foothold reward 不再绑定 walking periodic phase，而是 per-foot contact-event state machine。

代码语义：

- `project_robot_onto_ref_path()` 新增 arclength band-limited projection：
  `center_s=s_target, band_s=0.75`；
- `track_reward_path_progress`、课程 promotion/demotion、eval metrics、Student rollout filter
  均使用同一套 band-limited projection；
- curriculum 终局判断从旧的
  `||robot_xy - ref_start|| / ||ref_now - ref_start||`
  改为沿 reference polyline 的 `s_proj / s_target`；
- reference 是否移动由 total reference arclength 判断，不再由 start/end displacement 判断；
- FootholdActual v3 使用 per-foot `contact→flight→contact` 状态机：
  - `contact → flight`：根据 reference 下一次该脚 contact intent + terrain patch latch safe target；
  - flight 中：reward actual foot XY 朝 target 的 signed progress；
  - `flight → contact`：真实 touchdown 距离 + support 做 reference-relative 验收；
  - 双脚同时离地时两只脚会同时各自 latch target，不依赖 walking phase。

v3 默认正向权重已对齐 Feet60：

| group | term | weight |
|---|---:|---:|
| Path | `track_path_progress` | 2.8 |
| Path | `track_path_short_safe` | 1.6 |
| Feet | `foot_stance_support` | 2.4 |
| Feet | `foot_clearance_advantage` | 2.4 |
| Feet | `foot_foothold_xy_progress` | 0.9 |
| Feet | `foot_touchdown_foothold_advantage` | 0.9 |

等价总量：

```text
Path = 4.4
Feet = 2.4 + 2.4 + 0.9 + 0.9 = 6.6
Total = 11.0
```

验证：

```text
python -m py_compile perceptive_rewards.py perceptive_sonic_env_cfg.py \
  trajectory_track_rewards.py curriculums.py tracking_z.py
pytest -q tests/test_perceptive_sonic_foothold_intent.py \
  tests/test_perceptive_sonic_r3a_reward_math.py
→ 28 passed
```

启动记录（GPU0，2026-08-13；已停，由 GPU1 fixed 版替代）：

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_15-48-15_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_combined_v3` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_combined_v3` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_feet60_ep20_g0` / CUDA 0 |
| motion lib | `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；episode length 20s；50000 iterations |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_feet60_ep20_g0_20260813.log` |

启动命令：

```bash
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train

python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_combined_v3 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

启动验收：

- motion lib root 正确；
- motion lib 总量：`Loaded 49855 motions`；
- `env.yaml` 确认 `episode_length_s: 20.0`、`max_num_load_motions: 2048`；
- `env.yaml` 确认 v3/Feet60 权重：`track_path_progress=2.8`、`track_path_short_safe=1.6`、
  `foot_stance_support=2.4`、`foot_clearance_advantage=2.4`、
  `foot_foothold_xy_progress=0.9`、`foot_touchdown_foothold_advantage=0.9`；
- 已进入 `Learning iteration 5/50000`；
- GPU0 显存约 21.3GB，util 约 36%。

#### FootholdActual-v3 family-sampling fixed 重启（GPU1，2026-08-13）

背景：旧 GPU0 v3 已停止。motion lib / family sampling 处理方式完善后，重新使用
`combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` 启动。注意
`PERCEPTIVE_SONIC_MOTION_LIBS` 必须在 Python 启动前导出，因为 env cfg 在 import 阶段解析 motion lib root。

启动前发现并修复一个初始化 bug：

- `TrackingCommand.__init__()` 会先加载一次 GPU motion subset，并采样 per-env
  `motion_ids / motion_start_time_steps / motion_num_steps`；
- FootholdActual-v3 的 family sampler 随后立即替换成 family-balanced subset；
- 旧代码没有同步刷新 per-env motion state，导致 `future_time_steps` 可能用旧 batch 的
  `motion_num_steps` clamp，再去新 batch 取 quaternion；
- 在 4096 env 下会稳定触发 `motion_anchor_ori_b_mf -> matrix_from_quat` 的 CUDA
  device-side assert；
- 修复：family-balanced reload 后立即重采样当前 env 的 `motion_ids`、start time、
  `motion_num_steps`，并重建 `future_motion_ids / smpl_future_motion_ids`。

验证：

```text
python -m py_compile source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/tracking_z.py

4096 env / 1 iter smoke:
  Motion family sampling active: .../train/motion_family_manifest.json catalog=41077
  within_family=0.300*uniform + 0.700*failure^(1/2)
  [MotionFamilyBatch] batch=1 [normal_walk_jog_run=633, turning_curved=266, sideways_backward=205,
    speed_stride_variation=164, low_crouched=103, asymmetric_injured=103,
    obstacle_stair=164, simple_jump_hop_leap=103, grail_terrain=307]
  Learning iteration 0/1 passed
```

正式启动记录：

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_17-22-25_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_family_g1` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_family_g1` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_feet60_ep20_g1` / CUDA 1 |
| motion lib | `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；episode length 20s；50000 iterations |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_feet60_ep20_g1_20260813_fixed.log` |

启动验收：

- motion lib root 正确，`Loaded 41077 motions`；
- family manifest 生效：
  `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train/motion_family_manifest.json`；
- family quota 生效：
  `[normal_walk_jog_run=633, turning_curved=266, sideways_backward=205, speed_stride_variation=164, low_crouched=103, asymmetric_injured=103, obstacle_stair=164, simple_jump_hop_leap=103, grail_terrain=307]`；
- 已进入 `Learning iteration 8/50000`；
- GPU1 显存约 20.9GB，util 约 93%。

#### FootholdActual-v3 motion-complete 语义审计与修复（2026-08-13）

问题：`episode_length_s=20.0` 后，若 motion 剩余长度短于 20s，需要确认 motion 到尾后的语义。

代码审计结论：

- 旧 FootholdActual-v3 / GRAIL command 语义不是 freeze-last-frame，也不是 loop；
- `future_time_steps` 的确会 clamp 到最后一帧，但 GRAIL `TrackingCommand._update_command()`
  在检测到
  `time_steps + motion_start_time_steps >= motion_total_steps`
  时会立即 `_resample_command(env_ids)`；
- 当前 PECP termination cfg 没有启用 motion completion termination，只启用了 env-level
  `time_out`、`anchor_ori`、`bad_orientation`；
- 因此 20s episode 实际会变成：**motion A 完成 → command 自动换 motion B/start phase → 同一个 RL episode 继续**。

这个语义不会造成“最后一帧冻结训练若干秒”，但会造成另一个污染：一个 PPO episode 内串联多个 motion reference，
contact-event foothold target / path-progress baseline / success 统计会跨 motion boundary 被切换。

修复：

- `TerrainAdaptiveTrackingCommandCfg` 新增：
  - `terminate_on_motion_complete: bool = False`；
  - `sample_start_with_episode_horizon: bool = False`；
- FootholdActual-v3 train/record/eval cfg 打开这两个开关；
- command `_update_command()` 在 FootholdActual-v3 中不再到尾自动换 motion，而是置
  `motion_completed` flag；
- termination 新增 `motion_time_out = DoneTerm(func=mdp.motion_completed, time_out=True)`；
  motion 完成作为正常 timeout，不进入 `is_terminated` hard-fail；
- start phase 采样改为 horizon-aware：motion 足够长时尽量保证剩余长度覆盖一个 20s episode；
  motion 本身短于 20s 时从起点开始，并在 motion 完成时正常 timeout。

验证：

```text
64 env / 1 iter smoke:
  Termination Manager contains 4 active terms:
    time_out=True
    motion_time_out=True
    anchor_ori=False
    bad_orientation=False
  Episode_Termination/motion_time_out: 0.0039
  Learning iteration 0/1 passed
```

状态：GPU1 `family_g1` 语义修复前 run 已停止；当前没有 FootholdActual-v3 正式训练在跑。
下一次应使用包含 motion-complete timeout + cache reset 的 fixed 版重新启动。

#### FootholdActual-v3 motiondone/cachefix 正式启动（GPU1，2026-08-13）

正式 v3 当前采用三项修复后的代码：

1. family-balanced motion reload 后同步刷新 per-env motion state；
2. 普通 motion reset / family batch reload 均清空 contact-event foothold target cache；
3. 20s episode 下 motion 完成后触发 `motion_time_out`，不再在同一个 RL episode 内自动换 motion。

启动记录：

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_17-52-53_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_motiondone_cachefix_g1` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_motiondone_cachefix_g1` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_motiondone_cachefix_g1` / CUDA 1 |
| motion lib | `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；episode length 20s；50000 iterations |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_motiondone_cachefix_g1_20260813.log` |

启动验收：

- motion lib root 正确，`Loaded 41077 motions`；
- family manifest 生效：
  `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train/motion_family_manifest.json`；
- family quota 生效：
  `[normal_walk_jog_run=633, turning_curved=266, sideways_backward=205, speed_stride_variation=164, low_crouched=103, asymmetric_injured=103, obstacle_stair=164, simple_jump_hop_leap=103, grail_terrain=307]`；
- Termination Manager 确认 `motion_time_out=True`；
- 已进入 `Learning iteration 14/50000`；
- `Episode_Termination/motion_time_out` 正常记录并随短 motion 完成上升；
- GPU1 显存约 20.9GB。

#### FootholdActual-v3 motion cursor boundary 修复与重启（GPU1，2026-08-13）

问题：

- `2026-08-13_17-52-53_..._motiondone_cachefix_g1` 在 `Learning iteration 23/50000`
  后触发 CUDA device-side assert；
- log 中最早的有效报错是
  `/pytorch/aten/src/ATen/native/cuda/IndexKernel.cu:93 index out of bounds`；
- Python traceback 最后落在 IsaacLab `event_manager.apply()`，但这是 CUDA async 的延迟上报，
  不是根因位置；
- 当时 `Episode_Termination/motion_time_out` 已升到约 `0.64`，说明大量 env 正在 motion
  completion 边界附近 reset。

根因判断：

- FootholdActual-v3 改成 “motion 完成后由 termination reset”，不再在 command 内立刻 auto-resample；
- 但 `_update_command()` 原先仍会先 `time_steps += 1`，导致部分 completed env 在 reset pipeline
  消费 `motion_completed=True` 前，短暂持有 `motion_start_time_steps + time_steps >= motion_total`；
- 这一帧内 reward / obs / adaptive sampling 仍可能访问当前 motion frame，于是出现越界。

修复：

- `TerrainAdaptiveTrackingCommand._update_command()` 在 `terminate_on_motion_complete=True` 时：
  - adaptive sampling 的 `cur_time_steps` clamp 到 `total_steps - 1`；
  - 先用 `next_abs_time_steps` 计算 `motion_completed`；
  - `time_steps += 1` 后再 clamp 到合法的最后一帧 relative cursor；
  - 保持 `motion_completed=True` 语义不变，由 termination 正常 reset env。

重启记录：

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_18-36-36_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_motiondone_cursorfix_g1` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_motiondone_cursorfix_g1` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_motiondone_cursorfix_g1` / CUDA 1 |
| motion lib | `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；episode length 20s；50000 iterations |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_motiondone_cursorfix_g1_20260813.log` |

启动验收：

- motion lib root 正确，`Loaded 41077 motions`；
- family manifest 生效：
  `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train/motion_family_manifest.json`；
- family quota 生效：
  `[normal_walk_jog_run=633, turning_curved=266, sideways_backward=205, speed_stride_variation=164, low_crouched=103, asymmetric_injured=103, obstacle_stair=164, simple_jump_hop_leap=103, grail_terrain=307]`；
- Termination Manager 确认 `motion_time_out=True`；
- reward 权重确认是 v3/Feet60：`track_path_progress=2.8`、`track_path_short_safe=1.6`、
  `foot_stance_support=2.4`、`foot_clearance_advantage=2.4`、
  `foot_foothold_xy_progress=0.9`、`foot_touchdown_foothold_advantage=0.9`；
- 已越过旧崩点：新 run 至少进入 `Learning iteration 32/50000`，未再出现
  `IndexKernel` / CUDA device-side assert；
- `Episode_Termination/motion_time_out` 在早期已升至约 `0.57`，说明高频 motion completion
  场景下 cursor clamp 正在覆盖原问题路径。

#### FootholdActual-v3 adaptive failure sampling 修复（2026-08-13）

状态：

- GPU1 `motiondone_cursorfix_g1` 已停止；cursor 越界问题已确认修复，但该 run 不能作为最终 v3
  正式实验继续，因为 motion-family 的 failure resampling 仍有统计链路漏洞。

问题：

- IsaacLab step 顺序是 `termination compute → reset/resample command → command compute`；
- 旧逻辑在 `TerrainAdaptiveTrackingCommand._update_command()` 末尾调用
  `motion_lib.update_adaptive_sampling(self._env.reset_terminated, self.motion_ids, cur_time_steps)`；
- 对已经 reset 的 env，`reset_terminated` 仍表示旧 episode 的 hard termination，但
  `self.motion_ids` / start time 可能已经被 command reset 成新 motion，因此 failure 可能被记到错误 motion；
- RSL Teacher/Student runner 在 GPU motion subset / family batch reload 前没有显式调用
  `sync_and_compute_adaptive_sampling()`，family sampler 读取的 `adp_samp_failure_rate` 可能长期停留在
  初始化先验，从而 within-family failure sampling 退化成近似 uniform。

修复：

- `_update_command()` 只记录每步 exposure，传入全 false failure mask；terminal failure 不在这里晚归因；
- `_resample_command()` 在 `super()._resample_command(env_ids)` 之前调用
  `_record_adaptive_failures_before_resample(env_ids)`，用旧 motion id / start / cursor 给 hard failure
  记账；
- hard failure 直接使用 `reset_terminated`；Isaac 的 timeout 位于独立 truncated buffer，因此
  time_out / motion_time_out 不进入 failure，而同一步 hard termination + timeout 时 hard failure 仍优先计入；
- 手写 failure-only 计数路径保持 SONIC motion lib 原语义：failure counts 按 bin 直接累加，episode
  exposure 仍由 `update_adaptive_sampling()` 每步按 `1/bin_length` 累加；
- batch-local motion id、motion-local frame、dataset motion id、global frame id 均在索引前显式
  校验；非法状态直接抛出带 motion/frame/length 的 `RuntimeError`，不再用 clamp 掩盖归因错位；
- family reload 后的全环境 reset 通过 one-shot suppression 标为行政 reset，不消费上一仿真步遗留的
  `reset_terminated`；
- active batch 的实际 episode sampling 与 batch selection 使用同一目标：family 总概率保持配置比例，
  family 内 `30% uniform + 70% sqrt(failure)`，motion 内 time-bin 也使用相同混合；
- Teacher/Student checkpoint 保存并恢复 `adp_samp_num_episodes` / `adp_samp_num_failures`，恢复后重新
  安装 active sampling probability；多卡换批前对充分统计量 all-reduce，再计算 failure rate。

验证：

- `python -m py_compile` 通过：
  - `source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/tracking_z.py`
  - `rsl_rl/rsl_rl/runners/perceptive_sonic_teacher/on_policy_runner.py`
  - `rsl_rl/rsl_rl/runners/perceptive_sonic_student/distill_runner.py`

#### FootholdActual-v3 failurefix 正式重启（GPU1，2026-08-13）

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_19-06-03_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_failurefix_g1` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_failurefix_g1` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_failurefix_g1` / CUDA 1 |
| motion lib | `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` |
| 初始化 | scratch；不 resume 旧 checkpoint |
| 规模 | 4096 env；motion cap 2048；episode length 20s；50000 iterations |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_failurefix_g1_20260813.log` |

启动验收：

- motion lib root 正确，`Loaded 41077 motions`；
- family manifest 生效：
  `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train/motion_family_manifest.json`；
- family quota 生效：
  `[normal_walk_jog_run=633, turning_curved=266, sideways_backward=205, speed_stride_variation=164, low_crouched=103, asymmetric_injured=103, obstacle_stair=164, simple_jump_hop_leap=103, grail_terrain=307]`；
- Termination Manager 确认 `motion_time_out=True`；
- reward 权重确认是 v3/Feet60：`track_path_progress=2.8`、`track_path_short_safe=1.6`、
  `foot_stance_support=2.4`、`foot_clearance_advantage=2.4`、
  `foot_foothold_xy_progress=0.9`、`foot_touchdown_foothold_advantage=0.9`；
- 已进入 `Learning iteration 5/50000`；早期 `Episode_Termination/motion_time_out` 从
  `0.0009 → 0.1176` 正常上升。

状态更新：该 run 随后二次停止，不再作为正式 v3 结论；停止原因是继续审核发现默认 command 的
failure 双写、行政 reset 陈旧 termination、active episode 分布、checkpoint 与多卡同步仍需补齐。

#### FootholdActual-v3 adaptive 闭环二次审核与 interval=1 smoke（2026-08-13）

最终代码链路：

- `terminate_on_motion_complete=True/False` 共用唯一 failure 写入口：command reset 前按旧
  motion/start/cursor 归因一次；`_update_command()` 永远只记 exposure；
- periodic family reload 的行政全 reset 使用 one-shot suppression，不把上一仿真步 hard termination
  写入新 active batch；
- batch membership 与实际 env episode sampling 均保持 family 配额，family 内及 motion time-bin 内
  均为 `0.30×uniform + 0.70×failure^(1/2)`；
- Teacher/Student checkpoint 保存/恢复 adaptive sufficient statistics，多卡 reload 前同步统计；
- failure 归因路径对 batch-local motion ID、local frame、dataset ID、global frame 做 fail-fast 检查。

独立复核时额外发现并修复 Teacher runner 的 chunk iteration bug：上游 runner 将
`current_learning_iteration` 保留为最后完成的 index，而 periodic reload wrapper 原先把该值直接作为
下一 chunk 的起点，导致边界 iteration 重复、TB step 重叠及 checkpoint 覆盖。现在仅在 chunk 之间
推进一个 index，最终仍保留 RSL-RL 的 last-completed-index 约定。

验证：

- 静态/单元：motion family + adaptive checkpoint tests `12 passed`；相关文件 `py_compile` 与
  `git diff --check` 通过；
- GPU1 smoke：4096 env、2048 active motions、`agent.motion_resample_interval=1`、2 iterations、
  `CUDA_LAUNCH_BLOCKING=1`；
- batch 1 quota 正确并完成 iter 0；batch 2 quota 正确，完成 reload + 行政 reset 后进入 iter 1；
- 两轮都产生 `bad_orientation` hard termination，未出现重复 failure、CUDA assert 或 frame OOB；
- 正确产出 `model_0.pt` 与 `model_1.pt`，adaptive checkpoint counters 为非平凡值；
- smoke run：`2026-08-13_19-41-39_smoke2_foothold_actual_v3_failurefix_interval1_g1`；
  launch log：`logs/launch/pecp_v3_failurefix_smoke2_g1_20260813.log`。

待明确的采样语义：FootholdActual-v3 cfg 虽设置
`sample_start_with_episode_horizon=True`，但 adaptive branch 直接 joint-sample motion/time-bin，当前不会
调用 horizon helper。因此 `episode_length_s=20` 目前是最大时长，不保证每次 reset 都剩余 20 秒；
motion 到尾仍由 `motion_time_out` 正常结束。若强制保留 20 秒 horizon，会排除长 clip 后半段的失败
time-bin，与 failure-driven sampling 目标冲突，正式重启前应明确采用哪一种语义。

#### FootholdActual-v3 adaptive-fullclip 正式重启（GPU1，2026-08-13）

采样语义已确定：采用“20 秒 episode 上限 + 任意 adaptive time-bin”。FootholdActual 的 train、record、
eval cfg 均显式设置 `sample_start_with_episode_horizon=False`；`terminate_on_motion_complete=True` 保持，
所以 motion 到尾仍由 `motion_time_out` 正常结束，不冻结末帧、不 loop，也不在单个 episode 内换 clip。

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActual` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_19-50-24_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_adaptive_fullclip_g1` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_adaptive_fullclip_g1` / CUDA 1 |
| motion lib | `/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train` |
| 初始化 | scratch；不 resume 任何旧 v3 checkpoint |
| 规模 | 4096 env；2048 active motions；episode 上限 20s；50000 iterations |
| batch reload | 默认每 250 learning iterations；已包含 chunk iteration 边界修复 |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_adaptive_fullclip_g1_20260813.log` |

启动验收：

- `Loaded 41077 motions`，manifest 指向 v3 train，within-family 为
  `0.300×uniform + 0.700×failure^(1/2)`；
- batch 1 family quota 为 `633/266/205/164/103/103/164/103/307`，合计 2048；
- runner 确认 `Motion batch resample every 250 learning iterations`；
- 已连续进入 iter 0–5，GPU1 约 20.8 GiB、util 约 54%，无 traceback/CUDA assert/OOB；
- `motion_time_out` 正常出现并随早期 rollout 累积，证明 full-clip 采样下 motion-completion termination 生效。

状态更新：该 run 在早期停止。对 v3 family-weighted 数据抽样复现 adaptive bin + lookback 后，完整
clip 平均约 9.7s，但 sampled start 后剩余 reference 中位数约 4.66s，约 10.7% 不足 2s、54.2%
不足 5s。为减少只经历半个 contact event 的超短 episode，新增 minref5 规则并 scratch 重启。

#### FootholdActual-v3 minref5 正式重启（GPU1，2026-08-13）

新规则不删除任何 motion，不改变 manifest family pool、2048 batch quota 或 failure-bin 概率。GEAR
仍先选择 motion、failure time-bin、bin 内 frame，并执行 `pre_failure_sample_window`；最终只投影起点：

```text
min_remaining_frames = round(5.0 * target_fps) = 250
latest_start = max(total_frames - min_remaining_frames, 0)
start = min(sampled_bin_frame - random_lookback, latest_start)
```

- motion ≥5s：保证 sampled start 后至少有 5s reference；
- motion <5s：`latest_start=0`，从 frame 0 完整播放，不从数据集排除；
- 尾部 failure bin 仍包含在之后播放的轨迹中，只把过晚起点向前移动；
- 上游若返回非法 motion frame 会 fail-fast，不用 minref clamp 掩盖错误；
- 配置项位于 FootholdActual train/record/eval 的 motion-lib adaptive config：
  `min_remaining_duration_s=5.0`。

验证：

- tensor tests：motion family / adaptive checkpoint 合计 `14 passed`；
- GPU1 smoke：4096 env、2048 motions、`motion_resample_interval=1`、2 iterations、
  `CUDA_LAUNCH_BLOCKING=1`；日志确认 `5s (250 frames @ 50 Hz)`；batch 1→iter 0、batch 2
  reload→iter 1，无 traceback/CUDA assert/OOB；
- smoke log：`logs/launch/pecp_v3_minref5_smoke_g1_20260813.log`。

正式 run：

| 项 | 值 |
|---|---|
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-13_20-16-29_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_minref5_g1` |
| tmux / GPU | `pecp_r3a_foothold_actual_v3_minref5_g1` / CUDA 1 |
| 初始化 | scratch；不 resume adaptive-fullclip run |
| motion lib | v3 train，41077 motions；family batch 2048 |
| episode | 20s 上限；长 motion sampled ref≥5s；短 motion 完整播放 |
| batch reload | 默认每 250 learning iterations |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_minref5_g1_20260813.log` |

启动已确认 iter 0–5 连续推进，GPU1 约 20.8 GiB，无启动错误。

#### FootholdActual-v3 stance / clearance 职责收敛（代码更新，2026-08-13）

审计发现首版 v3 虽已用 actual contact-event target 替换旧 foothold advantage，但仍继承了两条
reference-phase predictive 路径：

- `foot_stance_support` 实际绑定 `foot_phase_support_reward`，stance 用真实 scanner、flight 又按
  future reference landing 预测一套 footprint；
- 正负 clearance 仍沿 future reference XY corridor 扫描，可能与 v3 锁存后的 lateral safe target
  分叉。

现已仅对 FootholdActual-v3 收敛职责（v2/旧任务保持不变）：

```text
Clearance       actual foot → latched target corridor 的 Z 安全/抬升
Foothold target actual contact→flight 时锁存的 XY 目标
Touchdown       actual flight→contact 后的目标距离和真实支撑验证
Stance support  已真实接触足的 scanner 支撑质量
```

具体变化：

- `foot_stance_support` → `foot_actual_stance_support_reward`：只使用真实 contact force 与真实左右
  足底 scanner；soft contact sigmoid 的零力尾巴被精确扣除，双脚腾空不能获得 support；不再读取
  reference phase/future landing，也不再做 predicted footprint raycast；支撑面除 footprint 完整度外还
  要通过 actual sole Z 与 first-contact plane 的 4cm soft proximity gate，避免脚尖单点接触却因附近地形
  平整而刷满支撑分；
- 新增 `foot_stance_support_gate`，weight=`1e-6`，只作为 RewardManager 自动维护的 actual-contact
  exposure 计数，不形成可见 PPO 压力；v3 curriculum 使用
  `Σ stance_support / Σ actual_contact_gate`，不再用全 episode 时长归一化，因此 jump/hop 的合法
  flight 不会被误判为支撑差；条件支撑阈值相应改为 promote `0.70`、demote `0.40`；
- `foot_swing_clearance` → `foot_actual_target_swept_clearance_penalty`：有锁存 target 时扫描
  actual current foot→world-space target corridor；target 暂不可用时只保留当前真实足底局部的负向
  collision floor，不回退到 reference corridor；
- `foot_clearance_advantage` → `foot_actual_target_clearance_advantage_reward`：正向项比较 actual Z
  under-clearance 与“真实 lift-off sole→target plane”的 event-relative nominal Z envelope；只有 nominal
  hazard 超过 4cm 才激活。reference 只在 lift-off 时参与一次 next-contact intent/target 构造，不再逐帧
  混用 actual/reference phase；
- 正负 clearance 共享同一 per-step geometry cache；四个 v3 contact-event reward consumer 也只在每个
  simulator step 更新/射线选择一次 target，避免重复 raycast 和 `just_latched` 被后续 term 清零；
- 原权重保持：stance `+2.4`、clearance advantage `+2.4`、absolute clearance `-1.0`、XY progress
  `+0.9`、touchdown `+0.9`。移除的是重叠职责，不用加权补偿把预测 occupancy 奖励重新加回来。

验证：相关 tensor tests `31 passed`；`py_compile`、Ruff F/E、diff whitespace 检查通过。

注意：`2026-08-13_20-16-29_...minref5_g1` 在本次源码更新前已启动，Python 进程仍持有首版 v3
reward/curriculum，不会热更新为上述实现。该 run 可作为 pre-cleanup 对照；要训练职责收敛后的 v3
必须新建 scratch run。

职责收敛版已在 GPU4 scratch 启动，GPU1 pre-cleanup 对照保持运行：

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_r3a_foothold_actual_v3_roleclean_g4` / CUDA 4 |
| run | `2026-08-13_20-59-45_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v3_feet60_ep20_minref5_roleclean_g4` |
| motion lib | `combined_motion_foot_support_no_slow_no_net_split_seed42_v3/train`；41077 motions |
| 训练规模 | scratch；4096 env；2048 active motions；20s episode 上限；50000 iterations |
| motion sampling | minref5；family 内 `0.30 uniform + 0.70 sqrt(failure)`；batch reload 250 iter |
| launch log | `logs/launch/pecp_r3a_foothold_actual_v3_roleclean_g4_20260813.log` |

启动验收：family quota `633/266/205/164/103/103/164/103/307`；RewardManager 注册 35 terms，
其中 `foot_stance_support_gate` weight=`1e-6`；已连续进入 iter 0–5，GPU4 约 20.8 GiB、util 95%；
stance、absolute clearance、clearance advantage、XY progress 和 touchdown 五条新/相关 reward 均有有限值，
无 traceback/CUDA assert/OOB。

#### FootholdActual-v3 correction-residual dense reward（代码更新，2026-08-14）

对 role-clean run 的 TB 复核确认：selector 本身有效（late `target_score≈0.989`、
`reference_score≈0.883`），但真实 touchdown 到 safe target 仍约 `0.346m`，显著差于 reference
landing 到 target 的约 `0.057m`；同时旧 dense XY progress 为正。代码审计确认这是 reward 语义问题：
旧实现直接奖励
`||foot[t-1]-safe_target|| - ||foot[t]-safe_target||`，因此 reference/SONIC 本来就会完成的
整段 nominal stride 也被计为 terrain adaptor 的正向 progress。

现仅修改 FootholdActual-v3 的 dense XY 项，权重和 touchdown 验收保持不变：

```text
actual lift-off
  → latch reference swing curve（当前 reference frame 到下一 touchdown）
  → latch target correction = safe landing - reference landing
actual flight foot
  → 在 latched curve 的局部 arclength band 上投影得到 projected nominal foot
  → actual correction = actual foot - projected nominal foot
  → reward decrease of ||actual correction - target correction||
```

实现不使用 walking periodic phase。每只脚独立保存 event curve、valid frame mask 和上一时刻投影弧长；
投影默认限制在上一弧长附近 `±0.20m`，避免 loop/self-crossing/nonperiodic swing 跳到错误分支。
若 actual 完全跟随 nominal swing，则无论整步走出多远，terrain correction 始终为零，不能再靠完成正常
stride 获得 dense correction reward。

保留旧 `foothold_xy_distance`（actual→safe target）方便跨 run 对照，并新增：
`foothold_xy_correction_error`、`foothold_xy_actual_correction`、
`foothold_xy_target_correction`、`foothold_xy_nominal_projection_s`。

验证：`py_compile`、Ruff F/E9 通过；foothold + R3A math + level-gate tests `40 passed`。已运行中的 Python 训练进程不会
热更新；使用该语义必须新建 scratch run。

---

## Hierarchical Intent–Control

> 本部分与 R2/R3/R3a–R3e 完全独立。独立 task、agent runner、experiment root 和
> launcher；不改变已有 task 的 observation、reward、checkpoint shape 或默认训练入口。

### H1：Oracle high-level intent + low-level Δa（框架落地，2026-08-04）

> **状态（2026-08-05）**：**暂停**@`model_7221.pt`（R3a 族 KL 异常，连带暂停全部 08-04 实验；等 `r3a_soft` 确认后再重启）。  
> 有效日志：`g1_perceptive_sonic_hierarchical_teacher/2026-08-04_18-02-41_hierarchical_oracle_h1_sole_footprint_gpu7`。

目标不是把 R3c 的 safe foothold 再作为一组普通 actor feature，而是建立明确的分层控制接口：

```text
Env privileged terrain + future motion
  → Oracle foothold selector（复用 R3c raycast / safe patch）
  → swing-onset event latch：landing target / duration / apex
  → Env trajectory generator：逐帧 desired foot position / velocity / phase
  → low-level policy：[SONIC intent, proprio history, structured control intent] → Δa(29)
  → a = a_SONIC + Δa
```

职责边界：

| 层 | H1 实现 |
|---|---|
| Env / MDP | 获取 terrain/contact/motion 数据；在新 swing 时锁存 Oracle target；维护 trajectory state；计算低层 observation 与 reward |
| Runner | 只连接 env contract、低层 PPO 和 joint-action conversion；不读取 simulator terrain/contact 对象 |
| rsl-rl algorithm | 现阶段只训练 low-level Δa PPO；后续 macro PPO 仍放在 `algorithms/`，由 runner 按 event/macro-step 衔接 |

H1 每只脚 12 维、左右共 24 维 control intent：

```text
landing delta local xyz          3
instant trajectory error xyz    3
desired trajectory velocity xyz 3
swing phase                     1
valid mask                      1
apex clearance                  1
```

坐标与时序约定：

- Oracle 的 `recommended_offset_xy` 原生位于 predicted landing-yaw 对齐的 patch 局部坐标；
  先按 `landing_yaw` 旋转到 world XY，再与 touchdown center / selected plane 组合成世界坐标
  target；一旦 swing onset 锁存，base 后续平移或旋转不会移动该 target；
- Actor 输入中的 landing delta、trajectory error 和 desired velocity 才在每步转换到当前
  robot-yaw frame；Z 保持世界竖直方向；
- `remaining_duration` 是锁存时刻 reference horizon 给出的剩余 touchdown 时间；phase 使用
  `(current_air_time - latch_air_time) / remaining_duration`，不把锁存前已经累计的 air-time
  重复计入；
- landing/error XYZ 分别按 `(0.30, 0.30, 0.25) m` 归一化，velocity 按 `1 m/s`，apex 按
  `0.25 m`；phase/valid 保持 `[0,1]`；无效脚整组 12 维严格置零；
- apex 表示相对 start/target 线性中点的额外高度，只由最终选中的 `9×4` 支撑 footprint
  最高地形、4 cm terrain margin 和 4 cm endpoint clearance 共同确定，最大 25 cm；不会再被
  搜索区内未选中的邻近障碍无谓抬高；
- swing trajectory 使用 endpoint position/velocity 均连续的 quintic interpolation 和
  zero-endpoint-velocity vertical arch。

关键设计：

- landing target 只在 swing onset 更新并保持到 touchdown 后 0.12 s，避免每帧重规划造成目标漂移；
- quintic XY/Z interpolation + 显式 vertical arch 生成逐帧 target；
- 低层不直接使用 torso height-map terrain tokens，防止绕过 high-level intent 重新隐式规划；
- SONIC 的 `a_SONIC`、`h_ref`、proprio history 和显式 raw motion reference 保留；
- reward 保留 R3a 的 path/style、真实 touchdown support、lateral collision 和 contact outcome；
  移除与重定向目标可能冲突的 reference-predictive phase support / swept corridor，改用真实 stance
  support、当前足底 clearance，并增加显式 swing trajectory / touchdown target 执行项；
- 当前 high level 是确定性 Env Oracle，尚未训练 high-level PPO。

独立入口：

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
CUDA_VISIBLE_DEVICES=7 python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Hierarchical-Oracle-H1 \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_hierarchical_teacher \
  --run_name=hierarchical_oracle_h1_gpu7 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false \
  env.scene.terrain.terrain_generator.sub_terrains.gaps.proportion=0.22 \
  env.scene.terrain.terrain_generator.sub_terrains.inverse_pyramid_stairs.proportion=0.22 \
  env.scene.terrain.terrain_generator.sub_terrains.pyramid_stairs.proportion=0.18 \
  env.scene.terrain.terrain_generator.sub_terrains.rough_pyramid_slope.proportion=0.10 \
  env.scene.terrain.terrain_generator.sub_terrains.discrete_obstacles.proportion=0.08 \
  env.scene.terrain.terrain_generator.sub_terrains.rough.proportion=0.10 \
  env.scene.terrain.terrain_generator.sub_terrains.random_grid.proportion=0.10
```

| 项 | 值 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-Hierarchical-Oracle-H1` |
| experiment root | `g1_perceptive_sonic_hierarchical_teacher` |
| run | `2026-08-04_18-02-41_hierarchical_oracle_h1_sole_footprint_gpu7` |
| runner | `PerceptiveSonicHierarchicalOnPolicyRunner` |
| high-level mode | `env_oracle` |
| low-level action | 29-d Δa，50 Hz |
| 初始化 | scratch；不兼容/不 resume R3c actor |
| **暂停时 ckpt** | `model_7221.pt` |

代码入口：

- Env intent/state/reward：`mdp/hierarchical_intent.py`
- tensor-only trajectory math：`mdp/hierarchical_intent_math.py`
- 独立 env/obs/reward cfg：`perceptive_sonic_env_cfg.py` 中 `PerceptiveSonicHierarchical*`
- runner boundary：`rsl_rl/runners/perceptive_sonic_teacher/hierarchical_runner.py`
- agent cfg：`PerceptiveSonicHierarchicalActorCriticCfg` / `PerceptiveSonicHierarchicalRunnerCfg`

后续阶段按接口演进，而不是修改 H1 数据流：H2 用 Oracle rollout 对 high-level network 做
supervised initialization；H3 冻结 low-level、由 runner 按 swing/contact macro-step 收集 high-level
transition 并用 PPO fine-tune；H4 才做小学习率联合优化。

#### H1 首版验证（2026-08-04）

- tensor-only 单元/回归测试：`42 passed`，覆盖轨迹端点与速度连续性、latch-relative phase、
  landing-yaw patch local ↔ world ↔ robot-yaw local 变换、apex 几何语义、24 维排列与归一化；
- Isaac Lab 最小训练 smoke：4 env、2 steps/env、1 iteration，完成 env/runner/PPO 全链路；
- Isaac Lab 摆动时域 smoke：4 env、64 steps/env、1 iteration，完成 rollout 和 PPO update，产出
  `model_0.pt`；运行时确认 observation groups 中 `control_intent=(24,)`、action=(29,)，且
  hierarchical trajectory/touchdown reward terms 已注册；
- 两次 smoke 均使用独立 experiment root，未读写 R3/R3c checkpoint。

#### H1 足底 footprint 对齐（2026-08-04）

- planner search patch：`19×14 @ 2 cm`，覆盖 `36×26 cm`；候选中心 `11×11`，XY 均保持
  `[-10, 10] cm` 重定向范围；
- candidate support：`9×4 @ 2 cm = 16×6 cm`，与左右脚底 scanner 完全同形状、同分辨率；
- raycast footprint center：沿 landing-yaw 的局部 X 前移 3.5 cm，对齐 scanner 相对 ankle
  link 的 offset；落足 control target 仍保持 ankle-aligned，避免控制点语义变化；
- `best_plane_z` 使用偶数 36 点的两项中位数均值，避免原生 lower-median 在斜坡上产生系统性
  偏低；apex 仅检查选中 footprint；
- 相关 tensor tests `28 passed`；GPU7 上 4 env、2 steps/env、1 PPO iteration 的 H1 smoke
  正常结束（exit code 0，产出 `model_0.pt`）。

---

### H1 soft+gate scratch（2026-08-06）

与 Direct Locomotion soft+gate 批同期、**独立** experiment root；不加载旧硬 H1 ckpt。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_h1_soft` / CUDA 6（已撤） |
| task | `Unitree-G1-29dof-Perceptive-Sonic-Hierarchical-Oracle-H1` |
| run | `…_hierarchical_teacher/2026-08-06_12-04-01_hierarchical_oracle_h1_soft` |
| 初始化 | soft scratch；reward = soft + level 门控（随仓库默认） |
| **状态（2026-08-07）** | **已停** @`model_12000.pt`（停时≈iter 12119）；架构批结论见 Direct Soft+gate 节 |

---

## FootholdActual v4：contact-event local-clock correction tracking（2026-08-14）

新任务：
`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4`。
原 `FootholdActual` 保留为 v3，不改变其 checkpoint/reward 语义。

### 数据与运行时契约

- motion root 必须指向正式 v4 的 `train` 或 `test` 目录；command 以 `auto` 解析同目录下的
  `reference_contact_events_manifest_v1.json`，缺失或出现多个 root 时直接报错，不回退到足高推断；
- 每次 MotionLib active GPU subset 重载后，按 batch-local motion ID 顺序拼接
  `sole_points_w`、`next_flight_event_id_per_frame`、event liftoff/touchdown、duration 和 confidence；
- actual lift-off 锁存同一 reference event。局部时钟为
  `u=clip(current_air_time / flight_event_duration_s, 0, 1)`，完整 swing curve 只按 `u` 线性插值；
  v4 不调用 nearest-point/polyline projection；
- live foot、reference curve、safe target 全部使用 sole-center 控制点。live sole center 由 ankle pose
  完整旋转局部 offset `(0.035, 0, -0.035)` 得到，不把 ankle 原点与 sidecar sole point 混用。

### 奖励职责与权重

| 阶段 | term | 职责 | 权重 |
|---|---|---|---:|
| stance / real contact | `foot_stance_support` | 通用真实支撑质量，不属于 terrain correction gate | 2.4 |
| flight | `foot_clearance_advantage` | sidecar nominal/adapted curve 上的 clearance improvement；乘 `q_e g_need` | 2.4 |
| flight | `foot_foothold_xy_progress` | 纯 2-D scheduled correction error progress；乘 `q_e g_need` | 1.2 |
| real touchdown | `foot_touchdown_foothold_advantage` | 同一 event 的 safe-distance + support 最终验收，0.12 s soft window | 0.6 |
| path | `track_path_short_safe + track_path_progress` | 短窗安全路径 + 全局路径进度 | 1.6 + 2.8 |

正奖励合计仍为 Feet `6.6`、Path `4.4`，即 `60:40`。foothold 子预算由 v3 的
`flight 0.9 / touchdown 0.9` 改为 v4 的 `flight 1.2 / touchdown 0.6`。

2-D correction 定义为
`delta_p_target = p_safe_td,xy - p_ref_td,xy`。schedule 在 flight 前 20% 为零，随后用
smoothstep 到 1；dense error 是
`||(p_actual_xy-p_ref_xy(u))-w(u)delta_p_target||_2`。因此前向和侧向完全对称，普通 SONIC
swing 不会因 nominal stride displacement 获得 correction reward。

`g_need` 只由 `DeltaS=S_best-S_ref` 的平滑函数产生，并要求 `S_best>=0.5`；terrain 类型和
terrain level 不再进入 correction/touchdown gate。event confidence 不做 0.8 hard cutoff，而是对
每个 flight/touchdown reward 直接乘 `q_e`。motion-level `mean confidence>=0.8` 仍由正式 v4
数据集筛选保证。

启动示例：

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
CUDA_VISIBLE_DEVICES=0 python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4 \
  --num_envs=4096 --max_iterations=50000 --headless
```

验证：tensor-only contact/correction tests `26 passed`；覆盖 delayed smoothstep、XY 对称误差、
`q_e g_need` 乘法门控、真实 v4 sidecar event lookup 和 local-clock curve interpolation。Isaac Lab
GPU smoke 使用 2 env、32-motion family-balanced active batch、48 rollout steps、1 PPO iteration；运行时
成功加载 32 条 sidecar 的 321 个 flight events，35 个 reward terms 完成计算并产出 `model_0.pt`。

#### 4096 env / 10 iter v4-train smoke（2026-08-14）

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4_smoke10_g0` / CUDA 0 |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-14_14-33-40_foothold_actual_v4_trainlib_smoke10_g0` |
| motion | v4 `train`；2048 motions / 26463 flight events |
| 结果 | `SMOKE_EXIT_CODE=0`；`model_0.pt` + `model_9.pt`；TB 739 scalars，其中 `Event/*` 475 条 |

链路达标：10/10 iter 完成；KL≈0.009–0.011，surrogate 保持负；LR 未砸地板；std 稳定；全部 17 个全局 Event 指标、9 family、11 topology、terrain 分桶均有值。`xy_correction_achieved_ratio` 全程约 `-0.83~-0.97`。

10 iter 末（curriculum≈0.46，仍接近平地）episode 贡献：

| 项 | weight | Episode_Reward@9 |
|---|---:|---:|
| `track_path_progress` + `track_path_short_safe` | 2.8+1.6 | 0.71+0.51 |
| `foot_stance_support` | 2.4 | 0.64 |
| `foot_clearance_advantage` | 2.4 | 0.0038 |
| `foot_foothold_xy_progress` | 1.2 | 0.0000 |
| `foot_touchdown_foothold_advantage` | 0.6 | -0.0012 |
| `foot_swing_clearance` | -1.0 | -0.026 |

判断：权重表 60:40 没写错，但 **L0 实现贡献几乎全是 path+stance**。新 flight 项能 latch（`Event/reference_confidence≈0.92`，`target_need≈0.19`），却给不出足够地形修正梯度：

- `|Δp*|≈1.1 cm`（rough 才到 5.6 cm），而 `touchdown_target_error≈0.35 m`、`desired_correction_xy≈3 mm`。策略实际落点噪声远大于请求修正，`R_corr` 饱和在负值。
- `foot_foothold_xy_progress` 是 **signed tanh(Δerror)**，episode 求和相互抵消，日志恒为 0；PPO 逐步信号也主要在跟踪噪声上饱和，而不是 1 cm 目标。
- `foot_clearance_advantage` 还乘 `hazard`（reference underclearance>4 cm）。L0 几乎无 hazard，所以 2.4 权重几乎睡死。
- 因此 **当前 smoke 不能证明 flight clearance+XY 已提供可学梯度**；只能证明 event 诊断链通。要看到梯度，需要 curriculum 离开 L0，或放宽/拆开 hazard·need 门控后再看 `Event/target_need` 与 `Episode_Reward/foot_foothold_xy_progress` 是否离开零。

v4 修复：`track_path_short_safe` 不再读 v3 的 `clearance_act_underclearance` / `foothold_act_support` / `foothold_safe_distance`（缺失时 gate=1，等于退回普通 short path）。V4 改为 `track_reward_short_window_path_safe_v4`，门控为 clearance safety、`1-g_need(1-q_corr)` 与真实 stance/touchdown support 的最差项，再乘 `0.4+0.6 g_safe`。

#### 4096 env / 10 iter gatefix smoke（2026-08-14）

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4_smoke10_gatefix_g0` / CUDA 0 |
| run | `…/2026-08-14_15-12-11_foothold_actual_v4_trainlib_smoke10_gatefix_g0` |
| 结果 | `SMOKE_EXIT_CODE=0`；`model_9.pt` |

对照上一轮（gate≡1）：`Reward/path_short_safety_gate` 从 **1.0 → ≈0.72**；`Episode_Reward/track_path_short_safe` 0.51→0.36（约 71%，与门控一致）。`path_progress` / stance / KL 基本不变。分地形 gate：slope 0.93、discrete 0.84、gaps 0.76、stairs 0.65–0.70、**rough 0.49**。绑定项主要是 support 与 `1-g_need(1-q_corr)`（`q_corr≈0.03`，L0 `|Δp*|≈1 cm`）。XY progress 仍为 0，flight 梯度问题未因这次 gate 修复而消失。

#### v4 正式长训（GPU1，2026-08-14）

gatefix smoke 通过后 scratch 开训。课程门槛不改（仍继承 v3 `adapt_lead` + 20% frontier）。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4_g1` / CUDA 1 |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-14_15-28-34_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4_g1` |
| motion | `combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train`；catalog 36172；active 2048 |
| sidecar | `reference_contact_events_manifest=auto`；2048 motions / 26463 flight events |
| 规模 | scratch；4096 env；20s episode；50000 iter |
| launch log | `logs/launch/pecp_foothold_actual_v4_g1_20260814.log` |

启动命令：

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4 \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4_g1 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

启动验收：`env.yaml` 确认 `episode_length_s=20`、`manifest=auto`、v4 funcs
（`foot_v4_*`、`track_reward_short_window_path_safe_v4`，XY 1.2 / TD 0.6）；
family sampling 指向 v4 `motion_family_manifest.json`；已进入 `Learning iteration 0/50000`；
GPU1 约 21.4 GiB。该 run 在零残差几何审计前已紧急停止。

#### v4 cursorfix 正式长训（GPU1，2026-08-14）

冻结 SONIC 平地 400-event 审计：无 cursor 中位 `d_nom=9.5cm`；误跳 cursor p90 升到 41cm；
cursorfix 后回到 9.5cm / p90 24.8cm。scratch 重开，不 resume 15:28 目录。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4_cursorfix_g1` / CUDA 1 |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-14_16-56-03_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4_cursorfix_g1` |
| motion | v4 `train`；catalog 36172；active 2048 |
| sidecar | `manifest=auto`；2048 motions / 26463 flight events |
| 规模 | scratch；4096 env；20s episode；50000 iter |
| launch log | `logs/launch/pecp_foothold_actual_v4_cursorfix_g1_20260814.log` |

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4 \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4_cursorfix_g1 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

启动验收：V4 env cfg；`foot_v4_*` + `track_reward_short_window_path_safe_v4`；XY 1.2 / TD 0.6；
`manifest=auto`；已进入 `Learning iteration 0/50000`；GPU1 约 21.4 GiB。

**已停**（2026-08-14 17:53）：`tmux kill-session -t pecp_foothold_actual_v4_cursorfix_g1`。
TB 上 `Episode_Reward/foot_foothold_xy_progress` 连续 **421 iter 精确 `0.0`**（非 1e-5 噪声）。
根因：`_update_foothold_actual_v4_targets` 在 batch 内任一脚 `just_latched` 时，把 **所有 valid 脚** 的 `prev_correction_error` 写成当前误差 → `tanh((prev-e)/σ)` 恒 0。
已改为只对 `newly_latched` 脚写 `prev`。该 run **不要 resume**；修后需 scratch 重开。

#### v4 prevfix 正式长训（GPU1，2026-08-14）

4096×10iter smoke（`…/2026-08-14_17-59-19_foothold_actual_v4_trainlib_smoke10_prevfix_g1`）确认
`Episode_Reward/foot_foothold_xy_progress` 10/10 非精确 0（末值约 `-3.5e-3`）。scratch 重开，不 resume 已删的 cursorfix 目录。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4_prevfix_g1` / CUDA 1 |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4` |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-14_18-08-16_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4_prevfix_g1` |
| motion | v4 `train`；active 2048 / 26463 flight events |
| 规模 | scratch；4096 env；20s episode；50000 iter |
| launch log | `logs/launch/pecp_foothold_actual_v4_prevfix_g1_20260814.log` |

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4 \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4_prevfix_g1 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

启动验收：已进入 `Learning iteration 0/50000`；GPU1 约 21.3 GiB；XY progress 开训即约 `-3e-3`（非精确 0）。

---

## FootholdActual v4b：parallel-only correction + binary event selection（2026-08-17）

不动现有 v4 `pecp_foothold_actual_v4_prevfix_g1`。新 task scratch：

- `…-FootholdActualV4B`（几何 A，权重同 v4：XY1.2 / clr2.4 / td0.6）
- `…-FootholdActualV4BStrong`（同几何，权重 B：XY2.5 / clr3.0 / td1.0）

### 相对 v4 的改动

| 项 | v4 | v4b |
|---|---|---|
| XY | 2D scheduled error progress × continuous `g_need` | parallel-only：`e_∥=|s-s*|`，`s=(p_act−p_nom)·d̂`，`s*=w(u)|Δp*|`；progress 对 `e_∥`，禁止 `s_t−s_{t−1}` 超调奖励 |
| Selection | continuous need | 二进制 `m=1` 当 `|Δp*|>2cm ∧ ΔS>0.05 ∧ S_best>0.5`；选中后不再乘 need |
| Clearance | `q_e · g_need · hazard` | `q_e · hazard`（无 need）；`hazard_eps` 0.04→0.02 |
| Touchdown | 2D safe + support × need | 同几何；gate=`touchdown·valid·m·q_e` |
| Path foothold gate | `1 - g_need(1 - q_corr)`，`q_corr` 来自 **2D** scheduled error | `1 - m(1 - q_∥)`，`q_∥=exp(-(e_∥/σ_q)^2)`；`m=0`→1；clearance/support 不变 |
| σ | 固定 | `σ_∥=clip(0.75|Δp*|, 0.02, 0.06)`（progress 与 path `σ_q` 同式） |
| PPO | `adaptive_lr_min=1e-5` | **仅** `adaptive_lr_min=5e-6`（desired_kl 不变） |
| 诊断 | — | `Event/correction_parallel_error`、`correction_perp_error`（不进 reward）、`parallel_achieved_fraction`、`correction_active_mask` |

`path_safe` **框架复用**，但 V4B 挂 `track_reward_short_window_path_safe_v4b`：foothold 子门与 parallel XY 共用 `e_∥`/`m`，避免 path 仍用 2D `q_corr` 把正交噪声绕回来。`foot_v4_*` 与 `path_safe_v4` 本体未改，保证 v4 可复现。

### 4096×10 smoke（V4B / GPU0，2026-08-17）

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4b_smoke10_g0` / CUDA 0 |
| run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-17_10-19-16_foothold_actual_v4b_trainlib_smoke10_g0` |
| motion | v4 `train`；active 2048 |
| 结果 | `model_0.pt` + `model_9.pt`；`adaptive_lr_min=5e-6`；`foot_v4b_*` + `hazard_eps=0.02` |

TB @iter9（链路达标）：

| 标量 | first → last |
|---|---|
| `Episode_Reward/foot_foothold_xy_progress` | −3.4e-4 → −2.1e-3（**非精确 0**） |
| `Event/correction_parallel_error` | 0.213 → 0.155 |
| `Event/correction_perp_error` | 0.209 → 0.159 |
| `Event/correction_active_mask` | 0.157 → 0.169 |
| `Event/Terrain/rough/correction_active_mask` | ≈0.69–0.72 |
| `Loss/kl` | ≈0.009–0.010；LR=2e-4 |

#### pathfix smoke（2026-08-17）

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_foothold_actual_v4b_smoke10_pathfix_g0` / CUDA 0 |
| run | `…/2026-08-17_10-34-22_foothold_actual_v4b_trainlib_smoke10_pathfix_g0` |
| path | `track_reward_short_window_path_safe_v4b`；`Reward/v4_path_foothold_safety`≈0.80–0.85 |
| XY | episode 非精确 0；`e_par` / `correction_active_mask` 有值 |
| activation | rough `m`≈0.65–0.72；gaps≈0.09–0.10（先观察、不改阈值） |

### v4b 双消融长训 A+B（scratch，2026-08-17）

**A vs B**：同一套 parallel 几何 + 同一 `path_safe_v4b`；A 保持 v4 权重（几何消融），B 只加大 flight/touchdown 权重（权重消融）。

| 项 | A（geometry） | B（strong weights） |
|---|---|---|
| tmux / GPU | `pecp_foothold_actual_v4b_g0` / CUDA 0 | `pecp_foothold_actual_v4b_strong_g2` / CUDA 2 |
| task | `…-FootholdActualV4B` | `…-FootholdActualV4BStrong` |
| run_name | `…_foothold_actual_v4b_g0` | `…_foothold_actual_v4b_strong_g2` |
| 权重 | XY1.2 / clr2.4 / td0.6 | XY2.5 / clr3.0 / td1.0 |
| path gate | `path_safe_v4b`（`q_∥`） | 同左 |
| motion | 同 v4 train lib；`manifest=auto` | 同左 |
| 规模 | scratch；4096 env；20s；50000 iter | 同左 |

> 注：首轮 A（`2026-08-17_10-25-17_…_v4b_g0`）在 path gate 仍读 2D `q_corr` 时已起，发现后已 kill；**不要 resume**。下列命令为 gatefix 后 scratch 重开。

启动命令（A）：

```bash
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV4B \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v4b_g0 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

启动命令（B）：同上，换 `CUDA_VISIBLE_DEVICES=2`、task `…V4BStrong`、
`run_name=…_foothold_actual_v4b_strong_g2`。

验收关注：`E[|r_xy| | m=1]`、rough/gaps 的 `e_par`、XY episode 离开噪声、KL 是否因更低 lr floor 回落；**不**要求第一周 Feet60 份额。v4 prevfix 继续跑，不要 kill。

---

## V5 step-1：SONIC-relative command foot diagnostic（2026-08-17）

**不改任何 reward 几何**；仅在 V4B 上挂极小权重（`1e-12`，因 Isaac 跳过 `weight=0`）诊断项
`sonic_cmd_foot_diagnostic`：

1. Runner 每步 stash `a_SONIC` / `a_T=a_SONIC+λΔa`
2. 复用 live `JointPositionAction`：`q = offset + scale ⊙ a`
3. save/restore PhysX FK → sole XY in **root local**
4. `Δp_cmd = p_T - p_S`，与 scheduled `d*=w(u)Δp*`（同 local frame）比；mask = V4B `m=1`

### Diagnostic smoke（4096×10，GPU0）

| 项 | 值 |
|---|---|
| run | `…/2026-08-17_11-31-56_foothold_actual_v4b_cmd_diag_smoke10_wfix_g0` |
| 单测 | `tests/test_perceptive_sonic_sonic_cmd_diag.py`（Δa=0 / identity / parallel） |

**核心对照（10 iter 均值，m=1）：**

| 量 | 值 |
|---|---:|
| \(e_\parallel^{\mathrm{actual-ref}}\) | **14.8 cm** |
| \(e_\parallel^{\mathrm{cmd}(T-S)}\) | **3.5 cm** |
| \(e_{2D}^{\mathrm{actual-ref}}\) | 19.7 cm |
| \(e_{2D}^{\mathrm{cmd}}\) | 5.1 cm |
| \(\|\Delta p_{\mathrm{cmd}}\|\) / \(\|d^*\|\) | 4.6 cm / 1.5 cm |
| \(\cos(\Delta p_{\mathrm{cmd}}, d^*)\) | ≈0.00（scratch，未对齐 terrain） |

结论：command 空间误差明显小于 actual−ref tracking 误差 → **在线 a_SONIC 相对 Δa 做 contact 纠正在诊断上站得住**；下一步再谈是否改 reward。

---

## V5 CmdResidual：Teacher−SONIC command XY dense（2026-08-17）

Task：`…-FootholdActualV5CmdResidual`。相对 V4B **只换 XY dense**：

[
r = m\,q_e\,\tanh\bigl((|d^*|-|\Delta p_{\rm cmd}-d^*|)/\sigma\bigr)
]

- \(\Delta p_{\rm cmd}=p^T_{\rm cmd}-p^S_{\rm cmd}\)（纯 torch 腿链 FK，pelvis frame）
- 全 2D，无 temporal progress；mask / σ / clearance / TD / path 同 V4B
- PhysX save/restore 仅作偶发 FK 校验（`fk_validate_every=50`）

### Smoke（4096×10，`…_smoke10_fkfix_g0`）

| 指标 | 10iter 均值 |
|---|---:|
| `cmd_target_norm` (\(=e_S\)) | 1.48 cm |
| `cmd_residual_norm` | 4.65 cm |
| `cmd_error_2d` (\(=e_T\)) | 5.16 cm |
| `cmd_advantage` (\(e_S-e_T\)) | −3.7 cm（scratch 偏负正常） |
| `cmd_reward_abs` | 0.58 |
| `cmd_reward_positive_fraction` | ≈8.6% |
| `cmd_target_cosine` | ≈0 |
| **`cmd_fk_validation_error`** | **≈0.007 mm**（≪1 mm） |
| KL | ≈0.0095；fps≈1.5e4 |

单测钉死：`r>0` iff Teacher command 比 SONIC 更接近 \(d^*\)。

---

### V5 CmdResidual 2k pilot A/B（scratch，2026-08-17）

目标：验证 Teacher 是否学会相对 SONIC 的有向修正（**不**先看 terrain level）。首要 TB：

- `Event/cmd_target_cosine` ← \(\cos(\Delta p_{\rm cmd}, d^*)\)
- `Event/cmd_reward_positive_fraction` ← \(P(e_T < e_S)\)
- `Event/cmd_error_2d` / `Event/cmd_baseline_error` ← \(e_T/e_S\)
- `Event/cmd_residual_norm` ← \(\|\Delta p_{\rm cmd}\|\)

| 项 | A（w=1.2） | B（w=2.5） |
|---|---|---|
| tmux / GPU | `pecp_foothold_actual_v5_cmd_w12_pilot_g0` / CUDA 0 | `pecp_foothold_actual_v5_cmd_w25_pilot_g1` / CUDA 1 |
| task | `…-FootholdActualV5CmdResidual` | 同左 |
| run | `…/2026-08-17_12-24-48_*_v5_cmd_w12_pilot_g0` | `…/2026-08-17_12-25-13_*_v5_cmd_w25_pilot_g1` |
| XY weight | **1.2**（默认） | **2.5**（仅 Hydra 覆写该项） |
| 其它 reward | 不动 | 不动 |
| 规模 | scratch；4096；20s；**2000** iter | 同左 |
| motion | v4 train lib | 同左 |

> 首轮同名 pilot（`12-19-40` / `12-20-18`）在 iter0 日志期因 Topology×env-level diagnostic 广播崩溃；已修 runner 后 **scratch 重开**（勿 resume 崩掉的目录）。

---

## V6 足部奖励简化 + L4/L5 play 标定（2026-08-17）

Task 仍是 `…-FootholdActualV6ContactPred`。足部正项只留 support：

- `foot_stance_support`（真实接触）
- `foot_imagined_support`（SSR 两层几何 ρ̃：3×3 落点中心 × 9×4 足底；swing dense；`r=-0.5 g_pred Σ ρ̃`。`g_pred` 门：**800it** / XY≤6cm / ρ_err≤0.15 / unsafe_recall≥0.50，再 200iter 爬升。learned `ρ̂` 不进 reward）
- 净空改为负向：`foot_swing_clearance` = 相对足扫最高点 `<5cm` 欠净空（`foot_swing_clearance_penalty`，weight −1.0）
- 关掉：`foot_clearance_advantage`、`foot_touchdown_foothold_advantage`、v4 swept

### 42330 play 标定（不开 RL，GPU2）

| 项 | 值 |
|---|---|
| ckpt | `…/2026-08-03_20-07-03_pecp_delta_a_intent_r3a_resume29880/model_42330.pt` |
| motion | v4 train lib；2048 clips |
| 地形 | 训练 PECP；levels **{4,5}**；`episode_length_s=20`；2048 env × 1000 step |
| 摘要 | `…/diag/v6_reward_calib_20260817_170600/summary.json` |
| 单测 | `tests/test_perceptive_sonic_contact_predictor.py`（10 passed） |

| 量 | 全局 | L4 | L5 |
|---|---:|---:|---:|
| \(E[\mathrm{path}_w]\) | 2.980 | 2.957 | 3.003 |
| \(E[\mathrm{foot}_w]\) | 1.625 | 1.625 | 1.625 |
| imagined | 0（`g_pred=0`） | 0 | 0 |
| scale | **1.834** | — | — |

写回 V6 RewardsCfg：`foot_stance_support` **2.4→4.402**。imagined 占位 0.5×scale=0.917 后改为与 stance **近同权 3.0**（play 测不到 imagined 量级）。path 仍 1.6 / 2.8。

### V6 2k scratch 测试（GPU2，2026-08-17）

首轮 `…_imag3_2k_g2` 用户中途停止。重开前：`g_pred` 硬门槛 **1500→800**（质量门不变）；落地 TD 步 `τ*` 用决策时刻 air（接触步 `current_air_time=0` 会把 `τ*` 标成整段飞行）。勿 resume 已停目录。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_v6_contactpred_imag3_g800_2k_g2` / CUDA 2 |
| task | `…-FootholdActualV6ContactPred` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_imag3_g800_2k_g2` |
| motion | v4 train lib；`max_num_load_motions=2048` |
| 规模 | scratch；4096 env；20s episode；**2000** iter |
| 权重 | stance **4.402**；imagined **3.0**（`g_pred`：**800it** + XY≤6cm / ρ_err≤0.15 / recall≥0.50，再 200iter 爬升）；clearance −1.0 |
| launch log | `logs/launch/pecp_v6_contactpred_imag3_g800_2k_g2_20260817.log` |

```bash
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=2000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_imag3_g800_2k_g2 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

验收关注：`Loss/contact_pred_gate` 在 800 且质量未达标前为 0；达标后 200iter 爬到 1；`Episode_Reward/foot_imagined_support` 同期；KL / `contact_pred_xy_median` / `unsafe_recall` / `contact_pred_tau_mae`。

`…_g800_2k_g2` 在 **iter 7** 崩于 Family 诊断广播：`contact_pred_*` scatter 用了 `max(env_id)+1`（该 iter 为 4095），与 `num_envs=4096` 不对齐。已改为按 `storage.num_envs` pad，Family/Terrain 缺维时跳过。勿 resume `17-36-21` 目录。

### V6 2k scratch（diagfix，GPU2）

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_v6_contactpred_imag3_g800_diagfix_2k_g2` / CUDA 2 |
| task | `…-FootholdActualV6ContactPred` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_imag3_g800_diagfix_2k_g2` |
| motion | v4 train lib；`max_num_load_motions=2048` |
| 规模 | scratch；4096 env；20s episode；**2000** iter |
| 权重 | stance **4.402**；imagined **3.0**；clearance −1.0；`g_pred` 800it+质量门 |
| launch log | `logs/launch/pecp_v6_contactpred_imag3_g800_diagfix_2k_g2_20260817.log` |

```bash
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=2000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_imag3_g800_diagfix_2k_g2 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

### V6 2k 结果（2026-08-18 读 TB）

Run：`…/2026-08-17_17-46-53_*_g800_diagfix_2k_g2`；末 ckpt `model_1999.pt`；CSV `tb_scalars_stride10_trainstep.csv`。约 4h54m 跑满 2000。

**主结论：`g_pred` 全程为 0，`foot_imagined_support` 从未进 reward。** 800it 硬门槛已满足，卡在质量门，尤其是 unsafe recall。

| 门 | 阈值 | 800 后达标比例 | 末期（健康 iter 均值） | 最接近 |
|---|---|---:|---:|---|
| XY median | ≤6 cm | 12/121（~10%） | 6.15 cm | 5.73 cm @1860 |
| ρ err | ≤0.15 | 4/121 | 0.177 | 0.087 @1500（与 ckpt 行、样本数骤降重合，慎信） |
| unsafe recall | ≥0.50 | **0/121** | **0.23** | 0.254 @1920 |

监督本身在学：NLL −0.76→约 −2.2 后平台；τ MAE ~0.09–0.10 s；晚相位 u3 XY 3.4 cm 好于早相位 u0 8.6 cm。ρ̂ 由 XY 高斯对足扫加权得到，**没有直接 ρ 损失**，对 unsafe（实际约 18–22%）漏检，recall 上不去。

策略侧（2k scratch，**不是** Teacher 成品）：terrain 0.21→~3.8 仍在爬；健康 iter 上 eplen~250–300、stance~0.80、path~0.45；bad_ori~0.29；KL 多在 0.01–0.02，偶发 0.078，LR 贴 5e-6 约占 800 后 21%。每 250 iter 的 eplen/reward 塌到 ~15 是日志伪影（ckpt 行），不要当崩溃。未做 loco 分桶评测——从零 2k 对照 R3/v4 无意义。

下一步（目标模式，先打 recall）：给 predictor 加 unsafe/ρ 监督（BCE 或 ρ Huber），或先把 recall 门槛降到可观测再开 imagined。不要只加长训指望 recall 从 0.23 漂到 0.50。

### Predictor 多头（2026-08-18，未改 PPO reward）

`L = NLL_xy + λτ Huber_τ + λρ SmoothL1(ρ̂, ρ*) + λu BCEWithLogits(z_unsafe, 1[ρ*>0.35])`，λ=1，`pos_weight=4`。ρ* 仍是真实 TD 足扫 `1-support_ratio`，不是 planner 目标。MLP 输出 8→12。XY NLL 对 unsafe 样本乘 `(1+λ_r)`，首版 **λ_r=1 → 2×**（gap/偏支撑落点，不上 5×）。

### Imagined support 改 SSR 几何 ρ̃（2026-08-18）

Predictor 成熟后 PPO **不用** `r=-ρ̂`（learned scalar head 容易被钻）。保持 SSR 结构：

`(μ,σ) →` 足底尺寸地形 support query `→ ρ̃ → r_imag`

- `ρ̃_i = 1[swing_i] · Σ_j w_j ρ(p_j)`，两层确定性网格：**外层 3×3=9** 个落点中心 `p_j = μ + σ(i,j)`，`i,j∈{-1,0,+1}`；**内层每个 p_j 上 9×4=36** 点算 `ρ(p_j)`（16×6 cm、2 cm，最高面 support）。不是拿当前脚底 36 扫点当 `p∼q`。
- `r = -0.5 g_pred Σ_i ρ̃_i`（权重仍 3.0）。未改成 SSR 的 `exp(-(Σρ̃)²/σ_f)`：那是 stance+swing 合一的正项，和现有 stance 正项冲突，也要重标定。
- `ρ̂`、`ŷ_unsafe`：改善 shared representation、监控、以及 `g_pred` 开门（XY≤6cm / ρ_err≤0.15 / recall≥0.50）。
- TB：`Event/contact_pred_rho_tilde`（几何、swing mask）、`contact_pred_rho_expected`（未 mask）、`contact_pred_rho_head` / `contact_pred_y_unsafe_hat`（learned，不进 reward）。
- 核查：\(\rho^*\) 必须用足底 **world Z** 做 highest-surface；曾误把 `foot_height_scans` 的归一化 gap 喂进 `support_deficiency`，会把支撑比算反。已改。

### Predictor 干净 proprio（2026-08-18）

Predictor 不再读 Actor 的带噪 `proprio_seq`（93-D，无 `base_lin_vel`）。V6 新增观测组 `contact_predictor_proprio`：

- `enable_corruption=False`；`history_length=5`
- 项：`base_lin_vel(3)+ang_vel(3)+jp(29)+jv(29)+last_action(29)+gravity(3)=96`
- **不进** Actor flatten / SONIC decode
- 输入维：1097→**1112**。height map / foot_scans / aux 本来就无噪声。

V6 `foot_stance_support`（`foot_actual_stance_support_reward`）用足扫 **world Z** + `footprint_support_fraction`，不是归一化 gap；clearance 把 gap 当净空（`min(gap)`），不会 highest-surface 反号。

### V6 用 SSR stumble 替换瞬时 clearance（2026-08-18）

2k TB（`…g800_diagfix_2k_g2`）上 `foot_swing_clearance` 晚段均值 **−0.84**（最差 −2.7），占负项 ~79%；公式是无盖二次项，落地前必然 \(d_{\min}<5\mathrm{cm}\)。同 run 的旧 `foot_lateral_collision` 只有 **−0.001**（落地窗 + 二次/σ=100，几乎没触发）。

改动（只 V6）：

- `foot_swing_clearance=None`
- `foot_lateral_collision=None`（避免与 stumble 双计）
- 新 `foot_stumble`：\(Σ_i 1(\|F_{xy,i}\|_2 > 3|F_{z,i}|)\)，与 SSR 表 6 同款；`min_xy_force=1N` 挡 PhysX 抖动
- **weight = −2.0**（SSR 原值）。有界 {0,1,2}，不要用 clearance 的 −0.84 去反推权重

TB 预期：`Episode_Reward/foot_stumble ≈ −2 · p`（`p` = 平均绊脚脚数）。scratch PECP 若 p≈0.05–0.15，约 **−0.10～−0.30**，应远小于旧 clearance；若长期 < −0.8 再降权。课程 `contact_cost` 把 `foot_lateral_collision` 换成 `foot_stumble`。

### V6 2k scratch（stumble + privprop，GPU1，2026-08-18）

相对 `…g800_diagfix_2k_g2`：ρ/unsafe 头、ρ* world Z、两层 imagined query、干净 proprio 96-D、clearance/lateral 关掉、`foot_stumble` −2.0。scratch，勿 resume 旧 2k。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_v6_contactpred_stumble_2k_g1` / CUDA 1 |
| task | `…-FootholdActualV6ContactPred` |
| run_name | `pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_2k_g1` |
| motion | v4 train lib；`max_num_load_motions=2048` |
| 规模 | scratch；4096 env；20s episode；**2000** iter |
| 权重 | stance **4.402**；imagined **3.0**（`g_pred` 800it+质量门）；stumble **−2.0** |
| launch log | `logs/launch/pecp_v6_contactpred_stumble_2k_g1_20260818.log` |

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=2000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_2k_g1 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

验收：`Loss/contact_pred_unsafe_recall` 能否过 0.50；`Loss/contact_pred_gate` 800 后是否爬升；`Episode_Reward/foot_stumble` 是否在 −0.10～−0.30 而不是 clearance 那种 −0.8；KL / XY median / ρ_err。

### V6 2k resume：sticky EMA `g_pred` latch（GPU1，2026-08-18）

停 `…_stumble_2k_g1`@iter~1310。旧门是逐 iter AND + 失败重置 ramp，ρ 贴线导致 gate 闪、imagined≈噪声。新门：EMA 连续 40 it 达标后 latch，200 it 一次性 ramp；宽 hysteresis 才关。ckpt **不存** gate state，resume 从 CLOSED 重新 streak。`--max_iterations=1000` 是 **再训 1000 it**（rsl_rl 从 ckpt iter 累加），约 1249→2249。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_v6_contactpred_stumble_2k_g1_gatelatch` / CUDA 1 |
| 接自 | `2026-08-18_11-19-02_*_stumble_2k_g1` / `model_1249.pt` |
| run_name | `…_v6_contactpred_stumble_2k_g1_gatelatch` |
| 规模 | resume；4096 env；20s；+1000 iter |
| 权重 | 不变。`g_pred`：800it + EMA 40-streak + 200it ramp + close-streak 200 |
| launch log | `logs/launch/pecp_v6_contactpred_stumble_2k_g1_gatelatch_20260818.log` |

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=1000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_2k_g1_gatelatch \
  --logger=tensorboard \
  --resume \
  --load_run=2026-08-18_11-19-02_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_2k_g1 \
  --checkpoint=model_1249.pt \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

验收：`Loss/contact_pred_gate_latched` 约 40 it 后翻 1 且不再闪；`contact_pred_gate` 一次爬到 1；`foot_imagined_support` 到 −0.05～−0.15；KL 开门瞬间可抖但勿炸。

#### gatelatch 停训与 TB 结论（GPU1，2026-08-18 16:51）

用户确认接近 2k 可停。SIGINT `pecp_v6_contactpred_stumble_2k_g1_gatelatch`；进程退出，GPU1 空闲。停时 pane `Learning iteration 1946/2249`；TB 末步 **1947**。未写到 `model_1947`（save interval 250；下一次约 1998）。可用 ckpt：

- `model_1748.pt`（最晚）
- `model_1500.pt` / `model_1498.pt`

目录：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-18_14-52-25_*_g1_gatelatch`。对照 parent：`2026-08-18_11-19-02_*_stumble_2k_g1`（0–1312，gate 全程几乎 0）。

**Gate 机制：过关。**

| 事件 | iter | 值 |
|---|---:|---|
| resume 起点 | 1249 | `gate=0`，`latched=0`（ckpt 不存 gate state，符合设计） |
| latch | **1293** | `latched=1`（resume 后 44 it ≈ 40-streak） |
| ramp `gate≥0.5` | 1393 | 0.50 |
| ramp `gate≥0.99` | 1491 | 0.99 |
| 停训 | 1947 | `gate=1`，`latched=1` |
| `gate≥0.5` 翻转次数 | 1249–1947 | **1**（只开一次，未关） |

对照 parent 800–1312：`gate` 均值 0.01–0.03，`imagined≈−0.0003～−0.0006`（闪门，imagined 未进 PPO）。

**Imagined 量级：进 PPO，但仍偏弱。** 验收目标 −0.05～−0.15；gate=1 后实际约 **−0.023**（末 100 it −0.0231）。相对 parent 放大约 35×，相对 stance≈0.82 仍只约占 mix 的 **3%**。KL 开门不炸：全程 μ≈0.015。

gate=1 后窗（1800–1947）vs parent 末窗（1162–1312）：

| 标量 | parent 末 | gatelatch 末 |
|---|---:|---:|
| `contact_pred_gate` | 0.032 | **1.0** |
| `foot_imagined_support` | −0.0006 | **−0.023** |
| `foot_stumble` | −0.015 | −0.015 |
| `foot_stance_support` | 0.74 | 0.82 |
| `track_path_progress` | 0.41 | 0.45 |
| `track_path_short_safe` | 0.25 | 0.28 |
| `Curriculum/terrain_levels` | 2.41 | 2.86 |
| `Train/mean_episode_length` | 245 | 267 |
| `bad_orientation` | 0.33 | 0.29 |
| `Loss/kl` | 0.015 | 0.015 |
| `Loss/unsafe_recall` | 0.70 | 0.70 |
| `xy_median` | 0.054 | 0.053 |
| `rho_err` | 0.143 | 0.137 |
| `std/legs_mean` | 0.174 | 0.179 |

Predictor 质量在 latch 后仍过门槛（recall≈0.70＞0.50，xy≈5.3 cm≤6 cm，ρ_err≈0.14≤0.15），hysteresis 未关。Stumble 与 parent 几乎相同：sticky gate **没有**把 stumble 梯度做大。Resume 后 curriculum 从 ~0.6 重爬到 2.9（env 课程状态不在 ckpt）。

**断言：** sticky EMA latch 解决了「闪 gate / imagined 进不了 PPO」。它**没有**解决 imagined/stumble 量级不够。后续 8 路 reward sweep 的前提成立；不必再在 gatelatch 上续训。本 run 不做 `loco_seed42_v2`（2k gate 验证，非 Teacher 候选）。GPU1 空闲。

### Imagined 正奖励 + reward 超参 6×2k scratch（GPU0/2–6，2026-08-18）

`…_gatelatch` 健康窗（eplen≥50）在 gate≥0.5 后：stance≈+0.78、path≈+0.44、short-safe≈+0.26，而 imagined≈−0.0165、stumble≈−0.012。当前 imagined 是 `-0.5 g Σρ̃` 缺陷约束，虽已稳定开门，量级仍约占 reward mix 的 1%。

为隔离「约束 vs 正奖励」和有效量级，新增：

- `kind=deficiency`（默认）：`r=-0.5 g Σ_i ρ̃_i`
- `kind=support`：`r=0.5 g Σ_i 1swing_i（归档路径 `1-ρ_i`）`；显式 swing mask，stance 脚不能吃常数奖励

`kind=support` 只用于本批 Hydra override；V6 默认仍为 deficiency。单测 `tests/test_perceptive_sonic_contact_predictor.py`：**24 passed**。

共享设置：同 V6ContactPred task；scratch；4096 env；20s；v4 train lib 2048 motions；2000 iter；sticky EMA gate；path 1.6/2.8、stance 4.402，其余不动。GPU1 gatelatch 继续，GPU7 留空。

| GPU / tmux | run / 目录 | imagined | stumble | 假设 |
|---|---|---:|---:|---|
| 0 / `pecp_rw_ctrl_2k_g0` | `rw_ctrl_2k` / `15-43-10` | deficiency w3 | −2 | scratch + sticky gate control |
| 2 / `pecp_rw_imag_pos_2k_g2` | `rw_imag_pos_2k` / `15-43-34` | support w3 | −2 | 只改成正奖励 |
| 3 / `pecp_rw_imag_pos_w44_2k_g3` | `rw_imag_pos_w44_2k` / `15-43-59` | support w4.402 | −2 | 与 stance 同权 |
| 4 / `pecp_rw_imag_pen_w9_2k_g4` | `rw_imag_pen_w9_2k` / `15-44-25` | deficiency w9 | −2 | 原约束方向加重 3× |
| 5 / `pecp_rw_stumble_w8_2k_g5` | `rw_stumble_w8_2k` / `15-44-51` | deficiency w3 | −8 | 单独抬 stumble 梯度 |
| 6 / `pecp_rw_pack_pos_2k_g6` | `rw_pack_pos_2k` / `15-45-16` | support w4.402 | −6 | 正 imagined + stumble 同链打包 |

启动时错开 25s；六路均已进入 `Learning iteration`，GPU0/2–6 各约 28GB。启动日志：

- `logs/launch/pecp_rw_ctrl_2k_g0_20260818.log`
- `logs/launch/pecp_rw_imag_pos_2k_g2_20260818.log`
- `logs/launch/pecp_rw_imag_pos_w44_2k_g3_20260818.log`
- `logs/launch/pecp_rw_imag_pen_w9_2k_g4_20260818.log`
- `logs/launch/pecp_rw_stumble_w8_2k_g5_20260818.log`
- `logs/launch/pecp_rw_pack_pos_2k_g6_20260818.log`

验收：support 分支开门后 `Episode_Reward/foot_imagined_support` 应为正且健康窗均值≥0.3；w9 约束的 |imagined| 应≥0.04；KL≤0.03；加重 stumble 后该项勿掉到 −0.8。2k 先看 TB，不跑 loco。

### Action authority 四层诊断（V6，2026-08-18）

8 路 reward sweep 共享同一 action setup（`Δa` 29D、`residual_scale=1.0`、mag 0.01 / 腿 0.25）。Reward 差异小不能排除动作侧瓶颈。V6 关闭 V4B PhysX `sonic_cmd_foot_diagnostic`，改为零权重 `action_authority_diagnostic`（torch FK）。**正在跑的 run 需 resume/重启后才有新 tag。**

核心问题：当前 `Δa` 是否在危险 contact event 上产生足够、有效且可执行的 task-space authority。

\[
\Delta a \;\to\; \Delta q^{\mathrm{cmd}}_j=s_j\Delta a_j \;\to\; \Delta p^{\mathrm{cmd}}_{\mathrm{foot}} \;\to\; \text{actual motion}
\]

`s_j` 来自 live `JointPositionAction.scale`。看 `|s_j Δa_j|` 与 `s_j σ_j`（rad），不要只看 raw `|Δa|`。

TensorBoard：

| 层 | tag | 含义 |
|---|---|---|
| 静态 | `Authority/scale/{joint}`、`Authority/mag_weight/{joint}` | 每 run 写一次；对照 mag L2 物理单价 |
| L1 | `Event/auth/{hip,knee,ankle}/mu_delta_a_abs`、`sigma_delta_a`、`mu_sigma_ratio` | PPO mean / std / `\|μ\|/σ` |
| L2 | `Event/auth/{hip,knee,ankle}/delta_q_cmd_abs`、`sigma_q_rad`、`delta_q_mu_abs` | 有效 PD 修正（rad） |
| L3 | `Event/auth/delta_p_cmd_norm`、`delta_p_cmd_xy_norm`、`delta_p_cmd_z_abs` | TeacherCmd−SONICCmd 足端 3D（pelvis） |
| L4 | `Event/auth/{hip,knee,ankle}/pd_tracking_err`、`torque_sat_frac` | `|q_t−q|`、`\|τ\|/τ_limit` |
| PPO σ | `std/joint/{name}` | 全部 active 关节 |

分桶前缀（同一 metric 再出一份）：

- `Event/auth/swing/…`
- `Event/auth/pred_unsafe_z/…` / `Event/auth/safe_pred_z/…`（`z_unsafe>0`，与 PPO `unsafe_hat` 一致）
- `Event/auth/pred_unsafe_prob/…` / `Event/auth/safe_pred_prob/…`（`sigmoid(z)>0.5`）
- `Event/auth/easy_terrain/…` / `Event/auth/hard_terrain/…`（curriculum `u` 以 0.5 切）

关键比值（在 TB 上除，sim 内不做除法）：

\[
\frac{E[\|\Delta p^{\mathrm{cmd}}\mid \mathrm{pred\_unsafe\_z}]}{E[\|\Delta p^{\mathrm{cmd}}\mid \mathrm{safe\_pred\_z}]}
\]

读数：

- `\|μ\|\llσ` 长期 → mean 没学出来，先看 reward/obs
- raw `Δa` 不小但 `\|s_j Δa_j\|` 很小 → action scale / joint gain
- `Δq` 够大但 `Δp_cmd` 很小 → 修正方向低效
- `Δp_cmd` 够大但 PD tracking / 实际足端不动 → actuator/PD
- unsafe 时 `Δp_cmd` 明显变大但安全性不升 → authority 够，credit assignment 仍是主因
- unsafe/safe 比值 ≈ 1（如 1.5 cm vs 1.7 cm）→ 动作通道未针对危险 event 打开

代码：`mdp/action_authority_diagnostics.py`、`mdp/action_authority_diag_math.py`；单测 `tests/test_action_authority_diagnostics.py`。

### GPU1：SSR-exp authority（resume gatelatch，2026-08-18）

目的：测 GPU7 同款 imagined `ssr_exp` 的 task-space authority，配置刻意不同于 GPU7。

| | GPU7 `rw_imag_ssrexp_w006_2k` | GPU1 `ssrexp_w006_auth_g1` |
|---|---|---|
| imagined | `ssr_exp` w=0.06，`σ_f=0.0625` | 同 |
| stumble | −2 | 同 |
| 初始化 | scratch @iter 0 | resume gatelatch `model_1748`（predictor 已过门槛） |
| gate | 需等到 800+40+200 | `it≥800`，约 40-streak + 200 ramp 即可满开 |
| 诊断 | 旧 V4B PhysX `sonic_cmd_foot_diagnostic` | `action_authority_diagnostic`；V4B 已关 |
| 规模 | 2000 it | +2000 it → 1748→3748 |

`env.yaml` 已确认：`kind: ssr_exp`、`weight: 0.06`、`sonic_cmd_foot_diagnostic: null`、`action_authority_diagnostic` 在。启动后 `Learning iteration 1750/3748`；GPU1 ≈28 GiB。Resume 后门从 CLOSED 重 streak，故当前 `foot_imagined_support=0` 正常。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_ssrexp_w006_auth_g1` / CUDA 1 |
| 接自 | `2026-08-18_14-52-25_*_g1_gatelatch` / `model_1748.pt` |
| run | `2026-08-18_17-09-43_*_ssrexp_w006_auth_g1` |
| launch log | `logs/launch/pecp_ssrexp_w006_auth_g1_20260818.log` |

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=2000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssrexp_w006_auth_g1 \
  --logger=tensorboard \
  --resume \
  --load_run=2026-08-18_14-52-25_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_2k_g1_gatelatch \
  --checkpoint=model_1748.pt \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false \
  env.rewards.foot_imagined_support.weight=0.06 \
  env.rewards.foot_imagined_support.params.kind=ssr_exp \
  env.rewards.foot_imagined_support.params.sigma_f=0.0625
```

验收：`Event/auth/*` 从首 iter 就有；`Loss/contact_pred_gate_latched` 约 40 it 后翻 1；满开后看

`Event/auth/pred_unsafe_z/delta_p_cmd_norm` / `Event/auth/safe_pred_z/delta_p_cmd_norm`

以及 `Event/auth/{hip,knee,ankle}/delta_q_cmd_abs`。不要与 GPU7 的 Episode_Reward 曲线当同起点对照（scratch vs resume）。

#### 8 路 reward sweep @~1500（停训，2026-08-18 20:30）

读数方法：后台那两次 TB 解析没有新结果（一次卡在正在写入的 tfevents 上被中止，一次没解出 tensor 标量、全是空表）。横评已经以后来的快照解析为准，数字不用改。先拷贝 tfevents 再解析；标量是 tensor plugin。对齐窗口 **mean[1450,1550]**；单点 `@1500` 六条 scratch 同时 eplen 掉到 ~17，当毛刺不用。

SIGINT 七路 scratch（GPU0/2–7）。停时 tmux 约 1471–1619 / 2000；最晚 ckpt 均为 `model_999`。GPU1 auth 当时继续，后改 `ssr_phase` 时停在 `model_2747`。

| | G0 ctrl | G2 pos w3 | G3 pos w4.4 | G4 pen w9 | G5 stumble−8 | G6 pack | G7 SSR |
|---|---:|---:|---:|---:|---:|---:|---|
| imagined | −0.021 | +0.186 | +0.283 | −0.062 | −0.022 | +0.285 | +0.014 |
| stumble | −0.015 | −0.014 | −0.014 | −0.014 | −0.057 | −0.039 | −0.015 |
| terrain | 2.57 | 2.63 | 2.62 | 2.53 | 2.74 | 2.75 | 2.86 |
| eplen | 239 | 239 | 245 | 238 | 246 | 244 | 265 |
| KL | 0.015 | 0.015 | 0.015 | 0.015 | 0.014 | 0.015 | 0.015 |
| gate | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| gaps 进度比 | 1.14 | 1.11 | 1.10 | 1.13 | 1.11 | 1.11 | 1.13 |

Sticky gate 七条都过关（latch 839–977，满开 1038–1176）。拧权重只改了 Episode 记账：deficiency 3× → imagined 约 3× 更负；stumble 4× → 该项约 4× 更负。path / stance / gaps / mag / badori 黏在一起。G3/G6 正 imagined 贴 0.28，未稳过 0.3。**2k 也不够拆开；未跑 `loco_seed42_v2`。**

#### GPU1 auth 满开后（last50 @~2750）

| | 值 |
|---|---|
| latch / 满开 | 1787 / 1986，此后 gate=1 |
| imagined / stance Episode | 0.013 / 0.72 |
| `Reward/stance_actual_support` | 0.58 |
| stumble | −0.017 |
| swing \(\tilde\rho\) | 0.106 卡住 |
| terrain / eplen / KL / mag | 3.71 / 241 / 0.015 / 0.012 |
| \(\|\Delta p_{\mathrm{cmd}}\|\) / \(z\) | 9.7 cm / 3.0 cm |
| unsafe/safe \(\|\Delta p\|\) / \(z\) | 1.27 / 1.77 |
| hard/easy \(\|\Delta p\|\) / \(z\) | 1.01 / 1.04 |
| 膝 \(\|\mu\|/\sigma\) 全体 / unsafe | 1.53 / 3.50 |

Δa 有均值、危险摆动会多抬；**难地形没有更大残差**。

**TB 上 imagined 0.01 vs stance 0.8 不是几何差 80 倍。** 论文式 (3) 是一项 \(r^f\)（stance \(\rho(p_{\mathrm{now}})\) + swing \(E_q[\rho]\)，\(w_f=0.25\)）。GPU1 实际两项并列：stance w=4.402，imagined `ssr_exp` w=0.06（73×）。`ssr_swing_rho_tilde` 把 stance 脚置 0；`ssr_exp` 双支撑时 \(\exp(0)=1\)。反推逐步均值 stance≈0.65、`ssr_exp`≈0.87，同量级。`Episode_Reward ≈ w·μ·(eplen/1000)`：0.06×0.87×0.241≈0.013。imagined 在 PPO 里约是 stance 的 1.4%，\(\tilde\rho\) 不会降。

#### V6 对齐论文一项 \(r^f\)（2026-08-18）

\[
\tilde\rho_i = c_i\,\rho(p^{\mathrm{now}})+(1-c_i)\,g_{\mathrm{pred}} E_q[\rho],\quad
r^f=\exp\bigl(-(\sum\tilde\rho)^2/\sigma_f\bigr)
\]

- \(c_i=1\)：足扫 world-Z 缺陷（与 TD \(\rho^*\) 同一套）。
- \(c_i=0\)：两层想象 \(\rho\)；`g_pred=0` 时 swing 支为 0，stance 仍进 \(r^f\)（整项不再乘 gate）。
- `foot_imagined_support`：`kind=ssr_phase`，**w=3.2**（见下节 ckpt 标定）。`g_pred` 只乘 swing \(\rho\)；双摆且门关时 \(r^f=0\)（禁止 \(\sum\tilde\rho=0\to\exp(0)=1\)）。
- `foot_stance_support`：**1e-6**，只给课程 / `foot_stance_support_gate`。
- 单测 `tests/test_perceptive_sonic_contact_predictor.py`：**29 passed**。

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=2000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssr_phase_w24_g1 \
  --logger=tensorboard \
  --resume \
  --load_run=2026-08-18_17-09-43_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssrexp_w006_auth_g1 \
  --checkpoint=model_2747.pt \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

验收：`env.yaml` `kind: ssr_phase`、imagined w=3.2、stance w=1e-6；`Event/contact_pred_rho_stance` / `rho_swing` 都有；开门后 `Episode_Reward/foot_imagined_support` 落在 0.3–0.7（目标 ~0.5，与 path 同量级）；KL≤0.03。

#### `g_pred` 只开 swing + GPU1 ckpt 重标定（2026-08-18 21:00）

w=2.4 是用旧 `ssr_exp` \(\mu\approx0.87\) 反推的，不能当合并公式的权重。停 `ssr_phase_w24_g1`（resume 后 ~2766，gate 仍关，未写出新 ckpt）。

`model_2747` 在合并公式下的实测（resume 后 20 it，**gate=0**，因此只有 stance 支）：

| | 值 |
|---|---|
| `Episode_Reward/foot_imagined_support` @ w=2.4 | 0.50–0.51 |
| 反推 \(\mu_{\mathrm{closed}}\) | \(\approx 0.81\)（eplen 仍在从 reset 爬） |
| `Event/contact_pred_rho_stance` / `rho_swing` | 0.071 / 0.088 |
| `Event/contact_pred_rho_tilde` | 0.052（\(c\cdot\rho_{\mathrm{now}}\)，swing 已乘 0） |
| `Reward/stance_actual_contact_gate` | 0.96 |
| auth last50 eplen（满开工作点） | 241 |

\(\sigma_f=0.0625\) **没有**被 stance \(\rho\) 打饱和（scanner 缺陷 0.07，不是 \(1-0.58\)）。门关时 Episode≈0.5 是 stance 支；开门后 swing \(\rho\) 进 \(\sum\tilde\rho\)，\(\mu\) 会掉。用 \(\mu_{\mathrm{closed}}\approx0.81\)、约 4% 无支撑步、开门后 \(\Delta\sum\approx n_{\mathrm{swing}}\rho_{\mathrm{swing}}\) 估 \(\mu_{\mathrm{open}}\approx0.66\)：

\[
w=\frac{0.5}{0.66\times 0.241}\approx 3.15 \;\to\; \mathbf{3.2}
\]

门控：\(\rho_{\mathrm{swing}}=g_{\mathrm{pred}} E_q[\rho]\)；门关且双摆时 \(r^f=0\)，stance 仍计分。

```bash
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred \
  --num_envs=4096 --max_iterations=10000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssr_phase_w32_10k_g1 \
  --logger=tensorboard \
  --resume \
  --load_run=2026-08-18_17-09-43_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssrexp_w006_auth_g1 \
  --checkpoint=model_2747.pt \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

验收：`env.yaml` imagined **w=3.2**、`kind: ssr_phase`；resume 后 `Event/contact_pred_gate=0` 时 imagined Episode 应 ≈ \(3.2/2.4\times 0.50\approx 0.67\)（纯 stance）；latch 满开后落到 **~0.5**；`rho_swing` 进 \(r^f\) 前后 `rho_tilde` 应升高。KL≤0.03。短跑 2k 已停；**2026-08-18 21:37** 同 ckpt 重开再训 **10000 it**（约 2747→12747），与 GPU0 分组 GAE 对齐。

#### GPU0 对照：落脚组单独 critic + 组分 GAE（2026-08-18 21:20）

效仿 SSR 把 \(r^f\) 从总回报里拆出来估 value，**不是**把 \(\rho\) 预测塞进 critic。两组：

- task：\(r - r^f\)，原 `critic` MLP（从 `model_2747` 加载）
- foothold：`foot_imagined_support`（env 单位 = `_step_reward * dt`），新 `foothold_critic` MLP，同结构随机初始化

\[
A=\mathrm{normalize}(A_{\mathrm{task}}+A_{\mathrm{foothold}})
\]

GAE 对 \((r,V)\) 线性，所以若单 critic 已完美拟合总和，\(A\) 应相同；分开的意义是 \(V_f\) 专门拟合 \(r^f\)。value loss 两头 clipped MSE 再平均（共享 `value_loss_coef=1.0`，有效各 0.5）。timeout 按组 bootstrap。其余与 GPU1 `ssr_phase_w32_g1` 一致：同一 env、w=3.2、`ssr_phase`、v4 lib 2048、resume `model_2747`。**再训 10000 it**（约 2747→12747）。新头导致 optimizer state 对不上，resume 会 WARN 后只加载权重（预期）。

单测 `tests/test_perceptive_sonic_grouped_gae.py`：GAE 可加性 + 双 MLP。

```bash
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV6ContactPred-GroupedGAE \
  --num_envs=4096 --max_iterations=10000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssr_phase_w32_groupedgae_10k_g0 \
  --logger=tensorboard \
  --resume \
  --load_run=2026-08-18_17-09-43_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v6_contactpred_stumble_ssrexp_w006_auth_g1 \
  --checkpoint=model_2747.pt \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

验收：`params/agent.yaml` `class_name: PerceptiveSonicTeacherGroupedGAEPPO`、`enable_foothold_critic: true`；TB 有 `Loss/adv_foothold_std`、`Loss/ret_foothold_mean`；env 与 GPU1 相同（imagined w=3.2）。对照 GPU1 单 critic：满开后 terrain / gaps / \(\rho_{\mathrm{swing}}\)。KL≤0.03。

日志清理（2026-08-18 21:42）：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/` 删掉 08-18 已结案 sweep / 闪 gate / 短跑重开目录（约 11GB）。留下 auth `17-09-43`（`model_2747` resume 源）以及正在训的 `21-36-03` groupedgae 10k 与 `21-38-39` w32 10k。

### 10k 中期 TB 对照（2026-08-19，未停训）

CSV：各 run 目录 `tb_export/tb_scalars_stride10_trainstep.csv`（stride 10，`--start/end-step-tag Curriculum/terrain_levels`，2750–6740）。覆盖 GPU0 7459 / GPU1 7455 个标量；core 474 里严格 0 的只有 `action_authority_diagnostic`、`token_change_rate`、`contact_pred_gate_fail_streak`。Family/Terrain/Topology 分桶 6983 列均非严格 0。last50 = 末 5 个 stride-10 点。两条仍在训（目标 ~12747），**不要停**。未跑 `loco_seed42_v2`。

门：latch **2790**、满开 **2990**（resume 后 ~40+200，符合 CLOSED 重 streak）。

对照 auth last50 @~2750（`ssr_exp` w=0.06，未合并）：

| | auth@2750 | GPU0 grouped GAE @~6740 | GPU1 单 critic @~6740 |
|---|---:|---:|---:|
| terrain | 3.71 | **4.81** | **4.88** |
| eplen | 241 | 273 | 256 |
| imagined Episode | 0.013 | **0.633** | **0.624** |
| \(\rho_{\mathrm{swing}}\) | 0.106 卡住 | **0.112** | **0.108** |
| path Episode | — | 0.477 | 0.474 |
| KL / LR | 0.015 / — | 0.031 / **5e-6** | **0.045** / **5e-6** |
| mag | 0.012 | 0.019 | 0.018 |
| value loss | — | **0.40** | **0.85** |
| \(\\|\Delta p_{\mathrm{cmd}}\\|\) | 9.7 cm | 11.6 cm | 11.3 cm |
| unsafe/safe \(\\|\Delta p\\|\) | 1.27 | 1.26 | 1.29 |
| hard/easy \(\\|\Delta p\\|\) | 1.01 | 1.04 | 1.03 |
| 膝 \(\\|\mu\\|/\sigma\) 全体 / unsafe | 1.53 / 3.50 | 1.83 / 4.44 | 1.70 / 4.29 |
| stance support | 0.58 | 0.57 | 0.57 |

**验收对照计划：** 满开后 imagined 目标 ~0.5；实测 ~0.63 是 eplen 241→~270 把 Episode 抬上去（\(\mu_{\mathrm{open}}\approx 0.72\)，标定估 0.66）。`rho_tilde` 门关 0.051 → 满开 0.087，swing 支确实进了 \(\sum\tilde\rho\)。KL≤0.03：**GPU1 未过**，GPU0 贴边。\(\rho_{\mathrm{swing}}\) **没有降**。

**平台怎么拆：** 课程不是死平台（terrain 越过旧 4.3–4.4，mid→late 仍 +9%/+16%）。几何是平台：\(\rho_{\mathrm{swing}}\) 自 resume 起就在 0.11。KL 仍在涨，满开后 73%/80% 的 iter LR 贴 5e-6 → §7.2 后期学停。eplen/reward 每 ~250 it 塌一次是 ckpt 行伪影。

**分组 GAE：** 只拉开 critic（value 0.40 vs 0.85，KL 0.031 vs 0.045）。terrain / path / imagined / \(\rho_{\mathrm{swing}}\) / gaps·inverse 进度比 **没有行为差**。`ret_foothold_mean≈4.52` 说明新头在拟合 \(r^f\)，但 advantage 拆开没有变成更好的落脚。与 08-07「瓶颈不在网络」一致：**不要把 grouped GAE 当默认主线**。

**分桶 TB（非 loco 评测）：** gaps 进度比 1.10/1.12；inverse 1.04/1.07。rough 最差（\(\rho_{\mathrm{swing}}\approx 0.28\)，stance support ≈0.40）。TB 进度比 ≠ 难桶 success。

下一步（目标模式，两条 10k **先跑完/先看 KL 是否继续爆**）：失败链是「\(r^f\) 已经进 PPO 总和，但摆动缺陷不降 + LR 地板」。下一刀不是再加 critic / 再拧 imagined 权重。Phase A 已表明当前 \(r^f\) 几乎不是 action-shaping（见下节）；**不要**把 Phase A 当成 temporal mismatch 终审。未做分桶评测前不要用 terrain 4.8 当 Teacher 成品。

### Phase A：predictor 对单步 Δa 的静态敏感性（2026-08-19）

脚本：现入口 `scripts/perceptive_sonic/audit_v6_diagnostics.py --mode predictor`（当时独立脚本 `audit_predictor_action_sensitivity.py`，已合并）。GPU2，不停 10k。Ckpt：GPU1 `21-38-39` **`model_7000.pt`**。Teacher residual→joint wrap + packed 1112-D；只改最后一帧 Δa。Mask 由 baseline 冻结：`swing ∩ pred_unsafe_z ∩ hard`。地形钉在行 6–9（`terrain_u` 均值 0.69）。400 帧。扰动 = policy \(\mu\pm k\sigma\)（\(k\in\{0.5,1,2\}\)）+ 腿部 \(\mathcal N(\mu,\mathrm{diag}(\sigma^2))\)；几何对每个 \(k\) 重算 \((\mu,\sigma)\to E_q[\rho]\)。`g_pred` 强制 1。产物：`artifacts/predictor_action_sensitivity/2026-08-18_21-38-39_*_model_7000/{summary.json,frames.csv}`。

**第一行：** \(R_\rho=V_{\mathrm{action}}/V_{\mathrm{state}}=0.019\)，\(R_{r^f}=0.014\)。reward 方差约 **98% 来自 state**，几乎不区分同一危险状态下哪个 action 更好。

| 量 | 值 | 口径 |
|---|---:|---|
| \(S_\mu\) | **0.066**（unidentifiable） | median \(\mathrm{Std}_k[\mu]/5.5\,\mathrm{cm}\) |
| \(S_\rho\) | **0.046**（unidentifiable） | median \(\mathrm{Std}_k[\rho]/0.14\) |
| median \(\mathrm{Std}_k[\mu]\) | **0.36 cm** | ipsi Gauss \(K=32\) |
| median \(\mathrm{Std}_k[\rho_{\mathrm{swing}}]\) | 0.0065 | 同上 |
| \(\Delta\mu\) @ ipsi \(\pm1\sigma\) | median **0.26 cm**（p90 0.51 cm） | |
| \(\Delta\mu\) @ ipsi \(\pm2\sigma\) | median **0.52 cm**（p90 1.1 cm） | |
| \(\Delta\rho_{\mathrm{swing}}\) @ \(\pm1\sigma\) | median **0.002** | |
| ipsilateral SVD \(\sigma_1,\sigma_2\) | 0.017 / 0.0069 | \(\sigma_2/\sigma_1=0.39\) |
| \(\sigma_1^{\mathrm{ipsi}}/\sigma_1^{\mathrm{contra}}\) | **1.17** | 几乎无同侧结构 |
| policy \(\sigma\)（左腿 6D） | 0.18–0.22 | \(\Delta q\approx s_j\sigma_j\)，\(s_j\approx1\)、\(\lambda=1\) |

Policy 自己 \(\pm1\sigma\) 已是 ~0.2 rad 的真实探索幅度，预测落点中位只动 **2.6 mm**，远小于 predictor XY 误差 5.5 cm。同侧 Jacobian 并不明显大于对侧 → packed \(\Delta a_t\) 更像被当成噪声，主依赖 state / terrain / motion。

**Phase A 结论（只到这一层）：** 当前 imagined \(r^f\) 是 **state-risk estimator**，不是可辨识的 action-shaping signal。「Predictor 对当前 action 不敏感」成立。这 **不能** 证伪「单步 Δa vs 真实 ~300 ms touchdown 的 temporal credit mismatch」——那是 Phase B（只改一拍、其后 \(\pi_{\mathrm{mean}}\) 跑到真实 TD）。2×2 上半行：predictor 低；物理列未测。

两条 10k **继续跑**。不改 w、不加 grouped-advantage 权重、不实装 event-latent，等 Phase B 或你下令。

### Phase B：真实 TD 位移对 hold 时域 \(H\) 的敏感性（2026-08-19，95 帧 salvage）

> **不作断言 / 不作标准。** 下列数字不用于路线决策。当前主诊断改为 batched eval（`loco_seed42_v2`）上的逐集 **Δa 序列一致性**。

脚本：当时 `audit_physical_action_horizon.py`，**代码已删除**（salvage / 不作断言）。GPU2，不停 10k。Ckpt：同族 GPU1 `21-38-39` **`model_7246.pt`**（Phase A 用 `model_7000`）。扰动 = 同侧 6D unit-Mahalanobis \(\delta=k(\sigma\odot v)\)，\(k\in\{1,2\}\)，\(\pm\)；**事件级常值 \(\delta\)**（不是冻 \(\mu_t\)）。\(H\in\{1,3,5,10\}\) = 20/60/100/200 ms。三支：B1 全闭环（\(h<H\) 时 \(\Delta a=\mu_h+\delta\)，其后 \(\pi_{\mathrm{mean}}\)）；B2 residual replay + SONIC 在线；B3 开环关节目标 replay。产物：`artifacts/predictor_action_sensitivity/…_model_7246_phaseB/{horizon.csv,summary.json}`。

**采集事故：** 第 96 个 snapshot 在 `env.step` → `foot_imagined_support_reward` / `_backfill_first_contact` 触发 `torch.OutOfMemoryError`，随后 `simulation_app.close()` 挂死。从活进程 GC 捞回 **95 个 snapshot、4560 行 CF**（95×48）。Identity 在主循环前已跑完（16 帧）。**按这 95 帧诊断，不重跑第 96 帧。**

**Identity（16 帧，14 paired）：** median \(|\Delta p_{xy}|=2.77\,\mathrm{mm}\)（≤3 mm 过），p90 \(=27.6\,\mathrm{mm}\)（≤8 mm 不过），median \(\Delta t=0\)。中位可复现，尾部不可。噪声地板 ~3 mm，与 Phase A \(\Delta\mu\) 同量级。下文中位效应 **相对 3 mm** 可读；**不要按 mm 精度做路线决策**，看分支形态。

**第一行（k=1，paired TD，约 310–316 / 380 ≈ 82%）：** 单步开环几乎不挪 TD；把 \(\delta\) 钉住 ~100 ms 才到厘米级，且饱和在 **~1.4 cm**，不是 3–5 cm。

| \(H\) | ms | B1 中位 \(\Delta p_{xy}\) | B2 | B3 | \(C=G_{B1}/G_{B3}\) |
|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 0.93 cm | 0.83 cm | **0.30 cm**（≈ identity 中位） | **3.15** |
| 3 | 60 | 1.27 cm | 0.99 cm | 0.70 cm | 1.81 |
| 5 | 100 | 1.18 cm | 1.20 cm | 1.20 cm | 0.98 |
| 10 | 200 | 1.31 cm | 1.44 cm | 1.40 cm | 0.93 |

剔除 restore 时已接触（`early_contact`）后形态不变：B3 H=1 **0.33 cm**，H=10 **1.55 cm**；H≥5 三支仍贴在 1.3–1.6 cm。k=2 并不倍增（B3 H=10 中位 2.08 cm），物理增益饱和。

对照量：\(|\delta a|_{k=1}\) 中位 **0.201**；Phase A \(\Delta\mu\) 2.58 mm → \(G_{\mathrm{pred}}\approx 0.013\)。\(G_{\mathrm{phys}}\)（B1，k=1）：H=1 **0.046**，H=10 **0.065**（约 3.6–5× predictor）。基线 paired TD 83%；would-be hard_fail 27%；无 TD 17%；restore 时已接触 9.5%。

**读图（相对原 2×2 / pattern A–C）：**

1. **不是 pattern C。** H=1 不是 3–5 cm。不要把「predictor 漏了厘米级动作因果」当成第一刀去重训 predictor。Phase A 的「\(r^f\)≈state-risk」仍成立；predictor 相对物理 **低估 ~3–5×**，但物理本身对 1σ 同侧 6D 也只有 ~1.4 cm，远小于 predictor XY 误差 5.5 cm。
2. **时域错配成立，但是「单步没有开环杠杆」，不是「钉住 200 ms 就能挪 5 cm」。** B3 在 H=1 与 restore 噪声不可分；要到 H=5（100 ms）才与闭环会合。PPO 把 TD 处 \(r^f\) 记到 20 ms 的 \(a_t\) 上， identifiability 差。这支持 **事件级 / 持续 \(\delta\)**，**不支持**再拧 \(r^f\) 权重或加 grouped-advantage \(w\)。
3. **不是「闭环把校正拧回去」。** 长 \(H\) 上 B1≈B2≈B3（\(C\approx 1\)）。短 \(H\) 上 \(C(1)>1\)：踢一拍之后 \(\pi_{\mathrm{mean}}\) **放大** 偏移，而不是拉回原落点。SONIC / residual 反馈 **不是** 1σ 挪不动脚的主因。上限来自 **0.20 rad L2 的 6D 残差在 200 ms 内只能买 ~1.4 cm TD XY**。
4. **2×2 填格：** predictor 列 = **低**（Phase A）。物理列 = **单步开环 ≈ 零；持续 100–200 ms ≈ 中低（1.3–1.5 cm 中位，p90 仍可到 5–6 cm）**。Identity p90 未过，物理列是形态结论，不是毫米终审。

**Phase B 段落保留为实验记录，不作为结论。** Δa 序列一致性已跑完：排除「太抖、自己抵消」。下一步是 **SONIC–Residual Tug**（沿当前 residual 推一步，看 frozen SONIC 是否回拉）。

两条 10k **继续跑**。不改 w、不加 grouped-advantage 权重、不实装 \(z_f\)，除非你下令。

### Δa 序列一致性（2026-08-19，已排除「自己抖掉」）

batched eval：`v4_test_seed42` + grouped GAE `model_9000`，`eval_teacher_general.py --delta_a_consistency`。只读 `mean_seq_*`。\(C_1^{\mathrm{ipsi}}=0.88\)（中位 0.89），\(R_{\mathrm{coherence}}=0.76\)。**不是**时间上自相抵消。`unsafe_frac=1` **整组作废**（predictor stash 缺失）。独立 `audit_delta_a_sequence_consistency.py` 已删，避免和第二路径重复。

### SONIC–Residual Tug Audit（2026-08-19，诊断完）

协议：同一 \(s_t\)，baseline \(a^B=a_S+\Delta a\)，CF \(a^{CF}=a_S+\Delta a+\varepsilon\hat\Delta a\)，物理一步后 \(\delta a_S=a_{S,t+1}^{CF}-a_{S,t+1}^{B}\)，\(k_{\mathrm{restore}}=-(\delta a_S\cdot\delta a_R)/\|\delta a_R\|^2\)，\(C_{\mathrm{restore}}=\cos(\delta a_S,-\delta a_R)\)。飞行段 50 Hz 累计 \(K_{\mathrm{event}}\)、腿部 FK 的 \(K_{\mathrm{foot}}\)。

脚本：现入口 `scripts/perceptive_sonic/audit_v6_diagnostics.py --mode tug`。GPU2。Ckpt：g0 **`model_9000.pt`**。v4 test；gaps + inverse_pyramid_stairs、level 6–9。64 env，ε=0.05。401 个飞行事件。Identity：median \(|\delta a_S|=1.3\times10^{-6}\)，过。不用 unsafe 分桶。产物：`artifacts/predictor_action_sensitivity/…_model_9000_sonic_residual_tug/{summary.json,events.csv}`。

| 桶 | n | \(C_{\mathrm{restore}}\) 中位 | \(K_{\mathrm{event}}\) 中位 | \(K_{\mathrm{foot}}\) 中位 | \(C>0.7\) 占比 | \(K_{\mathrm{foot}}\in[0.4,0.8]\) |
|---|---:|---:|---:|---:|---:|---:|
| all | 401 | **−0.44** | **−0.20** | **−0.011** | **0** | 1.5% |
| gaps | 175 | −0.46 | −0.21 | **+0.005** | 0 | 1.7% |
| inverse stairs | 226 | −0.42 | −0.20 | **−0.013** | 0 | 1.3% |

\(K_{\mathrm{foot}}\) 约一半事件 \(|K|<0.1\)（overall 53%）。p90 也只有 ~0.18，到不了 0.4–0.8 那档。

**结论：** 预注册的 restoring 形态 **没有出现**（需要 \(C_{\mathrm{restore}}>0.7\) 且 \(K_{\mathrm{foot}}=0.4\sim0.8\)）。关节空间里 \(C_{\mathrm{restore}}<0\)、\(K_{\mathrm{event}}<0\)：下一拍 SONIC 更像顺着 \(\varepsilon\hat\Delta a\) 走，而不是反向拉回。脚空间 \(K_{\mathrm{foot}}\approx 0\)。此结论只覆盖「frozen SONIC 会不会把残差扰动拉回去」，**不**覆盖「Δa 能否改真实落点」。

### Flat frozen-SONIC swing IK tug（2026-08-20，Protocol B，诊断完）

**动机：** Teacher residual tug 沿**已学** \(\hat\Delta a\) 推一步；难地形 + Teacher ckpt 混入了 perceptive 行为。需要更干净的 SONIC-only 对照：平地、`residual_scale=0`、摆动期用 **与 Teacher 同构的 additive residual**（\(a_{\mathrm{exec}}=a_S+\Delta q_{\mathrm{IK}}/\mathrm{scale}\)，不是 IK 覆盖 \(a_S\)），看 frozen SONIC 下一拍是否沿 **反方向** 回拉。

**协议 B（同状态 counterfactual）：** snapshot → CF 一步（\(a^{CF}=a_S+\Delta q/\mathrm{scale}\)）→ restore → baseline 一步（\(a^B=a_S\)）→ \(\delta a_S=a_{S,t+1}^{CF}-a_{S,t+1}^{B}\)，\(C_{\mathrm{restore}}=\cos(\delta a_S,-\Delta a_R)\)。IK 目标 **\(p_{\mathrm{tgt}}=\mathrm{FK}(q(a_S))+\Delta p(u)\)**（不用 motion ref 足位）；\(\Delta p(u)\) 由 v4 contact sidecar 的 \(u\in[\mathrm{lo},\mathrm{td})\) 调度（0→0.3 平、~0.65 峰 xz=10 cm、TD 时 z→0）。事件开闭跟 **sidecar `in_flight`**，不用物理 lift/TD。Identity：\(\Delta q=0\) 跳过 IK，每步 1 env，hard-fail 不计。

脚本：`scripts/perceptive_sonic/audit_v6_diagnostics.py --mode flat_ik_tug`（`v6_audit_sonic_flat_ik_tug.py`）。`frozen_sonic_play` cfg + v4 **test** lib。256 env，`max_events=2000`，~step 300 攒满 events 后停 CF probe（`--stop-after-events-capped`，避免 256 env 长时间 baseline OOM）。正式跑在 step ~450 baseline forward OOM，**2000 events 已落盘**；`summary.json` 由 `events.csv` 离线汇总。

```bash
export CUDA_VISIBLE_DEVICES=3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/test
python scripts/perceptive_sonic/audit_v6_diagnostics.py --mode flat_ik_tug --headless \
  --num_envs 256 --steps 1500 --max_events 2000 --max_num_load_motions 256 \
  --peak_x 0.10 --peak_z 0.10 --seed 42 \
  --out_dir artifacts/predictor_action_sensitivity/sonic_flat_ik_tug_formal_256x1500_g3
```

产物：`artifacts/predictor_action_sensitivity/sonic_flat_ik_tug_formal_256x1500_g3/{summary.json,events.csv}`。短跑对照：`…/sonic_flat_ik_tug_smoke_256x500_fix4b/`（400 events，与 formal 中位一致）。

| 量 | formal（n=2000） | 短跑 fix4b（n=400） | 对照 tug（Teacher ε，n=401） |
|---|---:|---:|---:|
| \(C_{\mathrm{restore}}\) 中位 | **−0.688** | −0.682 | −0.44 |
| \(C_{\mathrm{restore,leg}}\) 中位 | **−0.748** | −0.742 | — |
| \(C_{\mathrm{restore,pooled}}\) 中位 | −0.807 | −0.781 | — |
| \(K_{\mathrm{event}}\) 中位 | −0.245 | −0.239 | −0.20 |
| \(K_{\mathrm{foot}}\) 中位 | −0.055 | −0.047 | −0.01 |
| \(\|\Delta a_R\|\) 中位 | 1.10 | 1.11 | （ε 口径不同） |
| \(u_{\mathrm{mean}}\) 中位 | 0.641 | 0.643 | — |
| IK ok 中位 | 1.0 | 1.0 | — |
| \(C>0.7\) 占比 | **0** | 0 | 0 |
| Identity median \(\|\delta a_S\|\) | 2.9×10⁻⁴ | 2.9×10⁻⁴ | 1.3×10⁻⁶（tug，Teacher env） |
| Identity p90 | 1.28×10⁻² | 1.28×10⁻² | — |
| SNR（identity / \(\|\Delta a_R\|\)） | ~2.6×10⁻⁴ | ~2.6×10⁻⁴ | — |

**两层指标（Isaac PD：\(\tau=K_p(q_{\mathrm{tgt}}-q)-K_d\dot q\)，\(q̇_{\mathrm{des}}\equiv0\)）：**

| 层 | 量 | 读什么 |
|---|---|---|
| A. action target | \(C_{\mathrm{restore}}=\cos(\delta a_S,-\Delta a_R)\) | SONIC **joint target** 是否反向抵消 residual |
| B. PD error | \(\delta e_{\mathrm{PD}}=s_a\odot\delta a_S-\delta q\)；\(C_{\mathrm{pd}},K_{\mathrm{pd}}\) | 下一拍 **位置误差** 是否相对 \(\Delta q_{\mathrm{IK}}\) 反向 |
| B′. torque 分拆 | \(\delta\tau_p=K_p\delta e\)，\(\delta\tau_d=-K_d\delta\dot q\)；\(C_{\tau,p},C_{\tau,d}\) | 位置项 vs 阻尼项；合计 \(C_\tau\) **不得**单独当 setpoint restoring |
| C. foot-target proxy | \(\delta e_f=\delta(p_{\mathrm{tgt}}-p_{\mathrm{act}})\) | 足端 **几何误差**（不是 Cartesian wrench） |

**v2 + \(K_p/K_d\) 分拆（2026-08-20，n=200，identity 过）：** 产物 `…/sonic_flat_ik_tug_v2split_128x120_g3/`（与 v2smoke 同 seed，action 层数字相同）。预注册形态 \(C_{\mathrm{restore}}<0\) 且 \(C_{\mathrm{pd}}>0.7\) **没有出现**。

| 量 | 中位 | p10 / p90 | \(C>0.7\) |
|---|---:|---|---:|
| \(C_{\mathrm{restore}}\) | **−0.68** | −0.80 / −0.42 | **0** |
| \(K_{\mathrm{event}}\) | −0.24 | −0.31 / −0.15 | — |
| \(C_{\mathrm{pd}}\) | **−0.24** | −0.49 / +0.08 | **0** |
| \(C_{\tau,p}\)（\(K_p\delta e\)） | **−0.34** | −0.62 / +0.08 | **0** |
| \(C_{\tau,d}\)（\(-K_d\delta\dot q\)） | **+0.91** | 0.87 / 0.94 | **99.5%** |
| \(C_\tau\)（合计） | +0.88 | 0.80 / 0.91 | 97.5% |
| \(K_{\tau,p}\) / \(K_{\tau,d}\) | −5.0 / **+56** | — | \(\|K_{\tau,p}\|/\|K_{\tau,d}\|\) 中位 **0.11** |
| \(C_{\mathrm{foot,pd}}\) | +0.17 | −0.50 / +0.52 | — |

**结论（A 与 B 均可写）：**

1. **Action 层不对消。** v1 formal n=2000：\(C_{\mathrm{restore}}\) 中位 **−0.69**（leg −0.75），\(C>0.7\) 为 0；v2 n=200 同号。下一拍 \(a_S\) 约 **同向跟 24%**（\(K_{\mathrm{event}}\approx-0.24\)）。Teacher tug（\(C\approx-0.44\)）同符号。**不要**假设 frozen SONIC 会在 \(a_S\) 层把 residual 拧回去。
2. **位置闭环也不是 restoring。** \(C_{\mathrm{pd}}\approx-0.24\)，\(C_{\tau,p}\approx-0.34\)（86% 事件 \(<0\)）。「target 跟一点、位置误差仍大回拉」**不成立**。
3. **合计 \(C_\tau\approx0.88\) = 阻尼，不是 setpoint 弹簧。** \(C_{\tau,d}\) 中位 +0.91（99.5% \(>0.7\)），\(|K_{\tau,d}|\approx9\times|K_{\tau,p}|\)。这是一拍 CF 把关节加速后 \(-K_d\delta\dot q\) 阻尼这笔速度；**即使 SONIC 完全不改 \(a_S\) 也会有类似项**。不得把 \(C_\tau\) 写成「SONIC+PD 有显著 restoring stiffness」。
4. 足端 proxy \(C_{\mathrm{foot,pd}}\approx0.17\) 弱且散，**不是** Cartesian wrench，不支撑 task-space 回拉。

本条 **不** 等于 Δa 学不出落脚，**不** 等于 task-space overlay（已否决），**不** 等于真实多步 TD 会被 SONIC 拧回。工程注：256 env × ~300 CF probe 占满 48 GB；events 满必须停 probe 并退出。

### V6 诊断阶段结论（2026-08-19，2026-08-20 收紧 flat IK tug v2）

核对过协议与训练方式后，下列三条可写进阶段结论。依据是 **Phase A**、**Δa 序列一致性**、**SONIC–residual tug**、**flat frozen-SONIC swing IK tug Protocol B（v1 action + v2 PD 分拆）**。下列实验 **不得** 支撑本段：**Phase B**（salvage、不作断言）、**task-space hold/servo**（外加 +5 cm intent ≠ 学到的残差会跟 intent，已否决）。

**1. Predictor / imagined \(r^f\) 对当前 \(\delta a\) 几乎不敏感，更像用当前状态做风险预测。**

训练里 contact predictor 是独立 MLP（不回传到 actor），NLL 监督真实 TD；PPO 用的 \(r^f\) 是预测 \(\mu\) 附近的几何 \(E_q[\rho]\)，不是 \(\rho\) 头本身。Packed 输入含 5 帧 \(\Delta a\)，Phase A 只改**当前帧** \(\Delta a\)（这正是单步 PPO credit 问的那一刀）。GPU1 `model_7000`：\(R_\rho=0.019\)、\(R_{r^f}=0.014\)，\(\pm1\sigma\) 同侧探索下 \(\Delta\mu\) 中位 2.6 mm（远小于 XY 误差 5.5 cm），\(S_\mu=0.066\) unidentifiable。同侧 Jacobian 也不明显大于对侧。因此当前 \(r^f\) **不能**当成「同一危险状态下哪个 \(\Delta a\) 更好」的 action-shaping。它仍可以是 **state-risk**（地形/姿态/接触），Phase A **没有**说 predictor 对状态没用。本条 **没有**判定时域 credit（那是已作废的 Phase B）。

**2. 策略残差有时序一致性，不是飞行段里自己抖掉。**

batched eval `v4_test_seed42` + GPU0 grouped GAE `model_9000`：飞行段同侧 \(\Delta a\) 的 \(C_1^{\mathrm{ipsi}}=0.88\)（中位 0.89），指令层 \(\Delta p_{\mathrm{cmd}}=\mathrm{FK}(a_S+\Delta a)-\mathrm{FK}(a_S)\) 的 \(R_{\mathrm{coherence}}=0.76\)。相邻 20 ms 残差同向、指令路径不自相抵消。口径停在 **关节残差序列 + 指令层 \(\Delta p_{\mathrm{cmd}}\)**。足部跟踪约束本来就松，本条 **不等于** 真实 TD 跟着这条残差走，也不等于落脚已经对。`unsafe_frac=1` 仍作废（predictor stash 缺失），一致性数字用 overall，不按 unsafe 分桶。

**3. Frozen SONIC 既不会在 action 层反向抵消 residual，也不会用下一拍 setpoint 形成显著位置 restoring；合计力矩对齐来自阻尼。**

**A（action）：** Teacher tug \(C_{\mathrm{restore}}\) 中位 **−0.44**。Flat IK tug v1（n=2000）**−0.69**（leg −0.75），\(C>0.7\) 为 0；v2 n=200 同号，\(K_{\mathrm{event}}\approx-0.24\)（target 约同向跟 24%）。**不要**假设「SONIC 会在 \(a_S\) 层把 Teacher residual 拧回去」。

**B（PD 位置 / 分拆力矩）：** Isaac \(\tau=K_p(q_{\mathrm{tgt}}-q)-K_d\dot q\)。v2+分拆：\(C_{\mathrm{pd}}\) 中位 **−0.24**，\(C_{\tau,p}\) **−0.34**（\(C_{\tau,p}>0.7\) 为 0）；\(C_{\tau,d}\) **+0.91**（99.5% \(>0.7\)），\(|K_{\tau,d}|\approx9\times|K_{\tau,p}|\)。合计 \(C_\tau\approx0.88\) **是 \(-K_d\delta\dot q\) 阻尼扰动造出的速度，不是 SONIC setpoint 弹簧。** 不得把 \(C_\tau\) 或「PD 闭环 restoring」写成路线证据。足端 \(C_{\mathrm{foot,pd}}\approx0.17\) 只是几何 proxy。

因此 **不要**把难桶失败归因为「SONIC 把 residual 拧回去」。本条 **不等于** \(a_S\) 不是命令主体，也不等于 Δa 对物理落点无杠杆。

**明确不从这三条推出的：** 该不该上 \(z_e\) / event-latent；该不该再拧 imagined 权重或 grouped-advantage \(w\)；gaps / inverse stairs 的失败机制；Δa 接口「写得出/写不出」脚目标。那些需要别的、协议成立的实验。

两条 10k **继续跑**。

### Task-space IK overlay / servo（2026-08-19，**否决**）

hold（冻 \(J(t_0)^\dagger\delta p^*\)）与 servo（每拍 \(J_t^\dagger(p_S+\delta p^*-p_{\mathrm{cmd}})\)）都做过，产物目录仍在，**数字与结论全部作废，后续路线不得引用。** 对应脚本 / `task_space_ik.py` **已删除**。

否决理由：当前 \(\Delta a\) 学的是适应地形、安全落脚，不是跟外部 task-space intent。足部跟踪约束也放得低。往 \(a_S+\Delta a\) 上叠 +5 cm 脚指令，再看真实 TD 跟不跟，**不能**代表「加上 residual 之后也会跟上这个 intent」，因此既不能证伪 Δa 接口，也不能给 \(z_e\) 当证据。

阶段结论见上节「V6 诊断阶段结论」。IK overlay 数字仍 **一律不引用**。

两条 10k **继续跑**。

### V7 Event-GRU（2026-08-19 / 08-20）

不重做 Intent Actor。CrossAttn 后的 \(f_t\) 上插 contact-event 驱动的 **global GRU64 residual modulation**（\(W_z\) 零初始化）。Reward / Contact Predictor / Spatial CNN / CrossAttn / 29D Δa **默认与 V6 ContactPred 相同**（33 项，imagined \(r^f\) w=3.2、`kind=ssr_phase`）。v4 train lib，`max_num_load_motions=2048`，`episode_length_s=20`，`num_envs=4096`，**scratch**（不 resume `model_2747`）。

Gym id：

| 方案 | task | critic / GAE |
|---|---|---|
| **A** | `…FootholdActualV7EventGru` | 单 critic ContactPred PPO |
| **B** | `…V7EventGru-GroupedGAE` | task + terrain（默认仅 `foot_imagined_support`） |
| **C** | `…V7EventGru-TripleGAE` | task / terrain / safety 三头 |

A/B/C **共用同一套 Actor**（`PerceptiveSonicTeacherIntentAdaptor` + Event-GRU）。差别只在 critic 头数与 GAE 分桶。下列对照代码：`adaptor.py`、`teacher_module.py`、`actor_critic.py`、`rsl_rl/networks/memory.py`、`algorithms/ppo.py`、`contact_predictor_math.pack_contact_event_actor`。

#### V7 网络结构（对照代码，A/B/C 相同 Actor）

**不变（相对 V6 ContactPred Intent Δa）：** 冻结 SONIC encode / FSQ / decode；Spatial CNN 高程 → 4×4×64 tokens；CrossAttn query；trunk \(f_t\)；零初始化 `out_proj` → 29D \(\Delta a\)；\(a=a_{\mathrm{SONIC}}+\lambda\Delta a\)（\(\lambda=1\)）；Contact Predictor 独立 MLP（1112→12，**不**回传到 actor）。`intent_use_motion_ref=False`，adaptor query **不**吃 tokenizer 特征；`motion_ref` 只给冻结 SONIC。

**V7 只加：** CrossAttn+trunk 之后、`out_proj` 之前的 **global Event-GRU64 残差调制**。

```
height_map ── SpatialEncoder (Conv 1→32 s2, 32→64 s2, pool 4×4, +pos) ── tokens (N,16,64)
proprio_seq ── reshape 历史 ── proprio_proj
a_SONIC (frozen decode) ── a_proj ─┐
h_ref   (frozen encode, 当前帧) ── h_proj ─┼─ query_fuse → q (N,1,256)
                                          │
tokens ── token_proj ── K=V ── MultiheadAttn(q,K,V) 4 heads
                                          │
                    ctx = LN(q+attn);  cat(q,ctx) → trunk (512→256→256) → f_t ∈ R^{256}
                                          │
contact_event 28D ── EventEncoder (28→64 SiLU →64) ── e_t ∈ R^{64}
                                          │
                    gru_in = SiLU(Linear([f_t; e_t], 320→128))     ∈ R^{128}
                    z_e    = GRU(gru_in; hidden 64, 1 layer)       ∈ R^{64}
                    f̃_t   = f_t + W_z z_e                         W_z: Linear(64→256), 零初始化
                    Δa     = W_out f̃_t                            W_out: Linear(256→29), 零初始化
```

`embed_dim` 默认 = `adaptor_hidden_dims[0]=256`。trunk 输入是 `2*embed_dim=512`。GRU 输入宽度写死 128（`Memory(128, type="gru", num_layers=1, hidden_size=64)`）。EventEncoder 最后一层 **无** 激活。`query_fusion_mode` 默认 `branch_mlp`：`a_proj` / `h_proj` 为 Linear+SiLU+LN，`proprio_proj` 为两层 MLP。

激活函数不要和 critic 混：`teacher_module` 构造 IntentAdaptor **不传** `activation`，故 EventEncoder / `pre_gru_act` / query 分支用 adaptor 默认 **`SiLU`**。policy cfg 的 `activation="elu"` 只进 **critic MLP**。Spatial CNN 同样走 encoder 默认 SiLU。

**开训等价 V6：** \(W_z=0\Rightarrow \tilde f=f_t\)；\(W_{\mathrm{out}}=0\Rightarrow\Delta a=0\)。stdout `[INFO] V7 Event-GRU: … W_z_zero=True` 只在启动时打一次。

##### V7-AsonicBypass（`a_SONIC` 不进 attn query）

task：`…V7EventGru-AsonicBypass-TripleGAE`；agent：`…AsonicBypassTripleGAERunnerCfg`；**同 V7 env / idrew PPO**（aux=0 + identity∈safety）。

```
q = fuse(h_ref, proprio, …)          # 无 a_SONIC
a_feat = LN∘SiLU∘Linear(a_SONIC)      # 64D，仅进 GRU
z_e = GRU(SiLU(Linear([f_t; e_t; a_feat])))
Δa = ZeroInitMLP([f_t; z_e; a_SONIC]) # 出头直接吃原始 a_SONIC；末层零初始化
```

`a_sonic_bypass_attn=True`；默认 V7 行为不变。须 **scratch**。

#### GPU5 AsonicBypass smoke（2026-08-20 16:31，**通过**）

`2026-08-20_16-31-02_*_asonic_bypass_triplegae_smoke20_g5`；tmux `pecp_v7_asonic_bypass_triplegae_smoke20_g5`；launch `logs/launch/pecp_v7_asonic_bypass_triplegae_smoke20_g5_20260820_163045.log`。无 Traceback。

数据流核对（ckpt `model_0.pt`）：
- dump / stdout：`a_sonic_bypass_attn=True`，`a_feat_dim=64`，三 critic，aux coef=0
- `pre_gru.weight` **(128, 384)** = 256+64+64（`f_t; e; a_feat`）
- `residual_head[0].weight` **(256, 349)** = 256+64+29（`f_t; z_e; a_SONIC`）
- 有 `a_feat_proj`；无 query `a_proj` / `event_mod`

| | it=0 | it=19 |
|---|---:|---:|
| `value_function` | 0.19 | 0.22 |
| KL | 0.0085 | 0.0121 |
| `adv_task_std` | 0.58 | 0.75 |
| `adv_terrain_std` | 0.28 | 0.33 |
| `adv_safety_std` | 0.10 | 0.09 |
| `residual_l2` | 0 | 0.0001 |

与 idrew C smoke 同量级。

#### GPU5 AsonicBypass 长训（2026-08-20 16:40，**训练中**）

`2026-08-20_16-40-40_*_asonic_bypass_triplegae_20k_scratch_g5`；tmux `pecp_v7_asonic_bypass_triplegae_20k_scratch_g5`；launch `logs/launch/pecp_v7_asonic_bypass_triplegae_20k_scratch_g5_20260820_164023.log`。**scratch**（不 resume smoke）。it=0：`a_sonic_bypass_attn=True`。

```bash
export CUDA_VISIBLE_DEVICES=5
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7EventGru-AsonicBypass-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_asonic_bypass_triplegae_20k_scratch_g5 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```


##### `contact_event` 28D（`pack_contact_event_actor`）

左脚 12D + 右脚 12D + 拓扑 4D。**无 Cartesian 落点**（相对 predictor 的 14D aux）。每脚顺序：

`flight_ref, u, T_remain, T_duration, Δp_remain_xy(2), z=0, confidence, contact, air_time, liftoff_edge, touchdown_edge`

拓扑：`single_flight, double_flight, double_support, near_simultaneous_td`。  
GRU **吃完整 28D**；TB `EventGru/*` 只抽样 `flight/u/T_remain/lo/td`。

##### GRU 输入 / 输出 / 两种 forward

| | Rollout（`masks is None`） | PPO update（`masks` 有值） |
|---|---|---|
| 调用 | `Memory.forward(gru_in)`：`gru_in.unsqueeze(0)` → `(1,N,128)` | `gru_in.reshape(T, n_traj, 128)`，官方 padded trajectory |
| hidden | 读写 **live** `self.memory.hidden_states`，形状 `(1, N, 64)` | 用 storage 里该轨迹 **起始** hidden；`out,_ = rnn(...)` **不写回** live hidden |
| GRU 输出 | `(1,N,64)` squeeze → `(N,64)` | `unpad_trajectories` 后与 env-sliced `f_t` 对齐 |
| 特征 | \(\tilde f = f_t + W_z z_e\) | 同样，再进 `out_proj` |

官方 `rsl_rl.networks.Memory`：`type="gru"` 即 `nn.GRU`；batch 模式缺 `hidden_states` 会直接 ValueError。

##### Hidden 何时更新 / 何时清零

1. **`alg.act`：** 先 `transition.hidden_states = get_hidden_states()`（**本步 GRU 之前**的 hidden），再 `policy.act(obs)` → adaptor rollout 路径更新 live hidden。Storage 存的是 step 初值，给下一轮 PPO 轨迹起点用。
2. **`process_env_step`：** `policy.reset(dones)` → `Memory.reset`：done env 的 hidden 置 0；未 done 跨 24-step rollout **保持**。
3. **clip 换片无 episode done：** `_reset_hidden_on_motion_reload` 看 `infos["motion_ids"]` 变化，对 changed env `policy.reset(changed)`。
4. **Runner 整批 `env.reset()`（motion resample）：** `_reset_event_gru_after_admin_reset` → `policy.reset()` 无 dones = **清空全部** live hidden。
5. **PPO update：** recurrent generator 喂 `(obs, masks, hid_states_batch[0])`；critic 前馈，`hid_states_batch[1]` 是占位零，**不**进 GRU。

`is_recurrent=True` 当且仅当 adaptor `enable_event_gru`。Critic 始终前馈 MLP `(256,256,256)→1`、**ELU**、privileged obs；A 一头，B 两头（`foothold_critic`），C 三头（再加 `safety_critic`）。Actor 的 GRU hidden **不**进 critic。

##### 不在这条残差链上的模块

- Contact Predictor：独立 Adam，NLL 真 TD；`g_pred` 只门控 imagined \(r^f\)。
- 分组 GAE：只改 value / advantage，不改 GRU。

#### Recurrent GroupedGAE 事故（已修，B 勿 resume 死 run）

首次 B scratch：`2026-08-19_22-12-19_*_groupedgae_20k_scratch_g2`。it≈6 `vf=111`；it≈11 `vf≈1.4e5`、KL≈0.0003、`residual_l2` 全程 0。根因：recurrent mini-batch 吃 storage 求和后的 **1 维** `returns/values`，`_evaluate_for_update` 却是 `(…, K)` → value loss 广播 → critic 炸 → 全局 `clip_grad_norm_` 饿死 actor。修复：`_recurrent_mini_batch_generator_with_aux` 改走 `_minibatch_values/returns()`（每头 `(T,N,K)`）。**不要**从该坍塌目录 resume。

#### TripleGAE 分桶（C，按 V7 实际 34 项）

PPO 仍一个 surrogate：\(A=\mathrm{normalize}(A_{\mathrm{task}}+A_{\mathrm{terrain}}+A_{\mathrm{safety}})\)。三 MLP 各自拟合本组 return。`residual_magnitude` / 旧 `flat_identity` **aux coef=0**（V7）；identity 改 env `residual_flat_identity_l2`（level-gated，`weight=-1e-2`）进 **safety**。`foot_stance_support` 权重 1e-6，语义仍归 terrain。

| 头 | 回答 | 项 |
|---|---|---|
| **Task** | 有没有完成 reference / 运动任务 | 余项：path + 全部 hinge tracking |
| **Terrain** | 脚和地形交互对不对 | `foot_imagined_support`、`foot_stance_support`、`foot_stance_support_gate`、`unsupported_touchdown`、`late_swing_foot_xy_speed` |
| **Safety** | 是否物理稳定、代价合理 | stumble / slip / impact / contact force / undesired contacts / `is_terminated` / `joint_limit` / `anti_shake_ang_vel` / 各组 `action_rate` / `full_latent_rate_l2` / `action_authority_diagnostic` / **`residual_flat_identity_l2`** |

TB：`Loss/adv_task_std`、`adv_terrain_std`、`adv_safety_std`；`adv_foothold_std` = terrain（兼容双头曲线）。

#### GPU3 C idrew smoke（2026-08-20 15:00，**通过**）

`2026-08-20_15-00-10_*_triplegae_idrew_smoke20_g3`；`max_iterations=20`；tmux `pecp_v7_eventgru_triplegae_idrew_smoke20_g3`；launch `logs/launch/pecp_v7_eventgru_triplegae_idrew_smoke20_g3_20260820_145952.log`。dump：`residual_magnitude_coef: 0`、`flat_identity_coef: 0`、`safety_reward_terms` 含 `residual_flat_identity_l2`。无 Traceback。

| | it=0 | it=19 | 旧 C smoke it=19 |
|---|---:|---:|---:|
| `value_function` | 0.19 | 0.20 | 0.21 |
| KL | 0.0094 | 0.0140 | 0.0144 |
| `adv_task_std` | 0.57 | 0.71 | 0.75 |
| `adv_terrain_std` | 0.28 | 0.31 | 0.31 |
| `adv_safety_std` | 0.11 | 0.10 | 0.09 |
| `ret_safety_mean` | −0.02 | −0.24 | −0.28 |
| `residual_l2` | 0 | 0.0001 | 0.0001 |
| `Episode_Reward/residual_flat_identity_l2` | ~0 | −0.0008 | — |

与旧 C smoke 同量级、未炸；零初始化下 20 it `Δa` 仍近 0 正常。`Mean flat_identity loss` 仅 log（coef=0），0.0001→0.003 说明有极小残差。可开 idrew 长训。

#### GPU3 C-idrew 长训（2026-08-20 15:19，**训练中**）

run `2026-08-20_15-20-39_*_triplegae_idrew_20k_scratch_g3`；tmux `pecp_v7_eventgru_triplegae_idrew_20k_scratch_g3`；launch `logs/launch/pecp_v7_eventgru_triplegae_idrew_20k_scratch_g3_20260820_152022.log`。**scratch**（不 resume smoke / 旧 C）。task=`…V7EventGru-TripleGAE`；4096 env；20000 it；v4 motion；idrew（aux=0 + identity∈safety）。进度约 **it≈462**（2026-08-20 16:44）。

```bash
export CUDA_VISIBLE_DEVICES=3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7EventGru-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_eventgru_triplegae_idrew_20k_scratch_g3 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

#### GPU4 C smoke（2026-08-20 10:54，**通过**）

`2026-08-20_10-54-33_*_triplegae_smoke20_g4`；`max_iterations=20`；tmux `pecp_v7_eventgru_triplegae_smoke20_g4`。无 Traceback。`params/agent.yaml`：`resume: false`、`PerceptiveSonicTeacherGroupedGAEPPO`、`enable_foothold_critic` + `enable_safety_critic`。

| | it=0 | it=19 |
|---|---:|---:|
| `value_function` | 0.19 | 0.21（全程 0.16–0.21） |
| KL | 0.0094 | 0.0144 |
| `adv_task_std` | 0.57 | 0.75 |
| `adv_terrain_std` | 0.28 | 0.31 |
| `adv_safety_std` | 0.11 | 0.09 |
| `ret_safety_mean` | −0.02 | −0.28（惩罚头，符号对） |

对照同日 B smoke：vf ~0.29–0.36、`adv_foothold` ~0.28–0.31、KL 0.008→0.014。C 的 vf 更低是三头分摊，不是事故。

#### 当前长训（scratch 2w，**不要停**）

```bash
# GPU1 A — 单 critic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7EventGru \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_eventgru_contactpred_20k_scratch_g1 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false

# GPU2 B — 双 critic（修后 recurrent）
export CUDA_VISIBLE_DEVICES=2
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7EventGru-GroupedGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_eventgru_groupedgae_20k_scratch_g2 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false

# GPU4 C — 三 critic（2026-08-20 11:07 起）
export CUDA_VISIBLE_DEVICES=4
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7EventGru-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_eventgru_triplegae_20k_scratch_g4 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

| | tmux | run 目录 | 进度（约 16:44） | 备注 |
|---|---|---|---:|---|
| A | `pecp_v7_eventgru_contactpred_20k_scratch_g1` | `…/2026-08-20_09-57-21_*_contactpred_20k_scratch_g1` | ~2468 | 旧 aux 开 |
| B | `pecp_v7_eventgru_groupedgae_20k_scratch_g2` | `…/2026-08-20_10-21-59_*_groupedgae_20k_scratch_g2` | ~2249 | 旧 aux 开；勿 resume 08-19 死目录 |
| C | `pecp_v7_eventgru_triplegae_20k_scratch_g4` | `…/2026-08-20_11-07-53_*_triplegae_20k_scratch_g4` | ~1968 | 旧 aux 开；对照 |
| C-idrew | `pecp_v7_eventgru_triplegae_idrew_20k_scratch_g3` | `…/2026-08-20_15-20-39_*_idrew_20k_scratch_g3` | ~462 | aux=0 + identity∈safety |
| C-bypass | `pecp_v7_asonic_bypass_triplegae_20k_scratch_g5` | `…/2026-08-20_16-40-40_*_asonic_bypass_…_g5` | 刚起 | AsonicBypass + idrew PPO |

A/B/C 启动时仍带 PPO residual aux；idrew / bypass 为关 aux + env identity。**五路都不要停**；对照评测前勿混用旧/新 cfg 的 resume。

验收（中后期再写）：terrain / gaps / swing ρ / KL≤0.03；三头 run 另看 `adv_safety_std`、`ret_safety_mean`；bypass vs idrew 看难桶与 `residual_l2` 相位。**不要**把 grouped / triple GAE 当默认主线，直到桶评测拉开行为。

#### V7 RewardV1：先修语义，再调分布（2026-08-20）

目标是不改 Event-GRU Actor / Contact Predictor / 29D Δa 接口，只把 V7-idrew 的 terrain credit 重新分配成动作可归因的信号。新增独立 task：

`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7-RewardV1-TripleGAE`

基线 V7 task / record / eval / runner 保持不变。RewardV1 的差异：

- 原 `track_path_short_safe`（1.6）与 `track_path_progress`（2.8）合成单项 `track_path_safe_combined`（4.4）。原始 1.6:2.8 mixture 先归一化，再统一乘
  \(0.4+0.6\min(g_{clearance},g_{foothold},g_{support})\)，所以 nominal path 总预算仍为 4.4。
- path 项每个 simulator step 先 lazy-build **当前步** V4 swept-clearance cache；安全读取另检查 `cache.step == common_step_counter`，不再依赖已禁用 reward 的执行顺序，也不会消费 stale cache。
- `foot_imagined_support`：3.2 → **1.6**；新增真实 flight→touchdown 后 0.12 s 窗口的 `foot_touchdown_outcome_support`（**0.8**），核为 \(\exp[-(1-S)^2/0.0625]\)。该项校验左右脚 asset/contact lane 顺序，窗口外为 0。
- `full_latent_rate_l2` 从 RewardV1 env 与 safety GAE 同时移除；`meta_action_rate_l2`、各 action-rate、安全/接触惩罚不变。Terrain GAE 加入 touchdown outcome。
- 新增 tensor-only touchdown kernel 与 RewardV1 source contract 测试；相关单测 **77 passed**，compileall 通过，新增/修改文件的 Ruff 检查通过（忽略仓库既有 B008/BLE001/RUF059）。

##### GPU0 smoke（20 it，**通过**）

run：`2026-08-20_18-55-35_*_rewardv1_triplegae_smoke20_g0`；launch：`logs/launch/pecp_v7_rewardv1_triplegae_smoke20_g0_20260820.log`；4096 env；v4 train；scratch。Reward Manager 实例化为 33 项，无 Traceback / NaN。

同阶段对照为 GPU3 C-idrew 长训的 it=0..19；path 对照取 `track_path_short_safe + track_path_progress`。

| smoke 门槛 | RewardV1 it=19 / 0..19 | idrew it=19 / 0..19 | 结论 |
|---|---:|---:|---|
| path credit | **0.518** | 0.253+0.418=0.671 | −22.8%，落在 10–30% 目标 |
| combined raw / safety gate | 0.683 / 0.741 | — | gate 真正降权，不是改 raw path |
| clearance safety | 0.878；range 0.862–0.891 | 恒 1（旧执行顺序缺 cache） | 当前步 cache 生效 |
| imagined support | **0.304** | 0.611 | 落在 0.25–0.35 目标 |
| touchdown outcome | **0.0206**；range 0.0010–0.0207 | — | 稳定非零、无尖峰 |
| residual L2 | 1.43e−4 | 1.12e−4 | 未低于 idrew |
| KL | mean 0.0116；p90 **0.0138**；max 0.0140 | mean 0.0117；max 0.0146 | <0.02；正常 |
| LR floor | 1.33e−4 | 1.33e−4 | 不差 |
| terrain level | 0.540 | 0.551 | 接近；20 it 波动 |
| stumble（均值） | −0.00693 | −0.00669 | 差约 3.5%，短 smoke 可接受 |
| joint limit（均值） | −0.00891 | −0.00914 | 略好 |
| bad orientation | 0.2266 | 0.2266 | 一致 |

因此放行 20k scratch；不从 smoke 或已删除的短跑 resume。

##### GPU0 RewardV1 20k scratch（**已停**@4749）

run：`2026-08-20_19-22-00_pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_rewardv1_triplegae_20k_scratch_g0`；tmux：`pecp_v7_rewardv1_triplegae_20k_scratch_g0`；launch：`logs/launch/pecp_v7_rewardv1_triplegae_20k_scratch_g0_20260820.log`。GPU0，4096 env，scratch，v4 train，2048 GPU motions。2026-08-21 随 G0–G7 一并停训；末 TB it=4749，ckpt `model_999.pt`，KL≈0.031、LR 地板。

```bash
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7-RewardV1-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_rewardv1_triplegae_20k_scratch_g0 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

长训重点看：path safety 三分量、imagined/TD outcome 分布、`residual_l2` 相位、KL/LR、terrain progression，以及 stumble / joint-limit / bad-orientation；完成后走正式 v4-test + unseen-stairs eval。不得停止或改动五条既有 V7 长训。

##### RewardV1 两条独立 reward 消融（GPU6/7，20k scratch）

共同部分完全继承 RewardV1 Event-GRU + Triple-GAE，冻结 SONIC、29D Δa、PPO、课程、v4 train motion、4096 env、2048 GPU motions 均不变。

- **GPU6 ExpTrack**：仅把 13 个 `track_hinge_*` 的公共 cost 从
  (C=\min(\operatorname{ReLU}((e-\epsilon(u))/s),3)^2) 改为
  (C_{exp}=9[1-\exp(-z^2/9)])，其中 (z=\operatorname{ReLU}((e-\epsilon(u))/s))。保留动态 dead zone、局部二次曲率、渐近上界 9、原负权重和 GAE 分组；path/feet budget 仍是 RewardV1 的 4.4/2.4。
- **GPU7 Feet60Path40**：kernel 保持原 quadratic hinge；总正向 nominal budget 仍为 6.8，改为 path=**2.72**、imagined support=**2.72**、touchdown outcome=**1.36**，所以 feet:path=(2.72+1.36):2.72=**60:40**，dense:touchdown 仍为 2:1。

审查：相关单测 **59 passed**；compileall 通过；聚焦 Ruff 通过（忽略仓库既有 I001/RUF012/B008/PLR0402）。两条各自 64-env × 1-it Isaac smoke 均完成、33 active reward、三头 return/advantage 有限；ExpTrack `env.yaml` 核验 13/13 tracking term 均为 `kernel: exp_saturating`；Feet60Path40 dump 核验权重 2.72/2.72/1.36；两条 `agent.yaml` 均保留 touchdown outcome∈terrain GAE 且 `full_latent_rate_l2` 不在 safety GAE。审查 smoke 目录已删除。

```bash
# GPU6 — RewardV1 ExpTrack
export CUDA_VISIBLE_DEVICES=6
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7-RewardV1-ExpTrack-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_rewardv1_exptrack_20k_scratch_g6 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false

# GPU7 — RewardV1 Feet60Path40
export CUDA_VISIBLE_DEVICES=7
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7-RewardV1-Feet60Path40-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_lift_legchain_klsafe_foothold_actual_v7_rewardv1_feet60path40_20k_scratch_g7 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

tmux：`pecp_v7_rewardv1_exptrack_20k_scratch_g6`、`pecp_v7_rewardv1_feet60path40_20k_scratch_g7`；launch logs：`logs/launch/pecp_v7_rewardv1_exptrack_20k_scratch_g6_20260820.log`、`logs/launch/pecp_v7_rewardv1_feet60path40_20k_scratch_g7_20260820.log`。两进程曾分别绑定 GPU6/GPU7；2026-08-21 一并停训。停时 ExpTrack it≈4530、Feet60Path40 it≈4649，末 ckpt 均为 `model_999.pt`。

### 2026-08-21：G0–G7 全部停训；V7/RewardV1 中期 PPO 病态复盘

2026-08-21 按要求停止当时全部八个训练 tmux（G0–G7）。停止后复核：tmux server 不再运行，GPU compute process 为空。旧条目中的“训练中 / 不要停”状态由本节覆盖；各 run 目录与 checkpoint 保留，未删除。

#### 五条 V7 长训的共同现象（G1–G5）

按仓库 TB 导出规范，以 `Curriculum/terrain_levels` 为训练 step 锚点、`step_stride=10` 导出五条 run。可用曲线终点分别为 G1=8110、G2=7860、G3=5940、G4=7440、G5=5630。

| run | 持续 KL>0.02 起点（约） | LR 持续贴 `5e-6` 起点（约） | it>=4600 mean KL | 250-it 换批点 KL / 普通点 KL 中位数 |
|---|---:|---:|---:|---:|
| G1 single critic | 5290 | 4620 | 0.092 | 19.0x |
| G2 grouped GAE | 4760 | 3980 | 0.053 | 12.2x |
| G3 triple GAE + idrew | 3260 | 3050 | 0.040 | 12.9x |
| G4 triple GAE | 3130 | 2920 | 0.034 | 5.0x |
| G5 ASONIC bypass + idrew | 5100 | 3720 | 0.038 | 4.9x |

“五条 run 在约 4600 后共同进入病态区”成立，但起病并不同时：G3/G4 在约 3k 已先进入持续高 KL；4600 更接近五条共同不可恢复区。critic 单头/双头/三头、PPO residual aux 开/关、env identity、ASONIC attention bypass 均未消除该模式，因此它不是某一个 critic 或 aux 的局部问题。

#### 250-iteration motion batch reload 与 KL 冲击严格同相

所有巨大 KL 尖峰精确落在 `motion_resample_interval=250` 的边界（如 3000/3250/3500/...）。G1 后期边界尖峰依次达到约 0.55、1.41、1.78、2.09；其它 run 也有同相冲击。去掉边界点后，病态期背景 KL 中位数仍约 0.027--0.032（G5 较晚进入），所以不是只有少数离群点：同步 motion subset 热切换是周期冲击源，冲击之后还存在持续策略漂移。

runner 在 reload 后已经重新绑定 motion id/time，调用全环境 reset，清 contact-event/path/history cache，并显式清 Event-GRU hidden；当前审核未发现简单的“忘记 reset GRU”。更可能的结构是：整批 2048 motion 同步替换造成 rollout/advantage 分布突变，且后期 adaptive failure sampling 使新 batch 偏向困难片段；旧 optimizer 动量与新分布在边界第一次 PPO update 相遇。现有 TB 尚无 optimizer-step 前 KL，因此仍不能完全排除 recurrent replay 契约遗漏。

#### PPO 信赖域没有真正约束越界更新

每 rollout 做 `5 epoch x 4 minibatch = 20` 次更新。实现对每个 minibatch 计算 KL 并调低 LR，但即使 KL 已显著超过阈值，当前 minibatch 仍执行 optimizer step，后续 minibatch/epoch 也继续执行；无 early stop、rollback 或 KL penalty。ratio clipping 不构成 Gaussian KL 上界。日志中 LR 已贴地而 KL 继续增大、surrogate 有效收益明显衰减、部分换批尖峰处 surrogate 转正，而 value loss 未同步爆炸，符合 actor churn / clipping 饱和，不符合 reward 数值爆炸。

#### 逐维 std 收缩先于持续 KL 上升

五条 run 中，有效最小 std 跌破 0.005 均早于持续 KL>0.02 约 300--500 iter。配置仅给六个 wrist 维度 `min_std=0.02`；shoulder/elbow 仍允许到 0.001。后期腿部 std 约 0.17--0.21，而部分肩/肘维度约 0.0015。对角 Gaussian KL 按维求和，均值位移项又按 `1/sigma^2` 放大，因此少数低价值、低 std 的上肢维度可以主导全局 KL；全局 actor LR 随之压低腿部同样需要的更新。腿部 std 上升还会掩盖总 mean std / entropy 中的局部塌缩。

#### Path / support 几乎贯穿全程的平台

it>=4600 时五条 run 的 `track_path_progress` 均值约 0.436--0.443，`track_path_short_safe` 约 0.263--0.268，Path 合计约 0.700--0.709；`foot_imagined_support` 约 0.599--0.614。Path+foot 约占全部正奖励质量的 100%，hinge tracking 合计约 -0.30，contact/safety 合计约 -0.08，总 reward-term sum 约 0.91--0.93。500 iter 后 Path/support 每 1000 iter 的趋势通常只有约 -0.4%--1.6%，4600 前后无 reward 分布断点，因此 KL 病变不是某个 reward 标量在 4600 附近突然爆炸。

旧 V7 `foot_imagined_support` 把当前 stance support 与 swing imagined support 合在一个正项中，其约 0.60 的平台包含大量状态/接触占用，不等价于学会动作可控的 swing correction。Path 在 frozen SONIC 下也已有较高基线：各 terrain 的 progress ratio 约 1.09--1.15，旧 `v4_path_clearance_safety` 诊断几乎恒为 1。两类主正项都存在较强状态可刷性、较弱动作可辨识性。前期 terrain curriculum 从约 1.6 升到 3.7--4.8，故早段“reward 不涨”部分代表在更难样本上维持；课程饱和后仍无改善才是实质平台。

#### SONIC 与 delta-a 的关系：已排除与仍未排除

既有 one-step / IK / PD tug 测试较有力地否定 frozen SONIC 在下一步直接反向恢复 residual：restore correlation 为负，SONIC target 常与 residual 同向，torque opposition 主要来自 damping。G5 的 ASONIC bypass 只移除 attention query 中的 `a_sonic`，最终动作仍为 `a_sonic + delta_a`，tracking reward 也保留；它不能排除训练期间 tracking/path 保持 prior 与 terrain correction 偏离 prior 之间的长期 actor-gradient 冲突。当前长训没有按 need/phase/family 记录 residual authority，也没有任务组之间的 actor-gradient cosine，因此这个长期“拉扯”假设尚未被训练内数据直接检验。

本节只记录现象与原因分析；后续修复与新实验另记。

*最后更新：2026-08-21（停止 G0--G7 全部训练；记录 V7 五路 TB/reward/KL/LR/std/motion-resample 共同病态）*

### 2026-08-21：LegsOnly + 固定 2048 motion 诊断长训

本实验不再重复“固定 action std + KL hard early-stop”对照。其目的不是把 KL 表面压住，而是同时检验两个结构性假设：29D residual 中低方差上肢维度是否污染全局 KL，以及同步 motion 换批是否造成中期周期冲击。

#### 12D legs-only residual 动作空间

新增独立 task：

`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7-RewardV1-LegsOnly-FixedBatch-TripleGAE`

Actor Gaussian 从 29D 实际缩为 12D，而非仅在 29D 输出后做 mask。运行时根据 `JointPositionAction._joint_names` 校验名称和顺序，再 scatter 回 29D；其余 17 个 residual 分量严格为 0，最终动作在这些关节上等于 frozen SONIC action。12D 顺序与 live articulation index 为：

| residual dim | joint | articulation index |
|---:|---|---:|
| 0 | `left_hip_pitch_joint` | 0 |
| 1 | `right_hip_pitch_joint` | 1 |
| 2 | `left_hip_roll_joint` | 3 |
| 3 | `right_hip_roll_joint` | 4 |
| 4 | `left_hip_yaw_joint` | 6 |
| 5 | `right_hip_yaw_joint` | 7 |
| 6 | `left_knee_joint` | 9 |
| 7 | `right_knee_joint` | 10 |
| 8 | `left_ankle_pitch_joint` | 13 |
| 9 | `right_ankle_pitch_joint` | 14 |
| 10 | `left_ankle_roll_joint` | 17 |
| 11 | `right_ankle_roll_joint` | 18 |

#### 紧凑训练内诊断

避免 joint x terrain x phase x family 的笛卡尔积分桶，只保留单轴边际和少量成对量：

- residual authority：全局 `mu_delta_a` / sampled delta-a；hip/knee/ankle；flight/stance；need<=0.1 与 need>=0.5；各 terrain 和 9 个 motion family；frozen SONIC 与 final action 的夹角。
- 多目标 actor 信号：task/terrain/safety 三个 head 的 advantage mean/std、两两相关性；每 50 iter 在一个 minibatch 上记录三组 policy-gradient norm 与两两 cosine。
- PPO：KL mean/p50/p90/max、pre-update KL、mean/std 分解、首/末 epoch KL、per-dim top-1 与 top-3 share、clip fraction、actor/std grad norm、std-at-floor count。
- motion reload：`Diagnostics/motion_resample_boundary`。本 fixed-batch run 应始终为 0。

64-env smoke 首次暴露并修复 29D `residual_magnitude_dim_weights` 与 12D residual 不匹配；修复后 2-iter smoke 通过，新增诊断全为有限值。联合回归测试为 **35 passed**，compileall 与聚焦 Ruff 通过。正式 run 初始 TB 为 362 个 scalar tag，未生成组合分桶 tag。

#### GPU0 20k scratch（**已停**@1824）

run：`2026-08-21_10-25-34_pecp_delta_a_intent_v7_rewardv1_legsonly_fixedbatch_20k_scratch_g0`；tmux：`pecp_v7_rewardv1_legsonly_fixedbatch_20k_scratch_g0`。4096 env，RewardV1，v4 train，固定启动时加载的 2048 motions，`motion_resample_interval=0`。

```bash
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV7-RewardV1-LegsOnly-FixedBatch-TripleGAE \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_v7_rewardv1_legsonly_fixedbatch_20k_scratch_g0 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
```

##### 2026-08-21 14:50 进度同步（对照代码 + TB）

仍在 GPU0 训练；最新 ckpt `model_1500.pt`；TB 锚点 `Curriculum/terrain_levels` 到 **it≈1529**。

| step | terrain | mean_reward | ep_len | KL | LR | residual_l2 | legs_std | std_min | path_safe | imagined | TD_outcome |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.21 | −1.64 | 16.9 | 0.0050 | 2.0e-4 | ~0 | 0.160 | 0.159 | 0.029 | 0.012 | 0.001 |
| 500 | 1.77 | 12.03 | 274.7 | 0.0169 | 5.0e-6 | 0.043 | 0.129 | 0.112 | 0.586 | 0.347 | 0.024 |
| 1000 | 1.86 | 13.09 | 295.2 | 0.0138 | 2.5e-5 | 0.069 | 0.111 | 0.085 | 0.597 | 0.337 | 0.026 |
| 1529 | 1.87 | 10.64 | 283.9 | 0.0141 | 1.1e-5 | 0.082 | 0.094 | 0.049 | 0.613 | 0.329 | 0.026 |

相对旧 V7 五路 / RewardV1 29D：`motion_resample_boundary` **恒为 0**；全程 **无任何 step KL&gt;0.02**（mean KL≈0.014）；LR 地板占比约 13%（偶发贴地后回升，不是持续锁死）。原始 GAE 尺度仍约为 task≫terrain/safety（~0.61/0.18/0.09 @1529），与 V8 探针前诊断一致。terrain 仍在 ~1.9，path/support 平台形态与 RewardV1 类似，但尚未进入 3k+ 换批冲击区（本 run 已取消换批）。

## 2026-08-21 · FootholdActual V8 Causal：在线 SONIC counterfactual reward

本轮只修改 actor/reward 的因果契约；TripleGAE critic、GAE 合成与 PPO 更新规则保持不变。
新任务：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV8-Causal-LegsOnly-FixedBatch-TripleGAE`。

- 动作空间仍为已审核的双腿 hip/knee/ankle 12D；其余 17 个关节的 residual 在 scatter 前恒为零。
- motion batch 固定：`motion_resample_interval=0`，正式 v4 train catalog 中启动时抽取一次 2048 motions，训练中不换批。
- dense XY 不再比较 actual foot 与 reference swing curve。对同一在线状态分别计算
  `a_sonic` 和 `a_sonic + delta_a` 的 live action affine/clip 与 Torch sole FK；scheduled safe correction
  以在线 SONIC command foot 为原点，reward 为两支对同一 scheduled target 的 signed error improvement。
- clearance 同样比较上述两支。共同 corridor 从在线 SONIC command foot 指向已锁存 safe foothold；hazard
  由 SONIC branch 的 under-clearance 定义，避免用 reference foot height 充当 baseline。
- imagined support 对同一个 contact predictor 做两次前向：teacher 使用真实 residual history，SONIC
  counterfactual 仅将 residual history 归零；奖励两支 predicted landing support deficiency 的增益。
- sidecar contact event 只用于事件配对、local clock `u`、duration `T_r`、confidence `q_e`，以及触发 terrain
  safe-target 查询；reference foot trajectory/error 不再进入增益基线。
- touchdown 是同一事件的真实验收：safe-target XY 距离与 sole support 的有界指数核，使用 0.12 s soft window；
  不含 reference touchdown 对照项。
- 所有 flight terrain terms 使用 `q_e * need * flight / max(T_r, 0.12)`；RewardManager 再统一乘一次 `dt`。
- stance support 只保留 `1e-6` 诊断/课程项，不进入 dense terrain correction 主奖励。
- identity 改为 per-leg need authority：无有效 need event 的腿压制 residual，有 need 的腿开放；不再使用 terrain-level
  identity gate。
- tracking 从 13 项收束为 anchor pos/orientation、upper-body pos/orientation 四个有界保持项；path 改为 violation-only
  projection hinge。课程不再读取旧 positive path reward，而由既有 path completion/progress 判据约束。
- nominal feet:path budget 为 `4.08:2.72 = 60:40`；feet 内 flight:touchdown 为 `3.72:0.36`，提高 flight credit、降低
  touchdown pulse。

紧凑新增诊断仅使用 `causal/*` 四组：XY branch errors/advantage、clearance branch under-clearance/advantage、
support branch rho/advantage、touchdown distance/support/quality；沿用上一轮 compact authority 与 KL 诊断，没有展开组合桶。

审查结果：纯 Torch 单测与既有 V5/V7 source contract 合计 `14 passed`，compileall/聚焦 Ruff 通过；GPU1 上
32-env × 2-iter Isaac smoke 通过，RewardManager 26 active terms，12D action、2048 fixed batch、三头 reward/advantage
均有限。smoke 的 predictor gate 尚处 warm-up，`foot_online_support=0` 属预期行为，不作为长期 reward 尺度结论。

#### V8 探针前修正：三头 actor advantage 等尺度合成

V7 LegsOnly 在 it=300--350 的原始 GAE std 约为 task/terrain/safety =
`0.724/0.187/0.116`；旧合成 `normalize(A_task+A_terrain+A_safety)` 会让 task 在最终统一归一化前分别约为
terrain 的 3.9 倍、safety 的 6.3 倍。V8 探针因此改为只在 actor 侧执行 rollout 级分头标准化：

\[
\hat A_k =
\begin{cases}
(A_k-\mu_k)/\sigma_k,&\sigma_k\ge 10^{-6},\\
0,&\sigma_k<10^{-6},
\end{cases}
\qquad
A_{actor}=\operatorname{normalize}\left(\frac{\hat A_{task}+\hat A_{terrain}+\hat A_{safety}}{3}\right).
\]

- 三个 critic 的 reward、return、GAE 均保留原单位，不对 value target 做标准化；只改变 actor surrogate 的三头相对尺度。
- 近零方差 head 置零，避免把尚未激活的稀疏项或浮点噪声放大成有效梯度。
- `_group_advantages` 保存 actor 实际使用的标准化 head；V8 的每 50-it policy-gradient norm/cosine 直接使用该值，
  不再在抽样 minibatch 内二次改尺度。V7 默认开关为 false，历史任务行为不变。
- 新增三项紧凑核验指标 `adv_actor_{task,terrain,safety}_std`；原始 `adv_*_std` 与 correlation 继续保留。

回归：GroupedGAE 新增等尺度与退化 head 测试，相关联合测试 `33 passed`；compileall、diff check、聚焦 Ruff 通过。
GPU1 32-env × 2-it smoke `2026-08-21_11-45-28_v8_causal_balancedadv_smoke2_g1` 通过：首轮原始 std
为 `1.0893/0.0850/0.1134`，actor 三头 std 均为 `1.0000`；KL、gradient、return 均有限。

#### GPU1 V8 balanced-advantage 2k scratch 探针（**已停/坍塌**@1222）

- run：`2026-08-21_11-48-48_pecp_delta_a_intent_v8_causal_balancedadv_2k_probe_scratch_g1`
- tmux：`pecp_v8_causal_balancedadv_2k_probe_g1`
- launch log：`logs/launch/pecp_v8_causal_balancedadv_2k_probe_g1_20260821.log`
- 配置：4096 env、2000 iter、scratch、v4 train、固定 2048 motions、12D legs-only、V8 causal reward、TripleGAE
  rollout-balanced actor advantages。

已确认越过 iteration 1。it=1 原始 GAE std 为 task/terrain/safety = `1.6653/0.0419/0.0884`，actor 输入三头
均为 `1.0000`；KL mean/p90/max=`0.0056/0.0109/0.0594`，clip fraction=`0.0669`，std-at-floor=`0`，
未见 NaN/Traceback。预计约 6 h 52 min 完成 2k。

##### 2026-08-21 14:50 进度同步

仍在 GPU1；最新 ckpt `model_500.pt`；TB 到 **it≈957**。`motion_resample_boundary=0`；`adv_actor_*_std` 持续为 1.0（等尺度合成生效）。`contact_pred_gate=0`，故 `foot_online_support=0`（warm-up 预期）。

| 指标 @957 | 值 |
|---|---:|
| terrain | 3.61 |
| mean_reward | −41.5（path hinge −2.22 主导记账；勿与 RewardV1 正 reward 直接比绝对值） |
| KL / LR | 0.0150 / 1.7e-5 |
| residual_l2 | 0.034 |
| raw adv std (task/terrain/safety) | 2.98 / 0.044 / 0.178 |
| `foot_online_xy` / clearance / TD_safe | −0.0012 / 0.0025 / 0.0020 |
| KL last20 mean / max | 0.0143 / 0.0257 |

相对 LegsOnly：terrain 爬升更快（~3.6 vs ~1.9），但 causal flight 正项仍接近 0；主要负项来自 `track_path_preservation`。2k 探针尚未结束，不作成败断言。

#### V8 reward 配置简表（正式 2k run resolved 配置）

结论：V8 **没有**旧 V7/RewardV1 中高权重、可被长 stance 占用刷取的 support 正项。
`foot_imagined_support=1.6` 与 `foot_touchdown_outcome_support=0.8` 均已禁用；
`foot_stance_support` 和配套 denominator `foot_stance_support_gate` 虽仍在 RewardManager 中，但权重都只有
`1e-6`，只服务诊断和 curriculum，不能提供有意义的 actor reward。有效 support credit 分为：

1. flight-only `foot_online_support=0.72`：比较在线 residual-history predictor 与 zero-residual SONIC
   counterfactual 的 landing-support deficiency；带 `q_e * need * flight / T_r` 和 predictor gate。
2. `foot_touchdown_safe=0.36`：真实 touchdown 后 0.12 s soft window 内验收安全落点距离与实际 sole support；
   support 是该复合项的一部分，不是唯一质量（另有 `unsupported_touchdown=-0.4` 作为失败侧约束）。

因此在 predictor warm-up 阶段，用户的判断在“有效 reward”层面成立：`g_pred=0` 会令
`foot_online_support` 暂时为零，此时正向 support credit 实际只来自 touchdown 窗口。该 gate 最早从 it=800
以后才可能开启，还需 EMA 满足 `XY median<=0.06 m, rho error<=0.15, unsafe recall>=0.50` 连续 40 iter，
随后用 200 iter ramp；它开启后才恢复 flight support credit。

为缩短下表，公共参数包定义如下：

- `G_level`：`height_scanner=height_scanner, clip_half=0.4, spread_flat/hard=0.03/0.25,
  hole_rel=1.0, hole_flat/hard=0.02/0.10, gate_mode=level`。
- `E_v8`：左右脚 contact/asset lane（顺序固定），`height_scanner=height_scanner, command=motion,
  force_threshold=15 N, sole_z_offset=-0.035 m, min_flight_air_time=0.04 s,
  need_eps/scale=0.05/0.03, min_safe_score=0.5, search_patch=19x14 @ 0.02 m,
  support_shape=9x4, sole_center_offset_xy=(0.035,0) m, ray_start/max=1.5/5.0 m,
  force_soft_scale=5.0`。
- `S_actual`：左右脚 contact + L/R foot scans，`support_eps=0.02 m, force_threshold=15 N,
  sole_z_offset=-0.035 m, max_support_height_error=0.04 m, force_soft_scale=5.0,
  support_soft_scale=0.005`。

| reward 名称 | 使用函数 | 关键超参配置 | weight |
|---|---|---|---:|
| `foot_stance_support` | `foot_actual_stance_support_reward` | `S_actual`；实际 stance support curriculum numerator，仅诊断 | `+1e-6` |
| `foot_stance_support_gate` | `foot_actual_stance_contact_gate` | `S_actual`；actual-contact curriculum denominator，仅诊断 | `+1e-6` |
| `track_hinge_anchor_pos` | `track_hinge_anchor_pos_xy` | `eps_flat/hard=0.18/0.55 m, scale=0.18, v_max=3, cost_atten_alpha=0.6, G_level` | `-0.20` |
| `track_hinge_anchor_ori` | `track_hinge_anchor_ori` | `eps_flat/hard=0.25/0.35 rad, scale=0.20, v_max=3, G_level` | `-0.75` |
| `track_hinge_upper_pos` | `track_hinge_relative_body_pos` | pelvis/torso/双臂；`eps_flat/hard=0.10/0.18 m, scale=0.06, v_max=3, G_level` | `-0.75` |
| `track_hinge_upper_ori` | `track_hinge_relative_body_ori` | pelvis/torso/双臂；`eps_flat/hard=0.30/0.45 rad, scale=0.20, v_max=3, G_level` | `-0.75` |
| `track_path_preservation` | `track_hinge_path_projection` | `lateral_weight=1, projection_band=0.75 s, eps_flat/hard=0.15/0.30, scale=0.12, v_max=3, G_level` | `-2.72` |
| `foot_online_xy` | `foot_online_sonic_xy_advantage_reward` | `E_v8`; `schedule_start=0.20, min_delta_p=0.02 m, min_delta_s=0.05, sigma_beta=0.75, sigma_lo/hi=0.02/0.06 m` | `+2.00` |
| `foot_online_clearance` | `foot_online_sonic_clearance_advantage_reward` | `E_v8`; `lookahead=8 @ 0.02 s, corridor_radius=0.10 m, margin=0.04 m, lift_speed=0.35 m/s, soft_beta=30, membership_scale=0.02, sigma_c=0.04 m` | `+1.00` |
| `foot_online_support` | `foot_online_sonic_support_advantage_reward` | `E_v8` + L/R foot scans；`sigma_f=0.0625`；flight-only predictor counterfactual；另乘上述 `g_pred` | `+0.72` |
| `foot_touchdown_safe` | `foot_online_touchdown_outcome_reward` | `E_v8` + L/R foot scans；`support_eps=0.02 m, min_air=0.08 s, post_TD=0.12 s, sigma_d=0.06 m, sigma_f=0.0625, support_weight=0.5` | `+0.36` |
| `unsupported_touchdown` | `foot_unsupported_touchdown_penalty` | `min_support=0.5, support_eps=0.02 m, min_air=0.08 s, post_TD=0.12 s, air_soft_scale=0.02, contact_decay_tau=0.12 s, smooth=true` | `-0.40` |
| `late_swing_foot_xy_speed` | `late_swing_foot_xy_speed_penalty` | `force_threshold=15 N, late_after=0.18 s, speed_limit=0.45 m/s, sigma_v=0.35, max_penalty=2` | `-0.05` |
| `foot_slip` | `foot_slip_penalty` | `force_threshold=15 N, sigma_s=0.25, max_penalty=1` | `-0.20` |
| `foot_touchdown_impact` | `foot_touchdown_impact_penalty` | `force_threshold=15 N, min_air=0.08 s, vel_limit=0.5 m/s, sigma_i=0.5` | `-0.10` |
| `foot_contact_force` | `foot_contact_force_penalty` | `force_threshold=15 N, force_limit=450 N, surge_limit=3000, sigma_f/s=150/2000, post_TD=0.20 s, min_air=0.08 s, max_penalty=2` | `-0.10` |
| `foot_stumble` | `foot_stumble_penalty` | `horizontal/vertical force ratio=3.0, min_xy_force=1 N` | `-2.00` |
| `undesired_contacts` | Isaac `undesired_contacts` | 除双脚外全部 body；`threshold=20 N` | `-0.60` |
| `is_terminated` | `is_terminated` | 非 timeout termination indicator | `-10.0` |
| `joint_limit` | Isaac `joint_pos_limits` | robot 全关节 soft-limit violation | `-10.0` |
| `anti_shake_ang_vel` | SONIC `anti_shake_ang_vel_l2` | wrists + head；`threshold=1.5`，`command=motion` | `-0.005` |
| `meta_action_rate_l2` | `meta_action_rate_l2` | 相邻 policy residual action 的 L2 rate | `-0.005` |
| `action_rate_upper_l2` | `action_rate_l2_joint_group` | waist/shoulder/elbow/wrist joint regex | `-0.010` |
| `action_rate_legs_l2` | `action_rate_l2_joint_group` | hip/knee/ankle joint regex | `-0.0025` |
| `residual_need_identity` | `residual_need_identity_l2` | per-leg；`need=0` 时压 `||a_teacher-a_sonic||^2`，有 need 时释放 authority | `-0.010` |
| `action_authority_diagnostic` | `action_authority_diagnostic` | `JointPositionAction, min_flight=0.04 s, force_threshold=15 N, force_soft_scale=5`；仅触发 TB 诊断 | `+1e-12` |

V8 明确禁用的旧项包括：`track_path_safe_combined`、`foot_imagined_support`、
`foot_touchdown_outcome_support`、`residual_flat_identity_l2`、全部 feet/leg/velocity tracking replicas、
`feet_acc`、旧 `foot_swing_clearance` / `foot_swing_clearance_ok`、`full_latent_rate_l2`。

*最后更新：2026-08-21 15:35（对齐 Codex 侧 V8.1 PositivePath；刷新 LegsOnly@1795 / V8@1195）*

### 2026-08-21 14:50：全库状态同步（日志 ↔ 代码 ↔ GPU）

对照仓库 task 注册与当前 GPU/tmux：

| 线 | 代码入口（摘要） | 状态 |
|---|---|---|
| V7 Event-GRU A/B/C/idrew/bypass | `…FootholdActualV7…` + 各 Triple/Grouped runner | **已停**（08-21 复盘）；目录保留 |
| RewardV1 / ExpTrack / Feet60Path40 | `…V7-RewardV1…`、`…ExpTrack…`、`…Feet60Path40…` | **已停**@~4.5–4.7k；末 ckpt 多为 `model_999` |
| LegsOnly FixedBatch | `…RewardV1-LegsOnly-FixedBatch-TripleGAE` | **已停**@1824；未改善 KL/LR；legs std 0.16→0.087 |
| V8 Causal balanced-adv（原版负 Path） | `…FootholdActualV8-Causal-…` | **已停/坍塌**@1222；不 resume |
| V8.1 PositivePath | `…FootholdActualV8-PositivePath-LegsOnly` | **1k 探针重开**@GPU0（`*_motto_scratch_g0`）；含 `motion_time_out`+illegal_contact@50N |
| V8.2 SonicNeed | `…FootholdActualV82-SonicNeed-LegsOnly` | **审核修复已合入**（sonic 分支校准 + ramp 缩放 need + σ/reach/freshness；不可信→need=0）；仍建议先 smoke 再 probe |

空闲 GPU：0–7。无训练进程。

### 2026-08-21：V7 LegsOnly ↔ 原 V8 全量对照摘要（Codex 侧已完成）

全量 stride-1 导出与逐项对比产物：

- V7 summary / CSV：`…/2026-08-21_10-25-34_…/tb_export/`
- V8 summary / CSV：`…/2026-08-21_11-48-48_…/tb_export/`
- 共同指标对照：`…/tb_compare_v7_legsonly_vs_v8_causal_current.csv`

关键结论（公平窗口约 it 868–967）：

1. **KL/LR 未根治**：mean KL 两边都≈0.014；两边 LR 都到过 `5e-6`；V8 clip/actor/std grad 更差；leg-only 把 KL 更集中到左 hip pitch。
2. **固定 batch 已排除换批必要原因**：`motion_resample_boundary` 全程为 0。
3. **causal reward 有效但不完整**：path penalty 变轻、clearance 有正增益、XY 接近中性；`foot_online_support` 因 `g_pred` 未开基本为 0；touchdown 未改善。
4. **摔倒混杂**：V8 `bad_orientation`↑、`motion_time_out`↓；同 terrain≈1.7 时差距很小，说明缺 hinge + 课程过快共同暴露，不能单归因删 hinge。
5. **三头等权放大 terrain 噪声**：raw adv std ≈ task 3.12 / terrain 0.044 / safety 0.20，actor 入口却都变成 1.0。

### 2026-08-21：V8.1 PositivePath（第一刀，独立 task）

审计钉死原 V8 大负回报来源：后 100 iter 中 `track_path_preservation≈−2.048`，占 reward **绝对量 ≈88.7%**；terrain correction 合计≈0。负 Path 是持续 living cost，提前摔倒可截断未来负成本 → 与 `bad_orientation`↑ / episode 变短相容。GAE 递推/timeout bootstrap **无公式错误**；真正改变目标的是 actor 分头标准化后的等权合成。

#### 改动（原 V8 保留）

新 task：

`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-FootholdActualV8-PositivePath-LegsOnly`

#### V8.1 默认契约（2026-08-21 再确认）

| 项 | 取值 |
|----|------|
| Env reward | **V8 causal feet**（online SONIC counterfactual XY/clearance/support + TD outcome） |
| Path | **V8.1 PositivePath**：`r = 2.72 exp(-v²)`，`v=ReLU((e-ε)/s)` |
| Hinge | 上半身 4 项 + 下半身 **leg_ori / linvel_legs / angvel_legs**（不加 leg_pos、feet_pos、vr_feet，避与 path/online feet 重复） |
| Critic / GAE | **单 critic、单 GAE**（`PerceptiveSonicTeacherPPO`）；**一次** advantage normalization（非 per-head / 非 per-mini-batch） |
| Action | **12D legs-only** Δa |
| Exploration | `init_noise_std=0.08`，`min_noise_std=0.02`（12 维一致） |
| Residual aux | **关闭**（`residual_magnitude_coef=0`，`flat_identity_coef=0`） |
| PPO 优化 | **保持**原 KLSafe/V4B：`num_learning_epochs=5`，`clip_param=0.2`，`desired_kl=0.01`，`schedule=adaptive` |
| Motion reload | **`motion_resample_interval=250`（默认开启换批）** |
| Runner | `PerceptiveSonicTeacherV8PositivePathRunnerCfg` |

- Path 已改为高斯核：`r = 2.72 exp(-v²)`（同 dead zone；去掉 `1−clip(C)` / `cost_cap`）
- 局部 path 在死区内仍为满奖；大误差平滑衰减，无硬截断 kink
- feet:path 名义权重仍 4.08:2.72（项上界量级随 kernel 形态变化）
- 旧 id `…-PositivePath-…-FixedBatch` / `…-TripleGAE` 已弃用；原 V8 Causal TripleGAE task 仍保留作坍塌对照

#### 断言：换批不是训练病态的原因

`motion_resample_interval=250` 会在换批边界造成 KL 尖峰，这是**可观测现象**，但**不是** LegsOnly/原 V8 病态的充分原因：

1. RewardV1 **LegsOnly FixedBatch**（`interval=0`，全程不换批）训到 ~1824 仍出现 KL≈0.014 / LR 贴地板、legs std 自 0.16 **降**到 ~0.087。
2. 因此：**关掉换批并不能根治** KL/LR 与探索坍缩；V8.1 **恢复默认 250 换批**，把诊断焦点放在 reward 符号、critic 契约与 survival，而不是 motion reload。

#### 验证

- 聚焦测试含 PositivePath + 单 critic / std / **250 换批** / aux=0 / causal feet 契约
- **GPU0 20-it smoke（当前默认）通过**：tmux `pecp_v81_positivepath_smoke20_g0`；run `2026-08-21_15-59-30_*_v8_positivepath_smoke20_g0`；launch `logs/launch/pecp_v81_positivepath_smoke20_g0_20260821_155913.log`；`EXIT_CODE=0`
  - dump：`PerceptiveSonicTeacherPPO`、`motion_resample_interval=250`、aux=0、legs 12D、`init/min_std=0.08/0.02`、path `weight=2.72` + causal feet
  - 中段已见 `track_path_preservation≈+0.28`、mean_reward≈3.7；无 Traceback

#### 尚未做（明确排序）

1. **GPU0 1k 探针已开**：tmux `pecp_v81_positivepath_1k_probe_g0`；run `2026-08-21_16-51-48_*_v8_positivepath_1k_probe_scratch_g0`；launch `logs/launch/pecp_v81_positivepath_1k_probe_g0_20260821_165130.log`。已过 it0；`illegal_contact` 在表中（threshold=50）；早相 termination 占比约 0.17–0.23（观察即可）。
2. 下一刀仍视 1k 探针方向：survival / curriculum 再调。
3. **不要**直接 20k。

*最后更新：2026-08-21 16:55（启动 V8.1 1k probe @GPU0）*

### 2026-08-21 15:40：停 GPU0 LegsOnly + GPU1 原 V8；诊断结论

按要求停止两路训练。停后复核：相关 tmux 已无、`train.py` 进程为空，GPU0/1 显存已释放。run 目录与 checkpoint **保留**。

#### 停训终点（TB `Curriculum/terrain_levels` 锚点）

| run | end it | 末 ckpt | terrain | mean_reward | KL | LR | legs_std / std_min | bad_ori / motion_TO |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| LegsOnly FixedBatch g0 | 1824 | `model_1500` | 1.95 | 15.4 | 0.0137 | 1.1e-5 | 0.087 / 0.029 | 0.25 / 0.73 |
| 原 V8 Causal g1 | 1222 | `model_1000` | 3.63 | −42.7 | 0.0148 | 1.1e-5 | 0.054 / 0.016 | 0.51 / 0.48 |

对照：同日停训的 RewardV1 29D（`…rewardv1_triplegae_20k_scratch_g0` @4749）legs_std 末约 **0.17–0.21 量级抬升**；LegsOnly 从开训 ≈0.16 降到 ≈0.087，min std 到 ≈0.029。固定 `motion_resample_boundary=0` 全程成立，故本批现象**不能**再归因于 250-iter 换批。

#### 断言（用户确认）

1. **V7 LegsOnly 未改善 KL/LR 病态**：mean KL 仍钉在 ≈0.014 工作点；后 100 it LR 均值 ≈7e-6，全程 LR 贴地占比 ≈18%。收窄到 12D + 取消换批 **不足以** 解除早期/中期调度病态。
2. **相对全身残差，腿部 std 训练中大幅下降**：探索收缩集中在真正可动的 hip/knee/ankle；与旧 29D「腿部 std 抬升、上肢塌缩主导 KL」不同，但同样是病态放大器（更小 σ → 同等 Δμ 的 KL 更大）。
3. **terrain level 未拉开**：LegsOnly 停在 ≈1.95，明显低于同期原 V7 长训已达的 3.7–4.8 带，也未相对 RewardV1 早中期形成优势。
4. **原 V8 视作训练坍塌**：负 Path living cost 主导（mean_reward 长期大负）、`bad_orientation`≈0.51 与 ep_len≈215、legs_std/min 更快收缩；因果 feet 项虽有局部信号，整体不可作为可续训基线。后续只以 **V8.1 PositivePath**（及后续 survival/头权重修正）为候选，不 resume 本目录。

当前无训练进程。GPU 全部空闲。V8.1 默认已确认：**causal feet + PositivePath；单 critic/GAE；12D；std 0.08/0.02；aux=0；原 PPO epoch/clip/KL；`motion_resample_interval=250`（换批非病态主因）**。下一步：短 smoke → 300–500 iter 探针 → 少量 survival 约束。

### 2026-08-21：V8.2 SonicNeed（safe-target / need gate → 校准后 `S_sonic`）

**结论（保留）**：主导 feet terrain 正奖励已是 SONIC-relative improvement；path / touchdown / slip·impact·illegal **故意保持绝对**，不把全部 reward 差分化。

**审核修复（同日，阻断项）**：

1. **Zero-residual 分支校准**：PPO 对 labeled TD 额外评 `features_with_zero_residual_history` → `contact_pred_sonic_{xy_median,rho_err,unsafe_recall,...}`；`g_pred` 在出现 sonic 指标后必须 **teacher∩sonic** 都过 EMA 才打开。
2. **Ramp 不再硬切换**：latch 时冻结 `latched_pred_gate=g_pred`，`need_eff = g_pred·f(S_best−S_center)·used_sonic`。
3. **逐事件可信度**：σ 上界、可达距离 `‖μ−foot‖≤vT+m`、prediction freshness（`_contact_pred_step`）。
4. **Fallback**：Sonic 不可信 → `need=0`（只剩 Path/survival），**不再**用 `S_ref` 当 need 基线。
5. **文档**：中心分为 `S(p_sonic, q_ref-prior)`（鞋印 yaw 仍用 reference prior）。

Task：`…FootholdActualV82-SonicNeed-LegsOnly`  
实现：`resolve_sonic_gated_search_center` + sonic gate EMA + 真实 resolver 单测  
**仍建议**：正式 probe 前先做短 Isaac smoke；完整 frozen-SONIC rollout 分桶校准可作为后续独立作业。

### 2026-08-25：Repaired Key-Body Guidance（Phase-A-only）

落地独立 task，绕开 Phase C IK 热路径瓶颈：

| 项 | 取值 |
|----|------|
| Task | `…-KeyBodyGuidance-LegsOnly` |
| Hotpath | `enable_tcrs_hotpath=True` + `tcrs_phase_a_only=True` |
| RSI | **raw**（几何 finalize only；不写 repaired pose） |
| Dirty | `env_ids ∩ repair_dirty`（禁止全局 `where`） |
| Resample | 仅 reset；`terminate_on_motion_complete=True`；中途 resample → raise |
| Rewards | `kb_pelvis_pos` / `kb_foot_*` / `kb_contact_timing` 主导；弱 raw hinge |
| Curriculum | `terrain_levels_keybody_guidance`：几何完成度 + 物理 KB 误差；per-type **quantile** frontier replay |
| Runner | `PerceptiveSonicTeacherKeyBodyGuidanceRunnerCfg`（同 V8.1 12-DoF） |

单测：`pytest tests/test_tcrs_hotpath.py`（含 frame-alignment / dirty∩reset / phase_a_only 源码断言）。  
TCRS 细节：`docs/tcrs_trajectory_repair.md` §Key-body guidance。  
**技术文档**：`docs/perceptive_sonic_keybody_guidance_doc.md`（归档路径 `perceptive_sonic_keybody_guidance_doc.md`）。

#### 起训前修复（长训阻断项，已合入）

| # | 症状 | 根因 | 修复 |
|---|------|------|------|
| 1 | CurrTerm `ValueError: expects mandatory … '_ignored'` | Isaac Lab 把签名里的 `**_ignored` 当必填 | 去掉；`asset_cfg` 用 `del` 保留兼容 |
| 2 | `size a (30) vs b (2)` @ `keybody_metrics` | `SceneEntityCfg.body_ids` 默认 `slice(None)`，`is None` 跳过 resolve | `ensure_two_foot_entity`：slice/长度≠2 强制 resolve |
| 3 | `hi.clamp(lo, max_row)` TypeError | Tensor min + int max 非法 | `_frontier_level_bounds`：Tensor-only clamp / `maximum` |

#### 正式 20k scratch（GPU2）

```bash
SESSION=pecp_kb_guidance_curr_20k_g2
LOG=logs/launch/pecp_kb_guidance_curr_20k_g2_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs/launch

tmux new-session -d -s "${SESSION}" -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-LegsOnly \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_kb_guidance_quantile_frontier_curr_20k_scratch_g2 \
  --logger=tensorboard \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.tcrs_chunk_size=4096 \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'
```

| 项 | 取值 |
|----|------|
| Run | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-08-25_21-48-21_pecp_kb_guidance_quantile_frontier_curr_20k_scratch_g2` |
| Launch | `logs/launch/pecp_kb_guidance_curr_20k_g2_20260825_210457.log`（成功段 kit≈21:48） |
| Motion | v4 **train** split；`max_num_load_motions=2048`；`tcrs_chunk_size=4096` |
| Episode | 20 s；`terminate_on_motion_complete=True` |
| 网络 | Intent + Event-GRU64；12-D legs Δa；std 0.08/0.02；单 critic PPO；aux=0；`motion_resample_interval=250` |
| 末 ckpt | `model_1249.pt`（同目录另有 `model_1000` / `999` / …） |
| TB CSV | `…/tb_scalars_stride10_trainstep.csv`（`--end-step-tag Curriculum/terrain_levels`） |
| 状态 | **已停 / v1 结论已写**（见下） |

早相（it0→11，launch log）：`mean_reward` 0.8→≈9；`Curriculum/terrain_levels` 仍≈0.02（极早）；`frontier_replay_rate`≈0.012；`hard_fail_rate` 开训偏高属预期。

#### v1 长训结论（2026-08-26）

**总评**：不是彻底失败。更准确地说——**KB Guidance 已证明 reward 与 PPO 能正常学习**，但 **curriculum + termination 把 terrain progression 卡住**，同时 foot/pelvis tracking 在早期改善后进入平台。

方法链路本身成立：

```text
raw motion → Phase-A terrain repair → pelvis / sole / contact continuous targets
  → reward + critic supervision → 12-D leg residual PPO
```

相对旧 V8，**PPO 训练健康度实际上更好**。

##### 已验证有效

1. **KB reward 可被策略学习**（早期四项主导正项均明显上升，非死 reward）  
   - v1 主导项：`kb_pelvis_pos` / `kb_foot_xy` / `kb_foot_clearance` / `kb_contact_timing`  
   - 后期典型物理指标：

| 项 | 后期表现 | 判断 |
|----|----------|------|
| pelvis tracking error | ~0.31 m | 有学习，但平台较早 |
| foot XY error | ~0.31 m | 有学习，精度不够 |
| contact agreement | ~0.74 | 最好，已较稳定 |
| under-clearance | ~0.61 | 最差；需重构 reward 语义 |

→ Phase-A supervision 有用；**contact schedule 尤其证明策略能利用**。

2. **PPO health 优于旧 V8**（重要正面结果）  
   - KB 与旧 V8：`KL ≈ 0.013–0.015`（表面相似）  
   - 旧 V8：std 持续降、actor grad 持续升、adaptive LR 压到 ~2e-5  
   - 当前 KB：`std ≈ 0.09–0.10` 稳；actor grad ≈1；LR 仍可维持 ~4e-5–6e-5；KL 可控  

**解读**：KL 是 adaptive scheduler 控制量；LR 是维持该 KL 的代价。KB 可用更大 LR 维持相近 KL → policy update 条件明显好于 V8。  
**断言**：目前**没有理由改 PPO 主参数**。

##### 主问题：curriculum 过严且过复杂

v1 课程逻辑近似：

- promote：`finish ∧ pelvis ∧ foot ∧ contact ∧ clearance ∧ safety`
- demote：`hard_fail ∨ pelvis_bad ∨ foot_bad ∨ clearance_bad ∨ contact_bad ∨ …`

结果：early training `move_up` 极低、`move_down` 极高，**terrain level 长期接近 L0**。  
本质是在要求「所有 KB 指标都优秀才能升级，任一项不好就降级」——对仍在学 terrain adaptation 的策略过严。

##### 不改 / 已否决方向

- 不因「KL≈V8」去拧 PPO（见上）
- 不把 v1 判为 reward 死区或 Phase-A 无效
- **不可**用 v1 ckpt resume 到 v2（obs / reward / curriculum 结构已变）

---

### 2026-08-26：KB Guidance v2 → V2.1 代码与运行进度

相对 v1 长训代码，本会话合入下列改动（env 已抽到独立 `kb_guidance_env.py`）。**用户自行起训**；下方命令块为模板。

#### A. Env / 工程整理

| 改动 | 说明 |
|------|------|
| 独立 cfg | `kb_guidance_env.py`：train/eval 直接继承 `PerceptiveSonicEnvCfg` / `EvalEnvCfg`，不再挂 V4–V8 foothold MRO |
| Gym 注册 | task entry point → `kb_guidance_env:PerceptiveSonicKeyBodyGuidanceLegsOnly{Env,Eval}EnvCfg` |
| Reward 展开 | `PerceptiveSonicKeyBodyGuidanceRewardsCfg` 只列有效项（无深层 reward 继承） |

#### B. Reward 语义（v2）

| 项 | weight | 说明 |
|----|--------|------|
| `kb_pelvis_pos` | +2.5 | 真 Gaussian `exp(-0.5 (err/σ)²)`；σ=0.20 |
| `kb_foot_pos_3d` | +4.5 | **合并**原 `kb_foot_xy`(+3) + `kb_foot_clearance`(+1.5)；各向异性 3D：`e²=(dx/σx)²+(dy/σy)²+(dz/σz)²`，默认 σx=0.10 / σy=0.08 / σz=0.15 |
| `kb_contact_timing` | +1.0 | 不变 |
| `track_path_preservation` | +0.4 | 弱 raw path；固定 `eps/scale_s`，**不再**按 terrain difficulty 门控 |

旧 `keybody_foot_xy_tracking` / `keybody_foot_clearance_tracking` 仍保留供 ablation，默认 cfg 不再挂。

#### C. Curriculum（回应 v1「过严」）

| 项 | v1 | v2 |
|----|----|----|
| Promote / demote 依据 | 几何完成度 **∧** 多物理 KB 门（pelvis/foot/contact/clearance/…） | **仅** episode-segment path 完成度 streak |
| Progress | （旧几何/物理混合） | `max_t(s_proj)/s_end`（RSI 对齐轨迹；`cumlen[0]=0`） |
| 成功 / 失败 | 多门 AND / OR | `path_frac≥0.65` → success streak；`<0.30` → fail streak（需 `ref_moving`） |
| Streak | — | 连续 3 成功 +1 level；连续 3 失败 −1 |
| Hard fail | 参与 demote | **中性**（不 demote） |
| 非 traversal | — | `s_end < min_ref_travel`：stay，清 streak |
| Frontier replay | quantile frontier（`frontier_frac≈0.12`） | 默认 **`frontier_frac=0.0`**（单一升降规则） |

实现：`mdp/curriculums.py` + `keybody_metrics` 的 `kb_path_s_max` / `kb_path_s_end`；`keybody_gates` 仍记 TB。

#### D. Actor：terrain adaptation intent

| 项 | 取值 |
|----|------|
| Obs group | `control_intent` ← `kb_terrain_adapt_intent` |
| 内容 | `(N,9)` = `[Δpelvis_xyz, Δsole_L_xyz, Δsole_R_xyz]` = **repaired − raw**（sole = ankle⊕`SOLE_OFFSET_LOCAL`） |
| Gate / clip | × `tcrs_valid·kb_confidence`；clip `[-1,1]` |
| 网络 | `PerceptiveSonicTeacherKeyBodyGuidanceActorCriticCfg`：`perceptive_obs_groups` 增加 `control_intent`（与 Event-GRU / cross-attn 并列进 Adaptor query） |

→ 不可与 v1 ckpt 混用（多 9 维 intent）。

#### E. 建议 v2 起训模板（用户自启；勿 resume v1）

```bash
SESSION=pecp_kb_guidance_v2_20k_g2
LOG=logs/launch/pecp_kb_guidance_v2_20k_g2_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs/launch

tmux new-session -d -s "${SESSION}" -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-LegsOnly \
  --num_envs=4096 --max_iterations=20000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_kb_guidance_v2_foot3d_adaptintent_streak_curr_20k_scratch_g2 \
  --logger=tensorboard \
  env.episode_length_s=10.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.tcrs_chunk_size=4096 \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'
```

**v2 起训后优先盯**：`Curriculum/terrain_levels` 是否离开 L0；`move_up`/`move_down`；`kb_foot_pos_3d` / pelvis / contact；PPO `std` / `LR` / `KL`（预期仍保持 v1 健康区）；`control_intent` 非零且随 terrain 变化。

单测：`pytest tests/test_keybody_curriculum.py`（8 passed）。  
技术文档：`docs/perceptive_sonic_keybody_guidance_doc.md`（归档路径 `perceptive_sonic_keybody_guidance_doc.md`）。

---

### 2026-08-26 晚：KB V2.1 curriculum 与三条受控 2k 对照

#### V2.1 curriculum resume（GPU2）

V2 的 path-only curriculum 在同一 motion batch 内出现“terrain 持续线性上升、但 KB pelvis/foot tracking 缓慢下降”的迹象。V2.1 只调整**升级许可**，不恢复旧版多项降级：

- `success_streak: 3 → 5`；`fail_streak=3` 不变；
- `path_frac ≥ 0.65` 仍提供 promote candidate；
- 仅当 raw Gaussian `pelvis_kernel ≥ 0.152` 且 `foot3d_kernel ≥ 0.067` 时，candidate 才累计升级 streak；
- `path_frac < 0.30` 才能触发 demotion；KB quality 不足只会 **stay**，绝不单独 demote；
- raw kernel 由 reward 内部记录，阈值不随 `2.5/4.5` reward weight 改变。

运行：`pecp_kb_v21_g2`，从 V2 `model_249.pt` resume 到 `…/2026-08-26_15-37-55_kbv21`。motion family / time-bin failure sampling 状态随 checkpoint 恢复；运行时仍每 250 iter 换 2048-motion active batch。

#### 三条 V2.1 2k scratch 对照

三条均使用 v4 train split、4096 env、10 s episode、2048 active motions、TCRS Phase-A-only 和相同 V2.1 curriculum。目的不是直接冲长训成绩，而是在不同时改变 reward、观测、PPO 的前提下归因。

| run / GPU | 唯一变量 | 保持不变 | 验收重点 |
|---|---|---|---|
| `kbcore` / G0 | 移除旧 residual 时代的 `track_hinge_upper_pos`、`track_hinge_upper_ori`、`track_hinge_leg_ori` | KB pelvis/foot3D/contact/path、anchor+leg-velocity hinge、全部接触 safety、termination、PPO | 主 reward/KL 是否更一致，且 bad orientation 不恶化 |
| `kbfuture` / G3 | **36-D current+future intent**：保留当前 9-D `control_intent`，再追加 `+0.10/+0.20/+0.40 s` 的 27-D repaired−raw pelvis/L/R sole delta；actor 与 critic 均接收同一 command | reward、TCRS、curriculum、PPO | foot3D、bad orientation、residual efficiency、KL/LR；测试前瞻信息而非额外 reward |
| `kbppo3` / G4 | `num_learning_epochs: 5 → 3` | env、obs、reward、action std、LR/KL schedule、motion reload | KL p90 / clip fraction / LR-floor 是否下降，以及 KB/path 能力是否保持 |
| `kbactor512` / G5 | actor embed=512、proprio `930→1024→512`、GRU=128、8 heads | critic、env、obs、reward、curriculum、PPO | policy capacity 是否改善 KB tracking / residual efficiency，且不恶化 KL/LR |
| `kbcritic1024` / G6 | critic `1084→1024→512→512→1` | actor、env、obs、reward、curriculum、PPO | explained variance、advantage variance、KL p90、clip fraction、LR floor |

Future Relative 的 raw/repaired trajectory 均来自同一个 RSI-aligned TCRS segment；未来索引超过 segment 时 clamp 到终帧，避免 padded buffer 或跨 motion 读取。它不使用 ref motion 作为 tracking reward，只作为 actor 的 phase/terrain correction 先验。

GPU3 的 27-D future-only `kbfuture` 已在约 iter 318 停止；它缺少当前 9-D command，不能作为该能力假设的有效对照。替换版保留当前 9-D，并追加三段 future 9-D；二者均以当前 robot-root frame 表达，且不改变 reward/critic target。critic 额外接收该完整 36-D command，避免 value 在 actor 可见 future state 上部分可观测。

Actor Large 的实现同时移除了 Intent adaptor 内部对 proprio hidden width 的旧 `min(2×embed, 512)` 截断；baseline embed=256 的实际网络不变，而 embed=512 现在严格为 `930→1024→512`。Critic Large 保持当前 V2.1 的 1084-D privileged input；用户原记的 `2084` 未在 env 中存在，故未通过补零伪造额外输入。

*最后更新：2026-08-26（KB V2.1 运行中；G0/G3/G4 受控 2k 对照已启动，G3 首次 camera-cfg 失败已修复重启）*

---

### 2026-08-27：KB 优化病态 instrumentation（已实现，model_249 resume）

六条 KB run 均观察到 KL 右尾升高、adaptive actor LR 触底。此轮**不改 reward、网络、动作空间或 PPO 数值超参**；先记录造成 `σ` 收缩、`μ` 扩张与 LR floor 的机制。

2026-08-27 已从各变体的 `model_249.pt` 正式恢复，并追加 5,000 次更新（日志显示终点为 `5249`），而不是接续已进入失稳中后期的最新 checkpoint：`kbv21diag` (GPU2；其 source 是 V2 的 `model_249.pt`)、`kbcorediag` (GPU0)、`kbfuturediag` (GPU3)、`kbppo3diag` (GPU4)、`kbactor512diag` (GPU5)、`kbcritic1024diag` (GPU6)。为不向诊断引入额外冲击，resume 保留 checkpoint 中 adaptive actor LR；critic LR 仍遵从当前配置。

新增 TB 指标：

- `Optimization/std/std_per_joint/<joint>`；
  `Optimization/std/logstd_grad_surrogate_per_joint/<joint>`；
  `Optimization/std/logstd_grad_entropy_per_joint/<joint>`。后两项是实际 PPO loss 在 log-std 坐标的有符号梯度；当前 direct-std 参数采用 `σ·dL/dσ` 投影，因此与未来 native log-std 可比。
- `Optimization/mu/delta_mu_abs_per_joint/<joint>`；
  `delta_mu_over_std_per_joint/<joint>`；`kl_mu_per_joint/<joint>`。均为 rollout old policy 到每次 PPO minibatch current policy 的平均量。
- `Optimization/value/explained_variance`；`advantage_std/p90/p99`；`critic_target_std`。
- `Optimization/return/return_mean/std/p90/p99`，以及
  `Optimization/return/terrain_level_<L>/mean|std`。level 在 `env.step` 前捕获并写入 rollout sidecar，避免 episode reset 升/降级后错配 transition。
- `Optimization/lr/lr_floor_fraction_100|500`：actor LR 在 update 结束时处于 `adaptive_lr_min` 的滑窗比例。该历史会随新 checkpoint 保存/恢复。

此外，KB Guidance 的 actor LR resume 改为保留 checkpoint optimizer 中的动态 LR；过去的 resume 会强制设回配置初值 `1e-4`，这会对 LR-floor 诊断引入人为跳变。critic LR 和 LR min/max 仍由当前 cfg 重设。

#### 诊断第一轮停训与 V2.1-only 第二轮（2026-08-27）

第一轮六条从 `model_249` 的诊断 resume 已按要求全部停止（约 640--660 iter；目录和 CSV 保留）。Core / Future / PPO3 / Actor512 / Critic1024 不再重启：它们在当前窗口没有显示出足够独特的机制差异。

第一轮得到的直接优化证据是：整体 surrogate 的 `dL/dlogσ` 为正、且超过 entropy 的 `-5e-4`，12-D global std 因而收缩；当前 KL 约 98% 来自 μ 项，且同一 rollout 的末 epoch KL 高于首 epoch。它**尚未**回答“哪些状态在主导 σ 收缩”。

第二轮只从同一 V2 source `model_249.pt` 重启 V2.1，并新增：

- `Optimization/std_grad/{adapt_intent_low,adapt_intent_high,flight,stance,terrain_L*}`：每 50 PPO update 抽一个真实 minibatch 的条件 surrogate `dL/dlogσ`；`Optimization/std_grad_samples/*` 同时报告样本数。KB 没有持续更新的 FootholdActual event-need gate，故以 actor 实际看到的 TCRS `control_intent` 最大三点位移作为语义正确的 correction-demand：low `≤0.02 m`，high `≥0.10 m`，不伪称 `need`。
- `Optimization/adaptive_lr/minibatch_kl_mean|max|gt_0p02_fraction|lt_0p005_fraction|down_trigger_fraction|up_trigger_fraction`：所有 20 个 PPO minibatch 的**batch-mean** KL 和真实 scheduler 触发比例，避免将 sample-wise `Loss/kl_p90` 误解为 scheduler 输入。
- `Optimization/value/advantage_*` 改读原始 GAE：在 storage 标准化前保存 `returns-values`；之前恒约 1 的 std/p90 是 post-normalization，不能用于分布诊断。

#### KB Guidance PPO 完整独立配置

`PerceptiveSonicTeacherKeyBodyGuidancePPOCfg` 现直接继承 `RslRlPpoAlgorithmCfg`，不再继承 V6/V7/V8 历史 PPO cfg。`PPOGuard` 只继承它并唯一覆盖 `num_learning_epochs=3`。

| 类别 | 超参 | 值 |
|---|---|---:|
| rollout/update | `num_steps_per_env`（runner） | 24 |
| rollout/update | `num_learning_epochs` / `num_mini_batches` | 5 / 4 |
| PPO | `clip_param` / `gamma` / `lam` | 0.2 / 0.99 / 0.95 |
| PPO | `normalize_advantage_per_mini_batch` | false |
| actor | `learning_rate` / schedule | `1e-4` / adaptive |
| KL adapt | `desired_kl` / `adaptive_lr_min` / `adaptive_lr_max` | `0.01` / `5e-6` / `2e-4` |
| critic | `critic_learning_rate` / `value_loss_coef` / clipped value | `1e-3` / 1.0 / true |
| exploration | `entropy_coef` / `max_grad_norm` | `5e-4` / 1.0 |
| PPO residual aux | magnitude / velocity / acceleration / flat identity | all `0.0` |
| optional PPO | RND / symmetry | both disabled |
| contact predictor | enabled / LR / epochs / batch | true / `1e-3` / 2 / 4096 |
| contact predictor loss | tau / rho / unsafe / unsafe pos weight / XY unsafe NLL | 1 / 1 / 1 / 4 / 1 |
| actor-head gradient audit | `gradient_diag_interval` | 50 |

---

### 2026-08-27 晚：KB 机制诊断的当前运行矩阵

第一轮六个变体的同步 resume 已停止；保留其 CSV 作为历史窗口。当前不是继续扩大旧对照，而是围绕三个可区分的问题运行七条 5k 轨迹：

1. `σ` 收缩是否来自共享 Gaussian/entropy 配置；
2. KL/LR 病态是否在任务、motion diversity 或 terrain curriculum 降到极简后仍出现；
3. V2 path-only 快速课程是否确实存在“低难度先适应、课程先推进、随后 tracking 退化、最后才恢复”的时序。

| run / GPU | 起点与控制变量 | 训练分布 / curriculum | 主要判读 |
|---|---|---|---|
| `kbv21diag2` / G2 | 从 V2 source `model_249.pt` resume，目标 iter 5249 | V2.1：2048 active motions、250 iter reload、failure sampling 保持 | state-conditional `σ` gradient 与 adaptive-LR 真实 trigger |
| `fixed32l5` / G3 | scratch，baseline entropy | 固定 32 条合理 locomotion；inverse-pyramid-stairs **L5**；无 curriculum、无 reload、failure sampling off | 剥离 motion / terrain 变动后，PPO 几何是否仍恶化 |
| `fixed1l5` / G4 | scratch，baseline entropy | 单 normal-walk；同一 fixed L5；无 curriculum、无 reload、failure sampling off；RSI 仍随机 | 最小 motion task 下是否仍有同一优化症状 |
| `kbent5e3` / G5 | scratch；唯一差异 `entropy_coef=5e-3` | 标准 V2.1 | entropy 对 std collapse、KL right tail 与能力的因果作用 |
| `kbresinit01` / G6 | scratch；残差均值头输出 RMS≈0.1 的零均值随机初始化 | 标准 V2.1 | 排查零残差初始化是否制造早期探索/条件化瓶颈 |
| `kbv2c70ent` / G7 | scratch；`entropy_coef=5e-3` | V2 path-only：up 0.70 / down 0.30 / success/fail streak 3；无 KB promote gate | 复现/否证“课程快于 KB tracking”的时序假设 |
| `kbv2c70l5ent` / G0 | scratch；同 G7 | 第一个 curriculum reset 强制 L5，之后与 G7 相同 | 去掉 L0–L4 暖身是否改变同一时序 |

共同条件：4096 env、10 s episode、Phase-A-only TCRS、12-D legs-only `Δa`、随机 RSI、单 critic / 单 GAE、PPO 5 epoch × 4 minibatch（仅本表未标明者例外），motion lib = v4 train。fixed L5 是 inverse-pyramid-stairs 离散第 5 level：实际 step height **12 cm**（vertical 5 mm grid；连续公式近似 12.47 cm）。

#### 本轮统一 diagnostic 契约

所有当前 run 都记录下列项；不是所有项每 iteration 都写（条件梯度按 `gradient_diag_interval=50`），以免 TB 被无意义的高频 joint×bucket 笛卡尔积淹没。

- Gaussian / PPO：per-joint std，surrogate 与 entropy 的 signed `dL/dlogσ`，`Δμ`、`Δμ/σ`、μ-KL，KL mean/p50/p90/max、pre-update、μ/std 分解、首末 epoch、top-K dimension / clip fraction / actor+std grad norm / std-at-floor；以及 batch-mean KL 的 `>0.02`、`<0.005` 与 adaptive LR up/down trigger fraction。
- Value / return：raw（标准化前）GAE advantage 的 std/p90/p99，explained variance，critic-target std，return mean/std/p90/p99 与 terrain-level return mean/std。
- Residual 行为：`μΔa` 与 sampled `Δa` 的 global/joint-group、flight/stance、low/high TCRS correction-demand、terrain 与 motion-family 单轴桶；frozen SONIC 与 final action angle 的时序；task/terrain/safety advantage 与梯度 audit。
- `σ` 条件梯度：以 `control_intent` 三个三维位移最大范数界定 correction demand（low `≤0.02 m`、high `≥0.10 m`）；不把它误写成 FootholdActual 的 event need gate。并按 flight/stance 和 terrain level 记录。

#### 早期 TB（仅约 iter 100–220，非中期结论）

高熵三条与 baseline-entropy 三条已经出现一致、但只说明探索几何的差异：

| 组 | entropy（早→当前） | mean std（早→当前） | 直接读法 |
|---|---:|---:|---|
| baseline `fixed32l5/fixed1l5/resinit01` | 约 `-13` → 更负 | 约 `0.08` → `0.074–0.080` | surrogate 的压缩梯度已超过 `-5e-4` entropy 项，std 开始收缩 |
| high entropy `kbent5e3/kbv2c70ent/kbv2c70l5ent` | 约 `-12.5` → `-8.7…-9.2` | 约 `0.086–0.089` → `0.112–0.117` | entropy 梯度量级足以反转早期 std 收缩，策略分布扩张 |

这**尚不表示**高熵已解决 KL/LR：在该窗口 `kbent5e3` 的 KL 与 p90/clip 并未低于同阶段 normal-entropy 对照，且 KL 主要仍为 μ 项。G7 中 terrain 大致 `0.13→0.88→1.65` 时，foot3D 约 `0.385→0.410→0.375`、bad orientation 约 `0.15→0.19→0.22`，与“课程可能快于 tracking”相容，但受 V2 course 与高熵共同改变的混杂，不能据此下定论。至少运行到约 iter 500，并比较固定-L5 与标准课程之后，才判断它们对后期 KL right tail / LR floor 的影响。

**当前工作结论**：低 entropy 下的 `σ` 收缩已由梯度符号直接支持；但“首先改变的状态分布因素”与“导致 μ-KL/right-tail 的充分条件”仍未判定。此轮不据早相再改 PPO、reward 或 critic。

---

### 2026-08-28：七条 KB run 的 1.5k–2.4k TB 横向诊断

全部 run 均已重新导出 stride-1 train-step CSV；所有当前 TB scalar 的相对训练阶段统计（`0–249 / 250–999 / 1000+`）见：

- `artifacts/kb_tb_analysis_20260828/cross_run_stage_scalar_stats.csv`（6,158 rows，**all tags**）；
- `…/cross_run_vs_v21_stage_deltas.csv`（相对 V2.1）；
- `…/v21_full_history_stage_scalar_stats.csv`。

V2.1 是从 `model_249.pt` resume，故跨 run 的绝对 early 数值不与 scratch iter-0 混称；纵向趋势与共同 relative window 才是本节证据。

#### 直接证据：baseline Gaussian 的压缩与 μ 主导 KL

对 12 个 active leg joints 求均值的 signed `dL/dlogσ`（正号 = optimizer 将压低 σ）如下。baseline entropy 梯度固定为 `−5e-4`：

| run | early net | middle net | late net | 结果 |
|---|---:|---:|---:|---|
| `kbv21diag2` | +0.00024 | +0.00038 | +0.00056 | std `0.0698→0.0599→0.0399` |
| `fixed32l5` | +0.00009 | +0.00013 | +0.00018 | std `0.0799→0.0648→0.0499` |
| `fixed1l5` | +0.00037 | +0.00028 | +0.00037 | std `0.0746→0.0537→0.0345` |
| `kbresinit01` | +0.00032 | +0.00028 | +0.00054 | std `0.0745→0.0640→0.0452` |

三条 `entropy_coef=5e-3` 对照的 net gradient 则各阶段均为负（约 `−0.001…−0.0023`），std 分别扩至约 `0.46`。因此“baseline entropy 无法抵消 surrogate 的全局 σ 压缩”已由实际梯度符号支持；高 entropy 可以反转 σ 演化，但不是完整修复。

所有 run 的 KL 仍近乎由 μ 项构成：late `KL≈0.0138–0.0147`、`KL_μ≈0.0136–0.0145`、`KL_σ≈1.2–1.8e-4`，KL p90 约 `0.027–0.030`。`Δμ/σ` 的 per-update mean 没有持续上升（约 `0.03–0.035`），原因是 adaptive LR 已通过降速将其压住；这不是“没有 μ 压力”的证据。其代价是 baseline LR 典型降至 `1.3–1.7e-5`，actor grad 上升约 2–4 倍，且 minibatch down trigger 长期略多于 up trigger。

#### 固定任务排除项与 value/GAE 结论

`fixed32l5` 与 `fixed1l5` 都关闭 curriculum、250-iter motion reload、failure sampling，并固定 inverse-pyramid-stairs L5（12 cm）。二者仍出现 std 收缩、`|μΔa|` 上升（例如 fixed32 `0.033→0.091→0.125`）以及 LR 下移。因此 motion reload、failure sampling 与课程推进都**不是**优化病态的必要原因；课程只能是能力退化的放大器。

除 `fixed1l5` iter 254 的一次孤立异常外，raw GAE / value 没有呈现共同的先导崩溃：explained variance 多为 `0.96–0.99`，return/advantage std 没有跨 run 的持续发散。fixed1 在该点出现 `return_std≈1.02e12`、`value_loss≈1.05e24`、同时 LR 被压到 floor，下一 iter 即恢复；它是独立数值事件，不能混入全局均值，但需另行定位。当前证据不支持“critic/GAE 普遍先坏，再导致 KL”作为主因。

#### μ residual 的非选择性增长

所有设置下 `|μΔa|` 都持续上升；V2.1 为 `0.045→0.069→0.102`，fixed32 为 `0.033→0.091→0.125`，高 entropy V2.1 为 `0.035→0.213→0.348`。高 entropy 虽保住 exploration，却同时显著放大 mean residual 与 SONIC-final angle，因而没有消除 μ-KL right-tail / LR 压力。

在 V2.1 late window，terrain marginal `|μΔa|` 仅约 `0.100–0.103`（range <3%），flight/stance 也接近 `0.102/0.105`。这指向目前的 mean residual 更像全局 SONIC 偏离，而非只在 terrain correction 状态被打开。注意 `Authority/Need/*` 仍读 legacy FootholdActual V4 state，在 KB task 中**不**是有效 correction-demand 证据；不得用其判断 low/high intent authority。正确的 TCRS `control_intent` low/high 目前只覆盖抽样 minibatch 的 σ-gradient，尚未覆盖 μ authority。

#### 课程与高 entropy 的能力读法

V2 path-only 高 entropy (`kbv2c70ent`) terrain 已 `1.64→5.69→7.26`，同时 pelvis `0.482→0.364→0.324`、foot `0.371→0.269→0.226`、bad orientation `0.23→0.42`。Start-L5 版本从约 L6 出发仍继续退化至 bad orientation `≈0.51`，没有出现“难度适应后 tracking 恢复”。故快速 V2 curriculum 的确快于 KB tracking；但 fixed L5 仍复现 Gaussian/LR 过程，说明它不是后者的根因。

#### 当前机制结论与边界

现已可在**优化动力学**层面记录下列链路：

```text
shared state-independent per-joint Gaussian std + weak baseline entropy
  → persistent net σ-compression gradient
  → std 收缩（固定任务也成立）
  + mean residual 在几乎所有状态持续增大
  → μ-KL right tail 触发 minibatch adaptive-LR 降速
  → 低 LR、窄 σ、非选择性 residual drift 的训练稳态
```

尚未闭合的第一因是“究竟哪些**语义状态**使 surrogate 压缩 σ，以及为何 μ 未按 correction demand/phase/terrain 选择性增长”。每 50 iter 的 conditional `std_grad` 只抽一个 minibatch，符号仍有噪声；下一轮应补同一 TCRS demand bucket 的 μ authority，不能将“easy/low-need state dominance”写成已证实结论。

---

## 2026-08-28：KB v3 实施 — ClosedLoop 上的 reward-side relevance credit

在完成 raw/TCRS 同 frame world-coordinate 对齐、并由 L5/L8 静态审计标定局部
geometry 后，新增 task：

`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V3-ClosedLoop-LegsOnly`。

V3 保留 ClosedLoop 37-D target-frame control intent、12-D legs-only residual、V2.1
curriculum、single critic/GAE 和全部 PPO 超参。它**没有**对 execution action 施加
`M(s)` 或 `tanh` residual bound，因此 PPO 仍直接在原 latent residual Gaussian 上计算
ratio / KL；但旧 FootholdActual-v4 identity 被替换为 TCRS relevance 的反向 soft
identity（这是 objective regularization，不是 action transform）。

唯一的目标改动是：`kb_pelvis_pos`、`kb_foot_pos_3d`、`kb_contact_timing` 在返回
reward 前乘以确定性

```text
quality = tcrs_valid × kb_confidence
relevance = paired(repaired − raw) local geometry + common elevation + phase
```

其中局部足部几何为 `XY` 和 `sole_z − median(pelvis_z, Lsole_z, Rsole_z)`；共同 Z
单独进入 pelvis / support credit，避免 terrain rebase 被误读为两脚的局部落脚命令。
几何输入先 soft-cap（XY 12 cm、relative Z 20 cm）再 smoothstep；最低几何 credit
保持 0.15。摆动脚从 lift-off 开始全程开放其 credit，支撑脚保留 0.30 基础 credit
并根据对侧需求/共同高程升至最多 0.80。该设计只重分配 terrain-adaptation 的
credit，不把支撑腿置零。

关键不变量：KB curriculum 的 pelvis/foot kernel buffer 在 reward gate **之前**更新，
所以 promotion quality 仍是原始 physical tracking score。旧 FootholdActual-v4
`residual_need_identity` 被显式禁用。最初的 sampled-action identity reward 也已撤回：
它会直接给 Gaussian std 一个 L2 收缩梯度，恰好反向于本轮要排除的病态。V3 改为 PPO
update 中、每腿的 actor-mean-only loss：

\[
g_i=quality\cdot credit_i,\quad
\lambda_i=0.5(1-g_i)+0.05g_i,\quad
L_{\rm id}^{\mu}=\tfrac12\sum_i\lambda_i\operatorname{mean}_{j\in i}(\mu_{\Delta a,j}^2).
\]

这在 invalid/low-relevance 状态施加 SONIC identity 压力，在强 terrain correction 状态
释放约 10× authority；它不改变物理 residual 上界或 PPO distribution，也不直接惩罚
sampling noise。TB 原始 gate diagnostics 为 `Reward/kb_v3/relevance_quality`、`…pelvis`、
`…foot`、`…foot_flight`、`…foot_stance`；PPO 侧为 `Loss/tcrs_mean_identity` 与
`Optimization/tcrs_mean_identity/{gate,lambda}`。训练前仍应先用 scratch，不从旧
ClosedLoop checkpoint resume（reward/observation/optimization contract 已变）。

#### V2.1 → V3 对照与本轮测试总览

| 维度 | V2.1 | V3 |
|---|---|---|
| actor condition | 9-D repaired−raw | ClosedLoop 37-D：repair、actual-heading error、common elevation、event clock、next-TD repair、valid/confidence |
| KB reward | absolute KB kernel × quality | 同一 kernel × quality × relevance credit |
| residual identity | legacy V4 need、`-0.01` | current TCRS per-leg mean-only PPO loss、`λ_off/on=0.5/0.05` |
| curriculum / PPO / action | V2.1 | 不变；12-D legs-only Gaussian，无 action gate |

已完成的控制测试汇总：fixed32/fixed1 证明 motion diversity、reload、failure sampling、
terrain curriculum 都不是 std-collapse/μ-KL/LR-down 的必要条件；high-entropy 证明
entropy 确能阻断 σ 收缩、但会把 μ/action drift 放大；V2/path-only 与 Start-L5 证明
课程可快于 KB tracking、却不是优化病态的根因；critic/GAE 诊断没有共同先导发散；
nonzero init、actor/critic scale、3-epoch、core/future 在当前窗口均未给出更强特异机制。
flat/L5/L8 audit 定位并修复 raw/repaired Z frame mismatch，支持用 local XY/relative-Z
与 separate common elevation 设计 V3 gate；SONIC-residual tug 不支持“prior 会自动回拉
residual”的假设。故 V3 的可检验假说是：重定向 credit 并在 off-state 强化 identity 后，
μ authority 应随 TCRS relevance 分桶，而非在 terrain/phase marginal 上近乎同幅增长。

#### Frozen SONIC 平地闭环偏差：量化结论与边界

`artifacts/frozen_sonic_flat_tcrs_audit2_20260828/` 使用 plane、4096 env、500 steps、
`residual_scale=0`，并在 raw-reference root frame 统计。它确认当前 simulator / motion
library 上 frozen SONIC 对 raw motion 存在系统性闭环偏差：`robot−raw` 的 pelvis signed
mean 为 `x=-3.5cm,z=-5.3cm`，双 sole 约 `x=-1.5cm,z=-4.5cm`；完整 9-D norm 为
`p50/mean/p90 = 19.7/38.4/96.0cm`。Phase-A target 在平地上把 pelvis Z mismatch 从
约 `-5.3cm` 变为 `+0.3cm`，使 `robot−TCRS` norm 降至 `19.1/32.2/64.6cm`。

该 norm 有显著 phase/family 长尾，不能被误写为单一恒定 SONIC bias。平地
`TCRS−raw` 的普通 locomotion family norm mean 约 `4–5cm`、p90 `7–8cm`；
`grail_terrain` / `obstacle_stair` 的 metre-scale tail 已定位，并已从 KB residual
训练池剔除。

训练解释：绝对 KB reward 在 low-relevance 状态仍会奖励补偿此类 baseline tracking
mismatch，所以它是 μ residual 全局漂移的可信原因之一；但 fixed-L5 固定任务仍有
std compression、μ-KL right-tail 与 LR down，故它不是 KL/LR 病态的唯一充分解释。
V3 的 relevance credit + inverse soft identity 具体用于阻止策略把该误差无差别学成
global Δa，而不是假设 Phase-A 或 frozen SONIC 已经完全无偏。

#### V3 identity λ 的 TB 量级复核与最终实现

V2.1 `diag2` 的 `Episode_Reward/residual_need_identity` 在 early/middle/late 都是
**0**，原因是 KB 没有有效的 FootholdActual-v4 state；故历史 cfg `-0.01` 并未形成
可用于标定的实际约束。用 V2.1 sampled `|Δa|=0.0722/0.0852/0.1014` 的零均值 Gaussian
proxy，得到每维 (E[Δa^2]\approx0.0082/0.0114/0.0161)。若直接使用原
`λ_off/on=0.01/0.001`，late low-relevance 的 per-step penalty 仅
`1.40e-4`（flight `g=.15`）或 `1.07e-4`（stance `g≈.375`），相对加权 KB 单项
`0.33–0.46` 与 mean return `≈10` 均过小。

`λ_off/on=0.5/0.05` 仍保留为初始的 10× authority-release 标定，但不再作用于 sampled
action：sampled L2 会将 \(\sigma\) 也当作残差幅值惩罚，直接强化 std-collapse。最终实现
仅在 PPO actor mean 上使用该系数；验收必须读取实际 `Loss/tcrs_mean_identity`、
`Optimization/tcrs_mean_identity/{gate,lambda}` 与按 relevance 分桶的 μ authority。

#### 2026-08-28：KB-v3 Fixed1 scratch（GPU3）

Task：`…KeyBodyGuidance-V3-ClosedLoop-Fixed1-LegsOnly`；run `kbv3fixed1`；tmux
`pecp_kb_v3_fixed1_g3`；log `logs/launch/pecp_kb_v3_fixed1_g3_20260828_171212.log`；
目录 `…/2026-08-28_17-12-30_kbv3fixed1`。

- 单 key：`neutral_walk_ff_180_R_002__A534`（v4 train，11.06 s / 554 frames）
- `max_num_load_motions=1`，`motion_family_sampling=None`，`adaptive_sampling.enable=False`
- runner `motion_resample_interval=0`；地形仍为 V2.1 PECP curriculum + 随机 RSI
- 4096 env，5000 iter，scratch（不 resume V2.1）

起训前修了两处 ClosedLoop 潜伏缺陷（此前从未真正起过 ClosedLoop/V3）：

1. `ClosedLoopObservationsCfg` 重装观测后复活了 Teacher 禁用的
   `perception/depth_image`（同 FutureLegsOnly 的 camera 陷阱）→ 在 ClosedLoop
   `__post_init__` 再次 `camera=None` / `perception=None`。
2. `kb_tcrs_next_touchdown_repair` 的 `gather` 索引写成 `(N,2,1,3)`，产出错误
   sole 布局并与 `td_valid` 广播失败 → 改为 `(N,1,2,3)` → `(N,2,3)`。

已确认：Loaded 1 motion、Learning iteration 0/1、GPU3 ≈31 GiB。

#### 2026-08-28/29：V3 Fixed1 + ent5e-3 50k 阶段性结论

对照：`kbv3fixed1ent5e3_50k`（GPU4，保留）vs `kbv3fixed1_50k` / `kbv21diag2_50k` /
`kbent5e3_50k` / `kbv2c70ent50k`（其余已停）。TB 汇总：
`artifacts/kb_tb_analysis_20260829_50k/`。

**结论先说：** V3-ent 表现出预期的**结构性改善**，不是单纯 reward 更高。最关键是
第一次同时出现：① KB tracking 随 terrain 变难仍继续提升；② residual 开始具有
terrain/phase 选择性；③ 高 entropy 没再导致全局 μ drift；④ KL/LR 长期保持可学习。

严格区分：最强结论**不是**「V3 单独解决了问题」，而是

> **V3 职责/credit 设计 × `entropy_coef=5e-3` 的协同。**

依据：`v3base` 仍 std collapse；旧 `ent5e3` σ 不塌但 μ drift + LR floor；`v3ent`
同时避开两边。

要点（共同相对窗 / late）：

| 信号 | V3-ent | 对照要点 |
|---|---|---|
| terrain ↑ + KB kernel ↑ | terrain ~0→2.5+；pelvis +36%、foot +80%；pass 0.61→0.83 | V2.1 / old-ent / c70：terrain ↑ 时 kernel 降或平 |
| flight/stance μ | 0.175 / 0.138（**1.27×**） | V2.1 / old-ent ≈1.0× |
| terrain relevance ↔ \|μ\| | Spearman ≈0.96；stairs/discrete ≈2.3× | V3-base 仅 ~1.5×；V2.1 ≈无分化 |
| σ vs \|μ\| | σ≈0.56，\|μ\|≈0.17 | old-ent：σ≈0.59 但 \|μ\|≈0.36 |
| PPO | KL≈0.012、p90≈0.021、LR≈9e-5、floor **0%** | V3-base / V2.1 / old-ent：LR 下沉或贴地板 |
| σ 平衡 | ~0.55–0.58 平台；surrogate≈+entropy 近零 | 非无界膨胀 |

边界：① σ≈0.57 对最终 mean-policy 仍偏大，需 checkpoint eval；② 5-epoch KL
drift 仍在，V3 是让目标/探索健康到能承受现有 PPO，不是修掉 PPO 几何；③ Fixed1
单 motion，泛化需扩 4/16/32。

**配置决策：** V3 搭配 `entropy_coef=5e-3` 已达预期效果；**后续固定
`entropy_coef=5e-3`**。当前仅保留 `pecp_kb_v3_fixed1ent_50k_g4` 长跑。

#### 2026-08-29：V3-ent Fixed1 mean-policy 单 motion 评测

- ckpt：`…/2026-08-28_18-00-50_kbv3fixed1ent5e3_50k/model_2500.pt`（当时最新）
- motion（来自 run `params/env.yaml`）：`neutral_walk_ff_180_R_002__A534`（v4 **train**）
- 新 schedule：`logs/evals/schedules/kbv3_fixed1_walk_unseen_seed42.json`（36 eps =
  1 motion × 9 unseen-pack 地形 × levels `{2,5}/{8,11}`；deterministic mean）
- task：`…KeyBodyGuidance-V3-ClosedLoop-Fixed1-LegsOnly`（补了
  `PerceptiveSonicKeyBodyGuidanceV3ClosedLoopFixed1EvalEnvCfg`）
- GPU6；`TERRAIN_PACK=unseen`；`MOTION_LIBS=…/v4/train`
- 输出：`…/evals/batched_kbv3_fixed1_walk_unseen_seed42_20260829_181824/merged/`

#### 2026-08-29：V3-ent Fixed1 重评 L2–L5 + 录视频

动机：训练 terrain≈4.4，前次 L8/11 右尾干扰读数。

- schedule：`logs/evals/schedules/kbv3_fixed1_walk_L2to5_seed42.json`
  （7 PECP 地形 × L`{2,3,4,5}` × 1 motion = **28** eps；无 random-rise）
- ckpt：`model_2500.pt`；task Fixed1；`TERRAIN_PACK=pecp`；GPU6 eval
- 输出：`…/evals/batched_kbv3_fixed1_walk_L2to5_seed42_20260829_183102/merged/`
- 视频：`play_gate1_record_videos.py` GPU7；同 7×4 格；
  `…/videos/kbv3_fixed1ent_L2to5_m2500/{success,terminated}/…`
- 新增 `PerceptiveSonicKeyBodyGuidanceV3ClosedLoopFixed1RecordEnvCfg`

#### 2026-08-29：录视频叠加 Phase-A KeyBody 三球

- 复用 `scripts/motion_terrain_repair/record_phase_a_keybody_video.py` 的
  cyan/green/magenta markers；接入 `play_gate1_record_videos.py`
  `--viz_phase_a_keybody`（读 live `tcrs_root_pos_w` / `tcrs_sole_pos_w`）
- 重录：`pecp_record_kbv3_fixed1ent_L2to5_kbvis` GPU7；
  `…/videos/kbv3_fixed1ent_L2to5_m2500_kbvis/`
- **bugfix**：`env.reset()` 先按 warm cell 跑 Phase-A，随后 `_set_terrain_cell`
  才 pin 目标格 → 三球落在错误地形/虚空。录制在 pin + assign/seed 后强制
  `_rerepair_phase_a_after_terrain_pin`（清 `_tcrs_geometry_finalized` +
  `repair_dirty` → `post_reset_motion_repair`），再重录同目录。

#### 2026-08-29：KB-v3.1 target contract + stance stability（已开 scratch）

V3 Fixed1 ent=`5e-3` 的 PPO/TB 已健康，但 mean-policy 视频暴露两个非 PPO 缺口：

1. 支撑足存在低速滑移。旧 `foot_slip=-0.2` 是唯一持续滑移信号；
   `foot_stance_support_gate=1e-6` 仅作课程分母，`unsupported_touchdown` 只覆盖
   touchdown 后 0.12 s。
2. Phase-A marker 偶发出现正常 walk 的异常高抬脚。旧代码只保证
   swing `z >= terrain + clearance`，并对完整轨迹做 5-frame 平滑后未重新 pin stance；
   quality gate 仅检查 swing 下界与全段 median pelvis–sole 几何，故单 event 高足离群值
   可能仍是 valid/high-confidence target。

V3.1 不恢复 R3A 的 `+2` 无条件 stance support 或 `+7` path 主导结构：它们会再次
提供 easy-stance / traversal shortcut。实现为：

- Phase-A single / cross-B 均改为 event-aware sole plan：只平滑 swing 内部；平滑后 stance
  重投影到 `terrain(xy)+sole_thickness`。
- 不再把 `0.18m` 当正常 swing 的硬上限。MPPI 内使用 event-conditioned soft upper envelope：
  repaired root + raw sole-root relative Z + foot-local Z repair +
  `m_phase(u)=m0+(mmid-m0)sin²(πu)` + corridor protrusion margin；其中
  `m0/mmid=0.02/0.16m`、terrain protrusion scale=`0.5`、softness=`0.025m`。
  common elevation 经 root 项吸收，foot-local repair 使用 common/local 分解，避免上台阶高度
  双算。原 `swing_relative_lift_margin=0.55m` 仅保留为最终异常 fuse。
- upper-infeasible 或 fuse-clamp 比例过高的 segment 会降低 target quality；超过
  `1%` infeasible 或 `8%` fuse-clamp 时不能作为有效 KB supervision。L5 静态审计在该
  合约下通过（valid≈60.6%、retained quality mean≈0.985、fuse fraction≈0.08%）；L8
  仅作为少量 OOD，不作为当前 L5 目标的阻塞条件。
- 新增 `foot_expected_stance_support_deficit=-0.5`（全 expected stance 的真实
  footprint/contact deficit）及 2-D deterministic support-risk。risk 是 actor 39-D control
  intent 的最后两维，并只在该腿 risk 高时放松 PPO mean identity；动作分布 / KL 不变。
- `foot_slip: -0.2→-0.45`，`track_path_preservation: +0.4→+0.8`，
  `anchor_ori: -0.15→-0.25`；恢复弱 ankle acceleration / leg action-rate。
- `low_relevance_foot_shape=-0.12` 在各自 heading-local pelvis frame 比较 actual/raw sole，
  cost 乘 `1-TCRS relevance`，因此低 need 保持 SONIC gait、高 need 不会被拉回 raw。

新 task：`…KeyBodyGuidance-V31-ClosedLoop[-Fixed1]-LegsOnly`；actor control intent
从 37D→39D，不能 resume V3 checkpoint。V3.1 PPO 默认 `entropy_coef=5e-3`，Fixed1
runner 保持 `motion_resample_interval=0`。

| 维度 | KB V3 | KB V3.1 |
|---|---|---|
| 主目标 / relevance / PPO mean identity | Phase-A KB kernels × relevance credit；`λ_off/on=0.5/0.05` | **不变**；仍是 mean-only identity、无 action/KL gate |
| actor control intent | 37D：repair、actual–TCRS error、common elevation、event clock、next-TD、valid/confidence | 39D：在 V3 后增加每脚 expected-stance stability risk；risk 才允许该腿临时放松 identity |
| Phase-A target | swing clearance 下界；event smoothing / stance pin 的旧目标合约 | event-only smoothing + stance re-pin；MPPI soft upper envelope；common/local Z 去重；宽 fuse 仅挡明显异常 |
| target validity | 主要由 feasibility / support / root / sole 质量组成 | 额外计入 upper-infeasible 与 fuse-clamp；坏 segment 降 confidence 或失效，不再提供 KB 标签 |
| stance / slip | `foot_slip=-0.20`；touchdown 后短窗支持惩罚 | expected-stance deficit `-0.5` 覆盖整段 stance；`foot_slip=-0.45`；无 unconditional stance 正奖励 |
| 低 need gait prior | 仅 PPO mean identity | 额外 `low_relevance_foot_shape=-0.12`，在 pelvis-local frame 保持 raw foot shape；高 relevance 自动释放 |
| 辅助保形 | path `+0.4`，anchor-ori `-0.15`，leg rate `-0.0025`，无 feet acc | path `+0.8`，anchor-ori `-0.25`，leg rate `-0.005`，恢复弱 ankle `feet_acc=-5e-6` |
| 训练兼容性 | 37D checkpoint | 39D 输入语义改变，**scratch only** |

**启动记录。** 两条均用 V3 ent=`5e-3` 的同款 PPO 参数：4096 env、24 steps、5 epochs ×
4 minibatches、clip `0.2`、actor LR `1e-4` adaptive `[5e-6,2e-4]`、`desired_kl=0.01`、
`max_grad_norm=1.0`、50k iteration scratch。GPU3 Fixed‑1 session
`pecp_kbv31_fixed1ent_g3` 已完成 iteration 0；GPU5 full session
`pecp_kbv31_ent_g5` 使用 v4 train 全 catalog（36,172 source motions，active pool 2,048），
正在完成首次 Phase-A batch 构建。开训前 `tests/test_tcrs_hotpath.py` 为 **17/17 passed**。

**启动前发现并修复的配置错配。** Fixed‑1 的 V3.1 task 原本误指向 V3 runner，实际会落回
`entropy_coef=5e-4`；已改为
`PerceptiveSonicTeacherKeyBodyGuidanceV31FixedMotionRunnerCfg`，因此两条 run 都明确为
`entropy_coef=5e-3`。

#### 2026-08-30：relative-upright + LegsWaist 最小对照（不改 termination）

撤回「改 termination / 高斯 anchor_ori」方案。本刀只加：

1. **relative_upright**（惩罚）：`C=(ReLU(||g_robot-g_ref||_2 - 0.30)/0.15)^2`，`weight=-0.5`；
   ref = raw motion `anchor_quat_w`；不乘 relevance。TB：`Reward/tilt/*`。
2. **可选 15-D legs+waist**：无 per-dim apply-scale；mean head 零初始化；
   `residual_magnitude_coef=1e-3`（仅 waist dims）+ `action_rate_waist_l2=-1e-3`。

Gym：

- A `…KeyBodyGuidance-V31-RelUpright-ClosedLoop-Fixed1-LegsOnly`
- B `…KeyBodyGuidance-V31-RelUpright-ClosedLoop-Fixed1-LegsWaist`

基线对照仍用原 V3.1 Fixed1 LegsOnly。**scratch only**（B 改变 action dim）。

同日续：V3.1 `track_hinge_anchor_ori` 去掉地形 hinge 死区，改为稠密负向高斯代价
`C=1-exp(-0.5 (e/σ)^2)`（`σ=0.25`，`weight=-0.25`）；TB 项名不变。

同日续：LegsWaist 强制分组 TB（``Waist/*``）：yaw/roll/pitch 的 μ_abs、std、kl_mu、
delta_mu_abs、delta_mu_over_std；legs vs waist μ_abs；relative_tilt mean/p90/p99；
bad_orientation；以及 ``Waist/TiltCond/{high,low}_tilt/{yaw,roll,pitch}_mu_abs`` 与
``high_over_low`` 比（看 roll/pitch 是否随 tip 放大、yaw 是否更跟 motion）。

**启动记录（2026-08-30 RelUpright Fixed1 A/B）。** 超参对齐父 Fixed1：4096 env、50k、
`entropy=5e-3`、`motion_resample_interval=0`、v4 train、`use_cache=false`；未停
`pecp_kbv31_fixed1ent_g3`。

| | Session / GPU | Task | 模式 | run 目录 |
|---|---|---|---|---|
| A | `pecp_kbv31_relup_fixed1_g0` / GPU0 | `…V31-RelUpright-…-Fixed1-LegsOnly` | resume 父 `model_1500.pt` | `…/2026-08-30_13-23-01_kbv31_relup_fixed1ent5e3_50k_resume1500` |
| B | `pecp_kbv31_relup_lw_fixed1_g2` / GPU2 | `…V31-RelUpright-…-Fixed1-LegsWaist` | scratch | `…/2026-08-30_13-39-33_kbv31_relup_lw_fixed1ent5e3_50k_scratch` |

B 首次起训在 PPO update 崩：TCRS mean identity 曾要求全维 `left_/right_`；已改为**仅对腿维**施
加 identity（waist 豁免），后重开并过 iter0。初期 TB：A/B 无 NaN；`relative_upright` /
`Reward/tilt/*` 通路正常；B 有 `Waist/*` 与 `action_rate_waist_l2`。

```bash
# A — GPU0 RelUpright LegsOnly resume
SESSION=pecp_kbv31_relup_fixed1_g0
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-RelUpright-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31_relup_fixed1ent5e3_50k_resume1500 \
  --logger=tensorboard \
  --resume --load_run=2026-08-29_21-44-53_kbv31fixed1ent5e3_50k --checkpoint=model_1500.pt \
  env.scene.terrain.terrain_generator.use_cache=false
'

# B — GPU2 RelUpright LegsWaist scratch
SESSION=pecp_kbv31_relup_lw_fixed1_g2
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-RelUpright-ClosedLoop-Fixed1-LegsWaist \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31_relup_lw_fixed1ent5e3_50k_scratch \
  --logger=tensorboard \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

#### 2026-08-30：V3.1 StanceVelPin（sidecar expected-stance 速度钉死）

职责拆分（**不改** position / support / force-slip）：

| 项 | 门控 | 作用 |
|---|---|---|
| `expected_stance_sole_vxy` (−0.30, σ=0.10) | `tcrs_contact_mask` | 禁横滑/微腾空横移 |
| `expected_stance_sole_vz` (−0.20, σ=0.08) | 同上 | 禁上下抖 |
| `expected_stance_sole_angvel` (−0.15, σ=0.50) | 同上 | 禁支撑脚晃（‖ω‖） |
| `kb_foot_pos_3d` | 不变 | sole 位置跟踪 |
| `foot_expected_stance_support_deficit` | 不变 | 支撑不足 |
| `foot_slip` | 不变（力接触） | 真实摩擦滑动 |

实现要点：sole 线速度 = `v_ankle + ω × R·SOLE_OFFSET_LOCAL`；世界系；足端
`left/right_ankle_roll_link`（`preserve_order`）；gate 与 `tcrs_sole` 同帧
`_gather_tcrs_at_rel`。Gym：`…V31-StanceVelPin-ClosedLoop-Fixed1-LegsOnly`（复用
`PerceptiveSonicTeacherKeyBodyGuidanceV31FixedMotionRunnerCfg`）。
TB：`Reward/stance_pin/sole_{vxy,vz,angvel}` 及 `*_cost`。

**启动记录。** GPU6 session `pecp_kbv31_stancevelpin_fixed1_g6`；scratch；对齐
`kbv31fixed1ent5e3_50k`（4096 / 50k / ent `5e-3` / Fixed1 / v4 train /
`use_cache=false`）。run：
`…/2026-08-30_14-33-29_kbv31_stancevelpin_fixed1ent5e3_50k_scratch`。
dump 确认三项 reward 已挂；iter0 出数：`expected_stance_sole_{vxy,vz,angvel}` 非零，
且 `kb_foot_pos_3d` / `foot_slip` / `foot_expected_stance_support_deficit` 仍在。

```bash
SESSION=pecp_kbv31_stancevelpin_fixed1_g6
LOG=logs/launch/${SESSION}_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs/launch
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=6
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-StanceVelPin-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31_stancevelpin_fixed1ent5e3_50k_scratch \
  --logger=tensorboard \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'
```

#### 2026-08-30：V3.1 Compact 三桶收束（Fixed1 resume）

把 V3.1 + RelUpright + StanceVelPin 收成 **每个物理问题一个主梯度源**：

| 桶 | 保留 | 权重要点 |
|---|---|---|
| **KB** | `kb_pelvis` / `kb_foot_3d` / `kb_contact` / `path` | path **+0.4**（不再用 0.8） |
| **SONIC style** | dense `anchor_ori` / `upper_pos` / `upper_ori`；`low_relevance_foot_shape`；弱 `action_rate_legs`；PPO mean-identity | 删 `feet_acc`、`meta_action_rate`、leg hinge vel/ori、`anti_shake`、upper rate、`anchor_pos` hinge |
| **Physics** | `support_deficit`；`expected_stance_sole_vxy/vz`（**无 ω**）；`relative_upright`；`undesired`；弱 `stumble(-1)`；`joint_limit`；`is_terminated`；`foot_slip` 降为 **−0.20** backstop | 删 touchdown 窗 / contact_force / late_swing / stance_gate / action_authority |

静态审计：**18 active / 16 disabled**，与上表一致。Gym：
`…KeyBodyGuidance-V31-Compact-ClosedLoop-Fixed1-LegsOnly`（复用 V31 Fixed1 runner，
39-D intent，可 resume 父 V3.1 Fixed1）。

**启动记录。** GPU7 session `pecp_kbv31_compact_fixed1_g7`；resume
`2026-08-29_21-44-53_kbv31fixed1ent5e3_50k` / `model_1500.pt`。

```bash
SESSION=pecp_kbv31_compact_fixed1_g7
LOG=logs/launch/${SESSION}_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs/launch
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31_compact_fixed1ent5e3_50k_resume1500 \
  --logger=tensorboard \
  --resume --load_run=2026-08-29_21-44-53_kbv31fixed1ent5e3_50k --checkpoint=model_1500.pt \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'
```

*最后更新：2026-08-30（V3.1 Compact Fixed1 resume@1500 已登记）*

---

#### 2026-08-31：event-corridor Phase-A 性能收束、v5 静态审计与 V3.1 Compact scratch

**Phase-A hotpath。** 在不改变 toe/mid/heel footprint clearance 几何语义的前提下：

- MPPI 默认候选数 `128 → 64`，迭代数保持 `8`；
- 候选 footprint 高度查询保持 Torch 后端，按至多 `262,144` 个 mid-sole candidate
  分块，避免 4096 env 长 clip 在一次 toe/mid/heel 展开时产生数 GiB 临时张量；
- cross-B event-corridor 的 structural query 与 footprint query 分别批量合并；
  corridor Z solve 仍是 CPU deterministic solver。

回归：`tests/test_mppi_batch.py`、`test_tcrs_hotpath.py`、
`test_contact_flight_align.py`、`test_contact_event_anchors.py` 共 **51 passed**。

**静态审计。** 输出：`artifacts/kb_event_corridor_perf_audit_20260831/`。

| 条件 | motion lib | 初始 valid | 主要 invalid | 安全 plant 重定位 | upper-infeasible（帧级均值） | clearance p05 |
|---|---|---:|---|---:|---:|---:|
| L0 | v4 train | 100.0% | — | 18.65% | 0.00076% | 2.99 cm |
| L5 | v5 train | 95.83% | `target` 168/171 | 24.65% | 0.00377% | 2.98 cm |
| L8 | v5 train | 91.77% | `target` 323/337 | 26.20% | 0.00379% | 2.93 cm |

L5 是当前主目标，质量通过；L8 仅作少量 OOD，较高 target invalid 不阻塞训练。两级
boundary position error 的 p99 约 2.2 cm，未见旧的米级 plant/segment 偏差。V3.1 已启用
`tcrs_invalid_resample_retries=2`（**已由 2026-09-01 冻结默认 `retries=0` 取代**；见文末「TCRS hotpath 工程默认」）；重采后仍 invalid 的 env 以 sticky flag 从 PPO rollout
中排除，故不再以零目标或 frozen-SONIC fallback 污染 KB credit。

**全量 Compact task。** 新增
`…KeyBodyGuidance-V31-Compact-ClosedLoop-LegsOnly`，仅将 Compact 的三桶 reward 契约
应用于正常 v5 train sampler；运行时 active pool 为 2,048，保留 family/adaptive sampling 与
`motion_resample_interval=250`。Fixed1 仍使用 `motion_resample_interval=0`。

**启动记录。** 两条均为 scratch：4096 env、50k iterations、V3.1 PPO
(`entropy_coef=5e-3`、24 rollout steps、5×4 update、clip 0.2、actor LR `1e-4` adaptive
`[5e-6, 2e-4]`、`desired_kl=0.01`)；明确覆盖
`env.commands.motion.tcrs_phase_a_pipeline=event_corridor`，并使用
`combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train`。

| run | GPU / tmux | task | motion | 状态 |
|---|---|---|---|---|
| `kbv31compact_corridor_v5_fixed1_50k` | GPU2 / `pecp_kbv31compact_corridor_v5_fixed1_g2` | `…V31-Compact-ClosedLoop-Fixed1-LegsOnly` | `neutral_walk_ff_180_R_002__A534`，随机 RSI，固定 | 已过 iter 0/首轮 |
| `kbv31compact_corridor_v5_train_50k` | GPU5 / `pecp_kbv31compact_corridor_v5_train_g5` | `…V31-Compact-ClosedLoop-LegsOnly` | v5 train catalog；active 2,048、family/adaptive sampling、250 iter reload | 已过 iter 0/首轮 |

运行时抽样 hotpath 已确认 `swing MPPI backend=torch`、`mppi_samples=64`：典型
Fixed1 批 `117–169` swing jobs、两类 length bucket，MPPI `0.05–0.06 s`；full-pool
小批典型 `84–105` jobs、约 `0.05–0.06 s`。未见前一版 footprint 临时张量 OOM。

---

#### 2026-09-01：Compact corridor + TripleGAE + stumble−3 scratch

相对 08-31 单 critic corridor run：

- `foot_stumble` **−1 → −3**（与 support / sole_vxy 同为 physics 主链）；
- Compact gym 改挂 **TripleGAE**：三 critic 拟合 kb / style / physics，每头独立 GAE 后相加（`balance_group_advantages=false`）；
- TB 增补 episode 均值 `Metrics/motion/phase_a_invalid`、`phase_a_train_exclude`。

旧两条单 critic corridor（~1k）已停；**必须 scratch**（ckpt 无 foothold/safety 头）。

```bash
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
STAMP=$(date +%Y%m%d_%H%M%S)

SESSION=pecp_kbv31compact_corridor_v5_triplegae_fixed1_g2
LOG=logs/launch/${SESSION}_${STAMP}.log
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31compact_corridor_v5_triplegae_stum3_fixed1_50k \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'

SESSION=pecp_kbv31compact_corridor_v5_triplegae_train_g5
LOG=logs/launch/${SESSION}_${STAMP}.log
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=5
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-Compact-ClosedLoop-LegsOnly \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31compact_corridor_v5_triplegae_stum3_train_50k \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'
```

| run | GPU / tmux | 日志目录 | 核对 |
|---|---|---|---|
| `…_fixed1_50k` | GPU2 / `…_triplegae_fixed1_g2` | `…/2026-09-01_10-36-45_*_fixed1_50k` | `GroupedGAEPPO`、双 extra critic、stumble−3、event_corridor；已过 iter 0 |
| `…_train_50k` | GPU5 / `…_triplegae_train_g5` | `…/2026-09-01_10-36-44_*_train_50k` | 同上；active 2048；invalid 重采在跑 |

#### 2026-09-01：critic scale 对照（GPU6 vs GPU5）

相对 GPU5 `…_triplegae_stum3_train_50k`：**仅**放大三路 critic MLP
`[256,256,256] → [1024,512,512]`（输入仍 1084-D）；actor / reward / Phase-A /
PPO / v5 sampler / TripleGAE 分桶不变。Hydra：
`agent.policy.critic_hidden_dims=[1024,512,512]`。

```bash
SESSION=pecp_kbv31compact_corridor_v5_triplegae_crit1024_g6
LOG=logs/launch/${SESSION}_$(date +%Y%m%d_%H%M%S).log
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=6
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-Compact-ClosedLoop-LegsOnly \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31compact_corridor_v5_triplegae_stum3_crit1024_train_50k \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false \
  agent.policy.critic_hidden_dims=[1024,512,512] \
  2>&1 | tee '"${LOG}"'
'
```

落盘核对：`params/agent.yaml` → `critic_hidden_dims: [1024,512,512]`，
`GroupedGAEPPO` + foothold/safety critics；日志
`…/2026-09-01_10-49-43_*_crit1024_train_50k`；tmux
`pecp_kbv31compact_corridor_v5_triplegae_crit1024_g6`；已过 iter 0。

---

## KeyBody 现行门控逻辑设计（V3.1 Compact / 2026-09-01）

> **适用范围**：当前主线 `…KeyBodyGuidance-V31-Compact-ClosedLoop[-Fixed1]-LegsOnly`
> （event-corridor Phase-A、v5 motion、TripleGAE、`foot_stumble=-3`、`entropy_coef=5e-3`）。
> 代码真源：`kb_guidance_env.py`（`_KB_V3_RELEVANCE_PARAMS` / Compact rewards）、
> `mdp/keybody_rewards.py`、`mdp/curriculums.py`、`mdp/motion_terrain_repair/batch/keybody_quality.py`、
> `rsl_rl/.../on_policy_runner.py::_kb_v3_relevance_from_control_intent`、
> `agents/rsl_rl_perceptive_sonic_teacher_cfg.py`（`_V31_COMPACT_*_GAE_TERMS`）。
> 技术长文可对照 `docs/perceptive_sonic_keybody_guidance_doc.md`（归档路径 `perceptive_sonic_keybody_guidance_doc.md`）；
> **以本节为训练契约汇总**（比分散实验笔记更完整）。

### 0. 设计原则：什么叫「门控」、什么不是

| 类别 | 含义 | 现行做法 |
|------|------|----------|
| **Reward-credit 门** | 改返回的标量 reward / cost 权重，不改动作分布 | Phase-A `quality`、TCRS relevance、expected-stance mask、`1−g` 保形 |
| **Curriculum 门** | 决定 terrain level 升/降/停留 | path 定方向；KB kernel **只允许 promote** |
| **Optimization 门** | 改 PPO 附加损失权重 | mean-only TCRS identity；`g=max(terrain, stance_risk)` |
| **明确不是门控** | — | **无** action mask / residual bound / KL 门；Gaussian log-prob 与 KL 仍在原 12-D Δa 上算；`bad_orientation` 是硬终止不是 soft gate |

硬门控 / `gate*inf→nan` 曾是 R3a 时代 KL 失控源；现行一律：软 credit、`sanitize`/`gated_sum`、curriculum 用**门控前** raw kernel。

### 1. 分层总览（从上游到 PPO）

```text
Phase-A repair (event_corridor)
  └─ segment score → tcrs_valid, tcrs_kb_confidence
       │
       ├─► quality = valid × confidence          【全局 soft quality】
       │
       ├─► paired repaired−raw geometry
       │     └─► pelvis_credit / foot_credit     【TCRS relevance】
       │           ├─► KB 正项 × quality × credit
       │           ├─► low_relevance_foot_shape × (1 − quality×foot_credit)
       │           └─► PPO mean-identity λ(g), g=max(quality×credit, stance_risk)
       │
       ├─► tcrs_contact_mask (sidecar expected stance)
       │     └─► support_deficit / sole_vxy / sole_vz   【expected-stance 物理门】
       │
       ├─► force contact (live) → foot_slip / stumble / undesired   【力接触门，非 TCRS】
       │
       └─► curriculum: path_frac 升降；pelvis/foot3d raw kernel 仅 promote
```

**Actor 可见**：ClosedLoop `control_intent`（39-D）含 repair / phase / valid / confidence / stance_risk；
**不把** Phase-A sole 目标当特权跟踪标签喂给 actor（跟踪在 reward/critic）。

### 2. Phase-A segment 质量门（`tcrs_valid` × `tcrs_kb_confidence`）

实现：`score_phase_a_keybody`（`mdp/motion_terrain_repair/batch/keybody_quality.py`）。

**目标**：度量「这段 Phase-A 是否值得做 KB 监督」，**不**惩罚楼梯上合法的 `|root_z − root_z_raw|`（那是地形适应信号）。

分量（几何平均合成 confidence；任一接近 0 则整体塌）：

| 分量 | 含义 | 典型阈值 / 行为 |
|------|------|-----------------|
| `c_finite` | sole/root 全 finite | 否则 0 |
| `c_feas` | safe foothold 投影可行性率 | `feas / min_feas_rate`，`min_feas_rate=0.35` |
| `c_support` | safe support mean | 线性映射 `[0.50, support_min=0.85]→[0,1]` |
| `c_root` | 帧间 root-z 连续 | `1 − p99(Δz)/0.06` |
| `c_sole_geom` | pelvis–sole 中位距 ∈\[0.30,1.25\]；stance-run sole-z std | `1 − med_std/0.04` |
| `c_swing` | swing sole 相对同脚上次 plant 的净空 | 相对 plant + `0.25×swing_clearance_min` |
| `c_target` | `min(c_infeasible, c_fuse)` | upper-infeasible 超 **1%** 或 fuse-clamp 超 **8%** → 软降到 0 |

\[
\mathrm{confidence}=\exp\bigl(\mathrm{mean}_k\log(\mathrm{clip}(c_k,10^{-6},1))\bigr).
\]

`tcrs_valid`：置信度低于 `valid_confidence_floor`（默认 **0.35**）等硬条件时置 false；训练侧
`quality = tcrs_valid.float() * tcrs_kb_confidence`（`_kb_scale`）。invalid 段：KB 正项与多数
TCRS 门归零，identity 走最强 λ_off。

TB / metrics：`Metrics/motion/phase_a_invalid`、`phase_a_train_exclude`；repair 日志
`mean_conf` / `kb_confidence_mean`。

### 3. TCRS relevance credit（reward-side，非 action transform）

实现：`_kb_tcrs_relevance_gates`；cfg 常数 `_KB_V3_RELEVANCE_PARAMS`。

对**同帧** `repaired − raw` 的 pelvis / L / R sole：

1. `common_z = median(Δz_pelvis, Δz_L, Δz_R)` — 共享高程（cell rebase）单独处理；
2. 每脚局部几何：`xy=‖Δxy‖`，`rel_z = Δz_foot − common_z`；
3. soft-cap：`xy≤0.12 m`，`|rel_z|≤0.20 m`（`tanh`）；
4. 归一化 metric：`√((xy_c/0.05)² + (z_c/0.10)²)`；
5. `geom = 0.15 + 0.85 · smoothstep(metric; 0.25→1.25)`（最低几何 credit **0.15**）；
6. `elevation = smoothstep(|common_z|; 0.04→0.16)`；
7. 相位（`tcrs_contact_mask`）：
   - **swing / flight**：`foot_credit = max(geom, elevation)` — lift-off 起全程开放；
   - **stance**：`stance_credit = clamp(0.30 + 0.35·max(other_geom, elevation) + 0.15·geom, 0.30, 0.80)` —
     **不把支撑腿置零**（须稳定地形适应摆动）；
8. `pelvis_credit = max(elevation, max(geom_L, geom_R))`；
9. `quality = valid × confidence`。

返回 reward：

| 项 | 公式 |
|----|------|
| `kb_pelvis_pos` | `kernel × quality × pelvis_credit` |
| `kb_foot_pos_3d` | `mean_i(kernel_i × foot_credit_i) × quality` |
| `kb_contact_timing` | 同上（一致率 × foot_credit）× quality |

**关键不变量**：写入 curriculum 的 `pelvis_kernel` / `foot3d_kernel` 在乘 credit **之前**更新，
因此改 reward weight 或 relevance **不会**悄悄改 promote 门槛。

TB：`Reward/kb_v3/relevance_{quality,pelvis,foot,foot_flight,foot_stance}`（原始 credit，未乘 term weight）。

### 4. Curriculum 门（V2.1 promote-only；Compact 全量池仍用）

实现：`terrain_levels_keybody_guidance` + `keybody_curriculum_gate_log`。

| 决策 | 条件 | 默认（V2.1 / Compact full） |
|------|------|------------------------------|
| path 成功候选 | `ref_moving ∧ path_frac ≥ 0.65` | `path_frac = max_t s_proj / s_end`（RSI 段） |
| path 失败 | `ref_moving ∧ path_frac < 0.30` | hard-fail / KB 差 **不** demote |
| KB promote 许可 | `pelvis_kernel ≥ 0.152 ∧ foot3d_kernel ≥ 0.067` | raw Gaussian episode mean |
| promote | 连续 **5** 次「path 成功 ∧ KB ok」 | `success_streak=5` |
| demote | 连续 **3** 次 path 失败 | `fail_streak=3`；与 promote 冲突时优先 promote |
| stay | 其余 | KB 不够好但走得过 → stay（清 success streak） |
| frontier | 默认关 | `frontier_frac=0` |
| 短参考 | `s_end < min_ref_travel(0.25)` | stay，清 streak |

**Fixed1 / pin-L5**：`terrain_levels` 改为 `pin_terrain_cell` 或等价固定格；`keybody_gates=None` —
无 competence 升降，本节 curriculum 门不适用，但 **reward / identity / stance 门仍全部生效**。

TB：`Curriculum/keybody_gates/*`（`path_success_rate`、`kb_quality_pass_rate`、`move_up/down/stay_rate`…）。

### 5. Expected-stance 物理门（Compact Physics 桶）

共用门：`expected = (tcrs_contact_mask > 0.5)`，再乘 `quality`（support deficit）；速度钉用
`gated_sum(per_foot_cost, expected)`（无 quality 二次衰减——接触相位已是硬相位标签）。

| Term | weight（Compact） | 门 | 语义 |
|------|-------------------|----|------|
| `foot_expected_stance_support_deficit` | −0.5 | expected × quality | `deficit=ReLU(min_support − realised_support)`，`min_support=0.80`；良好支撑 **cost=0**（禁止 easy 双支撑刷正分） |
| `expected_stance_sole_vxy` | −0.30 | expected | sole 水平速；σ=0.10；禁横滑 |
| `expected_stance_sole_vz` | −0.20 | expected | \|v_z\|；σ=0.08；禁上下抖 |
| `expected_stance_sole_angvel` | **关**（Compact） | — | StanceVelPin 探针曾开 −0.15；Compact 未采纳直至有证据 |
| `foot_slip` | −0.20（弱 backstop） | **力接触** `‖F‖>15` | 与 TCRS expected 正交；vxy 覆盖「该站却滑」主梯度 |
| `foot_stumble` | **−3** | 力比 / 水平力阈 | 台阶沿横向撞击；与 support+vxy 同为 physics 主链 |
| `relative_upright` | −0.5 | **无** TCRS relevance | vs raw `anchor_quat`；`d_warn=0.30`，`s=0.15` |
| `undesired_contacts` / `joint_limit` / `is_terminated` | 继承 | 各自传感器/终止 | 进 physics critic |

**显式关掉的旧门**（Compact，避免双梯度）：`unsupported_touchdown`、`foot_touchdown_impact`、
`foot_contact_force`、`late_swing_foot_xy_speed`、`foot_stance_support_gate`（曾 1e-6 课程分母）、
`action_authority_diagnostic`。

### 6. 反向门：低相关保形 + PPO mean identity

#### 6.1 `low_relevance_foot_shape`（−0.12，style 桶）

- 实际 / raw sole 均在**各自** heading-local pelvis 相对坐标比较（防全局漂移冒充姿态误差）；
- `weight_i = 1 − quality · foot_credit_i`；
- 高 relevance 自动释放，不把地形修复脚拉回 raw。

#### 6.2 PPO `tcrs_mean_identity`（非 reward term）

Runner 从 `control_intent` **重建**与 env 同源的 gate（避免 algorithm 读 Isaac env）：

\[
g_i^{\mathrm{terrain}}=quality\cdot credit_i,\qquad
g_i=\max(g_i^{\mathrm{terrain}},\, risk_i^{\mathrm{stance}})\quad\text{(V3.1 39-D)},
\]

\[
\lambda_i=\lambda_{\mathrm{off}}(1-g_i)+\lambda_{\mathrm{on}}g_i,\quad
\lambda_{\mathrm{off}}=0.5,\;\lambda_{\mathrm{on}}=0.05,
\]

\[
L_{\mathrm{id}}^{\mu}=\tfrac12\sum_{i\in\{L,R\}}\lambda_i\,\mathrm{mean}_{j\in i}(\mu_{\Delta a,j}^2).
\]

- **只罚 actor mean 腿维**（`left_*` / `right_*`）；waist（LegsWaist 消融）豁免；
- **不**罚 sampled action / σ（曾直接强化 std-collapse，已否决）；
- `stance_risk`：expected stance 下 support/contact/slip 风险 ∈\[0,1\]；几何 repair 虽小但支撑不稳时仍释放 identity，避免「假低 need」。

TB：`Loss/tcrs_mean_identity`，`Optimization/tcrs_mean_identity/{gate,lambda}`。

#### 6.3 Waist roll/pitch mean-identity（14D 探针专用）

仅 `…LegsWaistRp` task 启用；**不**复用脚 TCRS 2D gate。

\[
g_w=\max\bigl(\max_i risk_i^{stance},\;\mathrm{smoothstep}(d_g;\,0.30,\,0.45)\bigr)
\]

其中 \(d_g=\|g_{robot}-g_{ref}\|_2\) 来自 Compact 已挂的 `relative_upright` 诊断；
\(risk^{stance}\) 取自 control_intent 37–38 维。低 risk + 低 tilt → \(\lambda\approx0.5\)（强 identity）；
高 stance 失稳或相对倾倒 → 释放 roll/pitch \(\mu_{\Delta a}\)。`waist_yaw` 不在 active 列表。

TB：`Loss/tcrs_waist_mean_identity`，`Optimization/tcrs_waist_identity/{authority_gate,lambda}`。

### 7. Actor `control_intent` 观测门（信息门，非 reward）

| 维 | 内容 | 门 / clip |
|----|------|-----------|
| 0–8 | repaired−raw pelvis/L/R（当前） | × `valid·confidence`；obs clip `[-1,1]` |
| … | actual–TCRS error、common elevation、event clock、next-TD… | ClosedLoop 契约 |
| 35–36 | valid / confidence | 原样 |
| 37–38 | L/R stance_risk | clip `[0,1]`；仅 identity / 条件，不改 residual 执行 |

### 8. Compact 三桶 × TripleGAE（门控在 env；优势在算法聚合）

| 桶 | Critic 头 | 项（现行） | 门控角色 |
|----|-----------|------------|----------|
| **kb** | 主 critic remainder | `kb_pelvis` / `kb_foot_3d` / `kb_contact` / `path(+0.4)` | relevance × quality；path **无** geometry soft-gate |
| **style** | `foothold_critic` | `anchor_ori` / `upper_pos` / `upper_ori` / `low_relevance_foot_shape` / `action_rate_legs` | 保形用 `1−g`；identity 在 PPO 不进本桶 |
| **physics** | `safety_critic` | support_deficit、sole_vxy/vz、slip、stumble、rel_upright、undesired、joint_limit、term | expected-stance / 力接触 |

算法：`GroupedGAEPPO`，`group_names=["kb","style","physics"]`，**`balance_group_advantages=False`**
（三头 GAE 直接相加；不按 SSR 再加权）。权重语义完全由 env RewTerm 决定。

### 9. 与历史门控的边界（勿混用）

| 时代 | 门 | 现行？ |
|------|----|--------|
| 早期 Δh / layered | scanner `max(g_spread,g_hole)` 乘脚跟踪 | 否（非 KB 主线） |
| R3a soft+gate | `gate_mode=level` 衰减 hinge/path σ | 否 |
| TerrainAdv / FootholdActual | `path_short_safe`、`q_e g_need`、touchdown support gate | 否（KB 显式 `residual_need_identity=None`） |
| V6 sticky `g_pred` | 门控 imagined foothold reward | 否 |
| V2 path-only curriculum | 无 KB promote | 仅诊断 task；主线 V2.1 |
| V3 absolute KB × quality only | 无 foot relevance credit | 已由 V3 relevance 取代 |
| Compact 相对 V3.1 全量 | 删 ω pin、弱化 slip、stumble−3、三 critic | **是** |

### 10. 调门 / 读 TB 检查清单

1. `Reward/kb_v3/relevance_*` 是否随 stairs/discrete 升高、平地偏低？
2. `Curriculum/keybody_gates/kb_quality_pass_rate` 与 `move_up_rate`（全量池）——path 升、KB stay 是否健康？
3. `stance_pin/*` 与 `kb_stance_support_deficit`：expected stance 上是否非零且随失败模式？
4. `Optimization/tcrs_mean_identity/gate`：高 relevance / 高 risk 时 gate↑、λ↓？
5. TripleGAE：`Loss/adv_{kb,style,physics}_*` 量级是否被单一桶淹没（无 balance 时靠 env 权重）？
6. `Metrics/motion/phase_a_invalid` / `train_exclude`：排除率是否异常升高？

### 11. 代码锚点（改门时必齐）

| 改动 | 文件 |
|------|------|
| relevance 参数 | `kb_guidance_env.py` → `_KB_V3_RELEVANCE_PARAMS` |
| credit 公式 | `mdp/keybody_rewards.py` → `_kb_tcrs_relevance_gates` |
| Phase-A 置信度 | `…/batch/keybody_quality.py` → `score_phase_a_keybody` |
| 课程门槛 | `kb_guidance_env.py` → `PerceptiveSonicKeyBodyGuidanceCurriculumCfg` |
| Compact 项开关 / 权重 | `…V31CompactRewardsCfg` |
| TripleGAE 分区 | `rsl_rl_perceptive_sonic_teacher_cfg.py` → `_V31_COMPACT_*` |
| identity + stance_risk | `on_policy_runner.py` → `_kb_v3_relevance_from_control_intent`；`ppo.py` mean-identity |
| waist roll/pitch identity | `on_policy_runner.py` → `_waist_rp_authority_gate_from_control_intent`；`ppo.py` `tcrs_waist_mean_identity_*` |

*最后更新：2026-09-01（Compact 14D waist-roll/pitch 5k 探针 + waist identity 门）*

---

#### 2026-09-01：Compact TripleGAE + 14D waist_roll/pitch 探针（5k）

**动机。** 视频主缺陷为 stance 滑移与微失稳后漂移；髋/踝难单独修正躯干 CoM 投影。
在**不**改动 Compact reward / TripleGAE / Phase-A / curriculum 的前提下，仅开放
`waist_roll` + `waist_pitch`（**不**开 `waist_yaw`），并给腰维独立的 PPO mean-identity
门控，避免 15D 无门控时的 generic residual drift。

**相对 `…triplegae_stum3_fixed1_50k`（12D）的唯一变量：**

| 项 | 12D 基线 | 本探针 |
|---|---|---|
| task | `…Compact-ClosedLoop-Fixed1-LegsOnly` | `…Compact-ClosedLoop-Fixed1-LegsWaistRp` |
| Δa 维 | 12 leg | **14** = 12 leg + `waist_roll` + `waist_pitch` |
| `delta_a_active_joint_names` | 12 leg Isaac order | 显式 14 名（`delta_a_joint_group=legs_waist_rp`；无 yaw） |
| 腿 mean-identity | TCRS relevance × stance_risk（L/R） | **不变** |
| 腰 mean-identity | 无（腿 only） | `g_w=max(stance_risk, smoothstep(relative_tilt;0.30→0.45))`；`λ=0.5(1-g)+0.05g` |
| reward / TripleGAE / ent / PPO | Compact + stum3 | **相同** |

**代码：** `joint_residual.legs_waist_roll_pitch_joint_names`（`delta_a_joint_group=legs_waist_rp`）；
`PerceptiveSonicTeacherKeyBodyGuidanceV31CompactTripleGAELegsWaistRpFixedMotionRunnerCfg`（Fixed1 探针）；
全量 train 扩跑 task：`…Compact-ClosedLoop-LegsWaistRp` + `…LegsWaistRpRunnerCfg`（已注册，勿误用 LegsOnly）；
`ppo.py` rollout `optimization_tcrs_waist_authority_gate` + `Loss/tcrs_waist_mean_identity`；
TB：`Optimization/tcrs_waist_identity/{authority_gate,lambda}` + 既有 `Waist/*`。

**5k 过关门槛（未达则拒扩 50k）：** `bad_orientation`/support deficit/slip↓；
`Waist/TiltCond/high_over_low/roll,pitch_mu_abs>1` 且低 tilt 下 waist `μΔa` 小；
waist KL share 不压腿；`kb_foot_pos_3d` 不因躯干苟住而掉。

```bash
SESSION=pecp_kbv31compact_corridor_v5_triplegae_lwrp_fixed1_g0
LOG=logs/launch/${SESSION}_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs/launch
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-Compact-ClosedLoop-Fixed1-LegsWaistRp \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31compact_corridor_v5_triplegae_lwrp_fixed1_5k \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee '"${LOG}"'
'
```

---

## TCRS hotpath 工程默认（2026-09-01 冻结）

**结论**：KeyBody / Phase-A-only 训练默认采用下列工程合同；**不**再继续压 Phase-A 本体（Fixed1 稳态 collection ≈25 s 已可接受）。

### 默认合同（代码已落地）

| 项 | 默认 | 位置 |
|----|------|------|
| 批量 gather reset metadata | on | `hotpath.build_reset_segment_specs` |
| `ReferenceContactEventCatalog` / `BatchedTCRSRepair` / exact validator 复用 | on | `TerrainAdaptiveTrackingCommand` |
| motion array LRU | 256 | `tcrs_motion_array_cache_size` |
| per-reset `[batched-tcrs]` print | **关** | `tcrs_hotpath_verbose=False` |
| `tcrs_invalid_resample_retries` | **0** | invalid → PPO exclude，不重采 |
| `tcrs_exclude_invalid_from_ppo` | True | sticky |
| TB 分项 | `Optimization/tcrs_hotpath/*` | 含 Phase-A stages（foothold / MPPI / corridor / root-z / quality） |

KeyBody env `__post_init__` 显式写入上述开关；`TerrainAdaptiveTrackingCommandCfg` 同默认。

### 探针结果（同 Fixed1 LegsWaistRp / 4096）

| Run | last20 collection | 备注 |
|-----|------------------:|------|
| GPU0 旧代码（retries=2） | ≈33.2 s | `…lwrp_fixed1_5k` |
| GPU7 工程优化（仍走 retry 路径） | ≈24.6 s | `…hotpathperf_80it` |
| GPU7 工程优化 + retries=0 | ≈25.9 s | `…hotpath_noretry_40it`；Fixed1 `invalid_envs≈0` |

Phase-A 本体仍约 **10 s/iter**（prepare）；Fixed1 上关重采几乎无额外收益。后续若全量 train pool invalid 升高，retries=0 仍保持「直接丢弃」语义。

调试：`PERCEPTIVE_SONIC_TCRS_HOTPATH_VERBOSE=1` 或 Hydra `env.commands.motion.tcrs_hotpath_verbose=true`。

---

## 2026-09-01：PBFM Intent Residual Adaptor · Compact TripleGAE · 14D Fixed1（5k）

**目的。** 隔离验证 PBFM 式 identity-gated terrain adaptation，防止现有 Intent actor
把完整 39D `control_intent` 直接拼进 attention query 后，将 TCRS 变成无条件的全局
residual compensation。

**唯一架构变量（相对 V3.1 Compact Fixed1 LegsWaistRp）。**

| 项 | 基线 | PBFM |
|---|---|---|
| actor | Event-GRU Intent Adaptor；39D intent 直入 query | `pbfm_intent_action_gate` |
| raw path | — | `u_raw` 仅 SONIC latent/action、motion ref、proprio history、contact-event；不读 terrain/TCRS |
| prospective | — | repair9 + elevation1 + event10 + next-TD6 + valid/conf2，经 terrain token attention → `δu_intent` |
| feedback | — | actual−TCRS error9 + stance-risk2，连同 `u`/proprio/SONIC action → `δa_feedback` |
| PBFM gates | — | `alpha_u∈R^256`、`alpha_a∈R^14`，均零初始化；两 residual 末层 `std=0.01` 小随机初始化 |
| PPO / 执行 | 不变 | 不变：14D diagonal Gaussian Δa；`a=a_sonic+scatter(Δa)` |

39D 的 prospective / feedback 是**非连续 gather**：prospective =
`[0:9,18:37]`，feedback = `[9:18,37:39]`。原 V3.1 relevance reward credit、
mean-only identity、waist authority identity、Compact 三桶、TripleGAE、动作维度和
`entropy_coef=5e-3` 均保持不变。

新增 TB：`PBFM/intent_gate_abs_mean`、`action_gate_abs_mean`、
`intent_residual_norm`、`action_residual_norm`、`action_residual_over_sonic`、
`low_relevance_action_residual`、`high_relevance_flight_action_residual`、
`stance_risk_action_residual`。

**首次启动与重启。** 初始 PBFM run 曾到 it72，但为加载 2026-09-01 hotpath 工程优化而停；
随后一次重启因 task 注册被加速改动覆盖，CLI 白名单缺 PBFM task 而在 Isaac 启动前退出。
恢复独立 task 注册后从 scratch 重启；这不是 checkpoint resume。

```bash
SESSION=pecp_kbv31compact_corridor_v5_triplegae_lwrp_pbfm_fixed1_g3
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
tmux new-session -d -s "${SESSION}" -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=3
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-Compact-ClosedLoop-Fixed1-LegsWaistRp-PBFMIntentResidualAdaptor \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31compact_corridor_v5_triplegae_lwrp_pbfm_fixed1_5k \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.commands.motion.tcrs_invalid_resample_retries=2 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

当前 run：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-09-01_17-06-56_kbv31compact_corridor_v5_triplegae_lwrp_pbfm_fixed1_5k`。

---

## 2026-09-02：Foot-only KB（走廊对照 + FrontierCurr）

**动机。** Phase-A pelvis/root 质量弱（root≈0.6–0.7 vs sole≈0.75–0.88），与 planted foot 几何
不完全一致时，pelvis KB 与 foot KB 在同一腿链上拉扯 → 微抬脚 / 滑移 / jitter。
`expected_stance_v*` 只能压症状。SONIC 已承担全身动态先验；terrain 监督收成
`R_terrain = R_foot3D + R_contact`，pelvis/torso 改由 raw SONIC style（XY 严格、
rel-Z 相对两脚均值且更松）+ path + physics。

**代码（已落地，scratch 前 review）。**

| 项 | 内容 |
|----|------|
| Reward | `PerceptiveSonicKeyBodyGuidanceV31FootOnlyKBRewardsCfg`：`kb_pelvis_pos=None`；+ raw SONIC anchor XY σ=0.3 / rel-Z σ=0.45 / ori σ=0.4 |
| Obs | `control_intent` 33-D（adapt/tracking 各去 pelvis 3-D） |
| Curriculum | `kb_pelvis_kernel_min=None`；仅 foot3D kernel |
| Task（Fixed1） | `…V31-FootOnlyKB-Compact-ClosedLoop-Fixed1-LegsOnly` / `…LegsWaistRp` |
| Task（train pool） | `…V31-FootOnlyKB-Compact-ClosedLoop-LegsOnly` |
| Agent | `PerceptiveSonicTeacherKeyBodyGuidanceV31FootOnlyKBCompactTripleGAE*`；style GAE +2 anchor terms |

**Style 命名（2026-09-02）。** V3.1 Compact / Foot-only 的 style 桶已改为原生负向高斯核，
TB / GAE 项名统一为 `track_sonic_{anchor_ori,anchor_pos_xy,anchor_rel_z,upper_pos,upper_ori}`；
旧 `track_hinge_*` 仅在 legacy KeyBody 基类 / AdaptLead 路径保留（真 hinge 实现）。

**建议探针顺序（已执行）。** Fixed1 corridor / train pool / NoRewardGate / folite /
NoGate / FrontierCurr 均已开训，见下文各小节。

```bash
# Fixed1 探针模板（历史；现用 GPU4 resume0 / GPU2 FrontierCurr 等实际命令）
SESSION=pecp_kbv31footonly_corridor_v5_fixed1_gX
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=X
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless --video \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_5k \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

---

#### 2026-09-02：Foot-only KB corridor v5 scratch 三路（GPU4/5/6 + video@1k iter）

| run | GPU / tmux | task | iter | 备注 |
|---|---|---|---:|---|
| `kbv31footonly_corridor_v5_fixed1_5k_video` | GPU4 / `pecp_kbv31footonly_corridor_v5_fixed1_g4` | `…FootOnlyKB-Compact-ClosedLoop-Fixed1-LegsOnly` | 5k scratch | reward relevance gate **on** |
| `kbv31footonly_corridor_v5_train_10k_video` | GPU5 / `pecp_kbv31footonly_corridor_v5_train_g5` | `…FootOnlyKB-Compact-ClosedLoop-LegsOnly` | 10k scratch | v5 train pool；250-iter motion reload |
| `kbv31footonly_corridor_v5_fixed1_norewardgate_5k_video` | GPU6 / `pecp_kbv31footonly_corridor_v5_norewardgate_g6` | `…FootOnlyKB-NoRewardGate-Compact-ClosedLoop-Fixed1-LegsOnly` | 5k scratch | **reward** relevance gate off；PPO 33D identity gate **on** |

共用：`PERCEPTIVE_SONIC_MOTION_LIBS=…/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train`；
4096 env；`event_corridor`；`use_cache=false`；`--video --video_interval_iters=1000 --video_length=500`。

**2026-09-02 12:31 四路对照（Phase-A 分流）。** Foot-only env cfg 默认已切
`foot_only_lite`；GPU4/5/6 显式 Hydra 覆写回 **`event_corridor`**；GPU7 对照 GPU4
Fixed1，挂 **`foot_only_lite`**。

| run | GPU / tmux | Phase-A | iter | 对照 |
|---|---|---|---:|---|
| `kbv31footonly_corridor_v5_fixed1_5k_video` | GPU4 / `…_fixed1_g4` | **event_corridor** | 5k | 主 Fixed1 + reward gate on |
| `kbv31footonly_corridor_v5_train_10k_video` | GPU5 / `…_train_g5` | **event_corridor** | 10k | v5 train pool |
| `kbv31footonly_corridor_v5_fixed1_norewardgate_5k_video` | GPU6 / `…_norewardgate_g6` | **event_corridor** | 5k | reward gate off |
| `kbv31footonly_folite_v5_fixed1_5k_video` | GPU7 / `…_folite_v5_fixed1_g7` | **foot_only_lite** | 5k | vs GPU4（同 Fixed1 task） |

launch：`logs/launch/pecp_kbv31footonly_*_20260902_123100.log`。

**事故 / 恢复（2026-09-02 ~14:25）。** 修 GPU6 NoRewardGate 时误杀 GPU4/5/7 在训进程
（停于约 it220 / it203 / it245；盘上仅有 `model_0.pt`，`save_interval=500`）。
GPU6 保持不动（tmux `…_norewardgate_g6`，pid 277504）。GPU4/5/7 于 14:29 起
**120s 错峰** resume `model_0.pt`：

| 新 run_name | GPU | load_run | Phase-A |
|---|---|---|---|
| `…_fixed1_5k_video_resume0` | 4 | `2026-09-02_12-36-00_…_fixed1_5k_video` | event_corridor |
| `…_train_10k_video_resume0` | 5 | `2026-09-02_12-38-01_…_train_10k_video` | event_corridor |
| `…_folite_v5_fixed1_5k_video_resume0` | 7 | `2026-09-02_12-42-01_…_folite_v5_fixed1_5k_video` | foot_only_lite（默认） |

编排：`pecp_kbv31footonly_restore457` / `logs/launch/pecp_kbv31footonly_restore457_20260902_142941.log`。
未落盘的 ~200 it 进度无法恢复。Skill §5.0 已写入禁止宽匹配杀训。

**2026-09-02 GPU3 NoGate（对齐 GPU4 Fixed1）。** reward TCRS relevance **与** PPO
`tcrs_mean_identity_*` **全关**；其余同 GPU4（Fixed1 LegsOnly、event_corridor、v5 train、
4096、5k、video@1k）。对照链：GPU4 双门开 / GPU6 仅关 reward / GPU3 双关。

| run | GPU / tmux | 差异 |
|---|---|---|
| `kbv31footonly_corridor_v5_fixed1_nogate_5k_video` | GPU3 / `pecp_kbv31footonly_corridor_v5_nogate_g3` | task `…FootOnlyKB-NoGate-…`；scratch |

task：`…V31-FootOnlyKB-NoGate-Compact-ClosedLoop-Fixed1-LegsOnly`（env=NoRewardGate rewards；
PPO identity coef=0；style GAE 无 `low_relevance_foot_shape`）。

#### Foot-only per-env FrontierCurr（2026-09-02；GPU2 已开训）

新 task `…V31-FootOnlyKB-FrontierCurr-Compact-ClosedLoop-Fixed1-LegsOnly`（env cfg
`…FootOnlyKBFrontierCurr…Fixed1EnvCfg`）；**不改**基线
`terrain_levels_keybody_guidance`，故 GPU3/4/5/6/7 的旧课程语义不变。

每个 env 独立维护 frontier `L_i`；reset 按该 env 的
`60% L_i / 25% L_i−1 / 15% L_i+1` 采样；`L_i+1` 只作为 probe。
仅完成时位于该 env `L_i` 的 episode 计入 streak：连续 5 次 ready 升一级；
连续 3 次 traversal-bad 降一级。Probe 不改变 streak / frontier。
同批 reset 中 first-pin 与已完成 sibling 可并存（修过「有 first_ids 就整批早退」）。

严格晋级：

```text
ready = no_hard_fail
     ∧ no_bad_orientation
     ∧ path_frac >= 0.75
     ∧ mean(unweighted foot3d Gaussian) >= 0.10
     ∧ physics_ready
```

`physics_ready` 仅挡升、不降级：blocker 的 mean raw cost 上限为 support deficit `.10`、
expected-stance sole `vxy/vz` `.12/.12`、stumble `.03`；`foot_slip` 与
`relative_upright` 仅记录（不挡升）。
降级仅为 hard fail 或 `path_frac<.30`；KB / physics miss 均 stay。诊断 TB：
`Curriculum/keybody_gates/{hard_fail_rate,bad_orientation_rate,physics_*_pass_rate,frontier_*}`。

**GPU2 scratch（对齐 GPU4 Fixed1，2026-09-02 16:55）。** 仅动 2 号卡；未杀
GPU3/4/5/6/7。共用 motion / 4096 / 5k / video@1k / event_corridor / `use_cache=false`；
**scratch**（非 resume）。

| run | GPU / tmux | 差异 |
|---|---|---|
| `kbv31footonly_corridor_v5_fixed1_frontiercurr_5k_video` | GPU2 / `pecp_kbv31footonly_corridor_v5_frontiercurr_g2` | per-env FrontierCurr；launch `…_frontiercurr_g2_20260902_165500.log`；run `2026-09-02_16-55-26_…_frontiercurr_5k_video`；iter0≈34.8s/it；ckpt `model_0.pt` |

对照链（同日并行）：GPU4 双门开 + 旧 streak 课程 / GPU2 双门开 + FrontierCurr /
GPU6 仅关 reward / GPU3 双关 / GPU7 folite Phase-A / GPU5 train pool。

```bash
SESSION=pecp_kbv31footonly_corridor_v5_frontiercurr_g2
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-FrontierCurr-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_frontiercurr_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_kbv31footonly_corridor_v5_frontiercurr_g2_20260902_165500.log
'
```

---

#### 2026-09-02 20:51：FrontierCurr currsoft_v1（watchdog tick1）

**判定。** tick1 TB（`artifacts/footonly_watchdog/20260902_204634_tick1`）：GPU2 @it≈495，
`frontier_mean=0`、`physics_ok_rate=0`、`sole_vxy` pass=0（cost≈0.52≫0.12）、promote=0；
同时 GPU4/3/6/7 Fixed1 旧课程已到 terrain≈1.2–1.5。PPO 本身健康（KL≈0.015）。
属课程晋级门槛过严，非实现 bug。

**代码。** 仅改 `PerceptiveSonicKeyBodyGuidanceFootOnlyFrontierCurriculumCfg`：

| 参数 | 原 | currsoft_v1 |
|------|-----|-------------|
| `path_frac_up` | 0.75 | 0.65 |
| `support_cost_max` | 0.10 | 0.22 |
| `sole_vxy_cost_max` | 0.12 | 0.35 |
| `sole_vz_cost_max` | 0.12 | 0.30 |
| `stumble_cost_max` | 0.03 | 0.05 |
| diagnostic slip/upright max | 0.12/0.06 | 0.20/0.10 |

采样比与 streak 不变。未改 reward / obs / 其它卡。

**操作（skill §5.0）。** 等盘上 `model_500.pt` 后只停
`pecp_kbv31footonly_corridor_v5_frontiercurr_g2`；sibling GPU3–7 PID 复核存活；
resume 父 `2026-09-02_16-55-26_…_frontiercurr_5k_video` / `model_500.pt` →
`run_name=kbv31footonly_corridor_v5_fixed1_frontiercurr_currsoft_v1_resume500`。

---

#### 2026-09-03 02:49：FrontierCurr currsoft_v2（watchdog tick3）

**判定。** tick3（`artifacts/footonly_watchdog/20260903_024649_tick3`）：GPU2 currsoft_v1
@it≈1280，`physics_ok` 从 tick2 的 0.11 **回落到 0.043**，`sole_vxy` pass≈0.055
（cost≈0.58），`frontier_mean≈0.033` / max=2，terrain≈0.17；sibling Fixed1 terrain≈2.8。
PPO 仍健康。属课程仍过严（v1 不够），非实现 bug。

**代码。** 仅改 `FootOnlyFrontierCurriculumCfg` → currsoft_v2：

| 参数 | v1 | v2 |
|------|----|----|
| `path_frac_up` | 0.65 | 0.55 |
| `support_cost_max` | 0.22 | 0.30 |
| `sole_vxy_cost_max` | 0.35 | 0.55 |
| `sole_vz_cost_max` | 0.30 | 0.40 |
| `stumble_cost_max` | 0.05 | 0.08 |

**操作。** 只停 `…_frontiercurr_g2`；sibling 复核存活；resume
`2026-09-02_20-51-31_…_currsoft_v1_resume500` / `model_1000.pt` →
`…_currsoft_v2_resume1000`。

**核验。** 已见 `Learning iteration 1000/6000`；GPU2≈34.8 GiB；`env.yaml` 含 v2 阈值（path 0.55 / support 0.30 / vxy 0.55 / vz 0.40 / stumble 0.08）；sibling PID 277504/283458/286413/289286/298774 仍存活。

---

#### 2026-09-03：Foot-only 批失败结论（全停）

**判定：本批 Foot-only KB 走廊对照 + FrontierCurr 训练失败。**  
用户确认后于 2026-09-03 ~10:52 按 skill §5.0 **精确 PID** 停掉 GPU2–7 全部在训 Foot-only（未动 GPU1 `pecp_kb_guidance_curr_v1_20k_g1` / PID 427718）。证据：`artifacts/footonly_ppo_diag_20260903/`、canvas `footonly-ppo-vs-r3a-diag`；对照基线 `2026-08-06_12-01-55_pecp_delta_a_intent_r3a_soft`。

| GPU | run（末 ckpt） | 停时大致 progress |
|-----|----------------|-------------------|
| 2 | `…_currsoft_v2_resume1000` / `model_2000` | frontier 课表仍慢；σ 高 |
| 3 | `…_nogate_5k_video` / `model_2500` | 双关门；resmag↑ 仍抖 |
| 4 | `…_fixed1_5k_video_resume0` / `model_2500` | 主 Fixed1；LR 常贴地板 |
| 5 | `…_train_10k_video_resume0` / `model_2000` | **最差**：terr≈5.7、bad_ori≈0.37、rew≈1 |
| 6 | `…_norewardgate_5k_video` / `model_2500` | 回报最高仍高 σ |
| 7 | `…_folite_…_resume0` / `model_3000` | Phase-A folite；同族病 |

**断言（勿与「经典 KL 爆炸」混淆）：**

1. **不是** V7 式 `KL≫desired` 崩盘。late KL≈0.012–0.014≈desired；EV≈0.99；无 NaN。
2. **是** 学习动力学失败：`entropy_coef=0.005`（r3a_soft=`5e-4`）+ LegsOnly 12-D → `Policy/mean_noise_std≈0.48–0.53`（r3a≈0.20）；Δμ≪σ → 策略均值推不动，训练视频高频 jitter，**稳姿明显劣于早期 r3 / r3a_soft**。
3. Reward 主导从 r3a 的强 path/stance 换成 `kb_foot_pos_3d` + `kb_contact_timing`；`track_path_preservation` 弱；`track_sonic_anchor_*` 多为负（去 pelvis KB 后躯干/骨盆跟不上）。
4. 课程偏快：Fixed1 ~2.5k 已 terr≈4.3（r3a 同阶段≈3.4 且 reward 仍陡升）；g5 课表跑赢能力。path_frac 卡 ~0.53–0.55，eplen 早横盘。
5. 门控消融（g3/g6）**不能**救稳姿；关 identity 只抬 resmag，σ 仍顶满。
6. g4/g5/g7 LR 常贴 `adaptive_lr_min` → 即使 KL「看起来健康」，更新已被节流。

**后续约束：**

- **勿**从本批平台 / 高 σ ckpt 上 resume 当公平新基线；下一刀若做稳姿，优先 **scratch** 目标包（降 entropy / 收腿维 `max_noise_std` + 加强 path 正项 + 略收课程）。
- Foot-only「去 pelvis KB、脚点监督」叙事在本配置下 **未过关**；问题在探索尺度与目标形状，不在「再训几千 iter」。
- FrontierCurr currsoft_v1/v2 只说明课表过严可调，**不改变**本批整体失败判定。

---

#### Foot-only 下一刀方案（2026-09-03；2/3 未落代码）

**已落地（agent only）。** Foot-only 族：`entropy_coef=1e-3`；腿维 `max_noise_std=0.35`（LWRP 仅腿维）。Compact 非 Foot-only 不变。必须 **scratch** 起新 run，勿 resume 失败批。

**方案 A — Reward 结构（对照 R3/R3a，先讨论再改）。**

现状 Foot-only Compact late |term|：`kb_foot3d≈+0.4–0.6`、`kb_contact≈+0.2–0.3`、`path_preservation≈+0.08`；物理罚持续；`track_sonic_anchor_*` 多为负。  
R3/R3a 成功形态：`track_path_progress≈+4.5`、`track_path_short≈+2.5`、`foot_stance_support≈+1.5` 主导正梯度，style hinge 为罚。

| 包项 | 建议 | 理由 |
|------|------|------|
| A1 强 path | 恢复/加重可学 progress：`track_path_progress`（或等价）权重大幅抬到与 foot3d 同量级，或把 `track_path_preservation` `0.4→≥1.5–2.5` 并收紧 σ | 失败批 path 梯度太弱，课表却按 path_frac 晋级 |
| A2 脚点降权 | `kb_foot_pos_3d` `4.5→~2.0–2.5`；`kb_contact_timing` 保持或略降 | 避免脚点核吃掉全身进度信号 |
| A3 正支撑 | 可选加回轻量 `foot_phase_support` / 等价正支撑（≤1.0），与 expected-stance **deficit 罚** 分工：正项=站得住，罚=缺支撑 | 对齐 r3a「path+stance」双正轴 |
| A4 SONIC style | 暂不动 σ；若 A1–A2 后 anchor 仍长期强负，再略松 `track_sonic_anchor_pos_xy` | 防 style 与 foot3d 拉扯 |
| A5 GAE 桶 | path 正项进 **kb** 桶（与 foot3d 同头）或独立第四头——优先同 kb 桶，少动算法 | TripleGAE 分区要与新权重一致 |

验收（TB，~1–2k it）：`Episode_Reward` 中 path 类 |mean| 进入主导或并列主导；`Policy/mean_noise_std` 稳在 ≤0.30；`lr_floor_fraction_100` ≪ 失败批；视频 jitter 明显下降。正式分桶仍走 `v4_test_unseen_seed42`。

**方案 B — 课程（两选一或对照，先讨论再改）。**

| 选项 | 内容 | 适用 |
|------|------|------|
| **B1 默认回滚** | Fixed1 / train 继续用 `terrain_levels_keybody_guidance`（已是默认）；**废弃** FrontierCurr 作主线。参数建议略收：`path_frac_up` **0.65→0.70–0.75**，`success_streak` 5→6 或 `kb_foot3d_kernel_min` 略抬，减「课表跑赢策略」 | 最小改动；与失败批 Fixed1 sibling 同族 |
| **B2 R3a 风格改编** | 新 curr：path_frac **或** path-reward score 定方向；promote 加 **support/physics 门槛**（映射 R3a 的 `support_score_up` / contact cost）；**bad_ori / hard_fail 更敏感 demote**；KB kernel **仅 stay/promote 许可、不单独 demote**（保持 KeyBody 不变量） | 更接近 r3a「finish+path+support」；需新 `CurrTerm` + TB gates |
| **B3（不推荐主线）** | 继续 FrontierCurr + 再松门槛 | 已证课表可调但解不了 σ/reward；仅作科研消融 |

推荐实验编排（落地后）：**scratch Fixed1 ×（新探索）×（A 包）× B1** 为主；可选并行 **B2** 单卡。勿与失败批 resume 混比。

---

#### 2026-09-03：Foot-only 探索/奖励/课程 三路消融（scratch）

对照基线：`2026-09-02_14-30-07_kbv31footonly_corridor_v5_fixed1_5k_video_resume0`
（task `…FootOnlyKB-Compact-ClosedLoop-Fixed1-LegsOnly`、event_corridor、v5 train、4096、video@1k）。
**不** resume 失败批；**不**覆盖旧 Foot-only reward/curr cfg。

**代码（新 cfg，基线类保留）。**

| 层 | 新类 / 函数 | 相对基线差异 |
|----|-------------|--------------|
| Agent（全 Foot-only 族已改） | `entropy_coef=1e-3`；腿 `max_noise_std=0.35` | 失败批为 `5e-3` / `0.65` |
| Reward | `…FootOnlyKBPathProgRewardsCfg` | `track_path_preservation→track_path_progress(w=4.5)`；`kb_foot_pos_3d` `4.5→2.5` |
| Curriculum | `terrain_levels_keybody_guidance_r3alike` + `…FootOnlyR3aStyleCurriculumCfg` | path_frac **0.80/0.35**；path-score / support-cost / contact-cost；**hard_fail demote**；**仍 5 连胜 / 3 连败**；KB kernel promote-only |
| 顺带修复 | `terrain_levels_keybody_guidance` | 误用未定义 `frontier_now` → `levels_now`（否则 NameError） |

**Task。**

| 消融 | task 后缀 | GPU |
|------|-----------|-----|
| ① 仅探索 | `…FootOnlyKB-Compact-ClosedLoop-Fixed1-LegsOnly` | 2 |
| ② ①+奖励 | `…FootOnlyKB-PathProg-Compact-ClosedLoop-Fixed1-LegsOnly` | 3 |
| ③ ②+课程 | `…FootOnlyKB-PathProg-R3aCurr-Compact-ClosedLoop-Fixed1-LegsOnly` | 4 |

共用：`PERCEPTIVE_SONIC_MOTION_LIBS=…/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train`；
`event_corridor`；`use_cache=false`；`--video --video_interval_iters=1000 --video_length=500`；5k scratch。

**已开训（2026-09-03 ~11:31；错峰 ~25s）。** Sibling GPU1 PID `427718` 未动。

| run | GPU / tmux | log dir | 核验 |
|-----|------------|---------|------|
| `…_expl_5k_video` | 2 / `pecp_kbv31footonly_expl_g2` | `2026-09-03_11-31-02_…` | entropy=0.001；path_preservation；path_frac=0.65；iter≥0 |
| `…_pathprog_5k_video` | 3 / `pecp_kbv31footonly_pathprog_g3` | `2026-09-03_11-31-26_…` | path_progress=4.5；foot3d=2.5；curr 仍 keybody_guidance；iter≥0 |
| `…_pathprog_r3acurr_5k_video` | 4 / `pecp_kbv31footonly_pathprog_r3acurr_g4` | `2026-09-03_11-31-52_…` | r3alike；path_frac_up=0.8；streak 5；demote_on_hard_fail；iter≥0 |

launch：`logs/launch/pecp_kbv31footonly_{expl_g2,pathprog_g3,pathprog_r3acurr_g4}_20260903_113035.log`。

```bash
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
# GPU2 ①
SESSION=pecp_kbv31footonly_expl_g2
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_expl_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false
'
# GPU3 ② PathProg；GPU4 ③ PathProg+R3aCurr — 错峰 ~25s，task/run_name 按上表
```

**停训（2026-09-03 ~15:47）。** PathProg 三路（GPU3/4/5，含 SimpleHier）无向好信号：
`mean_reward` 早平台、`terrain`≲0.4、`phys/KB`≈0.11–0.12；末 ckpt 均为 `model_500.pt`
（停时 it≈550–560）。GPU2 expl / GPU6–7 SonicFoot / GPU1 sibling **未动**。

---

## 2026-09-03：Simple Hierarchical Intent–Feedback Adaptor（架构消融，已落地）

**动机。** 现有 Intent+CrossAttn+Event-GRU 上，`proprio` / `a_SONIC` / 整段 33-D
`control_intent` 都能直达 residual，容易学成 bypass，而不是
「terrain/motion planning intent → closed-loop feedback control」。

**唯一变量（相对 Foot-only Compact Fixed1）。** Actor 换成
`architecture=simple_hierarchical_intent`；reward / TripleGAE / 12-D legs /
entropy=`1e-3` / legs `max_std=0.35` / curriculum / Phase-A 不变。

| 块 | 结构 |
|----|------|
| Geom CNN | HM→Conv32 s2→Conv64 s2→**4×4 flatten**→Linear 1024→`h_geom` 256（无 GAP；无 token CrossAttn） |
| Intent MLP | `[h_geom; z_sonic(64); c_prospective(25)]` → 256 → `z_intent` 256 |
| Control MLP | `[z_intent; e_feedback(8); proprio_hist; a_SONIC]` → 256→256 → zero-init → μ_Δa 12 |
| 删除 | CrossAttn、Event-GRU、`contact_event` 入 actor、LayerNorm 堆叠 |
| 禁止 | `z_adapted = z_sonic + Δz` 回灌 SONIC decoder |

Foot-only 33-D 拆分：prospective=`[0:6,12,13:31]`（25）；feedback=`[6:12,31:33]`（8）。

**Task。**
`…FootOnlyKB-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly`
（env 复用 Compact Fixed1；runner
`…FootOnlyKBSimpleHierIntentFixedMotionRunnerCfg`）。

```bash
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
SESSION=pecp_kbv31footonly_simplehier_fixed1_gX
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=X
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_simplehier_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

验收对照 Compact Fixed1 sibling：reward / foot tracking 相当；KL/LR 更健康；
视频更稳；则结论为 residual terrain adaptation 不需要复杂 recurrent perceptive actor。

**GPU5 消融（对齐现行 GPU3 PathProg，仅换网络）。**  
task `…FootOnlyKB-PathProg-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly`
（PathProg env + SimpleHierIntent runner）。对照
`…_pathprog_5k_video`（GPU3，Event-GRU+CrossAttn）。

| run | GPU / tmux | 差异 vs GPU3 |
|-----|------------|--------------|
| `kbv31footonly_corridor_v5_fixed1_pathprog_simplehier_5k_video` | 5 / `pecp_kbv31footonly_pathprog_simplehier_g5` | `architecture=simple_hierarchical_intent`；其余同 PathProg Fixed1 |

**已开训（2026-09-03 ~11:42）。** log
`2026-09-03_11-42-47_…_pathprog_simplehier_5k_video`；dump：`architecture=simple_hierarchical_intent`、
`enable_event_gru=false`、path_progress=4.5、foot3d=2.5、path_frac_up=0.65；已过 iter 0。
Sibling GPU2/3/4/1 未动。
launch：`logs/launch/pecp_kbv31footonly_pathprog_simplehier_g5_20260903_114219.log`。

```bash
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
SESSION=pecp_kbv31footonly_pathprog_simplehier_g5
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=5
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-PathProg-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_pathprog_simplehier_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

---

## 2026-09-03：SonicFoot σ + maha=1 + 双 NoGate + SimpleHier（无 PathProg）

**动机。** PathProg 路径份额过大且非主瓶颈；希望在 **弱 path_preservation** 上压紧
脚跟踪、对齐 SONIC Table-S3 σ，并去掉两侧 TCRS gate 压力，同时用 SimpleHierIntent
测「是否需要复杂 recurrent actor」。

**高斯核对齐（关键）。** 历史 KeyBody 用 `exp(-0.5 (e/σ)^2)`；SONIC / AdaptLead 表用
`exp(-(e/σ)^2)`。本版为高斯核函数加 `maha_coef`（**默认 0.5**，不静默改 GPU2–5）；
本消融 RewTerm 显式 `maha_coef=1.0`，使 σ=0.1 与论文同读。课程门
`kb_foot3d_kernel_min` 同物理误差 remap：`0.067 → 0.0045`（`0.067^2`）。

| 项 | 取值 |
|----|------|
| Path | `path_preservation`（无 `path_progress`） |
| Foot3D | w=4.5；σ=0.1/0.1/0.1；`maha_coef=1.0` |
| Style | anchor XY/relZ/ori + upper pos/ori 均 `maha_coef=1.0` |
| Gate | reward relevance off；PPO `tcrs_mean_identity_*=0` |
| Actor | `simple_hierarchical_intent`；`enable_event_gru=false` |
| 探索 | entropy=`1e-3`；legs `max_std=0.35` |
| Curr | FootOnly 基线 path_frac；`kb_foot3d_kernel_min=0.0045` |

**Task。**
`…FootOnlyKB-SonicFoot-NoGate-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly`

**已开训（2026-09-03 ~14:57）。** GPU6 / tmux
`pecp_kbv31footonly_sonicfoot_nogate_simplehier_g6`；log
`2026-09-03_14-57-01_…_sonicfoot_nogate_simplehier_5k_video`；dump 已核：
`maha_coef=1.0`、σ=0.1、kernel_min=0.0045、`architecture=simple_hierarchical_intent`、
identity coefs=0、path_preservation 在 / path_progress 无、entropy=0.001、max_std=0.35；
已过 iter0。Sibling GPU2–5 未动。
launch：`logs/launch/pecp_kbv31footonly_sonicfoot_nogate_simplehier_g6_20260903_145633.log`。

```bash
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
SESSION=pecp_kbv31footonly_sonicfoot_nogate_simplehier_g6
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=6
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SonicFoot-NoGate-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_sonicfoot_nogate_simplehier_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

---

## 2026-09-03：GPU7 对齐 GPU6 — foot3d=2.5 + style/physics×1.5

**唯一变量（相对 GPU6 SonicFoot NoGate SimpleHier）。**  
`kb_foot_pos_3d` **4.5→2.5**；TripleGAE **style + physics** 桶权重整体 **×1.5**。  
σ / `maha_coef=1.0` / 无 PathProg / 双 NoGate / SimpleHier / entropy+std / 课程 remap / motion·corridor 同 GPU6。

| 桶 | 变更 |
|----|------|
| KB | foot **2.5**；contact=1.0、path_preservation=0.4 不变 |
| Style | XY/ori −0.375；relZ −0.18；upper ±−0.225；legs rate −7.5e-3 |
| Physics | support −0.75；vxy −0.45；vz/slip −0.30；stumble **−4.5**；upright −0.75；undesired −1.8；limit/term **−15** |

**Task。**
`…FootOnlyKB-SonicFoot-NoGate-Foot25StylePhys15-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly`
（runner 复用 GPU6 `…SonicFootStdNoGateSimpleHierIntentFixedMotionRunnerCfg`）。

**已开训（2026-09-03 ~15:22）。** GPU7 / tmux
`pecp_kbv31footonly_sonicfoot_nogate_foot25sp15_g7`；log
`2026-09-03_15-21-59_…_foot25sp15_5k_video`；dump：foot=2.5、maha=1、kernel_min=0.0045、
stumble=−4.5、undesired=−1.8、limit/term=−15、style 已×1.5；已过 early iters。Sibling GPU6 未动。
launch：`logs/launch/pecp_kbv31footonly_sonicfoot_nogate_foot25sp15_g7_20260903_152133.log`。

```bash
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
SESSION=pecp_kbv31footonly_sonicfoot_nogate_foot25sp15_g7
tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=7
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SonicFoot-NoGate-Foot25StylePhys15-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_sonicfoot_nogate_simplehier_foot25sp15_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

---

## 2026-09-03：权重再平衡 A/B（相对 GPU7 拉开区分度）

**动机。** TB：physics 实现贡献钉在 ~0.18；style adv≈无声；GPU7 均匀 ×1.5 已抬
phys/KB，但仍需正交探针——**稠密稳定** vs **style+phys 双抬**。

基线同 GPU6：SonicFoot σ/`maha=1`、无 PathProg、双 NoGate、SimpleHier。

| | G6 | G7 | **A DensePhys** (GPU3) | **B StylePhys** (GPU4) |
|--|----|----|------------------------|-------------------------|
| foot3d | 4.5 | 2.5 | **2.5** | **2.0** |
| style | 1× | 1.5× | **1×（不动）** | **2.5×** |
| dense phys | 1× | 1.5× | **2.5×** | **2.0×** |
| stumble | −3 | −4.5 | **−6** | **−6** |
| limit/term | −10 | −15 | **−10（不变）** | **−20** |
| 预期 phys/KB | ~0.33 | ~0.55 | **~0.7–0.9** | **~0.6+** |
| 预期 style/KB | ~0.14 | ~0.24 | **~0.14** | **≥0.30** |

**A 关键权重。** support −1.25；vxy −0.75；vz/slip −0.50；upright −1.25；undesired −3.0。  
**B 关键权重。** style：XY/ori −0.625；relZ −0.30；upper −0.375；rate −1.25e-2；
phys：support −1.0；vxy −0.60；vz/slip −0.40；upright −1.0；undesired −2.4。

**已开训（2026-09-03 ~15:54；错峰 20s）。**  
GPU3 `…densephys25_g3` / GPU4 `…foot20sp25_g4`；Sibling G2/G6/G7 未动。

```bash
# GPU3 A
--task=…Foot25DensePhys25-SimpleHierIntent-…Fixed1-LegsOnly
--run_name=kbv31footonly_corridor_v5_fixed1_sonicfoot_nogate_simplehier_densephys25_5k_video
# GPU4 B
--task=…Foot20Style25Phys20-SimpleHierIntent-…Fixed1-LegsOnly
--run_name=kbv31footonly_corridor_v5_fixed1_sonicfoot_nogate_simplehier_foot20sp25_5k_video
```

---

## 2026-09-06：五路 Fixed1 消融 scratch 重跑（唯一变量 = RSI XY rebase）

**动机。** 原 2026-09-03 五路（expl / SonicFoot / foot25sp15 / densephys25 / foot20sp25）
在 mid-clip RSI 下会落在 tile 中段 + 错位 Z。现默认
`rebase_rsi_xy_to_env_origin=True`；其余对齐原 task / motion v5 / `event_corridor` /
`--video` 5k scratch。

| 对照原 run | 新 run_name | GPU / tmux |
|------------|-------------|------------|
| `2026-09-03_11-31-02_…expl_5k_video` | `…expl_5k_video_rsirebase` | 0 / `pecp_kbv31_rsirebase_expl_g0` |
| `2026-09-03_14-57-01_…sonicfoot_…` | `…sonicfoot_nogate_simplehier_5k_video_rsirebase` | 2 / `…sonicfoot_g2` |
| `2026-09-03_15-21-59_…foot25sp15_…` | `…foot25sp15_5k_video_rsirebase` | 3 / `…foot25sp15_g3` |
| `2026-09-03_15-54-55_…densephys25_…` | `…densephys25_5k_video_rsirebase` | 4 / `…densephys25_g4` |
| `2026-09-03_15-55-16_…foot20sp25_…` | `…foot20sp25_5k_video_rsirebase` | 5 / `…foot20sp25_g5` |

共用：`PERCEPTIVE_SONIC_MOTION_LIBS=…/v5/train`；
`env.commands.motion.tcrs_phase_a_pipeline=event_corridor`；
`use_cache=false`；4096 env；5k；video interval 1000。GPU1 sibling
`pecp_kb_guidance_curr_v1_20k_g1` **未动**。

**已开训（2026-09-06 ~17:40；错峰 ~25s）。** dump 已核
`rebase_rsi_xy_to_env_origin: true` + `event_corridor`；expl/sonicfoot 已过 iter0。
launch：`logs/launch/pecp_kbv31_rsirebase_*_20260906_174018.log`。

### 停训 / 合同变更 / 事故恢复（2026-09-07）

**停训（按 tmux 精确 session）：** 停 `expl_g0` / `sonicfoot_g2` / `foot25sp15_g3` /
`foot20sp25_g5`；当时保留 `densephys25_g4` + `sonicfoot_train_g6`；GPU1 sibling 未动。

**默认合同（代码）：** `start_from_first_frame=True`（整段从 frame 0）；
`episode_length_s=20`；`tcrs_max_horizon=1000`（及 `DEFAULT_HOTPATH_MAX_H=1000`）。

**R3A / TightCurr 课程 vs reward weight（2026-09-07 确认）：** adapt-lead 分数对
RewTerm **weight 幅度不变**——tracking / constraint 用 `|weight|` 归一化 episode_sum；
gated support 分子分母各自除 weight；path/progress 来自运动几何。因此 Balanced 把
path↓、support `1.5→2.0` **不必**重调 `support_score_up=0.47` 等课程阈值。单测：
`tests/test_r3a_curriculum_weight_invariance.py`（3 passed）。仍会变分数的情况：改
term 形状、改名/删项、或 weight≈0 被跳过。

**事故：** 清理僵尸 launcher 时误崩 tmux server，densephys/full-train 进程被带崩。
已 resume（Hydra 仍钉旧合同 ep=10 / start_from_first_frame=false / H=512，避免中途换截取语义）：

| resume run | GPU / ckpt |
|------------|------------|
| `…densephys25_…_rsirebase_resume2000` → 后再 `…_resume2500` | 4 / `model_2000`→`model_2500` |
| `…train_sonicfoot_…_rsirebase_resume1749` → 后再 `…_resume2248` | 6 / `model_1749`→`model_2248` |

新 RSI=0 / ep20 合同用于后续 **scratch** 起训，勿混进上述 resume。

### 停训 G4/G6（2026-09-07 ~15:40）：课程过快、PPO 来不及学

用户按 session 精确停：`pecp_kbv31_rsirebase_densephys25_g4`、
`pecp_kbv31_rsirebase_sonicfoot_train_g6`。Sibling（FootSig G2/G3、R3a G5、GPU1）未动。

**判定。** 旧 SonicMaha 宽门（`kb_foot3d_kernel_min=0.0045` → `kb_quality_pass_rate≈1`）
下 path-only promote，地形升得比策略学得快：

| 线 | 末有效 run | TB 末 iter | terrain 轨迹（摘要） | 末盘 ckpt |
|----|------------|------------|---------------------|-----------|
| G4 DensePhys Fixed1 | `…/14-28-02_…_resume2500` | ~2667 | scratch `0→5.27`@2352；resume 后再爬 `0→0.36` | `model_2500.pt`（resume2500 目录；其后未再落盘） |
| G6 SonicFoot train | `…/14-35-00_…_resume2248` | ~2367 | scratch `0→7.02`@1782；resume 后再爬 `0→0.77` | `model_2248.pt`（在 `…_resume1749`；resume2248 未新写 ckpt） |

末段 TB 旁证：G4 `mean_ep_len≈235`、`motion_time_out≈0.86`、`mean_reward≈2.9`；
G6 `mean_ep_len≈238`、`bad_ori≈0.24`、`mean_reward≈4.1`。不作成功对照；后续难地形 /
全量 motion 应走 **紧课程**（FootSig015 SonicMahaTight 一类）或更慢 promote，勿再 resume
本宽课表链当公平对照。

---

## 2026-09-07：R3a-soft Fixed1（原 Intent 网 + 现合同）

对照旧 `r3a_soft`（08-06）：同一 soft reward + **Intent CrossAttn**（不换 SimpleHier）；
唯一合同升级 = `start_from_first_frame=True` / `episode_length_s=20` / `rebase_rsi_xy_to_env_origin=True`；
不开 TCRS。Fixed1 钉 `neutral_walk_ff_180_R_002__A534`；`motion_resample_interval=0`。

| 项 | 值 |
|----|-----|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Fixed1` |
| run_name | `pecp_delta_a_intent_r3a_soft_fixed1_fullclip_rsirebase_5k_video` |
| GPU / tmux | 5 / `pecp_r3a_soft_fixed1_g5` |
| motion | v5/train（单 key）；5k + video@1k |

**事故（起训后）：** 清理僵尸 `tmux new-session` PID 时连带打崩多路 sibling（GPU2/3/5/6 与旧 GPU4）。
已按 skill §5.0 恢复：DensePhys `model_2500`→G4；FootSig Fixed1 `model_0`→G2；FootSig train
`model_249`→G3；R3a Fixed1 `model_0`→G5；SonicFoot train `model_2248`→G6（仍钉旧 ep10/mid-clip/H=512）。
GPU1 sibling 全程未动。

**当前有效 R3a Fixed1：** `…/2026-09-07_14-34-29_…_resume0`（自 `14-24-36`/`model_0` resume）；
dump 核：`architecture=intent`、ep20、`start_from_first_frame=true`、`rebase=true`、`enable_tcrs=false`、
`filter_motion_keys=[neutral_walk…]`、**`terminate_on_motion_complete=false`**（该次 dump；代码基类现已默认 True）；
已过 Learning iteration。
launch：`logs/launch/pecp_r3a_soft_fixed1_g5_resume0_20260907_143123.log`。

**完成（2026-09-07 ~23:56）：** `model_4999.pt` / TB@4999。末态：reward≈125、ep_len≈893、
terr≈6.65、bad_ori≈0.18、`time_out≈0.82`、`motion_time_out≡0`。KL 健康；GPU5 已空。

---

## 2026-09-07：R3A TightCurr（Fixed1 + full；entropy 1e-3）

相对旧 R3A soft：仅收紧 terrain 课程 + PPO `entropy_coef=1e-3`（已写入
`PerceptiveSonicTeacherIntentR3APPOCfg`）。reward / Intent 网 / 29-DoF Δa /
`terminate_on_motion_complete=True` / ep20 / frame0 / RSI rebase 不变。旧 task
`…-R3A` / `…-R3A-Fixed1`（含 GPU5 在训 Fixed1）**未改、未重启**。

**TightCurr：** `terrain_levels_adapt_lead_streak`；原 path/style/support/contact/hard-fail
判据保留；`support_score_up=0.70`；`success_streak=5`；`fail_streak=3`。

| run_name | GPU / tmux | task |
|----------|------------|------|
| `pecp_delta_a_intent_r3a_tightcurr_fixed1_fullclip_rsirebase_termclip_5k_video` | 4 / `pecp_r3a_tightcurr_fixed1_g4` | `…-R3A-TightCurr-Fixed1` |
| `pecp_delta_a_intent_r3a_tightcurr_full_fullclip_rsirebase_termclip_5k_video` | 6 / `pecp_r3a_tightcurr_full_g6` | `…-R3A-TightCurr` |

Full：`max_num_load_motions=2048`，`adaptive_sampling.enable=false`，`motion_resample_interval=250`（runner 默认）。
Fixed1：单 `neutral_walk…`，`motion_resample_interval=0`。两者 5k + video@1k；v5/train。

```bash
# Fixed1 — GPU4
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_r3a_tightcurr_fixed1_g4 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=4
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-TightCurr-Fixed1 \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_tightcurr_fixed1_fullclip_rsirebase_termclip_5k_video \
  --logger=tensorboard \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_r3a_tightcurr_fixed1_g4_YYYYMMDD_HHMMSS.log
'

# full — GPU6（错峰 ~25s）
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_r3a_tightcurr_full_g6 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=6
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-TightCurr \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_tightcurr_full_fullclip_rsirebase_termclip_5k_video \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  2>&1 | tee logs/launch/pecp_r3a_tightcurr_full_g6_YYYYMMDD_HHMMSS.log
'
```

**已开训（2026-09-07 ~16:10；错峰 25s）。** dump 核：`entropy_coef=0.001`、
`support_score_up=0.7`、`success_streak=5`、`fail_streak=3`、`terminate_on_motion_complete=true`、
ep20 / frame0 / rebase；Fixed1/full 均已过 Learning iteration 0。Sibling G2/G3/G5/G1 未动。
launch：`logs/launch/pecp_r3a_tightcurr_{fixed1_g4,full_g6}_20260907_161004.log`。

**后续：** 课程参数再改后曾 scratch `currv2`；最终让位给下方 **R3A-Balanced**（reward+课程+PPO 合一）。

---

## 2026-09-07：R3A-Balanced（Fixed1 + full v5；termclip）

合一配方：`…-R3A-Balanced` / `…-R3A-Balanced-Fixed1`。相对旧 soft：

| 面 | 内容 |
|----|------|
| Reward | path `2.5/4.5→1.25/2.25`；support `1.5→2.0`；强化 clearance / slip / unsupported TD / 横向碰撞 / undesired；保留 SONIC Gaussian track；**接触**：当时仍为 soft per-frame `reference_contact_timing`（**已被 09-08 sidecar 事件级替换，见下节**） |
| 课程 | TightCurr：streak 3/3；`support_score_up=0.47`；`block_on_bad_orientation=True`（仅挡升级，不额外 demote）。**分数对 RewTerm weight 幅度不变**（见上文合同 + `tests/test_r3a_curriculum_weight_invariance.py`） |
| PPO | `entropy=1e-3`、`lr=1e-4`、`desired_kl=0.01`、5 epoch、LR floor `1e-5`、`residual_mag=0.05` 显式固化 |
| 合同 | `terminate_on_motion_complete=True`（`motion_time_out`）；ep20 / frame0 / RSI rebase；无 TCRS |

### 2026-09-09：proprio-Q Intent + TripleGAE（现行 agent）

Gym id 不变；**必须 scratch**（与旧 `architecture=intent` 单 critic ckpt 不兼容）。

| 项 | 现行 |
|----|------|
| CrossAttn Q | **仅** `proprio_hist`（`cross_attn_query=proprio_only`）；`h_ref` / `a_sonic` 不进 Q |
| Trunk | `[e_h; ctx; e_a; e_p] → 1024→512→512 → Δa`（`trunk_input=h_ctx_a_proprio`） |
| Embed | `adaptor_embed_dim=256`（CrossAttn 宽度不跟 trunk 第一层涨到 1024） |
| Critic | TripleGAE：`GroupedGAEPPO`，`group_names=[task,style,physics]` |
| Style 桶 | SONIC track + action/latent rates（`_R3A_BALANCED_STYLE_GAE_TERMS`） |
| Physics 桶 | slip/stumble/clearance/illegal/…（`_R3A_BALANCED_PHYSICS_GAE_TERMS`） |
| Task 余项 | path + `foot_stance_support` + gate（KBFoot 另含 `kb_foot_pos_3d`） |

回归：`tests/test_r3a_balanced_proprio_query_adaptor.py`。

### 2026-09-09 15:06：GPU7 scratch（proprio-Q + TripleGAE + currsoft）

| 项 | 内容 |
|----|------|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced` |
| GPU / tmux | **7** / `pecp_r3a_balanced_proprioq_triplegae_currsoft_g7` |
| run_name | `pecp_delta_a_intent_r3a_balanced_full_eventcurr_v2_proprioq_triplegae_currsoft_5k_video` |
| run dir | `logs/…/2026-09-09_15-06-09_…proprioq_triplegae_currsoft_5k_video` |
| 对照 | `2026-09-08_15-13-53_…eventcurr_v2…_5k_video`（同 task / motion / video / 4096 / 5k） |
| 差异 | 新 Intent + TripleGAE；课程 **currsoft**（`success_streak=1`，`out_of_window_down=0.30`；旧对照为 3 / 0.25） |

```bash
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_r3a_balanced_proprioq_triplegae_currsoft_g7 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_balanced_full_eventcurr_v2_proprioq_triplegae_currsoft_5k_video \
  --logger=tensorboard \
  --video --video_length 500 --video_interval 1000 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

**已开训（过 Learning iteration 0+）。** dump 核：`cross_attn_query=proprio_only`、`trunk_input=h_ctx_a_proprio`、`adaptor_hidden=[1024,512,512]`、`GroupedGAEPPO`+双 extra critic、currsoft 1/0.30、ep20 / frame0 / RSI rebase / H=1000、Δa=`legs_waist`。
launch：`logs/launch/pecp_r3a_balanced_proprioq_triplegae_currsoft_g7_20260909_150541.log`。

### 2026-09-09 15:25：GPU7 scratch 14D（锁 waist_yaw）

| 项 | 内容 |
|----|------|
| 动机 | `15-13-53` late KL≈0.04 中 ~99% 为 `waist_yaw` kl_μ → LR 贴地 |
| Δa | **14-D** `legs_waist_rp`（12 legs + waist_roll/pitch；yaw 锁 `a_SONIC`） |
| std | 走 `_delta_a_task_std_vectors`：腰维 init/min/max=`0.10 / **0.001** / 0.40`（**不是** KB 的 `0.08/0.02/0.40`） |
| 其余 | 同 proprio-Q + TripleGAE + currsoft + `15-13-53` motion/video 合同 |
| tmux / GPU | `pecp_r3a_balanced_proprioq_lwrp14_currsoft_g7` / **7** |
| run | `…/2026-09-09_15-25-44_…lwrp14_currsoft_5k_video` |

**已开训（iter≥0；盘上≥`model_249`）。** dump：`delta_a_joint_group=legs_waist_rp`，active=14 且无 `waist_yaw`；currsoft 1/0.30；`GroupedGAEPPO`。
launch：`logs/launch/pecp_r3a_balanced_proprioq_lwrp14_currsoft_g7_20260909_152517.log`。

**停训 @`model_1000`（2026-09-09 晚）：** 用户判定抬脚偏高；改加 swept clearance **软上界**后 resume（见下节）。父 ckpt 课程：competence≈2.82、terrain≈3.01。

### 2026-09-09 晚：cleover soft-over + resume1000（无优化器）

| 项 | 内容 |
|----|------|
| 动机 | Fixed1/Bal 抬脚偏高；单向 `foot_swept_clearance` 只罚 under →「宁高勿低」 |
| 代码 | `over = relu(sole_z − (required_z + slack))`；Huber 同 under；`slack=0.08`、`over_weight=0.35`（仅 Balanced） |
| Resume | 父 `15-25-44…lwrp14…/model_1000.pt`；`agent.resume_load_optimizer=false`；EventCurr/terrain **从 ckpt 还原**；丢弃 LR-floor 历史，LR 回 cfg 再自适应 |
| 目标 | `--max_iterations=4000`（1000→≈5000） |
| tmux / GPU | `pecp_r3a_balanced_proprioq_lwrp14_cleover_resume1000_g7` / **7** |
| run | `…/2026-09-09_18-05-30_…lwrp14_cleover_resume1000_5k_video` |

**已开训（Learning iteration 1000/5000+）。** log：`resume_load_optimizer=False`、EventCurr competence_mean=2.8181、Skipped optimizer+LR-floor；dump：`over_clearance_slack=0.08` / `over_weight=0.35`、14D lwrp、currsoft 1/0.30、ep20/frame0/RSI/H=1000。
launch：`logs/launch/pecp_r3a_balanced_proprioq_lwrp14_cleover_resume1000_g7_20260909_180504.log`。

### 2026-09-10：Balanced 支路重构（v6 + terrain/preserve + foothold + KB std）

| 项 | 内容 |
|----|------|
| 动机 | Bal reward 过密：terrain 适应与 dense SONIC style 双向拉扯，腰部矛盾梯度大 |
| Motion | **训练集改 v6**：`…/combined_motion_foot_support_no_slow_no_net_split_seed42_v6/train`（起训 `export PERCEPTIVE_SONIC_MOTION_LIBS=…`）；**`motion_family_sampling=None`**（v6 已滤 sideways/jump/…，开 sampler 会 `Empty target family pools`） |
| Reward | `R = R_terrain + R_physics + R_preserve`；`R_preserve = (1−g_need)·R_SONIC`；`g_need∈[0.2,0.9]` 由 curriculum terrain level 归一化（难地形仍 ≥10% style）；**只乘 reward，不乘 action / 不做 PPO gate** |
| Terrain | path short(**1.0**) / progress(**2.0**，**`pace_mix=0.75`**) + sidecar stance + swept clearance + **`foot_ref_anchored_foothold`(+2.00)**：**reference-relative correction** ``p_des=p_ref(u)+w(u)Δp_td``；swing 开始同 frame 搜 safe、**锁存 ``Δp_td``**（非整段追绝对 ``p_safe``）；``g_need(‖Δp‖)``（`need_eps=0.02`/`need_scale=0.05`）；`z_phase_start=0.85`；latch `(motion_id,event_id)` |
| Physics | slip / stumble / illegal / undesired / joint_limit / is_terminated / unsupported TD + **`track_severe_anchor_ori`**（大 hinge） |
| Preserve | anchor XY/Z/ori、upper pos/ori、anchor vel、action/meta/latent rate、anti_shake、feet_acc |
| 关掉 | late_swing XY speed、touchdown impact、contact force（不再全天候 dense） |
| Std | Bal LWRP14 → **KB 同款**：init=0.08、min=0.02、waist max=0.40 / legs max=0.65 |
| PPO | **`residual_magnitude_coef=0`**（避免第二路「别偏离 SONIC」与 reward 三分法混淆） |
| TripleGAE | style=preserve 项；physics=上列约束；task 余量含 clearance+foothold |
| 单测 | `tests/test_r3a_balanced_terrain_preserve.py`；`test_r3a_balanced_proprio_query_adaptor` 跟 std/GAE |
| 起训 | **scratch**（reward 合同大变，勿从 cleover 平台 resume）；**必须** `PERCEPTIVE_SONIC_MOTION_LIBS=…v6/train`；新 `run_name` |

```bash
tmux new-session -d -s pecp_r3a_balanced_v6_terrain_preserve_gX -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=X
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v6/train
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_balanced_v6_terrain_preserve_5k_video \
  --logger=tensorboard \
  --video --video_interval_iters=1000 --video_length=500 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

> **2026-09-10 ~11:33 GPU5 首启失败**：v6 + 默认 family sampler → `Empty target family pools: ['sideways_backward', …]`。已在 `PerceptiveSonicR3ABalancedEnvCfg` 冻 `motion_family_sampling=None`。
> **同日 ~11:38 二启失败**：`sidecar_sole_at_frames` 对 per-foot `touchdown (N,2)` 与 motion length `(N,)` 广播错误。已修；单测覆盖 `(N,2)`。
> **已开训（~11:42）**：tmux `pecp_r3a_balanced_v6_terrain_preserve_g5` / GPU5；run `…/2026-09-10_11-40-27_pecp_delta_a_intent_r3a_balanced_v6_terrain_preserve_5k_video`；已过 Learning iteration 0；v6 6734 catalog → load 2048；dump 核 `motion_family_sampling: null`、`pace_mix: 0.75`、`preserve_need_hi: 0.9`、foothold 在册、`residual_magnitude_coef: 0.0`。launch：`logs/launch/pecp_r3a_balanced_v6_terrain_preserve_g5_20260910_114000.log`。
> **停训 + sole 世界系修复后重拉（~14:45）**：旧 run 日志目录曾被误删；`map_sidecar_sole_to_command_world`（`+env_origins` + RSI）落地后 scratch。tmux 同名 `…_g5`；run `…/2026-09-10_14-45-54_*terrain_preserve_solefix_5k_video`；已过 iter 0→2；launch：`logs/launch/pecp_r3a_balanced_v6_terrain_preserve_g5_20260910_144528.log`。
> **停训 + foothold correction 语义修正（~15:18）**：solefix 后 G6 Episode≈0.06 @w=4.5 → 逐步均值≈0.013，根因是中后段追最终 ``p_safe^{td}``（健康 swing 仍距 TD 10–20 cm）。已改为 ``p_des=p_ref(u)+w(u)Δp`` + ``g_need(‖Δp‖)``；swing 内**冻结 ``Δp_td``**（同 capture frame），只刷新 ``p_ref(u)``；hold 跟 flight island（raycast 闪断不丢 Δp）。
> **corrtrack scratch 重拉（~15:39）**：tmux `…_g5`；run `…/2026-09-10_15-39-30_*terrain_preserve_corrtrack_5k_video`；已过 iter 0→4；foothold weight=2.0、Episode 早期因 need 门仍小（~0.006@iter4，随课程升高预期上升）；launch：`logs/launch/pecp_r3a_balanced_v6_terrain_preserve_g5_20260910_153904.log`。G3/G4 CapL 未动。

### 2026-09-10：R3A-KBUnified-Sidecar（KB Unified 奖励 × R3A 网络，无 Phase-A）

| 项 | 内容 |
|----|------|
| 动机 | 把 KB Unified EventCurr 的 reward 合同搬到 R3A-Balanced 的 Intent/PPO 上，但**跳过 TCRS/Phase-A**：脚跟踪与 expected-stance 全用在线 foothold + raw sidecar |
| Task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar` |
| Env / Runner | `PerceptiveSonicR3AKBUnifiedSidecarEnvCfg` / `…R3AKBUnifiedSidecarRunnerCfg`（**复用** Balanced ActorCritic：14-D `legs_waist_rp`、TripleGAE、`mag=0`、entropy=1e-3） |
| Reward 替换 | `kb_foot_pos_3d(+4.5)` → `foot_ref_anchored_foothold(+4.5)`（correction tracking + 冻 ``Δp`` + ``need_eps/scale=0.02/0.05``）；`expected_stance_*` / `foot_expected_stance_support_deficit` 加 `contact_source=\"sidecar\"`；**无** `low_relevance_foot_shape` |
| 其余权重 | 与 KB Unified NoTCRSGate 一致：path short **0.75** / progress **1.25**（`pace_mix=0.35`）/ stance **1.5** / stumble **−3** / undesired **−1.2** / style SONIC 项同 Unified |
| 课程 | EventCurr v2；contact_cost 用 deficit+stumble+undesired（对齐 Unified） |
| 单测 | `tests/test_r3a_kb_unified_sidecar_cfg.py` |

```bash
tmux new-session -d -s pecp_r3a_kb_unified_sidecar_gX -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=X
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v6/train
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_kb_unified_sidecar_v6_5k_video \
  --logger=tensorboard \
  --video --video_interval_iters=1000 --video_length=500 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

> **已开训（2026-09-10 ~12:13）**：tmux `pecp_r3a_kb_unified_sidecar_g6` / GPU6；scratch 5k；run `…/2026-09-10_12-13-31_pecp_delta_a_intent_r3a_kb_unified_sidecar_v6_5k_video`；已过 Learning iteration 0→1；v6 6734 catalog → load 2048；dump 核 `enable_tcrs_hotpath: false`、`motion_family_sampling: null`、`contact_source: sidecar`×3、`foot_ref_anchored_foothold`、`pace_mix: 0.35`、`delta_a_joint_group: legs_waist_rp`、`residual_magnitude_coef: 0.0`。launch：`logs/launch/pecp_r3a_kb_unified_sidecar_g6_20260910_121305.log`。Sibling G3/G4 CapL、G5 Balanced 未动。
> **solefix 重拉（~14:45，错峰 +25s）**：tmux 同名 `…_g6`；run `…/2026-09-10_14-46-20_*sidecar_v6_solefix_5k_video`；已过 iter 0→1；launch：`logs/launch/pecp_r3a_kb_unified_sidecar_g6_20260910_144528.log`。Sibling G3/G4 未动。
> **停训 + foothold correction（~15:18）**：与 Bal 同源修正（冻 ``Δp_td`` + need）；tmux `…_g6` 已 kill。
> **corrtrack scratch 重拉（~15:39，错峰 +25s）**：tmux 同名 `…_g6`；run `…/2026-09-10_15-39-56_*sidecar_v6_corrtrack_5k_video`；已过 iter 0→2；foothold weight=4.5；launch：`logs/launch/pecp_r3a_kb_unified_sidecar_g6_20260910_153904.log`。Sibling G3/G4 未动。
> **Sibling GPU7 LowerPreserve（~16:37）**：新 task `…-Sidecar-LowerPreserve`（下肢 deadzone + TripleGAE：style=lower、physics=接触包含 foothold、task=upper+path+root）；tmux `pecp_r3a_kb_unified_sidecar_lowerpreserve_g7`；run `…/2026-09-10_16-37-57_*lowerpreserve_corrtrack_5k_video`；已过 iter 0→1；**G6 原 Sidecar 继续训未动**。launch：`logs/launch/pecp_r3a_kb_unified_sidecar_lowerpreserve_g7_20260910_163730.log`。

### 2026-09-11：R3A-KBUnified-Sidecar-PosTrack（代码落地，未起训）

| 项 | 值 |
|---|---|
| Task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack` |
| 网络/PPO | Intent + TripleGAE；**Δa 全身 29-DoF**（`delta_a_joint_group=all`）；`init_noise_std=0.05` |
| Tracking | 正高斯（`maha_coef=1`）；下肢 pos/ori deadzone 0.02→0.10 m / 0.1→0.3 rad |
| Terrain | 仅 `foot_stance_support=+2`（sidecar legal）；**无** path / foothold |
| Illegal | 拆三项（无 EMA）：`illegal_out_of_window=-3`、`contact_duration_shortfall=-6`、`extra_contact_rising_edge=-12` |
| 课程 | 新函数 `terrain_levels_motion_horizon`：`time_outs`→level+1；硬终止→level−1；无 streak / path / contact 门 |
| 单测 | `tests/test_r3a_sidecar_postrack.py` |

```bash
tmux new-session -d -s pecp_r3a_kb_unified_sidecar_postrack -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=<GPU>
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_kb_unified_sidecar_postrack_5k_video \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

### 2026-09-09 晚：`Episode_Reward` lived-second 口径（代码；在跑 run 不停）

| 项 | 内容 |
|----|------|
| 问题 | Isaac 默认 `Episode_Reward = mean(sum) / max_episode_length_s`（固定 20s）。`motion_time_out` 早停时（cleover 上约 65%、均长~8s）项密度被系统性压低 |
| 改动 | `PerceptiveSonicRLEnv.load_managers` 挂 `install_lived_episode_reward_logging`：`Episode_Reward/*` → `mean(sum_i / lived_s_i)`；旧口径 → `Episode_Reward_MaxNorm/*`；另记 `Diagnostics/mean_lived_episode_length_s`、`lived_over_max_episode_s` |
| 范围 | **仅 TB 记录**；不改逐步 PPO reward、不改课程读 `_episode_sums` |
| 生效 | **下趟** PECP 起训/resume；**当前** `18-05-30` cleover **按用户要求不停，本 run 仍为旧口径** |
| 单测 | `tests/test_lived_episode_reward_logging.py` |
| 旧 run 回填 | `export_tb_scalars_csv.py` 默认写 `Episode_Reward_LivedApprox/*`（见文首「TensorBoard 曲线导出规范」） |

### 2026-09-09 16:07：waist std floor 核对 + KB 五路 KL/LR 扫描

**代码（floor 是否真存在）：**

| 配置源 | 腰维 min | clamp 路径 |
|--------|----------|------------|
| KB `_kb_legs_waist(_rp)_std_vectors` | **0.02**（yaw/roll/pitch 同） | `actor_critic.update_distribution` → `std.clamp_(min,max)` |
| Balanced LWRP14（≤2026-09-09） | **0.001**（旧 `_delta_a_task`） | 同上 |
| Balanced LWRP14（**2026-09-10+**） | **0.02**（对齐 KB `_KB_LWRP_*`） | 同上 |

KB dump（如 g5）：`waist_{yaw,roll,pitch}` 均为 `init=0.08 min=0.02 max=0.40`。

**KB 在训五路（全 15D `legs_waist`；对照 Balanced yaw≈99%→LR 贴地）：**

| run | ~TB step | lr_floor_frac100 | yaw/Loss_kl_μ | waist σ / top1 | 判定 |
|-----|----------|------------------|---------------|----------------|------|
| nogate g5 | 2776 | 0.07 | ~4% | yaw/roll/pitch σ≈0.11–0.16；top1≈ankle | **无**该病 |
| simplehier g2 | 2789 | 0.02 | ~1% | σ 健康；top1≈ankle/knee | **无** |
| CapL g3 | 504 | 0.01 | ~6% | σ≈0.07–0.09；top1 分散 | **无** |
| CapL g4 | 508 | ≈0 | ~7% | 同上 | **无** |
| **gate g6** | 2764 | **0.84**（LR≈5e-6） | ~17% | **pitch σ钉 0.020**；`std_at_floor=1`；top1=**dim8 pitch**；pitch kl_μ≫yaw | **有 LR 贴地，机制≠yaw 垄断** |

父 run `16-33-08_*_gate_5k_g6` 末期已是 top1=pitch、pitch kl_μ>yaw；currsoft resume 后 pitch 贴死 floor、floor_frac 升到 ~0.84。

**决策（未改训练）：** 不整批改 14D scratch——4/5 无 yaw→LR 病；gate 锁 yaw 也解不了 pitch@0.02。对症若动手：放松/去掉 waist pitch（及可选 yaw）的 `min=0.02`，或单独限权 pitch。

| run_name | GPU / tmux | task |
|----------|------------|------|
| `pecp_delta_a_intent_r3a_balanced_fixed1_fullclip_rsirebase_termclip_5k_video` | 4 / `pecp_r3a_balanced_fixed1_g4` | `…-R3A-Balanced-Fixed1` |
| `pecp_delta_a_intent_r3a_balanced_full_fullclip_rsirebase_termclip_5k_video` | 6 / `pecp_r3a_balanced_full_g6` | `…-R3A-Balanced` |

Full：v5/train、`max_num_load_motions=2048`、`adaptive_sampling=false`。Fixed1：单 neutral-walk。5k + video@1k。

**首启事故（17:00）：** `foot_slip` 误传 `_ADAPT_LEAD_FOOT_SCAN`（含 height scanner）→ Isaac 拒参；Fixed1 崩、full 同配置将崩。已改 `foot_slip` 为 contact/asset 专用 kwargs；精确 `tmux kill-session -t pecp_r3a_balanced_full_g6` 后 **scratch 重开**（sibling G2/G3/G5/G1 未动）。

**有效开训（2026-09-07 ~17:04）。** dump 核：path 1.25/2.25、support 2.0、slip −0.5、`support_up=0.47`、streak 3/3、`block_on_bad_orientation`、`terminate_on_motion_complete=true`、`entropy=0.001`；两边已过 Learning iteration 0。
run：`…/2026-09-07_17-04-24_…balanced_fixed1_…`、`…/17-04-50_…balanced_full_…`。
launch：`logs/launch/pecp_r3a_balanced_{fixed1_g4,full_g6}_20260907_170358.log`。

**课程–weight 解耦（同日确认）：** Balanced 改 reward 权重后仍沿用 TightCurr 阈值
（含 `support_score_up=0.47`）是刻意的——课程读的是归一化 score / 几何 progress，不是
加权 episode_sum。KBFoot 变体同契约。

**完成（2026-09-08 ~02:00）：** 两边均至 `model_4999.pt` / TB@4999。末态摘要：
Fixed1 — reward≈47、ep_len≈521、terr≈6.11、bad_ori≈0.098、`motion_time_out≈0.90`；
full — reward≈32、ep_len≈424、terr≈0.68、bad_ori≈0.092、`motion_time_out≈0.82`。
KL≈0.015–0.017，LR 贴 `1e-5`。GPU4/6 session 已结束。

**2026-09-09 定性视频（Fixed1 `model_4999`，inverse stairs）：**

| 项 | 内容 |
|----|------|
| ckpt | `…/2026-09-07_17-04-24_…balanced_fixed1_…/model_4999.pt` |
| motion | Fixed1 `neutral_walk_ff_180_R_002__A534` |
| 地形 | `inverse_pyramid_stairs` **L4 + L5**（`terrain_generator.curriculum=True` 钉难度行） |
| 产物 | `…/videos/inverse_stairs_L4L5_fixed1_model4999_currmesh_20260909_164426/success/…/{L4,L5}/…`（两段均 success） |
| 观感 | **明显抬脚**；**L4 inverse 无磕碰、无滑步**——用户判定本 run **走得好** |
| 备注 | 首录 `…162857…` 因 Fixed1 Record 误关 mesh curriculum 地形错，已弃；以 `currmesh_20260909_164426` 为准 |

**Full-motion：LR 贴地 + 课程贴底（2026-09-08 诊断，CSV `tb_scalars_stride10_trainstep.csv`）：**

| 信号 | Fixed1 | full | 解读 |
|------|--------|------|------|
| `Curriculum/terrain_levels`@末 | ≈6.1 | ≈0.68（KBFoot full≈0.18） | full 几乎不 promote |
| `Loss/learning_rate` | 末段≈1e-5 | **长期贴 1e-5** | adaptive LR 地板 |
| `Loss/kl` / `kl_mu` / `kl_sigma` | ≈0.015 / 0.015 / 0.0003 | 同量级 | **KL 来自 μ，不是 σ** |
| `std/arms_mean` 末 | **≈0.20（顶满）** | ≈0.14 | Fixed1 上肢探索预算被肩/肘吃掉 |
| `std/wrist_mean` 末 | ≈0.06 | **0.02 地板** | wrist 不是主矛盾 |
| `Episode_Reward/foot_stumble` | **无 tag** | **无 tag** | 当时只有 soft `foot_lateral_collision` |

**原因（按代码+TB，非猜测 bootstrap）：**

1. **课程贴底主因 = promote 证据不够，不是 GAE 坏了。** TightCurr 要 path/support/contact/finish 同时过线且 streak=3；full 动作池多样 + 弱接触监督 → support/contact 长期不够 → stay/demote 主导，terr 爬不动。`motion_time_out` 走 truncated→`time_outs` bootstrap，数学正确（见 sidecar 节）。
2. **LR 贴地 = KL>desired 的自适应结果。** `desired_kl=0.01`，实测 KL≈0.015–0.017 且 `kl_mu` 主导 → LR 被压到 `adaptive_lr_min=1e-5`。Full 上多样性更大，μ 更难对齐，更早/更久贴地板。
3. **29D 全关节 Δa 放大了上述问题。** Fixed1 上 `arms_mean` 顶到与腿同量级的 0.20：entropy 鼓励臂维探索，却对 PECP 接触几乎无贡献；full 上腕贴地板、臂仍抬，探索预算分配不健康。
4. **横向磕碰监督偏软。** 仅有 `foot_lateral_collision`（垂向减免的软 hinge），无 SSR 式 `foot_stumble` 硬计数 → 非法侧向蹭地负压不足（视频双/三脚与此一致，并与 sidecar timing 过弱叠加）。

**代码侧后续（同日落地，见下两节）：** legs+waist Δa；`foot_stumble` 替换 lateral；sidecar 事件接触 + illegal 课程门。应用新合同须 **scratch**，勿 resume 本批 29D ckpt。

---

## 2026-09-07：R3A-Balanced-KBFoot（Fixed1 + full v5）

相对 Balanced：仅换足部监督。stance（**该次训练时**）= ungated / 当时 Balanced 继承的 footprint support；
`foot_swing_clearance=null`；加 `kb_foot_pos_3d` +2.5（Phase‑A repaired sole，σ=0.15 isotropic，relevance）；
TCRS `event_corridor` hotpath + invalid 排除 PPO。其余 reward / TightCurr / PPO / termclip 同当时 Balanced
（含课程分数 weight‑invariant 契约）。**09-08 起代码**已改为 sidecar-legal stance + `illegal_foot_contact`（见下节）；本对 run **未含**该改动。

| run_name | GPU / tmux | task |
|----------|------------|------|
| `pecp_delta_a_intent_r3a_balanced_kbfoot_fixed1_fullclip_rsirebase_termclip_5k_video` | 0 / `pecp_r3a_balanced_kbfoot_fixed1_g0` | `…-R3A-Balanced-KBFoot-Fixed1` |
| `pecp_delta_a_intent_r3a_balanced_kbfoot_full_fullclip_rsirebase_termclip_5k_video` | 7 / `pecp_r3a_balanced_kbfoot_full_g7` | `…-R3A-Balanced-KBFoot` |

**已开训（2026-09-07 ~17:09；错峰 25s）。** dump：`enable_tcrs_hotpath=true`、`event_corridor`、
`kb_foot_pos_3d` w=2.5、`foot_swing_clearance=null`、`terminate_on_motion_complete=true`、entropy=0.001；
两边已过 Learning iteration 0。Sibling（含 Balanced G4/G6、FootSig G2/G3、soft Fixed1 G5、G1）未动。
launch：`logs/launch/pecp_r3a_balanced_kbfoot_{fixed1_g0,full_g7}_20260907_170929.log`。

**进度（2026-09-08 ~09:43）：** 仍训；盘上 `model_2000`；TB Fixed1@~2379 / full@~2138。
Fixed1 — reward≈48、ep_len≈486、terr≈6.08、bad_ori≈0.12、`motion_time_out≈0.88`；
full — reward≈31、ep_len≈406、terr≈0.16、bad_ori≈0.14、`motion_time_out≈0.77`（full 地形几乎未爬）。

**进度（2026-09-08 ~10:30）：** tmux 仍活（G0/G7）。TB：Fixed1@2500 terr≈6.14；full@2246 terr≈0.18（地形几乎未爬）。盘上 ckpt 略滞后于 TB（F1 `model_2000` / full 曾见 `model_999`）。

---

## 2026-09-08：Sidecar 事件级接触监督（代码落地；未起训）

动机：09-07 Balanced 视频仍见双/三脚落地；旧 `reference_contact_timing`（w=0.5、逐帧 soft 一致）偏弱，
ungated `foot_stance_support` 可在非法接触上继续拿分。收敛为两项，并取消 timing。

### Reward（`PerceptiveSonicR3AContactTimingRewardsCfg` → soft / Balanced / KBFoot）

| 项 | 形式 | 语义 |
|----|------|------|
| `foot_stance_support` | `foot_sidecar_stance_support_reward`；Balanced w=2.0 / soft 族 w=1.5 | 仅 **sidecar 期望接触 ∩ 实际接触** 上计 footprint 支撑率；飞行帧=0 |
| `illegal_foot_contact` | `illegal_foot_contact_penalty`；w=−1.0，返回 C≥0 | **窗外接触**（错脚/错时）+ **岛时长不足**（&lt;70% 参考岛；自然 falling edge **或** episode/`motion_time_out` flush）+ **岛内额外 rising edge**（debounce 后第 2+ 次落脚 / contact fragmentation） |
| `reference_contact_timing` | `None` | 功能并入 illegal |

实现：`mdp/sidecar_contact_rewards.py`；reset 挂 `tracking_z._reset_contact_event_reward_caches`。
单测：`tests/test_sidecar_contact_rewards.py`。

设计取舍：illegal 用**惩罚**而非「奖励正确落脚」——合法支撑已由 stance 正向付费；双脚落地需要负压，不能只是少拿分。

**岛内 fragmentation（2026-09-08 补强）：** 同一 sidecar stance island 内允许 **一次** debounce 后的实际 rising edge；第 2+ 次 latch-on
（接触→离开→再接触，且累计时长仍 ≥70% 因而躲过 duration deficit）在边沿步发出 `confidence` 代价
（`fragmentation_weight=1.0`；默认 `debounce_on/off_steps=2` @50 Hz≈40 ms）。与 `foot_slip` /
`foot_stumble` 互补：本项是事件级二/三次落脚的直接监督。课程 `illegal_cost` 仍读同一
`illegal_foot_contact` episode cost（已含 frag）。

### 课程（R3A + TightCurr）

独立门控（**不**并进 `contact_cost` 均值），weight-invariant `E[C]`：

| | 阈值 | 含义 |
|---|---|---|
| promote | `illegal_cost ≤ 0.12` | 非法接触够干净才升 |
| demote | `illegal_cost ≥ 0.35` | 过重则降 |
| 中间 | else | stay |

参数名：`illegal_cost_term_names=["illegal_foot_contact"]`、`illegal_cost_up/down`。

### `motion_time_out` ↔ GAE/PPO（核对结论）

按代码：**正确，未改算法**。

1. `motion_time_out`：`time_out=True` → truncated  
2. `is_finite_horizon=False`（默认）→ wrapper 写入 `infos["time_outs"]`  
3. PPO：`rewards += γ·V(s_t)·time_outs`，`dones=1` 截断跨 episode GAE  
4. Hard fall：`terminated & ~time_outs` → 不 bootstrap  

Full-clip 只是更频繁走这条已有路径；异常应优先查 reward/课程/接触，而非先怀疑 bootstrap。

### 下一步

- 用新配方 **scratch** 起 Balanced Fixed1（± full / KBFoot）；**勿**从 09-07 Balanced ckpt resume（reward 结构变了）。
- 在跑的 KBFoot / FootSig **不必杀**；它们仍是旧接触监督基线对照。
- 同日已叠加：**legs+waist Δa** + **`foot_stumble`**（见下节）。

---

## 2026-09-08：R3A 冻结合同 — legs+waist Δa + foot_stumble

### Δa 作用域

| 项 | 内容 |
|----|------|
| 默认 policy | `PerceptiveSonicTeacherIntentR3AActorCriticCfg`：`delta_a_joint_group=legs_waist`（15D） |
| 臂/腕 | 残差恒 0 → 关节目标 = `a_SONIC` |
| 覆盖范围 | R3A / TightCurr / Balanced / Lift / LegChain / KLSafe / V6–V7 / PrivObs 等 R3A runner；历史 `NoArms` 改为本类别名 |
| 更窄子类 | LegsOnly / LegsWaistRp 等仍可进一步收窄 |

动机：Balanced Fixed1 TB 显示肩/肘 `std` 顶到 ≈0.20（与腿同级），而 `kl_sigma` 可忽略——臂探索吞 entropy，不帮接触。

### 横向磕碰

| 旧 | 新 |
|----|----|
| `foot_lateral_collision`（软 hinge + 垂向减免；R3A w=−0.5 / Balanced −0.75） | **取消** |
| — | `foot_stumble`（`‖F_xy‖>3\|F_z\|` 计数；R3A w=−1.0 / Balanced −1.5） |
| 课程 `contact_cost_term_names` | `foot_lateral_collision` → `foot_stumble` |

与 sidecar `illegal_foot_contact` 互补：stumble 管力侧向非法；illegal 管 sidecar 事件窗外/时长。

### 起训提醒

新合同 = sidecar 接触 + legs_waist + stumble。**必须 scratch**；与 09-07 Balanced/KBFoot 29D ckpt 不兼容。

---

## 2026-09-08：Balanced full scratch 2k（sidecar+frag+stumble+legs_waist）

| 项 | 内容 |
|----|------|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced` |
| GPU / tmux | **4** / `pecp_r3a_balanced_full_sidecar_lw_2k_g4` |
| run_name | `pecp_delta_a_intent_r3a_balanced_full_sidecar_frag_lw_stumble_fullclip_rsirebase_termclip_2k_video` |
| iters | **2000** scratch；video@1000 |
| 合同核对 | sidecar-legal `foot_stance_support`；`illegal_foot_contact`（窗外+时长+岛内 extra rising）；`foot_stumble`；Δa=`legs_waist`；TightCurr **阈值不改** |
| TB 新标量 | `Curriculum/r3a_gates/legal_contact_coverage`；`…/out_of_window_contact_fraction`；`…/duration_shortfall_event_rate`；`…/extra_contact_rising_edges_per_reference_island`；`…/pass_{finish,track,support,contact,illegal}` 及 `/<motion_family>` |
| 目的 | 收集 predicate / 接触分布，**训完后再定** illegal/support 等精确阈值 |

```bash
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_r3a_balanced_full_sidecar_lw_2k_g4 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=4
# Sidecar ``auto`` manifest lives next to the v5 train root (not loco pkl-cache).
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced \
  --num_envs=4096 --max_iterations=2000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_balanced_full_sidecar_frag_lw_stumble_fullclip_rsirebase_termclip_2k_video \
  --logger=tensorboard \
  --video --video_length 500 --video_interval 1000 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

**已开训（2026-09-08 ~11:54；首启曾误用 loco cache 无 sidecar manifest → 立刻失败；改 v5/train 后过 Learning iteration 0）。**
Sibling G0/G2/G3/G7 未动。launch：`logs/launch/pecp_r3a_balanced_full_sidecar_lw_2k_g4_20260908_115420.log`。

**已停（~14:29 / ~iter 1230）**：用户停；由 EventCurr v2 5k 取代（见下节）。

---

## 2026-09-08：Balanced full scratch 5k（EventCurr v2）

| 项 | 内容 |
|----|------|
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced` |
| GPU / tmux | **4** / `pecp_r3a_balanced_full_eventcurr_v2_5k_g4` |
| run_name | `pecp_delta_a_intent_r3a_balanced_full_eventcurr_v2_sidecar_lw_stumble_fullclip_rsirebase_termclip_5k_video` |
| run dir | `logs/…/2026-09-08_15-13-53_…eventcurr_v2…_5k_video` |
| iters | **5000** scratch；video@1000 |
| 合同 | sidecar stance + illegal EMA（τ=0.11, dur×2, frag×3）；`foot_ref_stance_gate`；EventCurr v2（条件 support 0.28；事件 illegal promote-only；60/10/20/10 L/L−1/L+1/L+2）；`foot_stumble`；Δa=`legs_waist`；entropy=1e-3 |
| motion | v5/train（sidecar manifest） |
| Soft/TightCurr | gym **已废弃**；本 run 即现行 Direct Locomotion 入口 |

```bash
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_r3a_balanced_full_eventcurr_v2_5k_g4 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=4
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Balanced \
  --num_envs=4096 --max_iterations=5000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=pecp_delta_a_intent_r3a_balanced_full_eventcurr_v2_sidecar_lw_stumble_fullclip_rsirebase_termclip_5k_video \
  --logger=tensorboard \
  --video --video_length 500 --video_interval 1000 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

**已开训（2026-09-08 ~15:13；过 Learning iteration 0）。** Sibling G0/G2/G3/G7 未动。
launch：`logs/launch/pecp_r3a_balanced_full_eventcurr_v2_5k_g4_20260908_151329.log`。

### 2026-09-09：TB 导出 + 后期 LR 贴地因果

- CSV：`…/15-13-53_…/tb_scalars_stride10_trainstep.csv`（520 tags，stride=10，end=`Curriculum/terrain_levels`）。
- **结论（代码+全量 TB）：** 自适应 LR 降档门限是 `KL>2×desired=0.02`、升档 `KL<0.005`（每 minibatch）。早期 mean KL≈0.015 在死区，靠 minibatch 尖峰把 LR 打到 `1e-5`（首触 @234；~1.7k floor_frac→1）。~1.8k 后 mean KL→~0.04 且 **~99% 来自 `waist_yaw` 的 kl_μ**（kl_σ 可忽略），down_trigger≈90% → 地板被按死。课程仍爬到 terr≈1.04，不是课表卡死。完整图示见 Canvas `r3a-balanced-eventcurr-lr-floor`。

---

## 2026-09-08：KB V3.1 Unified（KB foot + R3A path + sidecar EventCurr-v2）

### 1. 动机与任务边界

Unified 不是把旧 R3A 与 KB V3.1 的所有 reward 简单相加，而是针对 full-motion
训练中已反复出现的两类互补现象收束出一条任务：

- R3A 的 short-path / progress / support 正项密集、起步快，但 full-motion 上容易出现
  课程低位、actor LR 长期贴地和落脚事件碎裂；
- KB V3.1 FootOnly 的 Phase-A sole target 更直接，GroupedGAE 下优化相对健康，
  但只靠 foot target 学得较慢，且 traversal/path credit 不够强；
- sidecar 已提供左右脚 stance island、持续时间与置信度，因此支撑奖励只承认合法
  stance，窗外触地、短接触和二/三次落脚由同一事件合同处罚；
- EventCurr-v2 将“能力等级”与“训练曝光难度”分离，避免 full-motion 因严格门槛
  永远只见 L0，同时避免 challenge 失败污染 competence 升降级证据。

控制合同为冻结 SONIC 加 15-D `legs_waist` residual：

\[
a=a_{\rm SONIC}+\operatorname{scatter}_{15\to29}(\Delta a),
\qquad a_{\rm SONIC}\ \text{冻结}.
\]

active joints 按 Isaac articulation / policy 顺序为双侧 hip pitch/roll/yaw、双膝、
双侧 ankle pitch/roll 与 waist yaw/roll/pitch；其余 14 个关节 residual 恒为零。
`residual_scale=1.0`，actor mean head 零初始化，初始 std 全维 0.08、floor 0.02；
腿部 std cap 0.35，三个 waist cap 0.40。

正式任务：

- gated：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-KB-V31-FootOnly-Unified-EventCurr-V6`
- 无 TCRS relevance gate：同名追加 `-NoTCRSGate`

两者均保留 Phase-A repaired sole target、33-D closed-loop control intent、sidecar
contact contract、EventCurr-v2 和三 critic；NoTCRSGate 只移除三条 relevance-conditioned
objective 路径，见下文。

### 2. 实际数据与 Phase-A 合同

以下以两条成功 run 的 `params/env.yaml` 为准，而不是按名称推断：

| 项 | 实际值 |
|----|--------|
| motion lib | v6 `train`，6,734 条 forward-locomotion motion |
| env / rollout | 4096 env，24 steps/iter，episode 20 s |
| clip 起点 | `start_from_first_frame=True` |
| RSI | `rebase_rsi_xy_to_env_origin=True` |
| Phase-A | **`foot_only_lite`**，`tcrs_phase_a_only=True`（不是 `event_corridor`） |
| Phase-A batch / horizon | `tcrs_chunk_size=4096`，`tcrs_max_horizon=1000` |
| invalid | retries=0；`tcrs_exclude_invalid_from_ppo=True` |
| cache / log | motion-array cache=256；hotpath verbose=false |
| family sampler | `motion_family_sampling=None`；由 v6 本身控制分布 |
| failure sampling | dump 中 `adaptive_sampling.enable=True`，bin=50、uniform=0.1、pre-failure window=200 |
| motion reload | 每 250 learning iterations 重载最多 2048 条 |

这里的 `tcrs_valid=0` episode 使用 sticky mask 排除出 PPO；它不是靠把 reward 乘零后
继续混入 GAE。NoTCRSGate 也不改变 invalid 排除或 sidecar confidence。

### 3. Reward：KB / traversal 主任务桶

总环境 reward 仍为 `R=Σ weight_i·term_i`。GroupedGAE 中未列入 style/physics
清单的 active term 进入 `kb`（remainder）critic。

| reward | w | 实际函数与计算 |
|--------|---:|----------------|
| `kb_foot_pos_3d` | +4.5 | `keybody_foot_pos_3d_tracking`；左右 sole 对 Phase-A target 的各向异性 Gaussian，`exp[-0.5((dx/.15)^2+(dy/.10)^2+(dz/.25)^2)]` 后双脚均值。gated 版再乘 `tcrs_valid·confidence·foot_credit`；NoTCRSGate 使用未加 relevance credit 的 kernel，但仍保留基础 TCRS validity/confidence scale。 |
| `track_path_short` | +0.75 | 过去 10 帧 robot/ref XY 路径都以窗口首点对齐，平均形状误差 `e`，返回 `exp[-(e/σ)^2]`；`σ=0.08→0.16` 随 terrain level 放宽。 |
| `track_path_progress` | +1.25 | robot 投影到 reference path；`0.65·r_prox+0.35·r_pace`。proximity 同时惩罚 along lag/ahead 与 lateral error（`σ_lag=.35→.70`、`σ_lat=.20→.45`）；pace 为截断的 `Δs_proj/Δs_ref`，ahead slack=.15、projection band=.75。 |
| `foot_stance_support` | +1.5 | `foot_sidecar_stance_support_reward`；只有 sidecar 期望该脚 stance 且真实接触时，该脚 footprint support 才计正分；按 sidecar confidence 和 expected-contact mass 归一化。`F_th=15 N`、force soft scale=5、support eps=.02、sole offset=-.035。flight 不给免费支撑分。 |
| `foot_ref_stance_gate` | +1e-6 | 诊断/课程条件门：任一脚处于 reference stance 时为 1。近零权重不承担 actor reward，主要用于计算 `E[support | ref stance]`。 |

gated 版 `kb_foot_pos_3d` 的 relevance credit 仍使用 V3 标定：令 shared elevation
`b=mean(Δz_L,Δz_R)`（FootOnly 不使用 pelvis），每脚 `rel_z=Δz_i-b`，则
`metric=sqrt[(softcap(||Δxy||,.12)/.05)^2+(softcap(|rel_z|,.20)/.10)^2]`；
`geom=.15+.85·smoothstep(metric,.25,1.25)`，
`elevation=smoothstep(|b|,.04,.16)`。flight 从 lift-off 起使用
`max(geom,elevation)`；stance credit 为
`clamp(.30+.35·max(other_geom,elevation)+.15·geom,.30,.80)`；最后统一乘
`quality=tcrs_valid·kb_confidence`。这是 reward/mean-identity credit，不是 action gate。

旧 `kb_contact_timing`、`track_path_preservation`、预测 swing support 与 clearance 正项在
Unified 中不启用；接触时序统一交给 sidecar stance reward 与 illegal event cost。

### 4. Reward：SONIC style / identity 保持桶

这些项进入 `style` critic（代码字段沿用 `foothold_reward_terms`）。Gaussian cost 均为
`1-exp[-0.5(e/σ)^2]`，函数输出非负、由负权重施加。

| reward | w | 实际函数与计算 |
|--------|---:|----------------|
| `track_sonic_anchor_ori` | -0.25 | raw-motion pelvis quaternion error；σ=.40 rad。 |
| `track_sonic_upper_pos` | -0.15 | pelvis、torso、双肩/肘/腕相对 body position error；σ=.10 m。 |
| `track_sonic_upper_ori` | -0.15 | 同一组 body 的相对 orientation error；σ=.25 rad。 |
| `track_sonic_anchor_pos_xy` | -0.25 | robot pelvis XY 对 raw-motion anchor XY；σ=.30 m。 |
| `track_sonic_anchor_rel_z` | -0.12 | pelvis 相对双 sole 平均高度对 raw motion；σ=.45 m，避免用绝对 world-Z 与台阶修复直接对打。 |
| `low_relevance_foot_shape` | -0.12 | 仅 gated 版：actual/raw sole 都转成各自 pelvis-heading local 后比较；10 cm dead zone，scale=.10、cap=4，再乘 `1-quality·foot_credit`，只在低 relevance 区域保持 SONIC 腿形。 |
| `action_rate_legs_l2` | -0.005 | 29-D 最终 joint target 中 hip/knee/ankle 的相邻 step 平方差求和；不含 waist 和上肢。 |

NoTCRSGate 从 reward manager 删除 `low_relevance_foot_shape`，所以 gated 有 22 个 active
reward term，NoTCRSGate 有 21 个；其余 style 权重不变。

### 5. Reward：接触物理 / safety 桶

| reward | w | 实际函数与计算 |
|--------|---:|----------------|
| `foot_expected_stance_support_deficit` | -0.5 | sidecar/TCRS 期望 stance 时，`relu(.80-realised_support)/.80` 的平方并按 confidence 聚合；好支撑为零，cap=1。 |
| `expected_stance_sole_vxy` | -0.3 | expected stance 内 `0.5(||v_xy||/.10)^2`，按脚 gated sum、cap=1。 |
| `expected_stance_sole_vz` | -0.2 | expected stance 内 `0.5(|v_z|/.08)^2`，cap=1。 |
| `foot_slip` | -0.2 | 真实接触脚 `0.5||v_xy||²/.25²`，`F_th=15 N`，cap=1。 |
| `foot_stumble` | -3.0 | 每脚 `1(||F_xy|| > 3|F_z|)`，并要求 `||F_xy||>1 N`；直接打击 riser/toe/side 碰撞。 |
| `relative_upright` | -0.5 | robot 与 raw-motion anchor 的 body-frame projected-gravity 差；`.30` warning dead zone，scale=.15 后平方。不是强制 world upright。 |
| `undesired_contacts` | -1.2 | 除左右 ankle-roll link 外任意 body 的接触力超过 20 N。 |
| `joint_limit` | -10 | Isaac Lab joint position limit cost。 |
| `is_terminated` | -10 | 仅 non-timeout termination 当步为 1。 |
| `illegal_foot_contact` | -1.0 | `C=C_out+2 z_duration+3 z_fragmentation`：窗外接触即时罚；reference stance island 结束时统计接触持续率，低于 .70 产生 shortfall impulse；同一 island 经 2-step on/off debounce 后第二次及以后 rising edge 产生 fragmentation impulse；两者用 τ=.11 s EMA trace 展宽。`F_th=15 N`、soft scale=5。 |

未启用的旧物理项包括 `unsupported_touchdown`、touchdown impact/contact-force、
late-swing XY speed、feet acceleration、upper/meta action-rate 和 anti-shake。当前合同避免
同一个接触失败被过多近义项重复计分。

### 6. TCRS relevance gate / NoGate 的严格差别

| 路径 | GPU6 gated | GPU5 NoTCRSGate |
|------|------------|-----------------|
| `kb_foot_pos_3d` | 乘 V3 foot relevance credit | `relevance_gated=False` |
| low-need raw foot-shape | `low_relevance_foot_shape=-0.12` | term 删除 |
| PPO actor-mean identity | `λ_off=.50`, `λ_on=.05` | 两者均为 0 |
| Phase-A target / intent | 保留 | 保留 |
| sidecar confidence/contact | 保留 | 保留 |
| invalid PPO exclusion | 保留 | 保留 |
| action 物理门控 | 无 | 无 |

因此 NoTCRSGate 是 reward/objective relevance ablation，不是“无 TCRS”或“纯 R3A”。
gated 版的 actor-mean identity 为 state-dependent PPO loss，约束的是 `μ_Δa`，不是 sampled
action，也不改环境实际执行 authority。

### 7. EventCurr-v2：升降级证据与 rollout 曝光

课程维护两个不同状态：

- `competence_level`：仅 base episode 提供升降级证据；
- `rollout_level`：本 episode 实际训练 terrain，可为 L−1/L/L+1/L+2。

只有 locomotion-compatible family 且 rollout mode=base 的 episode 更新 streak。代码允许
`normal_walk_jog_run`、`turning_curved`、`sideways_backward`、`speed_stride_variation`；
当前 v6 已过滤 sideways/backward 等禁用动作，因此实际证据来自 v6 中仍存在的兼容 family。

Promotion 必须同时满足：

| predicate | promote 阈值 |
|-----------|--------------|
| finish | reference travel≥.25 m 时 path completion≥.75；否则 progress≥.75 |
| tracking cost | ≤.50；统计 anchor XY/rel-Z/ori 与 upper pos/ori |
| path reward score | ≥.25；来自 short+progress |
| conditional support | `E[foot_stance_support | foot_ref_stance_gate] ≥ .28` |
| contact cost | ≤.25；来自 support deficit + stumble + undesired contact |
| legal coverage | ≥.78 |
| out-of-window contact | ≤.30（2026-09-09：原 .25 贴 TB mean≈.25，是 pass_illegal 主瓶颈；放宽到约 p90） |
| duration-shortfall event rate | ≤.22 |
| extra rising edges / reference island | ≤.50 |
| orientation | 本 episode 不得触发 `bad_orientation` |
| streak | **1** 次 base 合格后 `L←L+1`（原连续 3 次；full-motion 过严） |

Demotion 只由 hard fall、finish<.30（或 stationary-reference progress<.30）、tracking
cost≥1.50、contact cost≥.90 触发，连续 3 次后 `L←L−1`。**support quality 和四个
illegal-event 指标只阻止升级，不触发降级**。配置中的 `path_score_down=.08` 已落盘，
但当前 `terrain_levels_r3a_event_curr_v2` 实现没有用它构造 demote predicate；实际降级
仍按上述 finish/track/contact/hard-fail 语义。

每次 reset 的 rollout exposure：

| mode | 比例 | terrain | 是否更新 competence/streak |
|------|----:|---------|----------------------------|
| base | 60% | L | 是（还需 family eligible） |
| rehearse | 10% | max(L−1,0) | 否，冻结 streak |
| frontier | 20% | min(L+1,5) | 否，冻结 streak |
| challenge | 10% | min(L+2,5) | 否，冻结 streak |

competence 与 rollout 均封顶 L5。到达 L5 后不会随机回到任意低难度；账面曝光约为
90% L5、10% L4（frontier/challenge 均 clamp 到 L5）。

### 8. PPO / GroupedGAE 实际参数

| 参数 | 实际值 |
|------|--------|
| algorithm | `PerceptiveSonicTeacherGroupedGAEPPO` |
| rollout | 4096 env × 24 steps ≈98k transitions/iter |
| epochs / minibatches | 5 / 4（每 rollout 约 20 次 minibatch update） |
| `gamma` / `lam` | .99 / .95 |
| PPO clip | .20 |
| actor LR | 1e-4，adaptive；min=5e-6、max=2e-4、`desired_kl=.01` |
| critic LR | 1e-3 |
| entropy | 1e-3 |
| Gaussian std | state-independent、learnable；15-D init=.08、floor=.02；腿 cap=.35、waist cap=.40 |
| value loss | coef=1，clipped value loss=true |
| max grad norm | 1.0 |
| advantage | `normalize_advantage_per_mini_batch=False`；三头 GAE 直接相加后统一 normalize；`balance_group_advantages=False` |
| residual auxiliaries | magnitude/velocity/acceleration/flat-identity coef **全部 0**；尤其 `residual_magnitude_loss` 已明确关闭 |
| TCRS mean identity | gated `.50→.05`；NoTCRSGate `0→0` |
| contact predictor | enable=true；LR=1e-3，2 epochs，batch=4096；τ/ρ/unsafe coef=1，unsafe positive weight=4 |
| optional PPO modules | RND=null，symmetry=null，empirical observation normalization=false |
| diagnostics | actor-head gradient audit 每 50 iter |
| run | seed=42，max iterations=5000，save interval=500 iter |
| video | 每 **1000 learning iter** 一次、长度 500 env steps |

三头 reward 分区为：

| critic/GAE | terms |
|------------|-------|
| `kb`（remainder） | `kb_foot_pos_3d`、`track_path_short`、`track_path_progress`、`foot_stance_support`，以及近零权 `foot_ref_stance_gate` |
| `style` | anchor ori/XY/rel-Z、upper pos/ori、legs action-rate；gated 版另含 low-relevance foot shape |
| `physics` | expected-stance support/vxy/vz、slip、stumble、relative-upright、undesired contact、joint limit、termination、illegal-foot-contact |

### 9. 当前 scratch（含架构消融）

| GPU | 变体 | actor | run dir |
|-----|------|-------|---------|
| 5 | NoTCRSGate | Intent + EventGRU | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-09-08_16-33-07_kbv31footonly_unified_eventcurr_v6_nogate_5k_g5` |
| 6 | gated | Intent + EventGRU | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-09-08_16-33-08_kbv31footonly_unified_eventcurr_v6_gate_5k_g6` |
| 2 | NoTCRSGate | **SimpleHier**（无 EventGRU） | `logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-09-08_17-20-18_kbv31footonly_unified_eventcurr_v6_nogate_simplehier_5k_g2` |

**2026-09-09 currsoft resume（现行）：** 停上表 scratch @`model_2249`，加载新门槛
（`success_streak=1`，`out_of_window_down=0.30`）后 resume。旧 ckpt 无 EventCurr 状态，
故用 `agent.resume_event_curr_competence_mean` 按停训前 TB mean 种子（G5=0.261 / G6=0.297 /
G2=0.260）；Runner 现亦把 `event_curr_curriculum_state` 写入后续 ckpt。再训
`--max_iterations=2751`（2249→≈5000）。正式目录：

| GPU | tmux | run dir |
|-----|------|---------|
| 5 | `pecp_kbunified_nogate_currsoft_g5` | `…/2026-09-09_11-36-06_*_nogate_currsoft_resume2249_g5` |
| 6 | `pecp_kbunified_gate_currsoft_g6` | `…/2026-09-09_11-37-11_*_gate_currsoft_resume2249_g6` |
| 2 | `pecp_kbunified_nogate_simplehier_currsoft_g2` | `…/2026-09-09_11-38-18_*_simplehier_currsoft_resume2249_g2` |

启动已核：competence seed 命中、Learning iteration 自 2249 续跑、dump 新门槛。
（中间曾有并发起场失败 / socket 误杀；以本表三目录为准，勿用 `11-28-*` 半截 run。）

**2026-09-09 14:40 进度对齐（currsoft resume）：** G5≈2645 / G6 同族 / G2≈2653；
competence≈2.07–2.10；reward G5≈12.6、G2≈10.9；G2 σ 仍偏紧（≈0.056），G5≈0.102；
LR 已落到 1e-5 量级。currsoft 后课程明显加速（相对旧门槛 @2.2k 的 ≈0.26）。

**2026-09-09 16:07 KL/LR 扫描（详见上文 Direct「16:07」节）：** 盘上 ckpt ≥`model_2748`（G5/G6/G2）。
G5/G2 **无** yaw 主导的 LR 贴地；**仅 G6 gate** `lr_floor_frac100≈0.84`，主因
`waist_pitch` σ 钉 `min=0.02`（非 Balanced 式 yaw≈99%）。**未**因此整批改 14D scratch。

### 10. SimpleHier Capacity-L 扩网（GPU3/4，2026-09-09）

动机：currsoft 放开课程后，在 **无 EventGRU 的 SimpleHier** 上试一次干净容量放大
（不扩 height CNN / `z_intent=256` / 15-D 头 / reward / PPO）。对照是 G2 基线 SimpleHier
（默认 intent 隐层 `(256,)`、control `(256,256)`、critic `(256,256,256)`）。

| GPU | tmux | task 后缀 | 与基线差异 | run dir |
|-----|------|-----------|------------|---------|
| 3 | `pecp_kbunified_capl_actor_currsoft_g3` | `…-CapacityL-Actor` | intent `[512,512]`；control `[1024,512,256]`；critic 仍 `[256,256,256]` | `…/2026-09-09_11-49-04_kbunified_nogate_simplehier_capl_actor_currsoft_g3` |
| 4 | `pecp_kbunified_capl_actorcritic_currsoft_g4` | `…-CapacityL-ActorCritic` | 同上 actor + critic `[512,512,256]` | `…/2026-09-09_11-49-03_kbunified_nogate_simplehier_capl_actorcritic_currsoft_g4` |

共享合同：NoTCRSGate Unified EventCurr-v6 env；`architecture=simple_hierarchical_intent`；
`enable_event_gru=false`；Δa=`legs_waist` 15D；v6 train pool；4096 env；**scratch** 5k；
currsoft 门槛（`success_streak=1`，`out_of_window_down=0.30`，dump 已核）；
`--video_interval_iters=1000`。首启 `…_20260909.log` 未进入训练即退出，正式以
`…_20260909_rerun.log` / 上表 run dir 为准（`model_249.pt` 已落盘）。

**2026-09-09 14:40 进度（~370–375 / 5000）：**

| | CapL-Actor (G3) | CapL-AC (G4) |
|--|----------------:|-------------:|
| iter | ~373 | ~375 |
| mean_reward（近 25） | ≈12.5 | ≈12.7 |
| competence / terrain | ≈2.13–2.18 | ≈2.10–2.15 |
| pass_illegal（近 25） | ≈0.49 | ≈0.49 |
| mean_noise_std | ≈0.078 | ≈0.077 |
| KL（近 25） | ≈0.0145 | ≈0.0145 |
| actor LR（近 25） | ≈8e-5（末点曾触 5e-6 地板，需盯） | ≈1.0e-4 |

早段爬课：it50≈0.3 → it100≈0.7 → it200≈1.35 → it350≈2.05（it250 为 motion reload
伪影：reward/illegal 骤降）。相对旧门槛 G2/G5 在 2.2k 仍贴 ~0.26，这是 **currsoft**
主导的加速，不是 Capacity-L 独有；G3↔G4 目前几乎同速，**尚无**「加宽 critic 额外增益」
的信号。继续训到 ≥1k 再比 G2 同门槛轨迹与 σ/LR。

**2026-09-09 16:07：** 盘上 ≥`model_500`；TB@~504–508：`lr_floor_frac100`≈0–0.02，
yaw/Loss_kl_μ≈6–7%，腰维 σ≈0.07–0.09 **未**贴 0.02 floor——**无** yaw→LR 贴地迹象，不改 14D。

G5/G6 为 v6 full train、4096 env、5k scratch，已通过首次 PPO update。首轮曾因 Unified
action 已扩为 15-D、但继承的 residual-magnitude dim-weight 仍为 12-D 而退出；现已同时：

1. 将 dim-weight 合同改为与 `_LEGS_WAIST_JOINT_NAMES` 同序的 15-D；
2. 按最终设计把 `residual_magnitude_coef` 明确设为 0，不用全局幅值 loss 限制 residual；
3. 将训练视频明确改为每 1000 learning iter 录制一次（G5/G6 若 CLI 误传 `--video_interval` 则为 env-step 语义；G2 已用 `--video_interval_iters=1000`）。

GPU2 SimpleHier 消融（2026-09-08 17:20）：task
`…Unified-EventCurr-V6-NoTCRSGate-SimpleHierIntent`；env 与 G5 相同；dump 已核
`architecture=simple_hierarchical_intent`、`enable_event_gru=false`、Δa=15、
`start_from_first_frame=True` / `episode_length_s=20` / `tcrs_max_horizon=1000` /
`rebase_rsi_xy_to_env_origin=True` / `motion_family_sampling=None`；tmux
`pecp_kbunified_nogate_simplehier_g2`；launch
`logs/launch/pecp_kbunified_nogate_simplehier_g2_20260908_171949.log`。Learning iteration ≥0
已过；早段 `competence≈0`、`legal_coverage≈0.86` 属预期，勿与旧 FootSig015 紧课程混比。

该修复只解决启动合同，不构成训练效果结论。后续主比较：G5↔G6（gate）与 G2↔G5（actor）
的 residual 选择性、terrain competence、event-contact quality、KL/LR 和三头 advantage。

实现入口：reward/env/curriculum 绑定见 `kb_guidance_env.py`，事件 reward 见
`mdp/sidecar_contact_rewards.py`，课程状态机见 `mdp/curriculums.py`，PPO/runner 分桶见
`agents/rsl_rl_perceptive_sonic_teacher_cfg.py`，Gym task 注册见 `perceptive_sonic/__init__.py`。

---

## 2026-09-07：DensePhys25 + Footσ0.15 + AnchorVel（整段 clip / ep20 / 紧课程）

相对 DensePhys25：`kb_foot` σ `0.10→0.15`（weight 仍 2.5）；新增 raw **pelvis**
`track_sonic_anchor_lin_vel_xy`(+0.5/σ=0.5) + `track_sonic_anchor_ang_vel_z`(+0.25/σ=1.0)；
physics/style 其余继承 DensePhys25。合同：`start_from_first_frame=True`、
`episode_length_s=20`、`tcrs_max_horizon=1000`、`event_corridor`、RSI rebase on。

**课程（SonicMahaTight，相对历史 SonicMaha 0.0045）：**
`kb_foot3d_kernel_min=0.368`（≈15 cm @ σ=0.15 / maha=1，`exp(-1)`）；
`path_frac_up=0.75`；`success_streak=5`；`block_on_bad_orientation=True`。
旧宽课程 scratch（`2026-09-07_10-36-*`）已停并 **删盘**，不作对照。

| run_name | GPU / tmux | task |
|----------|------------|------|
| `…fixed1_densephys25_footsig015_anchorvel_5k_video` | 2 / `pecp_kbv31_footsig015_anchorvel_fixed1_g2` | `…FootSig015AnchorVel-…-Fixed1-LegsOnly` |
| `…train_densephys25_footsig015_anchorvel_5k_video` | 3 / `pecp_kbv31_footsig015_anchorvel_train_g3` | `…FootSig015AnchorVel-…-LegsOnly` |

全量：`max_num_load_motions=2048`，`motion_resample_interval=250`；
`adaptive_sampling.enable=false`（整段 frame0 会清零 failure-bin start，within-clip
failure 采样无效，故关掉）。Fixed1 本就关 adaptive。Family 采样仍开。

```bash
# Fixed1 — GPU2
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_kbv31_footsig015_anchorvel_fixed1_g2 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SonicFoot-NoGate-Foot25DensePhys25-FootSig015AnchorVel-SimpleHierIntent-Compact-ClosedLoop-Fixed1-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_fixed1_densephys25_footsig015_anchorvel_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_kbv31_footsig015_anchorvel_fixed1_g2_YYYYMMDD_HHMMSS.log
'

# train pool — GPU3（错峰 ~25s）
tmux -S /tmp/tmux-2036/default new-session -d -s pecp_kbv31_footsig015_anchorvel_train_g3 -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=3
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
export HYDRA_FULL_ERROR=1
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SonicFoot-NoGate-Foot25DensePhys25-FootSig015AnchorVel-SimpleHierIntent-Compact-ClosedLoop-LegsOnly \
  --num_envs=4096 --max_iterations=5000 --headless \
  --video --video_interval_iters=1000 --video_length=500 \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=kbv31footonly_corridor_v5_train_densephys25_footsig015_anchorvel_5k_video \
  --logger=tensorboard \
  env.commands.motion.tcrs_phase_a_pipeline=event_corridor \
  env.commands.motion.max_num_load_motions=2048 \
  env.scene.terrain.terrain_generator.use_cache=false \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  2>&1 | tee logs/launch/pecp_kbv31_footsig015_anchorvel_train_g3_YYYYMMDD_HHMMSS.log
'
```

**已开训（2026-09-07 ~11:45；紧课程 scratch）。** 旧 `10-36-*` 目录与 launch 已删。
dump 核：`kb_foot3d_kernel_min=0.368`、`path_frac_up=0.75`、`success_streak=5`、
`block_on_bad_orientation=true`、σ=0.15、vel 两项、ep20、H=1000、`start_from_first_frame: true`；
Fixed1/train 已过 iter0。run：`…/2026-09-07_11-46-16_…fixed1_…`、`…/2026-09-07_11-46-42_…train_…`。
launch：`logs/launch/pecp_kbv31_footsig015_anchorvel_{fixed1_g2,train_g3}_20260907_114550.log`。

---

## 2026-09-03 — SimpleHier + Correction Decoder（z_intent → future Δfoot）

对齐 Fixed1 rsirebase sonicfoot（reward / NoGate / SimpleHier / `event_corridor` /
5k / video / v5 train path / RSI rebase），唯一差异 = **full train motion lib**
（`max_num_load_motions=2048`，`motion_resample_interval=250`）。

| run_name | GPU / tmux | task |
|----------|------------|------|
| `kbv31footonly_corridor_v5_train_sonicfoot_nogate_simplehier_5k_video_rsirebase` | 6 / `pecp_kbv31_rsirebase_sonicfoot_train_g6` | `…SonicFoot-NoGate-SimpleHierIntent-Compact-ClosedLoop-LegsOnly` |

对照 Fixed1：`2026-09-06_17-41-09_…fixed1_sonicfoot_…_rsirebase`（GPU2）。

**已开训（2026-09-06 ~18:08）。** dump 已核 `max_num_load_motions: 2048`、
`rebase: true`、`event_corridor`、`architecture: simple_hierarchical_intent`、
`motion_resample_interval: 250`、`entropy_coef: 0.001`、identity coef=0；已过 iter0。
run dir：`…/2026-09-06_18-08-49_kbv31footonly_corridor_v5_train_sonicfoot_nogate_simplehier_5k_video_rsirebase`。
launch：`logs/launch/pecp_kbv31_rsirebase_sonicfoot_train_g6_20260906_180822.log`。

**已停（2026-09-07 ~15:40）。** 与 G4 DensePhys 一并停：课程提升过快（scratch terrain
`0→7`@~1.8k、`kb_quality≈1`），PPO 跟不上。末有效：`…/14-35-00_…_resume2248` @~2367；
盘上可用 `…_resume1749`/`model_2248.pt`。详见上文「停训 G4/G6」。

---

## 2026-09-03 — SimpleHier + Correction Decoder（z_intent → future Δfoot）

架构消融：在 `SimpleHierarchicalIntent` 上只加训练期 **Correction Decoder**，不重构 Height Map。

```
z_intent ─┬→ Control MLP → Δa
          └→ D_corr (train only) → d̂_t  (44-D Correction Descriptor)
L_corr = Huber(D_corr(z_intent), d_t); λ_corr = correction_recon_coef = 5e-2
```

**Descriptor 44-D**（`correction_descriptor` obs group，特权 aux，不进 Intent/Control）：
- `[0:6]` next-TD sole repair L/R
- `[6:7]` common elevation
- `[7:13]` L/R `[flight, u, phase_valid]`
- `[13:43]` curve `u∈{0,.25,.5,.75,1}` → PhaseA−raw sole (heading)
- `[43]` quality = `tcrs_valid * kb_confidence`（不监督）

时序：与 `control_intent` 同帧写入 flat obs，与 `a_t` 对齐；曲线沿当前 swing event 归一化采样，非 wall-clock `t+Δt`。

**Task**
`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SimpleHierCorrDec-Compact-ClosedLoop-Fixed1-LegsOnly`

Env：`…FootOnlyKBCorrDescCompactClosedLoopFixed1EnvCfg`  
Runner：`…SimpleHierCorrDecFixedMotionRunnerCfg`

TB：`Intent/recon_loss`, `Intent/z_norm`, `Intent/z_temporal_delta`, `Intent/decoder_grad_norm`, `Intent/ppo_grad_norm`  
目标：decoder grad ≈ PPO actor grad 的 10–30%；过大则降 `correction_recon_coef`。

推理：`adaptor.drop_correction_decoder()`；eval 可不依赖 CorrDesc。

```bash
tmux new-session -d -s "kb_simplehier_corrdec" -c "$PWD" bash -lc '
export CUDA_VISIBLE_DEVICES=X
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
python scripts/rsl_rl/train.py \
 --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-Lift-LegChain-KLSafe-KeyBodyGuidance-V31-FootOnlyKB-SimpleHierCorrDec-Compact-ClosedLoop-Fixed1-LegsOnly \
 --num_envs=4096 \
 --headless \
 --run_name=kbv31footonly_corridor_v5_fixed1_simplehier_corrdec_5k \
 --logger=tensorboard
'
```

---

## 2026-09-11：R3A-KBUnified-Sidecar-PosTrack（raw-sidecar / full 29-D）

### 目标与边界

这条分支不使用 Phase-A/TCRS：raw motion reference 保留 SONIC 风格先验，地形适应由
height map、raw-sidecar contact mask 与真实接触反馈共同决定。它把之前 Balanced 中混杂的
奖励拆为三个可加 return：**task** 只负责合法 sidecar stance support；**style** 负责正向
SONIC tracking（其中下肢位置/姿态使用 terrain-tolerant deadzone）；**physics** 负责整套
非法接触、滑移、绊脚、限位与终止。目的不是让 residual 追逐 Phase-A target，而是在不平地
允许下肢偏离 raw reference，同时仍保持 pelvis/upper-body 的 motion expression。

Task：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack`；
run：`2026-09-11_11-16-04_pecp_delta_a_intent_r3a_kb_unified_sidecar_postrack_v6_5k_video`；
tmux / GPU：`pecp_r3a_kb_unified_sidecar_postrack_g5` / **5**。v6 train（6,734 motion
catalog，active 2,048），4096 env，scratch 5k；视频每 1,000 PPO iter。TB 已导出为
`tb_export/tb_scalars_stride10_trainstep.csv`。

### 实际在训快照（`params/env.yaml` / `params/agent.yaml`）

| 层 | 合同 |
|---|---|
| Action | frozen SONIC + **全 29-D** `delta_a`（不是此前 `legs_waist_rp`）；scalar Gaussian，init std=0.05、min=0.001、max=0.5 |
| Task return | `foot_stance_support=+2.0`：仅 raw-sidecar expected contact ∩ actual contact 的 footprint support；flight 不给分 |
| Style return | pelvis/anchor 与 true-upper 正高斯 tracking；下肢 pos deadzone `0.02→0.10 m`、ori deadzone `0.10→0.30 rad`，再加下肢 vel/ang-vel 保形 |
| Physics return | snapshot 中 `illegal_out/duration/extra=-3/-6/-12`（无 EMA）、`foot_slip=-2`、`foot_stumble=-15`、`undesired=-3`、limit=`-10`、terminate=`-30` |
| Curriculum | `terrain_levels_motion_horizon`：normal timeout/motion completion 直接 `+1 level`，hard termination 直接 `-1 level`；不再用 path、support、streak 或 illegal predicate 阻挡升级 |
| PPO | TripleGAE，5 epochs × 4 minibatches，actor/critic LR=`1e-4/1e-3`，adaptive `[1e-5,2e-4]`，`desired_kl=0.01`，entropy=`2e-3`，`residual_magnitude_coef=0` |

### 运行中 TB（0–2,490 iter，2026-09-11 15:30 导出）

- curriculum 从 `0.01` 到约 **7.05**；`motion_time_out` 的近 500 iter 均值从早段约
  `0.56` 升到 **0.85**，`bad_orientation` 从约 `0.41` 降到 **0.15**。这表明高等级
  terrain 下仍存在可学习的完成行为，而非旧 full-motion 早期长期锁在低等级的状态。
- `Loss/kl` 各 500-iter 窗保持约 `0.014–0.015`，末窗 `KL p90` 平均约 `0.03`；mean noise
  std 从 `0.05` 单调升至约 **0.31**，没有 σ 向 floor 收缩的旧链条。
- 末窗 `LR` 均值约 `2.2e-5`，但约 **44%** logging 点触到 `1e-5` floor；它会回升，尚非
  “LR 持续贴地不动”，但也不能据此宣称优化问题已根治。5k 完成后应结合 per-group explained
  variance、event-contact 指标和同一正式 eval 口径复核。
- 最新 pane（约 iter 2,466）仍显示 `KL≈0.0155`、clip fraction≈`0.147`、
  `std_at_floor_count=0`、terrain≈`7.07`；support、slip、stumble 和 repeated-rising-edge
  仍是下一阶段的主要质量项，不能仅凭 motion timeout 判定动作已达标。

### 代码 head 与在训快照的严格区别

本条 run 于 11:16 起训，随后源码继续按其 TB 做了**待下一次 scratch 验证**的安全项加强：
`action_rate -0.10→-0.05`，新增 `unsupported_touchdown=-15`（36-ray 足底，
`min_support=0.90`：允许 33/36 射线支撑，拒绝 \(\leq32/36\)），并将
`illegal_out/duration/extra` 设为 `-6/-12/-30`。这些改动在当前 Python 进程启动后不会
热加载；因此它们属于 source head，而**不应**被归因到本 run 的当前曲线。

随后 source-head 的 PosTrack PPO `entropy_coef` 也由 `2e-3` 下调为 **`1.5e-3`**；同样仅对下次
scratch / restart 生效，当前 run 的 dump 仍为 `2e-3`。

### 2026-09-11 16:04：GPU6 30k scratch（source-head 安全合同）

| 项 | 已落盘配置 |
|---|---|
| tmux / GPU | `pecp_r3a_postrack30k_g6` / **6** |
| run | `2026-09-11_16-04-40_r3a_postrack_v6_30k_ent15e4` |
| motion | v6/train（6,734 catalog，active 2,048），4096 env；motion adaptive sampling off |
| episode / RSI | 20 s、frame-0、`rebase_rsi_xy_to_env_origin=true`、`tcrs_max_horizon=1000` |
| PPO | 30,000 iter scratch；`entropy_coef=0.0015`；其余沿 PosTrack TripleGAE 配置 |
| 安全项 | `unsupported_touchdown=-15`、`min_support=.90`；`illegal_out=-6`、`duration=-12`、`extra=-30` |
| video | 500 frame / 每 1,000 PPO iter |

已过首轮：KL=0.0082、clip fraction=0.112、std-at-floor=0、terrain=0.0116、iteration time=16.40 s，
无 reward/配置异常。`params/agent.yaml` 与 `params/env.yaml` 已逐项核对上述 entropy、接触权重、
v6、full-clip 与 RSI 合同。

### Student 对齐：PosTrack DAgger（仅配置与链路审查，未起训）

新增 task：`Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PosTrack-DAgger-Tok5`。旧
`…Student-V0-DAgger-Tok5` 保持历史 R3A-ContactTiming 环境，避免破坏旧 Student 实验的可复现性。

| 项 | PosTrack Student 合同 |
|---|---|
| 环境 reward | 直接 subclass `PerceptiveSonicR3AKBUnifiedSidecarPosTrackRewardsCfg`；不复制 term 列表，故与 source-head 的 legal stance、正 SONIC tracking、sidecar contact/unsupported/slip/stumble/termination 项保持同步 |
| terrain curriculum | 直接 subclass `…PosTrackCurriculumCfg`，即 `terrain_levels_motion_horizon`：normal timeout / motion completion `+1`，hard termination `-1`；保留 gate log 仅作诊断 |
| motion/reset | 20 s、frame-0 full clip、RSI XY rebase、`tcrs_max_horizon=1000` 沿共享 command cfg；Student motion reload 同 Teacher 为 250 iter，v6 使用 `motion_family_sampling=None` |
| Teacher label | 固定 `2026-09-11_11-16-04_…postrack…/model_2500.pt`；冻结而非 `latest`，防止 DAgger 过程中标签漂移 |
| action/observation | PosTrack Teacher 是 full 29-D `delta_a`；Student 同样输出 29-D。Teacher 仍读取 `teacher_perception` height map，Student 读取 Tok5 depth；二者共享 proprio / raw motion ref / frozen SONIC，并在 runner 内各自用自己的 `a_SONIC + Δa` 转 joint target |
| DAgger | **纯 Student rollout**：每个 pre-step 计算同状态 Teacher μ 标签，但全部 env 执行 Student。所有 env 做 Student→Teacher μ Huber BC（另含 16×64 terrain-token aux）；Teacher 只作为冻结 label oracle。reward 仅用于 episode/contact 诊断，不进入 BC 的可微损失 |

Student 的 depth encoder 保留为 deployable `Tok5 depth → 16×64`，但 control head 已和 Teacher 对齐：
`proprio-only Q`、`[h_ref; ctx; a_SONIC; proprio]` trunk、`1024 → 1024 → 512 → 512 → 29` zero-init
residual head。这样 height token → depth token 是唯一有意保留的主要感知差异；full 29-D residual / raw
motion / proprio / frozen SONIC 合同完全相同。

已验证：Gym 注册、Tok5 depth=5、train/eval/record 三个配置的 PosTrack reward/curriculum 继承关系、
`motion_family_sampling=None`、pin checkpoint 的存在性；`tests/test_perceptive_sonic_teacher_checkpoint_resolve.py`
通过 **4/4**，其中 PosTrack artifact 测试确认 `Intent + delta_a + all + 29 joint actions + 4×4 tokens`，并确认
Teacher control head 的 `proprio_only / h_ctx_a_proprio / [1024,512,512]` 合同与 Student 配置一致。

### 2026-09-11 18:22：GPU7 PosTrack scratch（flat 25% + residual rate gate）

| 项 | 配置 |
|---|---|
| tmux / GPU | `pecp_r3a_postrack_flat_resrate_g7` / **7** |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack` |
| run_name | `r3a_postrack_v6_flat25_resrate05_30k` |
| motion | v6/train；2048 load；adaptive sampling off；family sampling None |
| episode / RSI | 20 s、frame-0、`rebase_rsi_xy_to_env_origin=true`、`tcrs_max_horizon=1000` |
| terrain | PECP + **flat 25%**（`MeshPlaneTerrainCfg`）；hard 预算 75%；`use_cache=false` |
| residual | `residual_magnitude_flat=-10`（仅 flat 列）；`residual_rate_low_ref_vel_xy=-0.5`（硬门控 ref `‖v_xy‖<0.18`） |
| PPO | 30,000 iter scratch；`entropy_coef=0.0015` |
| video | 500 frame / 每 1,000 PPO iter |

```bash
tmux new-session -d -s pecp_r3a_postrack_flat_resrate_g7 -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v6/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=r3a_postrack_v6_flat25_resrate05_30k \
  --logger=tensorboard \
  --video --video_interval_iters=1000 --video_length=500 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

### 2026-09-14：`resume2500_30k@model_32499` · v6_test_unseen 正式分桶诊断

| 项 | 内容 |
|----|------|
| ckpt | `…/2026-09-11_16-21-22_r3a_postrack_v6_resume2500_30k/model_32499.pt` |
| 父链 | `11-16-04_…postrack_v6_5k_video@model_2500` → resume +30k（**旧** PosTrack 合同） |
| 合同快照（dump） | **`unsupported_touchdown: null`**；**无** clearance / swept 奖励项；`illegal_out` 等接触罚 −3/−6/−12；`action_rate_l2=-0.1`；`feet_acc=-2.5e-6`；`entropy_coef=0.002`；`residual_magnitude_coef=0.0`；full 29-D Δa；v6 train |
| schedule | **`v6_test_unseen_seed42`**（≠ skill 默认 `v4_test_unseen`；motion=v6 **test**；9 地形 × L{2,5,8,11}；n=**23040**；`terrain_pack=unseen`） |
| 产物 | `…/evals/batched_schedule_20260914_094852/merged/{summary.json,episodes.csv}` |
| 并行（勿混比） | ACCAD `accad_sonic_flat_ok_seed42`、家族录像 L4/6/8 另开；本条只写地形分桶 |

#### 总判

**当前 Teacher 在 v6 unseen 口径上已是强基线**：overall **success=0.938**，hard_fail 仅 **0.007**（全部 `bad_orientation`），**stall_episode_rate=0**，timeout=0，mean_progress_ratio=0.861。去掉后续已明确不作为项目目标的 `gaps` 桶后，八类保留地形的 success 为 **0.951**。
`gaps` 的 soft-fail（progress≤0.75）、净空违规与扫腿是有价值的历史挑战诊断，但**不再定义为当前 Teacher 的主失败链或下一阶段 KPI**：训练地形已移除 gaps，后续优化与验收聚焦楼梯、随机楼梯、粗糙地、随机格栅及其 motion 泛化。

**禁止**把 0.938 与历史 `loco_seed42_v2` / `v4_test_*`（如 `12-01-55@12948`≈0.536）或 ACCAD 绝对值混称同一 benchmark。

#### 分桶（失败桶排序）

| 桶 | success | hard_fail | mean_progress | clearance_viol | 备注 |
|----|--------:|----------:|--------------:|---------------:|------|
| gaps（历史挑战，非项目 KPI） | 0.840 | 0.024 | 0.806 | 0.652 | 跨隙净空 / 偏航压力测试；不用于后续训练目标或主比较 |
| pyramid_stairs | 0.917 | 0.004 | 0.872 | 0.328 | L11=0.877 |
| inverse_pyramid_stairs（出谷） | 0.917 | 0.002 | 0.818 | 0.299 | L11=0.894；进度偏低但成功率仍高 |
| random_inverse_pyramid_stairs（OOD） | 0.940 | 0.002 | 0.826 | 0.317 | **优于**同几何 seen inverse |
| random_grid / rough | 0.945 / 0.949 | ≤0.018 | ~0.86 | ~0.28–0.37 | |
| random_pyramid_stairs（OOD） | 0.963 | 0.001 | 0.885 | 0.366 | OOD 楼梯不是瓶颈 |
| discrete_obstacles / rough_pyramid_slope | 0.987 / 0.987 | ≤0.002 | ≥0.90 | ~0.38–0.41 | 近饱和 |

| split / level | success |
|---------------|--------:|
| seen_geometry（7 训练几何） | 0.935 |
| **unseen_terrain（random-rise OOD）** | **0.952** |
| L2 → L5 → L8 → L11 | 0.964 → 0.940 → 0.931 → 0.918 |

在保留的项目地形中，较弱的桶是均匀 stairs（约 0.917）及其高等级格；随机楼梯 OOD 仍强。`gaps` 的 L8=0.778 / L11=0.803 只保留为历史挑战记录，不作为当前排序或验收目标。

动作族：主流 `jog` 0.967（n=12708）/ `walk` 0.917（n=7344）；稀有 `dandle` 0.55（n=99）、`step`/`skipping` n≤9——不主导 overall。

#### 失败模式（episodes.csv）

- 全库失败 1421：**soft 1258（88.5%）**、hard 163（全 `bad_orientation`）。
- soft 全部因 `progress_ratio ≤ 0.75`（口径定义）；soft 进度均值 **0.702**。
- 历史挑战统计中，`gaps` 贡献 soft fail 347；其典型现象是 clearance_violation **0.74 vs 0.36**、severe_underclearance **0.40 vs 0.17**，但 stance_support≈0.97，说明它测到的是跨隙净空 / 偏航压力而非基础站立能力。此统计**不再驱动项目路线**。

#### 映射回训练信号（Reward / Loss / Curriculum / KL·LR）

| 块 | 本 run 信号 | 解读 |
|----|-------------|------|
| Curriculum | TB `terrain_levels` 自 resume 起长期 **≈7.2–7.4 平台**（末 100 mean≈7.33） | 课表已喂到高难行；对保留楼梯 / 粗糙地 / 格栅桶已形成高成功率。历史 gaps 压力不再用于判断课程是否不足。 |
| KL / LR | 末 100：KL̄≈**0.015**（健康）；`learning_rate` **floor_frac≈0.81**（贴 `1e-5`） | 未崩，但后期自适应几乎贴地；同合同盲续收益有限 |
| Residual | `Loss/residual_magnitude` 缓升至 ~0.11–0.12；**coef=0**（无 magnitude 损失压幅） | Δa 有足够修正空间；后续重点是平面 / 低速状态不产生无谓 residual，同时保留楼梯与粗糙地的修正能力。 |
| Reward 结构 | dump：**无** clearance/swept 项；**无** `unsupported_touchdown`；`action_rate=-0.1` 偏贵 | 这是父 run 的历史合同。source-head 已补 `unsupported_touchdown`、放松 action-rate，并以 flat identity / residual-rate 约束低需求状态；无需为 gap 专门重构 reward。 |

#### 后续范围修订（2026-09-14）

项目已决定从**训练地形**中移除 `gaps`，也不再把跨隙视为本阶段项目目标。因此上面的 gap 统计只保留为 checkpoint 的压力测试档案；不据此新增 clearance 专项 reward、课程或网络改动。

后续主线是 flat / 低速状态的 SONIC identity 与残差选择性：`flat10_nogaps_resrate6_flatid03` scratch 和 `resume32499_flat25_flatid03_coldopt` 分别检验平面预算、PPO flat-identity aux、较温和 residual-rate 与冷优化器是否能降低无谓 residual，同时不损害楼梯、随机楼梯、粗糙地和随机格栅的成功率。验收应固定无-gap 的项目地形集；历史 gap 数字不得再充当该主线的失败 KPI。

## 2026-09-15：LR 贴地对照 + softcontact + 腰/上肢 residual aux scratch

### LR 贴地三跑对照（resume2500 / ent15e4 / flat10）

| run | 接触包 | unsupported | residual_rate | entropy | flat_identity | 后期 LR/KL 现象 |
|-----|--------|-------------|---------------|---------|---------------|-----------------|
| `16-21-22` resume2500（成功父） | **−3/−6/−12** | **关** | 无/−弱 | **0.002** | 0.01 | KL̄≈0.015；LR 可贴地但可回弹；v6_unseen **0.938** |
| `16-04-40` ent15e4 | −6/−12/−30 | −15 | — | **0.0015** | — | 后期 KL≈0.035+ → LR **~100%** 地板自 ~18k |
| `10-46-08` flat10 nogaps | 同 ent 重接触 | −15 | **−6** | 0.0015 | **0.03** | ~14.7k：LR floor%~**93%**；entropy 钉 **≈−30**；KL 尚未爆到 ent 级别 |

**机制读法（非「optimizer 热启动坏了」）：**

1. **共同压力**：重接触包（尤其 −6/−12/−30）+ 偏低 entropy → 策略分布收紧，adaptive KL 调度更容易把 actor LR 压到 `1e-5`。
2. **flat10 特有**：`residual_rate_low_ref_vel_xy=−6` 在低速/平面上强压 \(\|\dot{\Delta a}\|^2\)，与 `flat_identity=0.03` 叠加后探索被挤扁（entropy≈−30），LR 高频贴地先于 KL 爆表出现。
3. **coldopt resume@14749 初 iter**：冷 Adam + 强制 LR=`1e-4` 后，首轮 mean KL≈**1.49**（父已近塌的 σ/μ），adaptive 数步内再度砸地板——说明贴地是 **策略分布健康度**问题，不是「没载 optimizer」。**不要**为「修地板」去热载父 optimizer/LR-floor（会把父地板一并继承）。

**因此 source-head softcontact 合同**（已进 `11-42-34` coldopt 与本 scratch）：contact 回到 resume2500 的 **−3/−6/−12**；`unsupported` **−5**；`residual_rate` **−3**；地形仍 flat**10%** / **nogaps**；`flat_identity=0.03`；entropy **1.5e−3**。

### 2026-09-15 ~12:05：GPU0 scratch（softcontact + waist∪arm magnitude aux）

视频验证腰/上肢 Δa 仍偏大 → 网络侧新增始终生效的
`upper_waist_residual_magnitude`（articulation / `delta_a_active_joint_names` 上 17 维腰+臂，`mean(Δa²)`，coef **0.01**）。
**环境与 `11-42-34` softcontact coldopt 对齐**；差异仅此 aux（scratch，不 resume）。

| 项 | 配置 |
|---|---|
| tmux / GPU | `pecp_r3a_postrack_flat10_softcontact_uwmag01_scratch_g0` / **0** |
| run | `2026-09-15_12-05-34_r3a_postrack_v6_flat10_nogaps_resrate3_uns5_contactsoft_uwmag01_scratch_30k` |
| launch | `logs/launch/pecp_r3a_postrack_flat10_softcontact_uwmag01_scratch_g0_20260915_120509.log` |
| motion | v6/train；2048 load；adaptive sampling off |
| terrain | flat **0.10**；无 gaps；stairs≈0.193×2；slope/discrete/rough/grid≈0.129×4 |
| rewards | illegal/duration/extra **−3/−6/−12**；unsupported **−5**；residual_rate **−3** |
| PPO aux | `flat_identity=0.03`；**`upper_waist_residual_magnitude=0.01`**；`residual_magnitude=0`；entropy **1.5e−3** |
| budget | scratch **30k**；4096 env；video 500f / 1k iter |

dump 已核：`resume=false`、上述权重、`upper_waist_residual_magnitude_coef: 0.01`；已过 **Learning iteration 0→1**；GPU0 ≈30 GiB。并行 GPU3 coldopt resume 未停。

```bash
tmux new-session -d -s pecp_r3a_postrack_flat10_softcontact_uwmag01_scratch_g0 -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v6/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=r3a_postrack_v6_flat10_nogaps_resrate3_uns5_contactsoft_uwmag01_scratch_30k \
  --logger=tensorboard \
  --video --video_interval_iters=1000 --video_length=500 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

观察：`Loss/upper_waist_residual_magnitude`、`Loss/flat_identity`、`Loss/entropy`、`Loss/learning_rate` floor%、腰/肩 std；勿与仍在训的 coldopt resume 混读同一 iter 轴。

### 2026-09-15 ~18:10：GPU1 resume@3249（`unsupported` −7 对照；G0 不停）

**动机**：怀疑 `unsupported_touchdown` 被 rough 噪声淹没，导致「有可靠支撑面」地形上学不到更好落脚。对照 G0 uwmag01 scratch。

**重要澄清（dump 核对）**：父 run `12-05-34` 的 `params/env.yaml` **已经**  
`disable_terrain_type_names: [rough, rough_pyramid_slope]`，权重 **−5**。  
因此本对照的**唯一真实差异**是权重 **−5 → −7**（disable 列表不变）。若 TB 上 unsupported 仍大，更可能来自 stairs/discrete/grid 上的真洞缘，而非 rough 列未关。

| 项 | 配置 |
|---|---|
| tmux / GPU | `pecp_r3a_postrack_uwmag01_uns7_norough_resume3249_g1` / **1** |
| run | `2026-09-15_18-10-18_r3a_postrack_v6_flat10_nogaps_resrate3_uns7_norough_uwmag01_resume3249_30k` |
| 父 | `12-05-34_*uwmag01_scratch*` / `model_3249.pt`（G0 **不停**） |
| 差异 | `unsupported_touchdown` weight **−7**；disable 仍 `rough`∪`rough_pyramid_slope`；其余同父（含 `uwmag=0.01`） |
| 预算 | `max_iterations=30000` additive → **3249→33249** |

已过 Learning iteration **3249→3250**；dump 核 `weight: -7.0`、disable 双项、`upper_waist_residual_magnitude_coef: 0.01`；GPU1 ≈33 GiB。对照读 `Episode_Reward[_MaxNorm]/unsupported_touchdown` 与楼梯/离散/格栅桶成功率。

**已停**（~3250+）：用户判「仅 −5→−7」意义不大；GPU1 让位 **v5 + family 方案 A** scratch。

### 2026-09-15 ~18:30：GPU1 scratch（v5 + family 方案 A；其余对齐 `12-05-34`）

**动机**：v6 是 forward 子集（~6.7k），丢掉侧移/后退/障碍相关后仍偏「纯前进」；改用 **v5**（flight conf≥0.5，~35.6k）并用 family 方案 A **重归一化 6 族**、显式禁 `sideways_lateral` / `backward_retreat` / `grail_terrain` / `obstacle_stair_step`（omit = ban）。

| 项 | 配置 |
|---|---|
| tmux / GPU | `pecp_r3a_postrack_v5_familyA_uwmag01_scratch_g1` / **1** |
| run | `2026-09-15_18-30-06_r3a_postrack_v5_familyA_flat10_nogaps_resrate3_uns5_contactsoft_uwmag01_scratch_30k` |
| launch | `logs/launch/pecp_r3a_postrack_v5_familyA_uwmag01_scratch_g1_20260915_182939.log` |
| motion | **v5**/train；catalog=**35681**；family A：`0.4613 / 0.1939 / 0.1196 / 0.0751×3` |
| 对齐 `12-05-34` | flat10/nogaps；illegal/duration/extra **−3/−6/−12**；unsupported **−5**；residual_rate **−3**；`uwmag=0.01`；`flat_identity=0.03`；entropy **1.5e−3**；scratch **30k** |
| 故意差异 | motion lib **v5** + `motion_family_sampling` 启用（方案 A）；G0 v6 uwmag scratch **不停** |

dump 已核：`resume=false`、family proportions、`unsupported=-5`、`uwmag=0.01`；已过 **Learning iteration 0→4+**；GPU1 ≈34 GiB。观察 family 桶成功率 vs G0 v6；勿混同一 iter 轴。

```bash
tmux new-session -d -s pecp_r3a_postrack_v5_familyA_uwmag01_scratch_g1 -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v5/train
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=r3a_postrack_v5_familyA_flat10_nogaps_resrate3_uns5_contactsoft_uwmag01_scratch_30k \
  --logger=tensorboard \
  --video --video_interval_iters=1000 --video_length=500 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

### 2026-09-17：实机部署反馈 + 诊断 schedule（`16-21-22@32499` / Student `11-26-42@7999`）

Teacher `model_32499` 蒸馏的 Student `…/2026-09-14_11-26-42_…/model_7999.pt` 实机观察到：

1. **平地走路仍偏爱高抬腿**（疑 flat 上 residual 过大 / 非选择性）；
2. **低速参考动作碰到地形后不往前走**（progress/stall）。

补两套**部署诊断** schedule（skill §8.6；生成器 `write_deploy_diag_eval_schedules.py`），**不替代**正式 `v6_test_unseen_seed42_nogaps`：

| schedule | KPI |
|----------|-----|
| `v6_slow_walk_0p2_0p4_unseen_nogaps_seed42` | 低速 0.2–0.4 m/s × 复杂 nogaps unseen；success / progress / stall |
| `v6_flat_residual_seed42` | PECP `flat` 列；**`mean_delta_a_norm`**（不必再跑冻结 SONIC 对照） |

对照 ckpt（同两套 schedule）：`12-05-34@model_29999` vs `16-21-22@model_32499`。  
启动：GPU6/7 链式 `flat → slow`（session `pecp_diag_m29999_g6` / `pecp_diag_m32499_g7`）。  
正式 nogaps 分桶：`12-05-34` 用 **`schedule_batches_1024`** 重跑（2304 在本机 PosTrack+softcontact 触发 CUDA index OOB；session `pecp_eval_v6_unseen_nogaps_uwmag01_m29999_g4`）。

### Eval residual / SONIC-offset 诊断修复（2026-09-17）

根因：PosTrack `agent.yaml` 不把 `control_intent` 放进 actor obs groups，旧 `ControlIntentAuditAccumulator` 把 `mean_delta_a_norm` 绑在 intent 上 → flat / slow / 正式 batched **一律记成 0**。

修复：`eval/residual_sonic_diag.py` 独立从 `last_forward["delta_a"]` 记 residual；顺带记 Teacher−SONIC 关节 L2 / hip·knee·ankle；flat schedule runner 默认 `SONIC_OFFSET_DIAG=1` 开 sole FK（`mean_abs_sole_z/xy_offset_from_sonic`）。**已有旧 summary 不可信，需用新代码重跑**。

## 2026-09-20：PosTrack v7 MixedAspect 长条（相对 `18-56-50`）

> **可比性注释（2026-09-21 补充）**：本 run 在长条 tile 上尚未实施后续冻结的两项动作—地形兼容合同：
> 1) 仅从 `long_strip_lateral_le_0p6m` 横移受限子集向 1.2 m strip 分配动作；
> 2) 将 reset robot 与完整 raw/reference trajectory 共同 canonicalize 到 strip 的 world `+x` 纵轴。
> 此外它还采用 `ctx_a_proprio` + `a_sonic_history_length=10`，并非 09-15 oldnet。因此它保留为早期 MixedAspect / 网络探索记录，**不得**用于当前 R0/R1 × D0/D1 的主消融比较或长条能力结论。

**Run**：`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-09-20_18-08-05_postrack_v7_nohardpair_noh_ahist10_mixedpecp_scratch_g2`  
**对照**：`…/2026-09-18_18-56-50_postrack_v7_hardpair_nobadori_noh_ahist10_scratch_g1`  
**tmux / GPU**：`pecp_postrack_v7_nohp_noh_ahist10_g2` / **2**；scratch **50k**；task `…-Sidecar-PosTrack`  
**launch**：`logs/launch/pecp_postrack_v7_nohp_noh_ahist10_g2_20260920_180747.log`

动机：在保留 `18-56-50` 网络布局（`trunk_input=ctx_a_proprio`、`a_sonic_history_length=10`、TripleGAE、aux）的前提下，换上 **MixedAspect 含长条 PECP**、关掉 hard-pair，并合入近期 reward / 采样改动；用 motion-horizon 课表替代 hard-pair streak。

### 相对 `18-56-50` 的全部改动（dump 核对）

| 维度 | `18-56-50`（对照） | 本跑 `18-08-05` |
|------|-------------------|-----------------|
| **地形 generator** | `TerrainGenerator`，全列 **10×10** 方块 PECP（flat10% + stairs/slope/rough/…） | **`MixedAspectTerrainGenerator`**：方块 bank `normal_size=(10,10)` × **23 列** + 长条 bank `strip_size=(18,1.2)` × **10 列**（`long_stair_course` 0.7 / `long_slope_course` 0.3）；`strip_bank_gap=10`；`num_rows×num_cols` 仍 **12×33** |
| **列语义** | 0–32 全为方块子地形 | 0–22 方块；**23–29** `long_stair_course`；**30–32** `long_slope_course`（行=`terrain_levels` 难度 L0–L11） |
| **课程** | `terrain_levels_hard_pair_base_streak`（streak + hard-pair 难度分） | **`terrain_levels_motion_horizon`**（超时完成 +1 / 硬终止 −1；无 hard-pair 参数） |
| **hard-pair** | `enabled=True`（`hard_prob=0.7`，buffer/EMA/权重齐全） | **`enabled=False`** |
| **slow_walk** | 无 | **`slow_walk_boost`**：25%，`speed∈[0.25,0.40]`，family=`normal_walk_jog_run`（读 quality_filter / speed manifest） |
| **`foot_ref_stance_gate`** | 有（weight `1e-6`） | **删除** |
| **下肢 tracking** | 固定 `std` / `dead_lo`；lin/ang 用 keybody 相对高斯 | **local-Δh 软门**（`local_flat_dh=0.05` / `local_hard_dh=0.2`，高程窗 **0.6×0.5 m** crop）；`dead_lo→0`；`std_lo/std_hi`；lin/ang 换 `…_lower_local` |
| **anchor XY 速度** | `std_v=1.0` 固定 | **`std_v_lo=0.2`→`std_v_hi=0.5`**，由 ref XY 速度 `[0.25,0.45]` 插值门控 |
| **flat_identity（PPO aux）** | `coef=0.03`（无 local-Δh 字段） | 同 `coef=0.03`，并写入 **`flat_local_flat_dh=0.05` / `flat_local_hard_dh=0.2`**（与下肢门同契约） |
| **GPU / run_name** | GPU1；`…hardpair_nobadori…` | GPU2；`…nohardpair…mixedpecp…` |

### 相对对照**未改**（对齐项）

| 项 | 值 |
|----|-----|
| Motion | **v7/train**；family `0.84 / 0.04 / 0.12`；`max_load=2048`；adaptive_sampling off |
| 网络 | Intent；`proprio_only` Q；**`ctx_a_proprio` + `ahist=10`**；adaptor `[1024,512,512]`；Δa 29-D；TripleGAE；`entropy=1.5e-3`；`desired_kl=0.01` |
| aux | `flat_identity=0.03`；`upper_waist_residual_magnitude=0.01` |
| 终止 | **`bad_orientation(limit=0.8)` 保留**（对照名里的 `nobadori` = hard-pair 分 **`w_bad_ori=0`**，不是删 term；两边 dump 均有 term） |
| 接触包 | unsupported **−5**；disable `rough`∪`rough_pyramid_slope`；sidecar illegal 包同族 |
| 冻结合同 | `episode_length_s=20`；`start_from_first_frame=True`；`rebase_rsi_xy_to_env_origin=True`；`tcrs_max_horizon=1000` |
| Actor 高程图 | torso RayCaster 仍 **1.5×1.5 m @0.1**（门控只 crop，不缩传感器） |

### 2026-09-21：旧网络下的 reward × 分布 2×2 消融矩阵

为把 reward/loss 语义与部署分布变化分开，以下四格统一采用 09-15 的旧 Actor
布局：`trunk_input=h_ctx_a_proprio`（保留 `sonic_h`）和
`a_sonic_history_length=1`（三路正式格均 **Hydra 钉死**，不依赖 source 默认
`ctx_a_proprio`/`ahist=10`）。均为 scratch、4096 env、`max_num_load_motions=2048`、
adaptive sampling off、无 hard-pair、`max_iterations=30000`。

> **路径勘误（2026-09-21 傍晚）**：上午 `11-44-06` / `14-57-04` / `levelgate` 目录
> **已从盘上删除**，不纳入正式比较。正式格为下午 `*_yawfix_*` 三路（含 strip
> 横移子集 + `+x` heading canonicalization）。`12-03-02` 仍为作废探针。

| | **R0：09-15 旧 reward/loss** | **R1b：当前新 reward/loss** |
|---|---|---|
| **D0：v6 + 全方格 PECP** | `2026-09-15_12-05-34_r3a_postrack_v6_flat10_nogaps_resrate3_uns5_contactsoft_uwmag01_scratch_30k`（历史完成） | `2026-09-21_16-49-58_postrack_squarev6_r1b_yawfix_oldnet_scratch_g1` · **已停**@~9999 · TB≈R0×D0 → R1 不伤同分布；GPU1 改挂 R2b×D2 |
| **D1：v7 + slow-walk 25% + 长条混合 PECP** | `2026-09-21_16-58-03_postrack_v7long_r0_yawfix_oldnet_scratch_g3_retry2` · task `…-LegacyV6Objective-MixedV7` · GPU3 | `2026-09-21_16-57-41_postrack_v7long_r1b_yawfix_oldnet_scratch_g2_retry1` · task `…-PosTrack` · GPU2 |

**R0 vs R1b（dump / source）**

- **R0**：`lower_*_level_deadzone`；anchor `std_v=1.0`；`foot_ref_stance_gate`；PPO `flat_identity_gate_mode=variance`
- **R1b**：前向窗 local-Δh **只松 deadzone**（`crop_x∈[-0.15,+0.45]`，`|y|≤0.25`），lower **std 仍用历史固定值**；anchor `std_v∈[0.40,0.70]`（按 ref XY 速度插值）；`flat_identity_gate_mode=local_dh_binary`；无 `foot_ref_stance_gate`

**D1 的冻结兼容合同**（`yawfix` 起已写入 `tracking_z` / env cfg）：

- 每次 reset 落在 `long_stair_course` / `long_slope_course` 时，动作仅取自
  v7 split 下 `long_strip_lateral_le_0p6m` manifest；该子集的全局横向位移相对起点不超过 0.6 m，避免动作在 1.2 m strip 上天然横向越界。
- 仅对 long-strip env，robot reset root 与同一动作的完整 reference（位置、朝向、线/角速度、future reference）围绕 cell origin 施加相同 yaw canonicalization（`_strip_heading_yaw_offset`），使前向 motion 沿 world `+x`；课程剖面从中央 spawn 平台向 `+x` 为 up-stairs/slope → landing → down → landing。方格 env 保持原始 yaw/动作池语义。

**解释边界**：D1 是组合部署分布（v7 的慢走补充、25% slow-walk boost、长条几何及兼容抽样），故 2×2 能检验 R0/R1b 对“整体 D1 分布”的主效应与交互，不能把差异单独归因给慢速动作或长条几何。正式横比应选相同迭代 checkpoint，并复用固定的方格与长条分桶 eval schedule。

**正式格启动模板**（三路仅 task / GPU / run_name / motion lib 不同；均 Hydra 钉 oldnet）：

```bash
# R1b×D0 — SquareV6 / GPU1 / v6 train
# R1b×D1 — PosTrack   / GPU2 / v7 train
# R0×D1  — LegacyV6Objective-MixedV7 / GPU3 / v7 train
MOTION_V6=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v6/train
MOTION_V7=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v7/train

python scripts/rsl_rl/train.py \
  --task=<上表 task> \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=<上表短名> \
  --logger=tensorboard \
  agent.policy.trunk_input=h_ctx_a_proprio \
  agent.policy.a_sonic_history_length=1 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
# 另设：export PERCEPTIVE_SONIC_MOTION_LIBS=$MOTION_V6 或 $MOTION_V7；CUDA_VISIBLE_DEVICES=1|2|3
```

### 启动命令

```bash
SESSION=pecp_postrack_v7_nohp_noh_ahist10_g2
MOTION=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v7/train

tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=2
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION}"'
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack \
  --num_envs=4096 --max_iterations=50000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=postrack_v7_nohardpair_noh_ahist10_mixedpecp_scratch_g2 \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

（起训时已把 source agent 默认改为 `ctx_a_proprio` + `ahist=10`，故本命令未再 Hydra 覆盖这两项。）

### 起训核对

- dump：`MixedAspectTerrainGenerator`；`hard_pair.enabled=false`；`slow_walk_boost`；`terrain_levels_motion_horizon`；`trunk_input=ctx_a_proprio`；`a_sonic_history_length=10`
- TB：`Curriculum/terrain_levels` 自 ~0 爬升（行索引正常）
- 勿与仍可能在盘上的 `18-56-50` 曲线混读同一 iter 轴（对照约停在 `model_19500`）

## 2026-09-21：Motion catalog v8（瞬时 heading yaw-align + loco slow + strip 0.5 m）

相对 v7：**重做 gate-1**，不再用初始 heading 净位移 / sharp-turn yaw-span 拒绝沿自身朝向走路的弧线/环线。

| 项 | v7 | v8 |
|----|----|-----|
| 来源 | v5 + 初始-yaw 门（preserve v6） | **v5 重筛** |
| Gate-1 | `net_forward` / `fwd_path_frac` / `sharp_turn`… | **瞬时 heading**：moving(speed≥0.1) 上 ∠(v,yaw)<45° 占比、heading-fwd share、heading-lat share；保留 family/name 禁令 |
| selected train/test | 7,184 / 3,041 | **14,653 / 6,190** |
| slow 定义 | 全帧 `mean_speed` | 去掉 speed<0.1 帧后再平均 → **`mean_speed_loco`** |
| slow 窗 / family | `[0.25,0.40]` / `normal_walk` only | **`[0.20,0.60]` / `*`** |
| slow train pool | 217 | **1,742**（含 `walk_arc_cw_loop_R_very_slow_001__A443`） |
| 长条子集 | `long_strip_lateral_le_0p6m`（≤0.6 m） | **`long_strip_lateral_le_0p5m`（≤0.5 m）**：train 8,296 / test 3,466 |

路径：`/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8`  
审计：`docs/v8_train_slow_walk_boost_pool.{json,txt}`；构建：`scripts/perceptive_sonic/build_filtered_motion_library_v8.py`  
PosTrack / Student `slow_walk_boost` 默认跟 v8；`long_strip_motion_sampling.subset_dir=auto` 会按盘上目录自动选 `…_0p5m`（v8）或 `…_0p6m`（v7），旧 dump 若写死 `…_0p6m` 仍可复现 v7。

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
```

## 2026-09-21 晚：D2 = v8 + catalog_uniform（R0 / R1b 双线重启）

在 D1（v7 + family 配额 + MixedAspect）之外新增 **D2** 分布轴：换 **v8/train**，并把非 slow 的 75% 改为 **catalog 逐动作均匀**，不再 family 配额、也不做 failure 重加权。R0/R1b 目标函数与 oldnet 钉法不变；长条 reset 仍强制 `long_strip_lateral_le_0p5m`，heading `+x` canonicalization 不变。

### 采样合同（冻结）

| 份额 | 来源 | 规则 |
|------|------|------|
| **25%** | v8 slow pool（1,742） | `slow_walk_boost`；`speed∈[0.20,0.60]`；`families=*`；池内均匀 |
| **75%** | 完整 v8 catalog | `base_sampling=catalog_uniform`；逐动作均匀；**无** family quota / failure 重加权 |
| 长条 tile | `long_strip_lateral_le_0p5m` | reset 时强制覆盖；与 base 抽样正交 |

自然保留 v8 的 normal / turning / asymmetric / speed / unclassified 比例。启动日志确认 reload 配额：`slow_walk_boost=512`、`catalog_uniform=1536`（即 25%/75% @ `max_load=2048`）。

代码：`motion_family_sampling.py` 的 `catalog_uniform` 路径；修复了 uniform 模式下 turning/unclassified 被旧 quota 映射误判的阻塞；相关 sampler / long-strip 回归 **20** 项通过。

### 新训练（scratch，均已过 iter 0）

| | **R0** | **R1b** |
|---|---|---|
| GPU / tmux | **5** / `pecp_postrack_d2v8_r0_uniform_g5` | **6** / `pecp_postrack_d2v8_r1b_uniform_g6` |
| Run | `…/2026-09-21_20-18-39_postrack_d2v8_r0_cataloguniform_oldnet_scratch_g5` | `…/2026-09-21_20-18-37_postrack_d2v8_r1b_cataloguniform_oldnet_scratch_g6` |
| task | `…-LegacyV6Objective-MixedV7` | `…-Sidecar-PosTrack` |
| dump | `flat_identity_gate_mode=variance`；`trunk=h_ctx_a_proprio`；`ahist=1` | `flat_identity_gate_mode=local_dh_binary`；同 oldnet |

### 启动模板

```bash
MOTION_V8=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
# R0 → LegacyV6Objective-MixedV7 / GPU5 / run_name=…r0…
# R1b → PosTrack / GPU6 / run_name=…r1b…

tmux new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=<5|6>
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION_V8}"'
export HYDRA_FULL_ERROR=1
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
python -u scripts/rsl_rl/train.py \
  --task=<上表 task> \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=<postrack_d2v8_r0|r1b>_cataloguniform_oldnet_scratch_g<5|6> \
  --logger=tensorboard \
  agent.policy.trunk_input=h_ctx_a_proprio \
  agent.policy.a_sonic_history_length=1 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
'
```

**解释边界**：D2 相对 D1 同时换了 motion catalog（v8）与 base 抽样（uniform vs family quota），故与 D1 横比时勿把差异单独归因给「去掉 family 配额」或「v8 内容」之一；R0×D2 vs R1b×D2 仍可在固定 D2 分布下比 reward/loss。

### 评测 schedule（同日）

正式 v8 unseen：`logs/evals/schedules/v8_test_unseen_seed42/`  
优先 **`schedule_batches_4096`**（15×≤4096；runner 默认 `MAX_LOAD_MOTIONS=4096`）；`schedule_batches_1024` 仍可用。launch 脚本不再强行覆盖为 256。

## 2026-09-22：R2 奖励（相对 R1b）+ D2×R2 起训

task：`…-Sidecar-PosTrack-R2`（独立 cfg，不改默认 PosTrack/R1b）。

| 项 | R1b | R2 |
|----|-----|-----|
| `residual_rate_low_ref_vel_xy` | ‖v_xy‖ < **0.18** | ‖v_xy‖ < **0.10** |
| lower-pos `dead_hi` | **0.10** m | **0.05** m |
| lower-pos / lower-ori / flat_identity local-Δh | x∈[−0.15,+0.45]，\|y\|≤0.25 | x∈[−**0.25**,+**1.0**]，\|y\|≤0.25 |

D2 采样合同不变（v8 + catalog_uniform 75% / slow 25% + strip 0.5 m）。

| GPU / tmux | Run |
|---|---|
| **2** / `pecp_postrack_d2v8_r2_uniform_g2` | coldopt resume D2R0 `model_7500` → `…/2026-09-22_11-08-21_*coldopt_resume7500_g2`（scratch `10-44-39` 已停；已过 iter 7501） |

local-Δh：**lower-pos / lower-ori / flat_identity** 全部 x∈[-0.25,+1.0]、|y|≤0.25（dump 已核：pos/ori `crop_x_back/front=0.25/1.0`）。

## 2026-09-22：长 clip 随机 20 s 窗（train RSI start）

合同（相对此前「一律 frame 0」）：

| clip | reset 起点 | episode 结束 |
|------|------------|--------------|
| \(T\le 20\) s | \(t_0=0\) | `motion_time_out` @ clip 尾 |
| \(T>20\) s | \(t_0\sim U(0,T-20\text{s})\) | env `time_out` @ 20 s |

实现：`sample_start_with_episode_horizon=True`（PosTrack train 默认）；公式 `sample_episode_horizon_start_frames`；Eval/Record/Play 关。既有在训 run 需 **重启/新开** 才吃到该合同。

**RSI 合同（审核补丁）**：改 `t0` 后必须先 `_reload_robot_rsi_state_from_starts`（按新帧重写 root+joints），再 `_update_rsi_xy_anchor` / `_rebase_robot_root_xy_to_env_origin`。否则会出现 `origin+motion(0)−motion(t0)` 中段漂移。`rebase_rsi_xy_to_env_origin=True` 仍为训练强制。

## 2026-09-22：R2b catch-up velocity（相对 R2）

task：`…-Sidecar-PosTrack-R2b`（独立 cfg；不改 R2 / 默认 PosTrack）。

把平面位置误差转成可执行的速度修正，由已有 `track_sonic_anchor_lin_vel_xy` 追 `v_target` 而非纯 `v_ref`：

\[
\mathbf e_p=\mathbf p^{ref}_{xy}-\mathbf p^{robot}_{xy},\quad
\mathbf v^{target}=\mathbf v^{ref}+g(\|v^{ref}\|)\operatorname{clip}(K\mathbf e_p)
\]

| 项 | 值 |
|----|-----|
| 帧 | reference heading：\(e_∥, e_⊥\) |
| \(K_∥ / K_⊥\) | **0.45 / 0.35** s⁻¹ |
| clip \(Δv_∥ / Δv_⊥\) | **±0.20 / ±0.10** m/s |
| speed gate \(g\) | \(\|v^{ref}\|<0.10\to0\)；`>0.25\to1`（与 R2 residual_rate 近静止阈一致） |
| \(\sigma_v\) | **0.40→0.70**（不变） |
| path/progress | **不加** |

TB（`Reward/catchup/*`）：`e_parallel`、`e_perp_abs`、`e_xy_norm`、`e_xy_p90`、`e_xy_p95`（及 gate / capped Δv）。若 \(e_∥\gg|e_⊥|\) → 主因速度亏欠累积，非横向导航。

起训：同 D2（v8 + catalog_uniform）冷启/resume 时换 `--task=…-PosTrack-R2b`。

| GPU / tmux | Run |
|---|---|
| **3** / `pecp_postrack_d2v8_r2b_uniform_g3` | coldopt resume D2R0 `model_7500` → `…/2026-09-22_15-36-27_*r2b_*coldopt_resume7500_g3`（对照 G2 R2；`resume_load_optimizer=false`；oldnet ahist=1） |

dump 已核：`track_sonic_anchor_lin_vel_xy_catchup`、`k_parallel=0.45`、`gate_speed_lo=0.1`、R2 residual/local-Δh、`sample_start_with_episode_horizon=true`。已过 **iter 7500**。

起训前修了 horizon RSI 两条回归（否则新开 train 起不来）：`_rsi_xy_rebase_active` 须在 family-batch reload 前初始化；horizon start 须回 `int32`（对齐 `motion_lib.sample_time_steps`），避免 Long↔Int index put。

**崩点 / 续训（同日 16:09）**：batch=2 mid-train family reload 时 `_rsi_xy_rebase_active=True`，`_reload_robot_rsi_state_from_starts` 断言失败。修复：rebase 仍开时只写 start 缓冲、跳过 robot reload（runner 随即 `env.reset()` 走完整 reload→anchor→origin）。热启 resume `model_7749` → `…resume7749_g3`（`resume_load_optimizer=true`）。

**RSI 合同清理（同日 16:28）**：删 family-reload 陈旧旁路——不再调用 `_apply_episode_horizon_start_times` / robot rewrite / `_rebuild_aligned_ref_paths`。Family 只刷新 motion 缓冲；spawn rebase 统一在 `_resample_command`（关 rebase → horizon+RSI reload → `_finalize_reset_geometry`：anchor → origin → 开 rebase → traj）。

## 2026-09-22：停 R1b×D0；GPU1 开 R2b×D2 scratch

**结论（R1×D0）**：tmux `pecp_postrack_squarev6_r1b_yawfix_oldnet_g1` 已停；末盘约 `model_9999`。对照历史 R0×D0（`12-05-34`）TB 各主指标相近 → **R1（新 reward/loss）不损害同分布训练效果**；后续同分布差异应归因于 D 轴 / R2·R2b，而非「R1 伤基线」。

**新开**：GPU1 / `pecp_postrack_d2v8_r2b_uniform_g1` — **R2b×D2 scratch** → `…/2026-09-22_17-15-27_postrack_d2v8_r2b_cataloguniform_oldnet_scratch_g1`（v8 + catalog_uniform 75%/slow 25%；task `…-PosTrack-R2b`；oldnet ahist=1；30k；含 horizon 20 s + 清理后的 RSI reset 合同）。已过 iter 0；dump 核：`catchup`、`sample_start_with_episode_horizon=true`、`rebase_rsi_xy_to_env_origin=true`；`MotionFamilyBatch` slow=512 / catalog_uniform=1536。与 G3 coldopt/resume 对照为真 scratch。

**2026-09-23**：TB 导出 `tb_export/tb_scalars_stride10_trainstep.csv`（629 tags，step 0..8500 stride=10）。补 R2/R2b `eval`/`record` env cfg 注册后，GPU7 起 v8 unseen `schedule_batches_4096` @最新 `model_8500` → tmux `pecp_eval_v8_unseen_r2b_g1_m8500` / `evals/batched_schedule_20260923_095040`（15×4096；FULL_METRICS；batch_0001 已开）。GPU7 上另有他人 ScaleBFM（~7 GiB）；Isaac 有 CUDA bad-state 警告但进程已进入 schedule load。

## 2026-09-23：停 R0/R1b×D2；原卡跑 v8 eval + TB 导出

停训（原进程仍占卡，已杀 tmux/`train.py`）：

| Run | 末 ckpt | TB CSV | eval GPU / tmux | out |
|-----|---------|--------|-----------------|-----|
| `…20-18-39_*r0_*scratch_g5` | `model_19749` | `tb_export/tb_scalars_stride10_trainstep.csv`（567 tags，0..19980） | **5** / `pecp_eval_v8_unseen_r0_g5_m19749` | `evals/batched_schedule_20260923_100759` |
| `…20-18-37_*r1b_*scratch_g6` | `model_19249` | 同上（565 tags，0..19450） | **6** / `pecp_eval_v8_unseen_r1b_g6_m19249` | `evals/batched_schedule_20260923_100824` |

task：R0=`…-LegacyV6Objective-MixedV7`（补了 eval/record cfg）；R1b=`…-PosTrack`。schedule=`v8_test_unseen_seed42/schedule_batches_4096`；FULL_METRICS；batch_0001 已开。

```bash
MOTION_V8=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
SESSION=pecp_postrack_d2v8_r2b_uniform_g1
STAMP=$(date +%Y%m%d_%H%M%S)
tmux -S /tmp/tmux-2036/default new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION_V8}"'
export HYDRA_FULL_ERROR=1
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R2b \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=postrack_d2v8_r2b_cataloguniform_oldnet_scratch_g1 \
  --logger=tensorboard \
  agent.policy.trunk_input=h_ctx_a_proprio \
  agent.policy.a_sonic_history_length=1 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_postrack_d2v8_r2b_uniform_g1_'"${STAMP}"'.log
status=$?
echo TRAIN_EXIT=$status
exec bash
'
```

## 2026-09-23：R2b catch-up 加力（k_parallel=2.0 / clip=0.50）+ GPU1 热启 resume8749

**改动**：R2b `track_sonic_anchor_lin_vel_xy_catchup` — `k_parallel` **0.45→2.0**，`clip_parallel` **→0.50 m/s**（源码默认 + env dump 已核）。

**起训**：停原 scratch（末 `model_8749`）后，同 session `pecp_postrack_d2v8_r2b_uniform_g1` / GPU1 热启 → `…/2026-09-23_10-30-04_postrack_d2v8_r2b_cataloguniform_oldnet_resume8749_kpar2_g1`。父 `2026-09-22_17-15-27_*scratch_g1@model_8749`；`resume_load_optimizer=true`。已过 **iter 8757**；dump：`k_parallel=2.0`、`clip_parallel=0.5`。launch：`logs/launch/pecp_postrack_d2v8_r2b_uniform_g1_20260923_102946.log`。

```bash
MOTION_V8=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
SESSION=pecp_postrack_d2v8_r2b_uniform_g1
STAMP=$(date +%Y%m%d_%H%M%S)
PARENT=2026-09-22_17-15-27_postrack_d2v8_r2b_cataloguniform_oldnet_scratch_g1
tmux -S /tmp/tmux-2036/default new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=1
export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION_V8}"'
export HYDRA_FULL_ERROR=1
cd /opt/ci/ws0001/ws_build_0001/oppo_grail
set -o pipefail
python -u scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R2b \
  --num_envs=4096 --max_iterations=30000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=postrack_d2v8_r2b_cataloguniform_oldnet_resume8749_kpar2_g1 \
  --logger=tensorboard \
  --resume \
  --load_run='"${PARENT}"' \
  --checkpoint=model_8749.pt \
  agent.policy.trunk_input=h_ctx_a_proprio \
  agent.policy.a_sonic_history_length=1 \
  agent.resume_load_optimizer=true \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_postrack_d2v8_r2b_uniform_g1_'"${STAMP}"'.log
status=$?
echo TRAIN_EXIT=$status
exec bash
'
```

## 2026-09-23：取消 R2b / correction vel（回退到 R2）

**决定**：不做 GPU5 `clip_parallel=1.0` 对照；停 R2b 在训（GPU1 `resume8749_kpar2`、GPU3 `resume7749`）。源码移除 catch-up：`track_sonic_anchor_lin_vel_xy_catchup`、`catchup_velocity_math.py`、task `…-PosTrack-R2b`（env/eval/record/runner/gym 注册）及对应测试。后续同目标用 **R2**（`…-PosTrack-R2`）。历史 R2b log/eval 目录保留；GPU7 R2b@8500 eval 未杀。

## 2026-09-23：R3 σ-归一化混合 L1/L2²（相对 R2）

task：`…-Sidecar-PosTrack-R3`（独立 cfg；不改 R2）。

| 项 | 公式 | 参数 |
|----|------|------|
| `track_sonic_anchor_lin_vel_xy` | \(x_v=(v-v_{\rm ref})/\sigma_v\)；\(r=\exp[-(k_v\,\mathrm{mean}\|x_v\|+(1-k_v)\,\mathrm{mean}(x_v^2))]\) | \(k_v=0.4\)；σ_v 0.40→0.70；weight=1.0 |
| `track_sonic_anchor_pos_xy` | \(x_p=(p-p_{\rm ref})/\sigma_p\)；同式 \(k_p\) | \(k_p=0.8\)；σ_p=0.30 m；weight=0.5 |

其余同 R2（residual-rate / lower-deadzone / local-Δh）。实现：`mixed_norm_tracking_math.mixed_l1_l2_exp_reward` + `*_mixed_l1_l2` reward。**尚未起训**。

## 2026-09-23：D2b = 关 slow boost + long terrain 10%

相对 D2（v8 + `catalog_uniform` + MixedAspect）：

| 轴 | D2 | D2b |
|----|----|-----|
| slow_walk_boost | 25% 预留 | **关闭**（100% `catalog_uniform`；slow 仅按 catalog 自然频率出现） |
| long terrain 列 | 10/33 ≈ **30%** | **5/50 = 10%**（方格 45 + 长条 5） |
| 长条内部 | stair 7 : slope 3 | **stair 3 : slope 2**（比例 0.60/0.40） |
| 全局 flat | ~10% | ~10%（方格内 flat 重归一） |

`long_strip_lateral_le_0p5m` / reward 不动。mesh：`PECP_SONIC_D2B_TERRAIN_CFG`。D2 默认 `PECP_SONIC_TERRAIN_CFG`（23+10）保留。

| task | 含义 |
|------|------|
| `…-PosTrack-D2b` | R1b + D2b |
| `…-PosTrack-R2-D2b` | R2 + D2b |
| `…-PosTrack-R3-D2b` | R3 + D2b |
| `…-LegacyV6Objective-MixedV7-D2b` | R0 + D2b |

@2048 load：全 `catalog_uniform=2048`。

  ## 2026-09-23：GPU3 起训 R3×D2b scratch

  tmux `pecp_postrack_d2bv8_r3_uniform_g3` / GPU3 → `…/2026-09-23_11-44-40_postrack_d2bv8_r3_cataloguniform_oldnet_scratch_g3`。task `…-PosTrack-R3-D2b`；v8/train；oldnet `h_ctx_a_proprio` ahist=1；30k。已过 **iter 0**（至 ≥14）。dump：`num_cols=50`（`normal=45`/`strip=5`）；`slow_walk_boost.enabled=false`；`base_sampling=catalog_uniform`；`MotionFamilyBatch` `catalog_uniform=2048`；reward `*_mixed_l1_l2` `k_v=0.4`/`k_p=0.8`。launch：`logs/launch/pecp_postrack_d2bv8_r3_uniform_g3_20260923_114422.log`。

  ```bash
  MOTION_V8=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  SESSION=pecp_postrack_d2bv8_r3_uniform_g3
  STAMP=$(date +%Y%m%d_%H%M%S)
  tmux -S /tmp/tmux-2036/default new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=3
  export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION_V8}"'
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  set -o pipefail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R3-D2b \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2bv8_r3_cataloguniform_oldnet_scratch_g3 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    2>&1 | tee logs/launch/pecp_postrack_d2bv8_r3_uniform_g3_'"${STAMP}"'.log
  status=$?
  echo TRAIN_EXIT=$status
  exec bash
  '
  ```

  ## 2026-09-23：HardPair 合同升级（anchor-XY ``T_target`` + window_bin）
  ### Hard-pair 难度（2026-09-23 修订）

  ``T_target=min(20s, T_clip−t0)``（reset 冻结）；``Q=clip(episode_sum[track_sonic_anchor_pos_xy]/(w·T_target),0,1)``；``D=1−Q``。
  读 RewardManager episode sum，不重算 reward；短 clip 走完 → Q=1；早停按目标窗计零；契约：term 存在且 ``weight > 0``。

  源码合同（`HardPairV5` / Student HardPairV7 默认）：

  | 项 | 新值 |
  |----|------|
  | 难度 | `D = 1 − Q`，`Q = clip(ep_sum[anchor_xy]/(w·T_target),0,1)`；EMA `η=0.15` |
  | rank α | `0.25` |
  | hard_prob | `0.5`（与 base 五五开） |
  | pair key | `(motion_key, window_bin, terrain_type, terrain_level)`，`window_bin = ⌊t₀/5s⌋` |
  | hard replay start | 在对应 5 s bin 内均匀重采（并留 episode horizon） |
  | GPU reload pin | `batch_pin_frac=0`（关闭） |
  | buffer × reload | `clear_buffer_on_motion_reload=True`：每次 GPU motion reload 清空 buffer，随后 250 iter 内再累积 |

  旧多权重 `w_bad_ori/unsupported/illegal/…` 与 path `progress_ratio` **均不**参与 D；legacy 3-tuple checkpoint 读入时 `window_bin=0`。主线仍默认 `hard_pair.enabled=False`；本改动只更新 HardPair task/cfg/实现。

  ### Task 接线（审核 2026-09-23）

  - 现行 `…-PosTrack-R3-D2b`：**hard_pair 关闭**（`motion_horizon` 课表）。正在跑的 GPU3 scratch 不受影响。
  - 组合栈：`…-PosTrack-R3-D2b-HardPair` = R3 + D2b + `terrain_levels_hard_pair_base_streak` + `apply_hard_pair_sampling`（``T_target`` D / window_bin / clear-after-reload）。
  - Motion reload 清空时序：runner `env.reset()` **之后**再 `clear_hard_pair_buffer`（避免边界 episode 把旧 subset key 写回 buffer）。

  ## 2026-09-23：GPU6 起训 R3×D2b×HardPair scratch（hard_prob=0.7）

  tmux `pecp_postrack_d2bv8_r3_hardpair_g6` / GPU6 → `…/2026-09-23_15-39-21_postrack_d2bv8_r3_hardpair_hp07_cataloguniform_oldnet_scratch_g6`。与 GPU5 `15-17-41` **仅** `hard_prob=0.7`（hard70/base30）不同；dump 已核 `hard_prob: 0.7`。已过 **iter 0**（至 ≥10）；GPU6 ≈22.6 GiB。launch：`logs/launch/pecp_postrack_d2bv8_r3_hardpair_g6_20260923_153901.log`。

  ```bash
  MOTION_V8=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  SESSION=pecp_postrack_d2bv8_r3_hardpair_g6
  STAMP=$(date +%Y%m%d_%H%M%S)
  tmux -S /tmp/tmux-2036/default new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=6
  export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION_V8}"'
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  set -o pipefail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R3-D2b-HardPair \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2bv8_r3_hardpair_hp07_cataloguniform_oldnet_scratch_g6 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.commands.motion.hard_pair_sampling.hard_prob=0.7 \
    env.scene.terrain.terrain_generator.use_cache=false \
    2>&1 | tee logs/launch/pecp_postrack_d2bv8_r3_hardpair_g6_'"${STAMP}"'.log
  status=$?
  echo TRAIN_EXIT=$status
  exec bash
  '
  ```

  ## 2026-09-24：g0 单变量对照（flat_identity / 关 HardPair）

  相对 `…/2026-09-24_10-07-03_postrack_d2bv8_r3_hardpair_anchor1_noflat_nogate_scratch_g0`（`flat_identity_coef=0`、HardPair on、`anchor_xy` w=1、`anchor_quality_up=0`）：

  | GPU / tmux | run | 唯一差异 |
  |------------|-----|----------|
  | **1** / `pecp_postrack_d2bv8_r3_hardpair_anchor1_flatid_nogate_g1` | `…/2026-09-24_15-27-06_*flatid_nogate_*scratch_g1` | `flat_identity_coef=0.03`（开 flat_identity） |
  | **2** / `pecp_postrack_d2bv8_r3_nohardpair_anchor1_noflat_nogate_g2` | `…/2026-09-24_15-26-35_*nohardpair_*scratch_g2` | `hard_pair_sampling.enabled=false` |

  dump 已核；均已过 **iter 0**。launch：`…_g1_20260924_152618.log` / `…_g2_20260924_152618.log`。

  ## 2026-09-24：只留 D2bR3 + HardPair(noflat/nogate)；中间变体作废

  **保留**（继续训）：

  | Run | tmux / GPU | 角色 |
  |-----|------------|------|
  | `…/2026-09-23_11-44-40_postrack_d2bv8_r3_cataloguniform_oldnet_scratch_g3` | `pecp_postrack_d2bv8_r3_uniform_g3` / GPU3 | R3×D2b **无** HardPair 基线 |
  | `…/2026-09-24_10-07-03_postrack_d2bv8_r3_hardpair_anchor1_noflat_nogate_scratch_g0` | `pecp_postrack_d2bv8_r3_hardpair_anchor1_noflat_nogate_g0` / GPU0 | HardPair + `anchor_xy` w=1 + noflat/nogate；Student twin scratch：`…15-57-24_*ppo_scratch_g4` / GPU4 |

  **已停**（相对 D2bR3 无实质差异的中间对照）：

  | Run | 末 ckpt（约） |
  |-----|----------------|
  | `…15-17-41_*hardpair_*scratch_g5`（hard_prob=0.5） | `model_10249` |
  | `…15-39-21_*hardpair_hp07_*scratch_g6`（hard70） | `model_10500` |
  | `…19-06-08_*hardpair_q60_anchor1_*scratch_g7` | `model_6249` |
  | 此前已停的 `…18-45-10_*hardpair_q60_*scratch_g4` | `model_6249` |
  | `…11-08-21_*r2_*coldopt_resume7500_g2` | `model_34749` |

  ### 结论：09-24 HardPair 不是单纯 censoring

  D2bR3（`11-44-40`）与 09-24 HardPair（`10-07-03`）之间的那些中间 HardPair 变体，TB 上跟 D2bR3 **没啥区别**。但 `10-07-03`（anchor1 + noflat/nogate）已显现良好趋势：

  1. **XY termination 本身在下降**，而不是越来越高。若只靠不断杀掉 bad rollout 来压低 average error，通常会看到 termination 居高不下甚至上涨；现在是**先升后降**。
  2. **Hard-pair quality**：\(Q\uparrow,\ D\downarrow\)。说明完整 \(T_{\mathrm{target}}\) 窗上累计 anchor quality 在改善。早停剩余时段按 \(q=0\) 计，因此不会因为「提前杀掉所以没统计坏帧」而虚高 \(Q\)。
  3. **无对应 0.5 m termination 的指标**（`anchor_lin_vel` error、orientation、body tracking 等）也一起在改善。

  更合理的解释：

  \[
  \boxed{\text{termination 截掉不可接受的尾部} + \text{policy 开始真正把主体 error distribution 往左推}}
  \]

  而不是单纯 censoring。TB 证据：`…10-07-03_…/tb_export/tb_scalars_stride1_trainstep.csv`。

  ## 2026-09-23：GPU5 起训 R3×D2b×HardPair scratch

  **现行**：tmux `pecp_postrack_d2bv8_r3_hardpair_g5` / GPU5 → `…/2026-09-23_15-17-41_postrack_d2bv8_r3_hardpair_cataloguniform_oldnet_scratch_g5`。含 **`T_target=min(20s,T_clip−t0)`** 冻结分母（`Q=ep_sum/(w·T_target)`）。已过 **iter 0**（至 ≥19）；GPU5 ≈22.6 GiB / util≈91%；`reset_hard_sample_frac≈1.0`。launch：`logs/launch/pecp_postrack_d2bv8_r3_hardpair_g5_20260923_151724.log`。

  此前同名短跑已停：`12-37-35`（旧 progress / 固定窗口径）、`15-02-34`（停以便合入 `T_target`）。

  task `…-PosTrack-R3-D2b-HardPair`；v8/train；oldnet `h_ctx_a_proprio` ahist=1；30k；`catalog_uniform=2048`；`slow_walk_boost` off；hard-pair on（`hard_prob=0.5` / `α=0.25` / window_bin=5s / clear-on-reload）。

  ```bash
  MOTION_V8=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  SESSION=pecp_postrack_d2bv8_r3_hardpair_g5
  STAMP=$(date +%Y%m%d_%H%M%S)
  tmux -S /tmp/tmux-2036/default new-session -d -s "${SESSION}" -c /opt/ci/ws0001/ws_build_0001/oppo_grail bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=5
  export PERCEPTIVE_SONIC_MOTION_LIBS='"${MOTION_V8}"'
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  set -o pipefail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R3-D2b-HardPair \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2bv8_r3_hardpair_cataloguniform_oldnet_scratch_g5 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    2>&1 | tee logs/launch/pecp_postrack_d2bv8_r3_hardpair_g5_'"${STAMP}"'.log
  status=$?
  echo TRAIN_EXIT=$status
  exec bash
  '
  ```

  ## 2026-09-28：R4 / R4b — anchor-lag recovery 与物理鲁棒性对照

  ### R4：只奖励“正在追回” planar anchor lag

  R4 从 R3 的完整 reward/PPO 合同继承，**不移除**原有的绝对
  `track_sonic_anchor_pos_xy`；新增一个独立正项
  `track_sonic_anchor_pos_xy_recovery_progress`，权重为 `+0.5`。令

  \[
  e_t=\left\|p^{ref}_{xy,t}-p^{robot}_{xy,t}\right\|_2,
  \qquad
  g(v)=\operatorname{clip}\!\left(\frac{\|v^{ref}_{xy}\|-0.10}{0.25-0.10},0,1\right),
  \]

  则未加权 reward 核为

  \[
  r_{\rm recovery}=g(v^{ref})\,
  \operatorname{clip}\!\left(\frac{e_{t-1}-e_t}{\Delta t},0,1\right).
  \]

  它只在 reference 正在运动、且本步确实缩小 planar lag 时给正分；误差
  变大为零，过快追回也在 `1` 截断。因此该项表达的是“允许暂时落后，但要
  安全地向正确方向恢复”，而非再施加一个绝对位置罚。实现会在 episode、motion
  reload 后清空 `e_{t-1}`，首步固定为零，避免跨 RSI / motion 边界错误计分。

  R4 明确关闭 `anchor_pos_xy_persistent_drift` termination：anchor XY 仍由
  绝对 tracking、recovery credit 与课程/HardPair 质量证据共同约束，不因该
  阈值提前终止。

  ### R4b：R4 上的平滑性、速度 preservation 与扰动训练

  R4b 仅在 R4 基础上作如下对照改动；没有改 residual 网络、主 PPO 超参、
  motion/terrain 分布或 HardPair 合同。

  | 项 | R4 | R4b |
  |---|---:|---:|
  | `action_rate_l2` | −0.05 | **−0.10** |
  | `track_sonic_upper_lin_vel` | +0.5 | **+1.0** |
  | `track_sonic_upper_ang_vel` | +0.5 | **+1.0** |
  | `track_sonic_lower_lin_vel` | +0.5 | **+1.0** |
  | `track_sonic_lower_ang_vel` | +0.5 | **+1.0** |
  | PPO `flat_identity_coef` | 0.03 | **0.05** |
  | train-time root velocity push | 每 4–6 s | **每 1–3 s** |

  `action_rate_l2` 沿用 IsaacLab ActionManager 的相邻 action 差分语义；它
  不是只对 \(\Delta a\) 单独计算的正则。R4b 的推力使用 SONIC/GR00T
  同类 `push_by_setting_velocity`：线速度范围为 `x,y∈[-0.5,0.5] m/s`、
  `z∈[-0.2,0.2] m/s`，角速度 `roll,pitch∈[-0.52,0.52] rad/s`、
  `yaw∈[-0.78,0.78] rad/s`；这是**训练专用** event，Eval/Record 会关闭。

  ### 对应训练

  两条均为 4096 env、30k scratch、oldnet `h_ctx_a_proprio`（`a_sonic_history=1`）、
  v8/train、D2b（含 long-strip 受限动作采样）与 HardPair：base/hard=50:50，
  `ema_eta=0.15`、`rank_alpha=0.25`、5 s `window_bin`、reload 时清 buffer。

  | GPU | task | run | 重点 |
  |---|---|---|---|
  | 6 | `…-PosTrack-R4-D2b-HardPair` | `2026-09-27_23-16-03_postrack_d2bv8_r4_hardpair_flatid_nodrift_oldnet_scratch_g6` | **已停**@~15500；R4 recovery；`flat_id=0.03`；无 XY-drift term；v8n8 eval 见下节 |
  | 5 | `…-PosTrack-R4b-D2b-HardPair` | `2026-09-27_23-38-44_postrack_d2bv8_r4b_hardpair_flatid05_push_oldnet_scratch_g5` | **已停**@~16000；v8n8@`m15749` **0.839**≈R4，仍 ≪ D0R0；见下节 |

  两条的 hard curriculum `anchor_quality_up=0.60`，但 persistent-XY-drift
  termination 均为 `null`；不得把二者混为同一个“anchor 失败即终止”的机制。

  ## 2026-09-28：R4c / R5 lower-body preservation 口径校正

  ### R4c（相对 R4b）

  R4c 取消 `track_sonic_anchor_lin_vel_xy`，把 upper/lower 的 body-link
  preservation 统一为轻量项，并新增 local end-effector position tracking。

  | family | R4b | R4c / R5 | 合并后的 R4c/R5 名义预算 |
  |---|---:|---:|---:|
  | upper linear velocity | +1.0 | **+0.5** | — |
  | lower linear velocity | +1.0 | **+0.5** | **+1.0** |
  | upper angular velocity | +1.0 | **+0.5** | — |
  | lower angular velocity | +1.0 | **+0.5** | **+1.0** |

  因此 R4c/R5 的 upper/lower 分支分别先聚合，再按各自 `0.5` 加权；对
  linear 与 angular velocity family 而言，upper+lower 的名义总权重各为
  `1.0`，与 SONIC 的一个全身 linear-velocity term / 一个全身
  angular-velocity term（各 `1.0`）对齐。**不是**四项均为 `1.0`、总预算
  `2.0`；此前文字记录中的该说法已更正。

  R4c 其余关键变化：`action_rate_l2=-0.10`、PPO
  `flat_identity_coef=0.05`、新增 `upper_ee_pos`（pelvis + 双 wrist）和
  `lower_ee_pos`（双 ankle），两者均为组内 mean-squared error 后的
  Gaussian，权重均为 `+1.0`；默认无 HardPair、无 anchor-XY curriculum
  predicate、无 persistent-anchor-XY termination。

  **R4c 配置审计备注**：`lower_ee_pos` 的参数字典中后展开的历史
  `_LOWER_DEADZONE_POS` 会覆盖前写的 `std=0.15`，故 R4c 实际生效
  `std=0.45`、`deadzone=0.02→0.05 m`。这解释了其早期 TB 接近满分；该
  覆盖不回写旧 R4c 实验，R5 用显式参数解决。

  ### R5（相对 R4c）

  R5 是仅收紧 lower-body geometry 的 R4c 对照：同一 hip/knee/ankle
  link group、同一 local-Δh release window、同一非 lower reward、PPO 与
  课程合同。

  | term | R4c 实际 | R5 |
  |---|---|---|
  | `track_sonic_lower_pos` | std=0.45，deadzone=0.02→0.05 m | **std=0.30，deadzone=0.01→0.04 m** |
  | `track_sonic_lower_ori` | std=0.50，deadzone=0.10→0.30 rad | **std=0.40，deadzone=0.07→0.18 rad** |
  | `track_sonic_lower_ee_pos` | std=0.45，deadzone=0.02→0.05 m | **std=0.10，deadzone=0.01→0.04 m** |

  R5 task：`…-PosTrack-R5-D2b`。它继承 R4c 的 `+0.5/+0.5` upper/lower
  linear 与 angular velocity 权重；无 HardPair、无 anchor-XY 课程门槛及
  无 persistent-anchor-XY termination。GPU3 scratch：
  `2026-09-28_10-46-18_postrack_d2bv8_r5_nohardpair_flatid05_oldnet_scratch_g3`。

  **2026-09-29 停训**：GPU4 R4c scratch
  `2026-09-28_10-08-42_postrack_d2bv8_r4c_nohardpair_flatid05_oldnet_scratch_g4`
  （tmux `pecp_postrack_d2bv8_r4c_nohardpair_flatid05_g4r1`）停于约
  `model_12000`。对照同窗口 R5 / R5b TB：主负向惩罚（如
  `action_rate` / stumble / unsupported_touchdown / slip / termination 等）
  与主正向 tracking（anchor / body / EE / velocity 等）曲线形态与量级
  **没有可辨识差异**；lower geometry 收紧与后续 R5 系 reward 改动未在
  训练曲线上拉开信号，故不再独占 GPU 续训。

  ## 2026-09-28：R5b — ScaleBFM global tracking（RSI-rebased）

  参考 ScaleBFM 的 global body tracking，不改 R5 的 terrain/contact/EE
  监督，只替换原来的 `track_relative_body_*` body-link tracking。

  | R5 项 | R5b 处理 |
  |---|---|
  | standalone anchor XY / orientation | **移除** |
  | anchor recovery progress | **移除** |
  | pelvis Z | 保留 R5 `track_sonic_anchor_rel_z` |
  | upper body tracking | XY / ori / velocity 改为 global group；group 内含 **pelvis**、torso、双臂；non-pelvis Z 保持 R5 relative 形式 |
  | lower body tracking | XY / ori / velocity 为独立 global group；hip/knee/ankle 不并入 upper；Z 保持 R5 relative 形式 |
  | local upper/lower EE、sidecar stance/contact、physics penalties | **保留** |

  四个 global 项均采用 ScaleBFM 核：

  \[
  r=\exp\left(-\frac{1}{|B|}\sum_{b\in B}
  \frac{\|x_b^{ref}-x_b^{robot}\|^2}{\sigma^2}\right).
  \]

  | family | upper σ / weight | lower σ / weight |
  |---|---:|---:|
  | position (global XY) | 0.30 / 0.5 | 0.30 / 0.5；R5 local-Δh deadzone 0.01→0.04 m |
  | position (relative Z) | 0.30 / 0.5（不含 pelvis） | 0.30 / 0.5；R5 local-Δh deadzone 0.01→0.04 m |
  | orientation | 0.40 / 0.5 | 0.40 / 0.5；R5 local-Δh deadzone 0.07→0.18 rad |
  | linear velocity | 1.00 / 0.5 | 1.50 / 0.5 |
  | angular velocity | 3.14 / 0.5 | 3.925 / 0.5 |

  R5b 的 **upper/lower XY、orientation、velocity** 采用 global reference；
  所有 body 的 **Z 分量不进入 global position**。upper non-pelvis Z 与 lower
  Z 保持 R5 robot-root-relative 语义，pelvis Z 保持原
  `track_sonic_anchor_rel_z`。lower 的 position/orientation/Z 继续使用相同
  local-Δh deadzone，velocity 保持原 lower σ=1.50/3.925。每个 global XY /
  orientation / velocity family 的 upper+lower 名义预算仍为 `1.0`；pelvis 不再
  同时被 standalone anchor-XY/orientation 与 upper term 重复计分。

  训练对照：GPU2 scratch `postrack_d2bv8_r5b_global_nohardpair_flatid05_oldnet_scratch_g2`。
  它与 R5 保持相同的 D2b（v8 motion + square/long-strip mixed terrain）、网络、
  PPO（含 `flat_identity_coef=0.05`）与纯 horizon 课程；HardPair、anchor-XY
  课程门槛和 persistent-anchor-XY termination 均关闭。唯一目标函数差异是本节的
  global/relative body tracking 替换。

  并行 identity 消融：GPU1 scratch
  `postrack_d2bv8_r5b_global_nohardpair_noflat_oldnet_scratch_g1`，除
  `flat_identity_coef=0` 外与 GPU2 R5b 完全相同。

  **RSI/global frame 合同**：R5b helper 只读
  `TerrainAdaptiveTrackingCommand.body_pos_w/body_quat_w/body_lin_vel_w/body_ang_vel_w`。
  这些公开属性已经执行当前 clip-start 的 RSI XY rebase
  `env_origin − rsi_xy_anchor`，长条 tile 时还执行 heading canonicalization；
  helper 禁止直接读 `motion_lib` raw 坐标。故这里的 global 是每个 env 的
  **rebased simulation world frame**，不是跨 env tile 或 motion 原始 world
  frame的绝对位置误差。

  task：`…-PosTrack-R5b-D2b`；沿用 R5 的 D2b、pure horizon curriculum、
  无 HardPair、无 anchor-XY promotion gate、无 persistent-anchor-XY termination。
  新增全局 helper / gym wiring / GAE routing 已经静态回归；
  `test_r3a_sidecar_postrack.py` 等合计 **37 passed**。

  ## 2026-09-29：R4×HardPair×nodrift 停训 + v8n8 评测 vs D0R0

  ### 动作

  - 训练：`pecp_postrack_d2bv8_r4_hardpair_flatid_nodrift_g6`（GPU6）**已停**；盘上末 ckpt
    约 `model_15500.pt`。
  - 评测 ckpt：`model_15249.pt`（停训前选定的「最新」；其后又落盘 15499/15500，未再评）。
  - schedule：新建精简包 `logs/evals/schedules/v8n8_test_unseen_seed42/`
    （8×256=2048 clips → 20758 ep → **6×4096**）；tmux
    `pecp_eval_v8n8_r4_hardpair_nodrift_m15249_g7` →
    `…/evals/batched_schedule_20260929_100406/merged`。

  ### 对照

  | | R4 HardPair nodrift | D0R0（历史强基线） |
  |---|---|---|
  | run | `2026-09-27_23-16-03_*r4_hardpair_flatid_nodrift_*g6` | `2026-09-15_12-05-34_*uwmag01_scratch_30k` |
  | task / 分布 | R4 + D2b + HardPair + v8/train | R0 PosTrack + v6/square + softcontact |
  | eval schedule | **v8n8** unseen（n=20758） | **v8 full** unseen（n=59574；`batched_schedule_20260922_111725`） |
  | ckpt | `model_15249` | 该次 merge 所用 final/选定 ckpt（同目录） |

  **口径警告**：两边都是 v8 test + `--terrain_pack unseen`，但 R4 用 **1/3 clip
  子集**（seed42 分层），D0R0 用完整 5888 clips。下表是**粗对比**，不作严格
  同 schedule 显著性结论；方向足够否定「R4 包已追上 D0R0」。

  ### 主结果（success / 失败）

  | 指标 | R4@v8n8 | D0R0@v8full | Δ |
  |---|---:|---:|---:|
  | overall success | **0.825** | **0.886** | **−6.1 pp** |
  | hard_fail（≈`bad_orientation`） | 0.085 | 0.049 | +3.6 pp |
  | mean_progress_ratio | 0.807 | 0.854 | −0.048 |
  | seen_geometry / unseen_terrain | 0.821 / 0.840 | 0.881 / 0.906 | −6.0 / −6.6 pp |

  分地形 success（R4 全面落后；长条接近但绝对值仍低）：

  | terrain | R4 | D0R0 | Δ |
  |---|---:|---:|---:|
  | flat | 0.916 | 0.961 | −4.5 |
  | pyramid_stairs | 0.821 | 0.899 | −7.8 |
  | inverse_pyramid_stairs | 0.753 | 0.856 | **−10.3** |
  | random_pyramid_stairs | 0.884 | 0.940 | −5.6 |
  | random_inverse_pyramid_stairs | 0.796 | 0.873 | −7.7 |
  | rough | 0.831 | 0.923 | **−9.2** |
  | rough_pyramid_slope | 0.923 | 0.962 | −3.8 |
  | discrete_obstacles | 0.928 | 0.955 | −2.7 |
  | random_grid | 0.796 | 0.882 | −8.6 |
  | long_stair_course | 0.575 | 0.597 | −2.2 |
  | long_slope_course | 0.684 | 0.687 | −0.3 |

  R4 最差桶仍是 **long_stair / long_slope / inverse stairs**；相对 D0R0 缺口最大的是
  **inverse_pyramid_stairs、rough、random_grid、pyramid_stairs**。

  ### 行为代理（FULL_METRICS）

  | 指标 | R4 | D0R0 | 解读 |
  |---|---:|---:|---|
  | unsupported_touchdown | 0.363 | 0.286 | +7.7 pp；触地支撑更差 |
  | stance_support / TD support | 0.777 / 0.637 | 0.813 / 0.714 | 支撑全面偏弱 |
  | clearance_violation / severe | 0.339 / 0.109 | 0.308 / 0.094 | 净空略差 |
  | swing_collision_count | 1.32 | 1.26 | 略增 |
  | anchor_xy_rmse | 0.645 | 0.490 | **路径跟踪明显差** |
  | cross_track | 0.393 | 0.337 | 横向偏离更大 |
  | progress_velocity_ratio | 0.972 | 0.899 | R4 更「赶进度」但 success 更低 → soft-fail / 姿态崩 |

  ### 结论

  1. **R4×D2b×HardPair×nodrift 未达到 D0R0 水位**：overall −6 pp，hard_fail 近翻倍，
     楼梯/粗糙地形缺口 8–10 pp；长条接近但两边都差（~0.58/0.68）。
  2. 失败形态偏 **`bad_orientation` + 弱支撑 + 大 anchor XY 误差**，不像单纯
     「HardPair 不够难」；recovery credit / 去掉 XY-drift term 没有换来更稳的
     出谷与 rough。
  3. 后续勿再以该 run 后期 ckpt 做主基线；若要公平验收 R4/R5 线，优先用
     **同一 `v8n8`（或完整 v8）** 重评 D0R0 / D2bR3，避免子集与全量混比。

  ## 2026-09-29：停 R4c（TB 相对 R5 系无拉开）

  - 停：`pecp_postrack_d2bv8_r4c_nohardpair_flatid05_g4r1`（GPU4）；run
    `2026-09-28_10-08-42_postrack_d2bv8_r4c_nohardpair_flatid05_oldnet_scratch_g4`，
    末 ckpt ≈`model_12000`。
  - 结论：与并行 R5 系（`r5_nohardpair_flatid05_g3` / R5b 等）对照 TB 时，
    **主要负向奖励项与主要正向 tracking 项均无明显差别**；R4c 作为单独
    reward 消融已无继续价值，GPU 腾给其它实验。

  ## 2026-09-29：R4b×HardPair×push 停训 + v8n8 评测 vs D0R0 / R4

  ### 动作

  - 训练：`pecp_postrack_d2bv8_r4b_hardpair_flatid05_push_g5`（GPU5）**已停**；
    末 ckpt ≈`model_16000`。
  - 评测：`model_15749.pt` → tmux `pecp_eval_v8n8_r4b_hardpair_push_m15749_g6`
    → `…/evals/batched_schedule_20260929_104746/merged`（v8n8，n=20758）。

  ### 对照

  | | R4b HardPair push | R4 HardPair nodrift | D0R0 |
  |---|---|---|---|
  | run | `2026-09-27_23-38-44_*r4b_*push_*g5` | `2026-09-27_23-16-03_*r4_*nodrift_*g6` | `2026-09-15_12-05-34_*uwmag01_scratch_30k` |
  | eval | **v8n8**@`m15749` | **v8n8**@`m15249` | **v8 full**（n=59574） |

  同 schedule 下 R4b≈R4；相对 D0R0 仍为粗对比（子集 vs 全量）。

  ### 主结果

  | 指标 | R4b@v8n8 | R4@v8n8 | D0R0@v8full | R4b−D0 |
  |---|---:|---:|---:|---:|
  | overall success | **0.839** | 0.825 | **0.886** | **−4.7 pp** |
  | hard_fail（`bad_orientation`） | 0.080 | 0.085 | 0.049 | +3.1 pp |
  | mean_progress_ratio | 0.812 | 0.807 | 0.854 | −0.042 |
  | seen / unseen | 0.835 / 0.855 | 0.821 / 0.840 | 0.881 / 0.906 | −4.6 / −5.1 pp |

  分地形（R4b 相对 R4 多数略好 0–4 pp，相对 D0R0 仍全面落后）：

  | terrain | R4b | R4 | D0R0 | R4b−D0 |
  |---|---:|---:|---:|---:|
  | flat | 0.933 | 0.916 | 0.961 | −2.8 |
  | pyramid_stairs | 0.865 | 0.821 | 0.899 | −3.4 |
  | inverse_pyramid_stairs | 0.769 | 0.753 | 0.856 | **−8.7** |
  | random_pyramid_stairs | 0.905 | 0.884 | 0.940 | −3.5 |
  | random_inverse_pyramid_stairs | 0.805 | 0.796 | 0.873 | −6.8 |
  | rough | 0.860 | 0.831 | 0.923 | −6.2 |
  | rough_pyramid_slope | 0.926 | 0.923 | 0.962 | −3.6 |
  | discrete_obstacles | 0.924 | 0.928 | 0.955 | −3.1 |
  | random_grid | 0.800 | 0.796 | 0.882 | **−8.2** |
  | long_stair_course | 0.572 | 0.575 | 0.597 | −2.6 |
  | long_slope_course | 0.691 | 0.684 | 0.687 | +0.4 |

  ### 行为代理

  | 指标 | R4b | R4 | D0R0 |
  |---|---:|---:|---:|
  | unsupported_touchdown | 0.368 | 0.363 | 0.286 |
  | stance / TD support | 0.772 / 0.632 | 0.777 / 0.637 | 0.813 / 0.714 |
  | clearance / severe | 0.319 / 0.103 | 0.339 / 0.109 | 0.308 / 0.094 |
  | swing_collision_count | 1.36 | 1.32 | 1.26 |
  | anchor_xy_rmse | 0.609 | 0.645 | **0.490** |
  | cross_track | 0.387 | 0.393 | 0.337 |

  ### 结论

  1. **R4b 与 R4 几乎贴着**（overall +1.4 pp，楼梯/rough 略好），未改变失败形态：
     `bad_orientation` 偏高、支撑偏弱、`anchor_xy_rmse` 显著大于 D0R0。
  2. **仍明显不如 D0R0**（−4.7 pp；inverse stairs / random_grid / rough 缺口 6–9 pp）。
     更强 rate/velocity preservation、`flat_id=0.05`、1–3 s push **没有**换来
     追上历史强基线。
  3. R4 / R4b HardPair 线均可停作主基线；后续验收优先同 `v8n8` 重评 D0R0 / 其它候选。

  ## 2026-09-29：长条 terrain 训练结论与停训决定

  **已精确停止的 D2b（含 long-stair / long-slope bank）训练会话：**

  - `pecp_postrack_d2bv8_r5_nohardpair_flatid05_fsqpred_g0`
  - `pecp_postrack_d2bv8_r5_nohardpair_flatid05_g3`
  - `pecp_postrack_d2bv8_r5b_global_nohardpair_flatid05_g2`
  - `pecp_postrack_d2bv8_r5b_global_nohardpair_noflat_g1`

  保留的方格地形对照为 D2c（无 long bank）：GPU4 的 R5-D2c 和 GPU5 的 R0-D2c。
  测评会话不属于本次停训范围。

  ### 结论

  从未接受 long terrain 训练的历史 **D0R0**，在 long-terrain eval 上并不比专门
  加入 long terrain 的 **R4+D2b** 差，且多个关键代理指标更好。当前已记录的
  v8 eval 粗对比中，D0R0 相对 R4 的 `long_stair_course` success 为
  **0.597 vs 0.575**，`long_slope_course` 为 **0.687 vs 0.684**；同时 D0R0 的
  stance/TD support（0.813/0.714 vs 0.777/0.637）、unsupported touchdown
  （0.286 vs 0.363）和 anchor-XY RMSE（0.490 vs 0.645）也更好。

  这已构成较强信号：**long terrain 至少没有带来预期的正迁移，反而很可能引入了
  训练干扰。** 当前优先回到 square-only（D2c）受控对照，先确认 reward、tracking
  与 motion-distribution 本身的改动能否改善稳定性和进度；在没有明确增益证据前，
  不再将 long terrain 作为主训练分布的一部分。

  **统计边界**：该 D0R0 对照使用 v8 full schedule，而 R4 使用 v8n8 子集，因此不能
  将上述数值解读为严格配对的因果效应；但它足以否定“加入 long terrain 已经产生明显
  泛化收益”的假设。后续若重新评估 long terrain，只接受同一 motion schedule、同一
  checkpoint 选择规则下的配对比较。

  ## 2026-09-29：FootQ — dual foot-XY CrossAttn Q（源码落地）

  Intent CrossAttn 升级（**只改 Q / token PE**；trunk / SONIC / SpatialCNN 不动）：

  - `cross_attn_query=foot_xy_dual`：左右脚各一个 query；共享
    `foot_query_encoder`（T·5 → 128 → 64）+ `e_L/e_R`；K/V = terrain tokens
    `(B,16,64)`；`ctx = w_L ctx_L + w_R ctx_R`（小门控）再 `Linear→embed_dim` 进原 trunk。
  - Foot query 特征：obs 组 `foot_xy_scanner` 每帧
    `[Lx,Ly,Rx,Ry,v_x,v_y,ω_z]`（T·7）；adaptor 建双 query
    `[x_f,y_f,v_x,v_y,ω_z]_{t-T:t}`（T·5），**左右脚共享同一段 base motion**。
    Foot XY / token PE：统一 **robot/torso yaw 系**（origin = torso XY；
    默认 HM 覆盖约 `x∈[-0.50,1.0]`、`y∈[-0.75,0.75]`，因 scanner offset +0.25）。
    网络内用 `(xy − (0.25,0)) / 0.75` 中心归一化与栅格对齐；base
    `(v_x,v_y,ω_z)` 为 root body 系原始量。hist T=10。
  - Terrain token PE：16×16 上固定 `PE(x_robot,y_robot)`（`xy_pe_proj`）；
    depth 等非 scanner 网格仍用 learned `pos_embed`。
  - Gym：`…-PosTrack-R5-D2c-FootQ` → `R5FootQRunnerCfg`（R5 奖励 + D2c square）。
  - 单测：`tests/test_intent_adaptor_foot_xy_dual.py`（与 spatial/a_hist 等共 22 passed）。

  ## 2026-09-29：Path-progress termination 默认开启 + R5×D2c 对照（GPU2）

  基类 `PerceptiveSonicTerminationsCfg.persistent_path_no_progress` 由 `None` 改为
  默认 `DoneTerm(PersistentPathNoProgress)`：滑动窗 ρ=`D_robot/D_ref`，默认
  `window=2s`、`ρ<0.20`、`persist=0.75s`、`min_D_ref=0.20m`。关闭：
  `env.terminations.persistent_path_no_progress=null`。

  | | G4（对照，已在训） | G2（本条） |
  |---|---|---|
  | task | `…-PosTrack-R5-D2c` | 同 |
  | motion / terrain | v8/train · square-only D2c | 同 |
  | Hydra | `trunk=h_ctx_a_proprio` · `a_hist=1` · load=2048 · no adaptive · no cache | 同 |
  | `flat_identity_coef` | 0.05（R5 agent） | 同 |
  | `persistent_path_no_progress` | **关**（旧进程合同） | **开**（基类默认） |
  | session / run | `pecp_postrack_d2cv8_r5_square_nohp_g4` | `pecp_postrack_d2cv8_r5_square_pathprog_g2` / `…_pathprog_scratch_g2` |

  **2026-09-29 停 G2 pathprog0.20**：TB 该终止 env 占比≈0.01，几乎不起作用；末约 it 661 / `model_500`。
  保留 G1 `pathprog045`（ProprioQ）；GPU2 改挂 **FootQ×pathprog045** 作网络对照。

  ## 2026-09-29：FootQ × pathprog ρ<0.45（GPU2，对照 G1）

  | | G1（保留） | G2（本条） |
  |---|---|---|
  | task | `…-PosTrack-R5-D2c`（ProprioQ） | `…-PosTrack-R5-D2c-FootQ` |
  | `cross_attn_query` | `proprio_only`（默认） | `foot_xy_dual` |
  | pathprog | `window_progress_threshold=0.45` | 同 |
  | R5 / D2c / motion / Hydra | v8 square · `trunk=h_ctx_a_proprio` · `a_hist=1` · load=2048 | 同 |
  | session / run | `…_pathprog045_g1` | `pecp_postrack_d2cv8_r5_footq_pathprog045_g2` / `…_footq_…_pathprog045_scratch_g2` |

  ## 2026-09-30：停旧 FootQ（G2/G3）— 缺 base 速度信息，清 ckpt 待重训

  **观察（对照 ProprioQ）**：早中期、尚未收敛时，FootQ 的 `bad_orientation`、
  `foot_slip` 等稳定性项明显好于 ProprioQ；中后期收敛后两项与 ProprioQ
  **各项指标紧贴，无明显优势**。

  **排查结论**：当时 FootQ query 仅有脚 XY hist（T·2），**缺少基座运动速度**
  （`base_lin_vel_xy` + `ang_vel_z`）这一关键信息，应补上后再比。

  **处置（2026-09-30）**：
  - 停 `pecp_postrack_d2cv8_r5_footq_pathprog045_g2`（~it 9980）与
    `pecp_postrack_d2cv8_r5_footq_square_g3`（~it 11000）
  - 两 run 日志目录内 **全部 `model_*.pt` 已删除**（TB / params 保留）
  - G1 ProprioQ `pathprog045` **未停**
  - 源码侧 FootQ query 已改为 T·5（`[x_f,y_f,v_x,v_y,ω_z]`，左右共享 base）；
    待 scratch 重开后再做对照

  ```bash
  tmux -S /tmp/tmux-2036/default new-session -d -s pecp_postrack_d2cv8_r5_footq_pathprog045_g2 -c "$PWD" bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=2
  export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R5-D2c-FootQ \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2cv8_r5_footq_square_nohp_flatid05_oldnet_pathprog045_scratch_g2 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    env.terminations.persistent_path_no_progress.params.window_progress_threshold=0.45
  '
  ```

  ## 2026-09-30：R5×D2c vs R5b×D2c — TB `Metrics/motion/error_*` 对照

  严格对照（square-only D2c、v8 catalog-uniform、oldnet、`flat_identity_coef=0.05`、
  无 HardPair、无 anchor-XY drift kill）。唯一目标函数差：R5 = relative body
  tracking；R5b = ScaleBFM global body tracking（见 2026-09-28 R5b 节）。

  | | R5×D2c（G4） | R5b×D2c（G6） |
  |---|---|---|
  | run | `…/2026-09-29_10-59-51_*r5_square_nohp_*scratch_g4` | `…/2026-09-29_11-47-28_*r5b_global_square_nohp_*scratch_g6` |
  | TB CSV | `tb_export/tb_scalars_stride10_trainstep.csv`（0..12150） | 同路径约定（0..11690） |
  | 重叠区间 | 0..11690（stride=10；横轴按 `Curriculum/terrain_levels`） | 同 |

  **公平性**：late（9k–end）`Curriculum/terrain_levels≈7.38`（两边）、
  `Train/mean_episode_length≈300` — 课程与存活长度对齐，可比。

  含 `"error"` 的 scalar **两边各 10 个、集合相同**，全是
  `Metrics/motion/error_*`（越低越好）。无 `Episode_Reward/*error*` 标签。

  ### late（9k–end）窗均值

  | 指标 | r5 | r5b | Δ% (r5b−r5)/r5 | 更好 |
  |---|---:|---:|---:|:---:|
  | **anchor_pos** | 1.150 | 1.048 | **−8.9%** | **r5b** |
  | **joint_pos** | 0.154 | 0.145 | **−5.9%** | **r5b** |
  | **body_rot** | 0.291 | 0.283 | **−3.0%** | **r5b** |
  | anchor_lin_vel | 0.514 | 0.508 | −1.2% | r5b |
  | body_lin_vel | 0.617 | 0.610 | −1.2% | r5b |
  | **body_pos** | 0.284 | 0.301 | **+5.8%** | **r5** |
  | **anchor_ang_vel** | 1.232 | 1.291 | **+4.8%** | **r5** |
  | anchor_rot | 0.151 | 0.155 | +2.4% | r5 |
  | body_ang_vel | 1.802 | 1.819 | +0.9% | r5 |
  | joint_vel | 1.078 | 1.088 | +0.9% | r5 |

  10 项 **r5b 赢 5 / r5 赢 5**；相对差均值约 **−0.5%**、中位数 **+0.9%** →
  **整体打平**。tail（末 500 step）同结论（r5 5 / r5b 4 / tie 1）。
  单点 last-step 噪声大，不作判决。

  ### 解读

  - **R5b（global）**：明显压低 **anchor 位移** 与 **关节位置** 误差；body 旋转略好。
    与去掉 standalone anchor XY、改用 global body tracking 的设计方向一致。
  - **R5（relative）**：更好的是 **body_pos** 与 **角速度/朝向**
    （`anchor_ang_vel` / `anchor_rot`）。换成 global 后整段 body 位置误差略差。
  - `Episode_Reward` 中 track 相关项（lower/upper EE、`track_sonic_anchor_rel_z`）
    late 段基本贴平，**看不出哪边 reward 曲线整体更强**。

  ### 结论（TB only，R5 vs R5b）

  在 `error_*` 上 **没有一边整体更好**：R5b 赢路径/关节位置，R5 赢 body 位置与
  姿态角速度。若主 KPI 是跟住参考 XY/关节 → 略偏 R5b；若看整段 body 位姿保真 →
  略偏 R5。**部署/停训需同一 `v8n8` 分桶 eval**，不能单靠这些 TB error 判胜负。

  ### 三训练横评：加入 R0×D2c（G5）

  同日导出 R0 TB（stride=10）：

  | | R0×D2c（G5） |
  |---|---|
  | run | `…/2026-09-29_11-32-41_*r0_square_nohp_*scratch_g5` |
  | TB CSV | `tb_export/tb_scalars_stride10_trainstep.csv`（0..12240） |
  | 与上两跑重叠 | 0..11690 |

  **合同差（相对 R5/R5b×D2c）**：reward = 09-15 R0 目标（非 R5/R5b body
  tracking）；`flat_identity_coef=0.03`（R5/R5b 为 **0.05**）；其余 D2c /
  v8 catalog-uniform / oldnet / 无 HP / 无 XY-drift kill 对齐。故与 R5/R5b
  是 **近严格** 对照（flat-id 差 0.02），解读时保留该缝。

  **公平性（late 9k–end）**：`terrain_levels≈7.37–7.38`，episode length≈300–304
  — 三跑课程与存活对齐。

  #### late（9k–11690）`error_*` 三列

  | 指标 | r0 | r5 | r5b | 最好 | r5 vs r0 | r5b vs r0 |
  |---|---:|---:|---:|:---:|---:|---:|
  | anchor_ang_vel | **1.131** | 1.232 | 1.291 | **r0** | +9.0% | +14.2% |
  | anchor_lin_vel | **0.455** | 0.514 | 0.508 | **r0** | +13.1% | +11.7% |
  | anchor_pos | **1.005** | 1.150 | 1.048 | **r0** | +14.4% | +4.2% |
  | anchor_rot | **0.139** | 0.151 | 0.155 | **r0** | +9.3% | +11.9% |
  | body_ang_vel | **1.652** | 1.802 | 1.819 | **r0** | +9.1% | +10.1% |
  | body_lin_vel | **0.546** | 0.617 | 0.610 | **r0** | +13.0% | +11.7% |
  | body_pos | 0.305 | **0.284** | 0.301 | **r5** | −6.9% | −1.5% |
  | body_rot | **0.283** | 0.291 | **0.283** | tie r0/r5b | +3.1% | ~0 |
  | joint_pos | 0.155 | 0.154 | **0.145** | **r5b** | −0.3% | −6.2% |
  | joint_vel | **1.010** | 1.078 | 1.088 | **r0** | +6.8% | +7.7% |

  - 严格最优计数（无并列）：**r0 = 7，r5 = 1（body_pos），r5b = 1（joint_pos）**
  - 相对 r0 的平均误差：r5 **+7.0%**、r5b **+6.4%**（中位约 +9–10%）
  - early / mid / tail 窗最优计数同样 **r0 主导**（early 9、mid 8、tail 7）

  #### 三训练结论（TB error）

  1. **R0×D2c 在 tracking error 上全面优于 R5 / R5b×D2c**（10 项里 7 项最低；
     平均误差低约 6–7%）。R5 系 reward 改动在本 D2c 受控设定下 **尚未换来
     更紧的 motion error**，反而整体变松。
  2. R5 相对 R0 唯一清晰优势：**body_pos**（−6.9%）；R5b 唯一清晰优势：
     **joint_pos**（−6.2%）。R5 vs R5b 仍是上节「打平、轴分工」结论。
  3. 当前 TB 证据：**D2c 上优先保留 / 深挖 R0 基线**；R5/R5b 需靠分桶 success /
     难地形 KPI 证明「error 略松但闭环更好」，否则不宜凭设计叙事继续压过 R0。
  4. 注意 `flat_id` 0.03 vs 0.05 缝；若要完全钉死因果，可补一条 R0×`flat_id=0.05`
     或 R5×`flat_id=0.03` 的单变量对照。

  ## 2026-09-30：停 R5 系训练；后续实验默认 R0×D2c

  依据上节 TB `error_*` 三训练横评（R0 在 10 项中 7 项最优，R5/R5b 平均误差
  相对 R0 约 +6–7%），**停止当前全部 R5 系 PosTrack 训练**，把算力与后续默认
  合同收回到 R0×D2c。

  | session | run | 停时末 ckpt | 处置 |
  |---|---|---|---|
  | `pecp_postrack_d2cv8_r5_square_pathprog045_g1` | `…16-02-27_*pathprog045_*g1` | `model_9500` | **kill** tmux |
  | `pecp_postrack_d2cv8_r5_square_nohp_g4` | `…10-59-51_*r5_square_*g4` | `model_12249` | **kill** tmux |
  | `pecp_postrack_d2cv8_r5b_global_square_nohp_g6` | `…11-47-28_*r5b_global_*g6` | `model_11749` | **kill** tmux |
  | `pecp_postrack_d2cv8_r0_square_nohp_g5` | `…11-32-41_*r0_square_*g5` | `model_12249`（续训） | **保留** |

  ckpt / TB / params **未删**（便于日后分桶复核）；不再为 R5/R5b 续烧墙钟，除非
  有明确分桶 KPI 证明「error 略松但闭环更好」。

  **后续默认起训合同**（直至日志另有声明）：

  - task：`Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c`
  - motion：v8/train · catalog-uniform；terrain：**square-only D2c**（无 long bank）
  - 网络/PPO：oldnet；`trunk=h_ctx_a_proprio`；`a_hist=1`；`flat_identity` 跟 R0 agent 默认
  - R5 / R5b / FootQ-on-R5 仅作显式消融，**不要**再当默认主线
  - TB 结论摘要：**R0×D2c 相对 R5 / R5b×D2c 在 `Metrics/motion/error_*` 上全面领先**
    （10 项 7 最优；平均误差约低 6–7%）

  ## 2026-09-30：FootQ×R0×D2c 重开（T·5 query；±pathprog ρ<0.50）

  旧 R5-FootQ（仅 foot XY，缺 base 速度）已停并清 ckpt。源码 query 已补
  `[x_f,y_f,v_x,v_y,ω_z]`（T·5）；奖励/PPO 改挂 **R0**（依据上节 R0≫R5/R5b）。

  - Gym：`…-PosTrack-R0-D2c-FootQ` → `R0D2cEnvCfg` + `R0FootQRunnerCfg`
    （`cross_attn_query=foot_xy_dual`；`flat_identity_coef=0.03`；variance gate）
  - 其余 Hydra 对齐停掉的 R5-FootQ / 现行 G5 R0：`trunk=h_ctx_a_proprio` ·
    `a_hist=1` · load=2048 · no adaptive · no cache · v8/train · square D2c

  | | G2（无 pathprog） | G3（有 pathprog） |
  |---|---|---|
  | task | `…-PosTrack-R0-D2c-FootQ` | 同 |
  | `persistent_path_no_progress` | **关**（`=null`） | **开**；`window_progress_threshold=0.50` |
  | session | `pecp_postrack_d2cv8_r0_footq_square_g2` | `pecp_postrack_d2cv8_r0_footq_pathprog050_g3` |
  | run | `…_r0_footq_…_scratch_g2` | `…_r0_footq_…_pathprog050_scratch_g3` |
  | GPU | 2 | 3 |
  | launch | `logs/launch/pecp_postrack_d2cv8_r0_footq_square_g2_*.log` | `…_pathprog050_g3_20260930_102213.log` |
  | dump | `cross_attn_query=foot_xy_dual`；`foot_xy_scanner` (10,7) | 同；pathprog ρ=0.5 已写入 env.yaml |

  对照基线：G5 ProprioQ×R0（`…11-32-41_*r0_square_*g5`，无 FootQ / 无 pathprog）。
  2026-09-30 补 G4 ProprioQ×pathprog050，与 G5 / G3 形成 2×2（Q 类型 × pathprog）。

  ## 2026-09-30：无名 PosTrack 基 cfg / agent 对齐 R0（level deadzone + HM variance）

  源码默认（不影响已在训进程；需新起训才吃到）：

  - `…PosTrackRewardsCfg.lower_{pos,ori}`：`*_lower_level_deadzone`
    （`δ` 随 `terrain_levels`），参数同 R0（pos `dead_lo/hi=0.02/0.10`，
    ori `0.10/0.30`）
  - `…PosTrackPPOCfg.flat_identity_gate_mode`：`variance`（完整 1.5×1.5 HM
    Var < `1e-4`）；`flat_local_*` 仅 local_dh* 模式使用
  - **R2→R5 消融不变**：`R2RewardsCfg` 仍钉 local-Δh lower；`R2PPOCfg` 显式
    `flat_identity_gate_mode=local_dh_binary` + R2 crop

  ## 2026-09-30：ProprioQ×R0×pathprog ρ<0.50（GPU4）

  与 G5 同 task / 奖励 / Hydra，仅开 pathprog；与 G3 同 pathprog ρ=0.50，仅 Q 为 ProprioQ。

  | | G5（基线） | G4（本条） | G3（FootQ 对照） |
  |---|---|---|---|
  | task | `…-PosTrack-R0-D2c` | 同 | `…-R0-D2c-FootQ` |
  | `cross_attn_query` | `proprio_only` | 同 | `foot_xy_dual` |
  | pathprog | **关** | **开** ρ<0.50 | **开** ρ<0.50 |
  | session / GPU | `…_r0_square_nohp_g5` / 5 | `pecp_postrack_d2cv8_r0_pathprog050_g4` / 4 | `…_r0_footq_pathprog050_g3` / 3 |
  | run | `…11-32-41_*r0_square_*g5` | `…10-33-26_*r0_square_*pathprog050_*g4` | `…10-22-30_*r0_footq_*pathprog050_*g3` |
  | dump | — | `proprio_only`；`window_progress_threshold=0.5`；iter≥0 | 见上节 |

  ```bash
  tmux -S /tmp/tmux-2036/default new-session -d -s pecp_postrack_d2cv8_r0_pathprog050_g4 -c "$PWD" bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=4
  export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2cv8_r0_square_nohp_flatid03_oldnet_pathprog050_scratch_g4 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    env.terminations.persistent_path_no_progress.params.window_progress_threshold=0.50
  '
  ```

  ```bash
  tmux -S /tmp/tmux-2036/default new-session -d -s pecp_postrack_d2cv8_r0_footq_square_g2 -c "$PWD" bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=2
  export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2cv8_r0_footq_square_nohp_flatid03_oldnet_scratch_g2 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    env.terminations.persistent_path_no_progress=null
  '
  ```

  ```bash
  tmux -S /tmp/tmux-2036/default new-session -d -s pecp_postrack_d2cv8_r0_footq_pathprog050_g3 -c "$PWD" bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=3
  export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v8/train
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2cv8_r0_footq_square_nohp_flatid03_oldnet_pathprog050_scratch_g3 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    env.terminations.persistent_path_no_progress.params.window_progress_threshold=0.50
  '
  ```


  ## 2026-09-30：v9 motion lib 长训（ProprioQ×R0 / FootQ×R0，无 pathprog）

  在 v8 对照跑已齐的前提下，用 **同一 R0×D2c / square / oldnet / flatid03** 合同切到
  **v9/train**（G1 encoder，非 mixed）。单变量：**仅换 `PERCEPTIVE_SONIC_MOTION_LIBS`**；
  两边都显式 `env.terminations.persistent_path_no_progress=null`（R0-D2c 默认挂该
  term；首轮 G6 `13-46-08` 未 null → TB 仍见 pathprog → **作废重开**）。

  | | v8 对照 | v9 本条 |
  |---|---|---|
  | **ProprioQ×R0** | G5 `…11-32-41_*d2cv8_*r0_square_*g5`（v8；无 pathprog 覆写） | **G6** `…13-54-09_*d2cv9_*r0_square_*scratch_g6` |
  | **FootQ×R0** | G2 `…10-25-04_*d2cv8_*footq_*scratch_g2`（已 `=null`） | **G1** `…13-54-09_*d2cv9_*footq_*scratch_g1` |
  | motion | `…_v8/train` | **`…_v9/train`**（catalog=18562；AMASS G1 增量，无 SMPL 路由） |
  | encoder | G1 | G1（`PERCEPTIVE_SONIC_MOTION_ENCODER=g1`；不设 `SMPL_MOTION_LIBS`） |
  | pathprog | G5 默认开但本对照要求关；G2=`null` | **两边均 `=null`**（Active Termination 仅 4 项；launch 中 `persistent_path_no_progress` 命中 0） |
  | terrain / Hydra | square D2c；`trunk=h_ctx_a_proprio`；`a_hist=1`；2048；no adaptive；no cache | **同** |
  | 前次作废 | — | `…13-46-08_*d2cv9_*scratch_g6`（未 null） |

  起训核对（2026-09-30 ~14:30）：两路均过 iter 0+；末见 ckpt `model_249.pt`；
  launch 日志约 iter **330 / 359**；GPU6≈22 GiB、GPU1≈20 GiB。v9 mixed smoke
  （`…13-34-16_*pathprog050_mixed_smoke30_g6`，已停@~24）不计入本对照。

  ```bash
  # GPU6 · ProprioQ×R0×v9×square · pathprog=null
  # tmux: pecp_postrack_d2cv9_r0_square_nohp_g6
  # launch: logs/launch/pecp_postrack_d2cv9_r0_square_nohp_g6_20260930_135350.log
  tmux new-session -d -s pecp_postrack_d2cv9_r0_square_nohp_g6 -c "$PWD" bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=6
  export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
  unset PERCEPTIVE_SONIC_SMPL_MOTION_LIBS
  export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2cv9_r0_square_nohp_flatid03_oldnet_scratch_g6 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    env.terminations.persistent_path_no_progress=null
  '
  ```

  ```bash
  # GPU1 · FootQ×R0×v9×square · pathprog=null（对照 v8 FootQ G2）
  # tmux: pecp_postrack_d2cv9_r0_footq_square_g1
  # launch: logs/launch/pecp_postrack_d2cv9_r0_footq_square_g1_20260930_135350.log
  tmux new-session -d -s pecp_postrack_d2cv9_r0_footq_square_g1 -c "$PWD" bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate sonic
  export CUDA_VISIBLE_DEVICES=1
  export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
  unset PERCEPTIVE_SONIC_SMPL_MOTION_LIBS
  export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
  export HYDRA_FULL_ERROR=1
  cd /opt/ci/ws0001/ws_build_0001/oppo_grail
  python -u scripts/rsl_rl/train.py \
    --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ \
    --num_envs=4096 --max_iterations=30000 --headless \
    --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
    --run_name=postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_scratch_g1 \
    --logger=tensorboard \
    agent.policy.trunk_input=h_ctx_a_proprio \
    agent.policy.a_sonic_history_length=1 \
    env.commands.motion.max_num_load_motions=2048 \
    env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
    env.scene.terrain.terrain_generator.use_cache=false \
    env.terminations.persistent_path_no_progress=null
  '
  ```


  ## 2026-09-30：关 family 采样（对齐 D0）并重开 09-30 五路

  **保留不停**：`…11-32-41_*d2cv8_*r0_square_*scratch_g5`（family 仍为
  catalog_uniform；已训很久，不重启）。

  **已停并重开**（Hydra `env.commands.motion.motion_family_sampling=null`，其余
  合同不变；对齐 `12-05-34` D0 的 `motion_family_sampling: null`）：

  | GPU | session | 新 run（摘要） | motion |
  |---|---|---|---|
  | 2 | `…_footq_square_g2` | `…14-58-29_*d2cv8_*footq_*scratch_g2` | v8 |
  | 3 | `…_footq_pathprog050_g3` | `…14-58-30_*d2cv8_*footq_*pathprog050_*g3` | v8 |
  | 4 | `…_pathprog050_g4` | `…14-58-29_*d2cv8_*pathprog050_*g4` | v8 |
  | 1 | `…_footq_square_g1` | `…14-58-27_*d2cv9_*footq_*scratch_g1` | v9 |
  | 6 | `…_square_nohp_g6` | `…15-00-59_*d2cv9_*r0_square_*scratch_g6`（首启 USD 撞车后单卡重开） | v9 |

  dump 核：`motion_family_sampling: null`。G6 首轮与四路并行起 Isaac 触发
  `No contact sensors…Robot` → kill 后单独重开。

  ## 2026-09-30：GPU7 = G5×fam=null 对照；源码默认 family→null

  **GPU7 对照**（与 `…11-32-41_*scratch_g5` 对齐；关 family + 关 pathprog）：

  - tmux `pecp_postrack_d2cv8_r0_square_nohp_nofam_g7` / GPU7
  - run `postrack_d2cv8_r0_square_nohp_flatid03_oldnet_nofam_scratch_g7`
  - Hydra：`motion_family_sampling=null`；`persistent_path_no_progress=null`
  - 作废：`…fam_scratch_g7`；`…15-10-32_*nofam_*`（误开 pathprog ρ&lt;0.20）
  - launch：`logs/launch/pecp_postrack_d2cv8_r0_square_nohp_nofam_g7_20260930_152313.log`

  **源码默认**（起训后改，不影响已起进程）：
  `motion_family_sampling=None` 于 TrackingCommand / PosTrack `__post_init__` /
  D2b·D2c helpers（null 时 no-op）/ KB base / Student PosTrack。HardPair 变体仍显式开。

  ## 2026-09-30：D0R0 对齐与 09-30 干净对照（定稿）

  **参照基线（D0R0）**：
  `…/2026-09-15_12-05-34_r3a_postrack_v6_flat10_nogaps_resrate3_uns5_contactsoft_uwmag01_scratch_30k`
  （v6/train · square PECP · ProprioQ · 无 pathprog · `family=null` ·
  `residual_rate_low_ref_vel_xy.max_ref_lin_vel_xy=0.18`）。

  **09-30 单 rank 干净矩阵（历史快照）**（均 `motion_family_sampling=null`；按各 run
  `params/env.yaml`+`agent.yaml` 快照审计）。2026-09-30 晚间已暂停该批单 rank
  训练；核心的 v8 ProprioQ、v9 ProprioQ、v9 FootQ 三臂由下节双 rank 接替——**但接替的
  dist2 三组误挂了默认 pathprog ρ&lt;0.20**（见下节；不停训），**不能**再当作本表
  `pathprog=null` 干净臂续训。其余矩阵臂待决定是否重启：

  | GPU | run（摘要） | lib | Q | pathprog | 角色 |
  |---|---|---|---|---|---|
  | 7 | `…15-23-31_*d2cv8_*nofam_*g7` | v8 | ProprioQ | `null` | **主对照**≈D0 合同（见下表） |
  | 2 | `…14-58-29_*d2cv8_*footq_*g2` | v8 | FootQ | `null` | FootQ vs G7 |
  | 4 | `…14-58-29_*d2cv8_*pathprog050_*g4` | v8 | ProprioQ | ρ&lt;0.50 | pathprog vs G7 |
  | 3 | `…14-58-30_*d2cv8_*footq_*pathprog050_*g3` | v8 | FootQ | ρ&lt;0.50 | FootQ×pathprog |
  | 6 | `…15-00-59_*d2cv9_*r0_square_*g6` | v9 | ProprioQ | `null` | v9 vs G7（lib） |
  | 1 | `…14-58-27_*d2cv9_*footq_*g1` | v9 | FootQ | `null` | v9×FootQ vs G2/G6 |

  **旁路（非本矩阵）**：`…11-32-41_*scratch_g5` 保留不停——同 R0×D2c×v8×ProprioQ，但
  **family=catalog_uniform**（与 D0/`fam=null` 不同）；不纳入「干净对照」。

  ### 相对 D0：故意差异（本矩阵的实验轴）

  | 轴 | D0R0 | 09-30 矩阵 |
  |---|---|---|
  | **motion lib** | v6/train | v8 或 v9（上表） |
  | **CrossAttn Q** | `proprio_only` | ProprioQ 同 D0；FootQ=`foot_xy_dual`（T·5+base vx/vy/ωz） |
  | **pathprog term** | 无（dump 无键） | `null` 或 ρ&lt;0.50（上表） |
  | **resrate 门** | `max_ref_lin_vel_xy=**0.18**` | R0-D2c 默认 **`0.10`**（`residual_rate_low_ref_vel_xy`；低速参考帧才罚 ‖Δa_t−Δa_{t−1}‖²） |

  ### 相对 D0：已对齐（快照核）

  - **地形**：square-only PECP `12×33`、flat 10%、七类 sub_terrains、材质/spacing——与 D0 **一致**
  - **family**：矩阵全员 `null`（clip-uniform；对齐 D0；≠ G5 catalog_uniform）
  - **reward 权重 / PPO / oldnet**：`trunk=h_ctx_a_proprio`、`ahist=1`、GroupedGAE、entropy 等与 D0 **一致**
  - **RSI / episode**：`rebase_rsi_xy=true`、`episode_length_s=20`、`terminate_on_motion_complete=true`
  - **lower tracking**：现名 `*_lower_level_deadzone`（curriculum row）。D0 dump 写的是当时的
    `*_lower_deadzone`——**09-15 尚无 local-Δh 代码**（Δh 软门 09-20 才上）；其后把历史
    level 门改名为 `level_deadzone`，把 `lower_deadzone` 留给 local-Δh。故矩阵用
    `level_deadzone` **语义 ≡ D0**，不是 Δh

  ### 相对 D0：接受的合同差（非本矩阵轴，不重开）

  - **`sample_start_with_episode_horizon`**：D0=`false`（整段 frame-0）；矩阵=`true`
    （09-22 合同：长 clip `t0∼U(0,T−20s)` 再播 20 s）。已确认接受，不作为脏变量处理
  - dump 中 ProprioQ run 也序列化了 `foot_*` obs 组；**policy/critic 项与 D0 同名同 func**，
    ProprioQ 不吃 FootQ query——不影响本矩阵解读

  **用途**：本批可作为 **motion lib（v8↔v9） / FootQ↔ProprioQ / pathprog on↔off**
  的干净对照；读 TB/eval 时把 resrate 0.10（vs D0 0.18）与 horizon=true 记为共享背景，
  勿归因到单一消融轴。

  ## 2026-09-30：R0×D2c 双 rank（2×4096）首轮尝试与 clean replacement

  单 rank 吞吐与每-motion 覆盖不足，且此前 09-30 的其它消融臂已经暂停。因此仅把
  无 HardPair、无 family sampler 的三条主对照切换为 DDP 双 rank。每一 rank 拥有独立
  Isaac scene（4096 env）与独立的 catalog shard，
  PPO actor/critic 梯度同步；故每 iteration 的全局 rollout 是 **8192 env × 24 step**。

  | pair / tmux | 现 run（resume249） | 父 scratch | lib / Q |
  |---|---|---|---|
  | GPU0,1 / `pecp_postrack_d2cv8_r0_square_dist2_g0g1` | `…/2026-09-30_21-04-54_*d2cv8_*nofam_*resume249_dist2_g0g1` | `…20-14-50_*scratch_dist2_g0g1` | v8 / ProprioQ |
  | GPU2,3 / `pecp_postrack_d2cv9_r0_square_dist2_g2g3` | `…/2026-09-30_21-12-53_*d2cv9_*resume249_dist2_g2g3` | `…20-15-16_*scratch_dist2_g2g3` | v9 / ProprioQ |
  | GPU4,6 / `pecp_postrack_d2cv9_r0_footq_square_dist2_g4g6` | `…/2026-09-30_21-20-54_*d2cv9_*footq_*resume249_dist2_g4g6` | `…20-15-38_*scratch_dist2_g4g6` | v9 / FootQ |

  **合同（已核对 dump）**：R0-D2c square、oldnet（`h_ctx_a_proprio`，`a_hist=1`）、
  flat identity `0.03`、`motion_family_sampling=null`、hard-pair off、RSI XY rebase、
  随机 20 s episode horizon、`max_num_load_motions=2048`/rank、`motion_resample_interval=250`、
  50k max iter；`torch.distributed.run --nproc_per_node=2` + `--distributed_motion_shard`。

  **pathprog（重要，勿误读为干净矩阵）**：三组 **均未** 传
  `env.terminations.persistent_path_no_progress=null`，因此挂的是 R0-D2c **源码默认**
  pathprog（ρ&lt;0.20），**不是** pathprog=null，也 **不是** pathprog050（ρ&lt;0.50）。
  意图上本批主臂本可不挂；用户确认 **带了就带了、不停训**。六份 dump
  （三父 scratch + 三 resume249）一致：

  ```text
  terminations.persistent_path_no_progress:
    window_seconds: 2.0
    window_progress_threshold: 0.20   # ρ = D_robot / D_ref；持续低于则 kill
    persistence_seconds: 0.75
    min_window_reference_displacement: 0.20
    time_out: false
  ```

  读 TB/eval 时：相对 D0（无 pathprog）或多出默认 pathprog 终止；相对
  `…pathprog050_*` 臂则门槛更松（0.20 vs 0.50）。勿把本三组写进「pathprog=null 干净对照」。

  **已删除且不再参考的单 rank logs**（用户明确作废）：

  - `…/2026-09-30_16-52-32_postrack_d2cv8_r0_square_nohp_flatid03_oldnet_nofam_50k_scratch_g7`
  - `…/2026-09-30_16-52-17_postrack_d2cv9_r0_square_nohp_flatid03_oldnet_50k_scratch_g6`
  - `…/2026-09-30_16-51-13_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_50k_scratch_g1`

  首次三组同时换批时因启动过密而在首个 reload 附近退出；该失败不纳入训练比较。之后按约
  8 分钟错开启动，并从各自首个完整 `model_249.pt` 恢复（控制台计数因此为
  `250…50249`，而非新的 `0…50000`）。三组均已越过第一次 250-iter reload。无需将已删除的
  单 rank TB/checkpoint 与这些分布式 run 混合比较。

  另：起训 CLI 亦未显式关
  `env.commands.motion.motion_lib_cfg.adaptive_sampling.enable`；dump 里
  `adaptive_sampling.enable: true`（与部分「干净矩阵」单卡臂的 `=false` 不同）。本条仅记账，
  不停训。

  ### Clean replacement（唯一有效的双 rank 主对照）

  上述 `20-14/15` 父 scratch 与 `21-04/12/20` resume249 三组均有两个污染因素：
  `adaptive_sampling.enable=true` 与默认 `persistent_path_no_progress`。随后用户要求停止，
  对应六个错误训练日志目录已删除，
  **不再读取其 TB / checkpoint 作任何对照结论**。

  源码修正：`apply_d2c_distribution()` 现强制
  `motion_family_sampling=None`、`motion_lib_cfg.adaptive_sampling.enable=False`；
  基础 `PerceptiveSonicTerminationsCfg` 的 path-progress termination 恢复为默认 `None`，
  R0-D2c 又显式钉 `None`。聚焦回归 `21 passed`。

  新三条均为从 iter 0 开始的 scratch，按约两分钟错峰启动；CLI 也重复显式传入三项关闭，
  防止将来父类再改时静默漂移：

  | pair / tmux | clean run | lib / Q | 已验收合同 |
  |---|---|---|---|
  | GPU0,1 / `pecp_postrack_d2cv8_r0_square_cleanuniform_dist2_g0g1` | `…/2026-09-30_21-41-30_*d2cv8_*cleanuniform_*scratch_dist2_g0g1` | v8 / ProprioQ | rank shard `7326+7327`；family=null；adaptive=false；pathprog=null |
  | GPU2,3 / `pecp_postrack_d2cv9_r0_square_cleanuniform_dist2_g2g3` | `…/2026-09-30_21-43-20_*d2cv9_*cleanuniform_*scratch_dist2_g2g3` | v9 / ProprioQ | rank shard `9281+9281`；family=null；adaptive=false；pathprog=null |
  | GPU4,6 / `pecp_postrack_d2cv9_r0_footq_square_cleanuniform_dist2_g4g6` | `…/2026-09-30_21-45-50_*d2cv9_*footq_*cleanuniform_*scratch_dist2_g4g6` | v9 / FootQ | rank shard `9281+9281`；family=null；adaptive=false；pathprog=null |

  每组仍是 2 rank × 4096 env（global 8192），2048 loaded motions **per rank**、250 iter
  reload、R0/D2c square、oldnet、flat identity 0.03、HardPair off、RSI rebase 与随机
  20s horizon。新 dump 已验证 `persistent_path_no_progress: null`；Termination Manager 只有
  `time_out`、`motion_time_out`、`anchor_ori`、`bad_orientation` 四项。三条均已通过首轮，
  FootQ 也已进入正常 iteration；其它 09-30 消融臂继续保持暂停，待本三条完成后再处理。

  ## 2026-10-04：v8n8 四组正式对照（D0-v6-PQ / v8-PQ / v9-PQ / v9-FQ）

  口径：`v8n8_test_unseen_seed42` × `schedule_batches_4096`（6 batch，**n=20,758**）、
  `--modes normal --cross_attn_diag --full_metrics`、`v8/test` motion、family off。
  简称与 ckpt / eval 路径：

  | 简称 | 训练 | ckpt | eval `merged/` |
  |---|---|---|---|
  | **D0-v6-PQ** | `…/2026-09-15_12-05-34_*uwmag01_scratch_30k`（历史 D0R0；v6·ProprioQ） | `@29999`（该次 `v8n8` 合并跑） | `…/evals/cross_attn_v8n8_normal_20260929_154543/merged` |
  | **v8-PQ** | `…/2026-09-30_21-41-30_*d2cv8_*cleanuniform_*g0g1` | `model_48000.pt` | `…/evals/cross_attn_v8n8_normal_20261004_121452/merged` |
  | **v9-PQ** | `…/2026-09-30_21-43-20_*d2cv9_*cleanuniform_*g2g3` | `model_48499.pt` | `…/evals/cross_attn_v8n8_normal_20261004_130453/merged` |
  | **v9-FQ** | `…/2026-09-30_21-45-50_*d2cv9_*footq_*cleanuniform_*g4g6` | `model_49999.pt` | `…/evals/cross_attn_v8n8_normal_20261004_123251/merged` |

  **唯一 eval termination 口径差**：D0-v6-PQ 的 hard fail 仍含
  `persistent_path_no_progress≈1.16%`；其余三组 train/eval 合同 `pathprog=null`，
  hard fail 实质上只有 `bad_orientation`。比 hard-fail 时勿把 D0 的 pathprog 分量当成
  与三组同构的「摔倒率」。

  ### Overall

  | 指标 | D0-v6-PQ | v8-PQ | v9-PQ | v9-FQ |
  |---|---|---|---|---|
  | **Success** | **88.51%** | 84.66% | 85.57% | **86.04%** |
  | Hard fail | 5.68%* | 3.64% | 3.47% | **2.69%** |
  | Progress ratio ↑ | **0.8555** | 0.8259 | **0.8367** | 0.8354 |
  | Progress lag ↓ | **0.2584** | 0.3287 | **0.3086** | 0.3178 |
  | Anchor XY RMSE ↓ | **0.4784** | 0.6735 | **0.6382** | 0.6644 |
  | Cross-track ↓ | **0.3353** | 0.3756 | **0.3748** | 0.3875 |
  | Root linvel err ↓ | **0.4140** | 0.4479 | 0.4358 | **0.4356** |
  | Root angvel err ↓ | 0.9436 | 0.8834 | 0.8832 | **0.8717** |
  | \(\|\Delta a\|\) ↓ | **1.034** | 1.174 | 1.162 | 1.196 |

  \*含 pathprog≈1.16%。整体 success 排名：

  \[
  \boxed{\text{D0-v6-PQ} > \text{v9-FQ} > \text{v9-PQ} > \text{v8-PQ}}
  \]

  v9-FQ 相对 v9-PQ：**Success +0.47 pp，hard fail −0.78 pp**；但 XY RMSE 0.664 vs 0.638，
  progress lag 0.318 vs 0.309（跟踪略松、存活略好）。

  ### Terrain success

  | Terrain | D0-v6-PQ | v8-PQ | v9-PQ | v9-FQ |
  |---|---|---|---|---|
  | discrete obstacles | **96.6%** | 94.8% | 95.6% | 96.3% |
  | flat | 96.6% | 96.6% | 96.7% | **96.8%** |
  | inverse stairs | **85.4%** | 77.9% | 77.4% | 79.3% |
  | **long slope** | 62.2% | 70.1% | 72.3% | **73.1%** |
  | **long stair** | 57.4% | 66.7% | 66.0% | **71.5%** |
  | pyramid stairs | **90.1%** | 79.8% | **80.6%** | 80.4% |
  | random grid | **90.0%** | 81.4% | **83.3%** | 82.7% |
  | random inverse stairs | **88.0%** | 79.5% | 80.3% | **81.4%** |
  | random stairs | **93.8%** | 86.0% | **86.5%** | 85.7% |
  | rough | 92.3% | 89.5% | **93.1%** | 92.1% |
  | rough slope | **96.4%** | 94.8% | **95.3%** | 95.2% |

  最显眼的是 long terrain 序列：long slope **62.2 → 70.1 → 72.3 → 73.1%**；
  long stair **57.4 → 66.7 → 66.0 → 71.5%**。v9-FQ 相对 v9-PQ：long stair **+5.59 pp**，
  long slope **+0.77 pp**。

  ### 主要 Motion Category success

  | Motion | D0-v6-PQ | v8-PQ | v9-PQ | v9-FQ |
  |---|---|---|---|---|
  | injured | **84.6%** | 74.8% | 75.8% | **76.2%** |
  | jog | 90.2% | 90.3% | 91.2% | **91.8%** |
  | other | **93.1%** | 83.0% | 83.9% | **84.2%** |
  | run | 90.4% | 96.3% | 93.3% | **97.8%** |
  | step | **58.1%** | 38.9% | **40.9%** | 40.4% |
  | walk | **87.8%** | 82.3% | 83.1% | **83.5%** |
  | walking | **84.5%** | 82.5% | **84.5%** | 83.5% |
  | skipping | 61.4% | 84.1% | 86.4% | **95.5%** |

  大样本桶里 v9-FQ vs v9-PQ 增量很小（injured +0.35、jog +0.65、walk +0.40、other +0.30 pp）。

  ### 接触 / 足部指标

  | 指标 | D0-v6-PQ | v8-PQ | v9-PQ | v9-FQ |
  |---|---|---|---|---|
  | Stance support ↑ | 0.814 | **0.851** | 0.848 | 0.850 |
  | Touchdown support ↑ | 0.714 | **0.745** | 0.734 | 0.743 |
  | Unsupported TD ↓ | 28.6% | **25.5%** | 26.6% | 25.7% |
  | Clearance violation ↓ | **30.9%** | 38.3% | 38.4% | 40.1% |
  | Severe underclearance ↓ | **9.33%** | 13.31% | 13.38% | 14.23% |
  | Swing collision ↓ | 1.272 | 0.998 | 0.991 | **0.920** |
  | Slip event ↓ | 24.38% | 19.54% | 20.00% | **18.97%** |
  | Peak force ↓ | 1254 | 1105 | 1099 | **1061** |
  | Undesired contact ↓ | 5.65% | **3.70%** | 4.00% | **3.70%** |

  ### 量化结论（本批）

  - **D0-v6-PQ** 仍握 overall success、XY/progress、普通 stairs/grid 最高位（注意 hard-fail
    口径含 pathprog，不可与后三组硬比「摔倒」）。
  - **v9 相对 v8（同 ProprioQ）**：overall success **+0.91 pp**（85.57 vs 84.66）。
  - **v9-FQ 相对 v9-PQ**：overall **+0.47 pp**；hard-fail / long terrain / jog·run 与部分
    接触安全最好；XY/progress 略逊于 v9-PQ。
  - 排名提醒：lib（v6↔v8↔v9）与 Q（ProprioQ↔FootQ）叠在同一表里；把 long-stair 的 FQ
    增益与 overall 仍落后 D0 分开读，勿写成「v9 全面超越 D0」。

  ## 2026-10-04：停 50k 双 rank；后续默认 30k + FootQ

  **停训**：09-30 cleanuniform 三组双 rank（g0g1 / g2g3 / g4g6）用户已全部停止。盘上末
  ckpt 约 `model_49000`（v8-PQ、v9-PQ）与 `model_49999`（v9-FQ）。理由：相对中期
  （~14–16k）与 **30k** 一带，继续拉到 ~50k **看不到明显收益**；`v8n8` 正式测评与上节
  四组分析已够定稿，不必再烧后期墙钟。

  **后续起训默认（政策，2026-10-04 起）**：

  | 项 | 旧默认（09-30 矩阵） | **新默认** |
  |---|---|---|
  | `max_iterations` | 常写 50k（双 rank 长训） | **30000** |
  | CrossAttn query / task | ProprioQ（`…-R0-D2c`） | **FootQ**（`…-R0-D2c-FootQ`） |
  | 其余 R0×D2c 合同 | square / fam=null / adaptive=false / pathprog=null / oldnet / flatid03 / horizon=true | **不变**（除非实验轴显式改） |

  - ProprioQ（`…-R0-D2c`）仍可用于消融对照，**不再**当作新主线默认。
  - 选 ckpt / 停训判断优先看 **≤30k** 的 TB 与同口径 `v8n8`；勿默认「再训到 50k 会涨」。
  - 本条只改实验默认与日志政策；源码 Gym 默认注册若仍挂 ProprioQ，起训命令须显式
    `…-R0-D2c-FootQ` 与 `--max_iterations=30000`（改注册另开任务）。

## 2026-10-07→08：v9 FootQ×PathProg050 的 actor-scale 与 slow 专家

以下四条均从**实际 run 快照**核验，而不是按 session 名推断。共用 Teacher 合同为
R0-D2c / square terrain / `flat_identity=0.03` / FootQ（除 GPU4 的 ProprioQ 对照）/
`persistent_path_no_progress`：2.0 s 窗、progress ratio `<0.50`、持续 0.75 s、参考位移
最小 0.20 m；`adaptive_sampling.enable=false`、`motion_family_sampling=null`、motion reload=250、RSI
XY rebase 与 20 s long-clip horizon 保持训练默认。

| run | 计算与数据 | 网络 | 快照（2026-10-09） | 目的 / 状态 |
|---|---|---|---|---|
| `10-07_00-06-11_*d0align*r0*d2cv6*pathprog050*g4` | GPU4；4096；v6/train；load 2048 | ProprioQ，`[1024,512,512]` | （GPU4 后被 slow-pool 占用） | D0Align/v6 pathprog 单卡对照；非当前主线 |
| `10-07_01-12-21_*d2cv9*actorscale2048_1024_1024*dist2_g2g3` | GPU2,3；2×8192 env / 4096 motion；v9/train | FootQ，Actor-L `[2048,1024,1024]` | **已停** `model_25249`；`22249` 为已测基线，`25249` v8n8 评测中 | **当前综合基线 E**；Student DAgger/PPO 合同源 |
| `10-07_01-13-25_*d2cv9*actorscale4096_…*dist2_g0g5` | GPU0,5；同 Actor-L 规模 | FootQ，Actor-XL | **已停**；`v8n8`@20000＝89.70% | 容量消融：XL 无增益（见下节） |
| `10-08_11-02-13_*slowpool*actorscale2048_1024_1024*scratch_g6` | GPU6；8192；v9 slow-pool 3387；load 4096 | FootQ，Actor-L | **已停** 末 `model_10249` | 低速专家可行性；2026-10-09 腾卡给 Student DAgger |
| `10-09_09-53-06_*slowpool*lowresrate05*scratch_g4` | GPU4；同 slow-pool；`residual_rate` −0.5 | FootQ，Actor-L | **已停** 末 `model_1000` | slow-pool + 弱 residual-rate；同日腾卡停训 |

Actor-L 双 rank 命令显式 `--distributed --distributed_motion_shard`；每 rank motion shard 写入 dump。

## 2026-10-09：v8n8 五组横评 —— Actor-L 双 8192 成为当前综合基线

统一口径：`v8n8_test_unseen_seed42` × `schedule_batches_4096`，normal deterministic mean、
CrossAttn diagnostics、`full_metrics`、v8/test motion、family off；均为 **20,758** 个固定 episode。
正式 CrossAttn eval 均关闭 eval-side `persistent_path_no_progress`，故 pathprog 只代表训练轴。

| 简称 | run / ckpt | 合同摘要 |
|---|---|---|
| A v6-old-PQ | `09-15_12-05-34` @29999 | 历史 v6 ProprioQ |
| B v6-D0-FQ | `10-04_14-20-42` @29999 | D0Align v6 FootQ+pathprog050 |
| C v9-FQ-old | `10-04_14-22-15` @29999 | v9 FootQ dist2，2×4096 env，`[1024,512,512]` |
| D v6-D0-PQ | `10-07_00-06-11` @29999 | D0Align v6 ProprioQ+pathprog050 |
| **E v9-FQ-Actor-L** | `10-07_01-12-21` @**22249** | v9 FootQ dist2，**2×8192 env / 4096 motion shard**，`[2048,1024,1024]` |

### Overall

| 指标 | A | B | C | D | **E** |
|---|---:|---:|---:|---:|---:|
| Success | 88.51% | 90.35% | 89.27% | 90.08% | **91.03%** |
| hard fail | 5.68%* | 4.41% | **3.43%** | 4.47% | 3.54% |
| progress ratio | 0.8555 | 0.8676 | 0.8501 | 0.8627 | **0.8680** |
| anchor XY RMSE | 0.4784 | **0.4603** | 0.5235 | 0.4615 | 0.4626 |
| stance / touchdown support | .814 / .714 | .819 / .694 | .835 / .730 | .821 / .713 | **.850 / .735** |
| unsupported touchdown | 28.62% | 30.64% | 27.00% | 28.70% | **26.50%** |
| swing collision / slip | 1.272 / 24.38% | 1.185 / 23.36% | 1.104 / 21.15% | 1.231 / 23.01% | **0.989 / 19.54%** |

\* A 的 hard fail 仍含约 1.16 pp 的旧 eval-side pathprog，不可作为纯跌倒率横比。

### Terrain success（%）

| Terrain | A | B | C | D | **E** |
|---|---:|---:|---:|---:|---:|
| flat / discrete obstacles | 96.58 / 96.58 | 97.12 / 96.48 | **97.46** / 96.83 | 96.73 / 96.58 | 97.17 / **96.88** |
| rough / rough slope | 92.33 / 96.39 | 93.36 / 96.44 | 93.55 / 96.68 | 93.26 / 96.78 | **94.04 / 96.92** |
| pyramid / inverse stairs | 90.09 / 85.40 | **92.43** / 89.26 | 87.01 / 86.04 | 91.21 / 87.70 | 92.33 / **89.65** |
| random grid | 90.04 | 91.21 | 88.62 | 89.70 | **91.60** |
| random pyramid / inverse | 93.75 / 88.04 | 95.75 / 90.43 | 92.92 / 87.06 | 95.56 / 90.19 | **95.95 / 91.11** |
| long slope / long stair | 62.17 / 57.44 | 67.07 / 61.91 | **70.59 / 67.93** | 68.53 / 64.14 | 70.34 / 65.35 |

E 对 B 在 level 5/8/11 分别 **+0.89 / +1.04 / +1.21 pp**；seen geometry / true OOD random-rise
分别为 **90.42% / 93.53%**，两者均为此表最高。E 的长条能力已明显高于 v6（long slope/stair
对 B +3.27/+3.44 pp），但 C 仍以 70.59/67.93 保留 long-slope/long-stair 的专项最高位。

### Motion success（主要样本桶，%）

| Motion（E 的 n） | A | B | C | D | **E** |
|---|---:|---:|---:|---:|---:|
| jog（9108） | 90.18 | 90.50 | 91.89 | 91.64 | **92.14** |
| walk（7546） | 87.77 | **90.79** | 88.06 | 89.68 | 90.45 |
| injured（1990） | 84.62 | **88.94** | 84.72 | 85.38 | 87.64 |
| other（1339） | 93.13 | **95.22** | 91.78 | 95.07 | 95.00 |
| step（198） | 58.08 | 55.56 | 49.49 | 55.56 | **66.16** |
| run（135） | 90.37 | 91.11 | 94.07 | **97.78** | 97.04 |
| skipping（44） | 61.36 | 84.09 | 86.36 | 79.55 | **90.91** |

小于约 150 episode 的 motion category 只作定性参考。逐 episode 配对：E 相对 C 为
**1001** E-only vs **635** C-only 成功（+1.76 pp，`p=1.3e-19`）；E 相对此前综合最佳 B 为
**893** vs **750**（+0.69 pp，`p=4.6e-4`）。

**结论与边界**：E 是当前默认 Teacher / Student 标签候选；它以不牺牲 progress、并改善 TD support、
collision、slip 的方式取得 overall 最高。该结论是“当前最强**配置**”，不是 Actor-L 的单变量归因：
E 同时扩大 actor、每 rank env（4096→8192）与 motion shard（2048→4096）；至 @22249 的累计
rollout 约为 C@29999 的 1.48×。若专项优化长条，仍以 C 为辅助对照；主基线选择 E。

### Actor-XL vs Actor-L：v8n8 印证「扩大网络无提升」（2026-10-09）

同合同（v9 FootQ×pathprog050、dist2、2×8192 env / 4096 motion shard、square /
flatid03 / fam=null），**仅** action trunk 宽度不同。同口径
`v8n8_test_unseen_seed42` × `schedule_batches_4096`（n=**20758**；eval-side pathprog 关）。

| | Actor-L（E） | Actor-XL |
|---|---|---|
| run | `…/2026-10-07_01-12-21_*actorscale2048_1024_1024*g2g3` | `…/2026-10-07_01-13-25_*actorscale4096_2048_2048_1024_1024_512*g0g5` |
| actor | `[2048,1024,1024]` | `[4096,2048,2048,1024,1024,512]` |
| ckpt / eval | `model_22249` → `evals/cross_attn_v8n8_normal_m22249_d2cv9_footq_pathprog050_20261009` | `model_20000` → `evals/…_m20000_…_actorxl_20261009` |

| 指标 | L @22249 | XL @20000 | Δ (XL−L) |
|---|---:|---:|---:|
| **overall success** | **0.9103** | 0.8970 | **−1.33 pp** |
| hard fail | 0.0354 | 0.0365 | +0.12 pp |
| mean progress | 0.8680 | 0.8540 | −0.014 |
| mean cross-track | 0.3431 | 0.3415 | −0.002（略好） |
| seen_geometry | 0.9042 | 0.8911 | −1.31 pp |
| unseen_terrain (random-rise) | 0.9353 | 0.9209 | −1.44 pp |
| unsupported TD | 0.265 | 0.279 | +1.4 pp |
| anchor XY RMSE | 0.463 | 0.489 | +0.027 |

地形 success：除 `long_slope_course`（+1.3 pp）与 `long_stair`（持平）外，其余桶 XL 均 ≤ L；
楼梯 / random_grid / random-rise 掉约 1–3 pp。Level L2/5/8/11 全面更低。

**结论**：正式分桶 **印证 TB**——在已放大 env/motion shard 的 FootQ×pathprog050 合同上，
再把 actor 扩到 XL **无 overall / seen / OOD 增益，且略差**。后续默认保持 Actor-L
`[2048,1024,1024]`；勿再为「容量不够」默认开 XL 长训。边界：ckpt 迭代不完全对齐
（22249 vs 20000），但 late 段两侧均已平台，方向与 TB「XL 未超 L」一致。

### E @`model_22249`：v9 slow-pool 诊断评测（2026-10-09，GPU7）

为单独核验当前主基线在慢速参考上的行为，固定 v9 train 的 `slow_walk_boost_pool.json` 中
**0.2–0.6 m/s** slow pool（3,387 条）为候选，按 catalog key 的 SHA-256 升序无放回选取 128 条；
不启用 motion-family manifest。schedule 使用无 gaps 的 PECP + unseen random-rise geometry，L2/5
`train_like` 与 L8/11 `unseen_terrain` 各 2,048 ep，共 **4,096** 条，4×1024 batch；normal deterministic
mean + CrossAttn diagnostics + `full_metrics`。这是 **v9 train-pool 的专项诊断**，不应与 v8 test
generalization 数字混称。

| 项 | 值 |
|---|---|
| ckpt / task | E `model_22249.pt` / `…-R0-D2c-FootQ-PathProg050` |
| motion lib | `combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train` |
| schedule | `logs/evals/schedules/v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/` |
| tmux / GPU | `pecp_eval_slow_v9pool_d2cv9_footq_actorl_m22249_g7` / **7**（eval 后已释放） |
| 输出 | `…10-07_01-12-21…/evals/cross_attn_slow_v9trainpool_0p2_0p6_m22249_20261009/merged/` |
| 结果 | n=4096；success **67.72%**；hard_fail **1.90%**（全 `bad_orientation`）；progress 0.828；勿与 v8n8 test 混比 |

### E Actor-L 收敛停训与 latest checkpoint 复核（2026-10-09）

`pecp_postrack_d2cv9_r0_footq_pathprog050_actorscale2048_1024_1024_env8192_motion4096_dist2_g2g3`
在 live iter **25314/30000** 停止；最后已保存 checkpoint 为 **`model_25249.pt`**。这不是
KL/LR 崩坏，而是 m22249 后的能力平台：`Curriculum/terrain_levels` 在 22.25k–25.25k 的各
500-iter 窗中均为约 **7.28–7.31**；mean reward 中位数约 **51–54**、episode length 约
**355–369**，无持续增长。`bad_orientation` 约 **2.2%** 平台，
`persistent_path_no_progress` 约 **8.3%→9.2%** 未改善；anchor position error 末段未降。

优化仍健康（KL 约 **0.015**、LR 中位数 **2.25e-5**、noise std 约 **0.112**），故不是
“等学习率恢复”的暂态；`residual_l2` 晚期虽由约 0.068 升至约 0.072，却未转化为课程、终止或
跟踪收益。结论：不再为同配方烧余下 ~4.7k iter；`model_22249` 仍是已验证的当前最佳候选。

为确认 latest 是否偶发超过 m22249，GPU5 已按与 m22249 **完全相同**的
`v8n8_test_unseen_seed42` / `schedule_batches_4096` / v8 test motion / family-off / normal mean /
full-metrics 合同启动 `model_25249` 评测：

| 项 | 值 |
|---|---|
| ckpt | `model_25249.pt` |
| tmux / GPU | `pecp_eval_v8n8_d2cv9_footq_pathprog050_m25249_g5` / 5 |
| 输出 | `evals/cross_attn_v8n8_normal_m25249_d2cv9_footq_pathprog050_20261009/` |
| 判定 | 以 m22249 的 overall 91.03%、难地形/动作桶与逐 episode 配对为对照；结果完成后回填 |

### 2026-10-09：停两条 v9 slow-pool 长训（腾卡给 Student DAgger）

| run | GPU | 末 ckpt | 备注 |
|---|---|---|---|
| `10-08_11-02-13_*slowpool*scratch_g6` | 6 | `model_10249` | 标准 E 合同 + slow-pool 库 |
| `10-09_09-53-06_*slowpool*lowresrate05*scratch_g4` | 4 | `model_1000` | 同上 + `residual_rate` weight −0.5 |

停训原因：同日启动 Student pure DAgger（Teacher E @22249，GPU4,6）。slow-pool 专家未做正式
v8n8；诊断评测见上节 E@22249 slow-pool（67.7%）。后续若再训 slow 专家，优先从
`model_10249` 决策是否 resume / scratch。

## 2026-10-04：D0Align 单卡起训（v6 · R0-D2c · resrate0.10 · horizon）

  **动机**：把 D0R0（`12-05-34`）与 g0g1 cleanuniform 之间仅剩的两处合同差单独拆开——
  在 **v6 / square / ProprioQ** 上只开 `resrate 0.10` + `horizon=true`，检验这两项是否
  足以解释相对 D0 的 success 落差（对照轴不是 v8 lib / dist2）。

  | 项 | 配置 |
  |---|---|
  | task | `…-PosTrack-R0-D2c-D0Align`（env `R0D2cD0AlignEnvCfg` + runner 30k ProprioQ） |
  | tmux / GPU | `pecp_postrack_d0align_r0_d2cv6_square_scratch_g1` / **1** |
  | run | `…/2026-10-04_14-13-05_*d0align_r0_d2cv6_*scratch_g1` |
  | motion | **v6/train**；2048 load；fam=null；adaptive=false；resample 250 |
  | 相对 D0R0 | **仅** `max_ref_lin_vel_xy` 0.18→**0.10**；`sample_start_with_episode_horizon` false→**true** |
  | 相对 g0g1 | 合同同 R0-D2c ProprioQ；**v8→v6**；**单卡**；预算 **30k**（非 50k） |
  | dump 核 | square 七类 flat10%；pathprog=null；`cross_attn_query=proprio_only`；flatid=0.03 / variance；已过 **iter 0** |

  ## 2026-10-04：D0Align FootQ / PathProg050 + v9 FootQ PathProg050 dist2（30k）

  **动机**：在 D0Align（GPU1 ProprioQ）上叠两轴——FootQ、pathprog050；并在 v9 FootQ dist2
  （对照 `21-45-50`）上单独开 pathprog050。预算一律 **30k**。

  | GPU | tmux | task | run | 相对轴 |
  |---|---|---|---|---|
  | **2** | `pecp_postrack_d0align_r0_d2cv6_footq_scratch_g2` | `…-R0-D2c-D0Align-FootQ` | `…/2026-10-04_14-19-57_*d0align_*footq_*30k_scratch_g2` | vs GPU1：**仅** `cross_attn_query=foot_xy_dual`；pathprog=null |
  | **3** | `pecp_postrack_d0align_r0_d2cv6_footq_pathprog050_scratch_g3` | `…-D0Align-FootQ-PathProg050` | `…/2026-10-04_14-20-42_*d0align_*footq_*pathprog050_*30k_scratch_g3` | vs GPU2：+`persistent_path_no_progress` ρ&lt;**0.50** |
  | **4,6** | `pecp_postrack_d2cv9_r0_footq_pathprog050_cleanuniform_dist2_g4g6` | `…-R0-D2c-FootQ-PathProg050` | `…/2026-10-04_14-22-15_*d2cv9_*footq_*pathprog050_*30k_scratch_dist2_g4g6` | vs `21-45-50`：**仅** pathprog050；v9；dist2；其余同（FootQ / square / fam=null / adaptive=false / flatid03 / horizon）；**30k**（对照为 50k 已停） |

  共用合同：`num_envs=4096`；`max_iterations=30000`；load 2048；resample 250；
  `motion_family_sampling=null`；adaptive=false；`use_cache=false`；rebase RSI 默认开。
  motion：GPU2/3 = **v6/train**；GPU4+6 = **v9/train**。launch：
  `logs/launch/pecp_postrack_d0align_r0_d2cv6_footq_scratch_g2_20261004_141940.log`；
  `…_pathprog050_scratch_g3_20261004_141940.log`；
  `…_pathprog050_cleanuniform_dist2_g4g6_20261004_141940.log`（master_port=29646）。

  dump 已核：
  - GPU2：`foot_xy_dual`；`persistent_path_no_progress: null`；resrate 0.10；horizon=true；30k
  - GPU3：同上 + `window_progress_threshold: 0.5`；stdout 已见 `Episode_Termination/persistent_path_no_progress`
  - GPU4+6：`foot_xy_dual`；pathprog ρ=0.5；adaptive.enable=false；fam=null；30k；已过 iter 0

  起训后约：GPU1 ~113 / GPU2 ~46 / GPU3 ~37 / g4g6 ~20（/30000）。

## 2026-10-10：E 合同 + flight-swing clearance（NoResidualRate-SwingClearance，已停）

### 动机

仿真实测里常见模式是：**先磕碰 / 蹭边，再学会抬脚**——接触失败才提供负向学习信号，
抬脚与提前抬脚缺少 dense 正向塑形。为此在 E 合同（R0-D2c × FootQ × pathprog050 ×
Actor-L）上加 `foot_swing_clearance_gaussian`，在参考摆动相位奖励「脚底相对局部地形高点
的净空」，鼓励抬脚与提前抬脚，而不是等碰撞后再改。

同期去掉 `residual_rate_low_ref_vel_xy`（task / GAE 同步），低速 identity 仍走既有
`flat_idle_identity` 路径（与 Student PPO flatidle 合同一致）。

### 奖励公式与几何

\[
r_{\mathrm{clear}}
=
5.0\cdot\frac12
\sum_{i\in\{L,R\}}
g_i^{\mathrm{ref}}
\exp\!\Bigg[
-\Bigg(
\frac{\mathrm{ReLU}(0.05-c_i)}{0.04}
\Bigg)^2
\Bigg]
\]

- **几何**：每踝 **前 / 后各 1 条竖直射线**（scene
  `PerceptiveSonicSwingClearanceSceneCfg`：front \(x{=}0.12\)、back \(x{=}{-}0.02\)，
  yaw-aligned）。局部地面取两射线有限命中的 **较高** \(z\)（上台阶边不被后点稀释）。
- **净空** \(c_i = z_{\mathrm{sole},i} - z_{\mathrm{terrain}}^{\mathrm{high}}\)，
  \(z_{\mathrm{sole}} =\) ankle body \(z + (-0.035)\)。
- **核**：单边高斯，达标（\(c\geq 0.05\)）为 1；欠净空按 \(\sigma{=}0.04\) 衰减。
- **实现**：`mdp.foot_swing_clearance_gaussian_reward`；默认
  `target_clearance=0.05`、`clearance_std=0.04`、`sole_z_offset=-0.035`、
  `disable_terrain_type_names=(flat, rough, rough_pyramid_slope)`。
- **GAE**：`foot_swing_clearance_gaussian` 进 **physics / safety** return
  （`_R0_SWING_CLEARANCE_PHYSICS_GAE_TERMS`），不进 style。

### 门控设计

脚部状态门控刻意压成一层（曾误用 `contact_confidence` 导致摆动相置信≈0、奖励塌到
\(10^{-4}\)）：

| 门 | 定义 | 说明 |
|---|---|---|
| \(g_i^{\mathrm{ref}}\) | flight sidecar `in_flight`：cursor \(\in[lo,td)\) | **唯一**脚部状态门；**不乘** `flight_event_confidence` / `contact_confidence` |
| 射线有效 | 前或后命中有限 | 无效对不造假地面，score/gate 清零 |
| 地形类别 | 默认关 `flat` / `rough` / `rough_pyramid_slope` | 只在楼梯 / 障碍 / random_grid 等硬柱塑形 |

**明确不做**：actual \(F_z\) air 门、`contact_mask×contact_confidence` 伪摆动门、
摆动速度 ramp。

### 起训合同（历史 no-rate 版本，已停）

| 项 | 值 |
|---|---|
| task | `…-PosTrack-R0-D2c-FootQ-PathProg050-NoResidualRate-SwingClearance` |
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_noresrate_swingclr_refflight_w5_actorl_env8192_motion4096_dist2_g6g7` / **6,7** |
| run | `…/2026-10-10_18-27-54_*noresrate_swingclr_refflight_w5*dist2_g6g7` |
| 规模 | dist2；每 rank **8192** env / **4096** motion；30k scratch；singleton-GPU entry |
| motion | v9/train；fam=null；adaptive=false；pathprog050；FootQ Actor-L |
| 相对 E | **−** `residual_rate_low_ref_vel_xy`；**+** clearance w=**5.0**（flight `in_flight`） |

### 早期 TB 验收（修门控后，`18-27-54`，step≲100）

| 指标 | early 均值 | 相对误门控 run |
|---|---:|---|
| `Episode_Reward/foot_swing_clearance_gaussian` | **~0.8 → ~0.95** | 旧 ~\(3\times10^{-4}\) |
| `Reward/swing_clearance/ref_swing` | **~0.35** | 旧 ~0.003（`contact_confidence` 坑） |
| `Reward/swing_clearance/gate` | **~0.21** | flat/rough/slope **gate≡0** |
| `Reward/swing_clearance/kernel` | **~0.80** | 硬地形上核健康 |
| stairs `height` / `deficit` | ~0.07 / ~0.014 | 略超 target、欠净空不大 |

结论：flight 门控 + w5 后该项已进入与 stance_support / 主 tracking 同量级的 dense 正项；
暂不默认再抬到 w=10（风险：过度抬脚压跟踪），待硬地形 curriculum 升高后再看 deficit /
tracking 权衡。

### 停训结论：residual-rate 不是可删的冗余项（2026-10-11）

对齐 E 基线与 10-09/10-10 no-rate 系列的 TB 后，当前判断是：关闭
`residual_rate_low_ref_vel_xy` 破坏了低速参考段的残差变化率约束。其首要表现不是 reward
总量不足，而是**逐关节 policy std 分布失去健康形状**（部分关节明显漂移 / 长尾化）；随后
PPO 的 KL 出现病态高值，adaptive LR 被连续下调并贴地。此时即便若干 reward 或课程指标仍有
表面改善，优化器已不能稳定地把这些信号转化为策略更新，故不再把 no-rate checkpoint 当作
可续训基线。

冻结后续策略：Teacher 与 Student **一律保留** residual-rate 项；不再使用旧的
瞬时速度门，而改为 reference motion root 的 XY 速度一秒 EMA：

\[
\bar v^{\mathrm{ref}}_{xy}(t)=\operatorname{EMA}_{\tau=1\,s}
\left(\lVert v^{\mathrm{ref}}_{root,xy}(t)\rVert\right),\qquad
r_{\mathrm{rate}}=-1.0\,\lVert\Delta a_t-\Delta a_{t-1}\rVert_2^2
\;\mathbb{1}[\bar v^{\mathrm{ref}}_{xy}<0.12\,\mathrm{m/s}].
\]

这里的门控**只读 reference root velocity**，不读 robot actual velocity；actual 速度若用于
`flat_idle_identity`，属于另一条独立信号，不能混为 residual-rate gate。该减弱权重保留
低速/停顿段的动作平滑锚点，同时避免旧 `-3` 强度对正常低速重定位造成过强抑制。

### 2026-10-11：RefEMA residual-rate + corrected clearance scratch（现行）

| 项 | 值 |
|---|---|
| task | `…-PosTrack-R0-D2c-FootQ-PathProg050-SwingClearance` |
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_refema1s012_resrate10_swingclr_actualair_actorl_env8192_motion4096_dist2_g6g7` / **6,7** |
| run | `2026-10-11_*_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_refema1s012_resrate10_swingclr_actualair_w5_actorscale2048_1024_1024_env8192_motion4096_30k_scratch_dist2_g6g7` |
| 相对 E | `residual_rate_low_ref_vel_xy` 恢复为 **−1.0**；1 s reference-root-XY EMA `<0.12 m/s` 门控；其余 E 合同保持 |
| clearance | weight=5；`reference swing × actual Fz-air × terrain type mask`；只看 (F_z<15N)，横向接触不会关掉奖励 |
| 规模 / 数据 | dist2；每 rank 8192 env / 4096 motion；v9/train；family sampling=null；adaptive=false；20 s horizon；30k scratch |

旧 `refema1s010_resrate05` scratch 仅用于确认数据流与非阻塞启动路径，参数较弱，不作训练对照；
现由本节的 `refema1s012_resrate10` scratch 替换。启动验收在新 run 进入 iteration 0 后回填。

### 2026-10-12：residual-rate 三路（后续审计发现并非严格同合同）

三路均保留 v9/train、Actor-L `[2048,1024,1024]`、dist2 每 rank 8192 env / 4096 motion、
`motion_family_sampling=null`、adaptive sampling=false、20 s horizon、PathProg050、`flat_identity` 与
corrected clearance w5（`ref_swing × (Fz<15 N) × terrain_mask`）的主线设计。但 2026-10-13 dump
复核发现：GPU2,3 Baseline-E-rate run 同时加入了 `foot_edge_margin=-5` 且采用 `scattered_boxes`，而
GPU6,7 RefEMA scratch 仍为原 `discrete_obstacles`；此外前者为 `model_22249` warm resume + cold optimizer，
后者为 scratch。因此它们不是严格只差 `residual_rate_low_ref_vel_xy` 的三路消融，不能直接作单变量
rate 因果结论。

| run / GPU | 当前 ckpt | 与 E 的差异 |
|---|---:|---|
| `…baselinee_resrate30…g2g3` / 2,3 | 已停 `model_26500` | **Baseline E rate 回退**：`−3.0·\|Δa_t−Δa_{t−1}\|²`，仅在 instantaneous reference-root XY speed `<0.10 m/s` 时生效；但相对原 E 还含 w5 clearance、edge-margin −5、scattered-boxes 与 warm-resume/coldopt。 |
| `…refema1s012_resrate10…g6g7` / 6,7 | 已停 | `right_ankle_pitch_joint` 单维 std 坍塌；即使 `−1.0` + 1s RefEMA `<0.12 m/s` 仍未避免病态，2026-10-12 紧急停训。 |
| `…globalrate01…resume4000_scattered…g0g1` / 0,1 | 已停 | 每一步全局 `−0.1·\|Δa_t−Δa_{t−1}\|²`，无速度或地形门控；2026-10-12 与 RefEMA 路一同结束，等待 GPU2,3 Baseline-E `−3.0` / instantaneous-ref-speed `<0.10` 的唯一干净对照。 |

`pathdeficit` 是 10-09 冻结合同，已于 2026-10-12 停训；它不属于上述三路，不能将其缺失的
`flat_identity`、current clearance 或 rate 参数倒灌到其结论。

PathDeficit 已于 2026-10-12 停训：在已覆盖的训练区间，新增 deficit 没有把低速 soft-fail 转成
可辨的 reward / curriculum / PPO 健康度改善，故不再沿该项续训、调权重或纳入后续 reward 包。

RefEMA 与 GlobalRate 的 dump 均确认 `foot_swing_clearance_gaussian` weight=5，gate 为
`ref_swing × (Fz<15 N) × terrain_mask`，target/std=`5/4 cm`，并在 flat / rough /
rough_pyramid_slope 关闭；residual-rate 名称仍保留在 TripleGAE style 组。GlobalRate 只是将同名项
替换为 `meta_action_rate_l2`。暂无跨 run 性能结论，须在相近训练步数比较 KL/LR、逐关节 std、课程
及同一 v8n8/v4 unseen 分桶。

#### 2026-10-12：停止 RefEMA / GlobalRate，保留 Baseline-E rate 对照

- GPU6,7 `refema1s012_resrate10` 已出现 **`right_ankle_pitch_joint` 单维 policy std 坍塌**；这说明将
  低速 rate 约束改为 `−1.0` 的 1s reference-velocity EMA 门控，尚不足以保证该局部动作维的优化稳定性。
- GPU0,1 `globalrate01`（`model_4000` resume 后的 scattered-boxes 版本）同步停止；本轮不将其解释为
  global rate 的性能结论，停止是为了收敛实验资源、避免与已病态的 RefEMA 路混作主线。
- GPU2,3 的 **Baseline-E rate** run 保留了正确的瞬时 reference-root XY `<0.10 m/s`、`−3.0\|\Delta
  a_t-\Delta a_{t-1}\|_2^2` rate 合同，但不是相对原 E 的 clearance-only 对照。若需单变量归因，必须以
  相同 `model_22249` warm resume/coldopt、相同原 `discrete_obstacles` 几何、相同 edge-margin 状态各开一条
  `clearance=off/on` 成对实验。三路最终结论仍须基于相同训练阶段的 TB 健康度和正式分桶，不能以停训前局部曲线替代。

### 历史误门控（已作废，勿对照）

- `…sidecarswingclr05std04…` / 早期 `refflight` 无 w5 前若干次：曾用
  `(1-contact_mask)×contact_confidence` 或叠加 actual-air；`contact_confidence` 在
  **摆动相≈0**，TB `ref_swing~3e-3`，奖励近似死。日志目录已清；以
  `18-27-54_*refflight_w5*` 为历史 no-rate 对照。

### 2026-10-13：Baseline-E + sidecarphaseclr w2（GPU0,1，已停）

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_phaseclr_w2_baselinee_resume22249_coldopt_dist2_g0g1` / **0,1** |
| run | `2026-10-13_10-47-41_*baselinee_resrate30_sidecarphaseclr_w2*resume22249_coldopt_scattered*dist2_g0g1` |
| resume | E Actor-L `…01-12-21…g2g3` **`model_22249`**；`resume_load_optimizer=false` |
| rate | Baseline-E：`residual_rate_low_ref_vel_xy` **−3.0**，instantaneous reference-root XY `<0.10` |
| clearance | `foot_swing_clearance_gaussian` **weight=2.0** + 当时源码的 **`0.05·sin(πu)`** phase target；无 F_z 门 |
| 地形 | 训练 mesh 含 **`scattered_boxes`**（替换 `discrete_obstacles`；dump proportion≈0.129） |
| 停训 | ≈2265x / 末 `model_22500`；变量过多，改做下方消融 A |

### 2026-10-13：消融 A — 纯参考门控 + fixed `h_target` + w5（GPU0,1，**已停 / 阴性**）

动机：判断「实际接触门控是否放大病态」。相对带 F_z 的 w5 配方，本 run **只保留**：

| 轴 | 合同 |
|---|---|
| 门控 | **纯参考** flight-sidecar `in_flight`；**无** actual \(F_z\) / air 门 |
| target | **常量** \(h_{\mathrm{target}}=0.05\) m；**去掉** \(\sin(\pi u)\) |
| weight | **+5.0** |
| 其余 | 与 E 对齐：Baseline-E rate −3.0·instant&lt;0.10；`model_22249` warm-resume + coldopt；Actor-L；v9/train；PathProg050；`scattered_boxes` |

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_refclr_fixedh_w5_baselinee_resume22249_coldopt_dist2_g0g1` / **0,1**（已 kill） |
| run | `2026-10-13_11-58-22_*baselinee_resrate30_refclr_fixedh_w5*resume22249_coldopt_scattered*dist2_g0g1` |
| 源码 | `foot_swing_clearance_gaussian_reward` 固定 `h_target`；Teacher SwingClearanceEnvCfg `weight=5.0` |
| 进度 | 22249 → ≈**2356x**；末盘上 `model_23500.pt` |

#### 停训证据与结论（2026-10-13 15:21）

| 信号 | 观测 |
|---|---|
| KL 主导维 | `kl_top1_dim` 连续钉在 **14** = `right_ankle_pitch_joint` |
| 逐关节 std | TB `std/joint/right_ankle_pitch_joint`：**0.090 → 0.061**（@23562；全关节最低） |
| 均值噪声 | `Policy/mean_noise_std` 仍≈0.11（均值掩盖单维） |
| 对照含义 | 与 10-11/10-12 带 F_z 的 w5 坍塌 **同型** |

**结论：在 clearance w=+5 下，单纯去掉 actual F_z / air 门控不能阻止单关节 std 坍塌**；F_z 门不是该病症的充分致因。后续勿再把「去 F_z」当作 w5 稳定性修复；若续探，应改 credit / 权重量级 / rate 交互，而非继续在 F_z 开关上打转。

#### 同日正式评测补跑

| ckpt | schedule | 状态 | overall |
|---|---|---|---:|
| D0Align-FootQ-PathProg050 `model_36748`（`…10-08_16-50-31…edgemargin…g1`） | `cross_attn_v8n8_normal` + legacy discrete pack | **已合**（GPU6） | **0.8914** / hard 0.0527（n=20758） |
| RefEMA-clearance w5 `model_10249`（`…10-11…g6g7`） | 同上 | **已合**（GPU7） | **0.9018** / hard 0.0394（n=20758） |

D0Align 评测首轮曾因训练源码已把 `discrete_obstacles` 换成 `scattered_boxes`、而 schedule 仍点名旧子地形导致 `Unknown terrain`；`run_eval.apply_terrain_pack` 在 schedule 含 `discrete_obstacles` 时改选 legacy pack 后重开成功。

### 2026-10-13：四臂 clean-clearance 合同（E continuation / clearance / initialization）

目的：将此前混入 `w=5`、Fz/EMA/global-rate、edge-margin、cold optimizer 与 terrain 变动的 clearance
试验收束为可解释的四臂。所有新臂固定为**当前标准 R0-D2c/FootQ/PathProg050**：v9/train、Actor-L
`[2048, 1024, 1024]`、dist2 每 rank `8192 env / 4096 motion`、20 s horizon、family sampling=null、
adaptive sampling=false、PathProg `rho<0.50` termination、`flat_identity`；`foot_edge_margin=null`。低速
residual-rate 也统一恢复 E 原语义：instantaneous reference-root XY `<0.10 m/s` 时
`-3.0 ||Δa_t-Δa_{t-1}||²`。训练 mesh 保留当前默认的 `scattered_boxes`，不回退该已接受的几何升级。

新的 clearance task 只在父 task 上替换 scene 并加一个 reward term：四个 ankle 单射线（前 `+0.12 m`、后
`-0.02 m`）取较高有限 terrain hit，`clearance = ankle_z - 0.035 - max(z_front,z_back)`；仅 sidecar
`in_flight` 期间有效，常量 `h_target=5 cm`、`std=4 cm`，
`exp(-(ReLU(h_target-clearance)/std)^2)`；flat / rough / rough-pyramid-slope 关闭，weight=`+2.0`。
无 actual-Fz/air 门、无 phase target、无 edge margin 或额外 rate/action reward 改动。

| 臂 | GPU / run | 初始化 | 唯一研究轴 |
|---|---|---|---|
| 1 | 历史 E：`2026-10-07_01-12-21_*actorscale2048_1024_1024*dist2_g2g3` | 原始 scratch；选 `model_22249` | 历史性能锚点（clr off） |
| 2 | 0,1：`2026-10-13_15-34-45_*baselinee_hotresume22249*dist2_g0g1` | 对 `model_22249` **完整 hot resume**：actor / critic / std / optimizer / adaptive-LR / iteration 均继承 | clr off；检查 E continuation 本身 |
| 3 | 2,3：`2026-10-13_15-53-02_*clearancew2*resume22249_hotopt*dist2_g2g3` | 与臂 2 相同的完整 hot resume | 相对臂 2 **只开 clean clearance**（四 raycaster + 上述单 reward） |
| 4 | 4,5：`2026-10-13_15-55-09_*clearancew2*scratch*dist2_g4g5` | scratch | 相对臂 3 **只换初始化**（不加载 E checkpoint / optimizer） |

#### 审计结论与可作的两两解释

- 运行时 Gym 注册确认：臂 2 使用 `...PathProg050`，臂 3/4 使用
  `...PathProg050-SwingClearance`；后者直接继承前者。agent dump 比较中，臂 2→3 除 run 名与无关
  mapping 顺序外，仅在 physics return group 新增 `foot_swing_clearance_gaussian`；其余 policy、critic、
  PPO/TripleGAE 参数相同。
- 臂 3→4 的 agent dump 仅有 `resume=true/load_run=model_22249` 对 `resume=false` 的状态差；reward、scene、
  采样和网络合同一致。因此 **2↔3 是严格 clearance-off/on**，**3↔4 是严格 hot-resume/scratch**。
- 1↔2 是「历史 E checkpoint continuation」检查，3↔4 是 clearance 条件下的 initialization 检查。由于
  当前标准 mesh 已保留 `scattered_boxes`（历史 E 是当时的 frozen source/mesh），1↔2 **不应表述为仅一个
  变量的 rerun**；它仍可回答 continuation 在当前默认环境是否健康。所有 clearance 因果结论优先以 2↔3 为准，
  不把历史代码/mesh 漂移混入。

启动验收（≈16:00）：三条新会话均已越过初始化并开始 PPO iteration；臂 2 curriculum≈7.31，臂 3≈7.32，
臂 4 scratch≈0.47。后续统一以同训练 step 的 TB（joint std、KL/LR、reward contribution、curriculum）和同一
v8n8 / v4 unseen schedule 做读数；不以早期曲线下稳定性结论。

#### 热 resume 同步 TB：clearance 不是右踝 std 坍塌的必要条件（2026-10-14）

已将臂 2 / 3 都按真实 train step 导出为 stride=1 宽表，起点均为继承 checkpoint 的
`step=22249`，没有 resume 前的空行：

- 臂 2（clr off）：`…15-34-45…/tb_export/tb_scalars_stride1_resume22250_trainstep.csv`，`22249..29438`；
- 臂 3（clr `+2.0`）：`…15-53-02…/tb_export/tb_scalars_stride1_resume22250_trainstep.csv`，`22249..29176`。

#### 2026-10-14：严格 historical mesh 复跑排除 clearance（关键稳定性结论）

`2026-10-14_10-18-43_*baselinee_squarediscrete_hotresume22249*` 对 `model_22249` 做完整
hot resume（actor / critic / std / optimizer / adaptive-LR / iteration 均继承），并将 terrain
严格钉回原始 Baseline E 的 square-only 33 列与 `discrete_obstacles`；除后来保留的代码路径外，
不含 scattered boxes、MixedAspect strip 或任何 clearance reward。它在 step `22250..24973` 的
`std/min` 为 `0.08857..0.09466`（末 `0.09126`），没有出现收缩。

对应的 2026-10-13 current-default hot resume `…15-34-45…` 唯一实质性环境差异是改为
square+`scattered_boxes`；其 `std/min` 从 `0.08922` 持续下滑，首次 `<0.07` 于 step `24884`、
`<0.05` 于 `26109`、`<0.03` 于 `26740`、`<0.02` 于 `27136`，末约 `0.01539`。严格 mesh run
已越过前一个关键窗口（24884）仍健康，期间 KL / adaptive LR 均非单调异常（如 step 24500：
strict `KL=0.00905, LR=3e-5`，box `KL=0.01658, LR=1e-5`）。

**结论**：当前证据支持 terrain distribution 是 Baseline-E 热续训稳定性的独立重要变量；切换
`discrete_obstacles`↔`scattered_boxes` 不应再被当作普通可热续训的环境小改。若必须改变训练地形
分布，默认从 scratch 开始；若做 continuation，应保持历史 terrain generator 的键、比例、列布局
完全一致。该结论同时降低了将同型 std 坍缩唯一归因于 clearance 的可信度。

以两者共有的前 6,928 iter 对齐，右踝 pitch 的 `std/joint/right_ankle_pitch_joint` 都从约
`0.089` 向约 `0.016` 收缩：clr-off 首次低于 `0.05/0.03/0.02` 分别在
`26109/26740/27136`，clr-on 分别在 `25013/25478/25860`。两臂的末段 KL 仍约 `0.0145`，
adaptive LR 都回落到约 `1.06e-5`。故 **clean clearance 并不是右踝 pitch std 坍塌的必要条件，不能再把
它当作唯一根因**；更准确的工作假设是，hot continuation 本身已带有该单维收缩动力学，clearance 至多改变
其出现时序（本次 clr-on 更早），尚不能单凭这两条曲线断言其改善或恶化稳定性。

但 clearance 的路径信号方向是正的：`Episode_Termination/persistent_path_no_progress` 在每个
1k 相对 iter 桶均更低，clr-off vs clr-on 依次为
`0.0996/0.0833`、`0.0989/0.0880`、`0.0919/0.0850`、`0.0899/0.0827`、
`0.0899/0.0823`、`0.0891/0.0806`、`0.0888/0.0743`；共有窗口均值差为 **−0.0102**。
同时训练平均 reward 高约 `+2.63`，而 terrain level（约 `7.30/7.33`）、KL、residual-rate 与
action-rate 贡献近似。该指标是并行随机训练的相关证据，不替代同 schedule 终局评测，也不能单独证明因果。

补充合同审计：臂 2 相对历史 Baseline-E dump，policy / critic / PPO / TripleGAE / Actor-L、v9 train、
4096 motion/rank、PathProg、family/adaptive sampling、20 s horizon、instant-ref-low-velocity
`residual_rate=-3` 与完整 actor/critic/std/optimizer/LR hot state 一致；训练几何唯一的**有效**差异是
已接受的 `discrete_obstacles → scattered_boxes`。当前 dump 还实例化了两枚 legacy edge-guard raycaster，
但 `foot_edge_margin=null` 且它们不进入 observation、reward 或 termination，故只带来无效 scene
instrumentation，不改变策略/奖励 MDP；严格说并非 byte-for-byte 相同。臂 2→3 则在此基础上只新增四枚
clearance ray 与 `foot_swing_clearance_gaussian(weight=+2.0)`，是本轮 clearance-on/off 的干净功能对照。

### 2026-10-13：PatchRecon wide10cm clip50 scratch（GPU6,7）

目的：在当前 Baseline-E / FootQ / PathProg050 合同上，为 Teacher 增加特权宽低分辨率足底
patch 重建辅损失（task `…-PathProg050-PatchRecon`），观察重建头是否稳定、是否干扰主 PPO。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_patchrecon_scratch_dist2_g6g7` / **6,7**（singleton-gpu bind） |
| run | `2026-10-13_16-54-26_*patchreconwide10cm_clip50*scratch_dist2_g6g7` |
| launch log | `logs/launch/pecp_postrack_d2cv9_r0_footq_pathprog050_patchrecon_scratch_dist2_g6g7_20261013_165404.log` |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-PatchRecon` |
| 合同 | v9/train；Actor-L `[2048,1024,1024]`；dist2 `8192 env / 4096 motion`；family=null；adaptive=false；PathProg ρ&lt;0.50；30k scratch |
| 观测 dump | `foot_patch_recon`：`height_scale=0.1`，`min/max_normalized_height=±5.0`，`clip=(-5.0,5.0)`，`terrain_minus_sole=true`（物理 ±50 cm） |

#### 误启清理（上界过低）

同日曾误启 `…/2026-10-13_16-43-23_*patchreconwide10cm*scratch_dist2_g6g7`：`FootPatchReconCfg`
上界仍为 `max_normalized_height=1.0` / `clip=(-1,1)`（≡ ±10 cm），对障碍侵入高度裁剪过狠。
源码改为 `±5.0`（≡ ±50 cm）后停掉该会话，删除对应 rsl_rl 目录与 launch log，再以
`run_name=…_clip50_…` 重拉。验收：新 dump 确认 `max_normalized_height=5.0`、`clip=(-5,5)`，
iter 0 已过，`Mean foot_patch_recon loss` 有限非 NaN。

#### 2026-10-16：PatchRecon 最新 `model_27500` v8n8 评测（GPU5）

用户指定评测此 run 的最新 checkpoint；启动前核对落盘文件，选定
`model_27500.pt`（非先前索引中的 `model_26000`）。GPU5 空闲，新增独立会话
`pecp_eval_v8n8_m27500_patchrecon_clip50_g5`，复用原 `…-PathProg050-PatchRecon`
task 的 eval cfg，并从本 run `params/agent.yaml` 加载 PatchRecon policy / algorithm 配置。

| 项 | 配置 |
|---|---|
| schedule | `v8n8_test_unseen_seed42/schedule_batches_4096/run_eval_batches.sh`；20758 episodes / 6 batches |
| GPU / 动作 | GPU5；确定性 mean residual→joint |
| motion | 显式 v8/test；`PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off`；max-load 4096 |
| 地形 / 指标 | `TERRAIN_PACK=unseen`；schedule 钉历史 `discrete_obstacles` 评测 mesh；`FULL_METRICS=1` |
| 输出（run 内） | `evals/cross_attn_v8n8_normal_m27500_patchreconwide10cm_clip50_20261016/` |
| stdout | `logs/tmux/pecp_eval_v8n8_m27500_patchrecon_clip50_g5_20261016.log` |

启动使用独立 `/tmp/pecp_eval_patchrecon_g5.*` 临时目录，避免其他 Isaac 作业初始化时共享
临时 USD。仅启动评测，未修改训练配置。结果等全部批次校验并 merge 后读取；本条先记录
IsaacLab v8n8 评测，MjLab 对照未完成。

启动验收：会话存活，GPU5 已分配显存；stdout 确认 legacy `discrete_obstacles` geometry、
已 overlay 本 run 的 28 个 policy / 5 个 algorithm 字段，并选中 `model_27500.pt`。
首批 4096-env 仿真已启动，进入 4096 motion 加载；未见阻塞性 traceback，其他训练进程保持存活。

#### 2026-10-16：PatchRecon `model_27500` v9 slow-pool 评测（GPU4）

再次核对本 run，最新 checkpoint 仍为 `model_27500.pt`。在空闲 GPU4 新增
`pecp_eval_slow_v9pool_m27500_patchrecon_clip50_g4`，与 GPU5 的 v8n8 使用同一 checkpoint
和 `…-PathProg050-PatchRecon` task / eval cfg。

| 项 | 配置 |
|---|---|
| schedule | `v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024/run_eval_batches.sh`；4096 episodes / 4 batches |
| motion / 采样 | 显式 v9/train；family=off；max-load 1024；schedule 固定起点与 horizon |
| 地形 / 指标 | `TERRAIN_PACK=unseen`；历史 `discrete_obstacles` eval geometry；确定性 mean；`FULL_METRICS=1` |
| 输出（run 内） | `evals/cross_attn_slow_v9trainpool_0p2_0p6_m27500_patchreconwide10cm_clip50_20261016/` |
| stdout | `logs/tmux/pecp_eval_slow_v9pool_m27500_patchrecon_clip50_g4_20261016.log` |

启动使用独立 `/tmp/pecp_eval_patchrecon_g4.*`，避免与 GPU5 初始化时共享临时 USD；
结果需全部批次校验并 merge 后读取。此处记录 IsaacLab 评测；MjLab 对照未完成。

启动验收：会话存活、GPU4 已占用约 8.5 GiB，checkpoint 加载完成，stdout 确认
`policy_action=deterministic mean residual→joint`，已进入首批 schedule 的 64 unique motion
加载；其他三路双卡训练进程均保持存活。

### 2026-10-14：BaselineETerrain hot resume（GPU0,1）与 SweptClearance w2 scratch（GPU2,3）

#### 动机

上一节（10-14 TB 同步）已确认 hot continuation 本身携带右踝单维收缩动力学；同时 10-13 臂 2 相对历史
Baseline E 仍有两个有效几何差——训练 mesh 为 `scattered_boxes`（E 为 `discrete_obstacles`）、scene 多出
两枚 legacy edge-guard raycaster 实例（`foot_edge_margin=null`，不进 obs / reward / termination）。因此
「历史 E → hot resume」的曲线不能一比一解释。本轮先修掉这个几何/mesh 合同差：新增 **BaselineETerrain**
task，`__post_init__` 固定 `PECP_SONIC_BASELINE_E_TERRAIN_CFG`（33 square columns，无 MixedAspect strip
bank），并将 `left/right_edge_guard_scanner` 置 `None`（历史 E scene 本就没有），使 `model_22249` 的 hot
resume 与 `2026-10-07_01-12-21` 原 run 看到一致的 mesh 合同（相对默认仅 `scattered_boxes →
`discrete_obstacles`，注册注释即此定位：frozen Baseline-E train terrain replay）。

**本条的稳定性结论**：该 strict-E terrain hot resume 已成功越过 only-`scattered_boxes` diff 的
hot-resume 首次 `std/min<0.07` 瓶颈点（step 24884），但右踝 std 仍维持健康区间。因此，除了无效的
legacy edge-guard scene instrumentation 外，`scattered_boxes` 引入的 terrain distribution shift 本身足以
使同一 Baseline E continuation 更早进入单维 std 收缩/优化瓶颈；它不是 clearance 的前提效应。切换至
`scattered_boxes` 这类训练地形分布时，应优先 scratch，而不是将既有 E checkpoint 直接 hot resume。

同期开出 clearance **几何结构轴**第二支路：SweptClearance 以 HeightQuery 直采 mesh 的 future-4
max-terrain 高斯替代四枚 raycaster 局部净空，与在跑的 g4g5 clean swing-clearance 构成 clearance 结构对照
（两臂同为 scratch / w2 / `scattered_boxes`，只差 clearance 实现）。

10-13 四臂现状：臂 2（clr off hot resume）与臂 3（clr w2 hot resume）已停于 `model_29248` /
`model_29000`（TB 结论见上一节）；臂 4（clr w2 scratch，GPU4,5）与 PatchRecon（GPU6,7）继续训练。

#### 合同

| 项 | BaselineETerrain hot resume | SweptClearance w2 scratch |
|---|---|---|
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_baselinee_squarediscrete_hotresume22249_dist2_g0g1` / **0,1** | `pecp_postrack_d2cv9_r0_footq_pathprog050_sweptclr_w2_scratch_dist2_g2g3` / **2,3** |
| run | `2026-10-14_10-18-43_*baselinee_squarediscrete_hotresume22249*30k*dist2_g0g1` | `2026-10-14_10-32-58_*sweptclr_w2*30k_scratch_dist2_g2g3` |
| task / EnvCfg | `…-FootQ-PathProg050-BaselineETerrain`，`…BaselineETerrainEnvCfg` | `…-FootQ-PathProg050-SweptClearance`，`…SweptClearanceEnvCfg` |
| runner | `…FootQ30kRunnerCfg` | `…FootQSweptClearance30kRunnerCfg`（safety 组 +`foot_swept_clearance_gaussian`） |
| 初始化 | `model_22249.pt` 完整 hot resume（`resume_load_optimizer=true`；有效上限 **52249** = 22249+30000） | scratch；30k |
| 训练几何 | **`discrete_obstacles`**（E 原 mesh；无 edge-guard scanner） | `scattered_boxes`（当前默认） |
| clearance | 无（E 合同；`foot_edge_margin` 占位 null） | `foot_swept_clearance_gaussian` **+2.0** |
| 共用 | v9/train；Actor-L `[2048,1024,1024]`；dist2 每 rank `8192 env / 4096 motion`；family=null；adaptive=false；20 s horizon；`start_from_first_frame=true`；PathProg ρ&lt;0.50；`residual_rate_low_ref_vel_xy=-3.0`（raw ref XY&lt;0.10）；rebase RSI 默认开 | 同左 |

launch log：`logs/launch/…_baselinee_squarediscrete_…_20261014.log`、`…_sweptclr_w2_…_20261014.log`。
motion 合同 `dt_future_ref_frames=0.1 s` / `num_future_frames=10`。

#### clearance 实现（swept vs swing）

swept 版（本轮 GPU2,3，`mdp.foot_swept_clearance_gaussian_reward`）：只对 **actual** 摆动脚
（`|Fz|<15 N`，`contact_forces` 传感器）计分——

1. 取 `lookahead_frames=4` 个参考脚 XY，含当前帧：`[t, t+0.1, t+0.2, t+0.3] s`；
2. 从 motion anchor 重锚定到当前 robot anchor（XY 平移 + yaw 对齐）；
3. `HeightQuery.sample_heights` 取每脚未来路径 **max terrain Z**；
4. \(c = z_{\mathrm{sole}} - z_{\mathrm{terrain}}^{\max}\)（`sole_z_offset=-0.035`），
   \(r = \tfrac12 \sum_i s_i \exp(-(\mathrm{ReLU}(h_t-c_i)/\sigma)^2)\)，`h_target=0.02`、`std=0.06`。

对侧对照（g4g5 在跑的 clean swing 版）：四枚 ankle 前后 raycaster 取较高有限命中，sidecar `in_flight`
**纯参考门**（无 Fz 门），`h_target=0.05`、`std=0.04`。两版同 w=+2；地形关闭名单 swept 版多一项
`long_slope_course`（另有 flat / rough / rough_pyramid_slope）。TB 诊断键 `Reward/swept_clearance/{height,kernel,terrain_max,gate}`。

#### 启动验收（≈11:35 读数）

| 项 | BaselineETerrain hot resume | SweptClearance w2 scratch |
|---|---:|---:|
| iter | **22749 / 52249** | **≈400 / 30000** |
| Iteration time | 8.65 s | 9.31 s |
| `Episode_Termination/motion_time_out` | 0.827 | 0.551 |
| `…/persistent_path_no_progress` | 0.079 | 0.086 |
| `…/bad_orientation` | 0.023 | 0.330（scratch 早期） |
| clearance 项 | — | `Episode_Reward/foot_swept_clearance_gaussian` **≈0.47**（iter 400–401；历史误门控对照 ~3×10⁻⁴） |

dump 已核（`params/env.yaml` / `agent.yaml`）：sub_terrains、reward 集合、`resume/load_checkpoint`、
horizon 采样与上表一致；swept 项自 scan 首日即有非零非饱和信号。后续统一以同训练 step 的 TB（右踝 std、
KL / adaptive LR、swept 诊断键）与同一 v8n8 / v4 unseen schedule 读数；不以早期曲线下稳定性结论。

#### strict-E SweptClearance w2 热 resume：动机、严格对照与启动（2026-10-14）

本条不是新的地形、采样或优化器消融；其唯一目的，是在已经确认稳定的
**BaselineETerrain hot resume** 上只加 `SweptClearance`，回答「在完全不换地形分布、
不冷启动、也不改既有 reward 合同的前提下，swept clearance 是否本身带来收益/稳定性变化」。
对照对象为：

`2026-10-14_10-18-43_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_squarediscrete_hotresume22249_actorscale2048_1024_1024_env8192_motion4096_30k_dist2_g0g1`

该对照已验证：从 Baseline E `model_22249.pt` **完整 hot resume**，并恢复历史的 square
33-column + `discrete_obstacles` 地形（无 long-strip / `scattered_boxes` 替换）后，可越过此前
box-terrain hot-resume 的右踝 std 瓶颈。因此本条将地形、起点 checkpoint 与全部训练状态锁定，
避免把 clearance 效果误归因于 mesh/distribution 切换、cold optimizer 或先前 w=5 ray-clearance
变体。

| 项 | BaselineETerrain hot resume | 本条 SweptClr w2 hot resume |
|---|---|---|
| 起点 | Baseline E `model_22249.pt` | 相同 |
| model / critic / std / optimizer / adaptive-LR / iteration | 全部恢复 | 全部恢复 |
| terrain | 历史 square 33 cols + `discrete_obstacles`；无 long-strip | 相同 |
| v9 motion / family / episode | v9/train；`family=null`；20 s horizon | 相同 |
| distributed scale | 2 rank；各 8192 env / 4096 motion | 相同 |
| actor / termination / residual-rate / edge-margin | Actor-L；pathprog050；瞬时 ref-XY <0.10 的 rate −3；edge margin 关 | 相同 |
| 唯一功能差异 | 无 | 新增 `foot_swept_clearance_gaussian`，weight **+2.0** |

SweptClr 使用参考 motion 的同脚 future foot 轨迹重锚到当前 episode/terrain frame，在实际 terrain
上查询未来 4 帧扫描路径的风险高度，并对当前摆脚净空给正向 Gaussian credit；不是此前
actual-air ray-clearance 的接触门版本。详见后文 swept-clearance 审计节。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_dist2_g0g1` / CUDA 0,1 |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-BaselineETerrain-SweptClearance` |
| run | `2026-10-14_17-35-53_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_actorscale2048_1024_1024_env8192_motion4096_dist2_g0g1` |
| resume | Baseline E `2026-10-07_01-12-21_…_dist2_g2g3/model_22249.pt`；**恢复 optimizer** |
| 规模 | 2 rank；每 rank 8192 env / 4096 motions；续训 15k iter |
| launch log | `logs/launch/pecp_postrack_d2cv9_r0_footq_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_dist2_g0g1_20261014.log` |

启动命令（按 launch dump 复原；关键点为 full hot resume 与 strict-E terrain task）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0,1
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off

torchrun --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-BaselineETerrain-SweptClearance \
  --num_envs=8192 --max_iterations=15000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_baselinee_sweptclr_w2_hotresume22249_15k_actorscale2048_1024_1024_env8192_motion4096_dist2_g0g1 \
  --logger=tensorboard --resume \
  --load_run=2026-10-07_01-12-21_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_actorscale2048_1024_1024_env8192_motion4096_30k_scratch_dist2_g2g3 \
  --checkpoint=model_22249.pt \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false \
  agent.resume_load_optimizer=true
```

启动验收：两 rank 均加载 `model_22249.pt` 的 actor/critic/std/optimizer 与训练计数；env dump 为
`BaselineETerrain-SweptClearance`，terrain 仍为 historical square + `discrete_obstacles`，而奖励表
相对对照仅多 `foot_swept_clearance_gaussian: +2.0`。

#### strict-E SweptClearance w2 热 resume：正式横评与默认基线更新（2026-10-15）

`2026-10-14_17-35-53_*baselinee_sweptclr_w2_hotresume22249_15k*dist2_g0g1` 是在**历史
Baseline E 方格 + `discrete_obstacles`** 上，从 E `model_22249.pt` 完整 hot resume（actor / critic /
policy std / optimizer / adaptive-LR / iteration 全继承）的单变量 continuation；唯一训练语义改动为
`foot_swept_clearance_gaussian` weight `+2.0`。末 `model_28500.pt` 与 E `model_22249.pt` 走对应同款
v8n8、v9 slow-pool schedule；另以 E 后训 `model_25249.pt` 检验收益并非单纯多训练数千 iter。

| 同款评测 | Baseline E `model_22249` | E 后训 `model_25249` | SweptClr `model_28500` | m28500−E@22249 |
|---|---:|---:|---:|---:|
| CrossAttn v8n8 overall success | 91.03% | 90.25% | **91.67%** | **+0.64 pp** |
| CrossAttn v8n8 hard fail | 3.54% | — | **3.32%** | **−0.22 pp** |
| v9 train slow-pool (0.2–0.6) success | 67.72% | — | **75.39%** | **+7.67 pp** |

v8n8 的收益不是单个容易桶抬高整体：长坡 **+3.27 pp**、长楼梯 **+2.67 pp**、普通
`pyramid_stairs` **+1.66 pp**、`inverse_pyramid_stairs` **+1.07 pp**。这与 swept 目标直接将未来
落足路径上的最高地形纳入当前摆腿净空信用分配一致；同时 hard-fail 降低，故不是以明显稳定性代价换取
progress。

slow-pool 的改善更集中且更有实践价值：`inverse_pyramid_stairs` **+16.99 pp**、普通 stairs
**+12.50 pp**、`random_inverse_pyramid_stairs` **+10.94 pp**、walk **+8.89 pp**、injured
**+12.66 pp**。这正命中当前主缺口——慢速动作在需要提前抬脚/落上级台阶时的完成率。完整物理指标并非
所有方向都单调：严重净空不足率 **20.21% → 17.70%**，但平均 swing-collision count **1.23 → 1.30**；
因此结论是“完成慢速台阶动作更稳”，而不是“所有接触代理都全面改善”。

**结论与默认：**

- `model_28500.pt` 当时成为 Baseline F / Student 蒸馏 Teacher checkpoint（10-19 Teacher 默认已由 G 接替）；已有显式钉住 E `model_22249`
  的历史 run 不追改。
- E 后训 `model_25249` 的 v8n8 已降至 90.25%，排除了“仅继续训练”足以解释 m28500 提升的解释；在此
  strict-E hot-resume 对照内，新增 swept clearance 是最可归因的差异。
- m28500 虽出现 `right_ankle_pitch_joint` 单维 std 坍缩，仍取得两个同口径最佳正 式评测。因此**单维 std
  坍缩不是训练已坏/必须停训的充分条件**；它应被记录为后期优化进入局部瓶颈或分布 退化风险。是否停训或选
  ckpt，必须以同一正式 schedule 的 success、hard-fail、progress 与关键分桶为最终判据。

#### 2026-10-17：Baseline F 新版量化指标验收

固定本条 `model_28500.pt` 和 `BaselineETerrain-SweptClearance` task，重跑同款正式schedule，
不覆盖10-15历史评测，不替换为新35列训练地形。确定性mean；behavior与SONIC tracking启用，不加入论文SR。

| 新版完整评测 | v8n8 | v9 train slow-pool（0.2–0.6） |
|---|---:|---:|
| episode数 | 20758 | 4096 |
| terrain success | 91.6707% | 75.3906% |
| hard-fail | 3.3192% | 1.7578% |
| 无踢碰成功proxy | 32.0074% | 31.543% |
| kicks / valid episode | 1.2948 | 1.2036 |
| MPJPE-L (mm) | 37.666 | 35.487 |
| Vel / Acc误差 | 7.679 / 2.447 | 4.820 / 1.423 |

Vel/Acc单位为mm/frame、mm/frame²。v8n8 behavior complete20589集、invalid-frame8498；
slow4096集完整、invalid=0，repeat kicks总数407、配对抬脚提前量.374s。
短时schedule的long-horizon合格样本为0，不当作完整动作验收。Teacher自身无踢碰完成率仍低，
不能把部署磕碰全部归因于Student，也不能从代理指标直接归因rate/reward冲突。
后续F/G完整clip、MjLab与三种障碍分布的Teacher对照汇总在G实验条目。

结果（本run下）：

- `evals/cross_attn_v8n8_normal_m28500_baselinef_metricsv2_20261017/merged/`
- `evals/cross_attn_slow_v9trainpool_0p2_0p6_m28500_baselinef_metricsv2_20261017/merged/`

### 2026-10-15：SweptClearance w2 scratch 分支续训（GPU2,3，resume from m9000）

本条**不是**新的地形 / 奖励 / 起点合同，只是 10-14 首启的
`2026-10-14_10-32-58_*sweptclr_w2*30k_scratch_dist2_g2g3`（scattered_boxes + swept w=+2，见前节）在
`model_9000.pt` 处停下后，于 10-15 09:58 在原 GPU2,3 上做的 **hot resume**，目的是把这条 scratch
分支推到与 strict-E hot-resume 分支可比的 iteration 深度，用于回答「同一 swept 目标在 scattered_boxes
scratch 起点上，是否也能收敛到相近的分桶表现」。**除 `--resume --load_run --checkpoint` 外，所有 env /
agent / 优化器超参均沿用 10-14 首启**。

| 项 | 值 |
|---|---|
| tmux / GPU | `pecp_postrack_d2cv9_r0_footq_pathprog050_sweptclr_w2_scratch_dist2_g2g3` / **2,3**（会话名保留 `scratch`） |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance` |
| 新 run 目录 | `2026-10-15_09-58-52_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_actorscale2048_1024_1024_env8192_motion4096_30k_scratch_dist2_g2g3` |
| resume 源 | `2026-10-14_10-32-58_*sweptclr_w2*30k_scratch_dist2_g2g3/model_9000.pt` |
| 优化器 | `agent.resume_load_optimizer=true`（actor / critic / std / adaptive-LR / iteration 全继承） |
| Terrain curriculum | 从 ckpt 恢复 `level_mean=7.2769` |
| 规模 | dist2；每 rank 8192 env / 4096 motion |
| max_iterations | **30000（新增预算）** → 有效上限 **39000**（= 9000 + 30000；stdout 首行即 `Learning iteration 9000/39000`） |
| launch log | `logs/launch/pecp_postrack_d2cv9_r0_footq_pathprog050_sweptclr_w2_resume9000_dist2_g2g3_20261015.log` |

#### 合同核对（env / agent dump）

- `sub_terrains`：`scattered_boxes`（当前默认）保留，非 strict-E 的 `discrete_obstacles`；与 10-14 首启一致。
- `rewards.foot_swept_clearance_gaussian`：`weight=+2.0`、`force_threshold=15.0`、`sole_z_offset=-0.035`、
  `lookahead_frames=4`、`target_clearance=0.02`、`clearance_std=0.06`；`disable_terrain_type_names`
  仍为 `(flat, rough, rough_pyramid_slope, long_slope_course)`。
- `rewards.residual_rate_low_ref_vel_xy`：`weight=-3.0`，`max_ref_lin_vel_xy=0.1`（**瞬时**门，非 EMA）。
- `foot_edge_margin=null`；`left/right_edge_guard_scanner` 沿用 10-14 首启配置。
- `agent.policy.adaptor_hidden_dims=[2048,1024,1024]`（Actor-L）；`desired_kl=0.01`；
  `adaptive_lr_min=1e-5`；`adaptive_lr_max=2e-4`；`learning_rate=1e-4`。

#### 当前读数（10-15 ≈11:35 一带）

| 项 | 值 |
|---|---:|
| iter | **9613 / 39000**（本地已跑 613 iter） |
| Iteration time | ≈9.27 s |
| Time elapsed / ETA | 01:28:37 / 07:06:23 |
| `Episode_Reward/foot_swept_clearance_gaussian` | ≈0.47（与 10-14 iter 400 首启读数一致，未见 hot-resume 断层） |
| `Episode_Termination/motion_time_out` | ≈0.55（scratch 分支中期典型区间） |

#### 使用注意

1. **run_name 里的 `scratch` 只描述训练起点语义**（相对 hot-resume E `model_22249` 分支而言），本次启动实际是
   `--resume` 到 10-14 首启 m9000；查 TB 或做 ckpt 对齐时**不要**按目录名把它当纯 scratch 曲线看。
2. 有效 iteration 上限 **39000** 来自 `agent.yaml.max_iterations=30000` + 继承 iteration 9000；stdout 的
   `Learning iteration X/39000` 是唯一权威进度读数。
3. 与 GPU0,1 上 10-14 的 strict-E SweptClr hot resume（终点 `model_28500`，历史Baseline F）
   构成 **同 reward / 不同 terrain 起点** 的对照；本条完成后走同一 `v8n8_test_unseen_seed42` 与 v9
   slow-pool schedule 出正式分桶，勿与早期 TB 曲线混比。


#### 2026-10-18～19：末点横评与 Baseline G 确认

本run完成至 `model_38999.pt`，2026-10-19用户指定为 **Baseline G**，接替F。
训练合同仍是33列旧scattered_boxes、无easy replay、全身29维Actor-L残差；不追改为新35列。
v8n8共20758集、v9 train slow-pool共4096集，均按同schedule逐批核验并完整合并。

| suite / checkpoint | success | hard fail | 无踢碰成功proxy | kick/valid ep | touchdown support | slip | MPJPE-L | Vel / Acc误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v8n8 F m28500 | 91.671 | 3.319 | 32.007 | 1.2948 | .8137 | .05803 | 37.666 | 7.679 / 2.447 |
| v8n8 Swept scratch链 m38999 | **92.572** | **2.910** | **34.271** | **1.2224** | **.8209** | **.05650** | 37.492 | 7.400 / 2.338 |
| slow F m28500 | 75.391 | **1.758** | 31.543 | 1.2036 | .8169 | .04491 | **35.487** | 4.820 / 1.423 |
| slow Swept scratch链 m38999 | **77.051** | 1.904 | **35.254** | **1.1125** | .8174 | **.04387** | 36.712 | 4.739 / 1.378 |


Vel/Acc单位为mm/frame、mm/frame²，不除dt。slow为训练动作低速诊断，非held-out motion泛化。
G相对F：v8n8 +0.901pp、hard-fail −0.409pp；slow +1.660pp，但hard-fail +0.146pp，MPJPE +1.225mm。
长楼梯68.01→71.97%、inverse90.72→92.09%、random_grid92.24→94.48%；
slow stairs66.60→71.88%、rough73.63→76.95%，但random inverse70.51→68.55%、inverse73.24→72.46%。
因此总体有收益，并非所有分桶更好。两者起点、地形、训练步数不同，不是单变量因果消融。
用户选型规则：成功率相差约1pp时优先稳定性，不只按success排序。

结果：本run `evals/cross_attn_v8n8_m38999_final_metricsv2_20261018/merged/` 与
`evals/cross_attn_slowv9_m38999_final_metricsv2_20261018/merged/`。

#### 完整clip与MjLab：完成率通过，接触和风格仍有代价

| 同Isaac完整轨迹64集 | F m28500 | Swept m38999 |
|---|---:|---:|
| success / hardfail | 100% / 0% | 100% / 0% |
| 无踢碰成功proxy | 23.44% | 25.00% |
| kicks / episode | **11.484** | 12.922 |
| kicks / minute | **13.578** | 15.278 |
| repeat kicks总数 | **63** | 68 |
| touchdown support | .84912 | .85111 |
| slip(m/s) | .03638 | .03630 |
| MPJPE-L(mm) | **37.559** | 41.814 |

结论：短测优势没有变成完整轨迹的全面优势。Swept长clip踢碰频率约+12.5%、MPJPE约+11.3%，
虽然无踢碰成功多1集且支撑/滑移接近，不能声称总体更稳定、更保留风格。该次评测尚未选型；10-19用户随后指定G为新基线，仍保留上述代价。
这也说明不能将“所有clip完成”与“提前避障且少磕碰”混为一谈；完整clip仍只有8条独立motion，
实际tile越界与混合mesh合同未完全验证，不作强泛化结论。

补充同motion cluster配对bootstrap（5000次、seed42，重采样motion并保留每motion的全部episode）：

| Swept−F | success差(pp)，95%区间 | hardfail差(pp)，95%区间 | motion clusters |
|---|---|---|---:|
| v8n8 | +.901，[+.605,+1.187] | −.409，[−.631,−.192] | 2048 |
| slow | +1.660，[−.903,+4.395] | +.146，[−.293,+.562] | 128 |

区间只衡量固定policy、固定seed评测池的motion抽样不确定性，不是重复训练seed置信区间。
slow差值尚不稳健；网络、reward、地形和优化归因仍需各自证据，不能从success差反推advantage冲突。

MjLab progress-v2 中 F/G 均64/64、hard-fail=0；contact sync .57243/.60681，cross-track .22993/.23072m。
仅8条独立motion，native mesh未认证完全一致，不以小池100%代替正式评测或真机泛化结论。

结果：本run `evals/fullclip_slow64_m38999_metricsv2_20261018/modes/normal/` 与
`evals/lab01_fullclip64_m38999_progressv2_20261018/`。

#### 三种障碍分布专项

固定32 motion×L2/5/8，每组96集、单mesh seed，behavior complete96、invalid0。

| 地形专项 | 策略 | success | hard fail(集) | 无踢碰成功proxy | kicks总数 | repeat | support | slip m/s | MPJPE-L mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| discrete | F@28500 | 96.875% | 0 | 61.46% | 54 | 4 | .93296 | .01926 | 29.70 |
| discrete | Swept@38999 | 96.875% | 0 | 63.54% | 79 | 5 | .90978 | .01881 | 31.78 |
| 历史boxes | F@28500 | 87.500% | 1 | 25.00% | 184 | 16 | .85305 | .02444 | 35.80 |
| 历史boxes | Swept@38999 | 90.625% | 1 | 34.38% | 152 | 9 | .86421 | .02265 | 37.02 |
| 修订boxes | F@28500 | 95.833% | 0 | 67.71% | 44 | 3 | .95262 | .02024 | 30.46 |
| 修订boxes | Swept@38999 | 96.875% | 0 | 70.83% | 44 | 2 | .94790 | .01938 | 32.08 |


旧boxes上G−F success +3.125pp，motion-cluster bootstrap 95%区间[−2.083,+8.333]pp；
旧boxes L2/5/8：F96.875/84.375/81.250%，G96.875/96.875/78.125%，高难桶并非一致提升。
修订boxes同时改变高度、堆叠、平台与实际密度，同level不是同物理难度；旧版保留为压力测试。
G在discrete的踢碰54→79、support下降，三类地形MPJPE也均高于F，不宣称全面更稳定。
汇总证据：`logs/automation/project_autopilot/obstacle32_cross_policy_results_20261019.json`。

#### std、KL/LR与advantage：已有结论及证据边界

完整stride1 TB覆盖绝对step9000–38999；首次std/min<.07为24062、<.03为25615，
均是left_wrist_yaw，不是右踝。末点左腕std=.013004，右踝pitch=.114396。
最后500 update：左腕占mean-KL约81.5%，LR floor占95.6%，平均LR≈1.023e−5。
task/style/physics advantage std≈.13308/.43373/.19312；两两相关≈.51172/.19509/.20299；
旧梯度cosine≈.49307/.20494/.25569，不支持持续全组冲突。
但粗分组不能分开rate与tracking；旧诊断独立标准化、未完整复现实际clipped surrogate，且是rank-local抽样，
不能视为Adam实际参数更新归因，不能断言rate就是瓶颈原因。

左腕yaw残差置零的eval-only fullclip64：完成率不变，kick/min15.278→15.370、
support .85111→.84479、slip .03630→.03736，没有全面改善，不据此删除关节或绕开其KL。
单维小std不等于策略已坏；末点正式评测仍胜F，但KL集中/低LR说明后期优化受限。
两项mean-consistency loss继续0/0；不冻结std，不凭相关性放松rate/tracking。
仍缺reward级实际clipped-surrogate共享梯度、接触前可见性对齐的输入干预、多seed/丰富长轨迹验证。
历史中期checkpoint缺失导致部分新指标无法补测，不用其他run的同名权重替代。

#### 2026-10-20 22:30：Baseline G 单条快走 L6 上楼梯配对录像

用户观察G线DAgger m12500与PPO m15000均有类似基座晃动后，指定直接录制本Teacher
`model_38999.pt`，用于区分教师行为与蒸馏迁移差异。本次只录一条，不启动训练或批量评测。
复用学生的清单 `logs/automation/lab01_record_dagger_m12500_briskL6_20261020/episode_manifest.json`：
`BG_Brisk_walking_00525`、start0、inverse_pyramid_stairs L6、variant15、seed42、500控制步。
在外仓库运行 `scripts/record_videos.py --role teacher --checkpoint-file <本run>/model_38999.pt
--episode-manifest <上述清单> --terrain-pack unseen --terrain-variants 8 --seed 42 --max-steps 500
--fps 50 --video-width 640 --video-height 480 --device cuda:0 --out-dir <新目录>`。
物理GPU1，ws_env_0001 Python、MUJOCO_GL=egl；同前左跟随相机/参考ghost、摩擦与action scale，
确定性Teacher均值动作、真实特权height/F​​ootQ输入，不以Student输入替代Teacher。
session=`pecp_lab01_record_teacherg_m38999_briskL6_g1_20261020`；
stdout=`logs/automation/lab01_record_dagger_m12500_briskL6_20261020/teacher_g_record.log`。
外仓库输出 `outputs/videos/v6_brisk_L6_inverse_teacherg_m38999_paired_20261020/`，
success下MP4已保存，ffprobe确认640×480、50fps、500帧、10.00s。success仅表示无硬终止，
不据此提前认定教师更稳或已证实晃动成因；与两条学生视频交由用户配对观看。
未改源码/权重、未停止GPU0学生批量录制或GPU2–7训练。

#### 2026-10-20：G快走上楼梯稳定性时序诊断与残差滤波反例

用户确认G、其DAgger与PPO学生在相同MjLab快走L6上楼梯片段均有晃动，授权完成配对诊断。
旧教师核实为旧Tok5 m7999的标签源 `09-11_16-21-22@32499`（非F）；与本G m38999
在当前Isaac/MjLab runtime分别比较。原快走00525的L4/L6/L8 inverse（上楼梯）、同动作flat，
另两条按名称选择的快走00001/00003各L6；seed42、variant15、start0、各500步。
双引擎×两教师×6回合=24，另G在MjLab原动作L6/L8/flat上测试残差EMA α=.8/.5共6回合。
全部30回合、15000控制步完整且无硬失败；同引擎两教师参考状态逐帧最大差<1e−5，validation PASS。

统计1–10s、排除初始1s；采用实际物理关节目标而非仅raw Δa。
原L6旧→G：Isaac最终目标变化率RMS 3.2997→3.8453rad/s、基座RP角速度误差RMS
.4503→.5026rad/s；MjLab分别3.3515→4.3982、.5361→.6555。5个上楼梯回合均值也有类似趋势。
但去均值RP姿态摆幅并未一致增加（原L6 Isaac 2.2158→1.9948°，MjLab2.4730→2.5069°），
因此更准确的退化是**指令修正更快/角速度误差增大**，不笼统认定所有动作摆幅更大。
Isaac六回合正式behavior旧→G：kick3→2、TD support .91892→.96330、slip .03223→.03469；
没有支撑全面恶化证据，原L6落脚前已有较大角速度误差，不能简单归因落脚碰撞后才开始晃。

仅评测滤波保持SONIC动作不变；α=.5在MjLab原L6把物理残差变化率2.8623→2.2186，
但最终目标变化率4.3982→4.7322、接触期ankle水平速度代理.08637→.13469m/s；
α=.8也未形成明显综合改善。两者不建议直接部署，不把滤波结果当训练时均值平滑已经有效。

建议下一版独立目标包：温和的**最终合成均值**连续步约束（考虑joint scale、无sample/σ、排除reset），
加单独的参考相对基座RP角速度deadzone/Huber项，保留G swept/支撑/跟踪与全身残差。
G已有pelvis参与的upper-angvel，但8body平均、std3.14；不是完全没有基座约束。
不据本次直接加重接触罚、改clearance门控/动作维度/std，权重仍需实际surrogate梯度校准。
新方案尚未实现/训练验证，仍须正式v8n8/slow、完整clip与接触前行为验收，不能声称已达修复目标。

会话：GPU0 `pecp_stability_isaac_teachers_g0_20261020`（完成）后接
`pecp_stability_lab01_filter_g0_20261020`；GPU1 `pecp_stability_lab01_teachers_g1_20261020`。
产物 `logs/automation/teacher_stability_probe_20261020/`，含双侧schedule/source hash、原始NPZ、
CSV时序、逐集metrics和checkpoint/code SHA256。逐步记录默认关闭，CPU回归2 PASS。
具体数据、定义、复现及修改建议见稳定性诊断（归档路径 `perceptive_sonic_teacher_stability_diagnosis_20261020.md`）。
原GPU2–7三路训练未启停、未改reward/loss，外部MjLab仓库未修改。
只含3条独立motion、一个seed；跨引擎mesh未逐点认证，PKL/NPZ参考角速度不完全相同，
结论主要依据各引擎内部对比，不将时序相关解释为单项reward因果。

### 2026-10-16：PPB Stage-1 + Baseline-E lower + swept/sidecar，legs-only scratch（GPU6,7）

用户授权在 GPU6、7 起双 rank，**每 rank 8192 env / 2048 motions**。这是一个新独立 task 的目标包实验，
用于验证 PPB 根部目标与其运动平滑/接触代价，配合本仓库 lower style、未来路径净空及参考接触事件，
是否能在限制上半身残差后改善地形完成率。相对 Baseline E/F 同时改变多项奖励与动作自由度，
**不能把最终表现差异归因于其中单独一项**；后续仍需同一正式 schedule 与 E/F 对照。

| 项 | 配置 |
|---|---|
| task | `Unitree-G1-29dof-Perceptive-Sonic-Teacher-PPBStage1-SweptSidecar-LegsOnly` |
| experiment | `g1_perceptive_sonic_teacher_ppb_stage1` |
| run_name | `ppbstage1_lower_sweptw2_sidecar_flatid03_legs_actorl_v9_env8192_motion2048_30k_scratch_dist2_g6g7` |
| tmux | `pecp_teacher_ppbstage1_lower_swept_sidecar_flatid03_legs_dist2_g6g7_retry1` |
| 启动时间 | 首启 2026-10-16 14:56；修复后重试 14:58（UTC+8） |
| 初始化 | **scratch**，`agent.resume=false`；不读 Teacher checkpoint / optimizer，SONIC 基座冻结 |
| 规模 | 2 ranks；各 8192 env / 2048 loaded motions；全局 16384 env，MotionLib catalog 分片；seed 42/43 |
| Motion | `combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train`；G1 encoder、`sonic_release`；family/adaptive sampling 关闭 |
| 网络 | 本仓库 FootQ Teacher Actor-L `[2048,1024,1024]`，TripleGAE；不是 PPB Student 网络 |
| 动作 | 仅 12 腿关节 Δa；腰与双臂 17 关节残差恒零、执行冻结 SONIC 输出（不是锁死关节姿态） |
| policy std | 活跃 12 维 init `.05` / min `.001` / max `.5` |
| flat_identity | 开启，coef `.03`，全 height-map variance `<1e-4`，与 Baseline E 相同门控；作用于 12 维残差均值 |
| 地形/课程 | strict-E `TerrainGenerator`，33 方格列 + `discrete_obstacles`；PathProg050 晋级阈值 `.5`；旧 reward-based `r3a_gates` 关闭 |
| episode/RSI | 20s；RSI XY rebase=True；horizon sampling=True；TCRS max horizon=1000 |
| 预算 | 30000 iter；rollout 24，每全局 iteration 393216 transitions；save_interval=500 |

#### 奖励与 loss 合同

共 **19 项 env reward**，各项仍按本仓库 RewardManager 的 step-dt 方式计入：

| reward | weight |
|---|---:|
| `track_root_lin_vel` | +1.0 |
| `track_root_orientation` | +0.5 |
| `floating_anchor_xy` | +0.5 |
| `track_sonic_lower_pos` | +0.5 |
| `track_sonic_lower_ori` | +1.0 |
| `track_sonic_lower_lin_vel` | +0.5 |
| `track_sonic_lower_ang_vel` | +0.5 |
| `sonic_relative_action_rate` | −0.05 |
| `residual_rate_low_speed` | −3.0 |
| `joint_limit` | −10.0 |
| `foot_slip` | −2.0 |
| `foot_stumble` | −15.0 |
| `undesired_contacts` | −3.0 |
| `feet_acc` | −2.5e−6 |
| `is_terminated` | −30.0 |
| `illegal_out_of_window` | −3.0 |
| `contact_duration_shortfall` | −6.0 |
| `extra_contact_rising_edge` | −12.0 |
| `foot_swept_clearance_gaussian` | +2.0 |

- lower 四项直接复制 Baseline E 的核宽/deadzone 配置；三项 sidecar 同样继承 E。
- `residual_rate_low_speed` 使用 PPB 的参考水平速度 `<0.18 m/s` 门；不是 E/F 的 `<0.10` 门。
- swept：4 帧、target `.02`、std `.06`、sole offset `−.035`、actual-air `|Fz|<15N`；flat/rough/rough-pyramid-slope/long-slope-course 关闭。
- TripleGAE：root 三项→task；lower 四项 + 两项 rate + feet_acc→style；其余九项→physics/safety。
- 无额外上半身 tracking；无全局 residual magnitude/velocity/acceleration loss；upper-waist magnitude 与 patch recon loss 为零。

#### 启动记录及修复

首启在两个 rank 导入新配置时均报 `AttributeError`：从 Isaac `configclass` 类对象复制 inherited reward 字段。
尚未进入训练；已改为从 `PerceptiveSonicR3AKBUnifiedSidecarPosTrackR0D2cRewardsCfg()` **实例** deepcopy。
首启日志保留在 `logs/launch/pecp_teacher_ppbstage1_lower_swept_sidecar_flatid03_legs_dist2_g6g7_20261016.log`。
原会话已回到 shell，未清理；重试用新 `_retry1` 会话。重试前 GPU6/7 无 compute process；没有停止其它训练。
修复后纯 reward math 单测 **6 passed**。

以下命令直接放入上表 tmux，未新增训练 `.sh` wrapper：

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=6,7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
export PERCEPTIVE_SONIC_MOTION_ENCODER=g1
export PERCEPTIVE_SONIC_CKPT_VERSION=sonic_release
export HYDRA_FULL_ERROR=1
export TMPDIR=/tmp/pecp_ppbstage1_dist2_bo837d_f
set -o pipefail
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Teacher-PPBStage1-SweptSidecar-LegsOnly \
  --num_envs=8192 --max_iterations=30000 --seed=42 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_ppb_stage1 \
  --run_name=ppbstage1_lower_sweptw2_sidecar_flatid03_legs_actorl_v9_env8192_motion2048_30k_scratch_dist2_g6g7 \
  --logger=tensorboard \
  agent.resume=false \
  env.episode_length_s=20.0 \
  env.commands.motion.max_num_load_motions=2048 \
  env.commands.motion.motion_family_sampling=null \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.commands.motion.rebase_rsi_xy_to_env_origin=true \
  env.commands.motion.sample_start_with_episode_horizon=true \
  env.commands.motion.tcrs_max_horizon=1000 \
  env.scene.terrain.terrain_generator.use_cache=false \
  2>&1 | tee logs/launch/pecp_teacher_ppbstage1_lower_swept_sidecar_flatid03_legs_dist2_g6g7_retry1_20261016.log
```

#### 启动验收（2026-10-16 15:01，UTC+8）

- run 目录：`logs/rsl_rl/g1_perceptive_sonic_teacher_ppb_stage1/2026-10-16_14-58-49_ppbstage1_lower_sweptw2_sidecar_flatid03_legs_actorl_v9_env8192_motion2048_30k_scratch_dist2_g6g7`。
- 两 rank 已同步参数并完成 **`Learning iteration 0/30000`**，继续推进至 **iter 5**；未见重试后的 Python traceback。
- iter0：collection **6.887s** / learning **4.151s**，KL **0.0056**，value loss **0.0711**，std **0.05**；iter1 总耗时 **8.05s**。仅为起训验收，不能据此判断最终效果。
- stdout 两个 RewardManager 均列出 **19 active terms**；两个 rank 分别从 18562-motion catalog 的 `[0:9281]`、`[9281:18562]` 分片各加载 **2048 motions**。env count 各 **8192**。
- 已核对落盘 `params/env.yaml`、`agent.yaml`：Actor-L、active legs **12**、std 向量长12、flat identity `.03` / `variance` / `1e-4`、19项权重、train horizon/RSI 合同、strict-E `TerrainGenerator` 33列 / `discrete_obstacles` 均符合预期。
- stdout “Ignoring unsupported algorithm config keys … flat_identity_gate_mode” 不代表门控失效：该参数由 **runner** 读取并调用 `compute_flat_mask`，不传给 PPO 构造器；落盘仍为 `variance`。



#### 2026-10-19：末点正式验收与路线决策

因LR长期贴底由用户停止，使用 `model_28749.pt`，不假定跑满30k。
run实体已归入共同Teacher根目录 `g1_perceptive_sonic_teacher_delta_a_intent/`，旧PPB路径保留软链接。
合同仍为strict-E 33列discrete、无easy replay、每rank8192env/2048motion、12腿残差/17腰臂SONIC直出。

| 新版同款评测 | PPB m28749 | Baseline G m38999 |
|---|---:|---:|
| v8n8 success（20758集） | 92.30% | **92.57%** |
| v8n8 hard-fail | 4.09% | **2.91%** |
| v8n8 无踢碰成功proxy | 26.85% | **34.27%** |
| v8n8 slip (m/s) | .06325 | **.05650** |
| slow success（4096集） | **83.81%** | 77.05% |
| slow hard-fail | 2.27% | **1.90%** |
| slow 无踢碰成功proxy | 32.52% | **35.25%** |
| slow touchdown support | .79459 | **.81744** |
| slow slip (m/s) | .04899 | **.04387** |

本run `evals/cross_attn_v8n8_m28749_metricsv2_20261019/merged/`、
`evals/cross_attn_slowv9_m28749_metricsv2_20261019/merged/`均全量合并。
MjLab `evals/lab01_fullclip64_m28749_progressv2_20261019/`为64/64、hard0，仅8条独立motion。

TB覆盖0–28749。最后500 update左踝pitch std均值.007607、末.007634，右踝末.081204；
左踝占mean-KL85.11%，LR floor占99.4%。组间advantage相关.59413/.22597/.23384，
旧梯度cosine .62987/.33407/.34756。仅腿部也发生单维KL集中，不支持“只删腕部即可解决”。
本实验同时改reward、动作维度、初始std和motion配比，不是独立reward消融。

**用户视频验收**：PICO SMPL `vr_motion_20260924_170054_2236f`，L5 inverse_pyramid_stairs，
seed0，从5s至动作结束，用户实际观看认为PPB leg-only不如Baseline G。
对应录像在各run的 `pico_smpl_l5_from5s_full_m28749_ppblower_20261019` 与
`pico_smpl_l5_from5s_full_m38999_baselineg_20261019`。

**决定：不晋升PPB，后续继续以G的全身残差架构和目标迭代。** 保留PPB checkpoint、正式结果与视频作历史对照。
慢速通行率提高但接触/滑移/失稳代理更差，不自动搬用整包reward；单条视频也不证明所有任务中腿部残差必然更差。

### 2026-10-16～17：下一版Teacher公共代码合同

以下变更只作用于采用相应配置的新训练，不追改历史run快照。

#### 1. Eval：同时衡量地形通过、动作风格和接触前行为

保留原有 **terrain success / hard-fail / progress** 作为本仓库主口径；不引入 SONIC 论文 SR。
新增指标为诊断，不替代 terrain success，也不是新增训练 reward。

| 类别 | 新增/明确口径 | 解读边界 |
|---|---|---|
| SONIC Table 4 连续跟踪指标 | 14 个 body 的 pelvis-relative **MPJPE-L (mm)**，world-position 一/二阶差分误差 **Vel dist (mm/frame)**、**Accel dist (mm/frame²)**；另报 upper / legs 分组与 local dynamics 补充指标 | 参考是固定 episode placement 的原始 motion，不是逐帧 robot 重锚/地形修正参考；仅减 pelvis 平移，不做旋转/Procrustes 对齐；差分不除 dt，必须控制采样频率 |
| 无碰撞与提前抬脚 | collision-free terrain success、无踢碰通过 encounter、首次接触前抬脚提前量、首接触净空 | encounter 是每脚空间锚定的接近窗口，不是 mesh 障碍物 ID；没有首次接触的无碰撞通过不能伪造“接触提前量” |
| 反复碰撞与受阻 | kick events / repeat kicks、blocked time / longest blocked stretch | 持续刮碰通过 release/debounce 合并，不把每帧都算一次踢碰 |
| 接触和姿态稳定 | touchdown support、stance slip、body tilt、instability proxy / termination | support 来自 mesh 查询的足底 3×3 patch，不依赖 legacy edge-guard scanner；proxy 与实际摔倒终止分别保留 |
| 有效性与长时暴露 | valid/invalid、censored encounters、实际暴露时长、long-horizon eligibility | 未完成/无效 encounter 不计成功；原 schedule 若只有 10 s，不能据此给出 ≥20 s 长时失稳结论 |

实现：`eval/sonic_metrics.py`、`behavior_metrics.py`、`behavior_observer.py`，接入 `run_eval.py`、
`metrics_core.py`、`results.py` 与 `scripts/perceptive_sonic/merge_eval_batches.py`。
接触前诊断 `--behavior-metrics` 默认开启，会增加 mesh-query 开销；逐 episode 和 merged 输出均保留诊断及有效计数。
历史 summary 不含新指标，**不能靠重新 merge 旧结果补出它们**，须重跑 rollout。新旧协议/缺失批次不能混合汇总。

#### 2. 默认训练地形：35 列 square，同时保留 discrete 与修正版 boxes

- 当前 `PECP_SONIC_SQUARE_TERRAIN_CFG` 从原 **33 列增加至 35 列**；保留原 square bank 与 scattered boxes，
  新增 **2 列 `discrete_obstacles`**。tile 仍为 10×10 m，没有为本 square 配置混入 long-strip。
- Boxes 出生净空平台宽度改为 **3.0 m**，与 discrete 的平台参数一致；旋转箱体用保守外接范围避让平台/边界。
- `height_cap(d)=0.05+0.15d` m，限制的是**包含堆叠后的最高表面**；不是只随难度改变高度均值。
- 难度 `d≤0.5` 禁止堆叠；之后堆叠比例逐步开放，至 d=1 的目标上限 22%，仍受高度和放置约束。
- 地面箱体放置最多尝试 80 次，失败就跳过、不强行重叠补数量；请求密度 12–125 不保证等于实际箱体数。
- 冻结的 `PECP_SONIC_BASELINE_E_TERRAIN_CFG` 保留历史 **33 列 + discrete** 合同；正式旧 schedule 的
  eval terrain 不跟着新训练地形自动替换。两种地形的泛化价值应另分桶验收，不能只凭 discrete 的正式测评下结论。

实现：`terrain_cfg.py`、`terrains/scattered_boxes.py`。默认混合地形和历史 E/F 不同，不能再称一比一复刻 E/F。

#### 3. 默认课程：能力等级与 25% easy replay 分离

每次 reset，以 **25% 概率**独立选择 L0–L2 均匀采样；其余按原有能力课程。
保存 `_terrain_competence_levels` 和 `_terrain_easy_replay_episode`：easy episode 的成功/失败
**都不参与下一次课程升降级**；离开 easy replay 后恢复能力等级。普通课程刚好处于 L0–L2 的 episode 仍正常计分。

不换 terrain type/column，只换 row 并同步 origin，之后仍走既有 RSI/TCRS 重置；回放样本仍参与 PPO/DAgger，
不是从训练数据中过滤掉。25% 是 reset 分支概率，非 rollout 帧固定占比；加上正常课程的低等级，最终 L0–L2 占比可高于 25%。
共享 PosTrack 默认 curriculum（包含其继承的 Student / PPB）显式设置 `easy_replay_probability=0.25`、
`easy_replay_max_level=2`；函数默认 p=0 保留历史 snapshot 缺省参数语义。Eval/Record 关闭 terrain-level curriculum，
不扰动 schedule。诊断区分 competence level / rollout level / active replay fraction。

#### 默认stumble回退，均值平滑暂缓

默认stumble恢复旧函数；新接触力度/历史覆盖函数保留为可选实现，下一版不默认启用。
residual mean / final mean temporal consistency虽已实现并曾拟议0.2/1.0，后续用户决定暂缓，
有效系数保持 **0/0**，旧sampled-action rate reward保留。不冻结std，不凭reward数值或advantage相关性归因。
是否启用须先采集rate/tracking各自实际PPO surrogate在共享参数上的梯度证据；G/PPB结论已归入对应实验。

### 2026-10-19：PathHeightPred 四头辅助预测正式开训（GPU6,7，35k scratch）

用户手动授权在 GPU6,7 启动下一 Teacher：1024-D 融合输入 + Actor-L 规模四任务辅助预测。
本节记录最终实现与起训验收，取代先前待训原型；实际motion规模以此为准。

#### 网络、标签与loss

原`z_t=concat(e_h,ctx,e_a,e_p)`（4×256=1024）分出独立辅助MLP；隐藏层直接复用
`adaptor_hidden_dims=[2048,1024,1024]`配置，**不共享Actor-L权重**。辅助主干及四头共5,521,676参数。
原Actor-L→Δa→冻结SONIC控制路径不变；辅助梯度进入TerrainCNN/attention/四路投影，不直接更新原Actor-L trunk。

| 辅助头 | 输出与定义 | 初始loss系数 |
|---|---|---:|
| 参考未来足路径高度 | 左右各4点共8维；同脚重锚，[0,.1,.2,.3]s；terrain Z−当前sole Z，clip±.5m/0.1m；不再输出max | 0.5 |
| 下一控制步实际足下高度 | 2维；t+1实际足XY查询mesh，减t+1实际sole Z；clip±.5m/0.1m，sole=ankle Z−.035m | 1.0 |
| 下一控制步实际足接触 | 2个logit；当前net force范数>15N为contact=1，否则0；BCEWithLogits（二分类交叉熵，非MSE），允许双支撑 | 1.0 |
| 下一控制步局部height scan | 256维；原16×16 yaw-aligned/前偏移scanner；`pos_w.z−hit_z−.5`再clip[-1,5]，米 | 0.2 |
| 独立Proprio真实线速度（保留） | 原e_p(256)经Linear预测body vx/vy/vz，三维MSE；不走四任务辅助主干 | 1.0 |

四头系数已按用户10-19后续指令更新为**0.5/1.0/1.0/0.2**，覆盖此前1.0/0.2/0.1/0.1初值；
接触始终使用二分类交叉熵，不是MSE。各任务按各自有效元素平均；该权重不是旧TB推导的最优值。
无FSQ/动作瓶颈；PPO、std、G同款reward、旧stumble/两rate均保持，两项mean-smoothing仍为0/0。
按用户决定**不额外输入实际执行动作**，四头统一读z_t。`mdp.last_action`是上一控制步动作，
不是尚未采样的本步a_t；因此next-state预测仍有策略探索/扰动的不可约误差。
不显式新增未来XY条件，h_ref压缩意图是否充分表达路径需实测；后三任务保持下一**控制步0.02s**，不是0.1s。

标签：`foot_future_path_height`为539维label-only payload（path16+state260+valid260+motion身份3），
借原`foot_scans`存储槽运输，不输入actor控制/critic分支。collection拷贝真实后继状态，PPO末步可正常监督；
done/timeout的post-reset观测、切clip/start、非连续time step及TCRS-invalid全部过滤；无命中/非有限逐元素mask。
没有把新episode初态当旧episode终态，也无跨rollout计算图。

诊断：分任务loss、米制RMSE、contact precision/recall/F1；保持当前值不变的persistence对照；
高度变化>5mm和contact转换位置单独记录误差/准确率及占比，防止复制捷径。
默认每50次update首minibatch，逐项比较weighted辅助与**实际clipped surrogate**在共享perception/
fused projections上的梯度norm/ratio/cosine，排除辅助头私有参数。是rank-local/allreduce前抽样，不是Adam更新归因；
zero-init动作头早期共享surrogate梯度可能为0，须同时看norm，不能盲读ratio。

验证：核心与兼容性CPU测试**79项通过**，包含普通PPO/三组GAE的双rollout真实update、标签拷贝/边界、
Actor-L辅助维度、共享编码器梯度、标签不泄露控制，以及旧FootQ/FSQ/history回归。
详细定义见辅助预测设计文档（归档路径 `perceptive_sonic_future_path_height_aux.md`）。

#### 实际启用的优化 loss（2026-10-19 核对落盘配置与实现）

依据本run `params/agent.yaml`、启动时PPO实现与实际update输出；不是按TB名称猜是否启用。
训练目标为下表各项加权和，**共10项**（PPO基础3项、残差约束2项、预测辅助5项）。

| 类别 / loss | 有效系数 | 形式与监督内容 | 主要更新对象 |
|---|---:|---|---|
| PPO policy surrogate | 1.0 | PPO clipped surrogate；task/style/physics分组GAE合成actor advantage | Actor及共享编码器、策略std |
| PPO value | 1.0 | clipped value regression（`use_clipped_value_loss=true`） | Critic |
| Entropy bonus | −0.0015 | 总loss减去0.0015×策略entropy，鼓励探索 | 策略分布/std |
| Flat identity | 0.03 | 平地图门控 `mean(mask × sum_j μ_residual,j²)`；全图height variance阈值1e−4 | Actor及共享编码器 |
| Upper/waist residual magnitude | 0.01 | 腰臂有效残差维度的mean square，始终开启 | 对应残差输出及上游 |
| Future path height | 0.5 | masked MSE，左右各4点共8维；[0,.1,.2,.3]s同脚参考路径重锚高度，不做max | 四任务辅助MLP/头及共享融合输入编码器 |
| Next actual sole height | 1.0 | masked MSE，下一控制步实际双脚XY对应的地形相对sole高度，2维 | 同上 |
| Next contact state | 1.0 | masked **BCEWithLogits**，左右脚2个独立二分类；不是MSE或互斥softmax | 同上 |
| Next local height scan | 0.2 | masked MSE，下一控制步16×16局部高程图，256维 | 同上 |
| Proprio velocity | 1.0 | body-frame真实vx/vy/vz MSE，3维，单位m/s | 独立速度头及e_p本体编码分支 |

预测头读取Actor-L输入前1024维融合向量，辅助梯度回到四路投影/感知编码器，
**不直接经过Actor-L动作trunk**；Actor控制路径仍由surrogate和残差约束训练。
路径/足下高度先clip±.5m再除以.1m，MSE在该缩放坐标上计算；scan为米制，速度为m/s。
各预测loss按各自有效元素平均，不把256维scan的维数直接乘进其系数。

**关闭项与统计辨析：**

- `residual_magnitude/velocity/acceleration_coef=0/0/0`：TB仍记录raw统计，不向总loss加权；
  原`action_rate_l2`和`residual_rate_low_ref_vel_xy`仍为env reward，通过advantage影响PPO，不是额外可微rate loss。
- `foot_patch_recon_coef=0`；`enable_foot_patch_recon=true`只因复用分支开关，实际target为`future_path_height`，不是旧足底patch重建。
- 两项mean-smoothing系数0/0，TCRS mean/waist identity均未启用；无旧FSQ dynamics predictor、RND或symmetry附加loss。
- 本Teacher未开启idle-speed identity gate（默认阈值0）；`flat_idle_identity`与`flat_identity`的raw统计相同，
  实际仅flat identity×.03计入，**不是两个identity都加.03**。
- KL、RMSE、F1、gradient norm/cosine等是诊断；KL用于adaptive LR，不是直接附加KL penalty。
  所有日志打印成“loss”的tag并不都参与反向传播。

#### 当前训练状态（2026-10-19 15:28，UTC+8）

本Teacher训练会话仍活跃，stdout已推进至 **1178/35000**，最新保存 **`model_1000.pt`**。
最近单步迭代9.89s、KL=.0128；5个预测raw loss分别为
path=.0388、next_sole=.0210、next_contact=.0551、next_scan=.0011、proprio_velocity=.0083，均有非零信号。
这些是带时间的运行快照，不替代正式eval，也不据早期loss下降宣布优于G。
近邻step1175：next sole RMSE=.0143m（persistence=.0129m），scan RMSE=.0326m
（persistence=.0128m），contact F1=.9825、转换位置accuracy=.7350，速度RMSE=.0913m/s。
因此当前预测误差尚未全面胜过“保持上一帧”的简单基线，需继续看变化位置、共享梯度与策略eval，不能只看F1高。
原Baseline G、F及PPB均为已停/完成历史对照，本次没有新启停、改参数或恢复巡检。

#### 启动合同

| 项 | 值 |
|---|---|
| GPU | **6,7** |
| run | `g1_perceptive_sonic_teacher_delta_a_intent/2026-10-19_12-08-50_postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_pathheightpred_square35_easy25_actorscale2048_1024_1024_env8192_motion4096_35k_scratch_dist2_g6g7` |
| task | `Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance-PathHeightPred` |
| EnvCfg | `PerceptiveSonicPathHeightPredEnvCfg`（仅覆盖 observations；reward/curriculum 继承 G 同款 `…PathProg050SweptClearanceEnvCfg`） |
| runner | `PerceptiveSonicTeacherPathHeight30kRunnerCfg`（policy=`…PathHeightActorCriticCfg`，algorithm=`…PathHeightPPOCfg`） |
| 初始化 | scratch；35k |
| 数据 | v9/train；双rank **每 rank 8192 env / 4096 motion**（与 Baseline G 一致，非初稿 2048）；family=null；adaptive=false；20 s horizon |
| 网络 | Actor-L `[2048,1024,1024]` + 独立辅助MLP同宽；四头 path8/next_sole2/next_contact2(BCE)/next_scan256 + 独立proprio速度头；FootQ；dist2 |
| 地形 | **35 列**（33 + `_EXTRA_DISCRETE_COLS`=2 的 `discrete_obstacles`）；scattered_boxes 等 7 基础 + discrete |
| 课程 | `terrain_levels`(`easy_replay_probability=0.25`, `easy_replay_max_level=2`) + `terrain_easy_replay` + `r3a_gates` |
| reward | **对齐 G，29 项逐字不变**；PPO 训练目标新增 5 辅助 loss：path 0.5 / next_sole 1.0 / next_contact 1.0(BCE) / next_scan 0.2 / proprio_velocity 1.0；两 mean-smoothing 0/0 |

启动命令（`python -m torch.distributed.run --standalone --nproc_per_node=2`，`--distributed --distributed_motion_shard`）：

```bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate sonic; source scripts/activate_oppo_grail_env.sh
export CUDA_VISIBLE_DEVICES=6,7
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
python -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --distributed --distributed_motion_shard \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-SweptClearance-PathHeightPred \
  --num_envs=8192 --max_iterations=35000 --headless \
  --experiment_name=g1_perceptive_sonic_teacher_delta_a_intent \
  --run_name=postrack_d2cv9_r0_footq_square_nohp_flatid03_oldnet_pathprog050_sweptclr_w2_pathheightpred_square35_easy25_actorscale2048_1024_1024_env8192_motion4096_35k_scratch_dist2_g6g7 \
  --logger=tensorboard \
  env.episode_length_s=20.0 env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_family_sampling=null env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false \
  env.scene.terrain.terrain_generator.use_cache=false
```

#### 开训前修复（新代码 bug，与启动命令无关）

首次启动在 env 构建阶段（ObservationManager 解析 obs term）即抛 `ValueError`：
`The term 'foot_future_path_height/targets' expects mandatory parameters: ['asset_cfg','torso_cfg','sensor_cfg','contact_cfg','path_kwargs'] ...`。
根因：`mdp.foot_path_and_state_targets(..., **path_kwargs)` 的 `**path_kwargs`（VAR_KEYWORD）被 IsaacLab
`manager_base.py:_resolve_common_term_cfg` 的 `inspect.signature` 静态校验当成名为 `path_kwargs` 的**必需参数**，
而 cfg 传入的是展开的 11 个具名键（`command_name/lookahead_frames/...`），名称集合不匹配即拒绝。
修复：把 `**path_kwargs` 展开为与 cfg 完全对应的显式具名参数（默认值不变，语义零变化）；
`tests/test_future_path_height.py` **13 passed** 无回归。

#### 首轮验收（≈12:12 读数）

| 项 | 读数 |
|---|---:|
| iter | **45 / 35000** |
| Iteration time | 13.40 s（iter 0） |
| Total timesteps | 393216（dist2 合计） |
| GPU6 / GPU7 显存 | 41884 MiB / 38632 MiB；util 89% / 96% |
| next_contact F1 / precision / recall | 0.9713 / 0.9757 / 0.9670 |
| next_height_scan RMSE / changed_rmse | 0.0366 m / 0.0475 m |
| proprio_velocity RMSE | 0.1138 m/s |
| valid fraction（contact/scan） | 0.9947 |
| 报错 | 无 Traceback / CUDA OOM / NaN |

run 目录已落 `model_0.pt` + `params/{env,agent,deploy}.yaml` + `git/oppo_grail.diff`；
launch stdout：`logs/launch/pecp_teacher_pathheightpred_sq35_easy25_m4096_35k_scratch_dist2_g6g7_20261019.log`。

#### 归因警示

新 task 相对 Baseline G 同时改了**网络**（四头辅助）+ **地形**（33→35列+discrete）+ **课程**（+25% easy replay）三项，
**不是纯网络消融**；效果归因时不能只算在辅助头上（aux 文档亦有同款警示）。

#### 2026-10-19：与 Baseline G 首启的同期 TB 对照（固定导出至1999）

按用户要求，用现有 `export_tb_scalars_csv.py` 导出全tag、stride=1的训练步CSV，
`--start-step-tag Loss/surrogate --end-step-tag Loss/surrogate --raw-tag-names`。
不使用wall-clock `/time` tag决定步数，不改训练、不启动测评。

| 导出对象 | 覆盖iteration | scalar列数 | 各run下文件 |
|---|---|---:|---|
| 新PathHeightPred（10-19_12-08-50） | 0–1999，2000行 | 669 | `tb_export/tb_scalars_stride1_trainstep_20261019_compare_early.csv` |
| G历史scratch首启（10-14_10-32-58） | 0–9023，9024行 | 588 | 同上文件名 |

10-14是G的0→9000训练段，不将10-15从9000恢复的曲线错当同期起步。
本次只比较共同0–1999区间；活跃新run在导出后仍会继续写入，CSV是固定时点快照。
两run落盘env核对：reward逐字段完全一致，每rank均8192env/4096motion；
但旧为33列历史boxes、无easy replay，新为35列修订boxes+discrete、25%easy，并新增预测网络/loss。

**共同末300 update（1700–1999）的算术均值**，不以末步波动代替趋势：

| TB训练指标 | G首启同期 | 新PathHeightPred | 判读 |
|---|---:|---:|---|
| motion_time_out | 70.76% | **80.38%** | +9.63pp；训练中走完motion比例，非正式eval success |
| bad_orientation | 9.93% | **4.92%** | −5.01pp，约减半 |
| persistent_path_no_progress | 15.08% | **8.65%** | −6.42pp |
| mean episode length（step） | 320.28 | **344.65** | +7.61% |
| terrain实际采样均值 | 7.328 | 5.709 | easy replay导致分布更容易，不能直接判新课表更弱/更强 |
| terrain能力等级均值 | 7.328（旧同采样等级） | 7.389 | 大致相当；新旧mesh同level物理难度仍不同 |
| foot_stumble reward | −0.24510 | **−0.15422** | 负回报减轻约37.1%，非独立碰撞次数 |
| foot_slip reward | −0.38018 | **−0.33884** | 负回报减轻约10.9% |
| joint position error | 0.17224 | **0.15007** | 降约12.9% |
| residual magnitude raw | 0.03866 | 0.03008 | 统计值，coef=0；更小不自动等于修正更有效 |
| swept-clearance reward | **0.48206** | 0.47096 | 略低；地形类型mask/采样比例改变，不能单看总奖励判优 |
| Actor LR | 3.9e−5 | 4.5e−5 | 新约高15.4%，均非持续floor |
| KL | 0.01460 | 0.01491 | 接近，无早期失控证据 |
| std/min | 0.13383 | 0.12442 | 两者均未坍缩，不能证明解决了后期瓶颈 |
| Critic explained variance | **0.94269** | 0.93327 | 新版略低，非所有优化指标均更好 |

早期优势并非只出现在最后300步：0–199时bad_orientation旧27.94%/新20.72%，
400–599时32.61%/24.29%，1000–1299时22.82%/8.48%；
同期motion_time_out分别54.49/61.13%、55.35/63.58%、61.88/76.22%。
这些滑动训练统计具有时间相关性，并非独立多seed样本；不作显著性推断。

**辅助预测是否已经帮到优化：有接入证据，但尚无独立因果证据。**
1700–1999新run raw loss：path=.03325、next_sole=.01687、contact BCE=.05060、
scan=.000998、velocity=.007061。scan RMSE=.03158m，仍高于persistence=.01277m，
所以不能将loss非零/下降直接解释为更好的未来预测或提前避障。

每50 update首minibatch诊断点（1700、1750、1800、1850、1900、1950）单独取均值，
不把CSV前值填充当成300次独立梯度采样。相对实际PPO surrogate的weighted辅助梯度：
path/sole/contact/scan在感知参数上的norm ratio约.056/.096/.188/.0006，
cosine约+.142/+.020/−.034/+.200；速度头不连接地形感知参数，该块ratio/cosine的0无方向含义。
共享投影上contact ratio约.395，cosine+.024，其余也未见大幅持续反向。
仅6个rank-local采样点且非Adam实际更新归因，不能宣称无梯度竞争或辅助项已独立改善控制。

**结论：整套新方案已有明确的早期训练收益信号，值得继续；尚不能宣布超越G或解决std瓶颈。**
25%低难度回放（本窗口实际active约26.06%）和更可学的修订boxes本身就可能明显提高这些训练指标。
当前同时改网络、辅助loss、地形与课程，不能把收益全归预测头；更低跌倒/受阻与更好跟踪是积极信号，
最终仍须相同固定v8n8/slow正式评测、接触/风格/长轨迹指标验收。

#### 本条后续验收

- 与G按相同新版v8n8/v9 slow schedule评测，展示success、hard-fail、motion/terrain/level分桶与有效计数。
- 联看抬脚提前量、repeat kicks、blocked、support、slip、tilt、SONIC风格；补完整clip与MjLab，不用短时成功替代整轨迹。
- 各预测头报告有效率、RMSE/BCE、contact F1，比较persistence及高度/接触变化位置，排除复制捷径。
- 检查实际clipped surrogate与各辅助loss在共享感知/投影参数上的norm/ratio/cosine，注明rank-local、零梯度与非Adam归因限制。
- 联看全部关节std、逐维mean/variance KL、LR floor和critic/advantage尺度；没有rate/tracking独立证据前不加均值平滑。

#### 2026-10-20：m8000 中期 v8n8 / v9 slow 测评启动

用户指定本run `model_8000.pt`（243751363 bytes），只做中期测评，GPU6/7训练保持运行，
不停止、不resume、不改变训练参数或Baseline G。采用本条PathHeightPred完整task及原agent dump，
确定性Teacher mean；复用G正式固定schedule、unseen legacy discrete mesh和新版behavior/SONIC指标。

| suite | GPU | schedule / 规模 | 本run下输出 |
|---|---|---|---|
| v8n8 | 0 | `v8n8_test_unseen_seed42/schedule_batches_4096`，6批20758集；v8/test、load4096 | `evals/cross_attn_v8n8_m8000_pathheightpred_metricsv2_20261020/` |
| v9 slow | 1 | `v9_train_slow_pool_0p2_0p6_unseen_nogaps_seed42/schedule_batches_1024`，4批4096集；v9/train、load1024 | `evals/cross_attn_slowv9_m8000_pathheightpred_metricsv2_20261020/` |

启动复用 `scripts/perceptive_sonic/launch_eval_teacher_batched_tmux.sh`；显式CKPT=model_8000.pt、
TASK=本节训练task、FULL_METRICS=1、TERRAIN_PACK=unseen、MOTION_ENCODER=g1、family=off，
RUN_SCRIPT/OUT_ROOT/GPU/MAX_LOAD_MOTIONS按上表；sonic环境与motion库由runner显式设置。
独立TMPDIR，错开25秒启动；未复用/覆盖历史评测目录。session分别
`pecp_eval_teacher_pathheightpred_m8000_v8n8_g0_20261020`、
`pecp_eval_teacher_pathheightpred_m8000_slowv9_g1_20261020`；日志
`logs/tmux/<session>_20261020_104510.log`（v8）及`…_20261020_104535.log`（slow）。
10:45启动核对：GPU0/1原无compute；v8已确认TeacherOnPolicy、m8000、agent overlay及legacy discrete地形。
现有Teacher双rank213887/213888和两路Student376648/376649、4504/4505均保持存活。
完整结果须逐批check并merge后与G m38999横评；当前不作部分结果排名，不声称超越G。
本次Isaac中期观察不等同训后/部署验收，m8000 MjLab及完整clip尚未执行；自动巡检仍暂停。

#### 2026-10-20：m8000 双suite验收与Baseline G横评——值得继续，但尚未胜出

新Teacher v8n8六批20758集、slow四批4096集均通过check-batch及指定m8000身份校验；
merged CSV行数齐全、episode ID唯一，与G m38999逐行motion/start、terrain/level/variant、spawn、
seed、scheduled steps、executed quota、policy_action及behavior/SONIC协议全部一致。
新结果目录见上节；G为10-15_09-58-52 run `cross_attn_{v8n8|slowv9}_m38999_final_metricsv2_20261018/merged/`。

| 指标 | v8 G38999 | v8 新8000 | slow G38999 | slow 新8000 |
|---|---:|---:|---:|---:|
| success | 92.57% | 91.58% | 77.05% | 77.20% |
| hard-fail | 2.91% | 3.85% | 1.90% | 1.86% |
| progress | .8708 | .8705 | .8610 | .8615 |
| 无踢碰成功proxy | 34.27% | 29.83% | 35.25% | 32.54% |
| kick / valid episode | 1.2224 | 1.4756 | 1.1125 | 1.2537 |
| repeat kicks总计 | 1517 | 2023 | 303 | 339 |
| touchdown support（behavior） | .8209 | .7857 | .8174 | .8053 |
| slip m/s（behavior） | .05650 | .05960 | .04387 | .04542 |
| MPJPE-L mm | 37.49 | 37.07 | 36.71 | 35.21 |
| velocity mm/frame | 7.400 | 7.494 | 4.739 | 4.735 |
| acceleration mm/frame² | 2.338 | 2.303 | 1.378 | 1.358 |

同motion-cluster配对bootstrap（seed42，5000次；非多训练seed）：v8新−G −.9924pp，
2048 clusters、95%区间[−1.3251,−.6683]pp；343集改善、549集退化，净少206成功。
slow +.1465pp，128 clusters、区间[−2.6129,+2.7832]pp；279改善/273退化，仅多6成功，不能称确定优胜。
v8新/G行为完整20567/20609集、invalid frames8173/8072，proxy按各自完整集作分母；slow均4096完整/invalid0。

| 地形成功率 | v8 G→新（差pp） | slow G→新（差pp） |
|---|---|---|
| discrete_obstacles | 96.63→96.44 (−.20) | 85.94→83.59 (−2.34) |
| flat | 97.22→96.53 (−.68) | — |
| inverse，上楼 | 92.09→91.41 (−.68) | 72.46→69.14 (−3.32) |
| long_slope_course | 74.12→71.80 (−2.32) | — |
| long_stair_course | 71.97→62.77 (−9.20) | — |
| pyramid，下楼 | 94.97→95.31 (+.34) | 71.88→74.61 (+2.73) |
| random_grid | 94.48→92.87 (−1.61) | 75.98→80.08 (+4.10) |
| random inverse，上楼 | 92.38→92.38 (0) | 68.55→68.95 (+.39) |
| random pyramid，下楼 | 96.24→96.73 (+.49) | 77.73→80.86 (+3.12) |
| rough | 94.58→93.65 (−.93) | 76.95→75.59 (−1.37) |
| rough_pyramid_slope | 96.73→96.48 (−.24) | 86.91→84.77 (−2.15) |

长楼梯新8000 hard-fail20.29%（G10.66%）、progress .7443，均为bad_orientation；
107集成功净损失来自长楼梯，约占v8总体206集差距一半。L11成功91.86→89.83%、L8 92.27→90.87%，
提示高难稳定性仍需补足，不能将短时progress几乎持平解释为已追平。

| 主要motion成功率 | v8 G→新 | slow G→新 |
|---|---|---|
| walk | 92.10→91.35 | 72.56→73.54 |
| jog | 93.30→92.14 | 98.44→100.00（n64） |
| injured | 89.60→88.79 | 80.92→68.09（n608，−12.83pp） |
| step | 71.72→68.18 | 79.17→84.38 |
| amass | — | 75.05→78.78 |
| wander | 100→100（n9） | 90.62→73.44（n64） |

slow的amass多74成功、step多10、walk多10，但injured少78、wander少11；总体持平掩盖运动分布权衡。
两套kick/集分别比G多20.7%/12.7%，support与slip均较差；MPJPE及部分加速度更低不能抵消接触退化。
提前抬脚配对比例上升（v8 .8856→.9028、slow .8269→.8515），平均lead却略短，且只对可配对子集有效，
不能据该比例单独宣布提前越障已改善。

**继续训练判断：建议继续，保留向30k推进的研究价值，不晋升基线。**
仅8k已在slow接近G末38999，且下楼/slow grid、部分motion和位置跟踪已显示局部潜力；
但v8、长楼梯和接触指标不支持当前替换G，也不能保证训练到30k必然反超。
最近stdout500-update窗口（末8323）KL均值约.01513、terrain约5.7207、bad_orientation .02184、
no-progress .05697；最新保存m8249的std范围.09874–.13319、均值.11707，actor LR2.25e−5、critic1e−3。
尚未见该保存点选择性std贴floor或LR恰好贴1e−5，但LR已低，需继续监测而非据均值宣称优化完全健康。
本窗口足下高度RMSE .00961m优于persistence .01319m；next scan RMSE .02799m反而差于persistence .01247m，
所以不能宣称所有预测头已有控制收益，更不能把多变量方案收益全归辅助头。

下一步建议约16k–20k同suite复评，重点长楼梯、高难、slow injured、kick/support/slip；再根据趋势决定30k价值。
若成功率差距缩小但接触持续退化，或LR长期floor且KL过高/分维std异常，应先诊断，不盲等30k。
此为分析建议，本次不新增评测、不改参数/35k原预算、不停止训练、不恢复巡检。
完整clip和m8000同身份MjLab仍未验收，不能据短schedule宣称长时/跨引擎优胜。


## 2026-10-28 SuperMimic HM 端到端接线短训练（非策略质量实验）

- 环境：`sonic_supermimic`，官方 Newton 碰撞 + MuJoCo-Warp 求解；目标环境冻结于 `2026-10-28_18-07-21_paper_f_actiondyn_anchorangvel_v9_Fterrain_noeasy_env8192_motion4096_28500_scratch_g4g5`。
- 目标：HM Teacher CNN/Actor 从零，冻结官方 SONIC，去掉 Actor 预测分支；WM 直接预测16×16 HM、状态、接触历史/时钟/关节加速度；解析29项奖励，想象门控平滑。不是PPO/BC训练。
- Session：`sonic_wm_hm_smoke_g0_20261028`；物理GPU0；原GPU2/3、4/5训练未动。Run：`logs/rsl_rl/perceptive_sonic_supermimic_hm/2026-10-28_pipeline_smoke_g0`。
- Motion：本仓库v9/train，family manifest off；2 env/4 motion。仅平地fixture、2次更新、H=3，WM隐藏层64×64用于接口检查；不能当成正式地形训练或性能结果。
- 启动入口：命名tmux内激活conda，显式设置CUDA_VISIBLE_DEVICES和PERCEPTIVE_SONIC_MOTION_LIBS；多行 `python scripts/rsl_rl/train.py --world-model`。关键参数：`--num_envs 2 --max-motions 4 --max_iterations 2 --buffer-steps 16 --warmup-steps 12 --wm-only-iters 0 --wm-window 3 --wm-batches 3 --wm-batch 8 --pi-batch 2 --horizon 3 --critic-epochs 1 --critic-minibatches 1 --wm-hidden 64 64 --save-interval 1 --plane-fixture --visualizer none`。
- Scratch，无resume。迭代0/1均完成Actor/Critic/WM更新并保存`model_0.pt`、`model_1.pt`；WM loss约3.0579→2.7405，Actor梯度范数0.0740/0.1501，Critic loss0.0585/0.2826。所有指标有限；短任务自动结束。日志：`logs/tmux/sonic_wm_hm_smoke_g0_20261028.log`。
- 29项解析奖励平地+timeout数值oracle最大加权每秒误差约2.4e-7。尚需完整地形同版oracle及恢复检查；尚未启动8192 env正式长训。


### 最终200Hz/源快照合同与恢复验收

早期短任务仅证明接口，后续已修正旧API法向力、新默认四元数、200Hz传感器采样及精确三角面查询。
最终结果不使用早期总力/镜像扫描/50Hz历史/插值网格的checkpoint。源contract SHA防止跨语义误恢复。

| 检查 | Session / 物理GPU | Run/结果 | 状态 |
|---|---|---|---|
| 最终完整地形2次更新 | `sonic_wm_hm_200hz_g0_20261028` / 0 | `logs/rsl_rl/perceptive_sonic_supermimic_hm/2026-10-28_200hz_source_final_g0/`，m0/m1 | 完成 |
| m1恢复、强制motion重载、继续iteration2 | `sonic_wm_hm_complete_g0_20261028` / 0 | `logs/rsl_rl/perceptive_sonic_supermimic_hm/2026-10-28_complete_resume_g0/model_2.pt` | 完成 |
| 7种F地形×L0/L11，14env/168转移 | 独立检查进程 / 1 | `logs/runtime_checks/sonic_supermimic_complete_oracle.json` | 29项奖励逐项通过，最大加权每秒误差4.2e-7 |

最终scratch：2env/4motion、v9/train、seed42，保留原12×33地形/课程、无easy replay；
WM hidden64×64、window3、3×batch8更新，Actor-L不缩小；H3/pi batch2，Critic1epoch/1minibatch。
这些缩小参数只用于验收。Actor和CNN从零；仅加载冻结SONIC，未加载PPO Actor/Critic/std/optimizer。
WM loss迭代0/1约3.4945/2.6261；Actor梯度范数.0413/.0788，Critic loss .0485/.4610，指标均有限。

原生入口命令保留多行python，未创建训练.sh包装器；最终scratch完整命令：

```bash
source /opt/ci/ws0001/miniconda3/etc/profile.d/conda.sh
conda activate sonic_supermimic
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
python scripts/rsl_rl/train.py --world-model \
  --num_envs 2 --max-motions 4 --max_iterations 2 \
  --buffer-steps 16 --warmup-steps 12 --wm-only-iters 0 \
  --wm-window 3 --wm-batches 3 --wm-batch 8 --pi-batch 2 --horizon 3 \
  --critic-epochs 1 --critic-minibatches 1 --wm-hidden 64 64 \
  --save-interval 1 --visualizer none \
  --log-dir logs/rsl_rl/perceptive_sonic_supermimic_hm/2026-10-28_200hz_source_final_g0
```

恢复检查同一入口，`--resume .../2026-10-28_200hz_source_final_g0/model_1.pt`、`--max_iterations 3`，
去掉`--wm-hidden`以验证从checkpoint自动重建，增加`--motion-resample-interval 2`强制走重载。
三个optimizer和normalizer/RNG恢复；仿真episodes/replay按原SuperMimic方式重建，不宣称完整仿真逐位续跑。
最终iteration2 WM loss4.1848、Actor梯度.1392、Critic loss.9263；新参考库/新初态下数值不能与scratch直接比优劣。
stdout分别为`logs/tmux/sonic_wm_hm_200hz_g0_20261028.log`和`sonic_wm_hm_complete_g0_20261028.log`。
未来参考直接由原MotionLib按id/frame重建，真实未来失败不作为起点否决条件；没有使用未来真实观测。
默认重载周期按源PPO的250×24=6000控制步保留，独立于WM UTD；检查中的interval2只是覆盖项。
尚未启动8192env/4096motion、2048×3 WM/H32的正式长训，未完成该规模吞吐/显存或策略效果评测。

最终权重/优化器验收见`.../2026-10-28_complete_resume_g0/checkpoint_verification.json`：
CNN在scratch第二步和恢复后均有非零更新，冻结SONIC全部张量不变，Critic参数有更新；
WM/Actor/Critic optimizer step分别6/2/2→9/3/3。新环境CPU回归29项通过，
包含与原进度终止实现250步逐步比较，以及真实未来失败不排除想象起点的采样回归。
最后仅GPU0/1用于已自动结束的检查；原GPU2/3和4/5训练session复核仍在。


### 2026-10-28：停止8192 smoke并修正三项想象侧门控

仅以`tmux kill-session -t sonic_wm_hm_8192_m4096_smoke20_g0_20261028`停止用户点名任务。
确认PID135299退出、GPU0回到55MiB；原PID320283/320284、548165/548166及session仍在。
最终修正：stumble乘零力修正接触置信度；用户随后取消unsupported修改，已恢复原sigmoid及−5权重；
想象no_progress终止关闭，真实环境原终止不变。合同SHA随新软目标更新。
只运行CPU回归，不启动任何新smoke，原有完整训练检查仅作为修正前接线证据。

最终按用户最新决定，仅保留stumble零力修正和想象no_progress关闭；unsupported已恢复原sigmoid/−5。35项CPU回归通过，没有启动新smoke。


#### 满规模显存测试后续：microbatch1024

无microbatch实测容量不够，按用户允许的回退方案，维持有效pi batch4096/H32和每卡8192env/4096motion，
仅`--pi-microbatch 1024`，四块梯度累积后归约/裁剪/Actor step一次，更新节奏10/1/20不变。
Session=`sonic_wm_hm_ddp_mb1024_g67_20261028`，Run=`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-28_supermimic_hm_ddp_mb1024_g67`；
stdout=`logs/tmux/sonic_wm_hm_ddp_mb1024_g67_20261028.log`。同满规模测试命令，单次完整更新，wm-only0；iteration0及保存通过，两rank参数/normalizer摘要一致。rank0/1 PyTorch peak reserved27.31/24.51GiB，完整更新耗时17.69s；未改变有效batch4096。


#### 用户追加：测试microbatch2048

用户问2048是否可行并核对原SuperMimic设置。原仓库Actor pi_batch4096/H32整批backward，
没有microbatch；wm_batch2048是WM的独立batch；原train.py默认MLP bf16，而本适配当前FP32+TF32。
保持相同精度与全部正式尺度，只把microbatch1024×4改为2048×2进行一次完整更新测试。
GPU6/7 session=`sonic_wm_hm_ddp_mb2048_g67_20261028`；
Run=`logs/rsl_rl/g1_perceptive_sonic_teacher_delta_a_intent/2026-10-28_supermimic_hm_ddp_mb2048_g67`，
stdout=`logs/tmux/sonic_wm_hm_ddp_mb2048_g67_20261028.log`。
每rank8192env/4096motion、pi_batch4096/H32，WM2048×3，wm-only0、max_iterations1、save1，scratch无resume。
结果：iteration0完整更新、checkpoint保存通过，两rank模型/normalizer摘要一致；root全局指标actor_grad_norm .17654，critic_loss .56363，耗时10.40s。rank0/1 PyTorch peak allocated32.66/29.84GiB、peak reserved35.52/32.78GiB（不含非PyTorch后端内存），较1024余量更小。长训选择2048×2梯度累积，有效pi batch4096不变；先核对双卡恢复。

## 2026-11-12：NoHRef + ActionDynamics m28499预测精度实测

用户指定run `2026-11-03_14-54-41_paper_baseline1_f_nohref_actiondyn_v9_Fterrain_env8192_motion4096_28500_scratch_g67`。
使用最终`model_28499.pt`，新增可选`eval_teacher_general.py --prediction_metrics`诊断，不改变默认测评或actor输出。
该NoHRef模型实际为768维pre-trunk +29维当前raw composed action →280维，非含h_ref版本的1053维输入。
预测分解：当前参考足路径几何8维、下一控制步sole高度2维/contact logits2维/height scan256维、
下一步足部位移6维与基座线角速度变化6维；另3维当前本体速度估计不属于此280维头，本次不混入。

在冻结v8n8 fullclip schedule中每个(terrain,level) cell用seed42抽4个原有回合，44cells、11地形、176回合；
motion/start/level/variant/spawn/seed保留原值，使用v8/test motion库，确定性mean action，fullclip无6s截断。
GPU0/128env，session=`actiondyn_prediction_audit_m28499_g0_20261112`。
源schedule SHA256和checkpoint SHA256保存在run内`evals/prediction_audit_m28499_v8n8_fullclip_20261112/protocol.json`。
stdout=`logs/launch/actiondyn_prediction_audit_m28499_g0_20261112.log`。

回归采用物理单位、逐有效元素累计MAE/RMSE，与同一掩码上的persistence比较；
物理delta严格沿用训练坐标变换（足部用当前yaw轴，基座速度差用同一当前全姿态body轴），尺度.02/.1/.5。
依据571维原训练标签的motion/frame身份及done排除reset、不连续/跳转，不把新episode的状态当下一步truth。
接触统计单列touchdown/liftoff/transition accuracy与stable false flip，不仅报告总体accuracy。
当前raw动作条件的循环打乱探针使用同一实际后继truth，仅诊断输入作用，不称反事实物理验证。
参考路径几何仍是当前标签，不能称为未来实际落脚点或多步动力学预测；其baseline为同足k0高度延续。

相关CPU合同测试16 PASS（含时间有效性、坐标与单位、接触切换、加权累计、非有限输出拒绝），语法/Ruff/diff通过。
启动验收到batch1 step100正常；两组MLP及GPU6 SuperMimic未操作。结果另附。

**预测精度测评完成**：176回合/168个未见motion key，53,500活跃控制步，53,484个连续非终止一步transition，排除reset/不连续16个；EVAL_EXIT=0，GPU0释放。
双足XY/Z位移分量RMSE=2.027/2.633mm，零delta基线19.061/10.872mm；明显变化分量3.127/3.915mm，仍优于基线30.758/16.547mm。
基座线/角速度变化RMSE=.03652m/s/.24131rad/s，persistence=.06337/.47282，MSE改善66.79%/73.95%。
接触总体accuracy97.47%（persistence95.98%），4302个切换accuracy78.71%，touchdown66.46%、liftoff92.04%，稳定误翻转1.75%。
几何头不足：下一sole27.151mm vs15.756mm；下一height_scan104.550mm vs23.055mm，11地形scan均未胜persistence，长坡/长楼梯277.35/236.41mm。
参考路径k2/k3（0.2/0.3s参考采样）33.620/36.904mm vs同足k0高程延续55.680/75.345mm，但并非未来真实落脚轨迹。
动作条件打乱后物理回归误差明显增加，仅证明输入敏感性，不当作实际反事实或通用世界模型验证。
完整分析及分地形CSV：本run/evals/prediction_audit_m28499_v8n8_fullclip_20261112/README.md、regression_by_terrain.csv、contact_by_terrain.csv；原始预测JSON在rollout/prediction_summary.json。
结果支持物理一步变化预测有用，接触切换有一定能力，几何重建弱；不支持将整个280维头称为精确多步动力学模型。未改checkpoint或其他训练进程。

## 2026-11-16：论文全套多训练种子队列，F全程scratch

用户要求将五组比较全部补齐，并指定GPU0/1、4/5、6/7。独立计划见`docs/paper_multiseed_experiment_plan.md`。
统一从冻结官方SONIC出发，不经过E，不加载历史策略/优化器。五类教师（完整F、Flatten-MLP、Direct decoder FT、NoSwept、NoSidecarCosts）各seed42/142/242三条，均双rank各8192env/4096motion，28500更新。
Depth/Blind学生各三个独立seed，固定同一个历史F m28500教师，双rank各4096env/4096motion、30000更新，仅深度输入不同，保留Huber动作＋0.5Huber token及有效25Hz历史配置。共21条全新训练，历史单实例不并入本轮均值/SD。
训练v9/train固定split seed42，测试v8/test和20758个fullclip固定episode；训练种子改变初始化与采样，rank1采用根seed+1。
RSI XY rebase=True、20s horizon采样=True、horizon1000、max motions4096、无family/adaptive sampling、无easy replay；教师沿用原F terrain/reward，FT的FI=.03/UW=.01，FiLM分组LR及KL调节不变，adaptive LR max从iter0固定.001。

调度入口：`scripts/perceptive_sonic/run_multiseed_experiments.py`。计划根：`logs/experiments/paper_multiseed_20261116/`，plan.json/state.json/commands/console/source_snapshot/evaluations。
三路tmux：`paper_multiseed_g01_20261116`、`paper_multiseed_g45_20261116`、`paper_multiseed_g67_20261116`，一组双卡顺序领取train→final ckpt→完整eval作业，结束自动接下一条。
训练输出通过pipefail＋tee同时显示tmux并保存console日志；没有新增训练.sh。所有配置实际使用冻结代码快照，工作区后续修改不影响队列。
每个run最终ckpt：教师28499、学生29999，不择优挑测试ckpt。11个2048env批次全指标fullclip评测，逐批校验身份与checkpoint；各seed独立计算指标，自动seed_statistics.json保留三个原值、mean与样本SD（ddof1）。FI/UW/LR原始TB曲线另导出，不把episode数作为训练种子数。

静态验收：config_acceptance.json通过；Teacher与Flatten仅fusion参数不同、PPO相同；两Student motion/terrain/curriculum及网络/目标一致。21条命令的shell语法、scratch标志、seed、pipefail/tee、短TMPDIR及快照hash检查均通过。
初轮三路在iteration0前因过长TMPDIR触发AF_UNIX socket限制，失败stdout保留为console/*.failed_start.log；修复为/tmp/psm16_<jobhash>_train/eval的独立短路径后，原seed/config全部scratch重启，未恢复checkpoint。Isaac共享缓存整理通过进程级cache预算避免重复，未改全局配置或动力学。
当前首批：GPU0/1完整F seed42，GPU4/5无Cross-Attention seed42，GPU6/7完整F seed142；4096motion/rank数据加载正常，待记录iteration0实体run及最终启动验收。

运行入口（每个tmux独立执行，GPU按会话替换）：
```bash
source /home/S9064229/miniconda3/etc/profile.d/conda.sh
conda activate sonic
cd /home/S9064229/humanoid_oppo/oppo_grail/logs/experiments/paper_multiseed_20261116/source_snapshot
python -u scripts/perceptive_sonic/run_multiseed_experiments.py worker \
  --plan /home/S9064229/humanoid_oppo/oppo_grail/logs/experiments/paper_multiseed_20261116/plan.json \
  --gpus 0,1
```
每条最终多行torchrun/train.py原命令保存在commands/*.txt；训练根`logs/rsl_rl/paper_multiseed_20261116`。失败worker停止并保留状态，其他worker继续，不自动从不同seed或不同策略恢复。

**启动验收完成：** 三路全部完成iteration0并保存model_0.pt，Teacher seed42/Flatten seed42已推进至8/9，Teacher seed142推进至3以上；实际params核对8192env、4096motion、20s/RSI/horizon1000、scratch及根seed正确。F与MLP的rewards/curriculum/events/actions/terminations/observations/commands/terrain逐项相同，PPO和冻结SONIC也相同。验收文件initial_training_acceptance.json。
- multiseed_no_cross_attention_s42_20261116：`/home/S9064229/humanoid_oppo/oppo_grail/logs/rsl_rl/paper_cross_attention_ablation/2026-11-16_18-10-34_multiseed_no_cross_attention_s42_20261116`。
- multiseed_teacher_s42_20261116：`/home/S9064229/humanoid_oppo/oppo_grail/logs/rsl_rl/paper_baseline1/2026-11-16_18-10-34_multiseed_teacher_s42_20261116`。
- multiseed_teacher_s142_20261116：`/home/S9064229/humanoid_oppo/oppo_grail/logs/rsl_rl/paper_baseline1/2026-11-16_18-10-52_multiseed_teacher_s142_20261116`。
任务Runner保留各自日志根（paper_baseline1/paper_cross_attention_ablation/其他task根），本仓库CLI的experiment_name参数不会覆写已设非空根；已启动`paper_multiseed_index_20261116`，将全部作业符号链接索引至logs/rsl_rl/paper_multiseed_20261116，队列可统一定位最终checkpoint，未移动运行中的目录。GPU1后来新增其他world-model任务（当前约10GB），本次三路仍正常；未停止其他会话。初始训练验收后按约定返回，不等待长训完成。


### 2026-11-19 多种子队列断点恢复

存储清理后恢复原21作业队列，仍使用 `logs/experiments/paper_multiseed_20261116/source_snapshot`，代码哈希和固定 full-clip schedule 哈希核验通过；不切换到当前工作区的研究实现。原 plan/state 已备份为 `*_before_recovery_20261119.json`。调度器新增恢复 checkpoint、剩余预算和指定 GPU 对的支持，训练算法/奖励/课程/随机化/种子均沿用原计划。训练显式恢复优化器；CLI 的 max_iterations 表示本次新增迭代，按原总预算28500减checkpoint内保存的iteration计算，沿用原runner的保存编号语义。

| 作业 | GPU | 恢复 checkpoint | 本次 max_iterations | tmux |
|---|---|---|---:|---|
| Teacher seed42 | 0,1 | 原run model_16249.pt | 12251 | paper_multiseed_g01_resume_20261119 |
| w/o Cross-Attention seed42 | 4,5 | 原run model_17500.pt | 11000 | paper_multiseed_g45_resume_20261119 |
| Teacher seed142 | 6,7 | 原run model_16749.pt | 11751 | paper_multiseed_g67_resume_20261119 |

命令保存于原计划 `commands/*_resume_20261119.txt`，console另存 `*_resume_20261119.log`，不覆盖中断日志。新run目录延续原job ID，旧run保留；索引器继续统一索引。每个worker完成本条训练后跑固定20758回合v8n8 full-clip测评并自动领取待运行作业，共18条尚未开始的任务保持pending。首次启动验收另记于恢复验收文件。


恢复入口修正：首次验收发现冻结版 `cli_args.py` 的 `--resume` 默认False会覆盖Hydra的 `agent.resume=true`。已分别通过精确tmux会话停止这次错误恢复，未触碰原始checkpoint。错误尝试的console留存为 `*.invalid_cli_attempt.log`，生成的run标记 `INVALID_RECOVERY_ATTEMPT.json`，不计入多种子结果。调度器已增加显式 `--resume --load_run=<原run> --checkpoint=<原权重>`；实际冻结CLI parser＋配置更新函数的静态验证通过。按原GPU错峰重启，最终以恢复checkpoint加载日志和非零迭代验收。

**恢复启动验收通过：** multiseed_teacher_s42_20261116 已推进至 16265/28500；multiseed_no_cross_attention_s42_20261116 已推进至 17517/28500；multiseed_teacher_s142_20261116 已推进至 16761/28500。各路日志均核验加载原指定checkpoint（快照logs符号链接解析后与原文件相同）、resume_load_optimizer=True，无优化器加载警告或Traceback。验收记录位于各计划根 recovery_acceptance_*_20261119.json。


### 2026-11-23 Teacher 两种子最终权重 v8n8 full-clip 重测

选定 `paper_baseline1/2026-11-19_11-44-03_multiseed_teacher_s42_20261116/model_28499.pt` 和 `paper_baseline1/2026-11-19_11-44-54_multiseed_teacher_s142_20261116/model_28499.pt`；两者训练均结束。旧队列eval在首次env配置导入时因 `mdp.soft_landing` 被同名子模块遮蔽而失败（不能deepcopy module），不属于策略推理失败，未形成有效结果。

原训练快照哈希核验通过，复制到 `logs/experiments/paper_teacher_seed_eval_20261123/source_snapshot` 用于本次eval，仅在mdp导出中显式绑定现有soft_landing函数；奖励实现、权重、环境数值及指标协议不变。当前main同样修复这一导入顺序问题。实际子模块先导入/后访问的回归检查均通过，原冻结训练快照未修改。修复前后哈希记录于eval_import_fix.json。

会话 `paper_teacher_v8n8_fullclip_20261123`。GPU0–3评seed42，GPU4–7评seed142；各策略11批（10×2048＋278），每GPU串行处理3/3/3/2批，每批独立Isaac进程，错峰初始化。两者固定同一 `v8n8_full_motion_seed42_all_20261030` schedule SHA256 `492cb3534adf40ce53dbe79baf601e76215a9f0fc90f4ad3116913cf90f76b1d`；2048独立motion、20758回合，unseen legacy discrete几何、确定性mean、完整clip、不设max_steps，full_metrics包含SONIC跟踪/稳定性/落脚力/Sidecar事件。motion lib=v8/test，family_sampling关闭，encoder=g1，每进程私有TMPDIR，max_load2048。

输出分别为两条run的 `evals/fullclip_v8n8_m28499_metricsv4_20261123/`，各批完成后验证episode与checkpoint，全部完成后自动合并 `merged/summary.json` 并回填原多种子state与统计；不恢复其他训练队列。计划、各GPU命令、console位于 `logs/experiments/paper_teacher_seed_eval_20261123/`。MjLab同checkpoint/schedule对照仍待安排，当前8卡用于Isaac评测；本次启动不构成跨模拟器结论。

**启动验收通过：** 八个GPU worker均已加载各自最终checkpoint并进入full-clip rollout，无新Traceback；seed42的GPU0/1首批已通过episode/checkpoint校验并自动进入batch0005/0006，seed142各卡首批均已推进。会话存活，验收见eval计划根 `launch_acceptance.json`。
