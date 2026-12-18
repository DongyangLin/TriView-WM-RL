---
name: oppo-grail-perceptive-sonic
description: >-
  Guides coding, env/agent configuration, reward tuning, training launch,
  formal bucketed eval (v4 test + unseen stairs; ACCAD/SMPL optional), post-training diagnosis, and
  experiment logging for the oppo_grail Perceptive SONIC Teacher (Δa/Δh) and
  Student V0 (depth→Δa BC). Use when editing perceptive_sonic tasks, rewards,
  rsl_rl teacher/student modules, launching tmux/GPU training or batched eval,
  ACCAD AMASS eval via SMPL encoder / motion_lib_sonic_flat_ok, reading
  TensorBoard / summary.json buckets, diagnosing runs, updating train logs,
  or writing the project weekly report.
---

# Oppo GRAIL · Perceptive SONIC 工程经验

面向本仓库 Agent：写代码 / 配环境 / 调奖励 / 起训 / 记实验时遵循下列约定。
详细文件地图与历史结论见 [reference.md](references/reference.md)。

## 项目周报

更新仓库根目录的 `周报.md` 时，保留「日期｜本周工作｜下周计划」三列表格。每周一填写。日期为填写日，「本周工作」回顾刚结束的一周，「下周计划」记录接下来一周的安排。历史周次的计划按当时的工作推进回填。

## 0. 分层原则（写代码大原则）

**`rsl_rl` 只负责算法层**（网络、损失、优化、storage、residual→关节映射逻辑）。  
**环境观测量、传感器、仿真信息一律不在算法模块里直接读 env**——由 **Runner 从 Isaac Lab extras / grouped observations 组装成 `obs_dict`，再传给 policy/module**。

| 层 | 职责 | 禁止 |
|----|------|------|
| Isaac Lab env / cfg | 产出 grouped obs（`policy` / `perception` / `teacher_perception` / `motion_ref` …）、reward、sim | 不含 PPO/BC 训练逻辑 |
| Runner | `resolve_*_obs_cfg`、`assemble_*_obs_dict`、flatten/unflatten、`env.step` 前 residual→joint、加载冻结 Teacher/SONIC | 把传感器读进 `nn.Module.forward` |
| `rsl_rl` modules / algorithms | 吃已经组好的 tensor dict；BC/PPO/aux loss | `env.scene`、RayCaster、直接取 sensor |

Teacher：`PerceptiveSonicTeacherOnPolicyRunner` + `assemble_perceptive_obs_dict`。  
Student V0：`PerceptiveSonicStudentDistillRunner` + `assemble_student_obs_dict`（`perception`→depth）。

## 1. 仓库地图（先读再改）

| 区域 | 路径 |
|------|------|
| Task / env / reward cfg | `source/unitree_rl_lab/.../tasks/perceptive_sonic/` |
| Gym 注册 | `.../perceptive_sonic/__init__.py` |
| Teacher agent cfg | `.../agents/rsl_rl_perceptive_sonic_teacher_cfg.py` |
| Student agent cfg | `.../agents/rsl_rl_perceptive_sonic_student_cfg.py` |
| Reward 实现 | `.../mdp/perceptive_rewards.py`、`r3a_reward_math.py`、`adapt_lead_rewards.py` |
| Teacher 网络 / residual | `rsl_rl/rsl_rl/modules/perceptive_sonic_teacher/` |
| Student 网络 / BC | `rsl_rl/rsl_rl/modules/perceptive_sonic_student/`、`algorithms/perceptive_sonic_student/` |
| Student runner | `rsl_rl/rsl_rl/runners/perceptive_sonic_student/` |
| 训练入口 | `scripts/rsl_rl/train.py` |
| **正式评测 / 分桶（默认 v4 unseen）** | `launch_eval_teacher_batched_tmux.sh` + `v4_test_unseen_seed42` |
| **正式评测 / ACCAD（SMPL 动作 OOD）** | §8.5；数据 `data/amass_accad/motion_lib_sonic_flat_ok/` |
| ACCAD 环境开关 | `scripts/perceptive_sonic/env_accad_smpl_encoder.sh`（`ACCAD_MOTION_LIB_ROOT=`） |
| ACCAD 筛选（重建库时） | `filter_accad_by_frozen_sonic_flat.py`（非日常测评步骤） |
| 评测实现（被 CLI 调用） | `.../tasks/perceptive_sonic/eval/{run_eval,metrics_core,results,schedule}.py` |
| 录视频（可选，非诊断主路径） | `scripts/perceptive_sonic/play_gate1_record_videos.py` |
| **MjLab sim2sim 对照（Teacher / Student 正式评测必做）** | `~/humanoid/perceptive_ws_env_0001/scripts/eval.py` |
| Teacher 实验日志 | `docs/perceptive_sonic_teacher_train_log.md` |
| Student 实验日志 | `docs/perceptive_sonic_student_train_log.md` |
| 架构说明 | `docs/perceptive_sonic_teacher_doc.md`、`docs/perceptive_sonic_student_doc.md`、`README.md` |

**Teacher 主线**：`residual_mode=delta_a`（29 维，`a = a_SONIC + λΔa`）。Δh 代码保留，默认同配置长训不再开。  
**Student V0**：task `Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-V0`；depth tokens + Intent Δa；监督标签 = 冻结 Teacher **μ_Δa**（非 PPO sample）。

## 2. 环境与运行前置

- Conda 环境名默认 `sonic`；需能 `import isaaclab` / `isaaclab_rl` / 本仓库 task。
- Motion：`export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco`（或 README 中的缓存路径）。
- SONIC 基座：`GEAR_SONIC_ROOT` 或默认 `~/humanoid/GRAIL/imports/SONIC`；冻结官方 ckpt 由 agent cfg 加载。
- GPU 训练：用宿主机权限；`CUDA_VISIBLE_DEVICES` 绑定物理卡。单卡 4096 env 约 20–35 GiB。
- 内网约束：不上传公网、不做内网穿透；第三方下载标注非官方。

改依赖 / 新包时优先可编辑安装本仓库 `unitree_rl_lab` 与 `rsl_rl`，勿静默改用户全局 conda。

## 2.1 Student V0 起训（BC，非 PPO）

```bash
tmux new-session -d -s "${SESSION}" -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/.cache/perceptive_sonic_motion_lib_loco
python scripts/rsl_rl/train.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-V0 \
  --num_envs=1024 --max_iterations=5000 --headless \
  --experiment_name=student/g1_perceptive_sonic_student_v0 \
  --run_name=student_v0_depth_bc \
  --logger=tensorboard \
  env.commands.motion.max_num_load_motions=1024
'
```

- 日志根：`logs/rsl_rl/student/<experiment>/…`（`experiment_name` 带 `student/` 前缀）；TB 用 `tensorboard --logdir logs/rsl_rl/student`。
- 默认冻结 Teacher：`teacher_run_dir=…/2026-08-06_12-01-55_pecp_delta_a_intent_r3a_soft`，ckpt 取该目录下最新 `model_*.pt`（Runner 同时加载同目录 `params/agent.yaml` 作为 Teacher policy 布局）；可用 Hydra 覆写 `teacher_checkpoint` / `teacher_run_dir`。
- `collection_mode=teacher`：用 Teacher μ 步进仿真（Teacher-rollout BC）；`student` 为 DAgger 式。
- Depth 相机默认开；`num_envs` 默认软封顶 1024（可 CLI 改）。

## 3. 配置分层（避免“改了一处以为全生效”）

新实验通常改 **三处对齐**：

1. **Env cfg**（观测、reward、curriculum、terrain）— `perceptive_sonic_env_cfg.py`
2. **Agent cfg**（`residual_mode`、std、LR、Intent 结构）— `rsl_rl_perceptive_sonic_teacher_cfg.py`
3. **Gym register** — `__init__.py` 挂上 `env_cfg` / `rsl_rl_cfg` / 可选 `record`·`eval` entry

原则：

- 架构消融 → 新 `task id` + 新 RunnerCfg（如 R3B/R3C），复用同一 soft reward env。
- 仅改超参可用 Hydra CLI；结构性差异不要只靠长 CLI。
- `record_env_cfg_entry_point` / `eval_env_cfg_entry_point` 与 train env 的关键 reward/观测保持一致。
- Dump 核对：`logs/.../<run>/params/{env,agent}.yaml`（例如 `smooth_signals: true`、`foot_touchdown_support: null`）。

### Δa vs Δh（切换时必改齐）

| 项 | Δa | Δh |
|----|----|----|
| `residual_mode` | `delta_a` | `delta_h` |
| action dim | 29 | 64（FSQ latent） |
| `residual_scale` λ | 通常 `1.0` | 通常 `0.1` |
| noise std | 逐维 task 向量 + wrist floor | 标量（如 init=0.05, max=0.25） |
| 路径 | 绕过 FSQ 的关节残差 | `h_ref+λΔh` → FSQ → decode |

Intent 架构现已支持两种 residual；不要沿用「Intent 只能 Δa」的旧假设。同 soft reward 对照下 **Δa 明确优于 Δh**（见 train log 2026-08-06）。

## 4. 奖励函数：数值安全优先于“更尖的门控”

硬门控 / 无偏置不好的聚合 / `0*inf` → advantage 尖峰 → **KL 失控、terrain 平台、σ→0**。经验法则：

1. **聚合**：候选高度用 soft membership + **softmax 加权**；避免带 `log N/β` 偏差的 `logsumexp`。
2. **相位**：stance/swing 分权，避免双重 α；正向 touchdown 与 dense phase support **不要三重计分**。
3. **出口必有限**：`sanitize_nonfinite` / `gated_sum` / `_finite_reward`；禁止 `gate * inf`。
4. **惩罚尺度**：Huber + soft-cap；weights 与 curriculum 门槛一起调，勿只拧单项。
5. **探索地板**：对低价值腕关节 `min_noise_std=init`（如 0.02），防止 wrist-roll σ→0 放大 KL。
6. **先单测后上车**：`tests/test_perceptive_sonic_r3a_reward_math.py` 等；改 math 同步加回归。

软信号开关：`PerceptiveSonicR3ARewardsCfg` 默认 `smooth_signals=True`。架构实验应默认站在 soft 上，不要再开硬门控长训。

## 5. 训练启动（强制约定）

- 后续训练默认保留所有 checkpoint。WM 使用 `--checkpoint_keep=0`，从历史记录复制命令时移除旧的正数保留上限。
- 本机私有仓库使用 `logs` 软链接指向 `/mnt/disk_2/zikunzhuang/perceptive_sonic/Perceptive-SONIC-private/logs`。启动时确认实际写入第二块盘。

- **禁止**新增训练用 `.sh` wrapper；用 `tmux` + 多行 `python scripts/rsl_rl/train.py`。
- **不要**传 `--max_restarts`（当前 `train.py` 不识别）。

### 5.0 进程安全（不可违反）

**错误杀掉正在跑的训练是不可容忍的错误。** 修单卡 / 重启单 session 时必须遵守：

1. **默认只动用户点名的那一路**：按精确 `tmux` session 名操作；不要顺手清「同实验族」其它卡。
2. **停止训练的唯一合法方式（2026-09-07 起硬约束）**：只能  
   `tmux kill-session -t <session_name>`  
   session 名必须与该路训练一一对应、写全、写准。要停多路就**一个个**杀，禁止批量、禁止循环脚本、禁止一次命令清多 session。
3. **禁止一切其它停训手段**：严禁 `pkill` / `killall` / 按 `train.py` 宽匹配杀、`kill <PID>`（含「唯一 PID」）、`tmux kill-server`、`tmux kill-session` 不带精确 `-t`、以及对疑似僵尸 / launcher 的顺手清理。诊断可用 `tmux ls` + `nvidia-smi` / `pgrep -af`，但**停训动作只能走上一条**。
4. **禁止主动清理「僵尸 / 残留」进程**：不要去管疑似僵尸的 `tmux new-session`、已退出 session 的 launcher bash、或任何「看起来多余」的 PID。清理僵尸曾误崩 tmux server / 连带打掉多卡训练，**误杀不可容忍**。僵尸残留宁可占着；除非用户**逐字明确**点名要杀某一个 session（仍只用 `tmux kill-session -t …`）。
5. **操作前核对存活清单**：记下其它 GPU 的 train PID 与 session；操作后立刻复核这些 PID / session 仍在，否则视为事故并优先恢复。
6. **未确认目标前禁止 kill**：日志有报错但进程仍在训 → 先诊断；仅当确认卡死/占卡无进展且用户要重启该路时才 `tmux kill-session -t <该路 session>`。
7. **恢复优先于辩解**：若误杀，立即按原 GPU / task / motion lib / Phase-A / `run_name` 错峰拉回；有 ckpt 则 `--resume --load_run=… --checkpoint=model_*.pt`，并写 train log 记事故与恢复点。
8. **启动 / 评测期默认不断进程**：除非出现已确认的**阻塞性错误**（进程退出、持续 traceback 后无推进、或用户明确要求停止），初始化中的 renderer / Foundation / GLFW 警告、非阻塞 error、资源探测失败信息均只记录和观察，**不得**中途停止正在启动的 train 或 eval。先等到初始化完成并核验 iteration / batch 推进；非阻塞日志不是重启或清理的依据。

- 模板：

```bash
tmux new-session -d -s "${SESSION}" -c "$PWD" bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sonic
export CUDA_VISIBLE_DEVICES=0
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

- 多卡并行：错开 ~20–30s 启动，降低 Isaac Kit 锁冲突；起完确认 `Learning iteration 0`。
- 硬→soft：**scratch 新开**，勿 resume 硬 reward 时代 ckpt 当公平对照。
- 异常掉线：同 `load_run` + `--checkpoint=model_XXXX.pt` resume；改 `run_name` 仅当刻意新目录。
- 命令块优先抄 `docs/perceptive_sonic_teacher_train_log.md` 最新条目并改 GPU/run_name。
- 每次启动训练（包括 smoke、scratch、resume、warm-start）均必须在确认 tmux、进程/GPU 分配与初始 iteration 后，同步更新对应的 Teacher 或 Student 训练日志。至少记录日期、run/session/GPU、task、唯一实验变量、checkpoint/resume 与 optimizer-state、motion lib、并行规模、启动命令或关键 overrides，以及启动验收状态；不能只在用户追问或训后再补记。
- 起训成功后**不要空转等训完**；确认 tmux + iter0 / GPU 显存后返回。

### 5.1 KeyBody / TCRS hotpath 工程默认（2026-09-01 冻结；RSI rebase 2026-09-06）

后续 KeyBody / PECP Teacher 训练**默认**用下列合同（代码已写死，无需 CLI 再开）：

| 项 | 默认 | 说明 |
|----|------|------|
| `rebase_rsi_xy_to_env_origin` | `True` | mid-clip RSI → subterrain origin；TCRS `spawn=origins−rsi_anchor`；再 mesh Z snap。**禁止**训练关断 |
| `sample_start_with_episode_horizon` | `True`（train） | 长 clip：`t0∼U(0,T−20s)` 再训 20 s；短 clip：`[0,T]` 后 `motion_time_out`。Eval/Record=`False`（2026-09-22） |
| `start_from_first_frame` | `True` | horizon 关闭时 / 短 clip 回退：从 frame 0 起 |
| `episode_length_s` | `20.0` | 长 clip 窗口长度；短 clip 仍可更早 `motion_time_out` |
| `tcrs_max_horizon` | `1000` | Phase-A / hotpath H ≥ 20 s @ 50 Hz；旧 500/512 ≈ 仅修前 10 s |
| `tcrs_invalid_resample_retries` | `0` | invalid → PPO exclude，不重采 |
| `tcrs_exclude_invalid_from_ppo` | `True` | sticky episode mask |
| `tcrs_hotpath_verbose` | `False` | 无 per-reset `[batched-tcrs]` 刷屏 |
| `tcrs_motion_array_cache_size` | `256` | motion array LRU |
| runtime cache | on | catalog / `BatchedTCRSRepair` / exact validator 跨 reset 复用 |
| TB | `Optimization/tcrs_hotpath/*` | collection 分项（含 Phase-A stages） |

验收：Fixed1 4096 env 稳态 collection ≈ **25 s/iter**（优化前 ≈33 s）。调试打印：`PERCEPTIVE_SONIC_TCRS_HOTPATH_VERBOSE=1` 或 `tcrs_hotpath_verbose=True`。

RSI 剖面冒烟：`scripts/motion_terrain_repair/record_phase_a_keybody_video.py --rsi-mode training_random …`；对齐冒烟：`scripts/perceptive_sonic/smoke_rsi_xy_tcrs_align.py`。

## 6. TensorBoard 诊断清单

优先看：

| 标量 | 健康信号（对照 R3） |
|------|---------------------|
| `Loss/kl` | μ≈0.015–0.022；p90 不过分冲高 |
| `Loss/residual_magnitude` | Δa/Δh 幅值约束；与 `residual_magnitude_coef` 对照；难地形抬腿/跨步前勿忽略 |
| `Curriculum/terrain_levels` | 持续爬升，避免卡 ~3.5 |
| `Train/mean_reward` | 与同阶段 R3 同量级缓升 |
| `std/left_wrist_roll` 等 | 不塌到 ≪ floor；soft 应贴 floor 后可回升 |
| `Loss/learning_rate` | 勿长期贴 `1e-5` 地板**同时** KL≫desired；两者并存 = 后期学不动 |
| `Episode_Termination/bad_orientation` / `anchor_ori` | 硬失败桶；badori 后主看 bad_ori≈稳定而非锚点 ori |
| `Episode_Reward/feet_acc` / clearance 类 | 难桶差时是否仍强负；有无**正向** clearance 项 |

异常 KL：先查 reward NaN/尖峰与 wrist σ，再动网络宽度或 token 数。  
KL↑ + LR 地板：倾向停训开 **scratch 目标包**，勿在同配置上无限续平台。

训练**进行中**的 TB 对照用上一表；**训练结束后**的系统性诊断必须走 §7，不要只凭 final ckpt 或单条 terrain 曲线下结论。

## 7. 训练结束后的快速诊断流程

每次训练结束（或用户要求对某 run / 某批架构消融做诊断）时，**按下列固定顺序**执行。

**强制对照训练日志**：诊断全程必须结合 `docs/perceptive_sonic_teacher_train_log.md`——至少先读文首**索引表**（run 路径 / 状态 / 末 ckpt）、本 run 启动命令与差异表、以及同阶段已写下的断言（如「Δh 劣于 Δa」「架构消融无定性优势」）。评测桶与 TB 现象要放回该文里的实验叙事，避免重复已否决的改法或搞错对照 run。

**强制评测入口（分桶表现）**：§8 的 **batched** launcher（`launch_eval_teacher_batched_tmux.sh` + **`v4_test_unseen_seed42`**）。读 `merged/summary.json` 的 `by_terrain` / `by_level` / `by_split`（`seen_geometry` vs `unseen_terrain`）/ `by_motion_category` 与终止率。**不要**用 `eval_pecp_terrain_success.py` 当诊断主路径；单进程吃完整 schedule 易在中途 `closeStage` 挂死，故日常诊断不用 `launch_eval_teacher_general_tmux.sh` 硬扛大 schedule。**默认不必录视频**（视频仅在桶已锁定、需看定性动作时补拍）。ACCAD 动作 OOD 走 §8.5，**不能替代**本条 v4 unseen 诊断。历史数字若标 `loco_seed42_v2` / `v4_test_seed42`，**禁止**与新口径混比。

输出需含：选定 ckpt、失败桶排序、桶内终止/stall/跟踪细指标、**Reward+Loss+Curriculum+KL/LR** 四侧信号映射、以及**下一步实验方案**（见 §7.0 目标模式 vs 消融模式）。未走完诊断，不得无叙事地捆改网络+LR+std。

**综合分析（强制）**：评测里的 swing collision / uncTD / clearance 等是**表象**。第四步必须同时读 TB 与 cfg 结构：

1. **Reward**：path、support、clearance（正/负是否对称）、hinge、`feet_acc`、`action_rate` 等  
2. **Loss / Δa 约束**：`Loss/residual_magnitude`（对照 coef）、`Loss/kl`、`Loss/learning_rate`、`std/legs_*`  
3. **Curriculum**：`Curriculum/terrain_levels` 是否平台；难行（L≥8 / gaps·inverse）训练样本量是否不足  
4. 先问「策略是否敢做抬腿/跨步 Δa」，再问「净空是否只有惩罚没有正向」、再问「课程是否喂到了难例」

### 7.0 目标模式 vs 消融模式（改实验哲学）

当前主目标是**尽快训出足够好的 Teacher**，不是无限做科学消融。两种模式都合法，但默认跟用户当下目标走：

| 模式 | 何时用 | 改动粒度 | 禁止 |
|------|--------|----------|------|
| **目标导向（默认，冲 Teacher）** | 用户要尽快抬 gaps/inverse 成功率 | 允许**一条因果链上的连贯打包**（如同时松 `feet_acc` + 加强 clearance 正/负 + 微调解锁残差） | 无共同叙事的「什么都拧一点」；扩网络当第一手段 |
| **消融对照** | 用户明确要归因某一旋钮，或打包失败后要拆锅 | **单变量**；多卡则多条并行单变量 | 把打包实验事后说成单变量结论 |

打包规则（目标模式）：

1. 包内每一项必须打**同一个已证实失败链**（例：不敢抬腿 + 只罚不奖净空 → soft-fail 扫腿）。  
2. 幅度要够大到 TB/分桶**看得出方向**；过小旋钮连跑 = 浪费墙钟（P0 mag 0.05→0.01 已证「有效但不够」）。  
3. 一次打包后必须用同一 `v4_test_unseen_seed42` 分桶验收；失败再拆或换叙事，**不要**在平台 ckpt 上继续烧后期。  
4. 新目标包优先 **scratch**（见 §7.2 KL/LR），勿从 KL↑+LR 地板的平台 resume 当公平新基线。

第一步：寻找最佳 checkpoint

对多个 checkpoint 用**同一 schedule**跑 §8 评测，比较 `overall` + 难地形桶的 `success_rate`（及 tracking / stall / full_metrics）。不要默认 final checkpoint 最好。

第二步：找出最大的失败桶

以 `summary.json` 为主，例如（示意）：

```
by_terrain.gaps.success_rate:                     0.18
by_terrain.inverse_pyramid_stairs.success_rate:   0.55   # 谷底向外爬升，≠下行
by_terrain.pyramid_stairs.success_rate:           0.82
by_terrain.random_grid.success_rate:              0.70
```

再交叉 `by_level` 与 `by_split`（`seen_geometry` vs 真 OOD `unseen_terrain`）。此时问题不是“整体策略差”，而是最大失败桶。

**地形语义（勿写错）**：

| `terrain_name` | 语义 |
|----------------|------|
| `inverse_pyramid_stairs` | 倒金字塔：**训练见过**的均匀级高；中心最低，向四周走 = **上楼梯/出谷** |
| `pyramid_stairs` | 正金字塔：均匀级高；**不要**把 inverse 标成 downstairs |
| `random_pyramid_stairs` / `random_inverse_pyramid_stairs` | **训练未见**的随机级高楼梯（`PECP_SONIC_UNSEEN_TERRAIN_CFG`） |
| `gaps` | 跨隙 |
| `random_grid` 等 | 按名理解；粗排桶用 `by_terrain` |

第三步：查看对应失败桶的终止与行为代理

优先读该桶的 `termination_rates`、`stall_episode_rate`、`mean_progress_ratio`、`term_anchor_ori_rate`、`hard_fail_rate` / `timeout_rate`；`--full_metrics` 时还有 support / clearance / slip / swing collision。需要时再滤 `episodes.csv`。录视频不是本步默认动作。**勿把表象当终局原因。**

第四步：将现象映射回训练信号（Reward **与** Loss）

例如 gaps / inverse 出谷「抬不起来 / 扫到沿」：

- Δa 是否被 `residual_magnitude` 压住？`mean(Δa²)` 是否长期贴小？
- reward 侧 `feet_acc` / `action_rate` / hinge angvel 是否继续惩罚抬腿所需加减速？
- 再才是 support/clearance 权重、path 是否在残差不敢大的前提下硬拽进度

禁止只写「把某 clearance weight 调大」而不核对 Loss 是否允许大动作。

第五步：提出下一步实验（随模式分叉）

先查空闲卡 `N_free`。核对 train log 是否已否决同类改法。

**目标模式（默认）**：输出 **1 个主打包方案**（可另给 0–1 个备选包）。模板：

1. **失败链**（一句因果）  
2. **包内改动列表**（每项打哪一环；允许 2–4 个同链旋钮）  
3. **证据**（eval 桶 + TB + cfg 结构性缺失）  
4. **训练协议**（scratch / 是否动 KL·LR·curriculum；卡数）  
5. **验收**：`v4_test_unseen_seed42` 上 gaps + inverse + **random stairs OOD** 相对当前最佳基线的 Δsuccess（建议阈值：overall 不掉、难桶合计明显↑）。勿拿 `loco_seed42_v2` 旧数字当新基线。

**消融模式**（仅当用户要归因）：输出 K≤N_free 条**单变量**假设（旧 P0/P1/P2 表）；禁止把打包事后当单变量结论。

### 7.1 与本仓库近期结论的衔接

- 架构消融（token / foothold / footscan / capacity）在同一 soft(+gate) 目标下无定性优势 → **瓶颈在目标函数与训练动力学**，不要扩网络（2026-08-07）。
- **P0 单松 `residual_magnitude_coef` 未过关**（2026-08-10 §8）：residual 略升，gaps/inverse 未超 `12-01-55@12948` → 下一刀应用**目标包**（P1+P2 等同链项一起），勿再只拧幅度小旋钮续平台。
- TB「hinge 变轻 / terrain≈4.4 平台」≠ 难桶成功；必须 §8 分桶。
- 读评测 / 提方案前先对照 train log；用户要求时回写。

### 7.2 高视角：比 P1/P2 更根本的四块

诊断后若只讨论 weight 微调，容易漏掉系统性问题。强制扫一遍：

| 块 | 健康/病态 | 本仓库现状（2026-08-10） | 含义 |
|----|-----------|-------------------------|------|
| **Reward 形状** | 难技能有**正向**可学，不只「做错扣分」 | path≈+7 主导；R3A 关掉 `foot_swing_clearance_ok`，净空几乎只有罚；`feet_acc`/`action_rate` 仍抑制爆发抬腿 | 策略更爱蹭进度、短步，而不是清晰抬脚跨隙 —— soft-fail 扫腿与结构一致 |
| **Loss / 残差** | KL≈desired，Δa 有探索空间 | mag 略松后 residual↑仍不够；KL→0.045≫0.01 | 「敢动一点」≠「会抬对」；不能只靠 magnitude |
| **KL ↔ LR** | adaptive 应在 desired 附近浮动 | LR 长期贴 `adaptive_lr_min=1e-5` | **后期学习接近停摆**；从平台 ckpt 再 resume 性价比极低 → 新包 **scratch**；可考虑提高 `desired_kl` 或 LR floor / 阶段性 fixed LR |
| **Curriculum** | 训练质量覆盖评测难例 | terrain mean≈4.3–4.4；L8/L11 在 overlap 评测仍崩 | 课程在「中等难」自满；promote 门槛（progress/support/contact）可能挡住难地形课表，或 demote 把策略拉回舒适区 |

因此：P1（松 `feet_acc`）+ P2（净空：罚够狠且/或恢复正向 clearance）是**同一条失败链上的合理打包**，但完整目标包还应显式处理 **(a) 正负 reward 不对称** 与 **(b) 课程/优化器后期死亡**，否则仍可能「微调无效」。

## 8. 正式评测与分桶（默认必须走这里）

- 本机 RTX 4090 独占卡上后续 Teacher F v8n8 全动作评测优先扩大 batch，先用 `.local/eval/v8n8_full_motion_b4096/run_eval_batches.sh`（每卡 4096 环境，5 个大批后独立跑 278 个最长回合，末批最长 6143 步）。保持 20758 回合的定义和顺序，沿用生成器的动作加载上限。先核实含长动作的显存峰值、PhysX 容量告警与有效吞吐，有余量时继续试每卡 5120（4 个大批 + 278，目录 v8n8_full_motion_b5120），以总用时和结果完整性决定规模。调整时另建批次和输出目录，不覆盖或中断正在运行的任务。

**诊断 / 选 ckpt / 跨 run 对比（2026-08-20 起）**：一律走 **`v4_test_unseen_seed42`**。每批独立 Isaac 进程（10×2304 env），跑完 merge → `merged/summary.json`。比旧 survival-only 细，且比单进程吃完整 schedule 稳。

### 8.0 Teacher / Student 完成后的 MjLab sim2sim 门禁（强制）

任何 **Teacher 或 Student** run 在完成训练后，只要开始正式 IsaacLab 分桶评测、选 checkpoint 或跨 run 定稿，必须**同步**在 `~/humanoid/perceptive_ws_env_0001` 跑对应的 MjLab sim2sim eval；不得只凭 IsaacLab 的 `summary.json` 宣布结论。两侧应使用独立物理 GPU；没有空闲卡时，先完成 IsaacLab，保留待运行的 MjLab 命令并明确报告为「MjLab 对照未完成」，不可把它省略。

MjLab 对照合同：

1. 同一角色（Teacher / Student）、**同一 checkpoint**、确定性 mean policy；Student 必须加载已对齐的相机观测与 action-scale 配置。
2. 复用 Isaac schedule 的 episode identity：motion、`motion_start_step`、terrain、level、seed、variant 与 horizon。MjLab 侧若需 NPZ / schedule 转换，只能格式转换，不能重新随机抽样或手工展开不同的笛卡尔积。
3. MjLab 用其 batched `scripts/eval.py`，输出放到该 ckpt 的 `evals/lab01_batched_schedule_<tag>/`；Isaac 与 MjLab 的 tag、schedule 版本和配置版本必须可追溯。
4. 两侧均完成后，联合阅读 overall、terrain/level/split 桶、终止率、progress/stall；报告绝对差与失败桶排序是否变化。单条视频仅用于解释已锁定的桶，不能替代任一侧批量结果。

这个门禁适用于常规 v4 unseen、v6 family 与用户指定的正式 schedule；ACCAD 若运行，也应在 MjLab 能表达相同 motion/terrain 合同时加入对照，否则明确标为 Isaac-only 补充，而非 sim2sim 结论。

**不要**把下列旧 schedule 当默认，也**不要**和本口径混比绝对值：

| 旧 schedule | 现在的角色 |
|---|---|
| `loco_seed42_v2` | 历史 Teacher/Student 对照（如 `12-01-55@12948` success 0.536）；loco 库，无 random-rise |
| `v4_test_seed42` | v4 test × 仅 7 种**训练几何**；`unseen_terrain` 当时仍是更高 level |
| `accad_sonic_flat_ok_seed42` | AMASS 动作 OOD（§8.5），补充测 |

### 8.1 入口

| 角色 | 路径 |
|------|------|
| CLI（写 schedule / 单批 eval） | `scripts/perceptive_sonic/eval_teacher_general.py` |
| **tmux 启动（推荐 / 诊断默认）** | `scripts/perceptive_sonic/launch_eval_teacher_batched_tmux.sh` |
| v4 unseen schedule 生成器 | `scripts/perceptive_sonic/write_v4_test_eval_schedule.py --pack unseen` |
| 备选（小 schedule / 单批调试） | `launch_eval_teacher_general_tmux.sh` |
| 后端 | `.../eval/run_eval.py` ← `metrics_core.py` + `results.aggregate` |
| **默认定稿 schedule** | `logs/evals/schedules/v4_test_unseen_seed42/`（`schedule.json` + `schedule_batches_2304/`） |

动作 = 确定性 **mean** residual→joint。Episode 身份由 schedule 钉死，跨 ckpt 可公平对比。运行时 horizon = `min(episode_steps, motion_total−start−1)`。

**`v4_test_unseen_seed42` 契约**：

| 项 | 值 |
|---|---|
| Motion | v4 **test** catalog（15,336 池；seed 42 family 分层抽 **2,560**） |
| Mesh | `PECP_SONIC_UNSEEN_TERRAIN_CFG`（`--terrain_pack unseen`） |
| 地形 | 7 种训练 PECP + `random_pyramid_stairs` + `random_inverse_pyramid_stairs` |
| Split | `seen_geometry`（7 种训练几何）/ `unseen_terrain`（**真 OOD 随机级高楼梯**，不是加难行） |
| Levels | `{2,5,8,11}` Latin 轮转；每 (terrain, level) 格 640 集 |
| Episodes | **23,040**（每条 sampled motion × 9 地形） |
| Batch | **10 × 2,304** env；每批 256 unique motion |
| Horizon | 300 step；phase=0 |

Family sampling 必须关。Motion 指向 **test** 不是 train。

### 8.2 启动模板（默认）

```bash
export PERCEPTIVE_SONIC_MOTION_LIBS=/opt/ci/ws0001/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v4/test
export PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST=off
TERRAIN_PACK=unseen \
CKPT=/path/to/model_XXXX.pt \
TASK=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
GPU=3 MAX_LOAD_MOTIONS=256 FULL_METRICS=1 \
SESSION=pecp_eval_v4_unseen_<tag> \
RUN_SCRIPT=$PWD/logs/evals/schedules/v4_test_unseen_seed42/schedule_batches_2304/run_eval_batches.sh \
  bash scripts/perceptive_sonic/launch_eval_teacher_batched_tmux.sh
```

- `TASK` 必须与训练 task 族一致（如 R3A / V6 / V7 / Student-Tok5）。
- `TERRAIN_PACK=unseen` 必须带上（runner 默认已是 unseen；launcher 会透传）。
- `FULL_METRICS=1`（默认）：脚步 support/clearance/slip；快扫才设 `0`。
- 同 GPU **勿**与 train/record 并行。
- 输出：`<ckpt_dir>/evals/batched_schedule_<timestamp>/` → 各 `batch_*/` + **`merged/{summary.json,episodes.csv}`**；log 在 `logs/tmux/${SESSION}_*.log`。
- 重建（无 Isaac）：`python scripts/perceptive_sonic/write_v4_test_eval_schedule.py --pack unseen --n-batches 10`

通用 `write_schedule`（非默认；会生成 `*_batches_<N>/run_eval_batches.sh`）：

```bash
python scripts/perceptive_sonic/eval_teacher_general.py --mode write_schedule \
  --motion_keys_file <keys.txt> \
  --held_out_motion_keys_file <keys_or_held.txt> \
  --schedule_out logs/evals/schedules/<name>.json \
  --terrains pyramid_stairs,inverse_pyramid_stairs,random_grid,gaps \
  --terrain_pack unseen \
  --levels_train 3,4 --levels_hard 5,6 --seed 42 --episode_steps 500
```

### 8.3 Success 与读桶

Success（见 out_dir `NOTES.md`）= **无硬终止** ∧ `progress_ratio > progress_success`（默认 **0.75**）∧ `max_stall_duration_s < stall_max_s`（默认 1.0s）。`timeout` 单独记账，**不**计入 hard terminate，也**不**否决 success。

主产物：

- `merged/summary.json`：`overall` / `by_terrain` / `by_level` / `by_split` / `by_motion_category`
- 默认 schedule 的 `by_split.unseen_terrain` = random-rise 楼梯 OOD；`seen_geometry` = 7 种训练 PECP。**不要**再把 `unseen_terrain` 理解成「同几何更高 level」（那是 `loco_seed42_v2` / `v4_test_seed42` 旧语义）。
- `merged/episodes.csv`：逐集明细
- `NOTES.md`：口径说明

§7 第二步直接读这些表；不要另写一遍粗评脚本当主结论。

### 8.4 录视频（可选）

- 脚本：`play_gate1_record_videos.py`；`--motion_keys` 固定子集。
- 用途：桶已由 §8 锁定后，看定性失败模式；**不能替代** `summary.json` 分桶。
- 命名：`keys[mid]` + `m{mid}`；`env.reset()`（evaluating）会把 mid 置 0，录制逻辑须保留 `_assign_motion`。
- Frozen SONIC 视频录制必须走 Fabric 默认路径：**禁止传 `--disable_fabric`**。该参数会改变已验证的仿真/写入链路，可能出现机器人不执行动作的假视频。

### 8.5 ACCAD 测评（SMPL encoder 动作 OOD；补充）

相对 **G1 训练动作** 的 AMASS ACCAD OOD：走已筛过的 ACCAD 库 + 与 §8 同一套 batched launcher。  
**不能替代** §8 的 `v4_test_unseen_seed42`（那是地形几何 OOD + v4 test motion）。  
**默认数据根**（冻结官方 SONIC 平地闭环筛选后）：

`data/amass_accad/motion_lib_sonic_flat_ok/`  
（`keep_keys.txt` / `motion_keys.txt` ≈211；`robot/` + `smpl/` symlink；`summary.json` 记 keep 率）

| 勿用 | 原因 |
|------|------|
| 未筛全库 `data/amass_accad/motion_lib/` | 含 crawl/lie 等冻结 SONIC 即 `bad_orientation` 的 clip，污测评 |
| 旧 `logs/evals/schedules/accad_loco_seed42*` | 基于筛选前的小子集；与 `sonic_flat_ok` 不完全对齐 → **重建 schedule** |
| `filter_locomotion_motions.py` 文本启发式 | 已被闭环筛选取代；ACCAD carrier 勿再靠 `min_lower_std` |

日常测评 **只做 A→B→C**（转换/重筛见文末「重建库」）。

**A. 切环境（必须先于任何 write_schedule / eval）**

```bash
cd /path/to/oppo_grail
ACCAD_MOTION_LIB_ROOT=$PWD/data/amass_accad/motion_lib_sonic_flat_ok \
  source scripts/perceptive_sonic/env_accad_smpl_encoder.sh
# 确认三条：
#   MOTION_ENCODER=smpl
#   MOTION_LIBS=.../motion_lib_sonic_flat_ok/robot
#   SMPL_MOTION_LIBS=.../motion_lib_sonic_flat_ok/smpl
```

要点：robot PKL 是 **carrier（dof=0）**；人体走 SMPL encoder；Teacher residual 仍是训好的 Δa 头（与 G1 loco 同 ckpt 可测，但观测分支是 smpl）。

**B. 写定稿 schedule + batch runner（无 Isaac，可任意机跑）**

```bash
KEYS=data/amass_accad/motion_lib_sonic_flat_ok/keep_keys.txt
python scripts/perceptive_sonic/eval_teacher_general.py --mode write_schedule \
  --motion_keys_file "$KEYS" \
  --held_out_motion_keys_file "$KEYS" \
  --schedule_out logs/evals/schedules/accad_sonic_flat_ok_seed42.json \
  --terrains pyramid_stairs,inverse_pyramid_stairs,random_grid,gaps \
  --levels_train 3,4 --levels_hard 5,6 \
  --seed 42 --episode_steps 500 \
  --batch_size 256
```

- 同一 keys 文件作 motion+held → CLI 会 **odd/even 切开** train / held（与 loco 同逻辑）。
- ACCAD 建议 `--batch_size 256`（旧 256 路径；勿默认 1024 除非显存与 unique-motions 已验证）。
- 产物：`…/accad_sonic_flat_ok_seed42.json` + `…_batches_256/run_eval_batches.sh`。
- ACCAD `motion_lib_sonic_flat_ok` **无** `reference_contact_events_manifest_v1.json`。PosTrack Teacher **策略输入不含** contact_event；`encoder=smpl` 时 eval 会自动关掉 manifest 硬阻并清空 sidecar 接触 reward（仅影响回报项，不影响 success 口径）。也可显式设 `PERCEPTIVE_SONIC_DISABLE_REFERENCE_CONTACT=1`。
- 跨 ckpt 对比必须 **复用同一 schedule**（不要每 ckpt 重 seed）。

**C. batched 起评（独占 GPU；与 train/record 错开）**

```bash
ACCAD_MOTION_LIB_ROOT=$PWD/data/amass_accad/motion_lib_sonic_flat_ok \
  source scripts/perceptive_sonic/env_accad_smpl_encoder.sh

CKPT=/path/to/model_XXXX.pt \
TASK=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
GPU=2 MAX_LOAD_MOTIONS=256 FULL_METRICS=1 \
SESSION=pecp_eval_accad_<tag> \
RUN_SCRIPT=$PWD/logs/evals/schedules/accad_sonic_flat_ok_seed42_batches_256/run_eval_batches.sh \
  bash scripts/perceptive_sonic/launch_eval_teacher_batched_tmux.sh
```

读桶：与 §8.3 相同 → `merged/summary.json`。  
报告时标明 **schedule=`accad_sonic_flat_ok_seed42` + encoder=smpl**，勿与 `v4_test_unseen_seed42` / `loco_seed42_v2` 数字混称「同一 benchmark」。

**评测分工**

| 目的 | schedule |
|------|----------|
| 训后诊断 / 选最佳 ckpt / 目标包验收 | **`v4_test_unseen_seed42`（§8，默认）** |
| 只比训练几何、不要 random-rise | `v4_test_seed42`（7 种 PECP；非默认） |
| 复现 08-06/08-12 Teacher↔Student 旧数字 | `loco_seed42_v2`（历史冻结） |
| AMASS ACCAD 动作泛化 | **`accad_sonic_flat_ok_seed42`（本节）** |

两条都要时可并行不同 GPU；**同一 GPU 禁止**两路 Isaac。

**重建库（仅当用户要重筛 / 换数据；非日常）**

```bash
# 1) 原始 ACCAD → robot+smpl（一次性）
python scripts/perceptive_sonic/convert_amass_accad_to_sonic_smpl.py \
  --input data/amass_accad/raw/ACCAD --output data/amass_accad/motion_lib --fps 30

# 2) 冻结 SONIC 平地闭环筛选 → sonic_flat_ok
source scripts/perceptive_sonic/env_accad_smpl_encoder.sh   # 指向全库
CUDA_VISIBLE_DEVICES=N python scripts/perceptive_sonic/filter_accad_by_frozen_sonic_flat.py \
  --task=Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A \
  --keys_file=data/amass_accad/motion_lib/motion_keys.txt \
  --num_envs=64 --headless \
  --out_dir=data/amass_accad/motion_lib_sonic_flat_ok
# 核验 summary.json：keep_rate、reasons（预期主因 bad_orientation）
# 然后回到 A→B 重建 schedule
```

硬终止即 reject；走完 clip = keep。多 env 筛选脚本已用本地步数 + 每步 re-pin，勿回退旧逻辑。

## 9. 写代码习惯（本仓库）

- 只改任务相关文件；不顺手大重构、不乱加 markdown（**train log 除外且需用户意图**）。
- Reward 热路径保持 torch 向量化；复杂几何进 `*_math.py` + 单测。
- 新 task：注册名清晰（`…-DeltaA-Intent-R3X`）；experiment_name 便于 TB 分栏。
- 中文回复用户；技术标识（task id、标量名）保留原文。

## 10. 实验日志

用户要求记录时更新 `docs/perceptive_sonic_teacher_train_log.md`：

1. 文首**索引表**状态 / 路径 / 末 ckpt  
2. 正文追加启动命令、差异表、TB 结论  
3. 暂停 / 重启 / 断言（如「Δh 劣于 Δa」）写清楚适用范围（同 soft、scratch）
4. 若做过 §7 诊断：记下最佳 ckpt、最大失败桶、**目标包或消融假设**、验收口径

## 11. 决策捷径

| 场景 | 做法 |
|------|------|
| 训练刚结束 / 要尽快抬 Teacher | **§7 目标模式**：一条失败链上的**连贯打包**（可含 P1+P2）；scratch；同 schedule 分桶验收 |
| 要归因「到底是谁生效」 | **§7 消融模式**：单变量；多卡并行多条 |
| 只拧小 coef、TB 几乎不动 | 加大打包幅度或改 reward **结构**（正负对称），勿再空转平台 |
| 要分桶 / 比 ckpt | batched `v4_test_unseen_seed42` → `merged/summary.json`（`--terrain_pack unseen`） |
| 要 ACCAD / AMASS 动作 OOD | §8.5：`motion_lib_sonic_flat_ok` + `accad_sonic_flat_ok_seed42`；encoder=smpl |
| 整链抬腿被 residual/action_rate/hinge 掣肘 | task `…-R3A-Lift-LegChain`（BaseCurr：腿 mag 0.25×、action_rate 分权；hinge：真 upper 严 / hip-knee(+vel 含踝) 松；关 feet_acc） |
| 想加强落脚/净空 | soft 聚合；优先恢复/加重**正向 clearance**，勿只加罚、勿恢复硬方波 |
| terrain 平台在 ~4.x | 查 promote 门槛与难行曝光；可考虑更难起步分布或放宽与 PECP 成功对齐的门槛 |
| KL≫desired 且 LR=地板 | 停续训；新跑处理 desired_kl / LR schedule；先保证还能学 |
| 想试架构 | 仅当目标函数已明显改进后；否则回到 reward/loss/curriculum |
| 想试 Δh | 短对照即可；预期弱于 Δa |
| KL 因 NaN/σ→0 炸了 | 停扩容；查 reward 数值与 wrist floor |
| 多实验重启 | scratch + 空闲 GPU 分配 + 更新索引表 |
| TCRS / 楼梯 motion 修复 | **冻结配方**见 `docs/tcrs_pipeline_prompt2.md` § Frozen formal recipe；默认 = **PMT 管线 + `safe_foothold=True`** + Isaac exact densify accept；改 `TCRSConfig` 默认前先重跑 panic L4 accept |
| TCRS GPU batch (Prompt3) | `mdp/motion_terrain_repair/batch/`；post-smooth 必须 trajectory-level；exact 必须 time×B-env；terrain cache≠terrain truth；bench: `bench_batched.py`（CUDA Events） |

## 12. 论文参考（调用时读，不替代本 skill）

工程流程仍以本文为准。需要某篇论文的背景、方法公式或实验数字时，读对应 project skill（`SKILL.md` 概要 + `references/reference.md` 细节）：

| 主题 | skill |
|------|-------|
| SONIC / FSQ token / 运动跟踪缩放 | `paper-sonic` |
| GRAIL 数字 HOI、物体 adaptor、场景高程微调 | `paper-grail` |
| SceneBot 接触命令、从运动重建场景 | `paper-scenebot` |
| SSR 想象落脚、预接触支撑、等变镜像、分地形 AMP | `paper-ssr` |
| PBFM / TCRS、identity gate、目标帧蒸馏 | `paper-perceptive-bfm` |
| BeyondMimic 紧凑跟踪、引导扩散 | `paper-beyondmimic` |
| ZEST 零样本模仿、自适应 RSI、辅助力矩课程 | `paper-zest` |
| ScaleBFM / BFM 缩放、Humanoid Transformer、全局一体跟踪、掩码控制模式 | `paper-scale-bfm` |
| ResMimic / GMT 残差 loco-manipulation、点云物体奖励、接触奖励、虚拟物体力课程 | `paper-resmimic` |
| LightLP / 感知全身 parkour、多技能蒸馏、种子参考增广、过渡 AMP | `paper-light-loco-parkour` |
