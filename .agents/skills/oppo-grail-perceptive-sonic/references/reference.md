# Oppo GRAIL Perceptive SONIC · 参考附录

配合 [SKILL.md](SKILL.md)。此处放不需要每次全读的文件地图与已验证结论。

## 目录与入口

```
oppo_grail/
├── source/unitree_rl_lab/.../tasks/perceptive_sonic/
│   ├── __init__.py                      # gym.register (Teacher + Student V0)
│   ├── perceptive_sonic_env_cfg.py      # Env / Rewards / Curriculum / StudentV0
│   ├── agents/rsl_rl_perceptive_sonic_teacher_cfg.py
│   ├── agents/rsl_rl_perceptive_sonic_student_cfg.py
│   └── mdp/
│       ├── perceptive_rewards.py
│       ├── r3a_reward_math.py           # soft / gated_sum / swept
│       ├── adapt_lead_rewards.py
│       ├── hierarchical_intent*.py
│       └── foothold_intent.py
├── rsl_rl/rsl_rl/
│   ├── modules/perceptive_sonic_teacher/  # actor, adaptor, residual
│   ├── modules/perceptive_sonic_student/  # depth Student V0
│   ├── algorithms/perceptive_sonic_teacher/ppo.py
│   ├── algorithms/perceptive_sonic_student/behavioral_cloning.py
│   ├── runners/perceptive_sonic_teacher/
│   └── runners/perceptive_sonic_student/  # DistillRunner（obs 组装在此）
├── scripts/rsl_rl/train.py
├── scripts/perceptive_sonic/              # record / eval / diagnose
├── tests/test_perceptive_sonic_*.py
└── docs/perceptive_sonic_{teacher,student}_*.md
```

常用 task id（Δa Intent 族）：

- `…-DeltaA-Intent`（R3）
- `…-DeltaA-Intent-R3A`（soft reward 默认挂这里）
- `…-DeltaA-Intent-R3A-Lift` / `…-Lift-BaseCurr` / `…-Lift-LegChain`（goal pack；LegChain=BaseCurr + 腿 mag↓/分组 action_rate/hinge 上下身拆分/关 feet_acc）
- `…-FootholdActualV7EventGru`（单 critic）/ `…-V7EventGru-GroupedGAE`（task+terrain 双头）/ `…-V7EventGru-TripleGAE`（task / terrain / safety 三头；同一 V7 env）
- `…-DeltaA-Intent-R3A-NoArms`（Δa 仅腿+腰 15 维；手臂钉 `a_SONIC`）
- `…-DeltaA-Intent-R3B` … `R3E`、`R3D2`
- `…-DeltaH-Intent-R3A`（软对照，默认不长训）
- `…-Hierarchical-Oracle-H1`
- `…-Depth-Student-V0`（depth → Δa，在线 BC）

## Soft reward 检查清单（改 reward 后）

- [ ] `smooth_signals=True` 出现在相关 RewTerm params
- [ ] 无偏 softmax 聚合；无 `logsumexp + logN/β` 虚高
- [ ] `foot_touchdown_support` 若与 phase support 重叠则保持 `None`
- [ ] 惩罚类使用 `gated_sum` / 出口 `_finite_reward`
- [ ] 单元测试覆盖：混入 `nan/inf` ray、非激活门、无偏高度
- [ ] 上车后 3k–8k 看 KL / wrist std / terrain

## 训练日志标量（rsl_rl Teacher）

常见 TB 路径：`logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/`

额外 std 拆分（Δa）：`std/{legs,waist,arms,wrist}_mean`、`std/{left,right}_wrist_roll`、`std/min`。  
Δh 仅有全局 std 时看 `std/min` + `Policy/mean_noise_std`。

## 已验证结论（勿重复踩坑）

1. **硬 R3a**：KL 相对 R3 异常抬升，terrain≈3.5 平台；wrist-roll 可塌到 ~0.002。  
2. **R3a-soft**：KL 回到 R3 量级，terrain 可过 4.0+；wrist floor 有效。  
3. **同 soft：Δh < Δa**：Δh KL 正常但 terrain≈3.5、reward/ori 更差；已停长训。  
4. **架构消融**应在 soft 上 scratch，不 resume 硬 ckpt。  
5. **录视频文件名**与 motion_lib key / bones 一致；时长指纹可校验。

细节数字与 run 目录以 `docs/perceptive_sonic_teacher_train_log.md` 为准。

## 评测口径（摘要）

完整步骤见 [SKILL.md §8](SKILL.md)。**2026-08-20 起默认**：

- 定稿：`logs/evals/schedules/v4_test_unseen_seed42/`（10×2304；v4 **test**；`--terrain_pack unseen`）。
- `unseen_terrain` = `random_pyramid_stairs` / `random_inverse_pyramid_stairs`（训练未见的随机级高），不是加难行。
- 生成器：`python scripts/perceptive_sonic/write_v4_test_eval_schedule.py --pack unseen`。
- 历史 `loco_seed42_v2` / `v4_test_seed42` 数字不要与本口径混比。

## ACCAD / SMPL 评测（摘要）

完整步骤见 [SKILL.md §8.5](SKILL.md)。要点：

- 测评库：`data/amass_accad/motion_lib_sonic_flat_ok/`（非未筛全库）。
- 环境：`ACCAD_MOTION_LIB_ROOT=<该库> source scripts/perceptive_sonic/env_accad_smpl_encoder.sh`
- 定稿 schedule 名约定：`logs/evals/schedules/accad_sonic_flat_ok_seed42*`；batch=256。
- 训后诊断默认走 `v4_test_unseen_seed42`；ACCAD 是**动作** OOD 补充，不要混 schedule 比数字。

## 相关规则

- `AGENTS.md`：禁止训练 `.sh`；tmux 多行命令。
- 公司级内网防泄露：仓库级 AGENTS.md 规则。

## README 安装顺序（摘要）

1. 可用的 Isaac Lab / Isaac Sim（sonic conda）  
2. 本仓可编辑安装 + `gear_sonic` / 官方 ckpt  
3. Motion lib 缓存与 `PERCEPTIVE_SONIC_MOTION_LIBS`  
4. 冒烟：`scripts/rsl_rl/train.py` 小 `num_envs` / 少 iteration  

完整步骤见仓库根目录 `README.md`。
