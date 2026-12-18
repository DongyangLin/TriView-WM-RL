# 实验档案

[当前训练命令](../training.md) · [代码入口](../../README.md)

这里保留拆仓前的设计、测量和复现记录。文中标识、命令、设备编号、检查点和日志位置对应当时的环境。未随仓库提供的日志与历史代码标为归档路径。

| 主题 | 记录 |
| --- | --- |
| 模型设计与训练预检 | [初版 RSSM](triview_rssm.md) · [五帧规划](triview_preflight.md) |
| 接触建模 | [Wrench 对照](triview_rssm/wrench/) · [接触来源](triview_rssm/contact_sources/) · [三路分解](triview_rssm/split_wrench/) · [冲击时序](triview_rssm/impact_timing/) |
| 训练稳定性 | [坍塌复盘](triview_rssm/collapse/) · [1600 轮试跑](triview_rssm/split1600/) · [梯度与截断](triview_rssm/guard_fd/) |
| 仿真验证 | [物理复核](triview_rssm/physics/) · [统一接触](triview_rssm/unified/) · [反传实验](triview_rssm/gradient/) |
| 前期对照 | [v18](wm_v18_audit.md) · [v19](wm_v19_progress.md) · [旧环境](world_model_setup.md) · [训练日志](teacher_train_log.md) |
