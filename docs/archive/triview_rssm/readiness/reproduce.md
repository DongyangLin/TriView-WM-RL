# 复现 TriView 长训前复查

> 历史记录，命令和数据路径对应当时的工作区。当前入口见[训练指南](../../../training.md)。

2026-12-18。使用仓库根目录、p-sonic-wm 环境、本地冻结回放。所有脚本只读策略与既有检查点。当前 CPU 版需要可写 Warp 缓存，Warp 初始化在无 GPU 时也会打印 CUDA 设备不可用提示。下列命令串行执行便于复现，实测按环境编号并发执行了各分片。对比时固定设备、批次和随机种子。

## 碰撞模型与接触查询

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate p-sonic-wm
export PYTHONPATH="$PWD:$PWD/rsl_rl:$PWD/source/unitree_rl_lab:$PWD/.local/dependencies/GEAR_SONIC"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
q=$(mktemp -d)
export WARP_CACHE_PATH="$q/warp"
s=scripts/perceptive_sonic
d=logs/rsl_rl/triview_rssm/teacher_f/triview_wrench62_gpu89_30k_r500_20261217
z=logs/runtime_checks/triview_sources_1217
mesh=.cache/world_model_native_scene/mesh_d06457fe2500209a.npz
python -u "$s/fit_triview_side.py" "$d" --device cpu --mesh "$mesh" --sources-root "$z" \
  --batch 128 --lr .0002 --seed 74 --updates 600 --fit-only --save-fit "$q/cpu" \
  --options '{"foot_pair":true,"local_side":true,"side_amplitude":48,"split_wrench":true,"impact_timing":true}' \
  --report "$q/cpu.json"
export OMP_NUM_THREADS=2
for plan in "300 8 8 1499" "600 8 8 499 1499 2499" "600 32 4 1499"; do
  read -r updates horizon shards steps <<< "$plan"
  for ((i=0; i<shards; i++)); do
    tag=c${updates}_h${horizon}_${i}
    python -u "$s/audit_triview_drift.py" "$d" --mesh "$mesh" --sources-root "$z" \
      --fit "$q/cpu/fit_$updates.pt" --device cpu --shards "$shards" --shard "$i" \
      --batch 512 --steps $steps --group c --horizon "$horizon" \
      --dump "$q/$tag.pt" --report "$q/$tag.json"
  done
done
python - "$q" <<'PY'
import sys, pathlib, json
from scripts.perceptive_sonic.audit_triview_drift import combine
root = pathlib.Path(sys.argv[1])
for name in ('c300_h8', 'c600_h8', 'c600_h32'):
    x = combine(list(root.glob(name+'_*.pt')))
    (root/(name+'.json')).write_text(json.dumps(x, indent=2, allow_nan=False)+'\n')
PY
```

训练使用 [Newton 统一起点组](../contact_sources/README.md) 第 499 和 2499 轮偶数环境，评估用奇数环境。每组 512 个评估环境。从每段首帧的真实历史启动，跟随记录动作递推。跨重置的后缀不计分，发现有效段内预测发散则脚本报错。各替换组在窗口首帧与原始输出逐元素对齐。样本按环境列重采样 2,000 次，所有条件使用同样的索引。区间只描述本批环境的波动，不涵盖训练种子或动作库变化。32 步只用完整窗口，最后 16 行不参与。

## 残差干预

```bash
c=logs/runtime_checks/triview_collapse_1217
for model in ref both25; do
  for seed in 9 10 11; do
    python -u "$s/audit_triview_collapse.py" "$c/tvcheck_${model}_1217" --mesh "$mesh" \
      --steps 379 --sample-seed "$seed" --batch 256 --noise --device cpu \
      --shared-replay "$c/tvcheck_frozen_1217/model_379.pt" --report "$q/${model}_$seed.json"
  done
done
python -m pytest -q rsl_rl/tests/test_world_model_teacher*.py rsl_rl/tests/test_triview*.py tests/test_perceptive_sonic_reward_math.py
```

三批起点允许重复。缩放系数作用于每次重规划输出，FiLM 内部比较不变。用同一训练噪声做 ±5% 中心差分。模型回报用原始折扣与截断规则，去掉 Critic 接续项后重算得到 WM 前缀，差额为接续贡献。扣除平地、上肢腰、动作块一致性和各自配置的起点残差代价后比较目标方向。修复版缩放 1.05 允许诊断扰动越过原输出限幅。
