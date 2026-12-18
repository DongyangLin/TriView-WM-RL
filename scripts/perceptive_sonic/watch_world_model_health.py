"""Read-only monitoring of the two WM learners. Write reports outside rank directories."""
import argparse
import json
import math
import os
import statistics
import subprocess
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

TAGS = {
    "Train/mean_reward": "回合回报",
    "Train/mean_episode_length": "回合长度",
    "Authority/mu_delta_a_abs": "残差绝对均值",
    "Authority/Terrain/flat/mu_abs": "平地残差绝对均值",
    "Episode_Termination/bad_orientation": "姿态失败指标",
    "Episode_Reward/foot_slip": "滑脚奖励率",
    "Episode_Reward/foot_stance_support": "支撑奖励率",
    "Episode_Reward/foot_swept_clearance_gaussian": "净空奖励率",
}
FIELDS = {
    "real_reward": "实采每步奖励", "mean_imagined_reward": "想象每步奖励",
    "terrain_level_mean": "地形等级", "wm_loss": "WM 损失", "wm_state_mse": "WM 状态 MSE",
    "critic_loss": "Critic 损失", "actor_loss": "Actor 损失", "actor_grad_norm": "裁剪前 Actor 梯度范数",
    "actor_flat_identity_cost": "平地正则", "actor_upper_waist_cost": "上肢正则",
    "imagined_valid_fraction": "想象有效步比例", "mean_survival": "想象存活比例",
    "touchdown_cut_fraction": "落脚截断比例", "lr": "学习率",
    "seconds": "整轮用时（秒）", "wm_update_time": "WM 拟合（秒）",
    "actor_critic_time": "想象及策略更新（秒）",
}
CONTACT = "wm_all_contact/"
STAIRS = CONTACT + "stumble_stairs/"


def progress(path):
    """Ignore a partially written trailing JSON line."""
    if not path.exists():
        return 0
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 131072))
        for line in reversed(stream.read().splitlines(keepends=True)):
            if line.endswith(b"\n"):
                try:
                    return json.loads(line)["iteration"] + 1
                except (ValueError, KeyError):
                    continue
    return 0


def read_windows(rank, end, width, warnings):
    rows = [[], []]
    resets = skipped = gaps = nonfinite = 0
    with (rank / "iterations.jsonl").open() as f:
        for n, line in enumerate(f):
            row = json.loads(line)
            step = row["iteration"]
            gaps += int(n != step)
            resets = max(resets, row["numerical_resets"])
            nonfinite += int(any(isinstance(x, float) and not math.isfinite(x) for x in row.values()))
            skipped += int((row["actor_enabled"] and not row["actor_updated"])
                           or row["wm_updates_applied"] != row["wm_updates"])
            if step >= end - 2 * width:
                rows[int(step >= end - width)].append(row)
            if step >= end - 1:
                break
    for number, label in [(gaps, "记录序号不连续"), (resets, "累计数值重置"),
                          (nonfinite, "出现非有限值的轮次"), (skipped, "更新不完整的轮次")]:
        if number:
            warnings.append(f"{rank.name} {label} {number}")
    if any(len(w) != width for w in rows):
        warnings.append(f"{rank.name} 对照窗口记录缺失")
    return rows


def events(rank, end, width):
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
    groups = [defaultdict(list), defaultdict(list)]
    for path in sorted(rank.glob("events.out.tfevents.*")):
        for e in LegacyEventFileLoader(str(path)).Load():
            if e.step < end - 2 * width:
                continue
            if e.step >= end:
                # Some time-axis tags use elapsed seconds as the step.
                continue
            for v in e.summary.value:
                if v.tag in TAGS:
                    groups[int(e.step >= end - width)][v.tag].append(v.simple_value)
    return groups


def check_weights(ranks, end, warnings):
    import torch
    torch.set_num_threads(2)
    paths = [d / f"model_{end-1}.pt" for d in ranks]
    if not all(p.is_file() for p in paths):
        warnings.append("至少一个 rank 缺少本轮检查点")
        return
    snapshots = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in paths]
    if any(c["iteration"] != end for c in snapshots):
        warnings.append("检查点内部迭代数与目标不符")
    if snapshots[0]["metadata"].get("scene_fingerprint") != snapshots[1]["metadata"].get("scene_fingerprint"):
        warnings.append("两卡地形网格指纹不同")
    for name in ("world_model", "policy", "critic"):
        x, y = (c["modules"][name] for c in snapshots)
        if x.keys() != y.keys() or any(
            not torch.isfinite(v).all() or not torch.equal(v, y[k]) for k, v in x.items() if torch.is_tensor(v)
        ):
            warnings.append(name + " 权重存在非有限值或两卡不一致")


def mean(values):
    return statistics.fmean(values) if values else None


def summarize(rows, tb):
    out = {k: mean([s[k] for s in rows if k in s]) for k in FIELDS}
    out.update({k: mean(tb[k]) for k in TAGS})
    def ratio(a, b):
        denom = sum(row[b] for row in rows)
        return sum(row[a] for row in rows) / denom if denom else None
    for phase in ("swing", "stance"):
        key = CONTACT + "force15/" + phase
        out[phase] = ratio(key + "_errors", key + "_samples")
    tp, fp, fn = [sum(s[STAIRS + k] for s in rows)
                  for k in ("true_positive", "false_positive", "false_negative")]
    out.update(positive=tp+fn, recall=tp/(tp+fn) if tp+fn else None,
               precision=tp/(tp+fp) if tp+fp else None,
               peak=max((s["pytorch_peak_allocated_bytes"] for s in rows), default=0)/2**30)
    return out

def diagnose(ranks, end, width):
    warnings = []
    windows = [read_windows(d, end, width, warnings) for d in ranks]
    check_weights(ranks, end, warnings)
    pairs = [a + b for a, b in zip(*windows)]
    if any(a["iteration"] != b["iteration"] or a["sim_steps"] != b["sim_steps"]
           for a, b in zip(windows[0][1], windows[1][1])):
        warnings.append("两卡采集步数或迭代号不同")
    tb = [defaultdict(list), defaultdict(list)]
    for rank in ranks:
        ev = events(rank, end, width)
        if not ev[1]["Authority/mu_delta_a_abs"]:
            warnings.append(rank.name + " 缺少近期 TensorBoard 残差记录")
        for i in range(2):
            for tag in TAGS:
                tb[i][tag].extend(ev[i][tag])
    before, now = [summarize(rows, tags) for rows, tags in zip(pairs, tb)]
    def relative(k, factor, message):
        if before[k] and before[k] > 0 and now[k] is not None:
            if (now[k] < before[k]*factor if factor < 1 else now[k] > before[k]*factor):
                warnings.append(message)
    relative("real_reward", .8, "实采每步奖励下降超过 20%")
    relative("mean_survival", .85, "想象存活比例下降超过 15%")
    relative("wm_state_mse", 1.5, "状态预测误差上升超过 50%")
    relative("critic_loss", 2., "Critic 损失超过上个窗口两倍")
    relative("Authority/mu_delta_a_abs", .25, "残差幅度骤降，检查策略坍塌")
    relative("Authority/mu_delta_a_abs", 2., "残差幅度翻倍，检查过度干预")
    if (now["Authority/mu_delta_a_abs"] or 0.) < 1.e-4:
        warnings.append("残差几乎为零或缺少数据")
    if (now["imagined_valid_fraction"] or 0.) < .75:
        warnings.append("想象有效步比例低于 75%")
    if (now["Episode_Termination/bad_orientation"] or 0.) > .25:
        warnings.append("姿态失败指标高于 25%")
    if now["positive"] >= 50 and now["recall"] < .5:
        warnings.append("台阶侧碰召回低于 50%，注意模型偏差")
    if (now["swing"] or 0.) > .4:
        warnings.append("15 N 低载荷误报高于 40%，注意滑脚奖励偏差")
    if now["mean_imagined_reward"] is not None and abs(now["real_reward"]-now["mean_imagined_reward"]) > .03:
        warnings.append("实采和想象平均步奖励差超过 0.03")
    labels = {**FIELDS, **TAGS, "swing": "低载荷误报率", "stance": "承重漏报率",
              "positive": "台阶侧碰正例数", "recall": "台阶侧碰召回", "precision": "台阶侧碰精度",
              "peak": "PyTorch 峰值分配（GiB）"}
    status = "发现需要复核的信号" if warnings else "未发现明显运行异常或策略坍塌信号"
    lines = [status, "", *(f"- {w}" for w in warnings), "",
             f"检查了两卡截至第 {end} 轮的更新、数值重置、检查点同步和近期趋势。以下为相邻两个窗口的双卡统计。",
             "", f"| 指标 | {end-2*width+1}–{end-width} 轮 | {end-width+1}–{end} 轮 |", "|---|---:|---:|"]
    def fmt(x):
        return "无数据" if x is None else f"{x:.5g}"
    lines.extend(f"| {label} | {fmt(before[k])} | {fmt(now[k])} |" for k, label in labels.items())
    lines.extend(["", "阈值仅供排查。接触按计数汇总，分母为零时不估计比率。训练曲线不能替代独立成功率测评。"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--target", type=int, default=15000)
    parser.add_argument("--window", type=int, default=500)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--session")
    args = parser.parse_args()
    end = args.target
    if not 0 < 2 * args.window <= end:
        parser.error("Need two complete windows")
    ranks = [args.run / f"rank_{i}" for i in (0, 1)]
    output = args.output or args.run
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"health_{end}.md"
    def save(body):
        text = f"# Teacher F WM 第 {end} 轮健康检查\n\n{args.run.name} · {datetime.now().astimezone():%F %T %Z}\n\n{body}\n"
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return text

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print("Monitoring", args.run, "until both ranks complete", end, flush=True)
    last, changed = None, time.monotonic()
    while True:
        done = [progress(d / "iterations.jsonl") for d in ranks]
        if min(done) >= end:
            save(f"两卡均已完成第 {end} 轮，正在核对指标和权重。")
            try:
                body = diagnose(ranks, end, args.window)
            except Exception as exc:
                traceback.print_exc()
                body = f"检查未完成，无法判断健康状态。诊断进程报错 {exc}"
            break
        if not args.session:
            raise SystemExit("Target not reached")
        if last != done:
            last, changed = done, time.monotonic()
            save(f"监测中。rank 0 已完成 {done[0]} 轮，rank 1 已完成 {done[1]} 轮。两卡到达目标后自动生成报告。")
        if time.monotonic() - changed > 2700:
            save(f"两卡进度 {done} 已超过 45 分钟未变化，需要检查，监测仍在继续。")
        status = subprocess.run(["tmux", "has-session", "-t", "=" + args.session], capture_output=True)
        if status.returncode:
            body = f"训练会话提前结束。两卡最后完成的轮数为 {done}，未达到目标。请核对控制台日志。"
            break
        time.sleep(30)
    report = save(body)
    print(report, flush=True)
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(str(output / "health")) as writer:
        writer.add_text("WM/health", report, min(end, min(done)))


if __name__ == "__main__":
    main()
