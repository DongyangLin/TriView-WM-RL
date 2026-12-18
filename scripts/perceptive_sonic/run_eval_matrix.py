"""Run independent paper full-motion evaluations sequentially on one assigned GPU.

Launch one instance per GPU in detached tmux. Each process reuses the same
complete duration-sorted v8n8 episode set; no training or checkpoint edits.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def run(plan_path: Path, gpu: int) -> None:
    plan = json.loads(plan_path.read_text())
    repo = Path(plan["repo_root"]).resolve()
    runner = Path(plan["runner"]).resolve()
    expected_episodes = int(plan["episode_count"])
    if not runner.is_file() or not os.access(runner, os.X_OK):
        raise FileNotFoundError(f"Evaluation runner missing or not executable: {runner}")
    jobs = [item for item in plan["jobs"] if int(item["gpu"]) == gpu]
    if not jobs:
        raise ValueError(f"No jobs assigned to GPU {gpu}")
    for item in jobs:
        # Keep the checkpoint *path* as supplied: the Flatten-MLP evaluation
        # carrier is a symlink whose adjacent params/agent.yaml maps the
        # colleague's SONIC path to this host. resolve() loses that carrier.
        checkpoint = Path(item["checkpoint"]).absolute()
        out = Path(item["out_root"]).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update(
            {
                "CKPT": str(checkpoint),
                "TASK": item["task"],
                "GPU": str(gpu),
                "FULL_METRICS": "1",
                "FULL_MOTION_CLIP": "1",
                "TERRAIN_PACK": "unseen",
                "MAX_LOAD_MOTIONS": "2048",
                "PERCEPTIVE_SONIC_MOTION_LIBS": plan["motion_lib"],
                "PERCEPTIVE_SONIC_MOTION_FAMILY_MANIFEST": "off",
                "ZERO_RESIDUAL_JOINTS": item.get("zero_residual_joints", ""),
                "EVAL_CONDA_SH": plan["conda_sh"],
                "EVAL_CONDA_ENV": "sonic",
                "OUT_ROOT": str(out),
            }
        )
        # Isaac/USD temporary layers must be private to each concurrently
        # running GPU worker; shared /tmp/IsaacLab can invalidate references.
        tmp_dir = repo / "logs" / "eval_tmp" / f"paper_fullclip_gpu{gpu}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(tmp_dir)
        env.pop("MAX_STEPS", None)
        log_path = out / "fullclip_runner.log"
        print(f"[matrix] GPU{gpu} START {item['name']} -> {out}", flush=True)
        with log_path.open("a") as log:
            result = subprocess.run(
                ["bash", str(runner)],
                cwd=repo,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"{item['name']} failed exit={result.returncode}; see {log_path}")
        merged = out / "merged" / "summary.json"
        summary = json.loads(merged.read_text())
        if summary.get("evaluation_horizon_mode") != "full_motion_clip":
            raise RuntimeError(f"{item['name']} missing full_motion_clip marker")
        if int(summary["overall"]["n"]) != expected_episodes:
            raise RuntimeError(f"{item['name']} wrong episode count")
        print(
            f"[matrix] GPU{gpu} DONE {item['name']} n={expected_episodes} "
            f"success={summary['overall']['success_rate']:.4%}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    run(args.plan, args.gpu)


if __name__ == "__main__":
    main()
