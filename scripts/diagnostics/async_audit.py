"""Offload only the frozen paired Newton episodes to an explicitly assigned spare GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys

import torch


class PairedAudit:
    def __init__(self, args, local_rank, directory):
        self.args = args
        self.directory = Path(directory)
        self.gpu = str(args.paired_audit_gpus[local_rank])
        if self.gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(","):
            raise ValueError("A paired audit GPU must be separate from the training ranks")
        self.job = None

    def submit(self, checkpoint, iteration):
        if self.job is not None:
            return False
        try:
            used = subprocess.check_output(
                ["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            if int(used) > 512:
                return False
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        args = self.args
        folder = self.directory / "paired_workers" / str(iteration)
        # Retention may remove the original before the worker has opened the replay.
        link = folder / "checkpoint.pt"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve().parents[1] / "rsl_rl/train.py"),
            "--headless",
            "--viz",
            "none",
            "--architecture=v1",
            "--training-paired-audit",
            "--v1-eval",
            str(link),
            "--output",
            str(folder),
            "--run_name",
            "eval",
            "--full-terrain" if args.full_terrain else "--small-terrain",
            "--num_envs",
            str(args.num_envs),
            "--max-motions",
            str(args.max_motions),
            "--seed",
            str(args.seed),
            "--sonic-root",
            str(args.sonic_root),
            "--sonic-base",
            str(args.sonic_base),
            "--native-asset-cache",
            str(args.native_asset_cache),
            "--buffer_steps",
            str(args.buffer_steps),
            "--replay_device",
            "cpu",
            "--eval-steps",
            "32",
        ]
        if args.event_touchdown:
            cmd.append("--event-touchdown")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("TORCHELASTIC_", "NCCL_"))
            and k
            not in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
        }
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        linked = False
        try:
            folder.mkdir(parents=True, exist_ok=False)
            link.hardlink_to(checkpoint)
            linked = True
            with (folder / "console.log").open("w") as log:
                process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            if linked:
                link.unlink(missing_ok=True)
            print(f"[paired-audit] Running synchronously after launch error {exc}", flush=True)
            return False
        self.job = process, iteration, folder
        return True

    def collect(self, writer, *, wait=False):
        if self.job is None:
            return
        process, iteration, folder = self.job
        if not wait and process.poll() is None:
            return
        from scripts.diagnostics.audit_v1 import flatten

        try:
            result = folder / "eval" / "paired.json"
            if process.wait() or not result.is_file():
                raise RuntimeError(f"Paired audit failed, see {folder / 'console.log'}")
            report = json.loads(result.read_text())
            result.replace(self.directory / f"paired_{iteration}.json")
            for key, value in flatten(report, "audit/paired"):
                if isinstance(value, (int, float)):
                    writer.add_scalar("WMRL/" + key, value, iteration)
            writer.add_scalar("WMRL/audit/paired_worker_ok", 1, iteration)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[paired-audit] {exc}", flush=True)
            writer.add_scalar("WMRL/audit/paired_worker_ok", 0, iteration)
        finally:
            (folder / "checkpoint.pt").unlink(missing_ok=True)
            self.job = None


def evaluate_checkpoint(runner, saved):
    from scripts.diagnostics.eval_v1 import training_evaluation

    meta, state = saved["metadata"], saved["runner_state"]
    if meta["scene_fingerprint"] != runner.adapter.scene_fingerprint:
        raise ValueError("Paired worker terrain differs from training")
    runner.rank = meta["rank"]
    runner.env.load_training_state_dict(state["environment"])
    # Consume the one-time DR restore before the normal seeded evaluation reset.
    runner.env.reset(torch.arange(runner.env.num_envs, device=runner.device))
    runner.replay.load_state_dict(saved["replay"])
    runner.policy.set_feedback(False)
    report = training_evaluation(runner)
    (runner.run_dir / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
