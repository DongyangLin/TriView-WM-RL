"""Exercise the documented launch recipes without starting a simulator."""

import os
from pathlib import Path
import re
import shlex
import sys

import pytest

from scripts.rsl_rl import train
from triview import compat


def test_flat_identity_ignores_invalid_rays():
    import torch
    from triview.sonic.losses import compute_flat_mask

    heights = torch.tensor([[0.2, 0.2, torch.nan], [0.0, 0.2, 0.0], [torch.nan] * 3])
    torch.testing.assert_close(compute_flat_mask(heights), torch.tensor([[1.0], [0.0], [0.0]]))


@pytest.mark.parametrize("recipe", ["smoke", "split_wrench"])
def test_documented_training_arguments(recipe, tmp_path, monkeypatch):
    pytest.importorskip("isaaclab.app")
    doc = (Path(__file__).parents[1] / "docs/training.md").read_text()
    commands = re.findall(r"python -u scripts/rsl_rl/train.py (.*?)2>&1", doc, re.S)
    command, = [cmd for cmd in commands if f"--run_name={recipe} " in cmd]
    options = shlex.split(command.replace("\\\n", " "))
    for relative in (
        "motions/reference_contact_events_manifest_v1.json",
        ".local/dependencies/GEAR_SONIC/gear_sonic/envs/manager_env/robots/g1.py",
        ".cache/sonic_release_g1.pt",
        ".cache/scene/current_g1_usd/asset_manifest.json",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", *options])
    monkeypatch.setenv("TRIVIEW_MOTION_LIBS", str(tmp_path / "motions"))
    monkeypatch.setenv(compat.LEGACY_MOTION_ENV, "unused")
    args, motions = train.parse_args()
    assert motions == os.environ["TRIVIEW_MOTION_LIBS"]
    assert args.task == "TriView-G1" and args.split_wrench
    assert args.output == tmp_path / "logs/triview"
    ranks = args.nproc_per_node if args.distributed else 1
    cfg = train.training_config(args).for_num_envs(args.num_envs, ranks)
    if recipe == "smoke":
        assert (ranks, cfg.wm_batch, cfg.pi_batch) == (1, 16, 16)
        assert cfg.feedback_enabled(0)
    else:
        assert (ranks, cfg.wm_batch, cfg.pi_batch) == (2, 1024, 1024)
        assert not cfg.feedback_enabled(599) and cfg.feedback_enabled(600)
        for rank in range(2):
            folder = tmp_path / f"previous/rank_{rank}"
            folder.mkdir(parents=True)
            (folder / "model_499.pt").touch()
        (folder / "model_999.pt").touch()
        args.resume = tmp_path / "previous"
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv("WORLD_SIZE", "2")
        assert train.launch(args)[:3] == (1, 1, 2)
        assert args.resume == folder / "model_499.pt"
