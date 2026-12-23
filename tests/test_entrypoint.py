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


@pytest.mark.parametrize("recipe", ["smoke", "split_wrench", "v1_smoke", "v9_main", "v12_main", "v13_main"])
def test_documented_training_arguments(recipe, tmp_path, monkeypatch):
    pytest.importorskip("isaaclab.app")
    doc = (Path(__file__).parents[1] / "docs/training.md").read_text()
    commands = re.findall(r"python -u scripts/rsl_rl/train.py (.*?)2>&1", doc, re.S)
    if recipe in ("v9_main", "v12_main", "v13_main"):
        command, = [cmd for cmd in commands if '--run_name="$run_name"' in cmd
                    and ("--v12" in cmd) == (recipe != "v9_main")]
        if recipe == "v13_main":
            command = command.replace("--v12", "--v13")
    else:
        command, = [cmd for cmd in commands if f"--run_name={recipe} " in cmd]
    command = command.replace("$run_name", recipe).replace("$output", str(tmp_path / "logs/triview"))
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
    assert args.task == "TriView-G1" and args.split_wrench == (recipe in ("smoke", "split_wrench"))
    assert args.output == tmp_path / "logs/triview"
    ranks = args.nproc_per_node if args.distributed else 1
    cfg = train.training_config(args).for_num_envs(args.num_envs, ranks)
    if recipe in ("v9_main", "v12_main", "v13_main"):
        assert cfg.v9 and args.full_terrain and args.resume is None
        if recipe in ("v12_main", "v13_main"):
            assert cfg.action_value and cfg.replay_device == "device"
            assert cfg.v13 == (recipe == "v13_main")
            assert cfg.critic_huber_delta == (0. if cfg.v13 else 2.)
            assert (ranks, args.num_envs, cfg.wm_batch, cfg.pi_batch) == (2, 1024, 512, 1024)
            assert cfg.motion_reload_interval == 500 and cfg.checkpoint_keep == 0
        else:
            assert not cfg.v12 and cfg.replay_device == "cpu"
            assert (ranks, args.num_envs, cfg.wm_batch, cfg.pi_batch) == (2, 2048, 1024, 2048)
        assert (args.max_motions, cfg.warmup_steps, cfg.wm_updates) == (2048, 9, 10)
        assert (args.max_iterations, cfg.wm_only_iters, cfg.horizon, cfg.wm_window) == (30000, 0, 32, 8)
        assert (cfg.real_residual_coef, cfg.flat_identity_coef, cfg.action_noise) == (.01, .03, .1)
        assert cfg.sonic_audit_due(1000) and not cfg.feedback_enabled(30000)
    elif recipe == "v1_smoke":
        assert cfg.architecture == "v1" and args.v1_audit
        assert (cfg.wm_window, cfg.forecast_steps, cfg.horizon) == (8, 1, 32)
        from dataclasses import replace
        assert cfg.train_correction == "none" and not cfg.feedback_enabled(30000)
        assert cfg.exploration == "trajectory" and cfg.exploration_rho == .95
        assert (cfg.residual_head, cfg.consistency_target) == ("absolute", "action")
        assert cfg.trajectory(5).limit is None and cfg.trajectory(5).step_limit is None
        assert cfg.v8 and cfg.nominal_coef == cfg.chunk_consistency == 0
        assert cfg.real_residual_coef == .01 and cfg.wm_only_iters == 0 and cfg.v9
        old = replace(cfg, warmup_steps=64, forecast_steps=5, nominal_coef=None, chunk_consistency=None)
        assert not old.v8 and (old.nominal_coef, old.chunk_consistency) == (1., .05)
        for conflict in (dict(nominal_coef=1.), dict(chunk_consistency=.05)):
            with pytest.raises(ValueError, match="Single-step"):
                replace(cfg, **conflict)
        free = replace(cfg, residual_step_limit=0.).trajectory(5)
        assert free.step_limit is None and free.step_normalization_scale == .08
        assert free.residual_normalization_scale == .2
        for invalid in (dict(exploration_rho=1.), dict(residual_step_limit=.08), dict(train_correction="physical"),
                        dict(step_normalization_scale=0.), dict(residual_normalization_scale=0.)):
            with pytest.raises(ValueError):
                replace(cfg, **invalid)
        physical = replace(cfg, warmup_steps=64, residual_head="quadratic", consistency_target="residual",
                           train_correction="physical", correction_delay=1)
        assert not physical.feedback_enabled(0) and physical.feedback_enabled(1)
    elif recipe == "smoke":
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
