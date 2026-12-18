"""Statistical and reset contracts of the frozen objective ablations."""

from types import SimpleNamespace

import pytest
import torch

from scripts.perceptive_sonic.summarize_triview_ablation import average, common_cohort, paired


def test_average_retains_environment_pairing_and_bootstrap_sign():
    a, b = torch.arange(10).float(), torch.arange(10).float().flip(0)
    trials = [{"p": {"x": v}, "q": {"x": v + 2}} for v in (a, b)]
    group = average(trials)
    torch.testing.assert_close(group["p"]["x"], torch.full_like(a, 4.5))
    result = paired(group["q"], group["p"])["x"]
    assert result["mean"] == 2.0 and result["ci95"] == [2.0, 2.0]


def test_unequal_initial_sensors_or_seed_cannot_be_paired():
    start = {
        k: torch.zeros(2, 1)
        for k in ("state", "physics", "reference_id", "reference_origin", "context", "memory", "sensor", "action")
    }
    a = dict(
        start=start,
        reset_seed=303,
        seed=42,
        feedback=True,
        scene_from='x',
        scene_fingerprint='y',
        action_noise=0.1,
    )
    b = dict(a, start=dict(start, action=torch.ones(2, 1)))
    common_cohort(dict(guard=a, real=b), 'repeat', False)
    with pytest.raises(ValueError, match="Wrong cohort"):
        common_cohort(dict(guard=a, real=dict(b, reset_seed=404)), 'repeat', False)
    b["start"]["sensor"] = torch.ones(2, 1)
    with pytest.raises(ValueError, match="sensor"):
        common_cohort(dict(guard=a, real=b), 'repeat', False)


def test_ablation_sequence_separates_noise_and_clean_resets(tmp_path, monkeypatch):
    from scripts.perceptive_sonic import audit_triview_fd as fd, audit_triview_sources as sources

    events = []
    replay = SimpleNamespace(config=SimpleNamespace(steps=512), size=0, ptr=0)
    runner = SimpleNamespace(replay=replay, run_dir=tmp_path)
    args = SimpleNamespace(
        collect_contact_labels='ck', sonic_base='base', seed=42, contact_scene_from='scene', fd_probe="ablation"
    )

    def noisy(runner, ck, base, seed, scene, reset, *, compact_steps):
        assert runner.replay.size == runner.replay.ptr == 0
        runner.replay.size = runner.replay.ptr = compact_steps
        events.append((reset, compact_steps))
        return dict(seed=seed)

    def clean(runner, arg, path):
        assert arg.fd_probe == 'base'
        events.append((arg.fd_reset_seed, path.name))

    monkeypatch.setattr(sources, "collect", noisy)
    monkeypatch.setattr(fd, "single", clean)
    fd.collect_fd(runner, args)
    assert args.fd_probe == 'ablation'
    assert events == [(None, 400), (303, 400), (101, "fd.pt"), (202, "fd_202.pt")]


def test_handoff_exact_additive_blocks_and_unchanged_physics():
    from scripts.perceptive_sonic.audit_triview_handoff import BLOCKS, shapley

    class Add(torch.nn.Module):
        def norm(self, x):
            return x

        def forward(self, x):
            return x.sum(-1)

    pred = torch.zeros(3, sum(BLOCKS.values()))
    real = torch.ones_like(pred)
    real[:, 407:440] = 0
    result = shapley(Add(), pred, real)
    assert result["gap"] == 1140
    assert result["value"] == pytest.approx({k: w for k, w in BLOCKS.items() if k != "physics"})
    real[:, 407] = 1
    with pytest.raises(AssertionError):
        shapley(Add(), pred, real)


def test_upcoming_first_hit_only_on_same_foot_and_episode():
    from scripts.perceptive_sonic.audit_triview_preimpact_coverage import upcoming

    d = {k: torch.ones(3, 4, dtype=torch.bool) for k in ("valid", "continuation")}
    d["continuation"][1, 1] = False
    d["valid"][0, 2] = False
    hits = torch.zeros(3, 4, 2, dtype=torch.bool)
    hits[0, 3, 0] = True
    hits[1, :, 0] = True
    hits[2] = True
    eligible, first, second = upcoming(d, hits)
    assert eligible.sum() == 3
    assert first.nonzero().tolist() == [[0, 0, 0]]
    assert second.nonzero().tolist() == [[0, 0, 1], [0, 3, 1]]
