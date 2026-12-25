"""Frozen schedule, horizon, scoring, and terminal-state contracts."""

import csv
import json
import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.evaluate import report
from triview.evaluation import results, sonic_metrics as sonic
from triview.evaluation.metrics_core import EpisodeMetricAccumulator, finalize_episode_row
from triview.evaluation.schedule import STRIPS, load_schedule, quotas, terrain_indices


def test_exact_episode_population_and_orders():
    full, window = load_schedule(), load_schedule(window=True)
    assert len(full) == len(window) == len({r["episode_id"] for r in full}) == 20758
    assert full[0]["episode_id"] == "seen_geometry_05601"
    assert window[0]["episode_id"] == "seen_geometry_00001"
    assert {r["episode_id"]: r for r in full} == {r["episode_id"]: r for r in window}
    assert len({r["motion_key"] for r in full}) == 2048
    assert {(r["seed"], r["motion_start_step"], r["episode_steps"]) for r in full} == {(42, 0, 300)}
    counts = Counter(r["terrain_name"] for r in full)
    assert len(counts) == 11 and "discrete_obstacles" in counts
    assert all(count == (1163 if name in STRIPS else 2048) for name, count in counts.items())


def test_batch_order_does_not_change_the_assigned_tile():
    specs = [dict(terrain_name="stairs", terrain_variant=i) for i in (5, 0, 2)]
    columns = ["flat", "stairs", "stairs", "stairs"]
    assert terrain_indices(specs, columns) == [3, 1, 3]
    assert terrain_indices(specs[1:], columns) == [1, 3]
    with pytest.raises(KeyError):
        terrain_indices(specs, ["flat"])


def test_quota_is_safe_for_short_clips_and_preserves_long_ones():
    specs = [dict(motion_start_step=3, episode_steps=300)] * 2
    assert quotas(specs, [10, 6147], False) == [6, 6143]
    assert quotas(specs, [10, 6147], True) == [6, 300]
    with pytest.raises(ValueError):
        quotas(specs[:1], [4], False)


def test_custom_cap_replaces_legacy_window_and_keeps_short_clips():
    specs = load_schedule(max_steps=500)
    assert {row["episode_steps"] for row in specs} == {500}
    assert quotas(specs[:4], [99, 402, 501, 6144], True) == [98, 401, 500, 500]
    assert [r["episode_id"] for r in specs] == [r["episode_id"] for r in load_schedule()]
    with pytest.raises(ValueError):
        load_schedule(window=True, max_steps=500)


def test_strict_success_criterion_and_stationary_exception():
    acc = EpisodeMetricAccumulator(5, "cpu", 0.02)
    acc.path_len_ref[:] = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.24])
    acc.s_proj[:] = torch.tensor([1.0, 0.75, 1.0, 1.0, 0.0])
    acc.timeout[0] = True
    acc.hard_fail[2] = True
    acc.stall_max_run[3] = 1.0
    rows = [finalize_episode_row(acc, i, meta={}) for i in range(5)]
    assert [r["success"] for r in rows] == [1, 0, 0, 0, 1]


def test_partial_measurement_cannot_publish_formal_summary(tmp_path):
    row = dict(episode_row(3, 0.01), episode_id="e")
    with pytest.raises(ValueError):
        report(tmp_path, [row], [row], {}, False)
    with pytest.raises(ValueError):
        report(tmp_path, [row], [], {}, True)
    assert not (tmp_path / "merged").exists()
    report(tmp_path, [row], [row], {}, True)
    summary = json.loads((tmp_path / "smoke/summary.json").read_text())
    assert summary["complete"] is False
    assert summary["overall"]["n"] == 1
    with (tmp_path / "smoke/episodes.csv").open() as stream:
        assert next(csv.DictReader(stream))["episode_id"] == "e"


def stream(actual, reference, dt=0.02):
    acc = sonic.SonicTrackingAccumulator(actual.shape[1], "cpu", dt)
    for a, r in zip(actual, reference):
        acc.observe(a, r, torch.ones(actual.shape[1], dtype=torch.bool))
    return acc


def test_matches_sonic_smplsim_numpy_formulas():
    torch.manual_seed(4)
    ref = torch.randn(12, 2, 14, 3)
    pred = ref + torch.randn_like(ref) * 0.1
    acc = stream(pred, ref)
    for i in range(2):
        p, r = pred[:, i].numpy(), ref[:, i].numpy()
        row = acc.row(i)
        for suffix, ids in sonic.GROUPS.items():
            local = (p - p[:, :1]) - (r - r[:, :1])
            expected = {
                f"sonic_mpjpe_l{suffix}_mm": np.linalg.norm(local[:, ids], axis=-1).mean() * 1000,
                f"sonic_vel_dist{suffix}_mm_per_frame": np.linalg.norm(
                    (np.diff(p, axis=0) - np.diff(r, axis=0))[:, ids], axis=-1
                ).mean()
                * 1000
                * 11
                / 12,
                f"sonic_accel_dist{suffix}_mm_per_frame2": np.linalg.norm(
                    (np.diff(p, n=2, axis=0) - np.diff(r, n=2, axis=0))[:, ids], axis=-1
                ).mean()
                * 1000
                * 10
                / 12,
            }
            for name, value in expected.items():
                assert row[name] == pytest.approx(float(value), rel=2e-6)
        assert acc.counts[i].tolist() == [12, 11, 10]


def test_root_translation_removed_but_rotation_not_removed():
    ref = torch.zeros(3, 1, 14, 3)
    ref[..., 1:, 0] = 1.0
    pred = ref + torch.tensor([3.0, 4.0, 0.1])
    row = stream(pred, ref).row(0)
    assert row["sonic_mpjpe_l_mm"] == pytest.approx(0, abs=1e-4)
    assert "sonic_success" not in row
    pred[..., 1:, 0] -= 1
    pred[..., 1:, 1] += 1
    row = stream(pred, ref).row(0)
    assert row["sonic_mpjpe_l_mm"] == pytest.approx(1000 * math.sqrt(2) * 13 / 14)


def test_dynamics_units_and_local_supplement():
    ref = torch.zeros(4, 1, 14, 3)
    pred = ref.clone()
    pred[..., 0] = torch.tensor([0.0, 0.01, 0.04, 0.09])[:, None, None]
    row = stream(pred, ref).row(0)
    assert row["sonic_vel_dist_mm_per_frame"] == pytest.approx(22.5)
    assert row["sonic_accel_dist_mm_per_frame2"] == pytest.approx(10.0)
    assert row["sonic_vel_dist_mm_per_frame_valid_difference_mean"] == pytest.approx(30.0)
    assert row["sonic_accel_dist_mm_per_frame2_valid_difference_mean"] == pytest.approx(20.0)
    assert row["sonic_local_vel_dist_mm_per_frame"] == pytest.approx(0.0)
    assert row["sonic_local_accel_dist_mm_per_frame2"] == pytest.approx(0.0)
    assert row["sonic_mpjpe_l_mm"] == pytest.approx(0.0)
    # Changing dt must not silently convert the paper's per-frame units to SI.
    assert stream(pred, ref, 0.01).row(0)["sonic_vel_dist_mm_per_frame"] == pytest.approx(22.5)


def test_invalid_reset_and_padding_frames_never_form_temporal_pairs():
    acc = sonic.SonicTrackingAccumulator(2, "cpu", 0.02)
    zero = torch.zeros(2, 14, 3)
    acc.observe(zero, zero, torch.tensor([True, False]))
    bad = zero.clone()
    bad[0, 1, 0] = float("nan")
    bad[1] = 1000
    acc.observe(bad, zero, torch.tensor([True, False]))
    acc.observe(zero, zero, torch.tensor([True, False]))
    assert acc.counts.tolist() == [[2, 0, 0], [0, 0, 0]]
    assert acc.row(0)["sonic_invalid_frames"] == 1
    assert math.isnan(acc.row(1)["sonic_mpjpe_l_mm"])
    acc.observe(zero, zero, torch.tensor([True, False]))
    assert acc.counts[0].tolist() == [3, 1, 0]
    # A masked auto-reset state must also break history, even when finite.
    acc.observe(zero + 1e6, zero, torch.tensor([False, False]))
    acc.observe(zero, zero, torch.tensor([True, False]))
    assert acc.counts[0].tolist() == [4, 1, 0]
    assert all(torch.isfinite(v).all() for v in acc.sums.values())


def test_no_sr_proxy_for_valid_terrain_ascent():
    ref = torch.zeros(3, 1, 14, 3)
    row = stream(ref + torch.tensor([0.0, 0.0, 0.5]), ref).row(0)
    assert row["sonic_mpjpe_l_mm"] == pytest.approx(0.0)
    assert not any(
        key in row
        for key in (
            "sonic_success",
            "sonic_threshold_violation",
            "sonic_horizon_complete",
            "sonic_max_root_height_error_m",
            "sonic_max_root_orientation_error_rad",
        )
    )


def test_body_name_mapping_not_positional_and_missing_bodies_fail():
    names = list(reversed(sonic.BODY_NAMES))
    ref = torch.zeros(1, 14, 3)
    pred = ref.clone()
    pred[:, names.index("left_ankle_roll_link"), 0] = 0.14
    cmd = SimpleNamespace(cfg=SimpleNamespace(body_names=names), body_pos_w=ref, robot_body_pos_w=pred)
    acc = sonic.SonicTrackingAccumulator(1, "cpu", 0.02)
    acc.observe_command(cmd, torch.tensor([True]))
    row = acc.row(0)
    assert row["sonic_mpjpe_l_mm"] == pytest.approx(10.0)
    assert row["sonic_mpjpe_l_upper_mm"] == 0
    cmd.cfg.body_names = names[:-1]
    with pytest.raises(ValueError, match="14 tracked bodies"):
        sonic.SonicTrackingAccumulator(1, "cpu", 0.02).observe_command(cmd, torch.tensor([True]))


def episode_row(n, offset):
    acc = EpisodeMetricAccumulator(1, "cpu", 0.02)
    ref = torch.zeros(n, 1, 14, 3)
    pred = ref.clone()
    pred[..., 1:, 0] = offset
    acc.sonic = stream(pred, ref)
    acc.steps[:] = n - 1
    acc.track_n[:] = n - 1
    return finalize_episode_row(
        acc, 0, meta=dict(split="test", terrain_name="stairs", terrain_level=5, motion_key="walk")
    )


def test_finalizer_and_weighted_merge_roundtrip_legacy_coverage():
    a, b = episode_row(3, 0.01), episode_row(9, 0.03)
    # Equivalent to csv.DictReader output, mixed with one historical row.
    legacy = {k: v for k, v in a.items() if not k.startswith("sonic_")}
    rows = [{k: str(v) for k, v in r.items()} for r in (a, b, legacy)]
    summary = results.aggregate(rows)
    s = summary["overall"]["sonic_tracking"]
    assert s["episode_coverage"] == pytest.approx(2 / 3)
    assert s["position_samples"] == 12
    assert s["mpjpe_l_mm"] == pytest.approx((a["sonic_mpjpe_l_mm"] * 3 + b["sonic_mpjpe_l_mm"] * 9) / 12)
    assert s["episode_mean_mpjpe_l_mm"] == pytest.approx((a["sonic_mpjpe_l_mm"] + b["sonic_mpjpe_l_mm"]) / 2)
    assert summary["by_terrain"]["stairs"]["sonic_tracking"] == s
    assert summary["overall"]["success_rate"] == 1
    assert "success_rate" not in s
    assert "threshold_violation_rate" not in s
    b["sonic_frame_dt_s"] = 0.01
    with pytest.raises(ValueError, match="frame dt"):
        results.aggregate([a, b])


def test_resume_validates_checkpoint_mode_quota_and_early_termination(tmp_path):
    from scripts.evaluate import read_batch, write_rows

    path = tmp_path / "batch_0000.csv"
    specs = [dict(episode_id="a"), dict(episode_id="b")]
    metadata = dict(checkpoint_sha256="first", evaluation_horizon_mode="scheduled_window", value_ref=None)
    rows = [dict(spec, **metadata, executed_step_quota=300, steps=300, hard_fail=0) for spec in specs]
    rows[1].update(steps=5, hard_fail=1)
    write_rows(path, rows)
    assert len(read_batch(path, specs, [300, 300], metadata)) == 2
    for change in (dict(checkpoint_sha256="second"), dict(evaluation_horizon_mode="full_motion_clip"), dict(value_ref=0.01)):
        with pytest.raises(ValueError):
            read_batch(path, specs, [300, 300], metadata | change)
    with pytest.raises(ValueError):
        read_batch(path, specs[::-1], [300, 300], metadata)
    with pytest.raises(ValueError):
        read_batch(path, specs, [300, 301], metadata)
    rows[1].update(hard_fail=0)
    write_rows(path, rows)
    with pytest.raises(ValueError, match="Incomplete"):
        read_batch(path, specs, [300, 300], metadata)
    write_rows(path, rows[:1])
    with pytest.raises(ValueError):
        read_batch(path, specs, [300, 300], metadata)
