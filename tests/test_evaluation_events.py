"""Analytic contact, pre-contact, and stability signals from the original evaluator."""

import csv
import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from triview.evaluation import (
    behavior_metrics as bm,
    contact_event_metrics as m,
    results,
    stability_metrics as mod,
)


class Stream:
    def __init__(self, horizon=20.0, dt=0.1):
        self.acc = bm.BehaviorAccumulator(1, "cpu", dt, torch.tensor([horizon]), 0.1)
        self.t = 0.0
        self.step(seed=True)

    def step(
        self,
        *,
        x=0.0,
        z=0.0,
        vz=0.0,
        fx=0.0,
        fz=100.0,
        risk=True,
        tilt=0.0,
        active=True,
        invalid=False,
        seed=False,
        target_x=1.0,
    ):
        if not seed:
            self.t += self.acc.dt
        sole = torch.tensor([[[x, 0.0, z], [0.0, 0.3, 0.0]]])
        if invalid:
            sole[0, 0, 0] = float("nan")
        self.acc.observe(
            time_s=torch.tensor([self.t]),
            active=torch.tensor([active]),
            sole=sole,
            foot_velocity=torch.tensor([[[0.0, 0.0, vz], [0.0, 0.0, 0.0]]]),
            forces=torch.tensor([[[fx, 0.0, fz], [0.0, 0.0, 100.0]]]),
            candidate=torch.tensor([[[target_x, 0.0, 0.1], [1.0, 0.3, 0.0]]]),
            obstacle_rise=torch.tensor([[0.1 if risk else 0.0, 0.0]]),
            support=torch.ones(1, 2),
            tilt_deg=torch.tensor([tilt]),
            nonfoot_contact=torch.tensor([False]),
            root_speed=torch.tensor([0.0]),
            reference_speed=torch.tensor([0.2]),
            seed=seed,
        )

    def row(self, success=True, terms=()):
        self.acc.finish()
        return self.acc.row(
            0, terrain_success=success, term_names=terms, episode_steps=round(self.t / self.acc.dt)
        )


def test_precontact_lift_debounce_repeated_kicks_and_pass():
    s = Stream()
    s.step()
    s.step(z=0.04, vz=0.1, fz=0.0)
    s.step(z=0.04, fx=30.0, fz=0.0)
    s.step(z=0.04, fx=30.0, fz=0.0)
    s.step(z=0.04, fz=0.0)
    s.step(z=0.04, fx=30.0, fz=0.0)
    s.step(x=1.1, z=0.15, fz=0.0, risk=False)
    row = s.row()
    events = json.loads(row["behavior_events_json"])
    assert len(events) == 1 and events[0]["foot"] == "left"
    assert events[0]["passed"] == 1
    assert events[0]["lift_before_contact_s"] == pytest.approx(0.1)
    assert row["behavior_kick_events"] == 2
    assert row["behavior_repeat_kicks"] == 1
    assert row["behavior_collision_free_success"] == 0
    assert row["behavior_blocked_time_s"] == pytest.approx(0.7)


def test_postcontact_lift_has_negative_lead():
    s = Stream()
    s.step(fx=80.0)
    s.step(z=0.04, vz=0.1, fz=0.0)
    row = s.row()
    assert row["behavior_lift_lead_mean_s"] == pytest.approx(-0.1)
    assert row["behavior_precontact_lift_count"] == 0


def test_clean_target_touchdown_counts_contact_not_kick():
    s = Stream()
    s.step(z=0.04, vz=0.1, fz=0.0)
    s.step(x=0.85, z=0.1, fz=100.0)
    s.step(x=1.05, z=0.1, risk=False)
    row = s.row()
    assert row["behavior_paired_lift_contacts"] == 1
    assert row["behavior_lift_lead_mean_s"] == pytest.approx(0.1)
    assert row["behavior_kick_events"] == 0
    assert row["behavior_touchdown_support_ratio"] == 1
    assert row["behavior_collision_free_passed_encounters"] == 1


def test_clean_flyover_missing_pair_is_not_zero():
    s = Stream()
    s.step(z=0.04, vz=0.1, fz=0.0)
    s.step(x=1.1, z=0.15, fz=0.0, risk=False)
    row = s.row()
    assert row["behavior_passed_encounters"] == 1
    assert row["behavior_contacted_encounters"] == 0
    assert math.isnan(row["behavior_lift_lead_mean_s"])


def test_invalid_frame_censors_and_does_not_fabricate_contact():
    s = Stream()
    s.step()
    s.step(invalid=True)
    s.step(fx=80.0)
    row = s.row()
    assert row["behavior_invalid_frames"] == 1
    assert row["behavior_complete"] == 0
    assert math.isnan(row["behavior_collision_free_success"])
    assert row["behavior_kick_events"] == 0
    assert json.loads(row["behavior_events_json"])[0]["end_reason"] == "invalid_or_inactive"


def test_reset_seed_does_not_count_contacts_and_short_no_long_rate():
    s = Stream(horizon=10.0)
    s.step(risk=False)
    row = s.row()
    assert row["behavior_touchdowns"] == 0
    assert row["behavior_encounters"] == 0
    assert row["behavior_long_horizon_eligible"] == 0
    assert row["behavior_collision_free_success"] == 1


def test_target_change_and_episode_end_are_censored():
    s = Stream()
    s.step()
    s.step(target_x=1.45)
    row = s.row()
    assert row["behavior_censored_encounters"] == 2
    assert row["behavior_passed_encounters"] == 0


def test_early_failure_in_long_quota_is_eligible():
    s = Stream(horizon=20.0)
    s.step(risk=False)
    row = s.row(False, ["bad_orientation"])
    assert row["behavior_long_horizon_eligible"] == 1
    assert row["behavior_instability_proxy"] == 1
    assert row["behavior_exposure_s"] == pytest.approx(0.1)


def test_tilt_requires_sustained_duration():
    s = Stream()
    s.step(tilt=50.0, risk=False)
    s.step(tilt=0.0, risk=False)
    assert s.row()["behavior_instability_proxy"] == 0
    s.step(tilt=50.0, risk=False)
    s.step(tilt=50.0, risk=False)
    assert s.row()["behavior_instability_proxy"] == 1


def base_row():
    return dict(
        success=1,
        stall_episode=0,
        max_stall_duration_s=0.0,
        term_anchor_ori=0,
        term_fall_height=0,
        term_undesired_contact=0,
        term_joint_limit=0,
        term_stall=0,
        hard_fail=0,
        timeout=1,
        split="test",
        terrain_name="stairs",
        terrain_level=5,
        motion_category="walk",
        termination_reasons="[]",
    )


def test_csv_roundtrip_pooling_coverage_and_long_failure_denominator():
    a, b = (Stream(), Stream())
    a.step(risk=False)
    b.step(risk=False)
    rows = [
        dict(base_row(), **a.row()),
        dict(base_row(), **b.row(False, ["bad_orientation"])),
        base_row(),
    ]
    rows[0].update(behavior_touchdowns=1, behavior_supported_touchdowns=1)
    rows[1].update(behavior_touchdowns=3, behavior_supported_touchdowns=0)
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    w.writeheader()
    w.writerows(rows)
    merged = results.aggregate(list(csv.DictReader(io.StringIO(f.getvalue()))))
    m = merged["overall"]["behavior"]
    assert m["episode_coverage"] == pytest.approx(2 / 3)
    assert m["touchdown_support_ratio"] == 0.25
    assert m["long_horizon_eligible_episodes"] == 2
    assert m["long_horizon_instability_rate_proxy"] == 0.5
    assert json.dumps(merged["by_terrain"]["stairs"]["behavior"], sort_keys=True) == json.dumps(
        m, sort_keys=True
    )
    assert merged["overall"]["success_rate"] == 1


def test_mixed_protocol_rejected_and_legacy_missing_not_zero():
    s = Stream()
    s.step(risk=False)
    r = dict(base_row(), **s.row())
    different = dict(r, behavior_protocol=json.dumps(dict(bm.PROTOCOL, control_dt_s=0.04)))
    with pytest.raises(ValueError, match="behavior"):
        results.aggregate([r, different])
    assert results.aggregate([base_row()])["overall"]["behavior"] == {
        "n_episodes": 0,
        "episode_coverage": 0.0,
    }


def test_inactive_terminal_state_cannot_create_kick_or_lift():
    s = Stream()
    s.step()
    s.step(active=False, fx=1000.0, z=1.0, vz=10.0)
    row = s.row(False, ["bad_orientation"])
    assert row["behavior_kick_events"] == 0
    assert row["behavior_valid_frames"] == 1
    assert row["behavior_excluded_steps"] == 1
    event = json.loads(row["behavior_events_json"])[0]
    assert event["end_s"] == pytest.approx(0.1)
    assert event["lift_onset_s"] is None


def test_missing_long_rollout_is_not_zero_instability():
    s = Stream(horizon=10.0)
    s.step(risk=False)
    m = results.aggregate([dict(base_row(), **s.row())])["overall"]["behavior"]
    assert m["long_horizon_eligible_episodes"] == 0
    assert math.isnan(m["long_horizon_instability_rate_proxy"])


def trace(n=14):
    return np.zeros((n, 2), bool), np.zeros((n, 2), bool), np.ones(n, bool)


def audit(ref, actual, valid, **kwargs):
    return m.audit_contact_trace(ref, actual, valid, 0.02, debounce_steps=1, **kwargs)


def metadata(row):
    return dict(
        row,
        success=1,
        hard_fail=0,
        timeout=0,
        stall_episode=0,
        term_anchor_ori=0,
        term_fall_height=0,
        term_undesired_contact=0,
        term_joint_limit=0,
        term_stall=0,
        max_stall_duration_s=0,
        split="test",
        terrain_name="stairs",
        terrain_level=2,
        motion_key="walk",
        motion_category="walk",
    )


def row_from_trace(ref, actual, valid):
    a = m.ContactEventAccumulator(0.02)
    a.available = True
    a.frames = [(r[None], c[None], np.array([v])) for r, c, v in zip(ref, actual, valid)]
    return a.row(0)


def test_wrong_foot_is_not_matched_to_reference_and_double_stance_allows_both():
    ref, actual, valid = trace()
    ref[3:10, 0] = True
    actual[4:8, 1] = True
    td, islands = audit(ref, actual, valid)
    assert td[0]["body"] == "right" and td[0]["wrong_body"]
    assert not td[0]["allowed"]
    assert islands[0]["missed"] and islands[0]["timing_error_s"] is None
    ref[3:10, 1] = True
    td, _ = audit(ref, actual, valid)
    assert td[0]["allowed"] and not td[0]["wrong_body"]


def test_touchdown_during_reference_flight_is_separate_from_wrong_body():
    ref, actual, valid = trace()
    actual[3:7, 0] = True
    td, islands = audit(ref, actual, valid)
    assert td[0]["no_body_allowed"] and not td[0]["wrong_body"]
    assert not td[0]["allowed"] and not islands


@pytest.mark.parametrize("onset,delay", [(2, -0.02), (3, 0.0), (5, 0.04)])
def test_same_foot_timing_early_exact_and_late(onset, delay):
    ref, actual, valid = trace()
    ref[3:10, 0] = True
    actual[onset:10, 0] = True
    _, islands = audit(ref, actual, valid)
    e = islands[0]
    assert e["complete"] and not e["missed"]
    assert e["timing_error_s"] == pytest.approx(delay)
    assert e["extra_touchdowns"] == 0


def test_early_liftoff_is_not_a_second_landing_but_replant_is():
    ref, actual, valid = trace()
    ref[3:11, 0] = True
    actual[3:6, 0] = True
    _, islands = audit(ref, actual, valid)
    assert islands[0]["extra_touchdowns"] == 0
    assert islands[0]["interruptions"] == 1
    assert islands[0]["coverage"] == pytest.approx(3 / 8)
    actual[8:11, 0] = True
    _, islands = audit(ref, actual, valid)
    assert islands[0]["extra_touchdowns"] == 1
    assert islands[0]["coverage"] == pytest.approx(6 / 8)
    assert islands[0]["longest_continuous_contact_s"] == pytest.approx(0.06)


def test_initial_stance_and_terminal_reset_are_censored_not_fake_touchdowns():
    ref, actual, valid = trace()
    ref[:, 0] = True
    actual[:, 0] = True
    actual[4:7, 0] = False
    valid[11:] = False  # auto-reset values must not be interpreted
    actual[11:] = True
    td, islands = audit(ref, actual, valid)
    assert len(td) == 1 and td[0]["time_s"] == pytest.approx(0.14)
    assert not islands[0]["complete"]
    assert islands[0]["extra_touchdowns"] == 1
    s = results.aggregate([metadata(row_from_trace(ref, actual, valid))])["overall"]["contact_events"]
    assert s["complete_reference_islands"] == 0
    assert s["extra_touchdowns"] == 1
    assert math.isnan(s["missed_reference_island_fraction"])


def test_debounce_rejects_single_frame_chatter_without_artificial_timing_delay():
    ref, actual, valid = trace()
    ref[2:12, 0] = True
    actual[3, 0] = True  # rejected one-frame impact
    actual[5:11, 0] = True
    actual[8, 0] = False  # rejected one-frame dropout
    td, islands = m.audit_contact_trace(ref, actual, valid, 0.02)
    assert len(td) == 1 and td[0]["time_s"] == pytest.approx(0.10)
    assert islands[0]["timing_error_s"] == pytest.approx(0.06)
    assert islands[0]["extra_touchdowns"] == 0


def test_no_reuse_of_a_previous_islands_landing_as_early_match():
    ref, actual, valid = trace()
    ref[2:5, 0] = True
    ref[7:11, 0] = True
    actual[3:11, 0] = True
    _, islands = audit(ref, actual, valid)
    assert islands[0]["timing_error_s"] == pytest.approx(0.02)
    assert islands[1]["contact_at_start"]
    assert islands[1]["timing_error_s"] is None


def test_invalid_gap_does_not_fabricate_a_rising_edge_or_complete_island():
    ref, actual, valid = trace()
    ref[2:12, 0] = True
    actual[3:12, 0] = True
    valid[6:8] = False
    td, islands = audit(ref, actual, valid)
    assert len(td) == 1
    assert len(islands) == 2 and not any(e["complete"] for e in islands)


def test_batch_debounce_matches_independent_episodes():
    rng = np.random.default_rng(3)
    actual = rng.random((37, 5, 2)) > 0.4
    valid = rng.random((37, 5)) > 0.1
    contact, rises = m._debounce_contacts(actual, valid, 2)
    for i in range(5):
        c, r = m._debounce_contacts(actual[:, i], valid[:, i], 2)
        np.testing.assert_array_equal(c, contact[:, i])
        np.testing.assert_array_equal(r, rises[:, i])


def test_sensor_body_order_threshold_and_missing_sidecar_adapter():
    class Sensor:
        body_names = ["right_ankle_roll_link", "torso_link", "left_ankle_roll_link"]
        data = SimpleNamespace(net_forces_w=torch.zeros(1, 3, 3))

        def find_bodies(self, names, preserve_order):
            assert preserve_order
            return [self.body_names.index(n) for n in names], names

    sensor = Sensor()
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"contact_forces": sensor}))
    cmd = SimpleNamespace(
        reference_contact_events=SimpleNamespace(contact_mask=True),
        reference_contact_mask=lambda: torch.tensor([[1.0, 0.0]]),
    )
    acc = m.ContactEventAccumulator(0.02)
    acc.observe_environment(env, cmd, torch.tensor([True]))
    sensor.data.net_forces_w[0, 2, 2] = 15.0  # strict >15N
    acc.observe_environment(env, cmd, torch.tensor([True]))
    sensor.data.net_forces_w[0, 0, 2] = 20.0  # right, not left
    acc.observe_environment(env, cmd, torch.tensor([True]))
    acc.observe_environment(env, cmd, torch.tensor([True]))
    events = json.loads(acc.row(0)["contact_touchdowns_json"])
    assert len(events) == 1 and events[0]["wrong_body"] and events[0]["body"] == "right"
    missing = m.ContactEventAccumulator(0.02)
    missing.observe_environment(env, SimpleNamespace(), torch.tensor([True]))
    assert missing.row(0)["contact_event_protocol"] == ""


def test_csv_roundtrip_pooling_partial_coverage_and_protocol_guard():
    ref, actual, valid = trace()
    ref[3:10, 0] = True
    actual[3:7, 0] = True
    r = metadata(row_from_trace(ref, actual, valid))
    rows = [r, metadata(m.ContactEventAccumulator(0.02).row(0))]
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(r))
    writer.writeheader()
    writer.writerows(rows)
    parsed = list(csv.DictReader(io.StringIO(f.getvalue())))
    s = results.aggregate(parsed)
    c = s["overall"]["contact_events"]
    assert c["episode_coverage"] == 0.5
    assert c["complete_reference_islands"] == 1
    assert c["timing_signed_mean_ms"] == pytest.approx(0.0)
    assert c["duration_weighted_coverage"] == pytest.approx(4 / 7)
    assert c == s["by_terrain"]["stairs"]["contact_events"]
    bad = dict(r)
    p = json.loads(bad["contact_event_protocol"])
    p["force_threshold_N"] = 10.0
    bad["contact_event_protocol"] = json.dumps(p)
    with pytest.raises(ValueError, match="contact"):
        results.aggregate([r, bad])


def test_invalid_shapes_and_empty_trace():
    with pytest.raises(ValueError):
        m.ContactEventAccumulator(0)
    with pytest.raises(ValueError):
        audit(np.zeros((3, 3)), np.zeros((3, 3)), np.ones(3))
    td, islands = audit(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
    assert td == islands == []


def observe(acc, omega=(0.0, 0.0, 0.0), roll=0.0, yaw=0.0, active=True):
    robot = torch.tensor(
        [
            [
                math.cos(yaw / 2) * math.cos(roll / 2),
                math.cos(yaw / 2) * math.sin(roll / 2),
                math.sin(yaw / 2) * math.sin(roll / 2),
                math.sin(yaw / 2) * math.cos(roll / 2),
            ]
        ],
        dtype=torch.float64,
    )
    ref = torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]], dtype=torch.float64)
    acc.observe(robot, ref, torch.tensor([omega]), torch.zeros(1, 3), torch.tensor([active]))


def test_static_bias_is_not_wobble_and_quaternion_sign_invariant():
    a = mod.AnchorStabilityAccumulator(1, "cpu", 0.02)
    for _ in range(100):
        observe(a, roll=0.2)
    r = a.row(0)
    assert r["stability_roll_centered_rms_deg"] < 1e-5
    assert r["stability_roll_sq_sum_rad2"] == pytest.approx(4.0)
    q = torch.tensor([[-math.cos(0.1), -math.sin(0.1), 0.0, 0.0]])
    a.observe(
        q, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([True])
    )
    assert a.row(0)["stability_roll_sum_rad"] == pytest.approx(20.2)


@pytest.mark.parametrize("freq,band,other", [(1.0, "0p5_3", "5_20"), (10.0, "5_20", "0p5_3")])
def test_parseval_sinusoid(freq, band, other):
    a = mod.AnchorStabilityAccumulator(1, "cpu", 0.02)
    for t in range(200):
        observe(a, omega=(2 * math.sin(2 * math.pi * freq * t * 0.02), 0.0, 0.0))
    r = a.row(0)
    assert r[f"stability_omega_x_band_{band}_mean_square_rad2_s2"] == pytest.approx(2.0, abs=1e-6)
    assert r[f"stability_omega_x_band_{other}_mean_square_rad2_s2"] < 1e-10
    assert r["stability_omega_x_rms_rad_s"] == pytest.approx(math.sqrt(2))
    assert r["stability_spectral_windows"] == 2


def test_yaw_axes_and_masked_nan_break_windows():
    a = mod.AnchorStabilityAccumulator(1, "cpu", 0.02)
    for _ in range(75):
        observe(a, omega=(0.0, 2.0, 0.0), yaw=math.pi / 2)
    observe(a, omega=(float("nan"), 0.0, 0.0))
    for _ in range(75):
        observe(a, omega=(0.0, 2.0, 0.0), yaw=math.pi / 2)
    observe(a, active=False)
    r = a.row(0)
    assert r["stability_samples"] == 150
    assert r["stability_invalid_frames"] == 1
    assert r["stability_spectral_windows"] == 0
    assert math.isnan(r["stability_omega_x_band_5_20_mean_square_rad2_s2"])
    assert r["stability_omega_x_mae_rad_s"] == pytest.approx(2.0)
    assert r["stability_omega_y_mae_rad_s"] < 1e-6


def test_roll_pitch_wrapping_and_observe_command_adapter():
    from types import SimpleNamespace

    a = mod.AnchorStabilityAccumulator(1, "cpu", 0.02)

    def qroll(angle):
        return torch.tensor([[math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]])

    cmd = SimpleNamespace(
        robot_anchor_quat_w=qroll(-math.pi + 0.1),
        anchor_quat_w=qroll(math.pi - 0.1),
        robot_anchor_ang_vel_w=torch.zeros(1, 3),
        anchor_ang_vel_w=torch.zeros(1, 3),
    )
    a.observe_command(cmd, torch.tensor([True]))
    assert a.row(0)["stability_roll_sum_rad"] == pytest.approx(0.2)
