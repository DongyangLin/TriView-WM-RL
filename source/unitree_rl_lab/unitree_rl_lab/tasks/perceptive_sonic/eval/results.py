"""Pure result aggregation for Perceptive SONIC evaluation.

This module intentionally has no Isaac Lab dependency so that independent
evaluation processes can be merged after the simulator has shut down.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any


def aggregate(rows: list[dict]) -> dict[str, Any]:
    """Recompute all summary tables from per-episode rows."""

    depth_conditions = {r.get("depth_input_condition", "normal") for r in rows}
    if len(depth_conditions) > 1:
        raise ValueError("Cannot pool different depth input conditions")

    sonic_rows = [r for r in rows if r.get("sonic_tracking_protocol")]
    protocols = {r["sonic_tracking_protocol"] for r in sonic_rows}
    frame_dts = {float(r["sonic_frame_dt_s"]) for r in sonic_rows}
    if len(protocols) > 1 or len(frame_dts) > 1:
        raise ValueError("Cannot pool SONIC metrics with different protocols/control frame dt")
    behavior_protocols = {json.dumps(json.loads(r["behavior_protocol"]), sort_keys=True)
                          for r in rows if r.get("behavior_protocol")}
    if len(behavior_protocols) > 1:
        raise ValueError("Cannot pool behavior metrics with different protocols/thresholds/frame dt")
    stability_protocols = {json.dumps(json.loads(r["stability_protocol"]), sort_keys=True)
                           for r in rows if r.get("stability_protocol")}
    if len(stability_protocols) > 1:
        raise ValueError("Cannot pool stability metrics with different protocols/control frame dt")
    landing_protocols = {json.dumps(json.loads(r["landing_protocol"]), sort_keys=True)
                         for r in rows if r.get("landing_protocol")}
    if len(landing_protocols) > 1:
        raise ValueError("Cannot pool landing metrics with different protocols/control frame dt")
    contact_protocols = {json.dumps(json.loads(r["contact_event_protocol"]), sort_keys=True)
                         for r in rows if r.get("contact_event_protocol")}
    if len(contact_protocols) > 1:
        raise ValueError("Cannot pool sidecar contact metrics with different protocols")

    def _contact_events(sub):
        measured = [r for r in sub if r.get("contact_event_protocol")]
        if not measured:
            return {"n_episodes": 0, "episode_coverage": 0.0}
        touchdowns = [e for r in measured for e in json.loads(r["contact_touchdowns_json"])]
        all_islands = [e for r in measured for e in json.loads(r["contact_reference_islands_json"])]
        islands = [e for e in all_islands if e["complete"]]
        timing = [float(e["timing_error_s"])*1000 for e in islands if e["timing_error_s"] is not None]
        def div(a, b):
            return a/b if b else float("nan")
        ordered = sorted(abs(t) for t in timing)
        def percentile(p):
            if not ordered:
                return float("nan")
            x = (len(ordered)-1)*p
            lo, hi = math.floor(x), math.ceil(x)
            return ordered[lo] + (ordered[hi]-ordered[lo])*(x-lo)
        return {"n_episodes": len(measured), "episode_coverage": len(measured)/len(sub),
            "valid_frames": sum(int(float(r.get("contact_valid_frames", 0))) for r in measured),
            "touchdowns": len(touchdowns),
            "allowed_body_touchdowns": sum(e["allowed"] for e in touchdowns),
            "allowed_body_touchdown_fraction": div(sum(e["allowed"] for e in touchdowns), len(touchdowns)),
            "wrong_body_touchdowns": sum(e["wrong_body"] for e in touchdowns),
            "no_body_allowed_touchdowns": sum(e["no_body_allowed"] for e in touchdowns),
            "complete_reference_islands": len(islands),
            "observed_reference_islands": len(all_islands),
            "censored_reference_islands": len(all_islands)-len(islands),
            "missed_reference_islands": sum(e["missed"] for e in islands),
            "missed_reference_island_fraction": div(sum(e["missed"] for e in islands), len(islands)),
            "timed_reference_islands": len(timing),
            "timing_signed_mean_ms": div(sum(timing), len(timing)),
            "timing_mae_ms": div(sum(abs(t) for t in timing), len(timing)),
            "timing_abs_p50_ms": percentile(.5), "timing_abs_p95_ms": percentile(.95),
            "early_touchdowns": sum(t < 0 for t in timing),
            "late_touchdowns": sum(t > 0 for t in timing),
            "extra_touchdowns": sum(e["extra_touchdowns"] for e in all_islands),
            "extra_touchdowns_per_observed_island": div(sum(e["extra_touchdowns"] for e in all_islands), len(all_islands)),
            "fragmented_observed_island_fraction": div(sum(e["extra_touchdowns"] > 0 for e in all_islands), len(all_islands)),
            "complete_island_extra_touchdowns": sum(e["extra_touchdowns"] for e in islands),
            "contact_interruptions": sum(e["interruptions"] for e in all_islands),
            "observed_duration_weighted_coverage": div(sum(e["actual_contact_duration_s"] for e in all_islands), sum(e["reference_duration_s"] for e in all_islands)),
            "reference_contact_duration_s": sum(e["reference_duration_s"] for e in islands),
            "actual_contact_duration_in_reference_s": sum(e["actual_contact_duration_s"] for e in islands),
            "duration_weighted_coverage": div(sum(e["actual_contact_duration_s"] for e in islands), sum(e["reference_duration_s"] for e in islands)),
            "mean_island_coverage": div(sum(e["coverage"] for e in islands), len(islands)),
            "coverage_below_70pct_fraction": div(sum(e["coverage"] < .7 for e in islands), len(islands)),
            "mean_longest_continuous_contact_s": div(sum(e["longest_continuous_contact_s"] for e in islands), len(islands))}

    def _landing(sub):
        measured = [r for r in sub if r.get("landing_protocol")]
        if not measured:
            return {"n_episodes": 0, "episode_coverage": 0.0}
        def total(k):
            return sum(float(r["landing_"+k]) for r in measured)
        def div(a, b):
            return a/b if b else float("nan")
        def stats(values):
            values = sorted(values)
            def quantile(p):
                if not values:
                    return float("nan")
                ix = (len(values)-1)*p
                lo, hi = math.floor(ix), math.ceil(ix)
                return values[lo]+(values[hi]-values[lo])*(ix-lo)
            return {"count": len(values), "mean_N": div(sum(values), len(values)),
                    "p50_N": quantile(.5), "p95_N": quantile(.95),
                    "p99_N": quantile(.99), "max_N": max(values, default=float("nan"))}
        events = [e for r in measured for e in json.loads(r["landing_first_contact_forces_json"])]
        n = total("valid_frames")
        forces = [math.sqrt(sum(float(v)**2 for v in e[2:5])) for e in events]
        dt = json.loads(measured[0]["landing_protocol"])["dt_s"]
        return {"n_episodes": len(measured), "episode_coverage": len(measured)/len(sub),
                "valid_frames": int(n), "invalid_frames": int(total("invalid_frames")),
                "exposure_s": n*dt,
                "raw_cost_sum": total("raw_cost_sum"),
                "raw_cost_mean_per_control_step": div(total("raw_cost_sum"), n),
                "raw_cost_rms": math.sqrt(div(total("raw_cost_sq_sum"), n)),
                "raw_cost_peak": max(float(r["landing_raw_cost_peak"]) for r in measured),
                "raw_cost_dt_integral": total("raw_cost_dt_integral"),
                "first_contact_force": stats(forces),
                "first_contact_abs_fz": stats([abs(float(e[4])) for e in events]),
                "left_first_contact_force": stats([f for e,f in zip(events,forces) if int(e[0])==0]),
                "right_first_contact_force": stats([f for e,f in zip(events,forces) if int(e[0])==1])}

    def _stability(sub: list[dict]) -> dict:
        measured = [r for r in sub if r.get("stability_protocol")]
        if not measured:
            return {"n_episodes": 0, "episode_coverage": 0.0}

        def total(key):
            return sum(float(r[key]) for r in measured)

        def div(a, b):
            return a / b if b > 0 else float("nan")

        n = total("stability_samples")
        windows = total("stability_spectral_windows")
        spectral_samples = total("stability_spectral_samples")
        ret = {"n_episodes": len(measured), "episode_coverage": len(measured)/len(sub),
               "valid_episodes": sum(float(r["stability_samples"]) > 0 for r in measured),
               "valid_frames": int(n), "invalid_frames": int(total("stability_invalid_frames")),
               "spectral_windows": int(windows), "spectral_samples": int(spectral_samples),
               "spectral_frame_coverage": div(spectral_samples, n),
               "spectral_eligible_episodes": sum(float(r["stability_spectral_windows"]) > 0 for r in measured)}
        for axis in ("roll", "pitch"):
            ret[f"{axis}_error_mean_deg"] = div(total(f"stability_{axis}_sum_rad"), n)*180/math.pi
            ret[f"{axis}_error_rms_deg"] = math.sqrt(div(total(f"stability_{axis}_sq_sum_rad2"), n))*180/math.pi
            ret[f"{axis}_error_centered_rms_deg"] = math.sqrt(div(total(f"stability_{axis}_centered_ss_rad2"), n))*180/math.pi
        for axis in ("x", "y", "z"):
            ret[f"omega_{axis}_error_mae_rad_s"] = div(total(f"stability_omega_{axis}_abs_sum"), n)
            ret[f"omega_{axis}_error_rms_rad_s"] = math.sqrt(div(total(f"stability_omega_{axis}_sq_sum"), n))
            for band in ("0p5_3", "5_20"):
                power = div(total(f"stability_omega_{axis}_band_{band}_power_sum"), windows)
                ret[f"omega_{axis}_band_{band}_mean_square_rad2_s2"] = power
                ret[f"omega_{axis}_band_{band}_rms_rad_s"] = math.sqrt(power)
        for band in ("0p5_3", "5_20"):
            ret[f"omega_xy_band_{band}_rms_rad_s"] = math.sqrt(sum(
                ret[f"omega_{axis}_band_{band}_mean_square_rad2_s2"] for axis in ("x", "y")))
        return ret

    def _behavior(sub: list[dict]) -> dict:
        measured = [r for r in sub if r.get("behavior_protocol")]
        if not measured:
            return {"n_episodes": 0, "episode_coverage": 0.0}

        def values(key, selected=None):
            return [float(r["behavior_" + key]) for r in (measured if selected is None else selected)
                    if r.get("behavior_" + key) not in (None, "")
                    and math.isfinite(float(r["behavior_" + key]))]

        def total(key):
            return sum(values(key))

        def ratio(a, b):
            return a / b if b > 0 else float("nan")

        def mean(key, selected=None):
            v = values(key, selected)
            return ratio(sum(v), len(v))

        valid = [r for r in measured if int(r["behavior_valid"])]
        long = [r for r in measured if int(r["behavior_long_horizon_eligible"])]
        ret = {
            "n_episodes": len(measured), "episode_coverage": len(measured) / len(sub),
            "valid_episodes": len(valid), "complete_episodes": int(total("complete")),
            "valid_frames": int(total("valid_frames")), "invalid_frames": int(total("invalid_frames")),
            "excluded_steps": int(total("excluded_steps")), "exposure_s": total("exposure_s"),
            "collision_free_success_rate_proxy": mean("collision_free_success"),
            "collision_free_success_n_episodes": len(values("collision_free_success")),
            "kick_events": int(total("kick_events")),
            "kick_events_per_valid_episode": mean("kick_events", valid),
            "repeat_kicks": int(total("repeat_kicks")),
            "encounters": int(total("encounters")),
            "passed_encounters": int(total("passed_encounters")),
            "censored_encounters": int(total("censored_encounters")),
            "collision_free_passed_encounters": int(total("collision_free_passed_encounters")),
            "collision_free_fraction_among_passed": ratio(total("collision_free_passed_encounters"), total("passed_encounters")),
            "repeat_kicks_per_encounter": ratio(total("repeat_kicks"), total("encounters")),
            "contacted_encounters": int(total("contacted_encounters")),
            "paired_lift_contacts": int(total("paired_lift_contacts")),
            "lift_contact_pair_coverage": ratio(total("paired_lift_contacts"), total("contacted_encounters")),
            "precontact_lift_fraction_among_paired": ratio(total("precontact_lift_count"), total("paired_lift_contacts")),
            "lift_lead_mean_s": ratio(total("lift_lead_sum_s"), total("paired_lift_contacts")),
            "blocked_time_mean_s": mean("blocked_time_s", valid),
            "blocked_longest_s": max(values("blocked_max_s", valid), default=float("nan")),
            "touchdowns": int(total("touchdowns")),
            "touchdown_support_ratio": ratio(total("supported_touchdowns"), total("touchdowns")),
            "stance_support_fraction": ratio(total("support_sum"), total("stance_samples")),
            "slip_mean_m_s": ratio(total("slip_speed_sum"), total("slip_samples")),
            "slip_sample_fraction": ratio(total("slip_frames"), total("slip_samples")),
            "tilt_mean_deg": ratio(total("tilt_sum_deg"), total("valid_frames")),
            "tilt_peak_deg": max(values("tilt_peak_deg", valid), default=float("nan")),
            "tilt_exceed_fraction": ratio(total("tilt_exceed_frames"), total("valid_frames")),
            "instability_episode_rate_proxy": mean("instability_proxy"),
            "long_horizon_eligible_episodes": len(long),
            "long_horizon_assessed_episodes": len(values("instability_proxy", long)),
            "long_horizon_instability_rate_proxy": mean("instability_proxy", long),
        }
        return ret

    def _sonic(sub: list[dict]) -> dict:
        measured = [r for r in sub if r.get("sonic_tracking_protocol")]
        if not measured:
            return {"n_episodes": 0, "episode_coverage": 0.0}
        result = {
            "n_episodes": len(measured),
            "episode_coverage": len(measured) / len(sub),
            "invalid_frames": sum(int(r["sonic_invalid_frames"]) for r in measured),
            "terminal_frames_excluded": sum(int(r.get("sonic_terminal_frames_excluded", 0)) for r in measured),
        }
        for count in ("position_samples", "velocity_samples", "acceleration_samples"):
            result[count] = sum(int(r[f"sonic_{count}"]) for r in measured)
        metrics = [name for name in measured[0] if name.startswith("sonic_") and
                   ("mpjpe_l" in name or "vel_dist" in name or "accel_dist" in name)]
        for name in metrics:
            if name.endswith("_valid_difference_mean"):
                count_key = "sonic_acceleration_samples" if "accel_dist" in name else "sonic_velocity_samples"
            else:
                count_key = "sonic_position_samples"
            for selected, prefix in ((measured, ""), ([r for r in measured if int(r["success"])], "terrain_success_only_")):
                values = []
                for r in selected:
                    raw = r.get(name)
                    if raw is None or raw == "":
                        continue
                    value, count = float(raw), int(r[count_key])
                    if count > 0 and math.isfinite(value):
                        values.append((value, count))
                denominator = sum(count for _, count in values)
                key = prefix + name.removeprefix("sonic_")
                result[key] = sum(value * count for value, count in values) / denominator if denominator else float("nan")
                result[key + "_n_episodes"] = len(values)
                result[key + "_samples"] = denominator
                if not prefix:
                    result["episode_mean_" + name.removeprefix("sonic_")] = (
                        sum(value for value, _ in values) / len(values) if values else float("nan")
                    )
        return result

    def _rate(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0, "success_rate": float("nan")}
        n = len(sub)

        def _mean(field: str) -> float:
            finite: list[float] = []
            for r in sub:
                if field not in r:
                    continue
                raw = r[field]
                if raw is None or raw == "":
                    continue
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    finite.append(val)
            return sum(finite) / len(finite) if finite else float("nan")

        term_counts: dict[str, int] = defaultdict(int)
        for row in sub:
            for name in json.loads(row.get("termination_reasons", "[]")):
                term_counts[str(name)] += 1
        ret = {
            "n": n,
            "sonic_tracking": _sonic(sub),
            "behavior": _behavior(sub),
            "stability": _stability(sub),
            "landing": _landing(sub),
            "contact_events": _contact_events(sub),
            "success_rate": sum(int(r["success"]) for r in sub) / n,
            "stall_episode_rate": sum(int(r["stall_episode"]) for r in sub) / n,
            "mean_progress_ratio": _mean("progress_ratio"),
            "mean_progress_lag": _mean("mean_progress_lag"),
            "mean_max_progress_lag": _mean("max_progress_lag"),
            "mean_progress_velocity_ratio": _mean("progress_velocity_ratio"),
            "mean_motion_completion_time_s": _mean("motion_completion_time_s"),
            "mean_cross_track": _mean("mean_cross_track"),
            "mean_stall_time_fraction": _mean("stall_time_fraction"),
            "mean_max_stall_s": _mean("max_stall_duration_s"),
            "max_stall_duration_s": max(float(r["max_stall_duration_s"]) for r in sub),
            "mean_time_to_first_stall_s": _mean("time_to_first_stall_s"),
            "term_anchor_ori_rate": sum(int(r["term_anchor_ori"]) for r in sub) / n,
            "term_fall_height_rate": sum(int(r["term_fall_height"]) for r in sub) / n,
            "term_undesired_contact_rate": (
                sum(int(r["term_undesired_contact"]) for r in sub) / n
            ),
            "term_joint_limit_rate": sum(int(r["term_joint_limit"]) for r in sub) / n,
            "term_stall_rate": sum(int(r["term_stall"]) for r in sub) / n,
            "hard_fail_rate": sum(int(r["hard_fail"]) for r in sub) / n,
            "timeout_rate": sum(int(r["timeout"]) for r in sub) / n,
            "termination_rates": {k: v / n for k, v in sorted(term_counts.items())},
            "mean_anchor_xy_rmse": _mean("anchor_xy_rmse"),
            "mean_anchor_yaw_error": _mean("anchor_yaw_error"),
            "mean_root_orientation_error": _mean("root_orientation_geodesic_error"),
            "mean_root_linvel_error": _mean("root_linvel_error"),
            "mean_root_angvel_error": _mean("root_angvel_error"),
            "mean_upper_pos_mpjpe": _mean("upper_pos_mpjpe"),
            "mean_upper_ori_error": _mean("upper_ori_error"),
            "mean_vr_upper_rmse": _mean("vr_upper_rmse"),
            "mean_body_linvel_error": _mean("body_linvel_error"),
            "mean_body_angvel_error": _mean("body_angvel_error"),
            "mean_foot_xy_error": _mean("foot_xy_error"),
            "mean_foot_z_error": _mean("foot_z_error"),
            "mean_ankle_orientation_error": _mean("ankle_orientation_error"),
            "mean_stance_support": _mean("stance_support_ratio"),
            "mean_touchdown_support": _mean("touchdown_support_ratio"),
            "mean_unsupported_touchdown_rate": _mean("unsupported_touchdown_rate"),
            "mean_clearance_violation_rate": _mean("clearance_violation_rate"),
            "mean_severe_underclearance_rate": _mean("severe_underclearance_rate"),
            "mean_swing_collision_count": _mean("swing_terrain_collision_count"),
            "mean_slip_velocity": _mean("mean_foot_slip_velocity"),
            "mean_slip_event_rate": _mean("slip_event_rate"),
            "mean_touchdown_vertical_velocity": _mean("mean_touchdown_vertical_velocity"),
            "mean_peak_contact_force": _mean("peak_contact_force"),
            "mean_contact_force_impulse": _mean("contact_force_impulse"),
            "mean_undesired_contact": _mean("undesired_contact_mean"),
            # Flat-identity / residual-selectivity diagnostics (always present on Teacher).
            "mean_delta_a_norm": _mean("mean_delta_a_norm"),
            "std_delta_a_norm": _mean("std_delta_a_norm"),
            "mean_control_intent_norm": _mean("mean_control_intent_norm"),
            "mean_control_intent_delta_a_norm_corr": _mean(
                "control_intent_delta_a_norm_corr"
            ),
            "mean_joint_offset_from_sonic_l2": _mean("mean_joint_offset_from_sonic_l2"),
            "mean_abs_hip_pitch_offset_from_sonic": _mean(
                "mean_abs_hip_pitch_offset_from_sonic"
            ),
            "mean_abs_knee_offset_from_sonic": _mean("mean_abs_knee_offset_from_sonic"),
            "mean_abs_ankle_pitch_offset_from_sonic": _mean(
                "mean_abs_ankle_pitch_offset_from_sonic"
            ),
            "mean_abs_sole_z_offset_from_sonic": _mean(
                "mean_abs_sole_z_offset_from_sonic"
            ),
            "mean_abs_sole_xy_offset_from_sonic": _mean(
                "mean_abs_sole_xy_offset_from_sonic"
            ),
        }
        if any("seq_n_events" in r for r in sub):
            ret["mean_seq_n_events"] = _mean("seq_n_events")
            ret["mean_seq_n_unsafe"] = _mean("seq_n_unsafe")
            ret["mean_seq_unsafe_frac"] = _mean("seq_unsafe_frac")
            ret["mean_seq_C1_ipsi"] = _mean("seq_mean_C1_ipsi")
            ret["mean_seq_C1_neg_frac"] = _mean("seq_mean_C1_neg_frac")
            ret["mean_seq_R_coherence"] = _mean("seq_mean_R_coherence")
            ret["mean_seq_R_coherence_xy"] = _mean("seq_mean_R_coherence_xy")
            ret["mean_seq_x_sign_flip"] = _mean("seq_mean_x_sign_flip")
            ret["mean_seq_frac_dpx_pos"] = _mean("seq_mean_frac_dpx_pos")
            ret["mean_seq_frac_dpz_pos"] = _mean("seq_mean_frac_dpz_pos")
            ret["mean_seq_abs_da_ipsi"] = _mean("seq_mean_abs_da_ipsi")
            ret["mean_seq_cos_I_gap_xy"] = _mean("seq_mean_cos_I_gap_xy")
        return ret

    out: dict[str, Any] = {
        "overall": _rate(rows),
        "by_split": {},
        "by_terrain": {},
        "by_level": {},
        "by_motion_category": {},
    }
    if stability_protocols:
        out["stability_protocol"] = json.loads(next(iter(stability_protocols)))
    if landing_protocols:
        out["landing_protocol"] = json.loads(next(iter(landing_protocols)))
    if contact_protocols:
        out["contact_event_protocol"] = json.loads(next(iter(contact_protocols)))
    if behavior_protocols:
        out["behavior_protocol"] = json.loads(next(iter(behavior_protocols)))
        out["behavior_caveats"] = [
            "Encounter = per-foot spatial approach proxy, not a physical obstacle ID; unfinished windows are censored.",
            "Kick = debounced lateral-force impact proxy; collision-free success excludes observed kicks/nonfoot contacts, not all possible collisions.",
            "Lift lead = first target contact time minus detected lift onset; positive=before, negative=after. Missing pairs are not zeros.",
            "First target contact = lateral impact in encounter or touchdown near target. Clean flyovers can have no contact/lift pair.",
            "Terminal auto-reset states excluded. Failed prefixes included; coverage and exposure must accompany rates.",
            "Long-horizon eligibility uses executed quota >=20s, including early failures, not survived duration; no horizon is automatically extended.",
            "Body tilt is absolute upright deviation, not reference-relative; intentional non-upright motions may trigger instability proxy.",
        ]
    if sonic_rows:
        out["sonic_tracking_protocol"] = {
            "version": next(iter(protocols)),
            "source": "https://arxiv.org/html/2511.07820v3#S3.T4",
            "frame_dt_s": next(iter(frame_dts)),
            "body_set": "SONIC 14 links; pelvis root; upper=torso+6 arm links; legs=6 leg links",
            "reference": "raw motion with fixed episode RSI/heading placement; no per-step robot anchoring",
            "mpjpe_l": "mean Euclidean body position error after independent pelvis translation only (mm)",
            "vel_dist": "world-position first-difference error (mm/frame), no division by dt",
            "accel_dist": "world-position second-difference error (mm/frame^2), no division by dt^2",
            "local_dynamics": "supplementary first/second differences after pelvis translation removal",
            "aggregation": "SONIC callback convention: metric sums / total position frames T, including dynamics; *_valid_difference_mean instead divides by valid T-1/T-2 differences; episode_mean_* also supplied; failed prefixes included",
            "success": "Only the existing terrain success criterion is used; no SONIC SR proxy",
            "caveat": "Auto-reset terminal states excluded; frame 0 included. Tracking errors are not a style-retention percentage.",
        }
    for key, field in (
        ("by_split", "split"),
        ("by_terrain", "terrain_name"),
        ("by_level", "terrain_level"),
        ("by_motion_category", "motion_category"),
    ):
        buckets: dict[str, list] = defaultdict(list)
        for row in rows:
            buckets[str(row[field])].append(row)
        out[key] = {k: _rate(v) for k, v in sorted(buckets.items())}
    out["depth_input_condition"] = next(iter(depth_conditions), "normal")
    return out
