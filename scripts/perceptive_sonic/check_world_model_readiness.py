# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Read-only training readiness audit; does not launch a simulator or training.

Run in supermimic. --cuda performs a tiny CUDA kernel on the explicitly selected
CUDA_VISIBLE_DEVICES GPU. Config import runs in a separate process so errors
cannot leave a partially imported task in this audit's Python runtime.
"""

import argparse
from datetime import datetime
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rsl_rl"))


def audit(*, cuda=False):
    checks = []
    versions = {}
    for name in ("torch", "numpy", "isaaclab", "isaaclab_rl", "rsl-rl-lib", "instinctlab", "unitree_rl_lab"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    import torch
    from rsl_rl.world_model_teacher.compact_model import CompactWorldModel
    from rsl_rl.world_model_teacher.policy import TeacherFFootQueryPolicy
    checks.append({"name": "world_model_components_import", "status": "passed",
                   "architecture": "tgi_contact_impulse_teacher_f",
                   "dynamics": CompactWorldModel.__name__,
                   "policy": TeacherFFootQueryPolicy.__name__, "learned_reward_outputs": 0})
    if cuda:
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable in this process")
            value = torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")
            torch.cuda.synchronize()
            assert value[0, 0].item() == 8
            checks.append({"name": "cuda_kernel", "status": "passed", "device": torch.cuda.get_device_name(0),
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
        except Exception as exc:
            checks.append({"name": "cuda_kernel", "status": "blocked", "error": str(exc)})
    else:
        checks.append({"name": "cuda_kernel", "status": "not_run"})
    cache = ROOT / ".cache/world_model_readiness"
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(UNITREE_RL_TASK_SCOPE="perceptive_sonic", INSTINCTLAB_LIBRARY_ONLY="1",
               MPLCONFIGDIR=str(cache / "matplotlib"), WARP_CACHE_PATH=str(cache / "warp"),
               PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT / "rsl_rl") + os.pathsep + env.get("PYTHONPATH", ""))
    code = """
print('STAGE task_registration', flush=True)
import unitree_rl_lab.tasks
print('STAGE cfg_import', flush=True)
from unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg import Paper_baseline1EnvCfg
print('STAGE cfg_construction', flush=True)
cfg = Paper_baseline1EnvCfg()
print('STAGE cfg_ready', flush=True)
"""
    try:
        probe = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=50)
        stages = [line for line in probe.stdout.splitlines() if line.startswith("STAGE ")]
        checks.append({"name": "paper_baseline1_config", "status": "passed" if probe.returncode == 0 else "blocked",
                       "stages": stages, "returncode": probe.returncode,
                       "stdout_tail": probe.stdout[-3000:], "stderr_tail": probe.stderr[-6000:]})
    except subprocess.TimeoutExpired:
        checks.append({"name": "paper_baseline1_config", "status": "blocked", "error": "Config probe exceeded 50 seconds"})
    for name, module in (
        ("residual_actor_and_sonic_binding", "policy"),
        ("value_critic", "critic"),
        ("imagined_reference_and_proprio_provider", "compact_provider"),
        ("six_phase_optimizer_and_checkpoint", "compact_trainer"),
    ):
        found = importlib.util.find_spec(f"rsl_rl.world_model_teacher.{module}") is not None
        checks.append({"name": name, "status": "present_unvalidated" if found else "missing", "module": module})
    entry_source = (ROOT / "scripts/rsl_rl/train.py").read_text()
    entry = "--world-model-smoke" in entry_source and '"--world-model"' in entry_source
    checks.append({"name": "world_model_train_entry", "status": "smoke_and_training_dispatch_present" if entry else "missing"})
    loop_path = ROOT / "logs/runtime_checks/world_model_teacher_f_loop.json"
    loop = json.loads(loop_path.read_text()) if loop_path.exists() else {}
    checks.append({"name": "multi_iteration_world_model_runner",
                   "status": "passed_finite_live_run" if loop.get("three_iterations_passed") else "not_run",
                   "report": str(loop_path), "scope": "historical runner-only check; latest joint verification follows"})
    checks.append({"name": "world_model_runner_resume_boundary",
                   "status": "passed_fresh_process" if loop.get("fresh_process_resume_passed") else "not_run",
                   "simulator_state_restored": False, "report": str(loop_path)})
    native_path = ROOT / "logs/runtime_checks/world_model_native_teacher_rsi.json"
    native = json.loads(native_path.read_text()) if native_path.exists() else {}
    native_passed = bool(native.get("scene_passed"))
    checks.append({"name": "teacher_rsi_native_scene", "status": "passed" if native_passed else "not_run_or_failed",
                   "report": str(native_path), "initialization_authority": "mdp/tracking_z.py",
                   "initialization_errors": native.get("initialization", {}).get("errors", {})})
    reference_cache = native.get("reference_cache", {})
    checks.append({"name": "teacher_f_reference_path_sidecar_cache",
                   "status": "passed" if native.get("teacher_profile") == "Paper_baseline1EnvCfg"
                   and reference_cache.get("path_and_sidecar_reset_ready") else "not_run",
                   "profile": native.get("teacher_profile"), "report": str(native_path)})
    checks.append({"name": "isaac3_task_state_boundary", "status": "partial" if native_passed else "blocked",
                   "reason": "Teacher RSI physical-state boundary validated if native probe passed; full native command/reference/reward/history hooks remain unvalidated. Legacy wxyz collector stays guarded."})
    reward_path = ROOT / "logs/runtime_checks/world_model_native_teacher_f_rewards.json"
    rewards = json.loads(reward_path.read_text()) if reward_path.exists() else {}
    reward_passed = rewards.get("profile") == "Paper_baseline1EnvCfg" and rewards.get("reward_collector_passed")
    checks.append({"name": "real_collector_reward_parity", "status": "passed_fixture_scope" if reward_passed else "not_run",
                   "report": str(reward_path)})
    checks.append({"name": "real_data_ae_wm_update", "status": "passed_fixture_scope" if reward_passed and
                   rewards.get("encoder_gradient_isolated_from_wm") else "not_run"})
    smoke_path = ROOT / "logs/rsl_rl/world_model/teacher_f_smoke/teacher_f_wm_actor_smoke_g1_20261112/smoke_report.json"
    smoke = json.loads(smoke_path.read_text()) if smoke_path.exists() else {}
    smoke_passed = smoke.get("frozen_sonic_unchanged") and smoke.get("wm_encoder_gradient_isolation") and smoke.get("checkpoint_action_error") == 0
    checks.append({"name": "real_six_phase_iteration_and_resume", "status": "passed_single_fixture_iteration" if smoke_passed else "not_run",
                   "report": str(smoke_path), "simulator_state_resume": False})
    live_path = ROOT / "logs/runtime_checks/world_model_native_teacher_f_live_rewards.json"
    live = json.loads(live_path.read_text()) if live_path.exists() else {}
    live_passed = (live.get("profile") == "Paper_baseline1EnvCfg" and live.get("live_motion_sampling")
                   and live.get("teacher_reset_noise") and live.get("reward_collector_passed"))
    checks.append({"name": "live_motion_horizon_rsi_reset_noise", "status": "passed_small_subset" if live_passed else "not_run",
                   "report": str(live_path)})
    live_smoke_path = ROOT / "logs/rsl_rl/world_model/teacher_f_smoke/teacher_f_wm_live_smoke_g1_20261113/smoke_report.json"
    live_smoke = json.loads(live_smoke_path.read_text()) if live_smoke_path.exists() else {}
    live_iteration = (live_smoke.get("live_motion_sampling") and live_smoke.get("frozen_sonic_unchanged")
                      and live_smoke.get("wm_encoder_gradient_isolation") and live_smoke.get("checkpoint_action_error") == 0)
    checks.append({"name": "live_six_phase_iteration_and_resume",
                   "status": "passed_single_live_iteration" if live_iteration else "not_run",
                   "report": str(live_smoke_path), "simulator_state_resume": False})
    feature_path = ROOT / "logs/runtime_checks/world_model_teacher_f_training_features_v2.json"
    feature = json.loads(feature_path.read_text()) if feature_path.exists() else {}
    complete_root = ROOT / "logs/rsl_rl/world_model/teacher_f/teacher_f_wm_complete_resume_g1_20261113"
    complete_path, resume_path = complete_root/"run_report.json", complete_root/"resume_environment_report.json"
    complete = json.loads(complete_path.read_text()) if complete_path.exists() else {}
    restored = json.loads(resume_path.read_text()) if resume_path.exists() else {}
    configured = (feature.get("training_features") and feature.get("actual_physics_context")
                  and feature.get("height_scan_original_formula") and feature.get("reward_collector_passed")
                  and complete.get("training_configuration_complete") and complete.get("observation_noise_enabled")
                  and complete.get("frozen_sonic_unchanged") and restored.get("randomization_restored")
                  and restored.get("curriculum_restored") and restored.get("interval_timer_restored"))
    checks.append({"name": "production_observation_noise_domain_randomization_curriculum",
                   "status": "passed_native_backend" if configured else "not_run_or_incomplete",
                   "report": str(complete_path), "environment_resume":str(resume_path),
                   "material_physx_equivalence":False})
    checks.append({"name": "effective_randomization_parameters_and_replay_conditioning",
                   "status": "passed" if feature.get("solver_parameter_readback") else "not_run",
                   "report":str(feature_path),"solver_errors":feature.get("solver_parameter_readback",{})})
    compact_path = ROOT / "logs/runtime_checks/world_model_v7_training.json"
    compact = json.loads(compact_path.read_text()) if compact_path.exists() else {}
    compact_passed = bool(compact.get("three_iterations_passed") and compact.get("fresh_process_resume_passed")
                          and compact.get("all_module_parameters_and_norms_synchronized") and compact.get("oracle_passed"))
    checks.append({"name":"reference_dr33_v7_production_boundary", "status":"passed_finite_scope" if compact_passed else "not_run_or_incomplete",
                   "report":str(compact_path), "legacy_checks_above_are_historical":True})
    return {"timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "python": sys.version, "executable": sys.executable, "versions": versions,
            "checks": checks, "ready_for_real_training": compact_passed,
            "training_backend": "Native Newton/MJWarp", "material_physx_equivalence":False,
            "scope": "Current DR33/bounded-reward v7 requires its own finite training/resume, exogenous reference and original reward evidence. Passing mechanical checks does not certify H32 predictive quality, convergence or full-scale throughput."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "logs/runtime_checks/world_model_readiness.json")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    report = audit(cuda=args.cuda)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    for check in report["checks"]:
        print(f"{check['name']}: {check['status']}")
    print(f"Report: {args.output}")
    # An audit that identifies blockers is still a successful audit execution.


if __name__ == "__main__":
    main()
