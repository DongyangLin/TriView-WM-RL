# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Isaac3 backend adaptation of THIS project's Teacher scene.

This is a physical-scene integration stage, not a replacement reward/task.
Original SONIC model-12 declarations and PaperBaseline terrain are reused;
unrelated legacy camera/task imports are deliberately outside this module.
"""

import ast
import hashlib
import json
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace

from .terrain_cfg import PAPER_BASELINE_TERRAIN_CFG
from .world_model_native_views import TEACHER_CONTACT_HISTORY_LENGTH


TEACHER_PHYSICS_DT = .005
TEACHER_DECIMATION = 4


def make_native_sim_cfg(device, args):
    """Teacher 5ms physics / decimation=4, adapted to the selected native engine.

    Simulation parameters are not inherited from the external WM repository.
    Native triangle contacts are required by our concave terrain geometry.
    """
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    return sim_utils.SimulationCfg(dt=TEACHER_PHYSICS_DT, render_interval=TEACHER_DECIMATION, device=device,
                                   physics=NewtonCfg(num_substeps=1, solver_cfg=MJWarpSolverCfg(
                                       njmax=500, nconmax=128, integrator="implicitfast", cone="pyramidal",
                                       use_mujoco_contacts=False)))


def original_sonic_robot_cfg(sonic_root: Path, cache: Path):
    """Evaluate ONLY original model-12 data declarations, not legacy mdp imports.

    The original g1 module imports commands/actuators for many unrelated robots.
    Isolating its constants and this one config keeps exact source parameters
    without copying a second PD table or monkeypatching the legacy packages.
    Source SHA256 is recorded for reproducibility; unsupported declarations fail.
    """
    package = sonic_root / "gear_sonic"
    path = package / "envs/manager_env/robots/g1.py"
    source = path.read_text()
    constants, config = [], []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name.startswith(("ARMATURE_", "STIFFNESS_", "DAMPING_")) or name == "NATURAL_FREQ":
            constants.append(node)
        if name == "G1_CYLINDER_MODEL_12_CFG":
            config.append(node)
    if len(config) != 1:
        raise RuntimeError("Cannot isolate exactly one original SONIC model-12 declaration")
    namespace = {"ASSET_DIR": str(package / "data/assets"), "sim_utils": sim_utils,
                 "ArticulationCfg": ArticulationCfg, "ImplicitActuatorCfg": ImplicitActuatorCfg}
    tree = ast.Module(body=constants+config, type_ignores=[])
    exec(compile(tree, str(path), "exec"), namespace)
    cfg = namespace["G1_CYLINDER_MODEL_12_CFG"]
    # The official SONIC decoder and original Teacher actions are articulation
    # order, NOT the importer's SDK/DFS order. Native IO supports an explicit
    # public joint convention; all data/targets below follow it consistently.
    from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
    cfg.joint_ordering = list(G1_29DOF_JOINT_ORDER)
    # Follow SuperMimic: convert in a separate process, then load prepared USD.
    manifest = json.loads((cache/"current_g1_usd/asset_manifest.json").read_text())
    urdf = Path(cfg.spawn.asset_path)
    if manifest["urdf_sha256"] != hashlib.sha256(urdf.read_bytes()).hexdigest():
        raise RuntimeError("Prepared native asset does not match the current Teacher URDF")
    if not manifest.get("fixed_links_merged"):
        raise RuntimeError("Prepared asset does not match Teacher merge_fixed_joints=True")
    original_spawn = cfg.spawn
    cfg.spawn = sim_utils.UsdFileCfg(usd_path=manifest["usd"], variants={"Physics": "mujoco"},
                                    activate_contact_sensors=True, rigid_props=original_spawn.rigid_props,
                                    articulation_props=original_spawn.articulation_props)
    return cfg, {"robot_config_source": str(path), "robot_config_sha256": hashlib.sha256(source.encode()).hexdigest(),
                 "urdf": str(urdf), "actuator_groups": list(cfg.actuators), "asset_conversion": manifest,
                 "collision_caveat": "Capsule replacement preserved explicitly; full contact dynamics parity is not yet certified."}


def make_native_scene_cfg(robot_cfg, *, num_envs: int, full_terrain: bool):
    terrain_bank = PAPER_BASELINE_TERRAIN_CFG.copy()
    if not full_terrain:
        # Same families/functions/parameters, reduced bank for the integration probe.
        terrain_bank.num_rows, terrain_bank.num_cols = 2, 8
        terrain_bank.border_width = 2.
    terrain_bank.use_cache = False
    terrain_bank.curriculum = True

    @configclass
    class NativeTeacherSceneCfg(InteractiveSceneCfg):
        terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_generator=terrain_bank,
                                     max_init_terrain_level=0, visual_material=None)
        robot = replace(robot_cfg, prim_path="{ENV_REGEX_NS}/Robot")
        height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*/torso_link", global_world_only=True,
            offset=RayCasterCfg.OffsetCfg(pos=(.25, 0., 20.)), ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=.1, size=[1.5, 1.5]),
            mesh_prim_paths=["/World/ground"], update_period=.02)
        left_height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*/left_ankle_roll_link", global_world_only=True,
            offset=RayCasterCfg.OffsetCfg(pos=(.035, 0., 20.)), ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=.02, size=[.16, .06]),
            mesh_prim_paths=["/World/ground"], update_period=.02)
        right_height_scanner = replace(left_height_scanner, prim_path="{ENV_REGEX_NS}/Robot/.*/right_ankle_roll_link")
        contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=max(TEACHER_DECIMATION, TEACHER_CONTACT_HISTORY_LENGTH),
            track_air_time=True, force_threshold=1., update_period=0.,
        )

    return NativeTeacherSceneCfg(num_envs=num_envs, env_spacing=2.5, replicate_physics=True)
