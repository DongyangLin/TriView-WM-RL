# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Live Teacher F MotionLibRobot + sidecars + original horizon sampler.

No fixture export and no alternate motion/FK implementation. MotionLib performs
its original active-subset sampling and augmentation; reset sampling uses its
sample_motions and the repository's frozen episode-horizon helper.
"""

import ast
import importlib.util
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import torch

from .mdp.episode_horizon_start import sample_episode_horizon_start_frames


def teacher_f_reset_noise():
    source = Path(__file__).with_name("perceptive_sonic_env_cfg.py")
    tree = ast.parse(source.read_text())
    velocity = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_VELOCITY_RANGE")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PerceptiveSonicCommandsCfg")
    call = next(n.value for n in cls.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "motion")
    keys = {kw.arg: kw.value for kw in call.keywords}
    return {"pose_range": ast.literal_eval(keys["pose_range"]), "velocity_range": velocity,
            "joint_position_range": ast.literal_eval(keys["joint_position_range"]),
            "joint_velocity_range": ast.literal_eval(keys["joint_velocity_range"])}


def _batched_motion_slerp(start, end, blend):
    from gear_sonic.isaac_utils.rotations import slerp

    # Use the upstream quaternion math (including shortest-path and small-angle
    # rules) in one call across frames. Only the blend weights need broadcasting.
    return slerp(start, end, blend[:, None, None])


class TeacherMotionBank:
    profile = "Paper_baseline1EnvCfg"

    def __init__(self, motion_root, sonic_root, *, num_envs, device, max_motions=4096):
        from easydict import EasyDict
        from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot
        from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
        self.device, self.max_motions = device, max_motions
        self.motion_root, self.sonic_root = Path(motion_root), Path(sonic_root)
        if not self.motion_root.is_dir() or max_motions < 1:
            raise ValueError("A real motion catalog directory and positive active subset size are required")
        base = Path(__file__).parent
        tree = ast.parse((base/"perceptive_sonic_env_cfg.py").read_text())
        self.body_names = tuple(next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_SONIC_BODY_NAMES"))
        self.joint_names = tuple(G1_29DOF_JOINT_ORDER)
        asset = self.sonic_root/"gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
        xml = ET.parse(asset)
        original_bodies = [n.attrib["name"] for n in xml.findall(".//worldbody//body")]
        original_joints = [n.attrib["name"] for n in xml.findall(".//worldbody//joint") if n.get("type") != "free"]
        # Original motion library's configured public body convention is BFS.
        mapping_tree = ast.parse((base/"mdp/sonic/g1_isaaclab_mujoco_mapping.py").read_text())
        public_bodies = next(ast.literal_eval(n.value) for n in mapping_tree.body if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "G1_ISAACLAB_JOINTS")
        cfg = EasyDict(motion_file=str(self.motion_root), asset=EasyDict(assetRoot=str(asset.parent), assetFileName=asset.name, urdfFileName=""),
            extend_config=[], target_fps=50, step_dt=.02, multi_thread=False, adaptive_sampling={"enable": False},
            mujoco_to_isaaclab_dof=[original_joints.index(n) for n in self.joint_names],
            mujoco_to_isaaclab_body=[original_bodies.index(n) for n in public_bodies],
            body_indexes_data=[public_bodies.index(n) for n in self.body_names],
            cat_upper_body_poses=False, randomize_heading=False, freeze_frame_aug=True, freeze_frame_prob=.1)
        self.lib = MotionLibRobot(cfg, num_envs, device)
        self.lib.mesh_parsers._slerp = _batched_motion_slerp
        provider_path = base/"mdp/sonic/reference_contact_events.py"
        name = __package__+"._native_reference_contact_provider"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, provider_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        self.provider = sys.modules[name]
        self.catalog = self.provider.ReferenceContactEventCatalog(self.motion_root/"reference_contact_events_manifest_v1.json")
        self.generation = -1
        self.reload()
        self.reset_noise = teacher_f_reset_noise()

    def reload(self):
        changed = self.lib.load_motions_for_training(max_num_seqs=self.max_motions)
        if changed is False and self.generation >= 0:
            return False
        keys = [str(key) for key in self.lib.curr_motion_keys]
        ids = torch.arange(len(keys), device=self.device)
        totals = self.lib.get_time_step_total(ids).cpu().tolist()
        self.sidecars = self.provider.ReferenceContactEventTensorBatch(self.catalog, keys, expected_frames=totals, device=self.device)
        self.keys, self.generation = tuple(keys), self.generation+1
        return True

    def sample(self, count, horizon=1000):
        motion_ids = self.lib.sample_motions(count)
        totals = self.lib.get_time_step_total(motion_ids)
        frames = sample_episode_horizon_start_frames(totals, horizon).long()
        return {"motion_ids": motion_ids, "start_frames": frames,
                "body_position": self.lib.get_body_pos_w(motion_ids, frames),
                "body_quaternion": self.lib.get_body_quat_w(motion_ids, frames),
                "body_linear_velocity": self.lib.get_body_lin_vel_w(motion_ids, frames),
                "body_angular_velocity": self.lib.get_body_ang_vel_w(motion_ids, frames),
                "joint_position": self.lib.get_dof_pos(motion_ids, frames),
                "joint_velocity": self.lib.get_dof_vel(motion_ids, frames),
                "body_names": self.body_names, "joint_names": self.joint_names,
                "noise_cfg": self.reset_noise,
                "metadata": {"teacher_profile": self.profile, "provider": "original MotionLibRobot",
                    "target_fps": 50, "generation": self.generation, "motion_keys": [self.keys[i] for i in motion_ids.cpu().tolist()],
                    "horizon": horizon, "scope": "live Teacher F sampling"}}
