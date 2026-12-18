# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Export REAL Teacher motion-library RSI frames with the existing sonic env.

Uses original MotionLibRobot's resampling/FK/velocities, not a SuperMimic CSV
loader or a reimplementation. Export is a native-backend integration fixture,
not an alternative training motion library or training start-frame sampler.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sonic-root", type=Path, default=Path.home()/"humanoid/GRAIL/imports/SONIC")
parser.add_argument("--motion", type=Path)
parser.add_argument("--output", type=Path, default=ROOT/".cache/world_model_native_scene/teacher_rsi.npz")
args = parser.parse_args()
sys.path.insert(0, str(args.sonic_root))

import numpy as np
import torch
from easydict import EasyDict
from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot

if args.motion is None:
    args.motion = sorted((ROOT.parent/"combined_motion_foot_support_no_slow_no_net_split_seed42_v9/train").glob("*.pkl"))[0]
asset = args.sonic_root/"gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
xml = ET.parse(asset)
joint_names = [j.attrib["name"] for j in xml.findall(".//worldbody//joint") if j.get("type") != "free"]
body_names = [b.attrib["name"] for b in xml.findall(".//worldbody//body")]
cfg = EasyDict(motion_file=str(args.motion), asset=EasyDict(assetRoot=str(asset.parent), assetFileName=asset.name, urdfFileName=""),
               extend_config=[], target_fps=50, step_dt=.02, multi_thread=False, adaptive_sampling={"enable": False},
               mujoco_to_isaaclab_dof=list(range(29)), mujoco_to_isaaclab_body=list(range(len(body_names))),
               body_indexes_data=list(range(len(body_names))), randomize_heading=False)
lib = MotionLibRobot(cfg, 1, "cpu")
lib.load_motions_for_training(max_num_seqs=1)
total = int(lib.get_time_step_total(torch.tensor([0]))[0])
frames = torch.tensor([0, total//2], dtype=torch.long)
ids = torch.zeros_like(frames)
metadata = {"motion_file": str(args.motion), "motion_sha256": hashlib.sha256(args.motion.read_bytes()).hexdigest(),
            "provider": "gear_sonic.utils.motion_lib.motion_lib_robot.MotionLibRobot", "target_fps": 50,
            "frame_indices": frames.tolist(), "total_frames": total, "scope": "frame-0/mid-clip alignment fixture, not train sampling"}
sidecar_path = ROOT/"source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/sonic/reference_contact_events.py"
spec = importlib.util.spec_from_file_location("teacher_sidecar_provider", sidecar_path)
sidecar_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sidecar_module
spec.loader.exec_module(sidecar_module)
manifest = args.motion.parent/"reference_contact_events_manifest_v1.json"
catalog = sidecar_module.ReferenceContactEventCatalog(manifest)
sidecars = sidecar_module.ReferenceContactEventTensorBatch(catalog, [str(lib.curr_motion_keys[0])], expected_frames=[total], device="cpu")
metadata.update(teacher_profile="Paper_baseline1EnvCfg", sidecar_manifest=str(manifest), motion_key=str(lib.curr_motion_keys[0]))
all_frames = torch.arange(total)
all_ids = torch.zeros_like(all_frames)
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.output, body_names=np.array(body_names), joint_names=np.array(joint_names),
         body_position=lib.get_body_pos_w(ids, frames).numpy(), body_quaternion=lib.get_body_quat_w(ids, frames).numpy(),
         body_linear_velocity=lib.get_body_lin_vel_w(ids, frames).numpy(), body_angular_velocity=lib.get_body_ang_vel_w(ids, frames).numpy(),
         joint_position=lib.get_dof_pos(ids, frames).numpy(), joint_velocity=lib.get_dof_vel(ids, frames).numpy(),
         all_body_position=lib.get_body_pos_w(all_ids, all_frames).numpy(), all_body_quaternion=lib.get_body_quat_w(all_ids, all_frames).numpy(),
         all_body_linear_velocity=lib.get_body_lin_vel_w(all_ids, all_frames).numpy(), all_body_angular_velocity=lib.get_body_ang_vel_w(all_ids, all_frames).numpy(),
         all_joint_position=lib.get_dof_pos(all_ids, all_frames).numpy(), all_joint_velocity=lib.get_dof_vel(all_ids, all_frames).numpy(),
         contact_mask=sidecars.contact_mask.numpy(), contact_confidence=sidecars.contact_confidence.numpy(),
         metadata=np.array(json.dumps(metadata)))
print(f"[teacher-rsi] exported {args.output}: {metadata}")
