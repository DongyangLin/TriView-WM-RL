# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Load G1 motion subsets, match contact annotations and sample episode start frames."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from triview import compat
from triview.sim.task.config import _SONIC_BODY_NAMES, reset_noise_config
from .episode_start import sample_episode_horizon_start_frames


def _batched_motion_slerp(start, end, blend):
    from gear_sonic.isaac_utils.rotations import slerp

    # Use the upstream quaternion math (including shortest-path and small-angle
    # rules) in one call across frames. Only the blend weights need broadcasting.
    return slerp(start, end, blend[:, None, None])


class MotionBank:
    profile = compat.REFERENCE_PROFILE
    pinned_start = False

    def __init__(self, motion_root, sonic_root, *, num_envs, device, max_motions=4096, plan=None, training_storage=False):
        from easydict import EasyDict
        from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot
        from triview.sonic.joint_residual import G1_29DOF_JOINT_ORDER

        self.device, self.max_motions = device, max_motions
        self.motion_root, self.sonic_root = Path(motion_root), Path(sonic_root)
        if not self.motion_root.is_dir() or max_motions < 1:
            raise ValueError("A real motion catalog directory and positive active subset size are required")
        self.body_names = tuple(_SONIC_BODY_NAMES)
        self.joint_names = tuple(G1_29DOF_JOINT_ORDER)
        asset = self.sonic_root / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
        xml = ET.parse(asset)
        original_bodies = [n.attrib["name"] for n in xml.findall(".//worldbody//body")]
        original_joints = [
            n.attrib["name"] for n in xml.findall(".//worldbody//joint") if n.get("type") != "free"
        ]
        # Original motion library's configured public body convention is BFS.
        from triview.sim.backend.joint_mapping import G1_ISAACLAB_JOINTS as public_bodies

        cfg = EasyDict(
            motion_file=str(self.motion_root),
            asset=EasyDict(assetRoot=str(asset.parent), assetFileName=asset.name, urdfFileName=""),
            extend_config=[],
            target_fps=50,
            step_dt=0.02,
            multi_thread=False,
            adaptive_sampling={"enable": False},
            mujoco_to_isaaclab_dof=[original_joints.index(n) for n in self.joint_names],
            mujoco_to_isaaclab_body=[original_bodies.index(n) for n in public_bodies],
            body_indexes_data=[public_bodies.index(n) for n in self.body_names],
            cat_upper_body_poses=False,
            randomize_heading=False,
            freeze_frame_aug=True,
            freeze_frame_prob=0.1,
        )
        self.training_storage = training_storage and torch.device(device).type == "cuda"
        if self.training_storage:
            from .resident import TrainingMotionLib
            self.lib = TrainingMotionLib(cfg, num_envs, device)
        else:
            self.lib = MotionLibRobot(cfg, num_envs, device)
        self.lib.mesh_parsers._slerp = _batched_motion_slerp
        from . import contact_events

        self.provider = contact_events
        self.catalog = self.provider.ReferenceContactEventCatalog(
            self.motion_root / "reference_contact_events_manifest_v1.json"
        )
        self.generation = -1
        self._pending = self._executor = None
        self.reload(plan)
        self.reset_noise = reset_noise_config()

    def _load_motions(self):
        return self.lib.load_motions_for_training(max_num_seqs=self.max_motions)

    def prefetch(self, generation, seed):
        """Prepare one CPU-only subset with an isolated, reproducible sampling stream."""
        if self.lib.all_motions_loaded or self._pending is not None:
            return
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        if self._executor is None:
            self._executor = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        generator = torch.Generator(device=self.device).manual_seed(seed)
        ids = torch.multinomial(self.lib._sampling_prob, self.max_motions, replacement=True, generator=generator)
        plan = dict(ids=ids.cpu(), seed=seed, generation=generation)
        self._pending = self._executor.submit(
            _prepare_subset, self.motion_root, self.sonic_root, self.lib.num_envs, plan
        )

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)
            self._executor = self._pending = None

    def reload(self, plan=None):
        if self._pending is not None:
            plan, keys, fields, sidecars = self._pending.result()
            self._pending = None
            if plan["generation"] != self.generation + 1:
                raise ValueError("Out-of-order motion prefetch")
            if tuple(self.lib._motion_data_keys[plan["ids"].numpy()]) != keys:
                raise ValueError("Motion catalog changed during prefetch")
            # Keep the library object referenced by TrackingCommand. Move fields
            # individually to avoid two whole motion banks coexisting on CUDA.
            for name, value in fields.items():
                cold = self.training_storage and name in self.lib.auxiliary_fields
                setattr(self.lib, name, value if cold else value.to(self.device))
            if self.training_storage:
                self.lib.park_auxiliary()
            self.lib.curr_motion_keys = list(keys)
            for name, value in vars(sidecars).items():
                if torch.is_tensor(value):
                    setattr(sidecars, name, value.to(self.device))
            self.sidecars, self.keys = sidecars, keys
            self.plan, self.generation = plan, plan["generation"]
            return True

        if plan is None:
            before = np.random.get_state()
            changed = self._load_motions()
        else:
            before = np.random.get_state()
            try:
                if "seed" in plan:
                    np.random.seed(plan["seed"] % 2**32)
                else:
                    state = plan["numpy"]
                    np.random.set_state((state[0], state[1].numpy().astype(np.uint32), *state[2:]))
                self.lib.load_motions(_override_sample_idxes=plan["ids"], num_motions_to_load=len(plan["ids"]))
                changed = True
            finally:
                np.random.set_state(before)
        if changed is False and self.generation >= 0:
            return False
        if self.training_storage:
            self.lib.park_auxiliary()
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        keys = [str(key) for key in self.lib.curr_motion_keys]
        ids = torch.arange(len(keys), device=self.device)
        totals = self.lib.get_time_step_total(ids).cpu().tolist()
        self.sidecars = self.provider.ReferenceContactEventTensorBatch(
            self.catalog, keys, expected_frames=totals, device=self.device
        )
        self.keys = tuple(keys)
        self.generation = plan["generation"] if plan else self.generation + 1
        self.plan = plan or dict(ids=self.lib._curr_motion_ids.cpu(), generation=self.generation,
                                 numpy=(before[0], torch.tensor(before[1].astype(np.int64)), *before[2:]))
        if "keys" in self.plan and self.keys != self.plan["keys"]:
            raise ValueError("The motion catalog differs from the audit checkpoint")
        self.plan["keys"] = self.keys
        return True

    def sample(self, count, horizon=1000):
        motion_ids = self.lib.sample_motions(count)
        totals = self.lib.get_time_step_total(motion_ids)
        frames = (torch.zeros_like(totals) if self.pinned_start else sample_episode_horizon_start_frames(totals, horizon)).long()
        return self.frames_at(motion_ids, frames, horizon)

    def frames_at(self, motion_ids, frames, horizon):
        return {
            "motion_ids": motion_ids,
            "start_frames": frames,
            "body_position": self.lib.get_body_pos_w(motion_ids, frames),
            "body_quaternion": self.lib.get_body_quat_w(motion_ids, frames),
            "body_linear_velocity": self.lib.get_body_lin_vel_w(motion_ids, frames),
            "body_angular_velocity": self.lib.get_body_ang_vel_w(motion_ids, frames),
            "joint_position": self.lib.get_dof_pos(motion_ids, frames),
            "joint_velocity": self.lib.get_dof_vel(motion_ids, frames),
            "body_names": self.body_names,
            "joint_names": self.joint_names,
            "noise_cfg": self.reset_noise,
            "metadata": {
                "reference_profile": self.profile,
                "provider": "original MotionLibRobot",
                "target_fps": 50,
                "generation": self.generation,
                "motion_keys": [self.keys[i] for i in motion_ids.cpu().tolist()],
                "horizon": horizon,
                "scope": "live motion sampling",
            },
        }


def _prepare_subset(root, sonic, num_envs, plan):
    """Spawned worker owns MotionLib and NumPy RNG. Never touch the training simulator."""
    import sys

    sys.path.insert(0, str(sonic))
    torch.set_num_threads(1)
    bank = MotionBank(root, sonic, num_envs=num_envs, device="cpu", max_motions=len(plan["ids"]), plan=plan)
    fields = {k: v for k, v in vars(bank.lib).items() if torch.is_tensor(v)
              and k not in ("_sampling_prob", "_termination_history", "_success_rate", "_sampling_history")}
    return bank.plan, bank.keys, fields, bank.sidecars
