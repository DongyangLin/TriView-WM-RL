"""Blind velocity locomotion on the exact Perceptive SONIC G1 control plant.

The velocity objective and PPO recipe follow the native Unitree task.  Robot
asset/actuators, joint action transform, 50 Hz control, and 10-frame proprio
history deliberately match the residual policy for later base-policy swaps.
"""

from __future__ import annotations

from copy import deepcopy

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER
from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg
from unitree_rl_lab.tasks.locomotion.env_cfg.velocity_env_cfg import (
    EventCfg as NativeVelocityEventsCfg,
    ObservationsCfg,
    RobotEnvCfg,
)
from unitree_rl_lab.tasks.locomotion.sonic_compat import (
    sdk_joint_ids_map,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp.perceptive_observations import (
    base_lin_vel_xy_ang_vel_z,
    foot_xy_in_torso_yaw_frame,
)
from unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg import (
    PerceptiveSonicEventCfg,
    ROBOT_CFG as SONIC_ROBOT_CFG,
    _SONIC_ACTION_SCALE,
)


@configclass
class FootQueryHistoryCfg(ObsGroup):
    """Ten 50 Hz frames of the exact residual FootQ proprioceptive query."""

    foot_xy_scanner = ObsTerm(
        func=foot_xy_in_torso_yaw_frame,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "torso_cfg": SceneEntityCfg("robot", body_names=["torso_link"], preserve_order=True),
        },
    )
    base_lin_vel_xy_ang_vel_z = ObsTerm(func=base_lin_vel_xy_ang_vel_z)

    def __post_init__(self):
        self.history_length = 10
        self.flatten_history_dim = False
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class SonicCompatibleObservationsCfg(ObservationsCfg):
    foot_query: FootQueryHistoryCfg = FootQueryHistoryCfg()


_SONIC_EVENTS = PerceptiveSonicEventCfg()


@configclass
class SonicCompatibleEventsCfg(NativeVelocityEventsCfg):
    """Native velocity resets with SONIC's physical randomization envelope."""

    physics_material: EventTerm = deepcopy(_SONIC_EVENTS.physics_material)
    add_base_mass: EventTerm | None = None
    add_joint_default_pos: EventTerm = deepcopy(_SONIC_EVENTS.add_joint_default_pos)
    base_com: EventTerm = deepcopy(_SONIC_EVENTS.base_com)
    randomize_rigid_body_mass: EventTerm = deepcopy(_SONIC_EVENTS.randomize_rigid_body_mass)
    push_robot: EventTerm = deepcopy(_SONIC_EVENTS.push_robot)


@configclass
class SonicCompatibleVelocityEnvCfg(RobotEnvCfg):
    observations: SonicCompatibleObservationsCfg = SonicCompatibleObservationsCfg()
    events: SonicCompatibleEventsCfg = SonicCompatibleEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Reuse the same SONIC URDF, initial joint pose, actuator PD and effort
        # limits as Perceptive SONIC, rather than the native Unitree velocity PD.
        self.scene.robot = SONIC_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # The upstream flat MeshPlane generator had no usable contact in this
        # Isaac build (zero-action feet passed below z=0).  Use Isaac's native
        # infinite collision plane and remove the now meaningless row curriculum.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        # No privileged height scan or depth image is created for this blind policy.
        self.scene.height_scanner = None

        action = self.actions.JointPositionAction
        action.scale = deepcopy(_SONIC_ACTION_SCALE)
        action.use_default_offset = True
        action.clip = None  # same physical-target and wrapper clip placement as SONIC
        action.preserve_order = False  # both tasks resolve Isaac articulation order

        policy = self.observations.policy
        policy.history_length = 10
        policy.base_ang_vel.scale = 1.0
        policy.joint_vel_rel.scale = 1.0
        policy.joint_vel_rel.noise = Unoise(n_min=-0.5, n_max=0.5)
        # Native mdp.last_action reads action_manager.action. With the shared
        # scale/offset and no clip this is already the SONIC action coordinate;
        # keep the physical-target inverse only for a future mismatched base.


@configclass
class SonicCompatibleVelocityPlayEnvCfg(SonicCompatibleVelocityEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 6.0
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.base_velocity.debug_vis = False
        self.viewer.origin_type = "asset_root"
        self.viewer.env_index = 0
        self.viewer.asset_name = "robot"
        self.viewer.eye = (2.6, 2.8, 1.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)


@configclass
class SonicCompatibleVelocityRunnerCfg(BasePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.clip_actions = None
        self.max_iterations = 10000
        self.experiment_name = "blind_locomotion_sonic_compatible"
        self.run_name = "g1_velocity_sonic_pd_10hist_flat"


class SonicCompatibleVelocityEnv(ManagerBasedRLEnv):
    """Fail fast if action order, clipping, or control timing drift from SONIC."""

    def __init__(self, cfg: SonicCompatibleVelocityEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        term = self.action_manager.get_term("JointPositionAction")
        robot = self.scene["robot"]
        names = tuple(term._joint_names)
        if names != G1_29DOF_JOINT_ORDER or tuple(robot.data.joint_names) != names:
            raise RuntimeError(f"Blind/SONIC action joint order mismatch: {names}")
        sdk_joint_ids_map(self.cfg.scene.robot.joint_sdk_names)
        if term.cfg.scale != _SONIC_ACTION_SCALE or term.cfg.clip is not None:
            raise RuntimeError("Blind/SONIC action scale or clip contract mismatch")
        if not isinstance(term._offset, torch.Tensor):
            raise RuntimeError("Blind/SONIC action offset is not the default joint-position tensor")
        torch.testing.assert_close(term._offset, robot.data.default_joint_pos)
        if abs(float(self.step_dt) - 0.02) > 1.0e-9:
            raise RuntimeError(f"Blind/SONIC control period must be 20 ms, got {self.step_dt}")
        if self.cfg.observations.policy.history_length != 10 or self.cfg.observations.foot_query.history_length != 10:
            raise RuntimeError("Blind/SONIC proprio and foot histories must each contain 10 frames")
        if self.cfg.scene.terrain.terrain_type != "plane" or self.cfg.curriculum.terrain_levels is not None:
            raise RuntimeError("Blind locomotion requires the native infinite plane without terrain curriculum")
        print(
            "[blind-sonic-contract] 29 joints and SDK map verified; "
            "SONIC PD/effort asset, scale/offset, no action clip, 20 ms control, "
            "10-frame proprio/FootQ history, native plane without terrain curriculum",
            flush=True,
        )
