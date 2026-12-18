"""Isaac adapter for behavior diagnostics; never changes observations/rewards."""
from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply

from .behavior_metrics import BehaviorAccumulator, PROTOCOL
from unitree_rl_lab.tasks.perceptive_sonic.mdp import perceptive_rewards as pr


class BehaviorObserver:
    def __init__(self, env, cmd, quotas, dt):
        self.env = env
        self.cmd = cmd
        names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.asset = cmd.robot
        self.sensor = env.scene.sensors["contact_forces"]
        # Resolve by NAME independently: robot, sensor and motion use different orders.
        self.asset_ids = [list(self.asset.body_names).index(n) for n in names]
        self.contact_ids = [list(self.sensor.body_names).index(n) for n in names]
        self.motion_ids = [list(cmd.cfg.body_names).index(n) for n in names]
        self.other_contact_ids = [i for i in range(len(self.sensor.body_names)) if i not in self.contact_ids]
        if int(cmd.num_future_frames) < PROTOCOL["future_frames"]:
            raise ValueError("Behavior diagnostics require at least four future reference frames")
        future_dt = float(cmd.cfg.dt_future_ref_frames)
        self.acc = BehaviorAccumulator(env.num_envs, cmd.device, dt, quotas.float() * dt, future_dt)
        # A private read-only mesh query; does not publish reward diagnostics or
        # depend on optional edge-guard / foot-scanner sensors.
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.terrain_height_query import make_height_query_for_env
        self.height_query = make_height_query_for_env(env, preserve_misses=True)
        self.offset = torch.tensor(PROTOCOL["sole_offset_m"], device=cmd.device)
        x, y = torch.meshgrid(torch.tensor([-.08, 0., .08], device=cmd.device),
                              torch.tensor([-.04, 0., .04], device=cmd.device), indexing="ij")
        self.patch = torch.stack((x.flatten(), y.flatten(), torch.zeros(9, device=cmd.device)), -1)

    @torch.no_grad()
    def observe(self, active, time_s, seed=False):
        cmd, asset = self.cmd, self.asset
        n = self.env.num_envs
        pos = asset.data.body_pos_w[:, self.asset_ids]
        quat = asset.data.body_quat_w[:, self.asset_ids]
        offset_w = quat_apply(quat, self.offset.expand(n, 2, 3))
        sole = pos + offset_w
        # Velocity at the sole point, including the rigid body's angular term.
        velocity = asset.data.body_lin_vel_w[:, self.asset_ids] + torch.cross(
            asset.data.body_ang_vel_w[:, self.asset_ids], offset_w, dim=-1)
        patch = sole[:, :, None] + quat_apply(quat[:, :, None].expand(-1, -1, 9, -1),
                                            self.patch[None, None].expand(n, 2, -1, -1))
        future = cmd.body_pos_w_multi_future.view(n, cmd.num_future_frames, cmd.num_bodies, 3)
        future = future[:, :PROTOCOL["future_frames"], self.motion_ids]
        relative_xy = future[..., :2] - cmd.anchor_pos_w[:, None, None, :2]
        yaw = pr._yaw_from_quat_wxyz(cmd.robot_anchor_quat_w) - pr._yaw_from_quat_wxyz(cmd.anchor_quat_w)
        path_xy = pr._rotate_xy(relative_xy, yaw[:, None, None]) + cmd.robot_anchor_pos_w[:, None, None, :2]
        path_xy = path_xy.permute(0, 2, 1, 3)  # N, left/right, future frame, XY
        xy = torch.cat((patch[..., :2], path_xy), dim=2)
        heights = self.height_query.sample_heights(xy.reshape(-1, 2)).reshape(n, 2, -1)
        patch_h, future_h = heights[..., :9], heights[..., 9:]
        finite_patch = torch.isfinite(patch_h).all(-1)
        support = ((patch[..., 2] - patch_h).abs() < PROTOCOL["support_height_tolerance_m"]).float().mean(-1)
        support = torch.where(finite_patch, support, float("nan"))
        max_h, index = future_h.max(-1)
        candidate_xy = path_xy.gather(2, index[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        candidate = torch.cat((candidate_xy, max_h[..., None]), -1)
        rise = max_h - patch_h[..., 4]  # terrain directly below the sole center
        rise = torch.where(torch.isfinite(future_h).all(-1), rise, float("nan"))
        up = torch.zeros(n, 3, device=cmd.device)
        up[:, 2] = 1.
        body_up = quat_apply(asset.data.root_quat_w, up)
        tilt = torch.rad2deg(torch.acos(body_up[:, 2].clamp(-1., 1.)))
        force_all = self.sensor.data.net_forces_w
        if self.other_contact_ids:
            other = force_all[:, self.other_contact_ids]
            nonfoot = (other.norm(dim=-1) > PROTOCOL["contact_force_n"]).any(-1).float()
            nonfoot = torch.where(torch.isfinite(other).all(dim=(1, 2)), nonfoot, float("nan"))
        else:
            raise ValueError("Behavior diagnostics require full-body contact forces, not a feet-only sensor")
        self.acc.observe(
            time_s=time_s, active=active, sole=sole, foot_velocity=velocity,
            forces=force_all[:, self.contact_ids], candidate=candidate, obstacle_rise=rise,
            support=support, tilt_deg=tilt, nonfoot_contact=nonfoot,
            root_speed=asset.data.root_lin_vel_w[:, :2].norm(dim=-1),
            reference_speed=cmd.anchor_lin_vel_w[:, :2].norm(dim=-1), seed=seed,
        )
