# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Native tensor/API adaptation of tracking_z.py Teacher initialization.

References: _reload_robot_rsi_state_from_starts, _update_rsi_xy_anchor,
_rebase_robot_root_xy_to_env_origin, snap_command_root_z_to_terrain and
_reseed_default_pose_for_zero_dof_carriers. No SuperMimic reset recipe.
"""

import json

import numpy as np
import torch

from .world_model_spawn import rebase_rsi_xy, reference_root_z, standing_root_z


class NativeTeacherMeshQuery:
    """Same live-triangle ray query/defaults as mdp.terrain_height_query.

    Isaac3 native RayCaster no longer publishes the old RayCaster.meshes cache;
    construct that query mesh from the ACTUAL imported USD terrain, never from
    a regenerated height field or a torso/foot scan approximation.
    """

    live_mesh_backed = True

    def __init__(self, scene, *, preserve_misses=False):
        import warp as wp
        from pxr import Usd, UsdGeom
        from isaaclab.sim.utils.stage import get_current_stage
        self.scene = scene
        self.preserve_misses = preserve_misses
        stage = get_current_stage()
        prim = stage.GetPrimAtPath(scene.terrain.terrain_prim_paths[0])
        meshes = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
        if len(meshes) != 1:
            raise RuntimeError("Teacher spawn query expects one actual terrain triangle mesh")
        self.mesh_prim_path = str(meshes[0].GetPath())
        mesh = UsdGeom.Mesh(meshes[0])
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(meshes[0]))
        vertices = vertices @ transform[:3, :3] + transform[3, :3]
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError("Terrain mesh must be triangulated")
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            indices = indices.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        self._mesh = wp.Mesh(points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device=scene.device),
                             indices=wp.array(indices, dtype=wp.int32, device=scene.device))

    def sample_heights(self, xy):
        from isaaclab.utils.warp import raycast_mesh
        shape = xy.shape[:-1]
        flat = xy.reshape(-1, 2).float()
        z0 = float(self.scene.env_origins[:, 2].mean())
        start = flat.new_zeros(flat.shape[0], 3)
        start[:, :2], start[:, 2] = flat, z0+2.5
        direction = torch.zeros_like(start)
        direction[:, 2] = -1.
        hit = raycast_mesh(start.unsqueeze(0), direction.unsqueeze(0), mesh=self._mesh, max_dist=8.)[0][0, :, 2]
        # Preserve Teacher's fallback semantics, record misses for validation.
        self.last_finite = torch.isfinite(hit)
        fallback = float("nan") if self.preserve_misses else z0
        return torch.where(self.last_finite, hit, hit.new_full(hit.shape, fallback)).to(xy).reshape(shape)


@torch.no_grad()
def initialize_from_teacher_fixture(scene, sim, fixture_path, *, env_ids=None, height_query=None, sample=None):
    """Apply tracking_z RSI geometry using fixture frames or live sampled rows.

    Live reset noise is applied before XY rebase and original mesh Z snapping.
    Sampling identity, reference caches and termination resets belong to env.
    """
    data = np.load(fixture_path, allow_pickle=False) if sample is None else sample
    robot = scene["robot"]
    total_envs, device = robot.data.joint_pos.torch.shape[0], scene.device
    ids = torch.arange(total_envs, device=device) if env_ids is None else torch.as_tensor(env_ids, device=device, dtype=torch.long)
    n = ids.numel()
    if n == 0:
        raise ValueError("RSI initialization requires at least one selected env")
    origins = scene.env_origins[ids]
    select = ids % data["joint_position"].shape[0] if sample is None else torch.arange(n, device=device)
    get = lambda key: torch.as_tensor(data[key], device=device, dtype=torch.float32)[select]
    names = data["body_names"].tolist() if sample is None else list(data["body_names"])
    joint_names = data["joint_names"].tolist() if sample is None else list(data["joint_names"])
    order = [joint_names.index(name) for name in robot.joint_names]
    anchor = names.index("pelvis")
    foot_indices = [names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    reference_position = get("body_position")
    q_wxyz = get("body_quaternion")[:, anchor]
    pose = torch.cat((reference_position[:, anchor]+origins, q_wxyz[:, 1:], q_wxyz[:, :1]), -1)
    velocity = torch.cat((get("body_linear_velocity")[:, anchor], get("body_angular_velocity")[:, anchor]), -1)
    limits = robot.data.soft_joint_pos_limits.torch[ids]
    joint_q = get("joint_position")[:, order].clone()
    joint_qd = get("joint_velocity")[:, order]
    noise = sample.get("noise_cfg") if sample is not None else None
    expected_xy = origins[:, :2]
    if noise is not None:
        from .teacher_legacy_math import quat_from_euler_xyz, quat_mul
        def uniform(ranges, width):
            bounds = pose.new_tensor(ranges)
            return torch.rand(n, width, device=device)*(bounds[:, 1]-bounds[:, 0])+bounds[:, 0]
        keys = ("x", "y", "z", "roll", "pitch", "yaw")
        delta = uniform([noise["pose_range"].get(key, (0., 0.)) for key in keys], 6)
        pose[:, :3] += delta[:, :3]
        expected_xy = expected_xy+delta[:, :2]
        rotation = quat_from_euler_xyz(delta[:, 3], delta[:, 4], delta[:, 5])
        q_wxyz = quat_mul(rotation, q_wxyz)
        pose[:, 3:7] = torch.cat((q_wxyz[:, 1:], q_wxyz[:, :1]), -1)
        velocity += uniform([noise["velocity_range"].get(key, (0., 0.)) for key in keys], 6)
        lo, hi = noise["joint_position_range"]
        joint_q += torch.rand_like(joint_q)*(hi-lo)+lo
        lo, hi = noise["joint_velocity_range"]
        joint_qd = joint_qd+torch.rand_like(joint_qd)*(hi-lo)+lo
    joint_q = joint_q.clamp(limits[..., 0], limits[..., 1])
    scene.reset(env_ids=ids)
    robot.write_joint_position_to_sim_index(position=joint_q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_qd, env_ids=ids)
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    # Old write_root_state_to_sim stores link pose but COM velocity. Preserve
    # that convention instead of substituting a link-velocity write.
    robot.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
    scene.write_data_to_sim()
    sim.forward()
    rsi_anchor = reference_position[:, anchor, :2].clone()
    pose = robot.data.root_link_pose_w.torch[ids].clone()
    pose[:, :2] = rebase_rsi_xy(pose[:, :2], rsi_anchor, origins[:, :2])
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    scene.write_data_to_sim()
    sim.forward()
    query = height_query if height_query is not None else NativeTeacherMeshQuery(scene)
    mesh_z = query.sample_heights(pose[:, :2])
    root_query_finite = query.last_finite.clone()
    expected_z = reference_root_z(mesh_z, reference_position[:, anchor, 2], reference_position[:, foot_indices, 2])
    pose[:, 2] = expected_z
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    # Match the zero-DoF carrier branch separately; normal motion keeps q/qd.
    carrier = get("joint_position").abs().amax(-1) < 1e-5
    if carrier.any():
        local_ids = carrier.nonzero(as_tuple=True)[0]
        carrier_ids = ids[local_ids]
        joint_q[local_ids] = robot.data.default_joint_pos.torch[carrier_ids]
        joint_qd[local_ids] = 0.
        robot.write_joint_position_to_sim_index(position=joint_q[local_ids], env_ids=carrier_ids)
        robot.write_joint_velocity_to_sim_index(velocity=joint_qd[local_ids], env_ids=carrier_ids)
        scene.write_data_to_sim()
        sim.forward()
        foot_body_ids = [list(robot.body_names).index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        feet = robot.data.body_link_pos_w.torch[carrier_ids][:, foot_body_ids]
        heights = query.sample_heights(feet[..., :2].reshape(-1, 2)).reshape(carrier_ids.shape[0], 2).amax(-1)
        expected_z[local_ids] = standing_root_z(expected_z[local_ids], heights, feet[..., 2])
        pose[local_ids, 2] = expected_z[local_ids]
        robot.write_root_link_pose_to_sim_index(root_pose=pose[local_ids], env_ids=carrier_ids)
    scene.write_data_to_sim()
    sim.forward()
    scene.update(0.)
    actual_pose, actual_velocity = robot.data.root_link_pose_w.torch[ids], robot.data.root_com_vel_w.torch[ids]
    errors = {"xy_origin": float((actual_pose[:, :2]-expected_xy).abs().max()),
              "teacher_root_z": float((actual_pose[:, 2]-expected_z).abs().max()),
              "reference_joint_position": float((robot.data.joint_pos.torch[ids]-joint_q).abs().max()),
              "reference_joint_velocity": float((robot.data.joint_vel.torch[ids]-joint_qd).abs().max()),
              "reference_root_com_velocity": float((actual_velocity-velocity).abs().max())}
    assert max(errors.values()) < 1e-4, errors
    robot.set_joint_position_target_index(target=joint_q, env_ids=ids)
    return joint_q, actual_pose.clone(), {**({"motion_ids": sample["motion_ids"], "start_frames": sample["start_frames"]} if sample is not None else {}), "provider": json.loads(str(data["metadata"])) if sample is None else sample["metadata"], "errors": errors,
                                        "rsi_xy_anchor": rsi_anchor.tolist(), "root_query_finite": root_query_finite.tolist(),
                                        "zero_dof_carriers": int(carrier.sum()), "reset_noise": noise is not None,
                                        "path_sidecar_tcrs_hooks_ready": False}
