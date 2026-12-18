"""Independent CPU check of TriView-RSSM G1 dynamics. No optimizer or Isaac app.

Compare the frozen-wrench baseline, contact adjoint and optionally the
initialized full model. No recorded forces or velocities are fed to the model.
"""
import argparse
import json
import re
import sys
from types import SimpleNamespace as NS
from pathlib import Path

import mujoco as mj
import numpy as np
import warp as wp
import torch
from torch.nn.functional import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'rsl_rl'), str(ROOT/'source/unitree_rl_lab')]
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER, is_leg_joint
from rsl_rl.world_model_teacher.kinematics import DifferentiableKinematics
from rsl_rl.world_model_teacher.rotations import mat_to_quat, quat_to_mat, so3_exp
from rsl_rl.triview_rssm.mechanics import ArticulatedStep, AppliedContact, MeshFrame, generalized_contact, switch_risk
from unitree_rl_lab.tasks.perceptive_sonic.triview_mesh import MeshQueries
from unitree_rl_lab.tasks.perceptive_sonic.grounded_teacher_rewards import _foot_capsule_samples
from rsl_rl.world_model_teacher.state import PhysicalState

DEFAULT = ".cache/world_model_native_scene/current_g1_usd/asset_manifest.json"


def robot(manifest):
    asset = json.loads(Path(manifest).read_text())
    xml = Path(asset['mjcf']).read_text().replace(
        '<worldbody>', '<worldbody><geom type="plane" size="3 3 .1"/>', 1)
    m = mj.MjModel.from_xml_string(xml)
    if (m.nv, m.nbody) != (35, 31):
        raise ValueError("Expected the fixed-link merged G1 with free pelvis")
    m.opt.timestep = .005
    m.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_LIMIT
    # Standardized gains isolate integration from different actuator models.
    m.dof_damping[6:] = 1.
    m.dof_armature[6:] = .02
    mj.mj_setConst(m, mj.MjData(m))
    names = tuple(m.body(i).name for i in range(1, m.nbody))
    kin = DifferentiableKinematics(asset['urdf'], G1_29DOF_JOINT_ORDER, names)
    dof = np.array([m.joint(name).dofadr[0] for name in kin.joint_names])
    orientation = quat_to_mat(torch.Tensor(m.body_iquat[1:]))
    inertia = orientation @ torch.diag_embed(torch.Tensor(m.body_inertia[1:])) @ orientation.mT
    solver = ArticulatedStep(kin, torch.Tensor(m.body_mass[1:]), inertia,
                             kp=torch.full((29,), 40.), kd=torch.ones(29),
                             armature=torch.Tensor(m.dof_armature[dof]), effort=torch.full((29,), 100.))
    return m, kin, dof, solver, torch.Tensor(m.body_ipos[1:])


def coefficients(m, kin, dof, solver, com, n=8):
    d = mj.MjData(m)
    state = PhysicalState(torch.tensor([[0., 0., 1.5]]).repeat(n, 1),
                          so3_exp(.5*torch.randn(n, 3)), torch.randn(n, 3), torch.randn(n, 3),
                          .17*torch.randn(n, 29), 2.*torch.randn(n, 29))
    bodies, frames = kin.bodies_and_contact(state, com.expand(n, -1, -1))
    mass, bias = solver.coefficients(state, bodies, frames, com)
    ft = torch.randn(n, 2, 1, 3)*100.
    torque = torch.randn(n, 2, 1, 3)*8.
    load = AppliedContact(ft, torque, ft, None, None)
    wrench = generalized_contact(state, frames, load, solver.foot_mask)
    err = []
    for i in range(n):
        R = state.rotation[i].numpy()
        # MuJoCo's freejoint angular velocity and torques use local axes.
        transform = np.zeros((35, 35))
        transform[:3, :3] = np.eye(3)
        transform[3:6, 3:6] = R.T
        transform[dof, 6+np.arange(29)] = 1.
        d.qpos[:3] = state.position[i]
        d.qpos[3:7] = mat_to_quat(state.rotation[i])
        d.qpos[dof+1] = state.joint_position[i]
        d.qvel[:] = transform @ torch.cat([state[j][i] for j in (2, 3, 5)]).numpy()
        mj.mj_forward(m, d)
        full = np.empty_like(transform)
        try:
            mj.mj_fullM(m, d, full)
        except TypeError:
            mj.mj_fullM(m, full, d.qM)
        ref = np.zeros(35)
        for foot, side in enumerate(("left", "right")):
            mj.mj_applyFT(m, d, ft[i, foot, 0].double().numpy(), torque[i, foot, 0].double().numpy(),
                          frames.position[i, foot].double().numpy(), m.body(f"{side}_ankle_roll_link").id, ref)
        err.append([np.abs(mass[i].numpy() - transform.T @ full @ transform).max(),
                    np.abs(bias[i].numpy() + transform.T @ d.qfrc_bias).max(),
                    np.abs(wrench[i, 0].numpy() - transform.T @ ref).max()])
    return dict(zip(("mass_max_abs", "bias_max_abs", "wrench_max_abs"), np.max(err, axis=0).tolist()))


def plane(manifest):
    wp.init()
    points = wp.array([[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]], dtype=wp.vec3, device='cpu')
    indices = wp.array([0, 1, 2], dtype=wp.int32, device='cpu')
    mesh = MeshQueries(wp.Mesh(points=points, indices=indices))
    samples = _foot_capsule_samples(json.loads(Path(manifest).read_text())['urdf'], 'cpu')
    return lambda frames: mesh.contacts(frames, *samples)


def directional(m, kin, dof, solver, com, terrain, gap, directions, eps=1.e-3,
                *, bend=0., pitch=0., roll=0., slide=0., network=None):
    d = mj.MjData(m)
    neutral = np.zeros(29)
    for side in ('left', 'right'):
        for joint, angle in [('hip_pitch', -bend), ('knee', 2*bend),
                             ('ankle_pitch', pitch-bend), ('ankle_roll', roll)]:
            neutral[kin.joint_names.index(f'{side}_{joint}_joint')] = angle
    d.qpos[dof+1] = neutral
    d.qpos[2] = 1.
    mj.mj_forward(m, d)
    feet = [m.body(side+'_ankle_roll_link').id for side in ('left', 'right')]
    geom = np.isin(m.geom_bodyid, feet) & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
    bottom = (d.geom_xpos[geom, 2] - m.geom_size[geom, 0]
              - np.abs(d.geom_xmat[geom, 8])*m.geom_size[geom, 1]).min()
    height = 1.-bottom+gap
    state = PhysicalState(torch.tensor([[0., 0., height]], dtype=torch.float32),
                          torch.eye(3)[None], torch.tensor([[slide, 0., 0.]]), torch.zeros(1, 3),
                          torch.Tensor(neutral)[None], torch.zeros(1, 29))
    bodies, frames = kin.bodies_and_contact(state, com[None])
    frame = MeshFrame(frames, bodies, terrain(frames), None)
    zero = torch.zeros(1, 2, 4, 3)
    load = AppliedContact(zero, zero, zero, None, None)

    def predict(target, proxy):
        if network is None:
            p = solver(state, frame, com, state.joint_position+target, load, torch.zeros(1, 35),
                       adjoint_friction=torch.ones(1) if proxy else None)
        else:
            model, task, xi, scale = network
            nominal = (state.joint_position-task.physics.default_position)/scale
            p = model(model.sensor.initial(nominal), state, nominal, nominal+target, xi, frame, task,
                      actor=proxy).state
        return torch.cat([p[j] for j in (2, 3, 5)], -1)

    def simulate(target):
        mj.mj_resetData(m, d)
        d.qpos[2] = height
        if network is not None:
            target = network[3].numpy()*target
        d.qvel[0] = slide
        d.qpos[dof+1] = neutral
        count = []
        for _ in range(4):
            d.qfrc_applied[dof] = solver.kp.numpy()*(neutral+target-d.qpos[dof+1])
            mj.mj_step(m, d)
            count.append(d.ncon)
        R = np.empty(9)
        mj.mju_quat2Mat(R, d.qpos[3:7])
        v = np.r_[d.qvel[:3], R.reshape(3, 3) @ d.qvel[3:6], d.qvel[dof]]
        return torch.tensor(v), tuple(count)

    fd, changes = [], 0
    for direction in directions.double().numpy():
        plus, a = simulate(eps*direction)
        minus, b = simulate(-eps*direction)
        changes += int(a != b)
        fd.append((plus-minus)/(2*eps))
    fd = torch.stack(fd)
    result = dict(gap_m=gap, contacts=simulate(0.)[1], changed_counts=changes, eps=eps, directions=len(fd),
                  switch_guard=bool(switch_risk(frame.contacts)))
    target = torch.zeros(1, 29)
    torch.testing.assert_close(predict(target, False), predict(target, True), atol=0., rtol=0.)
    for mode, proxy in [('direct', False), ('projected', True)]:
        jac = torch.autograd.functional.jacobian(
            lambda u: predict(u, proxy), target, vectorize=True).reshape(35, 29)
        estimate = (directions @ jac.T).double()
        result[mode] = {}
        for name, section in (('all', slice(None)), ('base', slice(0, 6)), ('joints', slice(6, None))):
            x, y = fd[:, section], estimate[:, section]
            result[mode][name] = dict(cos=float(cosine_similarity(x, y).mean()), rel=float((x-y).norm()/x.norm()))
    return result


def audit(manifest, native=False):
    torch.manual_seed(314)
    args = robot(manifest)
    if native:
        from scripts.perceptive_sonic.audit_triview_replay import motor_constants
        from unitree_rl_lab.tasks.perceptive_sonic.world_model_native_scene import original_sonic_robot_cfg
        m, kin, dof, solver, _ = args
        cfg, _ = original_sonic_robot_cfg(Path('.local/dependencies/GEAR_SONIC'), Path(manifest).parent.parent)
        data = motor_constants(cfg, kin.joint_names)
        solver.kp.copy_(data['joint_stiffness'])
        solver.kd.copy_(data['joint_damping'])
        solver.armature.copy_(data['joint_armature'])
        solver.effort.copy_(data['joint_effort_limits'])
        m.dof_armature[dof] = solver.armature.numpy()
        m.dof_damping[dof] = solver.kd.numpy()
        mj.mj_setConst(m, mj.MjData(m))
    checks = coefficients(*args)
    terrain = plane(manifest)
    def directions():
        x = torch.randn(24, 29)
        x[:, [not is_leg_joint(name) for name in G1_29DOF_JOINT_ORDER]] = 0.
        return torch.nn.functional.normalize(x, dim=1)
    ds = directions()
    cases = {name: directional(*args, terrain, gap, ds) for name, gap in
             [('flight', .1), ('switch', .0014715), ('onset', .00075), ('stance', -.001)]}
    for name, pose in [('bent', dict(bend=.35)), ('toe', dict(bend=.24, pitch=.08)),
                       ('heel', dict(bend=.45, pitch=-.1)), ('edge', dict(bend=.35, roll=.1)),
                       ('slide', dict(bend=.35, slide=.5))]:
        cases[name] = directional(*args, terrain, -.001, directions(), **pose)
    result = dict(gains='sonic_model12' if native else 'standard', checks=checks, frozen_wrench=cases)
    if native:
        from rsl_rl.triview_rssm.model import RSSMConfig, ContactRSSM
        from rsl_rl.world_model_teacher.compact_contract import ReferencePhysics
        default = torch.tensor([sum(v for p, v in cfg.init_state.joint_pos.items() if re.fullmatch(p, key))
                                for key in kin.joint_names])
        physics = ReferencePhysics(default, torch.zeros_like(default), solver.mass, args[-1],
                                   torch.zeros(29, 2), kin.body_names.index('torso_link'))
        scale = .25*solver.effort/solver.kp
        task = NS(physics=physics, contact_friction=physics.contact_friction,
                  actuator_target=lambda a, xi: physics.defaults(xi)[:, 0]+a*scale)
        xi = torch.zeros(1, 33)
        xi[:, 0] = 1.
        model = ContactRSSM(RSSMConfig(physical_sensor_dim=38), solver).eval().requires_grad_(False)
        network = (model, task, xi, scale)
        initialized = {}
        for name, gap, pose in [('flight', .1, {}), ('stance', -.001, {}), ('switch', .0014715, {}),
                                 ('bent', -.001, dict(bend=.35)), ('toe', -.001, dict(pitch=.08, bend=.24)),
                                 ('heel', -.001, dict(pitch=-.10, bend=.45)),
                                 ('edge', -.001, dict(roll=.10, bend=.35)), ('slide', -.001, dict(slide=.5, bend=.35))]:
            initialized[name] = directional(*args, terrain, gap, ds, network=network, **pose)
        result['initialized_normalized_actions'] = initialized
    if (max(checks.values()) > .002 or max(cases["flight"]["contacts"]) or
            cases["flight"]["direct"]["all"]["rel"] > .005 or not max(cases["stance"]["contacts"])):
        raise RuntimeError(f"G1 dynamics validation failed: {result}")
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=DEFAULT)
    parser.add_argument('--native', action='store_true', help='Use the original SONIC PD gains and armatures')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.manifest, args.native), indent=2, allow_nan=False)
    print(result)
    if args.report:
        args.report.write_text(result+'\n')
