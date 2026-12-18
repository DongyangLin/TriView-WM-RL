"""Rebranch Newton from actual states. Focus on scarce, thresholded foot events."""

import torch

from rsl_rl.world_model_teacher.reference_context import seed_fields
from rsl_rl.world_model_teacher.state import unflatten_state
from rsl_rl.world_model_teacher.kinematics import BodyState
from rsl_rl.world_model_teacher.rotations import quat_to_mat
from rsl_rl.triview_rssm.mechanics import guard_transition, switch_risk
from scripts.perceptive_sonic.audit_triview_fd import TERMS


@torch.no_grad()
def restore(runner, raw):
    env = runner.env
    scene = env.native_scene
    robot = scene['robot']
    ids = torch.arange(env.num_envs, device=env.device)
    pose = torch.cat((raw[:, :3], raw[:, 4:7], raw[:, 3:4]), -1)
    scene.reset(env_ids=ids)
    robot.write_joint_position_to_sim_index(position=raw[:, 13:42].contiguous(), env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=raw[:, 42:].contiguous(), env_ids=ids)
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=raw[:, 7:13].contiguous(), env_ids=ids)
    scene.write_data_to_sim()
    env.sim.forward()
    scene.update(0.0)
    data = env.scene['robot'].data
    measured = torch.cat(
        (
            data.root_pos_w,
            data.body_link_lin_vel_w[:, runner.adapter.pelvis_id],
            data.body_link_ang_vel_w[:, runner.adapter.pelvis_id],
            data.joint_pos,
            data.joint_vel,
        ),
        -1,
    )
    target = torch.cat((raw[:, :3], raw[:, 7:]), -1)
    torch.testing.assert_close(measured, target, atol=2.0e-4, rtol=1.0e-5)
    torch.testing.assert_close(quat_to_mat(data.root_quat_w), quat_to_mat(raw[:, 3:7]), atol=2.0e-5, rtol=1.0e-5)


@torch.no_grad()
def simulate(runner, raw, xi, action):
    restore(runner, raw)
    return advance(runner, xi, action)


@torch.no_grad()
def advance(runner, xi, action, *, record=None):
    env = runner.env
    scene = env.native_scene
    robot = scene["robot"]
    robot.set_joint_position_target_index(target=runner.task.actuator_target(action, xi))
    contact = scene.sensors['contact_forces']
    for i in range(env.decimation):
        scene.write_data_to_sim()
        env.sim.step(render=False)
        scene.update(env.physics_dt)
        _ = contact.data
        if record is not None:
            env.wrench_recorder.record(i)
            record(i)
    return env.scene.sensors['contact_forces'].data.net_forces_w[:, runner.adapter.foot_sensor_ids].clone()


def scores(force, ratio, minimum):
    xy = force[..., :2].norm(dim=-1)
    margin = xy - ratio * force[..., 2].abs()
    hit = (margin > 0.0) & (xy > minimum)
    soft = torch.sigmoid(margin / 5.0) * torch.sigmoid((xy - minimum) / 5.0)
    return -torch.stack((hit.float(), soft, xy), -1).sum(1)


@torch.no_grad()
def observed(runner, force, context):
    # Only clearance and stance are selected from the terrain call. Neither
    # depends on the touchdown timers. Slip/stumble use the native Teacher terms.
    env = runner.env
    data = env.scene['robot'].data
    bodies = BodyState(
        data.body_link_pos_w, quat_to_mat(data.body_link_quat_w), data.body_lin_vel_w, data.body_ang_vel_w
    )
    from types import SimpleNamespace

    state = SimpleNamespace(position=data.root_pos_w, rotation=quat_to_mat(data.root_quat_w))
    terrain = runner.task.grounded_terrain(
        state, bodies, runner.layout.context(context), force, force.new_zeros(len(force), 2, 4)
    )

    def reward(name):
        term = env.reward_manager.get_term_cfg(name)
        return term.func(env, **term.params) * (term.weight * env.step_dt)

    return torch.stack((reward('foot_slip'), terrain[:, 2], reward('foot_stumble'), terrain[:, 0]), -1)


def impact_fd(runner, args):
    from scripts.perceptive_sonic.audit_triview_wrench import dataset

    read = lambda path: torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    saved, source = read(args.collect_contact_labels), read(args.fd_baseline)
    if source['scene_fingerprint'] != runner.metadata['scene_fingerprint'] or source['checkpoint'] != str(
        args.collect_contact_labels
    ):
        raise ValueError('Require the original terrain, controller and environment numbering')
    runner.env.load_training_state_dict(saved['runner_state']['environment'])
    model, task = runner.model, runner.task
    model.load_state_dict(saved['modules']['world_model'])
    model.requires_grad_(False).eval()
    replay = dataset(source, 'cpu')
    d = replay.data
    lanes = torch.arange(runner.env.num_envs)
    fixed = runner.adapter.physics_reader.read()
    hits = d['reward_components'][..., task.analytic_names.index('foot_stumble')] < 0.0
    if args.fd_probe == "preimpact":
        return preimpact_fd(runner, replay, source, hits, fixed)
    torch.manual_seed(710)
    # Enrich two cohorts. Event negatives are sampled without replacement.
    starts = []
    for positive in (True, False):
        mask = d['valid'] & (hits == positive)
        priority = torch.rand(mask.shape).masked_fill(~mask, -1.0)
        values, order = priority.topk(12 if positive else 3, dim=0)
        starts.extend(zip(order, values >= 0))
    indices = [task.analytic_names.index(k) for k in TERMS]
    rows = []
    for i, (start, valid) in enumerate(starts):
        batch = replay.dynamics_windows(start, lanes, 1, runner.device)
        xi = batch.physics[:, 0]
        torch.testing.assert_close(xi[:, [0, 30, 31, 32]], fixed[:, [0, 30, 31, 32]], rtol=0.0, atol=1.0e-6)
        raw = d['state'][start, lanes].to(runner.device)
        state = unflatten_state(raw)
        action = batch.action[:, 0].detach().clone().requires_grad_()
        terrain = seed_fields(task.layout, batch.context)['terrain'][:, 0]
        ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
        prev = task.layout.memory(batch.memory)['previous_action'][:, 0]
        frame = task.mesh_frame(state, xi)
        out = model(model.start_memory(batch), state, prev, action, xi, frame, task, actor=True)
        pred = scores(model.foot_forces(out), ratio, minimum)
        (grad,) = torch.autograd.grad(pred[:, 1].sum(), action, retain_graph=True)
        context = runner.replay.context_resolver(
            d['reference_id'][start, lanes], d['reference_origin'][start, lanes], d['context'][start, lanes]
        )
        risk = switch_risk(frame.contacts, model.solver.dt)
        out = out._replace(state=guard_transition(out.state, risk))
        reward = task.step(
            model,
            out,
            context,
            batch.memory[:, 0],
            xi,
            action,
            batch.control[:, 0],
            source_rotation=state.rotation,
        )
        derivatives = torch.stack(
            [
                torch.autograd.grad(reward.analytic_components[:, j].sum(), action, retain_graph=True)[0]
                for j in indices
            ],
            1,
        )
        factor = task.physics_rewards.terms[2].weight * task.physics_rewards.step_dt
        torch.testing.assert_close(derivatives[:, 2], -factor * grad, rtol=1.0e-3, atol=1.0e-5)
        if not grad.isfinite().all():
            raise FloatingPointError('Nonfinite impact derivative')
        nominal = action.detach()

        def run(a):
            force = simulate(runner, raw, xi, a)
            return torch.cat((scores(force, ratio, minimum), observed(runner, force, context)), -1)

        def pair(v, eps):
            return torch.stack((run(nominal + eps * v), run(nominal - eps * v)), 1)

        random = torch.nn.functional.normalize(torch.randn_like(grad), dim=-1)
        ascent = torch.nn.functional.normalize(grad, dim=-1, eps=1.0e-8)
        row = dict(
            valid=valid.to(runner.device) & frame.valid,
            original=hits[start, lanes],
            time=start,
            terrain=terrain,
            model=pred.detach(),
            norm=grad.norm(dim=-1),
            projection=(grad * random).sum(-1),
            null=pair(grad, 0.0),
            random=pair(random, 0.06),
            small=pair(ascent, 0.02),
            ascent=pair(ascent, 0.06),
        )
        row.update(
            switch=risk,
            true_terms=d['reward_components'][start, lanes][:, indices],
            term_projection=(derivatives * random[:, None]).sum(-1),
            term_norm=derivatives.norm(dim=-1),
        )
        for j, name in enumerate(TERMS):
            direct = torch.nn.functional.normalize(derivatives[:, j], dim=-1, eps=1.0e-8)
            row[name] = row['ascent'] if j == 2 else pair(direct, 0.06)
        rows.append({k: v.cpu() for k, v in row.items()})
        print('[impact]', i, int(valid.sum()), float(row['null'][:, 0, 0].mean()), flush=True)
    torch.save({k: torch.stack([r[k] for r in rows]) for k in rows[0]}, runner.run_dir / 'impact.pt')


def preimpact_fd(runner, replay, source, hits, fixed):
    """Branch 1 or 2 frames before a recorded impact. Hold subsequent controls fixed."""
    from rsl_rl.triview_rssm.refinement import preimpact_risk

    model, task, d = runner.model, runner.task, replay.data
    torch.manual_seed(718)
    force = d['wrench'][..., -1, 6:]
    hit = force[..., :2].norm(dim=-1) > (force[..., 2].abs() * source['ratio']).clamp_min(source['minimum'])
    dominant = d['wrench_by_source'][..., -1, :, 6:8].norm(dim=-1).argmax(-1)
    terrain_hit = (hit & (dominant == 0)).any(-1)
    lanes = torch.arange(runner.env.num_envs)
    rows = []
    for lead in (1, 2):
        active = ~hits[:-lead] & hits[lead:] & d['valid'][lead:]
        for k in range(lead):
            idx = slice(k, len(hits) - lead + k)
            active &= ~hits[idx] & d['valid'][idx] & d['continuation'][idx]
        # Never sample fallback indices outside replay. Padding is excluded from metrics.
        values, order = torch.rand(active.shape).masked_fill(~active, -1.0).topk(16, dim=0)
        for start, valid in zip(order, values >= 0):
            if not valid.any():
                break
            batch = replay.dynamics_windows(start, lanes, 1, runner.device)
            xi = batch.physics[:, 0]
            torch.testing.assert_close(xi[:, [0, 30, 31, 32]], fixed[:, [0, 30, 31, 32]], atol=1.0e-6, rtol=0.0)
            raw = d['state'][start, lanes].to(runner.device)
            state = unflatten_state(raw)
            action = batch.action[:, 0].detach().clone().requires_grad_()
            prev = task.layout.memory(batch.memory)['previous_action'][:, 0]
            frame = task.mesh_frame(state, xi)
            switch = switch_risk(frame.contacts, model.solver.dt)
            out = model(model.start_memory(batch), state, prev, action, xi, frame, task, actor=True)
            future = task.mesh_frame(guard_transition(out.state, switch), xi)
            early = -preimpact_risk(future.contacts, model.solver.dt)
            terrain = seed_fields(task.layout, batch.context)['terrain'][:, 0]
            ratio, minimum = task.physics_rewards.stumble_thresholds(terrain)
            old = scores(model.foot_forces(out), ratio, minimum)[:, 1]
            grad = torch.autograd.grad(early.sum(), action, retain_graph=True)[0]
            legacy = torch.autograd.grad(old.sum(), action)[0]
            if not (grad.isfinite().all() and legacy.isfinite().all()):
                raise FloatingPointError("Nonfinite preimpact gradient")
            later = [d['action'][start + k, lanes].to(runner.device) for k in range(1, lead + 1)]

            def run(shift):
                first = simulate(runner, raw, xi, action.detach() + shift)
                measures = [scores(first, ratio, minimum)]
                for a in later:
                    measures.append(scores(advance(runner, xi, a), ratio, minimum))
                return torch.stack(measures).sum(0)

            def pair(direction):
                shift = 0.06 * torch.nn.functional.normalize(direction, dim=-1, eps=1.0e-8)
                return torch.stack((run(shift), run(-shift)), 1)

            row = dict(
                valid=valid.to(xi.device) & frame.valid & future.valid,
                terrain=terrain_hit[start + lead, lanes],
                lead=torch.full_like(start, lead),
                time=start,
                switch=switch,
                risk=-early.detach(),
                norm=grad.norm(dim=-1),
                legacy_norm=legacy.norm(dim=-1),
                null=pair(torch.zeros_like(grad)),
                random=pair(torch.randn_like(grad)),
                legacy=pair(legacy),
                early=pair(grad),
            )
            rows.append({k: v.cpu() for k, v in row.items()})
            print("[preimpact]", lead, int(valid.sum()), flush=True)
    torch.save({k: torch.stack([r[k] for r in rows]) for k in rows[0]}, runner.run_dir / 'preimpact.pt')
