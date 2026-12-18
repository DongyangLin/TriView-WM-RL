"""Replay identical controls in a fresh Newton scene without policy or episode resets."""

from pathlib import Path
import torch
import warp as wp
from scripts.perceptive_sonic.audit_triview_impact_fd import restore, advance


@wp.kernel(enable_backward=False)
def _external(
    count: wp.array(dtype=int),
    a: wp.array(dtype=int),
    b: wp.array(dtype=int),
    load: wp.array(dtype=wp.spatial_vector),
    pos: wp.array(dtype=wp.vec3),
    world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    body: wp.array(dtype=int),
    origin: wp.array2d(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    step: int,
    result: wp.array4d(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    if a[i] < 0 or b[i] < 0:
        return
    for j in range(2):
        slot = ids[a[i] if j == 0 else b[i]]
        other = ids[b[i] if j == 0 else a[i]]
        if slot > 0 and other == 0:
            sign = 1.0 - float(j) * 2.0
            f = sign * wp.spatial_top(load[i])
            m = wp.cross(pos[i] - origin[world[i], body[geom[i][j]]], f) + sign * wp.spatial_bottom(load[i])
            for k in range(3):
                wp.atomic_add(result, world[i], slot - 1, step, k, f[k])
                wp.atomic_add(result, world[i], slot - 1, step, k + 3, m[k])


@torch.no_grad()
def replay_newton(runner, args):
    def read(p):
        return torch.load(p, weights_only=True, mmap=True, map_location='cpu')

    src, saved = read(args.fd_baseline), read(args.collect_contact_labels)
    if Path(src['checkpoint']).resolve() != args.collect_contact_labels.resolve():
        raise ValueError("Replay requires its original checkpoint")
    for k in ('scene_fingerprint', 'physics_constants_hash', 'num_envs'):
        if saved['metadata'][k] != runner.metadata[k]:
            raise ValueError(k)
    if 'bank' in src:
        return replay_alarms(runner, saved, src['bank'])
    # Cross-policy comparisons can collect with an independent scene snapshot.
    if src.get('scene_from') and Path(src['scene_from']).resolve() != args.collect_contact_labels.resolve():
        saved = read(src['scene_from'])
        for key in ('scene_fingerprint', 'physics_constants_hash', 'num_envs'):
            if saved['metadata'][key] != runner.metadata[key]:
                raise ValueError(f"Scene mismatch: {key}")
    if src['scene_fingerprint'] != runner.metadata['scene_fingerprint']:
        raise ValueError("Replay mesh mismatch")
    env = runner.env
    env.load_training_state_dict(saved['runner_state']['environment'])
    fixed = runner.adapter.physics_reader.read()
    d = src['replay']['data']
    terrain = env.native_scene.terrain
    report = dict(
        source=str(args.fd_baseline),
        mesh=src['scene_fingerprint'],
        origins=terrain.env_origins.cpu(),
        levels=terrain.terrain_levels.cpu(),
        types=terrain.terrain_types.cpu(),
        branches={},
    )
    rec = env.wrench_recorder
    report["links"] = rec.sources["object_bits"][1:]
    foot_ids = [report["links"].index(k) for k in rec.sources["feet"]]
    loads = fixed.new_zeros(env.num_envs, len(report['links']), 4, 6)

    def capture(i):
        if not i:
            loads.zero_()
        x = rec.inputs
        wp.launch(
            _external,
            dim=rec.capacity,
            inputs=[*x[:3], *x[4:10], rec.extra[0], i, wp.from_torch(loads)],
            stream=wp.stream_from_torch(torch.cuda.current_stream(loads.device)),
        )

    for start, length in [(0, 96), (0, 32), (80, 32), (160, 32), (240, 32), (320, 32)]:
        xi = d['physics'][start].to(fixed)
        # Joint offsets are replayed via the commanded joint targets.
        torch.testing.assert_close(xi[:, [0, 30, 31, 32]], fixed[:, [0, 30, 31, 32]], atol=1.0e-6, rtol=0.0)
        restore(runner, d['state'][start].to(fixed))
        rows = []
        for i in range(length):
            action = d['action'][start + i].to(fixed)
            advance(runner, xi, action, record=capture)
            data = env.scene['robot'].data
            row = dict(
                external=loads,
                root=data.body_link_pos_w[:, runner.adapter.pelvis_id],
                foot=data.body_link_pos_w[:, runner.adapter.foot_body_ids],
                velocity=data.body_link_lin_vel_w[:, runner.adapter.pelvis_id],
                terrain_force=env.wrench_recorder.by_source[..., 0, :3].mean(-2),
                normal=env.wrench_recorder.value[..., -1, 6:],
                joint_speed=data.joint_vel.abs().amax(-1),
                body_spin=data.body_ang_vel_w.norm(dim=-1).amax(-1),
            )
            rows.append({k: v.clone() for k, v in row.items()})
        x = {k: torch.stack([r[k] for r in rows]).cpu() for k in rows[0]}
        torch.testing.assert_close(
            x["external"][..., :3].mean(-2)[:, :, foot_ids], x["terrain_force"], atol=0.02, rtol=1.0e-5
        )
        report['branches'][f'{start}_{length}'] = x
        report['recorder'] = env.wrench_recorder.report()
        torch.save(report, runner.run_dir / 'physical.pt')
        print('[physics]', start, length, report['recorder'], flush=True)


@torch.no_grad()
def replay_alarms(runner, saved, bank):
    """Keep the original Newton lane, material and mass for every rejected sample."""
    env = runner.env
    env.load_training_state_dict(saved['runner_state']['environment'])
    fixed = runner.adapter.physics_reader.read()
    envs = bank['env']
    torch.testing.assert_close(
        bank['physics'][:, [0, 30, 31, 32]], fixed[envs][:, [0, 30, 31, 32]].cpu(), atol=1.0e-6, rtol=0.0
    )
    base = saved['replay']['data']['state'][0].to(fixed)
    groups = []
    for i, e in enumerate(envs.tolist()):
        group = next((g for g in groups if e not in g), None)
        if group is None:
            group = {}
            groups.append(group)
        group[e] = i
    out = torch.zeros(len(envs), 32, 4)

    def reward(name):
        term = env.reward_manager.get_term_cfg(name)
        return term.func(env, **term.params) * (term.weight * env.step_dt)

    for group in groups:
        lanes = list(group)
        ix = list(group.values())
        raw = base.clone()
        raw[lanes] = bank['start'][ix].to(fixed)
        xi = fixed.clone()
        xi[lanes] = bank['physics'][ix].to(fixed)
        restore(runner, raw)
        controls = fixed.new_zeros(32, len(base), 29)
        controls[:, lanes] = bank['actions'][ix].transpose(0, 1).to(fixed)
        series = []
        for action in controls:
            advance(runner, xi, action)
            data = env.scene['robot'].data
            series.append(
                torch.stack(
                    [
                        data.joint_vel.abs().amax(-1),
                        data.body_ang_vel_w.norm(dim=-1).amax(-1),
                        reward('joint_limit'),
                        reward('anti_shake_ang_vel'),
                    ],
                    -1,
                )[lanes]
            )
        out[ix] = torch.stack(series, 1).cpu()
    assert out.isfinite().all()
    torch.save(dict(newton=out, **bank), runner.run_dir / 'alarms.pt')
    print('[alarm replay]', len(envs), len(groups), out.abs().amax((0, 1)), flush=True)
