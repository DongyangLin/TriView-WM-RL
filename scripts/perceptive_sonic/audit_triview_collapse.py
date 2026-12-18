"""Read-only TriView checkpoint audit. Test local Actor gradients against finite residual rescaling."""
import argparse
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'rsl_rl'), str(ROOT/'source/unitree_rl_lab')]
from scripts.perceptive_sonic.audit_triview_chunk import observations
from scripts.perceptive_sonic.audit_triview_graph import (
    TeacherObservationNoise, teacher_f_training_contract,
    build, contexts, to_device, ValueCritic, CompactInputProvider, CompactStart,
    ImaginedUpdateConfig, _actor_rollout, configure_execution, unflatten_state,
)
from scripts.perceptive_sonic.audit_triview_wrench import dataset
from scripts.perceptive_sonic.export_triview import load_controller
from rsl_rl.triview_rssm.model import ContactRSSM, RSSMConfig
from rsl_rl.world_model_teacher.compact_trainer import valid_prefix_returns


@torch.no_grad()
def fixed_inputs(controller, source, batch):
    torch.manual_seed(20)
    inputs = observations(source, controller.sensor, batch)
    policy = controller.policy
    active = policy.feedback
    out = policy(*inputs)
    policy.set_feedback(False)
    proposal = policy(*inputs)
    policy.set_feedback(active)
    def rms(x):
        return float(x.square().mean().sqrt())
    return dict(rms=rms(out.residual), no_film=rms(proposal.residual),
                film_delta=rms(out.residual-proposal.residual),
                abs_p99=float(out.residual.abs().quantile(.99)), tail=rms(out.residual_chunk[:, 1:]))


def check(args, saved, source):
    torch.manual_seed(42)
    controller = load_controller(saved, args.sonic_base)
    fixed = fixed_inputs(controller, source, args.batch * 4)
    task, initial, _ = build(saved, args)
    model = ContactRSSM(RSSMConfig(**saved['metadata']['dynamics_config']), initial.solver)
    model.load_state_dict(saved['modules']['world_model'])
    device = torch.device(args.device)
    task = to_device(task, device)
    model = model.eval().requires_grad_(False).to(device)
    policy = controller.policy.to(device)
    bank = source if args.shared_replay else saved
    if bank["metadata"]["scene_fingerprint"] != saved["metadata"]["scene_fingerprint"]:
        raise ValueError("Mismatched terrain in common replay")
    replay = dataset(bank, 'cpu')
    torch.manual_seed(args.sample_seed)
    w, hist, _ = replay.sample_imagination(args.batch, 32)
    refs = contexts(bank, task, w, 32).to(device)
    prefix = tuple(hist[k].to(device) for k in ('sensor', 'action', 'episode_step'))
    state = unflatten_state(w['state'][:, 0].to(device))
    xi, memory = w['physics'][:, 0].to(device), w['memory'][:, 0].to(device)
    noise = None
    if args.noise:
        cfg = teacher_f_training_contract()['noise']
        noise = TeacherObservationNoise(cfg['PolicyCfg'], cfg['MotionRefG1Cfg']['motion_anchor_ori_b_mf_nonflat'])
    provider = CompactInputProvider(task.layout, task.physics, xi, noise=noise)
    z = task.terrain_height(state, task.bodies(state, xi))
    start = CompactStart(state, z, memory, prefix[0][..., :93], xi, None, w['initial_contact'].to(device), prefix)
    critic = ValueCritic(task.critic_features(state, z, refs[0], memory, xi, provider).shape[-1])
    critic.load_state_dict(saved['modules']['critic'])
    critic = critic.eval().requires_grad_(False).to(device)
    config = saved['metadata']['config']
    def evaluate(scale, grad=False, detach=False):
        torch.manual_seed(57)
        # Intervene on the executed residual only. The counterfactual plan remains unchanged.
        alpha = z.new_tensor(scale, requires_grad=grad)
        def scale_action(_, inputs, d):
            a = alpha * d.residual
            return d._replace(action=d.base_action+a, residual=a, residual_chunk=alpha*d.residual_chunk)
        hook = policy.register_forward_hook(scale_action)
        stop = critic.register_forward_hook(lambda mod, x, y: y.detach()) if detach else None
        try:
            with torch.set_grad_enabled(grad):
                result = _actor_rollout(model, task, policy, critic, provider, start, refs,
                                        ImaginedUpdateConfig(real_residual_coef=1.), None,
                                        config['upper_waist_coef'], config['flat_identity_coef'],
                                        z.new_zeros(args.batch, 29))
                # The final entry is detached telemetry. Recover the gradient of
                # the original return analytically via d(E*alpha^2)/dalpha.
                energy = float(result[-1])
                auxiliary = (config['upper_waist_coef']*result[1] + config['flat_identity_coef']*result[2]
                             + model.config.chunk_consistency*result[3])
                if grad:
                    assert scale == 1.
                    grad_j = float(torch.autograd.grad(-result[0], alpha, retain_graph=True)[0]) + 2*energy
                    grad_aux = float(torch.autograd.grad(auxiliary, alpha)[0])
                    return grad_j, grad_j - grad_aux
                objective = -result[0] + energy
                reward, terminal, valid, cut = result[9], result[10], result[11], result[14]
                prefix = valid & torch.cat([torch.ones_like(valid[:1]), (~cut[:-1]).cumprod(0).bool()])
                discounted = valid_prefix_returns(
                    reward, terminal, reward.new_zeros(len(reward)+1, args.batch), valid, cut,
                    ImaginedUpdateConfig().gamma, 1.)[0][valid[0]].mean()
                return dict(value=float(objective), net=float(objective-auxiliary), energy=energy,
                            wm_prefix=float(discounted), bootstrap_value=float(objective-discounted),
                            mean_steps=float(prefix.sum()/valid[0].sum()), prefix_reward=float(reward[prefix].mean()),
                            reward=float(result[9].sum()/result[11].sum()),
                            survival=float(result[13].float().mean()))
        finally:
            hook.remove()
            if stop is not None:
                stop.remove()
    scales = {str(a): evaluate(a) for a in (0., .5, .95, 1., 1.05)}
    derivative, net_grad = evaluate(1., True)
    coef = config.get("real_residual_coef", 0.)
    for row in scales.values():
        row["regularized"] = row["net"] - coef * row["energy"]
    return dict(fixed=fixed, scales=scales, derivative=derivative, net_gradient=net_grad,
                coefficient=coef, sample_seed=args.sample_seed,
                regularized_gradient=net_grad - 2*coef*scales['1.0']['energy'],
                regularized_difference=(scales['1.05']['regularized']-scales['0.95']['regularized'])/.1,
                net_difference=(scales['1.05']['net']-scales['0.95']['net'])/.1,
                no_value_gradient=evaluate(1., True, True)[0],
                finite_difference=(scales['1.05']['value']-scales['0.95']['value'])/.1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--cache', type=Path, default=ROOT/'.cache/world_model_native_scene')
    p.add_argument('--sonic-root', type=Path, default=ROOT/'.local/dependencies/GEAR_SONIC')
    p.add_argument('--sonic-base', type=Path, default=ROOT/'.cache/world_model_training/sonic_release_g1.pt')
    p.add_argument('--mesh', type=Path)
    p.add_argument('--noise', action='store_true', help='Use identical training noise across interventions')
    p.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0')
    p.add_argument('--shared-replay', type=Path, help='Use this checkpoint for identical starting states and references')
    p.add_argument('--sample-seed', type=int, default=9)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--steps', type=int, nargs='+', default=[499,999,1499,1999,2499])
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    configure_execution('none', False)
    wp.init()
    def read(i):
        folder = args.run/f'rank_{args.rank}'
        if not folder.exists() and args.rank == 0:
            folder = args.run
        return torch.load(folder/f'model_{i}.pt', weights_only=True, mmap=True, map_location='cpu')
    result = {}
    source = (torch.load(args.shared_replay, weights_only=True, mmap=True, map_location='cpu')
              if args.shared_replay else read(args.steps[0]))
    for step in args.steps:
        result[step] = check(args, read(step), source)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(step, result[step], flush=True)
