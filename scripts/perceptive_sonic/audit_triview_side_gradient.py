"""Measure the isolated pre-impact gradient on identical 1499 replay starts.

Use actual production gradients at zero and .04. Since the proxy leaves all
forward values unchanged, the unsaturated gradient is affine in its weight.
Verify linearity at .4 on the first batch. Replay Adam in memory, never write it.
"""

import argparse
import json
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_guard import (
    build,
    read,
    to_device,
    contexts,
    dataset,
    load_controller,
    configure_execution,
    ValueCritic,
    ContactRSSM,
    RSSMConfig,
    TeacherObservationNoise,
    CompactInputProvider,
    teacher_f_training_contract,
    unflatten_state,
    CompactStart,
    _actor_rollout,
    ImaginedUpdateConfig,
)


def actor_gradient(model, task, actor, critic, provider, start, refs, seed, cfg, coef, adaptive):
    torch.manual_seed(seed)
    opt = ImaginedUpdateConfig(
        real_residual_coef=cfg["real_residual_coef"],
        imagination_guard=True,
        adaptive_value=adaptive,
        preimpact_coef=coef,
    )
    delta = start.geometry.new_zeros(len(start.geometry), 29, requires_grad=True)
    out = _actor_rollout(
        model,
        task,
        actor,
        critic,
        provider,
        start,
        refs,
        opt,
        None,
        cfg["upper_waist_coef"],
        cfg["flat_identity_coef"],
        delta,
    )
    aux = cfg["upper_waist_coef"] * out[1] + cfg["flat_identity_coef"] * out[2] + cfg["chunk_consistency"] * out[3]
    params = tuple(actor.actor.parameters())
    grads = torch.autograd.grad(out[0] + aux, (*params, delta))
    flat = torch.cat([g.flatten() for g in grads[:-1]])
    if not torch.isfinite(flat).all():
        raise FloatingPointError("Non-finite actor gradient")
    return flat, grads[-1], torch.stack([out[i].detach() for i in range(4)]), int(out[6]), int(out[5])


def diagnostics(a, b):
    a, b = a.flatten(), b.flatten()
    return dict(
        relative=float((b - a).norm() / a.norm().clamp_min(1.0e-12)),
        cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
    )


def measure(args):
    from copy import deepcopy

    saved = [read(args.run / f"rank_{rank}" / "model_1499.pt") for rank in (0, 1)]
    ck = saved[0]
    cfg = ck["metadata"]["config"]
    device = torch.device(args.device)
    task, initial, _ = build(ck, args)
    task = to_device(task, device)
    model = ContactRSSM(RSSMConfig(**ck["metadata"]["dynamics_config"]), initial.solver)
    model.load_state_dict(ck["modules"]["world_model"])
    model.eval().requires_grad_(False).to(device)
    critic = ValueCritic(ck["modules"]["critic"]["norm.mean"].numel())
    critic.load_state_dict(ck["modules"]["critic"])
    critic.eval().requires_grad_(False).to(device)
    actor = load_controller(ck, args.sonic_base).policy.to(device)
    actor.actor.requires_grad_(True)
    params = tuple(actor.actor.parameters())
    before = torch.cat([p.detach().flatten() for p in params])
    adam = torch.optim.Adam(params, lr=cfg["lr"], fused=device.type == "cuda")

    @torch.no_grad()
    def displacement(g):
        adam.load_state_dict(deepcopy(ck["optimizers"]["actor"]))
        for par, grad in zip(params, g.split([p.numel() for p in params]), strict=True):
            par.grad = grad.view_as(par).clone()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_value_(params, 0.1)
        adam.step()
        moved = torch.cat([p.flatten() for p in params]) - before
        for par, old in zip(params, before.split([p.numel() for p in params]), strict=True):
            par.copy_(old.view_as(par))
        adam.zero_grad(set_to_none=True)
        return moved

    replay = [dataset(c, "cpu") for c in saved]
    p = teacher_f_training_contract()["noise"]
    noise = TeacherObservationNoise(p["PolicyCfg"], p["MotionRefG1Cfg"]["motion_anchor_ori_b_mf_nonflat"])
    rows = []
    for i in range(args.batches):
        base, unit, first, change, counts = [], [], [], [], []
        for rank, buf in enumerate(replay):
            seed = args.seed + 2 * i + rank
            torch.manual_seed(seed)
            w, hist, _ = buf.sample_imagination(args.batch, 32)
            refs = contexts(saved[rank], task, w, 32).to(device)
            state = unflatten_state(w["state"][:, 0].to(device))
            xi, mem = (w[k][:, 0].to(device) for k in ("physics", "memory"))
            prefix = tuple(hist[k].to(device) for k in ("sensor", "action", "episode_step"))
            z = task.terrain_height(state, task.bodies(state, xi))
            start = CompactStart(
                state, z, mem, prefix[0][..., :93], xi, None, w["initial_contact"].to(device), prefix
            )
            provider = CompactInputProvider(task.layout, task.physics, xi, noise=noise)

            def gradient(c):
                return actor_gradient(
                    model, task, actor, critic, provider, start, refs, seed, cfg, c, args.adaptive
                )

            g, fg, metrics, n, m = gradient(0.0)
            h, fh, other, n2, m2 = gradient(0.04)
            torch.testing.assert_close(metrics, other, rtol=0.0, atol=0.0)
            assert (n, m) == (n2, m2)
            if not i:
                check = gradient(0.4)
                torch.testing.assert_close(check[2], metrics, rtol=0.0, atol=0.0)
                err = float((check[0] - g - 10 * (h - g)).norm() / check[0].norm())
                if err > 1.0e-3:
                    raise RuntimeError(f"Nonlinear gradient response {err}")
            base.append(g)
            unit.append((h - g) / 0.04)
            first.append(fg)
            change.append((fh - fg) / 0.04)
            counts.append((n, m))
        # Rank means as in the transfer probe. Record denominators for auditing.
        g = torch.stack(base).mean(0)
        u = torch.stack(unit).mean(0)
        d = displacement(g)
        f, v = torch.cat(first), torch.cat(change)
        row = dict(batch=i, counts=counts, norm=float(g.norm()), proxy_norm=float(u.norm()), weights={})
        for c in (0.04, 0.2, 0.4, 0.8):
            h = g + c * u
            row["weights"][str(c)] = dict(
                actor=diagnostics(g, h), adam=diagnostics(d, displacement(h)), first=diagnostics(f, f + c * v)
            )
        rows.append(row)
        print(i, row["weights"]["0.4"], flush=True)
        args.report.write_text(
            json.dumps(
                dict(seed=args.seed, local_batch=args.batch, adaptive=args.adaptive, rows=rows),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=7131)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/world_model_native_scene")
    p.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
    p.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/world_model_training/sonic_release_g1.pt")
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    configure_execution("none", False)
    wp.init()
    measure(args)
