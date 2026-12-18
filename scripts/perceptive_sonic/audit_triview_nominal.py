"""Incremental predictive value of a causal history of reconstructed nominal actions."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_chunk import (
    CompactInputProvider,
    CompactLayout,
    load_controller,
    unflatten_state,
)
from scripts.perceptive_sonic.audit_triview_replay import contexts
from scripts.perceptive_sonic.audit_triview_fit import scores


@torch.no_grad()
def inputs(snap, controller):
    d = snap["replay"]["data"]
    layout = CompactLayout(**snap["metadata"]["layout"])
    codec = NS(default_position=torch.zeros(29), default_velocity=torch.zeros(29))
    provider = CompactInputProvider(layout, codec, None)
    sensor = controller.sensor
    link = (
        d["continuation"][:-1]
        & (d["episode_id"][1:] == d["episode_id"][:-1])
        & (d["episode_step"][1:] == d["episode_step"][:-1] + 1)
    )

    def continuous(n):
        return link.unfold(0, n - 1, 1).all(-1) & d["valid"].unfold(0, n, 1).all(-1)

    # Recompute a_sonic once for each complete ten-frame prefix. The replay
    # stores executed controls, not the random noise on the motion reference.
    indices = torch.nonzero(continuous(10))
    width = 93 + 64 + sensor.memory_dim + sensor.latent_dim
    x = torch.zeros(*d["valid"].shape, width, device="cuda")
    base = torch.zeros(*d["valid"].shape, 29, device="cuda")
    for ix in indices.split(4096):
        t, e = ix.T
        end = t + 9
        window = {k: d[k][end, e][:, None] for k in ("reference_id", "reference_origin", "context")}
        context = contexts(snap, NS(layout=layout), window, 0)[0]
        ref = provider.motion_reference(unflatten_state(d["state"][end, e]), context, add_noise=False).cuda()
        select = (t[:, None] + torch.arange(10), e[:, None])
        prefix = tuple(d[k][select].cuda() for k in ("sensor", "action", "episode_step"))
        h = sensor.burn_in(*prefix)
        obs = prefix[0][:, -1]
        q = sensor.posterior(h, obs)
        action, z = controller.policy.base.action_and_reference_latent(prefix[0][..., :93], ref)
        x[end, e] = torch.cat((obs[:, :93], z.flatten(1), h, q.mean), -1)
        base[end, e] = action
    # Rows t-13..t+4 include all five prefixes and the four future targets.
    t, e = torch.nonzero(continuous(18)).cuda().T
    t = t + 13
    now = base[t, e]
    past = base[t[:, None] - torch.arange(1, 5, device="cuda"), e[:, None]]
    future = t[:, None] + torch.arange(5, device="cuda")
    delta = base[future[:, 1:], e[:, None]] - now[:, None]
    normal = d["wrench"][..., -1, 6:].cuda()[future, e[:, None]]
    xy = normal[..., :2].norm(dim=-1)
    hit = (xy > (3 * normal[..., 2].abs()).clamp_min(1.0)).any(1)
    return torch.cat((x[t, e], now), -1), (past - now[:, None]).flatten(1), delta, xy, hit


def probe(train, test, history, seed):
    torch.manual_seed(seed)
    x, h, delta, xy, hit = train
    v, g, ref, force, event = test

    def features(a, b):
        return torch.cat((a, b if history else torch.zeros_like(b)), -1)

    z, val = features(x, h), features(v, g)
    sd, m = torch.std_mean(z, dim=0)
    z, val = [(u - m) / sd.clamp_min(0.01) for u in (z, val)]
    model = nn.Sequential(
        nn.Linear(z.shape[1], 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, 128),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    target = torch.cat((delta.flatten(1), torch.asinh(xy.flatten(1) / 50.0)), 1)
    for i in range(2000):
        ids = torch.randint(len(z), (1024,), device="cuda")
        y = model(z[ids])
        loss = (
            y[:, :126] - target[ids]
        ).square().mean() + 0.05 * nn.functional.binary_cross_entropy_with_logits(
            y[:, 126:], hit[ids].float(), pos_weight=y.new_full((2,), 20.0)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = torch.cat([model(a) for a in val.split(8192)])
        mse = (out[:, :116] - ref.flatten(1)).unflatten(-1, (4, 29)).square().mean((0, 2))
        return dict(
            ntrain=len(z),
            ntest=len(val),
            future_rmse=mse.sqrt().tolist(),
            hold_rmse=ref.square().mean((0, 2)).sqrt().tolist(),
            xy_asinh_rmse=float(
                (out[:, 116:126] - torch.asinh(force.flatten(1) / 50.0)).square().mean().sqrt()
            ),
            event=scores(out[:, 126:], event, torch.ones(len(val), dtype=torch.bool, device="cuda")),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--step", type=int, default=499)
    args = p.parse_args()

    def read(rank):
        return torch.load(
            args.run / f"rank_{rank}" / f"model_{args.step}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )

    net = load_controller(read(0), ROOT / ".cache/world_model_training/sonic_release_g1.pt").cuda()
    data = [inputs(read(i), net) for i in (0, 1)]
    result = {}
    for seed in (42, 43, 44):
        for history in (False, True):
            row = probe(*data, history, seed)
            print(seed, history, row, flush=True)
            result[f"{seed}_{history}"] = row
            args.report.write_text(json.dumps(result, indent=2) + "\n")
