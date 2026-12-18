"""Exact six-group Shapley decomposition of the frozen Critic handoff gap.

Hybrids of imagined and real features probe a network, not feasible trajectories.
A positive contribution means the real block raised the value estimate on average.
"""

import argparse
from math import comb
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.perceptive_sonic.summarize_triview_refinement import read, ValueCritic, discounted

# In the order returned by CompactTeacherTask.critic_features. DR33 is exogenous.
BLOCKS = dict(base=13, joints=58, tracking=80, mesh=256, physics=33, memory=93, motion=640)


@torch.no_grad()
def shapley(model, predicted, real):
    if predicted.shape != real.shape or predicted.shape[-1] != sum(BLOCKS.values()):
        raise ValueError("Expected the Teacher F 1173-D feature layout")
    pred = dict(zip(BLOCKS, predicted.split(list(BLOCKS.values()), -1), strict=True))
    obs = dict(zip(BLOCKS, real.split(list(BLOCKS.values()), -1), strict=True))
    torch.testing.assert_close(pred["physics"], obs["physics"], atol=0.0, rtol=0.0)
    names = [k for k in BLOCKS if k != "physics"]
    n = len(names)
    # The set bit denotes replacing the corresponding predicted inputs by real ones.
    subsets = torch.arange(2**n)
    labels = torch.cat([torch.full((size,), names.index(k) if k in names else n) for k, size in BLOCKS.items()])
    mask = (subsets[:, None] & (1 << labels[None, :])) != 0
    values = torch.cat([model(torch.where(m[:, None, :], real[None], predicted[None])) for m in mask.split(8)])
    z = model.norm(real) - model.norm(predicted)
    energies = dict(zip(BLOCKS, z.square().mean(0).split(list(BLOCKS.values())), strict=True))
    contributions = {}
    for i, name in enumerate(names):
        s = subsets[(subsets & (1 << i)) == 0]
        weights = torch.tensor([1 / (n * comb(n - 1, k.bit_count())) for k in s.tolist()], dtype=values.dtype)
        contributions[name] = ((values[s + (1 << i)] - values[s]) * weights[:, None]).sum(0)
    torch.testing.assert_close(sum(contributions.values()), values[-1] - values[0], atol=1.0e-4, rtol=1.0e-4)
    return dict(
        gap=float((values[-1] - values[0]).mean()),
        value={k: float(v.mean()) for k, v in contributions.items()},
        energy={
            k: float(v.sum() / sum(x.sum() for x in energies.values()).clamp_min(1.0e-12))
            for k, v in energies.items()
        },
        rms={k: float(v.mean().sqrt()) for k, v in energies.items()},
    )


@torch.no_grad()
def handoff(trial):
    state = read(trial["checkpoint"])["modules"]["critic"]
    model = ValueCritic(state["norm.mean"].numel())
    model.load_state_dict(state)
    model.eval()
    d = trial["duration"]
    alive = torch.cat((torch.ones_like(trial["ended"][:1]), (~trial["ended"]).cumprod(0).bool()))
    valid = trial["alive"] & alive[d, torch.arange(len(d))] & (d == 32) & ~trial["touchdown"] & ~trial["switch"]
    predicted, real = trial["predicted_features"][valid], trial["real_features"][valid]
    torch.testing.assert_close(model(predicted), trial["predicted_value"][valid], rtol=1.0e-4, atol=1.0e-4)
    target = discounted(trial, d, 448)[valid]
    result = shapley(model, predicted, real)
    result.update(
        n=int(valid.sum()),
        predicted=float(model(predicted).mean()),
        real=float(model(real).mean()),
        target=float(target.mean()),
        height_error_m=float((predicted[:, 0] - real[:, 0]).mean()),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = {f.name: {k: handoff(read(f / (k + '.pt'))) for k in ('fd', 'fd_202')} for f in args.folders}
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
