"""Check whether equal-and-opposite impact pairs agree with forward kinematics."""

from pathlib import Path
import argparse
import sys
import json
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.perceptive_sonic.audit_triview_replay import (
    DifferentiableKinematics,
    CompactLayout,
    unflatten_state,
)
from rsl_rl.triview_rssm.foot_pair import pair_geometry
from rsl_rl.world_model_teacher.reference_context import seed_fields
from unitree_rl_lab.tasks.perceptive_sonic.grounded_teacher_rewards import _foot_capsule_samples


def audit(s, kin, feet):
    d = s["replay"]["data"]
    n = d["wrench"][..., -1, 6:]
    f = n[..., :2].norm(dim=-1)
    hit = (f > (3 * n[..., 2].abs()).clamp_min(1.0)) & d["valid"][..., None]
    terrain = seed_fields(CompactLayout(**s["metadata"]["layout"]), d["context"])["terrain"]
    rows = hit.any(-1)
    frames = kin.contact_frames(unflatten_state(d["state"][rows]))
    gap, direction, _, _ = pair_geometry(frames, *feet, 0.02)
    opposing = n[rows][..., :2].sum(-2).norm(dim=-1, keepdim=True) < 0.05 * f[rows]
    agree = (torch.nn.functional.normalize(n[rows], dim=-1) * direction[:, -1, None]).sum(-1)
    align = torch.stack([agree[:, 0], -agree[:, 1]], 1)

    def stats(mask):
        ok = hit[rows] & mask

        def take(x):
            return x[:, None].expand_as(ok)[ok]

        return dict(
            n=int(ok.sum()),
            near=int((take(gap[:, -1]) < 0.005).sum()),
            close_aligned=int(((take(gap[:, -1]) < 0.005) & (align[ok] > 0.7)).sum()),
            flat=int((take(terrain[rows][:, 1]) > 0.5).sum()),
            force_N=float(f[rows][ok].mean()),
            gap_m=float(take(gap[:, -1]).median()),
        )

    return dict(opposed=stats(opposing), other=stats(~opposing))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    asset = json.loads(
        (ROOT / ".cache/world_model_native_scene/current_g1_usd/asset_manifest.json").read_text()
    )
    feet = _foot_capsule_samples(asset["urdf"], "cpu")
    results = {}
    for path in sorted(args.run.glob("rank_*/model_*.pt")):
        saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        _, joints, bodies = saved["modules"]["task"]["analytic.kinematics._extra_state"]
        kin = DifferentiableKinematics(asset["urdf"], joints, bodies)
        key = str(path.relative_to(args.run))
        results[key] = audit(saved, kin, feet)
        print(key, results[key], flush=True)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
