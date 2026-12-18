# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Export the batch-one sensor controller, excluding all privileged paths.

Inputs: previous h, z, chronological SONIC history, executed action, reset,
current 64-channel proprioception, flattened 9x16 optical depth in metres,
and the aligned 10x64 motion command. Outputs: proposed action, h, z, history.
"""
import argparse
import hashlib
import io
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triview.rssm.model import RSSMConfig, SensorRSSM
from triview.rssm.policy import RSSMPolicy, SensorController
from triview.training.policy import FrozenSonicBase


def load_controller(saved, sonic_base):
    metadata = saved['metadata']
    if metadata.get('lineage') != 'triview_rssm' or metadata.get('runner_version') not in (1, 2, 3):
        raise ValueError("This exporter requires a TriView-RSSM checkpoint")
    if hashlib.sha256(Path(sonic_base).read_bytes()).hexdigest() != metadata['sonic_sha256']:
        raise ValueError("Frozen SONIC source does not match the checkpoint")
    # Versions 1 and 2 used a single residual held over the prior rollout.
    cfg = RSSMConfig(**({'action_chunk': False} | metadata['dynamics_config']))
    sensor = SensorRSSM(cfg)
    weights = saved['modules']['world_model']
    sensor.load_state_dict(
        {k.removeprefix('sensor.'): v for k, v in weights.items() if k.startswith('sensor.')}
    )
    policy = RSSMPolicy(
        FrozenSonicBase(sonic_base),
        cfg,
        residual_limit=metadata['config'].get('residual_limit', 0.0),
        detach_sonic=metadata['config'].get('detach_sonic', False),
    )
    actor = saved['modules']['policy']
    for name, expected in policy.base.state_dict().items():
        if not torch.equal(actor['base.' + name], expected):
            raise ValueError(f"Frozen SONIC weights differ in the saved policy: {name}")
    policy.load_state_dict(actor, strict=True)
    training = metadata['config']
    policy.feedback = saved['iteration'] > training['wm_only_iters'] + training['film_delay']
    return SensorController(sensor, policy).requires_grad_(False).eval()


def example(controller, reset=True):
    return (
        *controller.initial(1),
        torch.zeros(1, 29),
        torch.tensor([reset], dtype=torch.bool),
        torch.zeros(1, 64),
        torch.full((1, 144), 2.5),
        torch.zeros(1, 10, 64),
    )


@torch.no_grad()
def export(controller, output):
    """Validate closed-loop agreement on resets and off-proposal execution."""
    program = torch.export.export(controller, example(controller), strict=False)
    if any(any(part in k for part in ('privileged', 'solver', 'critic')) for k in program.state_dict):
        raise AssertionError("Unexpected training-only parameter")
    # Validate the serialized artifact before publishing it. Exercise two
    # independent recurrent caches so a discrepancy cannot resynchronize
    # silently on the following call.
    artifact = io.BytesIO()
    torch.export.save(program, artifact)
    artifact.seek(0)
    run = torch.export.load(artifact).module()
    g = torch.Generator().manual_seed(42)
    eager_cache, cache = controller.initial(1), controller.initial(1)
    for i in range(6):
        inputs = (
            torch.randn(1, 29, generator=g),
            torch.tensor([i in (0, 4)]),
            torch.randn(1, 64, generator=g),
            torch.rand(1, 144, generator=g) * 2.4 + 0.1,
            torch.randn(1, 10, 64, generator=g),
        )
        expected = controller(*eager_cache, *inputs)
        actual = run(*cache, *inputs)
        torch.testing.assert_close(expected, actual)
        eager_cache = expected[1:]
        cache = actual[1:]
    with Path(output).open('xb') as stream:
        stream.write(artifact.getbuffer())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='New .pt2 inference artifact')
    parser.add_argument('--sonic-base', type=Path, default=ROOT / '.cache/sonic_release_g1.pt')
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != '.pt2':
        parser.error("Provide an unused .pt2 output path")
    snapshot = torch.load(args.checkpoint, weights_only=True, map_location='cpu', mmap=True)
    controller = load_controller(snapshot, args.sonic_base)
    export(controller, args.output)
    print(f"Exported {args.output}, feedback={controller.policy.feedback}")
