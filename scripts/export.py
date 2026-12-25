# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Export the sensor controller, excluding all privileged paths.

v1.15 exports a standalone .pt adapter. Its forward consumes base_action in
place of the command. A forkable preview supplies the next three base actions.

Inputs: previous h, z, chronological SONIC history, executed action, reset,
current 64-channel proprioception, flattened 9x16 optical depth in metres,
and the aligned 10x64 motion command. V1 inserts previous base and last
confirmed residual after history. v1.10 through v1.14 also cache 32 processed frames,
take [1,36,64] metric depth, and append fresh (bool) and delay (float)
after the reference. Outputs are action and updated cache.
"""
import argparse
import hashlib
import io
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triview.rssm.controller import Controller, DepthController, TrajectoryPolicy
from triview.rssm.decoders import SensorModel, V1Config
from triview.rssm.trajectory import TrajectoryConfig
from triview.rssm.model import RSSMConfig, SensorRSSM
from triview.rssm.policy import RSSMPolicy, SensorController
from triview.training.policy import FrozenSonicBase


def load_controller(saved, sonic_base, mode=None):
    if mode not in (None, "none"):
        raise ValueError("Unknown export mode")
    metadata = saved['metadata']
    v1 = metadata.get("lineage") == "triview_v1" and metadata.get("runner_version") in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    if not v1 and (metadata.get("lineage") != "triview_rssm" or metadata.get("runner_version") not in (1, 2, 3)):
        raise ValueError("This exporter requires a TriView-RSSM checkpoint")
    if hashlib.sha256(Path(sonic_base).read_bytes()).hexdigest() != metadata['sonic_sha256']:
        raise ValueError("Frozen SONIC source does not match the checkpoint")
    base = FrozenSonicBase(sonic_base)
    if v1:
        if metadata["runner_version"] < 15 and metadata["dynamics_config"].get("online_rollout_steps"):
            raise ValueError("Cannot load a safety head into a legacy controller")
        if metadata["runner_version"] in (15, 16):
            from triview.rssm.contact_decoder import validate_layout
            validate_layout(metadata)
            if "value_ref" in saved:
                raise ValueError("A single-frame checkpoint cannot inherit legacy calibration")
        if metadata["runner_version"] == 14:
            from triview.rssm.contact_decoder import validate_layout
            if "value_ref" not in saved:
                validate_layout(metadata, controller_only=True)
            elif metadata["dynamics_config"].get("actor_layout") != "four_branch_history10":
                raise ValueError("Incompatible v1.14 value package")
        cfg = V1Config(**metadata["dynamics_config"])
        if cfg.action_value != (metadata["runner_version"] in (12, 13, 14, 15, 16)):
            raise ValueError("Value head and checkpoint version disagree")
        trajectory = TrajectoryConfig.from_saved(metadata["trajectory"])
        if (trajectory.steps, trajectory.frame_skip) != (cfg.forecast_steps, cfg.frame_skip):
            raise ValueError("V1 command or forecast horizon mismatch")
        sensor = SensorModel(cfg)
        head = metadata["policy_architecture"]
        if head != ("absolute" if metadata["runner_version"] >= 5 else "quadratic"):
            raise ValueError("V1 policy architecture does not match the checkpoint version")
        policy = TrajectoryPolicy(
            base, cfg, trajectory, residual_head=head, legacy_absolute=metadata["runner_version"] == 5,
            consistency_target=metadata["config"].get("consistency_target", "residual"),
        )
    else:
        cfg = RSSMConfig(**({'action_chunk': False} | metadata['dynamics_config']))
        sensor = SensorRSSM(cfg)
        policy = RSSMPolicy(base, cfg, residual_limit=metadata['config'].get('residual_limit', 0.0),
                            detach_sonic=metadata['config'].get('detach_sonic', False))
    weights = saved['modules']['world_model']
    sensor.load_state_dict(
        {k.removeprefix('sensor.'): v for k, v in weights.items() if k.startswith('sensor.')}
    )
    actor = saved['modules']['policy']
    for name, expected in policy.base.state_dict().items():
        if not torch.equal(actor['base.' + name], expected):
            raise ValueError(f"Frozen SONIC weights differ in the saved policy: {name}")
    policy.load_state_dict(actor, strict=True)
    if v1:
        if cfg.student_depth != (metadata["runner_version"] in (10, 11, 12, 13, 14, 15, 16)):
            raise ValueError("Depth contract and checkpoint version disagree")
        if cfg.student_depth:
            from triview.rssm.vision import CONTRACT
            if metadata.get("observation") != CONTRACT:
                raise ValueError("Unknown v1.10 depth contract")
            if metadata["runner_version"] in (15, 16):
                from triview.evaluation.value_step import Costs, SafetyController
                from triview.rssm.decoders import depth_decoder
                from triview.rssm.safety import Adapter
                depth = depth_decoder(cfg)
                depth.load_state_dict({k.removeprefix("depth."): v for k, v in weights.items() if k.startswith("depth.")})
                controller = SafetyController(Adapter(sensor, policy.actor, depth, Costs.from_metadata(metadata)), policy)
                controller.runner_version = metadata["runner_version"]
                return controller
            return DepthController(sensor, policy)
        return Controller(sensor, policy)
    training = metadata['config']
    policy.feedback = mode != "none" and saved['iteration'] > training['wm_only_iters'] + training['film_delay']
    return SensorController(sensor, policy).requires_grad_(False).eval()


def example(controller, reset=True):
    student = getattr(controller.sensor, "visual", None) is not None
    extra = (torch.tensor([True]), torch.tensor([.5])) if student else ()
    return (
        *controller.initial(1),
        torch.zeros(1, 29),
        torch.tensor([reset], dtype=torch.bool),
        torch.zeros(1, 64),
        torch.full((1, 36, 64) if student else (1, 144), 2.5),
        torch.zeros(1, 10, 64),
        *extra,
    )


@torch.no_grad()
def export(controller, output):
    """Validate closed-loop agreement on resets and off-proposal execution."""
    if hasattr(controller, "adapter"):
        return export_adapter(controller, output)
    inputs = example(controller)
    module = controller
    if isinstance(controller, Controller):
        # torch.export can serialize unused submodules. Strip training heads
        # on a private copy so the source remains usable for replay audits.
        from copy import deepcopy
        module = deepcopy(controller)
        delattr(module.sensor,"value" if hasattr(module.sensor,"value") else "reward")
        del module.sensor.proprio_head, module.sensor.prior_head, module.sensor.units
        module.policy.actor.nominal = None
    program = torch.export.export(module, inputs, strict=False)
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
    student = isinstance(controller, DepthController)
    for i in range(10 if student else 6):
        extra = (torch.tensor([i % 2 == 0]), torch.tensor([.5])) if student else ()
        inputs = (
            torch.randn(1, 29, generator=g),
            torch.tensor([i in (0, 4)]),
            torch.randn(1, 64, generator=g),
            torch.rand((1, 36, 64) if student else (1, 144), generator=g) * 2.4 + 0.1,
            torch.randn(1, 10, 64, generator=g),
            *extra,
        )
        expected = controller(*eager_cache, *inputs)
        actual = run(*cache, *inputs)
        torch.testing.assert_close(expected, actual)
        eager_cache = expected[1:1+len(eager_cache)]
        cache = actual[1:1+len(cache)]
    with Path(output).open('xb') as stream:
        stream.write(artifact.getbuffer())


@torch.inference_mode(False)
def load_value_package(path, sonic_base):
    from triview.evaluation.value_step import ValueController, Costs
    package = torch.load(path,map_location="cpu",weights_only=True)
    return ValueController(load_controller(package,sonic_base),Costs.from_metadata(package["metadata"]),
                           package["value_ref"])


def export_value(saved, controller, output, sonic_base):
    from triview.evaluation.value_step import corrected
    wrapped = corrected(saved,controller)
    if hasattr(wrapped, "adapter"):
        return export_adapter(wrapped, output, saved["metadata"]["sonic_sha256"])
    keys = ("lineage","runner_version","sonic_sha256","dynamics_config","trajectory","policy_architecture",
            "observation","slow_threshold","smoothness_weights","control_cost_coef")
    meta = {k:saved["metadata"][k] for k in keys}
    meta["config"] = {}
    if meta["runner_version"] == 14:
        meta["dynamics_config"] = {k: v for k, v in meta["dynamics_config"].items() if k != "contact_spec"}
    package = dict(metadata=meta, value_ref=wrapped.reference, correction=wrapped.settings(),
                   modules=dict(policy=controller.policy.state_dict(),
                                world_model={"sensor."+k:v for k,v in controller.sensor.state_dict().items()}))
    stream = io.BytesIO()
    torch.save(package,stream)
    stream.seek(0)
    other = load_value_package(stream,sonic_base)
    left,right = controller.initial(1),controller.initial(1)
    for t in range(8):
        inputs = list(example(controller,reset=t in (0,4))[6:])
        inputs[0] = torch.full_like(inputs[0],.01*t)
        inputs[-2].fill_(t%2==0)
        a,b = wrapped(*left,*inputs),other(*right,*inputs)
        torch.testing.assert_close(a,b)
        left,right = a[1:],b[1:]
    with Path(output).open("xb") as file:
        file.write(stream.getbuffer())


def adapter_contract(version=15):
    from triview.rssm.vision import CONTRACT
    from triview.sonic.joint_residual import G1_29DOF_JOINT_ORDER
    from triview.training.reward_groups import GROUPS

    from triview.rssm.contact_decoder import V15_LAYOUT

    return dict(
        runner_version=version, actor_layout=V15_LAYOUT["actor_layout"], forecast_steps=1,
        actor_hidden_dims=V15_LAYOUT["actor_hidden_dims"], online_rollout_steps=4,
        value_layout=V15_LAYOUT["value_layout"], horizon=32, gamma=.99, bootstrap=False,
        groups={name: GROUPS[name] for name in ("interaction", "stability")},
        frame=("angular_velocity", "joint_offset", "joint_velocity", "executed", "gravity"),
        joint_order=tuple(G1_29DOF_JOINT_ORDER), control_dt=.02, camera=CONTRACT,
        preview="fork().step(frame, k=1..3)", gradient="differentiable preview, SONIC FSQ straight-through",
    )


def load_adapter(path, *, base_id=None):
    """Load without a base checkpoint. Only restore P90 for the matching base."""
    from triview.rssm.controller import ResidualActor
    from triview.rssm.decoders import depth_decoder
    from triview.rssm.safety import Adapter
    from triview.training.action_value import Costs

    package = torch.load(path, map_location="cpu", weights_only=True)
    if package.get("contract") not in (adapter_contract(), adapter_contract(16)):
        raise ValueError("Incompatible v1.15/v1.16 adapter")
    cfg = V1Config((), (0, 1), (), 0, student_depth=True, action_value=True, online_rollout_steps=4,
                   actor_hidden_dims=package["contract"]["actor_hidden_dims"])
    actor = ResidualActor(cfg, TrajectoryConfig(steps=1))
    adapter = Adapter(SensorModel(cfg), actor, depth_decoder(cfg), Costs(**package["costs"]))
    adapter.load_state_dict(package["weights"], strict=True)
    calibration = package["calibration"]
    if calibration is not None and (not calibration.get("base_id") or calibration.get("method") != "closed_loop4_p90"):
        raise ValueError("Unknown safety calibration")
    reference = calibration["p90"] if calibration and calibration["base_id"] == base_id else None
    return adapter.requires_grad_(False).eval(), reference


@torch.no_grad()
def export_adapter(controller, output, base_id=None):
    from dataclasses import asdict
    from triview.training.policy import SonicPreview

    adapter = controller.adapter
    calibration = None
    if controller.reference is not None:
        calibration = dict(method="closed_loop4_p90", base_id=base_id, p90=controller.reference, seed=1242)
    stream = io.BytesIO()
    contract = adapter_contract(getattr(controller, "runner_version", 15))
    torch.save(dict(contract=contract, weights=adapter.state_dict(),
                    costs=asdict(adapter.costs), calibration=calibration), stream)
    stream.seek(0)
    loaded, p90 = load_adapter(stream, base_id=base_id)
    source, cache = controller.initial(2), loaded.initial(2)
    rng = torch.Generator().manual_seed(42)
    for i in range(8):
        executed = torch.randn(2, 29, generator=rng)
        reset = torch.tensor([i in (0, 4), i in (0, 5)])
        obs = torch.randn(2, 64, generator=rng)
        depth = torch.rand(2, 36, 64, generator=rng) * 2.5
        command = torch.randn(2, 10, 64, generator=rng)
        fresh = torch.tensor([i % 2 == 0, i % 2 == (i >= 5)])
        delay = torch.tensor([0., .5])
        action, *source = controller(*source, executed, reset, obs, depth, command, fresh, delay)
        current, cache = loaded(*cache, executed, reset, obs, depth, source[3], fresh, delay)
        preview = SonicPreview(controller.policy.base, source[2], command, controller.policy.actor.config.frame_skip)
        selected, score, prediction, _ = loaded.select(current, preview, p90)
        torch.testing.assert_close((selected, score, prediction, cache),
                                   (action, controller.score, controller.prediction, (*source[:2], source[3], source[5])))
    with Path(output).open("xb") as file:
        file.write(stream.getbuffer())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help="New .pt adapter for v1.15/v1.16, .pt2 for legacy native policies")
    parser.add_argument('--sonic-base', type=Path, default=ROOT / '.cache/sonic_release_g1.pt')
    parser.add_argument("--mode", choices=("none",), help="Disable historical FiLM feedback")
    parser.add_argument("--value-step",action="store_true",help="Include bounded ascent calibration for v1.12–v1.16")
    args = parser.parse_args()
    snapshot = torch.load(args.checkpoint, weights_only=True, map_location='cpu', mmap=True)
    suffix = ".pt" if args.value_step or snapshot["metadata"]["runner_version"] in (15, 16) else ".pt2"
    if args.output.exists() or args.output.suffix != suffix:
        parser.error(f"Provide an unused {suffix} output path")
    controller = load_controller(snapshot, args.sonic_base, args.mode)
    if args.value_step:
        export_value(snapshot,controller,args.output,args.sonic_base)
    else:
        export(controller, args.output)
    print(f"Exported {args.output}, feedback={controller.policy.feedback}")
