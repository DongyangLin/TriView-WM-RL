"""Batch-one, synchronous control latency including cache hand-off and off-plan feedback."""

import argparse
import json
import time
import sys
from pathlib import Path

import torch


def capture(run, inputs):
    static = [x.clone() for x in inputs]
    stream = torch.cuda.Stream(device=inputs[0].device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(*static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = run(*static)

    def step(*args):
        for dst, src in zip(static, args, strict=True):
            dst.copy_(src)
        graph.replay()
        return outputs

    offset = 6 if len(inputs) == 13 else 5
    for i in range(5):
        sample = [x.clone() for x in inputs]
        sample[offset].normal_()
        sample[offset+1].fill_(i in (0, 3))
        sample[offset+2].normal_()
        if offset == 6:
            sample[-2].fill_(i % 2 == 0)
        torch.testing.assert_close(step(*sample), run(*sample))
    return step


ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def benchmark(path, device, steps, warmup, graph=False, sonic_base=ROOT / ".cache/sonic_release_g1.pt"):
    if Path(path).suffix == ".pt":
        sys.path.insert(0, str(ROOT))
        from scripts.export import example, load_value_package

        run = load_value_package(path, sonic_base)
        inputs = [x.to(device) for x in example(run.controller)]
        run.to(device)
    else:
        from torch.export.passes import move_to_device_pass

        program = torch.export.load(path)
        run = move_to_device_pass(program, device).module()
        inputs = [x.to(device) for x in program.example_inputs[0]]
    if len(inputs) not in (10, 13):
        raise ValueError("Expected a V1 controller with five or six cache tensors")
    offset = 6 if len(inputs) == 13 else 5
    cache = inputs[:offset]
    inputs[offset+2][:, -1] = -1.0
    inputs[offset+3].uniform_(0.1, 2.5)
    inputs[offset+4].normal_()
    elapsed = []
    cuda = device.type == "cuda"
    if graph:
        if not cuda:
            raise ValueError("CUDA graph requires a CUDA device")
        run = capture(run, inputs)
    for i in range(warmup + steps):
        inputs[offset+1].fill_(i % 100 == 0)
        if offset == 6:
            inputs[-2].fill_(i % 2 == 0)
        if cuda:
            torch.cuda.synchronize(device)
        tick = time.perf_counter()
        result = run(*cache, *inputs[offset:])
        cache = result[1:offset+1]
        inputs[offset] = result[0]
        if cuda:
            torch.cuda.synchronize(device)
        if i >= warmup:
            elapsed.append(1000 * (time.perf_counter() - tick))
    values = torch.tensor(elapsed)
    return dict(
        hardware=torch.cuda.get_device_name(device) if cuda else "cpu",
        batch=1,
        steps=steps,
        cuda_graph=graph,
        latency_ms=dict(
            zip(("p50", "p95", "p99"), values.quantile(torch.tensor([0.5, 0.95, 0.99])).tolist())
        ),
        over_20ms=float((values > 20.0).float().mean()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--sonic-base", type=Path, default=ROOT / ".cache/sonic_release_g1.pt")
    args = parser.parse_args()
    torch.manual_seed(42)
    print(
        json.dumps(
            benchmark(args.artifact, torch.device(args.device), args.steps, args.warmup, args.graph, args.sonic_base), indent=2
        )
    )
