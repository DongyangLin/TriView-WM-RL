"""Compare four sensor priors against real no-exploration Newton decisions."""

import torch

from triview.rssm import vision
from triview.rssm.model import Belief


@torch.no_grad()
def prediction_errors(sensor, depth, snapshot, path, frames):
    """Teacher forcing is confined to this audit. Neither branch consumes future observations."""
    report = {}
    for name, closed in (("executed", False), ("closed_loop", True)):
        b = Belief(*snapshot.belief[:2])
        images, phase, delay = snapshot.camera
        visual = snapshot.belief.visual
        for k, (truth, posterior, feature, base, action, live) in enumerate(frames[1:], 1):
            if closed:
                h = path.memory[:, k - 1]
                b = Belief(h, path.latent[:, k - 1])
            else:
                h = sensor.advance(b, frames[k - 1][4])
                b = Belief(h, sensor.prior(h).mean)
            fresh = phase.bool()
            images = vision.push(images, depth(h).reshape(-1, 18, 32), fresh, torch.zeros_like(fresh))
            phase = 1 - phase
            visual = torch.where(fresh[:, None], sensor.encode(vision.visible(images, delay)), visual)
            row = report[f"{name}_h{k}"] = dict(samples=int(live.sum()))
            if not live.any():
                continue

            def mae(x):
                return float(x[live].abs().mean())

            row.update(proprio=mae(sensor.proprio(h) - truth), prior=mae(b.latent - posterior),
                       visual=mae(visual - feature))
            if closed and k < 4:
                u, a = path.bases[:, k - 1], path.actions[:, k]
                row.update(base=mae(u - base), residual=mae((a - u) - (action - base)), action=mae(a - action))
    return report


def benchmark(checkpoint, sonic_base, cycles):
    """One robot, including feedback, image processing, base, RSSM, decision and scoring."""
    from time import perf_counter

    from scripts.export import load_controller
    from triview.evaluation.value_step import calibrate

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if saved["metadata"]["runner_version"] != 15:
        raise ValueError("Expected a v1.15 safety checkpoint")
    controller = load_controller(saved, sonic_base).cuda()
    p90 = calibrate(saved, controller)
    data = saved["replay"]["data"]
    n = min(saved["replay"]["size"], cycles + 20)
    rows = slice(-n, None)  # Checkpoints store the control rows in chronological order.
    env = 1
    frames, commands, delay, step = (data[k][rows, env].cuda() for k in ("sensor", "task_command", "delay", "camera_step"))
    images = saved["replay"]["camera_frames"]
    image = images[data["frame_id"][rows, env] % len(images), env].cuda()
    raw = image.new_zeros(n, 36, 64)
    raw[:, 18:36, 16:48] = image * 2.5
    obs = torch.cat((frames[:, :61], frames[:, -3:]), -1)
    samples = list(zip(frames[:, 61:90].split(1), (step == 0).split(1), obs.split(1), raw.split(1),
                       commands.split(1), (step % 2 == 0).split(1), delay.split(1)))
    report = dict(gpu=torch.cuda.get_device_name(), cycles=cycles, p90=p90)
    for mode, ref in (("score", None), ("bounded", p90)):
        controller.reference = ref
        cache = controller.initial(1)
        for args in samples[:10]:
            controller.use_graph = False
            expected = controller(*cache, *args), controller.prediction, controller.score, controller.metrics
            controller.use_graph = True
            actual = controller(*cache, *args), controller.prediction, controller.score, controller.metrics
            torch.testing.assert_close(actual, expected)
            cache = actual[0][1:]
        times = []
        for i in range(cycles + 20):
            if i == 20:
                torch.cuda.reset_peak_memory_stats()
            args = samples[i % n]
            torch.cuda.synchronize()
            start = perf_counter()
            _, *cache = controller(*cache, *args)
            torch.cuda.synchronize()
            if i >= 20:
                times.append(1000 * (perf_counter() - start))
        ms = torch.tensor(times)
        report[mode] = dict(p50_ms=float(ms.quantile(.5)), p99_ms=float(ms.quantile(.99)),
                            over_20ms=float((ms > 20).float().mean()),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated())
    return report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sonic-base", type=Path, default=Path(".cache/sonic_release_g1.pt"))
    parser.add_argument("--cycles", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.checkpoint, args.sonic_base, args.cycles), indent=2))
