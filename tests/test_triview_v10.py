"""V10 temporal depth, response labels and independent gradient normalization."""

from types import SimpleNamespace

import torch
from torch import nn

from triview.rssm import vision
from triview.rssm.decoders import SensorModel, V1Config
from triview.rssm.replay import DepthReplay
from triview.training.compact_replay import CompactReplayConfig
from triview.training.physical_rollout import initial_belief
from triview.training.response import PairReplay, calibrate, directions, merge_gradients
from triview.training.v1_loss import response_loss


def test_student_crop_noise_and_fractional_delay():
    raw = torch.linspace(-1.0, 3.0, 36 * 64).reshape(1, 36, 64)
    expected = (raw[:, 18:, 16:48] / 2.5).clamp(0.0, 1.0)
    torch.testing.assert_close(vision.normalize(raw), expected)
    kernel = torch.arange(-1, 2).square().float().mul(-0.5).softmax(0)
    ref = torch.nn.functional.conv2d(
        torch.nn.functional.pad(raw[:, None], (1,) * 4, mode="reflect"),
        torch.outer(kernel, kernel)[None, None],
    )
    torch.testing.assert_close(vision.blur(raw), ref[:, 0])
    x = torch.tensor([[[0.1, 0.11, 1.0, 2.2], [0.1, 0.3, 0.12, 2.0]]])
    out = vision.stereo(x, 0.5, 0.5, torch.zeros_like(x), torch.ones_like(x), 0.25)
    torch.testing.assert_close(out, torch.tensor([[[0.25, 3000.0, 1.01, 2.24], [0.25, 0.31, 0.13, 2.01]]]))
    history = torch.arange(32).expand(3, 32)[:, :, None, None].expand(-1, -1, 18, 32)
    row = vision.visible(history, torch.tensor([0.0, 0.25, 1.0]))[:, :, 0, 0]
    assert row[0].tolist() == list(range(4, 32, 3))
    assert row[1].tolist() == row[2].tolist() == list(range(3, 31, 3))


def test_depth_ring_wrap_reset_refilter_and_future_isolation():
    torch.manual_seed(17)
    cfg = CompactReplayConfig(44, 2, (16, 16), 1, 1, ("reward",), 10**7, rssm_dim=16)
    replay = DepthReplay(cfg, schema_id="camera")
    sensor = SensorModel(V1Config(("l", "r"), (0, 1), (), 4, memory_dim=16, latent_dim=5, student_depth=True))
    frames = torch.zeros(2, 32, 18, 32)
    delay = torch.tensor([0.0, 0.5])
    online = []
    memory = torch.zeros(2, 16)
    for t in range(184):
        clock = torch.tensor([t, t if t < 164 else t - 164])
        fresh = clock % 2 == 0
        image = torch.full((2, 18, 32), t / 200)
        frames = vision.push(frames, image, fresh, clock == 0)
        row = {k: torch.zeros_like(v[0]) for k, v in replay.data.items() if k != "frame_id"}
        row.update(
            camera_step=clock,
            image=image,
            episode_step=clock,
            delay=delay,
            rssm_h_in=memory.detach(),
            valid=torch.ones(2, dtype=torch.bool),
            continuation=torch.tensor([True, t != 163]),
            episode_id=torch.tensor([0, int(t >= 164)]),
        )
        replay.add(row, schema_id="camera")
        with torch.no_grad():
            belief = sensor.observe(memory, row["sensor"], vision.visible(frames, delay))
            online.append(belief)
            memory = sensor.commit(belief, row["action"], ~row["continuation"])
    copy = DepthReplay(cfg, schema_id="camera")
    copy.load_state_dict(replay.state_dict())
    for t in (140, 163, 164, 181, 182, 183):
        starts = torch.tensor([t - 140] * 2)
        prefix, _ = copy.filter_prefix(starts, torch.arange(2), "cpu")
        if t == 140:
            torch.testing.assert_close(prefix[4][:, :-32], prefix[4][:, -32:-31].expand(-1, 16, -1, -1))
        torch.testing.assert_close(initial_belief(sensor, prefix), online[t], atol=2.0e-6, rtol=1.0e-5)
    batch = replay.dynamics_windows(torch.tensor([22, 22]), torch.arange(2), 5, "cpu")
    assert batch.depth_valid.tolist() == [[False, True, False, True, False], [False] * 5]
    assert not batch.next_depth[~batch.depth_valid].any()
    assert batch.next_depth[0, 1, 0] == 0.82
    copy.frames[copy.last % len(copy.frames), torch.arange(2)] = 0.999
    prefix, _ = copy.filter_prefix(torch.tensor([41, 41]), torch.arange(2), "cpu")
    torch.testing.assert_close(initial_belief(sensor, prefix), online[181])


def test_depth_controller_reuses_frames_and_resets_only_requested_rows():
    from triview.rssm.controller import DepthController, TrajectoryPolicy

    class Base(nn.Module):
        def forward(self, history, reference):
            return history.new_zeros(len(history), 29)

    cfg = V1Config(("l", "r"), (0, 1), (), 4, memory_dim=16, latent_dim=5, student_depth=True)
    controller = DepthController(SensorModel(cfg), TrajectoryPolicy(Base(), cfg, SimpleNamespace(steps=1)))
    cache = controller.initial(2)
    executed = torch.ones(2, 29)
    for value, reset, fresh in [(1.0, [True, True], [True, True]), (2.0, [False, True], [False, True])]:
        _, *cache = controller(
            *cache,
            executed,
            torch.tensor(reset),
            torch.zeros(2, 64),
            torch.full((2, 36, 64), value),
            torch.zeros(2, 10, 64),
            torch.tensor(fresh),
            torch.tensor([0.0, 0.5]),
        )
    torch.testing.assert_close(cache[-1][0], torch.full_like(cache[-1][0], 0.4))
    torch.testing.assert_close(cache[-1][1], torch.full_like(cache[-1][1], 0.8))
    torch.testing.assert_close(cache[2][:, -1, 61:90], torch.stack((executed[0], executed[1] * 0)))


def test_pair_replay_masks_missing_groups_and_restores_rng():
    before = torch.random.get_rng_state()
    replay = PairReplay("cpu", 11, capacity=12)
    replay.steps = 7
    for _ in range(3):
        replay.add(
            dict(
                sonic=torch.tensor([True, False, False]),
                valid=torch.tensor([False, True, False]),
                direction=directions(3, replay.generator, "cpu"),
            )
        )
    assert torch.equal(before, torch.random.get_rng_state())
    saved = replay.state_dict()
    sample = replay.sample()
    assert sample["valid"].tolist() == [False, False, True, True, True, False, False, False]
    assert sample["direction"][sample["valid"]].abs().eq(1).all()
    other = PairReplay("cpu", 43, capacity=12)
    other.load_state_dict(saved)
    assert other.steps == 7
    torch.testing.assert_close(other.sample(), sample)
    x = torch.tensor([[1.0] * 3 + [2.0] * 3 + [3.0] * 29, [float("nan")] * 35])
    scales, noise = calibrate(x, x / 10, torch.tensor([True, False]))
    torch.testing.assert_close(scales, torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(noise, scales / 10)


class ResponseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dynamics = nn.Module()
        self.dynamics.trunk = nn.Linear(29, 4)
        self.dynamics.increment = nn.Linear(4, 35)
        self.dynamics.contact = nn.Linear(4, 2)

    def dynamics_step(self, state, previous, action, xi, task, *, observation):
        assert torch.isfinite(action).all() and not action.requires_grad
        x = self.dynamics.trunk(action / 3.0).tanh()
        return SimpleNamespace(increment=self.dynamics.increment(x), valid=observation)


def pairs(n, valid):
    x = torch.ones(n, 29)
    return dict(
        valid=valid,
        state=torch.zeros(n, 71),
        previous_action=x,
        xi=x.new_zeros(n, 33),
        plus=x.requires_grad_(),
        minus=-x,
        target=torch.ones(n, 35, requires_grad=True),
    )


def geometry(ok):
    return SimpleNamespace(terrain_contact_observation=lambda state, xi: ok)


def test_response_is_first_order_detached_group_mean_and_empty_safe():
    model = ResponseModel()
    p = pairs(3, torch.tensor([True, False, True]))
    p["plus"].detach()[1] = float("nan")
    task = geometry(torch.tensor([True, True, False]))
    scales = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
    p.update(switched=torch.tensor([True, False, True]), saturated=torch.tensor([False, True, True]))
    loss, count, metrics = response_loss(model, task, p, scales)
    assert metrics["switched_count"] == 1 and metrics["saturated_count"] == 0
    torch.testing.assert_close(metrics["switched_loss"], loss.detach())
    assert metrics["saturated_loss"] == 0
    assert count == 1
    x = torch.ones(1, 29) / 3

    def f(a):
        return model.dynamics.increment(model.dynamics.trunk(a).tanh())

    ref = f(x) - f(-x) - 1
    units = scales.detach().repeat_interleave(torch.tensor([3, 3, 29]))
    values = torch.nn.functional.smooth_l1_loss(ref / units, torch.zeros_like(ref), reduction="none")
    torch.testing.assert_close(loss, sum(g.mean() for g in values.split((3, 3, 29), -1)) / 3)
    loss.backward()
    assert p["plus"].grad is p["target"].grad is scales.grad is None
    assert model.dynamics.contact.weight.grad is None and model.dynamics.trunk.weight.grad.norm() > 0.0
    saved = model.dynamics.trunk.weight.grad.clone()
    p["valid"].zero_()
    metrics = merge_gradients(model, task, p, scales, 0.1, audit=True)
    assert metrics["response/global_valid"] == 0 and metrics["response/loss"] == 0
    torch.testing.assert_close(model.dynamics.trunk.weight.grad, saved)


def _distributed_response(rank, rendezvous):
    import torch.distributed as dist
    from triview.training.distributed import average_gradients

    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(123)
        model = ResponseModel()
        params = list(model.dynamics.trunk.parameters()) + list(model.dynamics.increment.parameters())
        for first, second in ((0, 8), (1, 7), (0, 0)):
            valid = torch.arange(8) < (second if rank else first)
            x = pairs(8, valid)
            x["target"] = x["target"] * (1 + rank)
            for p in params:
                p.grad = torch.full_like(p, 1.0 + 2 * rank)
            merge_gradients(model, geometry(valid), x, torch.ones(3), 0.1, audit=True)
            average_gradients(params)
            mask = torch.cat((torch.arange(8) < first, torch.arange(8) < second))
            all_pairs = pairs(16, mask)
            all_pairs["target"].detach()[8:] *= 2
            total, count, _ = response_loss(model, geometry(mask), all_pairs, torch.ones(3))
            expected = torch.autograd.grad(0.1 * total / count.clamp_min(1), params)
            for p, ref in zip(params, expected):
                torch.testing.assert_close(p.grad, 2 + ref)
    finally:
        dist.destroy_process_group()


def test_distributed_response_matches_concatenated_pairs(tmp_path):
    torch.multiprocessing.spawn(_distributed_response, args=(str(tmp_path / "gloo"),), nprocs=2)
