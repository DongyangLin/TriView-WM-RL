# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Physical integration, real-window fitting and frozen-WM BPTT contracts."""

from dataclasses import replace

import pytest
import torch

from rsl_rl.world_model_teacher import (
    JointWorldModel, PhysicalState, WorldModelBatch, WorldModelConfig,
    flatten_state, unflatten_state, update_world_model_normalizers, world_model_multistep_loss,
)
from rsl_rl.world_model_teacher.rotations import so3_exp, so3_log
from rsl_rl.world_model_teacher.state import integrate_state, invariant_features, local_state_difference
from rsl_rl.world_model_teacher.world_model import RunningNorm
from rsl_rl.world_model_teacher.reward_partition import LEARNED_REWARD_TERMS


def physical(*shape, dtype=torch.float32):
    return PhysicalState(torch.zeros(*shape, 3, dtype=dtype),
                         torch.eye(3, dtype=dtype).expand(*shape, 3, 3).clone(),
                         torch.zeros(*shape, 3, dtype=dtype), torch.zeros(*shape, 3, dtype=dtype),
                         torch.zeros(*shape, 29, dtype=dtype), torch.zeros(*shape, 29, dtype=dtype))


def tiny_model():
    return JointWorldModel(WorldModelConfig(context_dim=4, latent_shape=(2, 2, 2), hidden_dims=(32, 32)))


def windows():
    state = physical(2, 3)
    batch = WorldModelBatch(state, PhysicalState(*(v.clone() for v in state)),
                           torch.zeros(2, 3, 2, 2, 2), torch.zeros(2, 3, 2, 2, 2),
                           torch.zeros(2, 3, 29), torch.zeros(2, 3, 4),
                           torch.tensor([[1., 100., 100.], [2., 3., 100.]]),
                           torch.tensor([[True, False, False], [False, False, False]]),
                           torch.tensor([[True, False, False], [False, True, False]]),
                           torch.ones(2, 3, dtype=torch.bool))
    batch.reward_components = batch.reward[..., None].expand(2, 3, len(LEARNED_REWARD_TERMS)).clone()
    batch.reward_term_names = LEARNED_REWARD_TERMS
    batch.reward = batch.reward_components.sum(-1)
    return batch


def test_local_increment_roundtrip_and_global_xy_yaw_equivariance():
    torch.manual_seed(3)
    state = physical(4, dtype=torch.float64)
    state = state._replace(position=torch.randn(4, 3, dtype=torch.float64),
                           rotation=so3_exp(torch.randn(4, 3, dtype=torch.float64) * .3))
    delta = torch.randn(4, 70, dtype=torch.float64) * .05
    next_state = integrate_state(state, delta)
    torch.testing.assert_close(local_state_difference(state, next_state), delta, atol=1e-9, rtol=1e-8)
    packed = flatten_state(next_state)
    assert packed.shape == (4, 71)
    for actual, expected in zip(unflatten_state(packed), next_state):
        torch.testing.assert_close(actual, expected)
    yaw = so3_exp(torch.tensor([0., 0., .8], dtype=torch.float64))
    shift = torch.tensor([3., -2., 0.], dtype=torch.float64)

    def transform(s):
        p, R, v, w, q, qd = s
        return PhysicalState(p @ yaw.T + shift, yaw @ R, v @ yaw.T, w @ yaw.T, q, qd)

    torch.testing.assert_close(invariant_features(transform(state)), invariant_features(state))
    for actual, expected in zip(integrate_state(transform(state), delta), transform(next_state)):
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("angle", [0., 1e-7, 0.5, 3.141592 - 1e-4])
def test_rotation_log_exp_gradients_at_zero_and_near_pi(angle):
    vector = torch.tensor([[angle, 0., 0.]], dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(so3_log(so3_exp(vector)), vector, atol=1e-9, rtol=1e-7)
    assert torch.autograd.gradcheck(lambda x: so3_log(so3_exp(x)), (vector,), atol=2e-5)


def test_running_norm_partition_merge_and_checkpoint():
    torch.manual_seed(1)
    samples = torch.randn(13, 5)
    norm, merged = RunningNorm(5), RunningNorm(5)
    norm.update(samples)
    merged.update(samples[:4])
    merged.update(samples[4:])
    for name in ("mean", "var", "count"):
        torch.testing.assert_close(getattr(norm, name), getattr(merged, name))
    torch.testing.assert_close(norm.mean, samples.mean(0))
    torch.testing.assert_close(norm.var, samples.var(0, unbiased=False))
    restored = RunningNorm(5)
    restored.load_state_dict(merged.state_dict())
    before = restored.count.clone()
    torch.testing.assert_close(restored.denormalize(restored(samples)), samples)
    torch.testing.assert_close(before, restored.count)
    restored.update(torch.empty(0, 5))
    torch.testing.assert_close(before, restored.count)


def test_terminal_targets_kept_timeout_not_failure_and_nan_padding_excluded():
    model, batch = tiny_model(), windows()
    expected = torch.tensor([[True, False, False], [True, True, False]])
    assert torch.equal(batch.mask(), expected)
    for name in ("geometry", "next_geometry", "action", "context", "reward"):
        getattr(batch, name)[~expected] = float("nan")
    for state in (batch.state, batch.next_state):
        for value in state:
            value[~expected] = float("nan")
    batch.geometry.requires_grad_()
    batch.next_geometry.requires_grad_()
    batch.action.requires_grad_()
    batch.context.requires_grad_()
    batch.reward.requires_grad_()
    loss = world_model_multistep_loss(model, batch)
    assert loss["valid_transitions"] == 3
    torch.testing.assert_close(loss["reward_mse"], torch.tensor(14 / 3))
    torch.testing.assert_close(loss["termination_bce"], torch.tensor(2.).log())
    loss["loss"].backward()
    # Only first transition of first row is a physical failure; timeout is 0.
    torch.testing.assert_close(model.termination_head.bias.grad, torch.tensor([1 / 6]))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for name in ("geometry", "next_geometry", "action", "context", "reward"):
        assert getattr(batch, name).grad is None
    update_world_model_normalizers(model, batch)
    for norm in (model.input_norm, model.increment_norm, model.geometry_norm, model.reward_norm):
        assert norm.count == 3
        assert torch.isfinite(norm.mean).all() and torch.isfinite(norm.var).all()
    torch.testing.assert_close(model.reward_norm.mean, torch.full((len(LEARNED_REWARD_TERMS),), 2.))


def test_invalid_gap_cuts_window_and_bad_batches_fail():
    model, batch = tiny_model(), windows()
    batch.valid[1, 1] = False
    batch.episode_end[1] = False
    assert torch.equal(batch.mask(), torch.tensor([[True, False, False], [True, False, False]]))
    with pytest.raises(ValueError, match="no valid transitions"):
        world_model_multistep_loss(model, replace(batch, valid=torch.zeros_like(batch.valid)))
    with pytest.raises(ValueError, match="must also end"):
        replace(batch, episode_end=torch.zeros_like(batch.episode_end)).mask()


def test_multistep_is_recursive_and_final_reward_backpropagates_to_first_action():
    torch.manual_seed(11)
    model = tiny_model()
    # Nonzero fitted heads are necessary: source zero initialization deliberately
    # has no action sensitivity until the model starts fitting real transitions.
    for head in (model.state_head, model.geometry_head, model.reward_head, model.termination_head):
        torch.nn.init.normal_(head.weight, std=.05)
    model.requires_grad_(False)
    saved_stats = {name: value.clone() for name, value in model.named_buffers()}
    actor = torch.nn.Linear(71 + 8, 29)
    state = physical(2)
    geometry = torch.randn(2, 2, 2, 2)
    context = torch.zeros(2, 4)
    actions = []
    for _ in range(3):
        action = actor(torch.cat((invariant_features(state), geometry.flatten(-3)), -1))
        action.retain_grad()
        actions.append(action)
        prediction = model(state, geometry, action, context)
        state, geometry = prediction.state, prediction.geometry
    # Last reward only: first-action gradient requires an unbroken dynamics graph.
    (-prediction.learned_reward.mean()).backward()
    assert actions[0].grad.abs().sum() > 0
    assert torch.isfinite(actor.weight.grad).all() and actor.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    for name, value in model.named_buffers():
        torch.testing.assert_close(value, saved_stats[name])


def test_multistep_fit_updates_heads_and_model_checkpoint_roundtrip():
    torch.manual_seed(13)
    model, batch = tiny_model(), windows()
    batch.geometry.normal_()
    batch.next_geometry.normal_()
    batch.next_state.joint_position[..., 0] = .1
    update_world_model_normalizers(model, batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    old = {name: p.detach().clone() for name, p in model.named_parameters()}
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = world_model_multistep_loss(model, batch)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    for name in ("state_head.weight", "geometry_head.weight", "reward_head.weight", "termination_head.weight"):
        assert not torch.equal(dict(model.named_parameters())[name], old[name])
    assert not torch.equal(model.trunk[0].weight, old["trunk.0.weight"])
    restored = tiny_model()
    restored.load_state_dict(model.state_dict())
    for name, value in model.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(restored.state_dict()[name], value)
        else:
            assert restored.state_dict()[name] == value


def test_supervised_rollout_does_not_teacher_force_intermediate_state_or_geometry():
    torch.manual_seed(21)
    model, batch = tiny_model(), windows()
    batch.terminated.zero_()
    batch.episode_end.zero_()
    for head in (model.state_head, model.geometry_head, model.reward_head):
        torch.nn.init.normal_(head.weight, std=.02)
    expected = world_model_multistep_loss(model, batch)
    # Intermediate REAL inputs cannot affect the recursive predicted trajectory.
    # next_state/next_geometry supervision and initial inputs stay unchanged.
    batch.state.position[:, 1:] += 100
    batch.state.joint_position[:, 1:] += 20
    batch.geometry[:, 1:] += 30
    actual = world_model_multistep_loss(model, batch)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
