# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""BPTT/TD(lambda), policy history, immutable frozen weights and checkpoint state."""

from dataclasses import replace
import io

import pytest
import torch
from torch import nn

from test_world_model_teacher_hybrid_reward import fixture
from rsl_rl.world_model_teacher import (
    ResidualActor, ResidualActorConfig, WorldModelTeacherPolicy, ValueCritic, critic_features,
    TeacherFInputProvider, ImaginedStart, ImaginedUpdateConfig, imagined_actor_critic_update,
    td_lambda_targets, JointWorldModel, WorldModelConfig, HybridReward, RewardInputLayout,
)
from rsl_rl.world_model_teacher.policy import term_major_history
from rsl_rl.world_model_teacher.trainer import frozen_parameters
from rsl_rl.world_model_teacher.checkpoint import save_checkpoint, load_checkpoint
from rsl_rl.world_model_teacher.reward_contract import CONTEXT_FIELDS, MEMORY_FIELDS


def test_policy_history_term_order_and_lambda_targets():
    history = torch.arange(10*93).reshape(1, 10, 93).float()
    expected = torch.cat([history[..., start:end].flatten(-2) for start, end in ((0, 3), (3, 32), (32, 61), (61, 90), (90, 93))], -1)
    torch.testing.assert_close(term_major_history(history), expected)
    targets = td_lambda_targets(torch.tensor([[1.], [2.]]), torch.tensor([[0.], [1.]]),
                                torch.tensor([[3.], [4.], [5.]]), .9, .8)
    torch.testing.assert_close(targets, torch.tensor([[3.16], [2.]]))


def test_freeze_flags_restore_after_exception():
    module = nn.Linear(2, 1)
    with pytest.raises(RuntimeError):
        with frozen_parameters(module):
            assert all(not p.requires_grad for p in module.parameters())
            raise RuntimeError("test")
    assert all(p.requires_grad for p in module.parameters())


class SmallFrozenBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(93+64, 29)

    def forward(self, history, reference):
        return self.net(torch.cat((history[:, -1], reference[:, 0]), -1))


def test_actor_critic_updates_preserve_wm_base_and_input_gradient(fixture):
    old_hybrid, state, fields, _ = fixture
    state = type(state)(*(value.float() for value in state))
    fields = {name: value.float() for name, value in fields.items()}
    fields["future_reference"] = fields["future_reference"][:, :1].expand(-1, 10, -1, -1).clone()
    fields["future_joint_reference"] = torch.zeros(3, 10, 58)
    fields["joint_defaults"] = torch.zeros(3,2,29)
    fields["episode_clock"] = torch.tensor([[0., 1000., 200.]]).expand(3, -1).clone()
    layout = RewardInputLayout.resolve(fields, old_hybrid.layout.reward_names)
    hybrid = HybridReward(layout, old_hybrid.kinematics.float(), reference_body_names=old_hybrid.kinematics.body_names,
                          terms=old_hybrid.terms, step_dt=.02)
    context, memory = layout.pack(fields)
    provider = TeacherFInputProvider(layout, torch.zeros(3, 29))
    geometry = torch.randn(3, 1, 2, 2)
    history = provider.proprio(state, fields["previous_action"])[:, None].expand(-1, 10, -1).clone()
    policy = WorldModelTeacherPolicy(SmallFrozenBase(), ResidualActor(ResidualActorConfig(geometry_dim=4, hidden_dims=(32, 32))))
    model = JointWorldModel(WorldModelConfig(context_dim=context.shape[-1], memory_dim=memory.shape[-1], control_dim=29,
                                            latent_shape=(1, 2, 2), hidden_dims=(32,)))
    for head in (model.state_head, model.reward_head, model.geometry_head, model.memory_head):
        nn.init.normal_(head.weight, std=.01)
    critic = ValueCritic(critic_features(state, geometry, context, memory).shape[-1], hidden_dims=(32, 16))
    old_model = {name: value.clone() for name, value in model.named_parameters()}
    old_base = {name: value.clone() for name, value in policy.base.named_parameters()}
    old_actor = policy.actor.net[-1].weight.detach().clone()
    actor_opt = torch.optim.Adam(policy.actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    result = imagined_actor_critic_update(model, hybrid, policy, critic, provider, ImaginedStart(state, geometry, memory, history),
        context[None].expand(4, -1, -1), actor_opt, critic_opt, ImaginedUpdateConfig(critic_epochs=2, critic_minibatches=4))
    assert result["first_action_grad_norm"] > 0 and result["critic_samples"] == 9
    assert torch.isfinite(result["actor_loss"]) and torch.isfinite(result["critic_loss"])
    assert critic.norm.count == 12
    assert not torch.equal(policy.actor.net[-1].weight, old_actor)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, old_model[name], atol=0, rtol=0)
        assert parameter.grad is None and parameter.requires_grad
    for name, parameter in policy.base.named_parameters():
        torch.testing.assert_close(parameter, old_base[name], atol=0, rtol=0)
        assert not parameter.requires_grad and parameter.grad is None
    new_memory = provider.advance_memory(memory*0, memory)
    clock = layout.unpack(new_memory, MEMORY_FIELDS)["episode_clock"]
    torch.testing.assert_close(clock[:, 0], torch.ones(3))
    torch.testing.assert_close(clock[:, 2], torch.ones(3)*199)


def test_checkpoint_optimizer_rng_and_raw_replay_roundtrip(tmp_path):
    from test_world_model_teacher_collection import replay_config, transition
    from rsl_rl.world_model_teacher import WorldModelReplay
    replay = WorldModelReplay(replay_config(steps=3), schema_id="checkpoint_test")
    for tick in range(4):
        replay.add(transition(replay, tick), schema_id=replay.schema_id)
    expected_window = replay.windows(torch.tensor([0]), torch.tensor([0]), 3)
    net = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    net(torch.ones(2, 2)).sum().backward()
    optimizer.step()
    expected = net.weight.detach().clone()
    path = tmp_path/"state.pt"
    metadata = {"schema": "unit_test", "reward_terms": ("is_terminated",)}
    save_checkpoint(path, {"model": net}, {"model": optimizer}, metadata=metadata, iteration=7, replay=replay)
    expected_random = torch.rand(3)
    with torch.no_grad(): net.weight.add_(3)
    iteration = load_checkpoint(path, {"model": net}, {"model": optimizer}, metadata=metadata, replay=replay)
    assert iteration == 7
    torch.testing.assert_close(net.weight, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.rand(3), expected_random, atol=0, rtol=0)
    actual_window = replay.windows(torch.tensor([0]), torch.tensor([0]), 3)
    for name in expected_window:
        torch.testing.assert_close(actual_window[name], expected_window[name])
    with pytest.raises(ValueError, match="metadata"):
        load_checkpoint(path, {"model": net}, {"model": optimizer}, metadata={})
