"""Regression tests for the Paper_baseline1 policy in imagined rollouts."""

from types import SimpleNamespace

import torch
from torch import nn

from rsl_rl.modules.perceptive_sonic_teacher import teacher_module
from rsl_rl.world_model_teacher.compact_provider import CompactInputProvider
from rsl_rl.world_model_teacher.kinematics import BodyState
from rsl_rl.world_model_teacher.policy import TeacherFFootQueryPolicy
from rsl_rl.world_model_teacher.state import PhysicalState


class TestSonicBackbone(nn.Module):
    """Deterministic backbone stub with the released SONIC tensor interfaces."""

    __test__ = False
    latent_dim = 64

    def __init__(self, **_kwargs):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def encode_pre_quant(self, data):
        return data["motion"][:, :2, :32].unsqueeze(1) * self.scale

    def quantize(self, latent):
        return latent

    def decode(self, latent, data, **_kwargs):
        return latent[:, 0, 0, :29] + data["proprio_seq"][:, -1, :29]

    def action_and_reference_latent(self, history, reference):
        data = {"motion": reference, "proprio_seq": history}
        latent = self.encode_pre_quant(data)
        return self.decode(latent, data), latent


def test_footq_mean_matches_original_teacher_and_backpropagates(monkeypatch):
    monkeypatch.setattr(teacher_module, "FrozenSonicBackbone", TestSonicBackbone)
    original = teacher_module.PerceptiveSonicTeacherModule(
        perceptive_obs_cfg={
            "height_map_shape": (16, 16), "actor_obs_dim": 93, "sequence_length": 10,
            "proprio_seq_dim": 93, "sequence_center_index": -1, "foot_xy_dim": 70,
        },
        env_config={"unused_by_stub": True},
        obs_dim_dict={"actor_obs": 930},
        num_joint_actions=29,
        adaptor_hidden_dims=(2048, 1024, 1024),
        adaptor_embed_dim=256,
        cross_attn_query="foot_xy_dual",
        residual_scale=1.0,
    )
    with torch.no_grad():
        original.adaptor.out_proj.weight.normal_(std=0.01)
    wm_policy = TeacherFFootQueryPolicy(TestSonicBackbone()).train()
    wm_policy.actor.perceptive_encoder.load_state_dict(original.perceptive_encoder.state_dict())
    wm_policy.actor.adaptor.load_state_dict(original.adaptor.state_dict())

    history = torch.randn(2, 10, 93)
    reference = torch.randn(2, 10, 64, requires_grad=True)
    height = torch.randn(2, 1, 16, 16, requires_grad=True)
    feet = torch.randn(2, 10, 7, requires_grad=True)
    original_inputs = {
        "proprio_seq": history, "motion": reference, "height_map": height,
        "foot_xy_scanner": feet,
    }
    expected = original(original_inputs)
    actual = wm_policy(history, reference, height, foot_history=feet)
    torch.testing.assert_close(actual.residual, expected["delta_a"])
    torch.testing.assert_close(actual.action, original.residual_to_joint_actions(expected["delta_a"]))
    actual.residual.square().mean().backward()
    assert wm_policy.base.scale.grad is None and not wm_policy.base.training
    for value in (height, feet, reference):
        assert torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0


def test_footq_queries_use_torso_yaw_and_pelvis_frame_velocity():
    rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    state = PhysicalState(torch.zeros(1, 3), rotation, torch.zeros(1, 3),
                          torch.tensor([[0.0, 0.0, 4.0]]), torch.zeros(1, 29), torch.zeros(1, 29))
    positions = torch.tensor([[[1.0, 2.0, 1.0], [2.0, 3.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.5]]],
                             requires_grad=True)
    velocities = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 3.0, 0.0]]])
    bodies = BodyState(positions, rotation[:, None].expand(-1, 4, -1, -1),
                       velocities, torch.zeros_like(velocities))
    defaults = SimpleNamespace(default_position=state.joint_position, default_velocity=state.joint_velocity)
    provider = CompactInputProvider(None, defaults, None, body_names=(
        "torso_link", "left_ankle_roll_link", "right_ankle_roll_link", "pelvis",
    ))
    query = provider.foot_query(state, bodies)
    torch.testing.assert_close(query, torch.tensor([[1.0, -1.0, 0.0, 1.0, 3.0, -2.0, 4.0]]))
    query.square().sum().backward()
    assert positions.grad.abs().sum() > 0
