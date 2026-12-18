# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Representation update contracts, exercised without Isaac or PPO imports.

Run with PYTHONPATH=$PWD/rsl_rl in the supermimic environment.
"""

import torch
import pytest

from rsl_rl.world_model_teacher import (
    GeometryAutoencoder, GeometryConfig, geometry_reconstruction_loss,
)


def test_geometry_update_reencodes_both_transition_ends_without_graph():
    torch.manual_seed(7)
    model = GeometryAutoencoder(GeometryConfig(height_shape=(13, 19)))
    height = torch.randn(2, 3, 13, 19, requires_grad=True)
    next_height = torch.randn_like(height)
    old, _ = model.reencode_transitions(height, next_height)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    optimizer.zero_grad()
    losses = model.reconstruction_loss(height)
    losses["loss"].backward()
    assert height.grad is None
    for network in (model.encoder, model.decoder):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())
        assert sum(p.grad.abs().sum() for p in network.parameters()) > 0
    optimizer.step()
    current, following = model.reencode_transitions(height, next_height)
    assert current.shape == (2, 3, 16, 4, 4)
    assert not torch.allclose(old, current)
    torch.testing.assert_close(current, model.encode(height))
    torch.testing.assert_close(following, model.encode(next_height))
    assert current.grad_fn is None and following.grad_fn is None
    assert model.decode(current).shape == height.shape
    # A downstream WM loss may train the WM, but cannot update the encoder.
    model.zero_grad(set_to_none=True)
    downstream = torch.nn.Linear(256, 1)
    downstream(current.flatten(-3)).sum().backward()
    assert downstream.weight.grad is not None
    assert all(p.grad is None for p in model.parameters())


def test_reconstruction_mse_scale_reduction_and_detached_target():
    target = torch.zeros(2, 3, 4, 6, requires_grad=True)
    prediction = torch.full_like(target, 2., requires_grad=True)
    loss = geometry_reconstruction_loss(prediction, target)
    torch.testing.assert_close(loss["height_mse"], torch.tensor(4.))
    torch.testing.assert_close(loss["edge_mse"], torch.tensor(0.))
    torch.testing.assert_close(loss["loss"], torch.tensor(4.))
    loss["loss"].backward()
    assert target.grad is None
    torch.testing.assert_close(prediction.grad, torch.full_like(prediction, 4./prediction.numel()))
    step = torch.zeros_like(target)
    step[..., 3:] = 1
    loss = geometry_reconstruction_loss(step, target, edge_weight=.5)
    torch.testing.assert_close(loss["height_mse"], torch.tensor(.5))
    torch.testing.assert_close(loss["edge_mse"], torch.tensor(.2))
    torch.testing.assert_close(loss["loss"], torch.tensor(.6))
    # A vertical discontinuity exercises the other grid axis; amplitude 2
    # distinguishes squared differences from the old L1 operator.
    vertical = torch.zeros(1,4,6)
    vertical[...,2:,:] = 2
    loss = geometry_reconstruction_loss(vertical, torch.zeros_like(vertical), edge_weight=.75)
    torch.testing.assert_close(loss["height_mse"], torch.tensor(2.))
    torch.testing.assert_close(loss["edge_mse"], torch.tensor(4./3))
    torch.testing.assert_close(loss["loss"], torch.tensor(3.))


def test_invalid_scanner_shapes_fail_explicitly():
    with pytest.raises(ValueError):
        GeometryConfig(height_shape=(1, 19))
    model = GeometryAutoencoder(GeometryConfig(height_shape=(13, 19)))
    with pytest.raises(ValueError):
        model.encode(torch.zeros(2, 247))
    with pytest.raises(ValueError):
        model.reencode_transitions(torch.zeros(2, 13, 19), torch.zeros(3, 13, 19))
