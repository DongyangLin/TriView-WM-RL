"""Semantic and gradient checks for event-based Teacher contact rewards."""
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch

from rsl_rl.world_model_teacher.compact_loss import (
    foot_velocity_supervision, phase_supervision, stumble_supervision,
)
from rsl_rl.world_model_teacher.compact_model import CompactModelConfig, CompactWorldModel
from rsl_rl.world_model_teacher.compact_task import advance_foot_timers

package = ModuleType("wm_v19_rewards")
package.__path__ = [str(Path(__file__).resolve().parents[2] / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic")]
sys.modules[package.__name__] = package
landing_penalty = import_module(".grounded_teacher_rewards", package.__name__).landing_penalty

PARAMS = dict(support_eps=.02, force_threshold=15., min_air_time=.08, min_support=.9)


def test_sensor_clock_uses_substeps_and_does_not_repeat_a_landing():
    # Same foot touches down at the first or fourth physics sample.
    old = torch.tensor([[[0., 0., .065, 0.], [0., 0., .065, 0.]]])
    p = torch.tensor([[[1., 1., 1., 1.], [0., 0., 0., 1.]]])
    timers, gate = advance_foot_timers(old, p, .02, .08)
    torch.testing.assert_close(timers[..., 0], torch.tensor([[.020, .005]]))
    torch.testing.assert_close(timers[..., 3], torch.tensor([[.070, .085]]))
    torch.testing.assert_close(gate, torch.tensor([[0., 1.]]))
    gaps = torch.full_like(p, .04)
    load = torch.full_like(gate, 20.)
    assert landing_penalty(gaps, load, timers, .02, PARAMS, gate).item() == 1.
    continuous, gate = advance_foot_timers(timers, torch.ones_like(p), .02, .08)
    assert not gate.any()
    assert landing_penalty(gaps, load, continuous, .02, PARAMS, gate).item() == 0.
    bounce = torch.tensor([[[1., 0., 1., 1.]]]).expand_as(timers)
    bounced, gate = advance_foot_timers(timers, bounce, .02, .08)
    assert not gate.any()
    assert (bounced[..., 3] < .08).all()
    assert landing_penalty(gaps, load, bounced, .02, PARAMS, gate).item() == 0.


def test_all_four_onsets_include_transition_substep_in_air_time():
    previous = torch.zeros(4, 2, 4)
    previous[..., 2] = torch.tensor([.060, .065, .070, .075])[:, None]
    down = torch.arange(4)[None, :] >= torch.arange(3, -1, -1)[:, None]
    contact = down.float()[:, None].expand_as(previous)
    timers, gate = advance_foot_timers(previous, contact, .02, .08)
    assert (timers[..., 3] >= .08).all() and gate.eq(1.).all()
    previous[..., 2] -= .005
    timers, gate = advance_foot_timers(previous, contact, .02, .08)
    assert (timers[..., 3] < .08).all() and gate.eq(0.).all()


def test_event_values_match_teacher_with_smooth_gradients():
    old = torch.tensor([[[0., 0., .100, 0.], [.22, 0., 0., .12]]])
    prob = torch.full((1, 2, 4), .8, requires_grad=True)
    timers, gate = advance_foot_timers(old, prob, .02, .08)
    gaps = torch.full_like(prob, .021, requires_grad=True)
    load = torch.full_like(gate, 18., requires_grad=True)
    actual = landing_penalty(gaps, load, timers, .02, PARAMS)
    predicted = landing_penalty(gaps, load, timers, .02, PARAMS, gate)
    assert actual.item() == predicted.item() == 1.
    predicted.sum().backward()
    for x in (gaps, load, prob):
        assert torch.isfinite(x.grad).all()
        assert x.grad[0, 0].abs().sum() > 0.
        assert x.grad[0, 1].count_nonzero() == 0


def test_measured_touchdown_boundaries_and_reset():
    timers = torch.tensor([[[.02, 0., 0., .08], [.005, 0., 0., .08]]])
    gaps = torch.zeros(1, 2, 10)
    gaps[..., 0] = .02  # exactly 90% support
    f = torch.full((1, 2), 100.)
    assert not landing_penalty(gaps, f, timers, .02, PARAMS).any()
    gaps[..., 1] = float("inf")
    assert landing_penalty(gaps, f, timers, .02, PARAMS).item() == 2
    assert not landing_penalty(gaps, torch.full_like(f, 15.), timers, .02, PARAMS).any()
    cold, gate = advance_foot_timers(torch.zeros_like(timers), torch.ones_like(timers), .02, .08)
    assert not gate.any()
    assert not landing_penalty(gaps, f, cold, .02, PARAMS).any()


def test_partial_sensor_labels_do_not_invent_a_preceding_phase():
    timers = torch.tensor([[[.005, 0., 0., .1], [0., .1, .010, 0.]]])
    p = torch.full_like(timers, .6, requires_grad=True)
    loss, known, labels = phase_supervision(p, timers, .02)
    assert known.tolist() == [[[False, False, True, True], [False, True, True, True]]]
    assert labels[known].tolist() == [False, True, True, False, False]
    loss.sum().backward()
    assert (p.grad[known] < 0).equal(labels[known])
    assert p.grad[~known].count_nonzero() == 0


def test_score_threshold_is_distinct_from_reward_force_threshold():
    old = torch.tensor([[[0., 0., .1, 0.], [0., 0., .1, 0.]]])
    probs = torch.tensor([[[.2]*4, [.21]*4]])
    ts, gate = advance_foot_timers(old, probs, .02, .08)
    assert ts[0, 0, 0] == 0. and ts[0, 1, 0] > 0.
    f = torch.tensor([[20., 14.]])
    # First foot has force alone, second foot has a clock edge alone.
    assert landing_penalty(torch.ones_like(probs), f, ts, .02, PARAMS, gate).item() == 0.


def test_reset_and_geometrically_impossible_substeps_are_finite():
    p = torch.zeros(2, 8, 2, 4, requires_grad=True)
    t = torch.zeros_like(p)
    t[0, :, :, 0] = .02
    loss, known, labels = phase_supervision(p, t, .02)
    assert loss.shape == (2, 8) and torch.isfinite(loss).all()
    assert known[0].all() and not known[1].any() and labels[0].all()
    assert loss[1].sum() == 0.
    loss.sum().backward()
    assert torch.isfinite(p.grad).all()


def test_velocity_tracks_loaded_foot_only_and_uses_vector_direction():
    actual = torch.tensor([[[.3, 0.], [.4, 0.]]])
    pred = (-actual).requires_grad_()
    foot_velocity_supervision(pred, actual, torch.tensor([[True, False]])).sum().backward()
    assert pred.grad[0, 0, 0] < 0
    assert pred.grad[0, 1].count_nonzero() == 0


def test_stumble_hinge_detects_both_errors_with_terrain_ratio():
    measured = torch.tensor([[[10., 0., 2.], [2., 0., 2.]]])
    pred = measured.flip(1).requires_grad_()
    ratio = torch.tensor([[3.]])
    assert stumble_supervision(measured, measured, ratio, 1.).item() == 0.
    stumble_supervision(pred, measured, ratio, 1.).sum().backward()
    assert pred.grad[0, 0, 0] < 0 < pred.grad[0, 1, 0]
    assert pred.grad[0, 0, 2] > 0 > pred.grad[0, 1, 2]
    assert stumble_supervision(pred, measured, ratio*4, 1.).item() == 0.


def test_v18_config_load_is_legacy_and_rejects_silent_objective_switch():
    cfg = CompactModelConfig(33, hidden_dims=(8,), contact_impulse=True, side_contact=True)
    model = CompactWorldModel(cfg, torch.ones(2, 29))
    old = model.get_extra_state()
    for k in ("event_touchdown", "foot_velocity_coef", "contact_phase_coef", "stumble_coef"):
        del old[k]
    model.set_extra_state(old)
    model.config = replace(cfg, event_touchdown=True)
    with pytest.raises(ValueError):
        model.set_extra_state(old)
    with pytest.raises(ValueError):
        replace(cfg, stumble_coef=-1.)
