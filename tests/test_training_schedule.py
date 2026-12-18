# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Warmup/UTD resume and replay boundaries across fresh physical trajectories."""
import pytest
import torch
from torch import nn

from triview.training import WorldModelReplay, WorldModelCollector
from triview.training.schedule import TrainingSchedule
from triview.training.checkpoint import save_checkpoint, load_checkpoint
from test_training_collection import replay_config, transition


def test_fractional_utd_warmup_and_checkpoint_resume(tmp_path):
    schedule = TrainingSchedule(utd=.4, wm_only_iters=2)
    assert [schedule.actor_enabled(i) for i in range(4)] == [False, False, True, True]
    assert schedule.collect_steps() == 2 and schedule.step_accumulator == .5
    net = nn.Linear(2, 1)
    opt = torch.optim.Adam(net.parameters())
    path = tmp_path/'state.pt'
    save_checkpoint(path, {'net': net}, {'opt': opt}, metadata={}, iteration=1, runner_state=schedule.state_dict())
    expected = [schedule.collect_steps() for _ in range(6)]
    counters = {}
    assert load_checkpoint(path, {'net': net}, {'opt': opt}, metadata={}, runner_state=counters) == 1
    resumed = TrainingSchedule(utd=.4, wm_only_iters=2)
    resumed.load_state_dict(counters)
    assert [resumed.collect_steps() for _ in range(6)] == expected == [3, 2, 3, 2, 3, 2]
    assert resumed.learning_rate(0) == pytest.approx(2e-4)
    assert resumed.learning_rate(50_000) == pytest.approx(1.1e-4)
    assert resumed.learning_rate(100_000) == pytest.approx(2e-5)
    with pytest.raises(ValueError, match='differs'):
        TrainingSchedule(utd=1.).load_state_dict(counters)


def test_reload_and_resume_do_not_splice_replay_or_policy_history():
    replay = WorldModelReplay(replay_config(steps=40), schema_id='test')
    for step in range(15):
        data = transition(replay, step)
        data['episode_id'].fill_(7)
        replay.add(data, schema_id='test')
    collector = WorldModelCollector.__new__(WorldModelCollector)
    collector.replay, collector.episode_ids = replay, torch.zeros(2, dtype=torch.long)
    collector.mark_external_reset()
    assert collector.episode_ids.eq(8).all()
    assert not replay.data['continuation'][14].any()
    assert not replay.data['episode_end'][14].any()  # no invented terminal penalty
    for step in range(12):
        data = transition(replay, step)
        data['episode_id'].copy_(collector.episode_ids)
        replay.add(data, schema_id='test')
    boundary = replay.windows(torch.tensor([14]), torch.tensor([0]), 2)
    assert boundary['valid'].tolist() == [[True, False]]
    fresh = replay.history(torch.tensor([16]), torch.tensor([0]))
    assert fresh["state"][0, :-1, 0].eq(0).all()
    assert fresh["state"][0, -1, 0] == 1
    window, history, ids = replay.sample_imagination(32, 3)
    assert window['valid'].all() and history['valid'].all()
    assert (window['episode_id'] == window['episode_id'][:, :1]).all()
    # Restored ring may retain an overwritten prefix; sampler must reject it.
    for step in range(12, 55):
        data = transition(replay, step)
        data['episode_id'].fill_(8)
        replay.add(data, schema_id='test')
    window, history, ids = replay.sample_imagination(32, 3)
    assert history['state'].shape[:2] == (32, 10)
    assert history['state'][:, -1, 0].ge(24).all()


def test_external_subset_reset_preserves_other_env_continuity():
    replay = WorldModelReplay(replay_config(steps=4), schema_id='test')
    replay.add(transition(replay, 0), schema_id='test')
    collector = WorldModelCollector.__new__(WorldModelCollector)
    collector.replay, collector.episode_ids = replay, torch.zeros(2, dtype=torch.long)
    collector.mark_external_reset([0])
    assert collector.episode_ids.tolist() == [1, 0]
    assert replay.data['continuation'][0].tolist() == [False, True]


def dense_sample(replay,batch_size,horizon,history_length=10):
    """Previous dense-candidate algorithm, including redundant clone traffic."""
    def old_windows(starts,envs,length):
        return {k:v.clone() for k,v in replay.windows(starts,envs,length).items()}
    for _ in range(8):
        count=max(batch_size*2,32)
        starts=torch.randint(replay.size-horizon,(count,))
        envs=torch.randint(replay.config.num_envs,(count,))
        window=old_windows(starts,envs,horizon+1)
        good=window['valid'].all(-1)&~window['episode_end'][:,:horizon].any(-1)&window['continuation'][:,:horizon].all(-1)
        steps=window['episode_step'][:,0]
        back=torch.minimum(torch.arange(history_length-1,-1,-1)[None],steps[:,None])
        rows=(replay.ptr-replay.size+starts[:,None]-back)%replay.config.steps
        indices=envs[:,None].expand_as(rows)
        good&=(back<=starts[:,None]).all(-1)
        good&=(replay.data['episode_id'][rows,indices]==window['episode_id'][:,:1]).all(-1)
        good&=(replay.data['episode_step'][rows,indices]==steps[:,None]-back).all(-1)
        good&=replay.data['valid'][rows,indices].all(-1)
        eligible=good.nonzero(as_tuple=True)[0]
        if eligible.numel():
            choice=eligible[torch.randint(eligible.numel(),(batch_size,))]
            starts,envs=starts[choice],envs[choice]
            result=old_windows(starts,envs,horizon+1)
            old_windows(starts,envs,1)
            history={k:v.clone() for k,v in replay.history(starts,envs,history_length).items()}
            return result,history,envs
    raise RuntimeError('No eligible benchmark starts')


def test_metadata_first_imagination_matches_dense_sampling_without_aliases():
    replay=WorldModelReplay(replay_config(steps=64),schema_id='test')
    for step in range(80):
        data=transition(replay,step)
        data['episode_id'].fill_(step//40)
        data['episode_step'].fill_(step%40)
        if step==39:
            data['episode_end'].fill_(True)
            data['continuation'].fill_(False)
        if step==50:
            data['valid'][0]=False
        replay.add(data,schema_id='test')
    torch.manual_seed(91)
    old_window,old_history,old_ids=dense_sample(replay,16,4)
    torch.manual_seed(91)
    window,history,ids=replay.sample_imagination(16,4)
    torch.testing.assert_close(ids,old_ids,atol=0,rtol=0)
    for key,value in window.items():
        torch.testing.assert_close(value,old_window[key],atol=0,rtol=0)
    for key,value in history.items():
        torch.testing.assert_close(value,old_history[key],atol=0,rtol=0)
    stored=replay.data['state'].clone()
    window['state'].fill_(999.)
    history['state'].fill_(-999.)
    torch.testing.assert_close(replay.data['state'],stored,atol=0,rtol=0)
