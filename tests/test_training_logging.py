# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Real-episode statistics, invalid rows and TensorBoard tags."""
from types import SimpleNamespace as NS
import torch
import pytest


def fixture():
    from triview.sim.logging import metrics as module
    env=NS(num_envs=3,device='cpu',step_dt=.02,max_episode_length=1000,
        reward_manager=NS(active_terms=('tracking','cost'),_step_reward=torch.zeros(3,2)),
        termination_manager=NS(terms={'time_out':None,'bad_orientation':None},
            last_terms={'time_out':torch.zeros(3,dtype=torch.bool),'bad_orientation':torch.zeros(3,dtype=torch.bool)}),
        episode_length_buf=torch.zeros(3,dtype=torch.long),
        native_scene=NS(terrain=NS(terrain_levels=torch.tensor([0,1,2]))))
    env.telemetry=module.EpisodeMetrics(env)
    return module,env


def test_side_metrics_pool_counts_and_skip_undefined_ratios():
    _, env = fixture()
    log = env.telemetry
    key = 'wm_contact/stumble/'
    def update(tp, fp, fn):
        return log.side_metrics({key+'true_positive': tp, key+'false_positive': fp,
                                 key+'false_negative': fn, key+'true_normal_xy_sum_n': 30*(tp+fn),
                                 key+'pred_normal_xy_sum_n': 20*tp})
    assert update(0, 0, 0) == {}
    assert key+'precision_50' not in update(0, 0, 3)
    pooled = update(1, 1, 0)
    assert pooled[key+'recall_50'] == .25 and pooled[key+'precision_50'] == .5
    assert pooled[key+'target_xy_on_hits_n_50'] == 30 and pooled[key+'pred_xy_on_hits_n_50'] == 5
    for _ in range(49):
        result = update(0, 0, 0)
    assert result[key+'recall_50'] == 1.
    assert update(0, 0, 0) == {}


def test_wm_batch_defaults_to_reference_global2048():
    from triview.sim import runner as module
    cfg=module.TrainingConfig()
    assert cfg.for_num_envs(8192).wm_batch==2048
    assert cfg.for_num_envs(8192,world_size=2).wm_batch==1024
    assert cfg.for_num_envs(8192,world_size=2).pi_batch==1024
    assert (cfg.wm_window, cfg.horizon, cfg.wm_updates, cfg.wm_only_iters, cfg.buffer_steps) == (8, 32, 8, 300, 200)
    assert cfg.wm_hidden == (1024, 1024, 1024)
    with pytest.raises(ValueError, match='Global Actor batch'):
        cfg.for_num_envs(8192, world_size=3)
    assert cfg.for_num_envs(64,world_size=2).wm_batch==1024
    assert module.TrainingConfig(wm_batch=0).for_num_envs(8192,world_size=2).wm_batch==8192
    assert module.TrainingConfig(wm_batch=1024).for_num_envs(8192).wm_batch==1024
    with pytest.raises(ValueError):module.TrainingConfig(wm_batch=-1)


def test_lived_vs_max_norm_and_full_episode_returns():
    _,e=fixture();t=e.telemetry
    for step in range(1,5):
        e.episode_length_buf[:]=step
        e.reward_manager._step_reward[:]=torch.tensor([2.,-1.])
        e.termination_manager.last_terms['bad_orientation'][:]=torch.tensor([step==2,False,False])
        done=torch.tensor([step==2,step==4,False]);invalid=torch.tensor([False,False,step==4])
        t.observe(torch.full((3,),.02),done|invalid,invalid)
        if step==2:t.clear(torch.tensor([0]))
    values=t.drain()
    assert values['Episode_Reward/tracking']==pytest.approx(2.)
    assert values['Episode_Reward/cost']==pytest.approx(-1.)
    # Average reset batches equally: mean(.08/20, .16/20).
    assert values['Episode_Reward_MaxNorm/tracking']==pytest.approx(.006)
    assert values['Train/mean_reward']==pytest.approx(.06)
    assert values['Train/mean_episode_length']==3.
    # Last termination outcome per environment, not selected-reset frequency.
    assert values['Episode_Termination/bad_orientation']==pytest.approx(1/3)
    assert values['Curriculum/terrain_levels']==1.
    assert len(t.reward_buffer)==2  # numerical failure excluded
    state=t.state_dict();t.load_state_dict(state)
    assert list(t.reward_buffer)==pytest.approx([.04,.08])


def test_external_reset_discards_partial_and_does_not_fabricate_episodes():
    _,e=fixture();t=e.telemetry
    e.reward_manager._step_reward[:]=1.
    t.observe(torch.ones(3),torch.zeros(3,dtype=torch.bool),torch.zeros(3,dtype=torch.bool))
    t.clear(torch.arange(3))
    assert not t.reward_buffer and t.sums.eq(0).all()
    assert 'Train/mean_reward' not in t.drain()


def test_tensorboard_common_tags_and_wm_namespace(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    module,e=fixture()
    class Scene:
        terrain=NS(terrain_levels=torch.tensor([0,1,2]))
        def __getitem__(self,key):return NS(joint_names=['hip'])
    e.native_scene=Scene();e.action_scale=torch.ones(1)
    e.telemetry.reward_buffer.append(3.);e.telemetry.length_buffer.append(25)
    e.telemetry.elapsed=2.
    record=dict(iteration=2,lr=.0002,collection_time=.5,learning_time=1.,collection_steps=20,
        motion_reloaded=False,wm_loss=1.,actor_loss=2.,critic_loss=3.,actor_enabled=True)
    e.telemetry.pending["Episode_Reward/tracking"].append(torch.tensor(.25))
    with SummaryWriter(str(tmp_path)) as writer:
        scalars = module.write_training_scalars(writer,e,record,world_size=2)
    assert scalars["Episode_Reward/tracking"] == .25 and not e.telemetry.pending
    assert scalars["Perf/total_fps"] == 80 and scalars["Train/mean_reward"] == 3.
    event=EventAccumulator(str(tmp_path)).Reload()
    tags=set(event.Tags()['scalars'])
    assert {'Train/mean_reward','Train/mean_episode_length','Train/mean_reward/time',
        'Perf/collection time','Perf/learning_time','Perf/total_fps','Loss/learning_rate','Loss/value_function',
        'Curriculum/terrain_levels','Authority/scale/hip','WMRL/wm_loss','WMRL/actor_loss'}<=tags
    assert not {'wm_loss','Loss/surrogate','Loss/kl','Policy/mean_noise_std'}&tags
    assert event.Scalars('Perf/total_fps')[0].value==80
    assert event.Scalars('Train/mean_reward')[0].value==3
    assert event.Scalars("Episode_Reward/tracking")[0].value == scalars["Episode_Reward/tracking"]


def test_scalar_batch_matches_tensorboard_values_steps_and_repeated_tags(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    from triview.sim.logging.metrics import ScalarBatch

    def read(batch):
        folder = tmp_path / str(batch)
        with SummaryWriter(str(folder)) as output:
            writer = ScalarBatch(output) if batch else output
            for step in (6000, 6001):
                writer.add_scalar("loss", torch.tensor(.12345), step)
                writer.add_scalar("count", 30_720_000, step)
                writer.add_scalar("enabled", True, step)
                writer.add_scalar("reward/time", 2.25, step * 3)
                writer.add_scalar("loss", 1.2, step)
                writer.flush()
        events = EventAccumulator(str(folder)).Reload()
        return {k: [(x.step, x.value) for x in events.Scalars(k)] for k in events.Tags()["scalars"]}

    assert read(True) == read(False)


def test_shared_ppo_reward_diagnostics_preserve_finite_masks_and_event_allowlist():
    from triview.sim.logging import diagnostics as module
    class Writer:
        def __init__(self):self.values={}
        def add_scalar(self,key,value,it):self.values[key]=value
    terrain=NS(terrain_types=torch.tensor([0,1,0]),terrain_origins=torch.zeros(1,2,3),
        cfg=NS(terrain_generator=NS(sub_terrains={'flat':NS(proportion=.5),'stairs':NS(proportion=.5)})))
    env=NS(scene=NS(terrain=terrain),_reward_diagnostics={
        'swept_clearance/height':(torch.tensor([1.,float('nan'),3.]),torch.ones(3)),
        'event/target_need':(torch.tensor([.1,.2,.3]),torch.ones(3)),
        'event/unlisted':(torch.ones(3),torch.ones(3))})
    writer=Writer();module.log_reward_diagnostics(writer,env,0)
    assert writer.values['Reward/swept_clearance/height']==2.
    assert writer.values['Reward/Terrain/flat/swept_clearance/height']==2.
    assert 'Reward/Terrain/stairs/swept_clearance/height' not in writer.values
    assert writer.values['Event/target_need']==pytest.approx(.2)
    assert 'Event/unlisted' not in writer.values


def console_record(**overrides):
    return dict(rank=0, world_size=2, iteration=299, sim_steps=1234, actor_enabled=False,
                actor_updated=False, collection_time=.3, learning_time=.5, seconds=.8,
                motion_reloaded=False, wm_update_time=.45, wm_updates_applied=8, wm_updates=8,
                lr=.0002, exploration_std=.1, wm_loss=1.23456, real_reward=None,
                numerical_resets=0, checkpoint=None) | overrides


def test_console_rank_zero_only_warmup_and_joint_eta(capsys):
    module, _ = fixture()
    console = module.TrainingConsole(30000, wm_only_iters=300)
    scalars = {"Perf/total_fps": 5120}
    console.log(console_record(rank=1), scalars, 8.)
    assert capsys.readouterr().out == ""

    console.log(console_record(), scalars, 8.)
    warmup = capsys.readouterr().out
    assert "Learning iteration 299/30000" in warmup and "WM only" in warmup
    assert "Real step reward: --" in warmup and "Mean reward: --" in warmup
    assert "Actor loss" not in warmup and "waiting for joint training" in warmup

    record = console_record(iteration=300, actor_enabled=True, actor_updated=True, seconds=4.,
                            actor_critic_time=3.2, actor_loss=-3.5, critic_loss=.1, real_reward=.05,
                            mean_imagined_reward=.1, imagined_valid_fraction=.9, mean_survival=.8,
                            unused_diagnostic="x" * 1000)
    stairs = "wm_all_contact/stumble_stairs/"
    record.update({stairs+"true_positive": 3, stairs+"false_positive": 1, stairs+"false_negative": 2})
    scalars.update({"Train/mean_reward": 30.25, "Train/mean_episode_length": 234.5,
                    "Episode_Reward/foot_stumble": -.01, "Episode_Reward/foot_slip": -.1,
                    "Episode_Termination/bad_orientation": .2, "Curriculum/terrain_levels": 3.5})
    console.log(record, scalars, 90000.)
    text = capsys.readouterr().out
    assert text.startswith("#" * 80 + "\n") and text.count("Learning iteration") == 1
    assert "5,120 steps/s" in text and "Total timesteps (global): 2,468" in text
    assert "0.0500 / 0.1000" in text and "Mean reward: 30.25" in text
    assert "Episode_Reward/foot_stumble: -0.0100" in text and "60.0% / 75.0%" in text
    assert "Time elapsed: 25:00:00" in text and "ETA: 32:59:56" in text
    assert "unused_diagnostic" not in text and "\x1b" not in text
    assert len(text.splitlines()) <= 24 and max(map(len, text.splitlines())) <= 80


def test_console_resume_reload_skip_and_checkpoint(capsys):
    module, _ = fixture()
    console = module.TrainingConsole(502, wm_only_iters=300)
    record = console_record(iteration=500, actor_enabled=True, actor_skip_reason="No valid samples " * 8,
                            motion_reloaded=True, motion_reloads=1, motion_reload_time=64.,
                            seconds=65., numerical_resets=2, checkpoint="/private/run/model_500.pt")
    for key in ("true_positive", "false_positive", "false_negative"):
        record["wm_all_contact/stumble_stairs/" + key] = 0
    console.log(record, {"Perf/total_fps": 0}, 3600.)
    text = capsys.readouterr().out
    assert "SKIPPED - No valid samples" in text and "Critic loss" not in text
    assert "Motion reload (in collection): #1 in 64.00s" in text and "ETA: 00:01:05" in text
    assert "Checkpoint: model_500.pt" in text and "/private" not in text
    assert "Numerical resets (total): 2" in text and "recall / precision: -- / --" in text
    assert max(map(len, text.splitlines())) <= 80
    console.log(record | {"iteration": 501}, {"Perf/total_fps": 0}, 3665.)
    assert "ETA: 00:00:00" in capsys.readouterr().out
