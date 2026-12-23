# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Aggregate pre-reset episode metrics for TensorBoard and the training console.

Numerical failures and motion reloads discard partial episodes."""
from collections import defaultdict, deque
from pathlib import Path
import textwrap

import torch
from .episode import lived_episode_reward_rates
from triview.sim.backend.rotations import quat_error_magnitude


class EpisodeMetrics:
    def __init__(self, env):
        self.env=env
        self.names=env.reward_manager.active_terms
        self.sums=torch.zeros(env.num_envs,len(self.names),device=env.device)
        self.returns=torch.zeros(env.num_envs,device=env.device)
        self.last_dones=torch.zeros(env.num_envs,len(env.termination_manager.terms),device=env.device)
        self.tracking={k:torch.zeros(env.num_envs,device=env.device) for k in (
            'error_anchor_pos','error_anchor_rot','error_anchor_lin_vel','error_anchor_ang_vel',
            'error_body_pos','error_body_rot','error_body_lin_vel','error_body_ang_vel','error_joint_pos','error_joint_vel',
            'phase_a_invalid','phase_a_train_exclude')}
        self.reward_buffer=deque(maxlen=100);self.length_buffer=deque(maxlen=100)
        self.pending=defaultdict(list)
        self.side_windows = defaultdict(lambda: deque(maxlen=50))
        self.elapsed=0.

    def side_metrics(self, record):
        """Pool counts over up to 50 logged updates on this rank, starting fresh on resume."""
        out = {}
        for group in ('stumble', 'stumble_stairs'):
            key = f'wm_contact/{group}/'
            if key+'true_positive' not in record:
                continue
            window = self.side_windows[group]
            window.append(tuple(record[key+field] for field in (
                'true_positive', 'false_positive', 'false_negative',
                'true_normal_xy_sum_n', 'pred_normal_xy_sum_n')))
            tp, fp, fn, measured, predicted = map(sum, zip(*window))
            if tp+fn > 0:
                out[key+'recall_50'] = tp/(tp+fn)
                out[key+'target_xy_on_hits_n_50'] = measured/(tp+fn)
                out[key+'pred_xy_on_hits_n_50'] = predicted/(tp+fn)
            if tp+fp > 0:
                out[key+'precision_50'] = tp/(tp+fp)
        return out

    @torch.no_grad()
    def clear(self, ids):
        self.sums[ids]=0.;self.returns[ids]=0.
        for value in self.tracking.values():value[ids]=0.

    @torch.no_grad()
    def observe(self, reward, ended, invalid):
        e=self.env
        valid=~invalid
        self.sums+=torch.where(valid[:,None],e.reward_manager._step_reward*e.step_dt,0.)
        self.returns+=torch.where(valid,reward,0.)
        ids=(ended&valid).nonzero(as_tuple=True)[0]
        if not ids.numel():return
        done=torch.stack(tuple(e.termination_manager.last_terms.values()),-1)
        self.last_dones[ids]=done[ids].float()
        steps=e.episode_length_buf[ids]
        lived=None
        for i,name in enumerate(self.names):
            rate,max_rate,lived=lived_episode_reward_rates(self.sums[ids,i],steps,
                step_dt=e.step_dt,max_episode_length_s=e.max_episode_length*e.step_dt)
            self.pending['Episode_Reward/'+name].append(rate)
            self.pending['Episode_Reward_MaxNorm/'+name].append(max_rate)
        self.pending['Diagnostics/mean_lived_episode_length_s'].append(lived)
        self.pending['Diagnostics/lived_over_max_episode_s'].append(lived/(e.max_episode_length*e.step_dt))
        for name,value in self.tracking.items():self.pending['Metrics/motion/'+name].append(value[ids].mean())
        for i,name in enumerate(e.termination_manager.terms):
            # Original TerminationManager tracks the last outcome per env, then
            # averages across ALL envs (not just this reset's selected rows).
            self.pending['Episode_Termination/'+name].append(self.last_dones[:,i].mean())
        self.reward_buffer.extend(self.returns[ids].cpu().tolist())
        self.length_buffer.extend(steps.cpu().tolist())

    @torch.no_grad()
    def update_tracking(self):
        """Original TrackingCommand._update_metrics before reference advance.

        CommandManager.reset logs its last cached metrics. Keep the same order
        rather than silently replacing them with a terminal-only measurement.
        """
        c=self.env.reference;m=self.tracking
        for key,ref,actual in (
            ('error_anchor_pos',c.anchor_pos_w,c.robot_anchor_pos_w),
            ('error_anchor_lin_vel',c.anchor_lin_vel_w,c.robot_anchor_lin_vel_w),
            ('error_anchor_ang_vel',c.anchor_ang_vel_w,c.robot_anchor_ang_vel_w)):
            m[key].copy_((ref-actual).norm(dim=-1))
        m['error_anchor_rot'].copy_(quat_error_magnitude(c.anchor_quat_w,c.robot_anchor_quat_w))
        from triview.sim.motion.path import body_pos_relative_robot_anchored
        m['error_body_pos'].copy_((body_pos_relative_robot_anchored(c)-c.robot_body_pos_w).norm(dim=-1).mean(-1))
        m['error_body_rot'].copy_(quat_error_magnitude(c.body_quat_relative_w,c.robot_body_quat_w).mean(-1))
        m['error_body_lin_vel'].copy_((c.body_lin_vel_w-c.robot_body_lin_vel_w).norm(dim=-1).mean(-1))
        m['error_body_ang_vel'].copy_((c.body_ang_vel_w-c.robot_body_ang_vel_w).norm(dim=-1).mean(-1))
        frames=c.raw_absolute_frame()
        if c.motion_bank is None:q,qd=c._joint_position[frames],c._joint_velocity[frames]
        else:q,qd=c.motion_lib.get_dof_pos(c.motion_ids,frames),c.motion_lib.get_dof_vel(c.motion_ids,frames)
        m['error_joint_pos'].copy_((q-c.robot.data.joint_pos.torch).abs().mean(-1))
        m['error_joint_vel'].copy_((qd-c.robot.data.joint_vel.torch).abs().mean(-1))
        # No repair masks are active during world model training.

    def drain(self):
        means = {k: torch.stack(v).mean() for k, v in self.pending.items() if v}
        means['Curriculum/terrain_levels'] = self.env.native_scene.terrain.terrain_levels.float().mean()
        values = dict(zip(means, torch.stack(tuple(means.values())).tolist(), strict=True))
        self.pending.clear()
        if self.reward_buffer:
            values['Train/mean_reward']=sum(self.reward_buffer)/len(self.reward_buffer)
            values['Train/mean_episode_length']=sum(self.length_buffer)/len(self.length_buffer)
        return values

    def state_dict(self):
        # Simulator episodes are reset on resume. Only completed episode windows
        # and the time axis survive that boundary.
        return {'reward_buffer':list(self.reward_buffer),'length_buffer':list(self.length_buffer),'elapsed':self.elapsed}

    def load_state_dict(self,state):
        self.side_windows.clear()
        self.reward_buffer.clear();self.reward_buffer.extend(state['reward_buffer'])
        self.length_buffer.clear();self.length_buffer.extend(state['length_buffer'])
        self.elapsed=float(state['elapsed'])


@torch.no_grad()
def authority_metrics(env):
    """Measure the effective residual correction during real collection."""
    saved=getattr(env,'_wm_log_authority',None)
    if saved is None:return {}
    mu,base,valid=saved;action=env._wm_log_action
    valid=valid & torch.isfinite(mu).all(-1) & torch.isfinite(base).all(-1) & torch.isfinite(action).all(-1)
    if not valid.any():return {}
    sampled=action-base;names=env.native_scene['robot'].joint_names
    out={}
    def mean(tag,value,mask=valid):
        if mask.any():out[tag]=float(value[mask].abs().mean())
    mean('Authority/mu_delta_a_abs',mu)
    limit = getattr(env, '_wm_residual_limit', 0.)
    if limit:
        mean('Authority/residual_saturation_95', (mu.abs() >= .95*limit).float())
    mean('Authority/sampled_delta_a_abs',sampled)
    for group in ('hip','knee','ankle','waist'):
        ids=[i for i,name in enumerate(names) if group in name]
        if ids:
            mean(f'Authority/JointGroup/{group}/mu_abs',mu[:,ids])
            mean(f'Authority/JointGroup/{group}/sample_abs',sampled[:,ids])
    for axis in ('yaw','roll','pitch'):
        ids=[i for i,name in enumerate(names) if name==f'waist_{axis}_joint']
        if ids:mean(f'Waist/{axis}/mu_abs',mu[:,ids])
    waist=[i for i,name in enumerate(names) if 'waist' in name]
    legs=[i for i,name in enumerate(names) if any(k in name for k in ('hip','knee','ankle'))]
    if waist:mean('Waist/group/mu_abs',mu[:,waist])
    if legs:mean('Waist/legs/mu_abs',mu[:,legs])
    if waist and legs:
        out['Waist/legs_vs_waist/mu_abs_ratio']=out['Waist/legs/mu_abs']/max(out['Waist/group/mu_abs'],1e-8)
    denom=base.norm(dim=-1)*action.norm(dim=-1);mask=valid&(denom>1e-8)
    if mask.any():
        out['Authority/sonic_final_angle_rad']=float(torch.acos(((base*action).sum(-1)/denom.clamp_min(1e-8)).clamp(-1,1))[mask].mean())
    from triview.sim.rewards.terrain import _terrain_type_names_by_column
    columns=_terrain_type_names_by_column(env);types=env.native_scene.terrain.terrain_types
    for name in dict.fromkeys(columns):
        col_ids=torch.tensor([i for i,v in enumerate(columns) if v==name],device=types.device)
        mean(f'Authority/Terrain/{name}/mu_abs',mu,valid&torch.isin(types,col_ids))
    return out


class ScalarBatch:
    """Group consecutive TensorBoard scalar events by step, preserving tag order."""

    def __init__(self, writer):
        from tensorboard.compat.proto.summary_pb2 import Summary

        self.output = writer.file_writer
        self.summary = Summary()
        self.step = None

    def add_scalar(self, tag, value, step):
        if step != self.step:
            self.flush()
            self.step = step
        self.summary.value.add(tag=tag, simple_value=float(value))

    def flush(self):
        if self.summary.value:
            self.output.add_summary(self.summary, self.step)
            self.summary.Clear()


def write_training_scalars(writer, env, record, *, world_size):
    """Write TensorBoard metrics and reuse the same values for console output."""
    from .diagnostics import log_reward_diagnostics
    if getattr(writer, "file_writer", None) is not None:
        writer = ScalarBatch(writer)
    it=record['iteration'];values=env.telemetry.drain()
    values.update(authority_metrics(env))
    values.update({'Loss/learning_rate':record['lr'],
        'Perf/collection time':record['collection_time'],'Perf/learning_time':record['learning_time'],
        'Perf/total_fps':int(record['collection_steps']*env.num_envs*world_size/max(record['collection_time']+record['learning_time'],1e-9)),
        'Diagnostics/motion_resample_boundary':float(record['motion_reloaded'])})
    if 'critic_loss' in record:values['Loss/value_function']=record['critic_loss']
    for key,value in values.items():
        if torch.isfinite(torch.as_tensor(value)):writer.add_scalar(key,value,it)
    for key in ('Train/mean_reward','Train/mean_episode_length'):
        if key in values:writer.add_scalar(key+'/time',values[key],int(env.telemetry.elapsed))
    prefix = 'TriView-RSSM/' if record.get('lineage') == 'triview_rssm' else 'WMRL/'
    if record.get('lineage') == 'triview_rssm':
        for key, value in env.telemetry.side_metrics(record).items():
            writer.add_scalar(prefix+key, value, it)
    for key,value in record.items():
        if isinstance(value,(int,float)):
            writer.add_scalar(prefix+key,value,it)
    if 'sim_steps' in record:writer.add_scalar(prefix+'global_sim_steps',record['sim_steps']*world_size,it)
    log_reward_diagnostics(writer,env,it)
    if not getattr(env,'_wm_authority_static_logged',False):
        for name,scale in zip(env.native_scene['robot'].joint_names,env.action_scale):
            writer.add_scalar('Authority/scale/'+name,float(scale),it)
        env._wm_authority_static_logged=True
    if isinstance(writer, ScalarBatch):
        writer.flush()
    return values


def _duration(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class TrainingConsole:
    """Format one iteration summary from the collected CPU metrics."""

    def __init__(self, max_iterations, wm_only_iters):
        self.max_iterations = max_iterations
        self.wm_only_iters = wm_only_iters
        self.durations = deque(maxlen=500)

    def _eta(self, record):
        remaining = self.max_iterations - record["iteration"] - 1
        if not remaining:
            return "00:00:00"
        # Warm-up has no imagination cost. A resumed run starts a fresh window.
        if not record["actor_enabled"] and self.max_iterations > self.wm_only_iters:
            return "-- (waiting for joint training)"
        self.durations.append(record["seconds"])
        return _duration(remaining * sum(self.durations) / len(self.durations))

    def log(self, record, scalars, elapsed):
        if record["rank"] != 0:
            return

        width, pad = 80, 36
        title = f"Learning iteration {record['iteration']}/{self.max_iterations}"
        lines = ["#" * width, title.center(width).rstrip(), ""]

        def row(label, value):
            prefix = f"{label + ':':>{pad}} "
            lines.append(textwrap.fill(str(value), width, initial_indent=prefix,
                                       subsequent_indent=" " * len(prefix), break_on_hyphens=False))

        def number(value, spec=".4f"):
            return format(value, spec) if value is not None else "--"

        world_size = record["world_size"]
        joint = record["actor_enabled"]
        phase = "WM + Actor/Critic" if joint else "WM only"
        row("Training phase", f"{phase} (rank 0 of {world_size})" if world_size > 1 else phase)
        row("Computation (global)", f"{scalars['Perf/total_fps']:,.0f} steps/s "
            f"(collect {record['collection_time']:.2f}s, learn {record['learning_time']:.2f}s)")
        if record["motion_reloaded"]:
            row("Motion reload (in collection)", f"#{record['motion_reloads']} in {record['motion_reload_time']:.2f}s")
        if joint and record["actor_updated"]:
            row("WM / Actor-Critic time", f"{record['wm_update_time']:.3f}s / {record['actor_critic_time']:.3f}s")
        else:
            row("WM fitting time", f"{record['wm_update_time']:.3f}s")
            if joint:
                row("Actor update", "SKIPPED - " + record.get("actor_skip_reason", "No valid imagined starts"))
        row("Learning rate / noise std", f"{record['lr']:.2e} / {record['exploration_std']:.3f}")
        row("WM loss", f"{record['wm_loss']:.4f} ({record['wm_updates_applied']}/{record['wm_updates']} updates)")
        if joint and record["actor_updated"]:
            row("Actor loss / Critic loss", f"{record['actor_loss']:.4f} / {record['critic_loss']:.4f}")
            row("Imagination valid / survival",
                f"{record['imagined_valid_fraction']:.1%} / {record['mean_survival']:.1%}")
            row("Step reward (real / imagined)",
                f"{number(record['real_reward'])} / {record['mean_imagined_reward']:.4f}")
        else:
            row("Real step reward", number(record["real_reward"]))
        row("Mean reward", number(scalars.get("Train/mean_reward"), ".2f"))
        row("Mean episode length", number(scalars.get("Train/mean_episode_length"), ".2f"))
        for tag in ("Curriculum/terrain_levels", "Episode_Reward/foot_slip", "Episode_Reward/foot_stumble",
                    "Episode_Termination/bad_orientation"):
            if tag in scalars:
                row(tag, number(scalars[tag]))

        stairs = "wm_all_contact/stumble_stairs/"
        if stairs + "true_positive" in record:
            tp, fp, fn = (record[stairs + key] for key in ("true_positive", "false_positive", "false_negative"))
            recall = number(tp / (tp + fn) if tp + fn else None, ".1%")
            precision = number(tp / (tp + fp) if tp + fp else None, ".1%")
            row("Stair stumble recall / precision", f"{recall} / {precision}")
        if record["numerical_resets"]:
            row("Numerical resets (total)", record["numerical_resets"])
        if record["checkpoint"]:
            row("Checkpoint", Path(record["checkpoint"]).name)

        lines.append("-" * width)
        row("Total timesteps (global)", f"{record['sim_steps'] * world_size:,}")
        row("Iteration time", f"{record['seconds']:.2f}s")
        row("Time elapsed", _duration(elapsed))
        row("ETA", self._eta(record))
        print("\n".join(lines), flush=True)
