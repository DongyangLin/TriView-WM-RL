# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""TriView collection, replay and optimization. The update schedule follows SuperMimic (a1508d42)."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from triview import compat
from triview.training import FrozenSonicBase, ValueCritic, unflatten_state
from triview.training.compact_model import (
    SENSOR_CONTACT_THRESHOLD,
    height_features,
)
from triview.training.compact_replay import CompactReplayConfig
from triview.training.compact_collector import CompactCollector
from triview.training.compact_provider import CompactInputProvider
from triview.training.compact_loss import CompactBatch, update_compact_normalizers, compact_multistep_loss
from triview.training.state import PhysicalState
from triview.training.rotations import quat_to_mat
from triview.training.trainer import ImaginedUpdateConfig
from triview.training.compact_trainer import CompactStart, compact_actor_critic_update
from triview.training.schedule import TrainingSchedule
from triview.training.distributed import (
    active,
    broadcast_modules,
    average_gradients,
    all_ranks_have,
    sample_weighted_loss,
)
from triview.training.checkpoint import save_checkpoint, load_checkpoint
import torch.distributed as dist


@dataclass(frozen=True)
class TrainingConfig:
    buffer_steps: int = 200
    replay_budget_bytes: int = 8 * 1024**3
    warmup_steps: int = 64
    wm_only_iters: int = 300
    utd: float = 0.4
    wm_window: int = 8
    wm_updates: int = 8
    wm_hidden: tuple[int, int, int] = (1024, 1024, 1024)
    wm_batch: int | None = None  # reference global2048, split across ranks
    pi_batch: int = 2048  # global budget before rank-local resolution
    horizon: int = 32
    action_noise: float = 0.1
    upper_waist_coef: float = 0.01
    flat_identity_coef: float = 0.03
    force_calibration: float = 0.25
    event_touchdown: bool = True
    foot_velocity_coef: float = 0.5
    contact_phase_coef: float = 0.25
    stumble_coef: float = 0.5
    lr: float = 2e-4
    lr_decay_iters: int = 100000
    motion_reload_interval: int = 250
    checkpoint_every: int = 2000
    replay_device: str = "device"
    checkpoint_keep: int = 0
    amp: str = "bf16"
    tf32: bool = True
    compile: bool = True
    wm_graph: bool = True

    def for_num_envs(self, num_envs, world_size=1):
        if num_envs < 1:
            raise ValueError('Positive local environment count required')
        if world_size < 1:
            raise ValueError('Positive world size required')
        if self.pi_batch % world_size:
            raise ValueError('Global Actor batch must divide across ranks')
        wm_batch = self.wm_batch
        if wm_batch is None:
            if 2048 % world_size:
                raise ValueError('Reference global WM batch 2048 must divide across ranks')
            wm_batch = 2048 // world_size
        return replace(self, wm_batch=wm_batch or num_envs, pi_batch=self.pi_batch // world_size)

    def __post_init__(self):
        if (
            min(
                self.buffer_steps,
                self.warmup_steps,
                self.wm_window,
                self.wm_updates,
                self.pi_batch,
                self.horizon,
                self.checkpoint_every,
                self.replay_budget_bytes,
            )
            < 1
        ):
            raise ValueError("Training sizes must be positive")
        if len(self.wm_hidden) != 3 or min(self.wm_hidden) < 1:
            raise ValueError('WM requires three positive hidden widths')
        if self.wm_batch is not None and self.wm_batch < 0:
            raise ValueError('WM batch must be nonnegative (0 means num_envs per rank)')
        if self.buffer_steps < max(self.wm_window, self.horizon + 10) or self.warmup_steps < max(
            self.wm_window, self.horizon + 1
        ):
            raise ValueError("Replay/warmup must contain WM windows and imagined histories/contexts")
        if not 0 <= self.force_calibration < float("inf"):
            raise ValueError("Invalid force calibration coefficient")
        if not all(
            0 <= w < float("inf")
            for w in (self.foot_velocity_coef, self.contact_phase_coef, self.stumble_coef)
        ):
            raise ValueError("Invalid contact supervision weight")
        if not all(0 <= coef < float("inf") for coef in (self.upper_waist_coef, self.flat_identity_coef)):
            raise ValueError("Invalid residual regularization coefficient")
        if self.action_noise < 0 or self.motion_reload_interval < 0:
            raise ValueError("Invalid collection noise/reload interval")
        if self.replay_device not in ("cpu", "device") or self.checkpoint_keep < 0:
            raise ValueError("Invalid replay placement/checkpoint retention")
        if self.amp not in ("none", "bf16"):
            raise ValueError("Invalid AMP mode")
        TrainingSchedule(self.utd, self.wm_only_iters, self.lr, self.lr_decay_iters)


@dataclass(frozen=True)
class TriViewTrainingConfig(TrainingConfig):
    """Training options for the three estimators, contact model and residual policy."""

    forecast_steps: int = 5
    action_chunk: bool = True
    chunk_consistency: float = 0.05
    residual_limit: float = 0.2
    real_residual_coef: float = 0.25
    imagination_guard: bool = True
    real_value_coef: float = 0.0
    adaptive_value: bool = False
    detach_sonic: bool = False
    value_state_rms: float = 0.0
    preimpact_coef: float = 0.0
    critic_huber_delta: float = 2.0
    view_kl: float = 0.1
    stumble_coef: float = 2.0
    side_envelope: bool = True
    record_wrench: bool = False
    contact_sources: bool = True
    direct_wrench: bool = False
    surface_normals: bool = False
    impact_timing: bool = False
    split_wrench: bool = False
    foot_pair: bool = False
    local_side: bool = False
    side_amplitude: float = 0.0
    wrench_coef: float | None = None
    actor_graph: bool = True
    film_delay: int = 200
    switch_guard: bool = True
    contact_adjoint: bool = True
    shank_support: bool = False
    unified_contact: bool = False
    amp: str = 'none'
    tf32: bool = False
    compile: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not all(
            0.0 <= c < float("inf") for c in (self.real_value_coef, self.preimpact_coef, self.value_state_rms)
        ):
            raise ValueError("Invalid TriView refinement weights")
        if self.value_state_rms and not self.adaptive_value:
            raise ValueError("State confidence requires adaptive value gradients")
        if not 0.0 <= self.critic_huber_delta < float("inf"):
            raise ValueError("Invalid Critic Huber threshold")
        if not 0.0 <= self.side_amplitude < float("inf"):
            raise ValueError("Invalid side amplitude coefficient")
        if self.impact_timing and not (self.split_wrench and self.local_side):
            raise ValueError("Impact timing requires the local three-source wrench decoder")
        if self.unified_contact and not self.shank_support:
            raise ValueError("Unified contact requires shank support")
        if self.shank_support and not self.split_wrench:
            raise ValueError("Shank support requires split wrench")
        if self.split_wrench and not (self.foot_pair and self.contact_sources):
            raise ValueError("Split wrench requires foot pair and Newton contact source labels")
        if (self.foot_pair or self.local_side or self.side_amplitude) and not (
            self.direct_wrench and self.surface_normals and self.wrench_coef != 0.0
        ):
            raise ValueError("Side impact modeling needs supervised Wrench 6+2")
        if (
            self.film_delay < 0
            or not 1 <= self.forecast_steps <= self.wm_window
            or self.wm_window < 2
            or not self.event_touchdown
        ):
            raise ValueError("RSSM needs event rewards, a causal window and nonnegative FiLM delay")
        if not 0.0 <= self.real_residual_coef < float("inf"):
            raise ValueError("Invalid real-start residual coefficient")
        if not 0.0 <= self.residual_limit < float("inf"):
            raise ValueError("Invalid residual limit")
        if not 0.0 <= self.chunk_consistency < float("inf"):
            raise ValueError("Invalid chunk consistency weight")
        if not 0.0 <= self.view_kl < float("inf"):
            raise ValueError("TriView direct KL weight must be finite and nonnegative")
        if self.wrench_coef is not None and not 0.0 <= self.wrench_coef < float("inf"):
            raise ValueError("Invalid wrench loss weight")
        if self.compile or self.tf32:
            raise ValueError("TriView-RSSM mesh queries and the articulated solve use float32")

    def feedback_enabled(self, iteration):
        return iteration >= self.wm_only_iters + self.film_delay


def build_triview_modules(adapter, sonic_base, config):
    from triview.rssm.model import ContactRSSM, RSSMConfig
    from triview.rssm.mechanics import ArticulatedStep
    from triview.rssm.policy import RSSMPolicy

    reader = adapter.physics_reader
    task = adapter.task
    if getattr(task.grounded_terrain, 'mesh', None) is None:
        raise ValueError("RSSM requires native terrain mesh queries")
    if adapter.env.decimation != 4 or abs(adapter.env.step_dt - 0.02) > 1.0e-7:
        raise ValueError("Articulated G1 solver expects four 5 ms physics substeps")
    joints = reader.fixed_joints
    solver = ArticulatedStep(
        task.analytic.kinematics,
        adapter.physics.nominal_mass,
        reader.nominal_inertia,
        kp=joints['joint_stiffness'],
        kd=joints['joint_damping'],
        armature=joints['joint_armature'],
        effort=joints['joint_effort_limits'],
    )
    cfg = RSSMConfig(
        physics_dim=adapter.physics.dimension,
        physical_sensor_dim=adapter.sensor_dim,
        action_chunk=config.action_chunk,
        chunk_consistency=config.chunk_consistency,
        forecast_steps=config.forecast_steps,
        view_kl=config.view_kl,
        switch_guard=config.switch_guard,
        side_envelope=config.side_envelope,
        direct_wrench=config.direct_wrench,
        surface_normals=config.surface_normals,
        impact_timing=config.impact_timing,
        split_wrench=config.split_wrench,
        foot_pair=config.foot_pair,
        local_side=config.local_side,
        side_amplitude=config.side_amplitude,
        wrench_coef=(float(config.direct_wrench) if config.wrench_coef is None else config.wrench_coef),
        contact_adjoint=config.contact_adjoint,
        shank_support=config.shank_support,
        unified_contact=config.unified_contact,
        force_calibration=config.force_calibration,
        foot_velocity_coef=config.foot_velocity_coef,
        contact_phase_coef=config.contact_phase_coef,
        stumble_coef=config.stumble_coef,
    )
    return ContactRSSM(cfg, solver), RSSMPolicy(
        FrozenSonicBase(sonic_base),
        cfg,
        residual_limit=config.residual_limit,
        detach_sonic=config.detach_sonic,
    )


class TriViewRunner:
    def __init__(self, env, adapter, *, sonic_base, urdf, run_dir, config=TriViewTrainingConfig()):
        config = config.for_num_envs(env.num_envs, dist.get_world_size() if active() else 1)
        self.env, self.adapter, self.config = env, adapter, config
        adapter.event_touchdown = config.event_touchdown
        self.device = env.device
        from triview.training.execution import configure_execution, CompactKernels

        configure_execution(config.amp, config.tf32)
        self.rank = dist.get_rank() if active() else 0
        self.world_size = dist.get_world_size() if active() else 1
        print(
            f'[WM-batch] rank={self.rank} local_envs={env.num_envs} local_wm_batch={config.wm_batch} '
            f'global_wm_batch={config.wm_batch*self.world_size}',
            flush=True,
        )
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.schedule = TrainingSchedule(config.utd, config.wm_only_iters, config.lr, config.lr_decay_iters)
        self.iteration = 0
        self._wm_kernel_warm = False
        self._actor_kernel_warm = False
        snapshot = adapter.read()
        self.layout = adapter.layout
        self.task = adapter.task
        self.physics = adapter.physics
        self.task.register_buffer("action_scale", env.action_scale.detach().clone(), persistent=False)
        from triview.rssm.replay import RSSMReplay

        replay_type = RSSMReplay
        if config.record_wrench or config.direct_wrench or config.wrench_coef:
            from triview.rssm.replay import ContactSourceReplay, WrenchReplay
            from triview.sim.backend.wrench import WrenchRecorder

            env.wrench_recorder = WrenchRecorder(
                env, adapter.foot_sensor_ids, contact_sources=config.contact_sources
            )
            replay_type = ContactSourceReplay if config.contact_sources else WrenchReplay
        self.model, self.policy = build_triview_modules(adapter, sonic_base, config)
        self.model.to(self.device)
        self.policy.to(self.device)
        from triview.sim.task.config import training_contract
        from triview.training.observation_noise import ObservationNoise

        self.training_contract = training_contract()
        noise = self.training_contract["noise"]
        self.noise = ObservationNoise(
            noise["PolicyCfg"], noise["MotionRefG1Cfg"]["motion_anchor_ori_b_mf_nonflat"]
        )
        self.provider = self._provider(physics=snapshot.physics)
        with torch.no_grad():
            state = unflatten_state(snapshot.state)
            features = self.task.critic_features(
                state,
                height_features(snapshot.height),
                snapshot.context,
                snapshot.memory,
                snapshot.physics,
                self.provider,
            )
        self.critic = ValueCritic(features.shape[-1]).to(self.device)
        self.kernels = CompactKernels(self.model, self.task, enabled=config.compile)
        self.actor_graph = None
        if config.actor_graph and torch.device(self.device).type == "cuda":
            from triview.rssm.actor_graph import ActorGraph

            self.actor_graph = ActorGraph()
        self.dynamics_graph = None
        if config.wm_graph and not config.compile and torch.device(self.device).type == "cuda":
            from triview.training.dynamics_graph import DynamicsGraph

            self.dynamics_graph = DynamicsGraph(self.model, self.task)
        self.modules = {
            "world_model": self.model,
            "policy": self.policy,
            "critic": self.critic,
            "task": self.task,
        }
        adam_options = {"fused": True} if torch.device(self.device).type == "cuda" else {}
        self.optimizers = {
            "world_model": torch.optim.Adam(self.model.parameters(), lr=config.lr, **adam_options),
            "actor": torch.optim.Adam(
                self.policy.actor.parameters(), lr=config.lr, betas=(0.9, 0.95), **adam_options
            ),
            "critic": torch.optim.Adam(self.critic.parameters(), lr=config.lr, **adam_options),
        }
        broadcast_modules((self.model, self.policy, self.critic))
        if active():
            schemas = [None] * self.world_size
            dist.all_gather_object(
                schemas,
                {
                    "schema": adapter.schema_id,
                    "mesh": adapter.scene_fingerprint,
                    "layout": repr(self.layout),
                    "reward": adapter.reward_fingerprint,
                },
            )
            if len({item["schema"] for item in schemas}) != 1:
                print(f"[WM-rank schema mismatch] {schemas}", flush=True)
                raise ValueError("Ranks differ in reward, terrain mesh or observation schema")
        self.metadata = {
            "touchdown_reward": "sensor_event" if config.event_touchdown else "continuous_sole",
            "sensor_contact_threshold": SENSOR_CONTACT_THRESHOLD,
            "contact_calibration": "log_force_xy_and_15n_hinge",
            "orientation_target": "current_reference_source_heading",
            "native_terrain_contact": adapter.native_contact_version,
            "wm_loss_reduction": "sum_mask_over_batch_log_over_window",
            "critic_frame": self.task.critic_frame,
            "rank": self.rank,
            "world_size": self.world_size,
            "training_contract": self.training_contract,
            "task": compat.REFERENCE_PROFILE,
            "schema_id": adapter.schema_id,
            "scene_fingerprint": adapter.scene_fingerprint,
            "layout": asdict(self.layout),
            "dynamics_config": asdict(self.model.config),
            "physics_constants_hash": adapter.physics_reader.constant_hash,
            "config": asdict(config),
            "num_envs": env.num_envs,
            "sonic_sha256": hashlib.sha256(Path(sonic_base).read_bytes()).hexdigest(),
            "motion_root": str(env.motion_bank.motion_root.resolve()),
            "max_motions": env.motion_bank.max_motions,
        }
        self.metadata.update(
            runner_version=3,
            lineage='triview_rssm',
            architecture='triview_rssm',
            policy_architecture=(
                'receding_residual_chunk_film'
                if config.action_chunk
                else 'sensor_posterior_counterfactual_film'
            ),
            sole_force='substep_coulomb_wrench_articulated_pd',
            geometry_source='native_triangle_bvh',
            sole_geometry='capsule_segment_witnesses_and_side_envelope',
            actor_return='event_bootstrap_and_optional_switch_guard',
            height_representation='critic_only_1x16x16_mesh_rays',
            sensor=compat.SENSOR_LAYOUT,
        )
        for key in (
            "imagination_guard",
            "critic_huber_delta",
            "real_value_coef",
            "adaptive_value",
            "preimpact_coef",
            "value_state_rms",
            "detach_sonic",
        ):
            if not getattr(config, key):
                self.metadata["config"].pop(key)
        if not config.real_residual_coef:
            self.metadata["config"].pop("real_residual_coef")
        if not config.residual_limit:
            self.metadata["config"].pop("residual_limit")
        if config.contact_sources and getattr(env, "wrench_recorder", None) is not None:
            self.metadata["contact_sources"] = env.wrench_recorder.sources
        else:
            self.metadata["config"].pop("contact_sources")
        for key in (
            "unified_contact",
            "shank_support",
            "impact_timing",
            "split_wrench",
            "foot_pair",
            "local_side",
            "side_amplitude",
        ):
            if not getattr(config, key):
                self.metadata["config"].pop(key)
                self.metadata["dynamics_config"].pop(key)
        if config.direct_wrench:
            self.metadata["sole_force"] = (
                "direct_wrench_surface_articulated_pd"
                if config.surface_normals
                else "direct_wrench_normal_articulated_pd"
            )
        elif not config.record_wrench and config.wrench_coef is None:
            for key in ("direct_wrench", "record_wrench", "surface_normals", "wrench_coef"):
                self.metadata["config"].pop(key)
            for key in ("direct_wrench", "surface_normals", "wrench_coef"):
                self.metadata["dynamics_config"].pop(key)
        replay_config = CompactReplayConfig(
            config.buffer_steps,
            env.num_envs,
            (16, 16),
            self.layout.context_dim,
            self.layout.memory_dim,
            tuple(env.reward_manager.active_terms),
            config.replay_budget_bytes,
            "cpu" if config.replay_device == "cpu" else self.device,
            physics_dim=self.physics.dimension,
            compact_context=True,
            physical_sensor_dim=adapter.sensor_dim,
            contact_impulse=True,
            recompute_geometry=True,
            side_contact=True,
        )
        from math import prod

        row_bytes = env.num_envs * sum(
            prod(shape) * torch.empty((), dtype=dtype).element_size()
            for shape, dtype in replay_type.field_spec(replay_config).values()
        )
        effective_steps = min(config.buffer_steps, config.replay_budget_bytes // row_bytes)
        if effective_steps < max(config.warmup_steps, config.wm_window, config.horizon + 10):
            raise ValueError('Replay budget cannot hold warmup/history; increase --replay_budget_gib')
        if config.replay_device == 'device' and torch.device(self.device).type == 'cuda':
            free, _ = torch.cuda.mem_get_info(self.device)
            # Leave room for lazy optimizer states, BPTT, simulation CUDA graphs and compiler workspaces.
            reserve = 12 * 1024**3
            if effective_steps * row_bytes > free - reserve:
                raise ValueError(
                    f'GPU replay needs {effective_steps*row_bytes/1024**3:.2f} GiB plus 12 GiB reserve; '
                    f'free={free/1024**3:.2f} GiB. Lower --replay_budget_gib or use --replay_device cpu'
                )
        self.replay = replay_type(replace(replay_config, steps=effective_steps), schema_id=adapter.schema_id)
        if config.split_wrench:
            self.replay.enable_source_supervision(self.metadata["contact_sources"])
        self.replay.context_resolver = lambda identity, origin, seed: self.adapter.reference_cache.contexts(
            self.layout, identity, origin, seed, 0, self.adapter.foot_ref_ids
        )[0]
        self.metadata['replay_storage'] = {
            'requested_steps': config.buffer_steps,
            'effective_steps': effective_steps,
            'bytes_per_transition': row_bytes // env.num_envs,
            'allocated_bytes': self.replay.allocated_bytes,
            'context_seed_dim': 65,
            'reference_frame_skips': env.reference.frame_skips,
            'foot_ids': adapter.foot_ref_ids,
        }
        print(
            f'[WM-replay] {config.replay_device} requested={config.buffer_steps} effective={effective_steps} '
            f'allocated={self.replay.allocated_bytes/1024**3:.3f} GiB context=65 (reference reconstructed)',
            flush=True,
        )
        self.collector = CompactCollector(adapter, env.step, self.replay)
        self._reset_history()
        self.base_before = {name: value.clone() for name, value in self.policy.base.state_dict().items()}

    def _height(self, state, physics):
        return self.task.terrain_height(state, self.task.bodies(state, physics))

    def _provider(self, ids=None, physics=None):
        if physics is None:
            physics = self.adapter.physics_reader.read()
        if ids is not None:
            physics = physics[ids]
        return CompactInputProvider(
            self.layout,
            self.physics,
            physics,
            self.noise,
            body_names=self.task.analytic.kinematics.body_names,
        )

    @torch.no_grad()
    def _reset_history(self):
        snapshot = self.adapter.read()
        self.provider = self._provider(physics=snapshot.physics)
        previous = self.layout.memory(snapshot.memory)["previous_action"]
        state = unflatten_state(snapshot.state)
        frame = self.provider.proprio(state, previous)
        self.history = frame[:, None].expand(-1, 10, -1).clone()
        self.sensor_memory = self.model.sensor.initial(frame)
        self.policy.set_feedback(self.config.feedback_enabled(self.iteration))

    @torch.no_grad()
    def collect(self, steps):
        rewards = []
        snapshot = self.adapter.read() if steps else None
        for collected_step in range(steps):
            context = snapshot.context
            self.provider.physics = snapshot.physics
            state = unflatten_state(snapshot.state)
            geometry = height_features(snapshot.height)
            reference = self.provider.motion_reference(state, context)
            recorded_sensor = alignment_contact = None
            from triview.rssm.model import pack_sensor
            from triview.rssm.mechanics import contact_features

            self.policy.set_feedback(self.config.feedback_enabled(self.iteration))
            terrain = self.task.grounded_terrain
            data = self.env.scene["robot"].data
            depth = terrain.camera(
                data.body_link_pos_w[:, terrain.torso], quat_to_mat(data.body_link_quat_w[:, terrain.torso])
            )
            recorded_sensor = pack_sensor(self.history[:, -1], depth)
            belief = self.model.sensor.observe(self.sensor_memory, self.history[:, -1], depth)
            decision = self.policy(self.history, reference, self.model.sensor, belief)
            # This measurement is made after the decision and before the
            # simulator advances. Only the real-history KL branch reads it.
            alignment_contact = contact_features(self.task.mesh_frame(state, snapshot.physics))
            base, residual = decision.base_action, decision.residual
            self.env._wm_residual_limit = self.config.residual_limit
            self.env._wm_log_authority = (residual.detach(), base.detach(), snapshot.valid)
            # SuperMimic exploration is real-collection-only. Preserve the
            # action=base+scale*residual contract, including rate memory.
            residual = residual + self.config.action_noise * torch.randn_like(residual)
            action = base + self.policy.residual_scale * residual
            self.env._wm_log_action = action.detach()
            output = self.collector.collect(
                action, residual, before=snapshot, sensor=recorded_sensor, alignment_contact=alignment_contact
            )
            after, _, terminated, timeout, components = self.adapter.capture
            self._observe_real_transition(
                snapshot, after, components, terminated, timeout, residual, geometry
            )
            self.adapter.audit_transition(snapshot, after, components, terminated, timeout)
            # Use exactly the same post-reset observation as the continuity check.
            following = self.collector.last_following
            previous = self.layout.memory(following.memory)["previous_action"]
            next_state = unflatten_state(following.state)
            frame = self.provider.proprio(next_state, previous, physics=following.physics)
            executed = self.layout.memory(after.memory)['previous_action']
            reset = ~(self.collector.last_continuation & snapshot.valid & after.valid & following.valid)
            self.sensor_memory = self.model.sensor.commit(belief, executed, reset)
            ended = reset[:, None, None]
            self.history = torch.where(
                ended, frame[:, None], self.provider.append_history(self.history, frame)
            )
            snapshot = following
            rewards.append(output[1].mean())
            self.schedule.sim_steps += self.env.num_envs
            if steps >= 32 and (collected_step + 1) % 8 == 0:
                print(
                    f"[WM-collect] rank={self.rank} {collected_step+1}/{steps} replay={self.replay.size} numerical_resets={self.env.numerical_resets}",
                    flush=True,
                )
        if self.replay.size:
            generations = self.replay.data['reference_id'][: self.replay.size, :, 0].unique().tolist()
            self.adapter.reference_cache.prune(generations)
        return float(torch.stack(rewards).mean()) if rewards else None

    @torch.no_grad()
    def _observe_real_transition(self, before, after, components, terminated, timeout, residual, geometry):
        # Reference train.collect updates normalizers once per NEW real step,
        # never ten times over randomly resampled windows of the same data.
        sequence = lambda value: value[:, None]
        state = unflatten_state(before.state)
        following = unflatten_state(after.state)
        action = self.layout.memory(after.memory)['previous_action']
        batch = CompactBatch(
            PhysicalState(*(sequence(v) for v in state)),
            PhysicalState(*(sequence(v) for v in following)),
            sequence(geometry),
            None,
            sequence(action),
            sequence(residual),
            sequence(before.physics),
            sequence(before.context),
            sequence(before.memory),
            sequence(components),
            self.layout.reward_names,
            sequence(after.auxiliary),
            sequence(terminated),
            sequence(terminated | timeout),
            sequence(before.valid & after.valid),
        )
        update_compact_normalizers(self.model, self.task, batch)

    def update(self, iteration):
        cfg = self.config
        update_tick = time.monotonic()
        wm_capturing = self.dynamics_graph is not None and self.dynamics_graph.graph is None
        wm_updates_applied = 0
        contact_counts = {}
        valid_transitions = torch.zeros((), dtype=torch.long, device=self.device)
        for _ in range(cfg.wm_updates):
            batch = self.replay.sample_dynamics_batch(cfg.wm_batch, cfg.wm_window, self.device)
            opt = self.optimizers["world_model"]
            opt.zero_grad(set_to_none=True)
            if self.dynamics_graph is None:
                wm_losses = compact_multistep_loss(self.model, self.task, batch, self.kernels)
            else:
                # All ranks use the same fixed window count, so the gradient
                # of sum(mask * loss) / B already has the correct local scale.
                wm_losses = self.dynamics_graph.backward(batch)
            for key, value in wm_losses.items():
                if key.startswith(
                    ("contact/force15/", "contact/stumble", "contact/phase/", "contact/velocity/")
                ):
                    contact_counts[key] = contact_counts.get(key, 0) + value.detach()
            wm_loss = wm_losses["loss"]
            if all_ranks_have(wm_losses["valid_transitions"] == 0, self.device):
                continue
            if not all_ranks_have(torch.isfinite(wm_loss.detach()), self.device):
                raise FloatingPointError("Nonfinite WM objective on at least one rank")
            if self.dynamics_graph is None:
                sample_weighted_loss(wm_loss, wm_losses["batch_sequences"]).backward()
            average_gradients(self.model.parameters())
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite WM gradient")
            opt.step()
            wm_updates_applied += 1
            valid_transitions = valid_transitions + wm_losses["valid_transitions"]
        self.model.zero_grad(set_to_none=True)
        metrics = {
            "wm_loss": float(wm_losses["log_loss"]),
            **{
                'wm_' + key: float(value.detach())
                for key, value in wm_losses.items()
                if key not in ('loss', 'log_loss', 'valid_transitions', 'batch_sequences')
            },
            "actor_enabled": self.schedule.actor_enabled(iteration),
            "actor_updated": False,
        }
        self.policy.set_feedback(cfg.feedback_enabled(iteration))
        metrics['lineage'] = 'triview_rssm'
        metrics['film_enabled'] = self.policy.feedback
        metrics['actor_cuda_graph'] = False
        metrics['wm_graph_capture'] = wm_capturing
        metrics['actor_graph_capture'] = False
        metrics.update({'wm_all_' + k: float(v) for k, v in contact_counts.items()})
        metrics['wm_cuda_graph'] = self.dynamics_graph is not None
        metrics['wm_updates_applied'] = wm_updates_applied
        metrics['wm_valid_transitions'] = int(valid_transitions)
        metrics['wm_first_compiled_update'] = (
            bool(wm_updates_applied) and cfg.compile and not self._wm_kernel_warm
        )
        metrics['actor_first_compiled_update'] = False
        self._wm_kernel_warm |= bool(wm_updates_applied)
        metrics.update(
            wm_update_time=time.monotonic() - update_tick,
            wm_batch_per_rank=cfg.wm_batch,
            wm_updates=cfg.wm_updates,
            actor_batch_per_rank=cfg.pi_batch,
            actor_batch_global=cfg.pi_batch * self.world_size,
            imagination_sample_time=0.0,
            actor_critic_time=0.0,
        )
        if metrics["actor_enabled"] and not wm_updates_applied:
            metrics["actor_skip_reason"] = "No valid world-model transitions on any rank"
        if metrics["actor_enabled"] and wm_updates_applied:
            sample_tick = time.monotonic()
            selected = None
            try:
                selected = self.replay.sample_imagination(cfg.pi_batch, cfg.horizon)
            except ValueError as error:
                metrics["actor_skip_reason"] = str(error)
            if all_ranks_have(selected is not None, self.device):
                window, actual_history, ids = selected
                identities = torch.stack((ids, window['episode_id'][:, 0], window['episode_step'][:, 0]), -1)
                metrics['imagination_unique_start_fraction'] = len(torch.unique(identities, dim=0)) / len(ids)
                xi = window["physics"][:, 0].to(self.device)
                provider = self._provider(physics=xi)
                with torch.no_grad():
                    sensor_prefix = None
                    sensor_prefix = tuple(
                        actual_history[key].to(self.device) for key in ('sensor', 'action', 'episode_step')
                    )
                    history = sensor_prefix[0][..., :93]
                    foot_history = None
                    state = unflatten_state(window["state"][:, 0].to(self.device))
                    geometry = self._height(state, xi)
                    memory = window["memory"][:, 0].to(self.device)
                    contexts = self.adapter.reference_cache.contexts(
                        self.layout,
                        window['reference_id'][:, 0],
                        window['reference_origin'][:, 0],
                        window['context'][:, 0],
                        cfg.horizon,
                        self.adapter.foot_ref_ids,
                    )
                metrics['imagination_sample_time'] = time.monotonic() - sample_tick
                actor_tick = time.monotonic()
                metrics['actor_first_compiled_update'] = cfg.compile and not self._actor_kernel_warm
                metrics["actor_cuda_graph"] = self.actor_graph is not None
                captures_before = self.actor_graph.captures if self.actor_graph else 0
                real_values = None
                if cfg.real_value_coef:
                    from triview.rssm.refinement import sample_real_values

                    real_values = sample_real_values(self, cfg.pi_batch, ImaginedUpdateConfig.gamma)
                values = compact_actor_critic_update(
                    self.model,
                    self.task,
                    self.policy,
                    self.critic,
                    provider,
                    CompactStart(
                        state,
                        geometry,
                        memory,
                        history,
                        xi,
                        foot_history,
                        window["initial_contact"].to(self.device),
                        sensor_prefix,
                    ),
                    contexts,
                    self.optimizers["actor"],
                    self.optimizers["critic"],
                    config=ImaginedUpdateConfig(
                        real_residual_coef=cfg.real_residual_coef,
                        imagination_guard=cfg.imagination_guard,
                        real_value_coef=cfg.real_value_coef,
                        adaptive_value=cfg.adaptive_value,
                        value_state_rms=cfg.value_state_rms,
                        preimpact_coef=cfg.preimpact_coef,
                        critic_huber_delta=cfg.critic_huber_delta,
                    ),
                    kernels=self.kernels,
                    actor_graph=self.actor_graph,
                    real_values=real_values,
                    upper_waist_coef=cfg.upper_waist_coef,
                    flat_identity_coef=cfg.flat_identity_coef,
                )
                if "imagination_trace" in values:
                    metrics["imagination_trace"] = values.pop("imagination_trace").tolist()
                metrics.update(
                    {key: float(value) if torch.is_tensor(value) else value for key, value in values.items()}
                )
                if self.actor_graph is not None:
                    metrics['actor_graph_capture'] = self.actor_graph.captures > captures_before
                metrics['actor_critic_time'] = time.monotonic() - actor_tick
                self._actor_kernel_warm = True
            else:
                metrics.setdefault("actor_skip_reason", "Another rank has no continuous imagined start")
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("WM gradients leaked across phases")
        return metrics

    def save(self):
        if getattr(self.env, "wrench_recorder", None) is not None:
            audit = self.env.wrench_recorder.report()
            (self.run_dir / "wrench_audit.json").write_text(json.dumps(audit, indent=2))
        (self.run_dir / 'reward_sequence_audit.json').write_text(
            json.dumps(self.adapter.reward_sequence_report(), indent=2) + '\n'
        )
        path = self.run_dir / f"model_{self.iteration-1}.pt"
        save_checkpoint(
            path,
            self.modules,
            self.optimizers,
            metadata=self.metadata,
            iteration=self.iteration,
            replay=self.replay,
            runner_state=self.schedule.state_dict()
            | {
                "environment": self.env.training_state_dict(),
                "logging": self.env.telemetry.state_dict(),
                "reference_cache": self.adapter.reference_cache.state_dict(),
            },
        )
        if self.config.checkpoint_keep:
            checkpoints = sorted(self.run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
            for expired in checkpoints[: -self.config.checkpoint_keep]:
                expired.unlink()
        return path

    def resume(self, path, *, fork_objective=False, fork_shank_support=False, fork_unified_contact=False):
        counters = {}
        expected = self.metadata
        if fork_objective:
            prior = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["metadata"]["config"]
            config = dict(self.metadata["config"])
            for name in (
                "imagination_guard",
                "critic_huber_delta",
                "real_value_coef",
                "adaptive_value",
                "preimpact_coef",
                "value_state_rms",
                "detach_sonic",
            ):
                config.pop(name, None)
                if name in prior:
                    config[name] = prior[name]
            expected = dict(self.metadata, config=config)
        if fork_shank_support or fork_unified_contact:
            if not self.model.config.shank_support:
                raise ValueError("Only an explicit upgrade from a split-wrench checkpoint is supported")
            # Weight-free solver change. Check the old physical contract strictly
            # during loading, then enable the new solver before any computation.
            if self.model.config.unified_contact != fork_unified_contact:
                raise ValueError("Contact fork must match the requested solver")
            source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["metadata"][
                "dynamics_config"
            ]
            previous_shank = source.get("shank_support", False)
            if source.get("unified_contact") or (previous_shank and not fork_unified_contact):
                raise ValueError("Use exact resume for an existing solver")
            expected = dict(expected)
            for key in ("config", "dynamics_config"):
                expected[key] = dict(expected[key])
                expected[key].pop("unified_contact", None)
                if not previous_shank:
                    expected[key].pop("shank_support")
            current = self.model.config
            self.model.config = replace(current, shank_support=previous_shank, unified_contact=False)
        try:
            self.iteration = load_checkpoint(
                path,
                self.modules,
                self.optimizers,
                metadata=expected,
                replay=self.replay,
                runner_state=counters,
            )
        finally:
            if fork_shank_support or fork_unified_contact:
                self.model.config = current
        if active():
            iterations = [None] * self.world_size
            dist.all_gather_object(iterations, self.iteration)
            if len(set(iterations)) != 1:
                raise ValueError("Ranks resumed different checkpoint iterations")
        environment = counters.pop("environment")
        self.adapter.reference_cache.load_state_dict(counters.pop('reference_cache'))
        logging_state = counters.pop('logging', None)
        if logging_state is not None:
            self.env.telemetry.load_state_dict(logging_state)
        self.env.load_training_state_dict(environment)
        self.schedule.load_state_dict(counters)
        # Algorithm/replay resume; simulator has a fresh physical state.
        self.env.reset(torch.arange(self.env.num_envs, device=self.device))
        self.collector.mark_external_reset()
        self._reset_history()
        actual = self.env.training_state_dict()
        for name in ("terrain_levels", "terrain_types"):
            torch.testing.assert_close(actual[name], environment[name], atol=0, rtol=0)
        if self.env.dr is not None:
            for name, value in environment["dr"].items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(actual["dr"][name], value, atol=0, rtol=0)
        (self.run_dir / "resume_environment_report.json").write_text(
            json.dumps(
                {
                    "start_iteration": self.iteration,
                    "randomization_restored": self.env.dr is not None,
                    "curriculum_restored": True,
                    "interval_timer_restored": False,
                    "push_enabled": False,
                    "reference_cache_restored": True,
                    "simulator_state_restored": False,
                    "new_replay_episode_ids": self.collector.episode_ids.tolist(),
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"[WM-runner] resumed iteration {self.iteration}; physical env reset; replay boundary cut",
            flush=True,
        )

    def learn(self, max_iterations):
        if max_iterations <= self.iteration:
            raise ValueError("max_iterations must exceed the checkpoint iteration")
        from triview.sim.logging.metrics import TrainingConsole, write_training_scalars

        console = TrainingConsole(max_iterations, self.config.wm_only_iters)
        writer = SummaryWriter(str(self.run_dir))
        self.adapter.install()
        try:
            if not self.schedule.warmup_complete:
                self.collect(self.config.warmup_steps)
                self.schedule.warmup_complete = True
            with (self.run_dir / "iterations.jsonl").open("a", buffering=1) as stream:
                previous_start = None
                while self.iteration < max_iterations:
                    it = self.iteration
                    tick = time.monotonic()
                    reloaded = False
                    interval = self.config.motion_reload_interval
                    if interval and it > 0 and it % interval == 0:
                        reloaded = self.env.reload_motions()
                        if reloaded:
                            self.collector.mark_external_reset()
                            self._reset_history()
                            self.schedule.motion_reloads += 1
                    collection_tick = time.monotonic()
                    motion_reload_time = (
                        collection_tick - tick if interval and it > 0 and it % interval == 0 else 0.0
                    )
                    lr = self.schedule.learning_rate(it)
                    for opt in self.optimizers.values():
                        for group in opt.param_groups:
                            group["lr"] = lr
                    steps = self.schedule.collect_steps()
                    real_reward = self.collect(steps)
                    collection_time = time.monotonic() - tick
                    learning_tick = time.monotonic()
                    metrics = self.update(it)
                    learning_time = time.monotonic() - learning_tick
                    self.env.telemetry.elapsed += collection_time + learning_time
                    self.iteration += 1
                    if self.iteration % self.config.checkpoint_every == 0 or self.iteration == max_iterations:
                        checkpoint = str(self.save())
                    else:
                        checkpoint = None
                    record = {
                        "rank": self.rank,
                        "world_size": self.world_size,
                        "iteration": it,
                        "sim_steps": self.schedule.sim_steps,
                        "collection_steps": steps,
                        "collection_remainder": self.schedule.step_accumulator,
                        "lr": lr,
                        "real_reward": real_reward,
                        "exploration_std": self.config.action_noise,
                        "motion_reloaded": reloaded,
                        "motion_reloads": self.schedule.motion_reloads,
                        "motion_generation": self.env.motion_bank.generation,
                        "terrain_level_mean": float(
                            self.env.native_scene.terrain.terrain_levels.float().mean()
                        ),
                        "curriculum_updates": self.env.curriculum_updates,
                        "push_count": self.env.dr.push_count if self.env.dr is not None else 0,
                        "numerical_resets": self.env.numerical_resets,
                        "seconds": time.monotonic() - tick,
                        "checkpoint": checkpoint,
                        "collection_time": collection_time,
                        "learning_time": learning_time,
                        "motion_reload_time": motion_reload_time,
                        "collection_without_reload_time": learning_tick - collection_tick,
                        **metrics,
                    }
                    if torch.device(self.device).type == "cuda":
                        record["pytorch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
                        record["pytorch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
                    # A start-to-start interval includes the previous JSONL,
                    # TensorBoard flush, and console work excluded by "seconds".
                    if previous_start is not None:
                        record["previous_iteration_wall_s"] = tick - previous_start
                    previous_start = tick
                    stream.write(json.dumps(record) + "\n")
                    scalars = write_training_scalars(writer, self.env, record, world_size=self.world_size)
                    writer.flush()
                    console.log(record, scalars, self.env.telemetry.elapsed)
            for name, value in self.policy.base.state_dict().items():
                torch.testing.assert_close(value, self.base_before[name], atol=0, rtol=0)
            (self.run_dir / "run_report.json").write_text(
                json.dumps(
                    {
                        "next_iteration": self.iteration,
                        "schedule": self.schedule.state_dict(),
                        "frozen_sonic_unchanged": True,
                        "training_configuration_complete": self.env.training_features,
                        "domain_randomization": self.env.dr.report() if self.env.dr is not None else None,
                        "observation_noise_enabled": self.noise is not None,
                        "curriculum_updates": self.env.curriculum_updates,
                        "terrain_levels": self.env.native_scene.terrain.terrain_levels.tolist(),
                        "ready_for_training": self.env.training_features,
                        "solver_parameter_readback": (
                            self.env.dr.audit_solver() if self.env.dr is not None else None
                        ),
                        "terrain_bank_shape": list(self.env.native_scene.terrain.terrain_origins.shape[:2]),
                        "heightfield_shape": None,
                        "heightfield_resolution_m": None,
                        "native_contact_filter": (
                            self.env.terrain_contact_filter.report()
                            if self.env.terrain_contact_filter is not None
                            else None
                        ),
                        "physx_material_equivalence": False,
                    },
                    indent=2,
                )
                + "\n"
            )
        finally:
            self.adapter.uninstall()
            writer.close()
