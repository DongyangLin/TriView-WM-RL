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
from triview.training.segmented import ActionClip, CONTRACT as SEGMENT_CONTRACT, REAL_WEIGHT, SEGMENT
from triview.training.compact_trainer import CompactStart, compact_actor_critic_update
from triview.training.schedule import TrainingSchedule
from triview.training.kinematics import CONTACT_FOOT_LINKS
from triview.training.distributed import (
    active,
    broadcast_modules,
    average_flat_gradient,
    average_gradients,
    all_ranks_have,
    all_rank_flags,
    sample_weighted_loss,
    weight_branch_gradients,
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
        minimum = self.wm_window if getattr(self, "v9", False) else max(self.wm_window, self.horizon + 1)
        if self.buffer_steps < max(self.wm_window, self.horizon + 10) or self.warmup_steps < minimum:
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
        if not 0 <= self.action_noise < float("inf") or self.motion_reload_interval < 0:
            raise ValueError("Invalid collection noise/reload interval")
        if self.replay_device not in ("cpu", "device") or self.checkpoint_keep < 0:
            raise ValueError("Invalid replay placement/checkpoint retention")
        if self.amp not in ("none", "bf16"):
            raise ValueError("Invalid AMP mode")
        TrainingSchedule(self.utd, self.wm_only_iters, self.lr, self.lr_decay_iters)


@dataclass(frozen=True)
class TriViewTrainingConfig(TrainingConfig):
    """Training options for the three estimators, contact model and residual policy."""

    architecture: str = "film"
    residual_head: str = "absolute"
    legacy_absolute: bool = False
    legacy_replay: bool = False
    legacy_v7: bool = False
    legacy_v8: bool = False
    v10: bool = False
    v11: bool = False
    v12: bool = False
    v13: bool = False
    v14: bool = False
    v15: bool = False
    v16: bool = False
    active_contact_regions: tuple[str, ...] = CONTACT_FOOT_LINKS

    @property
    def single_frame(self):
        return self.v15 or self.v16

    @property
    def external_contact(self):
        return self.v14 or self.single_frame

    @property
    def actor_lr_scale(self):
        return .5 if self.single_frame else 1.

    @property
    def bounded_critic(self):
        return self.v13 or self.external_contact

    @property
    def action_value(self):
        return self.v12 or self.bounded_critic

    @property
    def dual_response(self):
        return self.v11 or self.action_value

    @property
    def calibrated(self):
        return self.v11 or self.v12

    response_coef: float = .1
    response_epsilon: float = .03
    warmup_steps: int | None = None
    wm_updates: int | None = None
    pi_batch: int | None = None
    wm_only_iters: int | None = None
    consistency_target: str | None = None
    train_correction: str = "none"
    correction_delay: int = 200
    correction_lr: float = .1
    max_update: float = .02
    residual_step_limit: float | None = None
    nominal_coef: float | None = None
    continuity_coef: float | None = None
    acceleration_coef: float | None = None
    forecast_steps: int | None = None
    action_chunk: bool = True
    chunk_consistency: float | None = None
    residual_limit: float | None = None
    residual_normalization_scale: float = .2
    step_normalization_scale: float = .08
    exploration: str | None = None
    exploration_rho: float = .95
    real_residual_coef: float | None = None
    imagination_guard: bool = True
    real_value_coef: float = 0.0
    adaptive_value: bool = False
    detach_sonic: bool = False
    value_state_rms: float = 0.0
    preimpact_coef: float = 0.0
    critic_huber_delta: float | None = None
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

    @property
    def episode_replay(self):
        return (self.architecture == "v1" and self.residual_head == "absolute"
                and self.forecast_steps == 1 and not self.legacy_replay and not self.legacy_absolute)

    @property
    def v8(self):
        return self.episode_replay and not self.legacy_v7

    @property
    def v9(self):
        return self.v8 and not self.legacy_v8

    def sonic_audit_due(self, completed):
        joint = completed - self.wm_only_iters
        return self.v8 and joint >= int(self.v9) and joint % 500 == 0

    def __post_init__(self):
        if self.architecture not in ("film", "v1"):
            raise ValueError("Unknown TriView architecture")
        absolute = self.architecture == "v1" and self.residual_head == "absolute"
        if self.forecast_steps is None:
            object.__setattr__(self, "forecast_steps", 1 if absolute and not self.legacy_absolute else 5)
        if sum((self.v11, self.v12, self.v13, self.v14, self.v15, self.v16)) > 1:
            raise ValueError("Choose only one v1 version")
        if self.critic_huber_delta is None:
            object.__setattr__(self, "critic_huber_delta", 0. if self.bounded_critic else 2.)
        if self.bounded_critic and self.critic_huber_delta:
            raise ValueError("Bounded critic requires MSE critic regression")
        if self.action_value and (self.architecture != "v1" or self.horizon != 32 or self.wm_window != 8):
            raise ValueError("v1.12–v1.15 require V1, full H=32 and WM window 8")
        if self.dual_response:
            object.__setattr__(self, "v10", True)
            if self.horizon != 32:
                raise ValueError("v1.11 trains on four eight-step segments")
        if self.v10:
            if not self.v9 or self.response_epsilon not in (.01, .03, .05) or not 0 <= self.response_coef < float("inf"):
                raise ValueError("v1.10 requires single-step V1, supported epsilon and nonnegative response weight")
            if self.wm_batch is None:
                object.__setattr__(self, "wm_batch", 512)
            if self.pi_batch is None:
                object.__setattr__(self, "pi_batch", 2048)
        elif (self.response_coef, self.response_epsilon) != (.1, .03):
            raise ValueError("Response options require --v10, --v11, --v12, --v13 or --v14/--v15")
        for key, value, legacy in (("warmup_steps", 9, 64), ("wm_updates", 10, 8),
                                   ("pi_batch", 4096, 2048), ("wm_only_iters", 0, 1000 if self.v8 else 300)):
            if getattr(self, key) is None:
                object.__setattr__(self, key, value if self.v9 else legacy)
        if self.real_residual_coef is None:
            object.__setattr__(self, "real_residual_coef", .01 if self.v8 else .25)
        super().__post_init__()
        single = self.episode_replay
        for key, default in (("nominal_coef", 1.), ("chunk_consistency", .05)):
            if getattr(self, key) is None:
                object.__setattr__(self, key, 0. if single else default)
            if single and getattr(self, key):
                raise ValueError(f"Single-step V1 requires {key}=0")
        for key, legacy in (("residual_step_limit", .08), ("continuity_coef", 1.e-4), ("acceleration_coef", 1.e-7)):
            if getattr(self, key) is None:
                object.__setattr__(self, key, 0. if absolute else legacy)
        if self.consistency_target is None:
            object.__setattr__(self, "consistency_target", "action" if absolute else "residual")
        if self.residual_limit is None:
            object.__setattr__(self, "residual_limit", 0. if self.architecture == "v1" else .2)
        if self.exploration is None:
            object.__setattr__(self, "exploration", "trajectory" if self.architecture == "v1" else "action")
        if self.exploration not in ("trajectory", "action") or not 0 <= self.exploration_rho < 1:
            raise ValueError("Invalid exploration mode or correlation")
        if self.exploration == "trajectory" and self.architecture != "v1":
            raise ValueError("Trajectory exploration requires V1")
        if self.train_correction not in ("none", "physical") or (
            self.architecture != "v1" and self.train_correction != "none"
        ):
            raise ValueError("Invalid training correction mode")
        if self.architecture == "v1":
            if self.residual_head not in ("absolute", "quadratic") or self.consistency_target not in ("action", "residual"):
                raise ValueError("Unknown V1 residual head or consistency target")
            if absolute:
                if (self.residual_limit or self.residual_step_limit or self.train_correction != "none"
                        or self.continuity_coef or self.acceleration_coef):
                    raise ValueError("Absolute chunks do not use projection, coefficient penalties or correction")
                if self.forecast_steps > 1 and (self.horizon < self.forecast_steps or self.chunk_consistency <= 0):
                    raise ValueError("Absolute tail supervision needs horizon >= forecast_steps and positive chunk consistency")
            elif self.consistency_target != "residual":
                raise ValueError("Historical quadratic policies use residual consistency")
            if (self.direct_wrench or self.split_wrench or self.wrench_coef or self.adaptive_value
                    or self.preimpact_coef or self.real_value_coef or self.detach_sonic or not self.action_chunk):
                raise ValueError("V1 requires the residual policy and physical returns without legacy solver options")
            if self.correction_delay < 0 or not all(0 <= x < float("inf") for x in
                    (self.nominal_coef, self.continuity_coef, self.acceleration_coef)):
                raise ValueError("Invalid V1 schedule or regularization")
            self.trajectory(5)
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
        if self.architecture == "v1" and self.train_correction == "none":
            return False
        delay = self.correction_delay if self.architecture == "v1" else self.film_delay
        return iteration >= self.wm_only_iters + delay

    def trajectory(self, frame_skip):
        from triview.rssm.trajectory import TrajectoryConfig
        return TrajectoryConfig(
            self.forecast_steps, self.residual_limit or None, self.residual_step_limit or None,
            self.correction_lr, self.max_update, frame_skip,
            residual_normalization_scale=self.residual_normalization_scale,
            step_normalization_scale=self.step_normalization_scale,
        )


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
    if config.architecture == "v1":
        from triview.rssm.controller import TrajectoryPolicy
        from triview.rssm.decoders import KinematicRSSM, V1Config

        recorder = adapter.env.wrench_recorder
        trajectory = config.trajectory(adapter.env.reference.frame_skips)
        contact_options = {}
        if config.action_value and not config.external_contact:
            from triview.sim.backend.wrench import allowed_contact_pairs
            contact_options["contact_pairs"] = allowed_contact_pairs(adapter.env)
        if config.external_contact:
            from triview.rssm.contact_decoder import LAYOUT, V15_LAYOUT
            from triview.rssm.contact_geometry import register_regions
            spec = register_regions(recorder.groups.table, config.active_contact_regions,
                                    adapter.task.analytic.kinematics.body_names)
            contact_options.update(V15_LAYOUT if config.single_frame else LAYOUT, contact_spec=spec)
            if config.v16:
                contact_options["response_prior"] = True
        cfg = V1Config(**contact_options,
            regions=recorder.names, feet=recorder.foot_regions, undesired=recorder.undesired,
            ankle_dim=len(adapter.ankle_acceleration_ids), forecast_steps=config.forecast_steps,
            chunk_consistency=config.chunk_consistency, view_kl=config.view_kl,
            frame_skip=trajectory.frame_skip, continuity_coef=config.continuity_coef,
            acceleration_coef=config.acceleration_coef, nominal_coef=config.nominal_coef,
            wm_recursive_coef=.25 if config.episode_replay else 0.,
            student_depth=config.v10,
            stumble_coef=config.stumble_coef if config.dual_response else None,
            action_value=config.action_value,
            substeps=adapter.env.decimation if config.v9 else 0,
            physics_dt=adapter.env.physics_dt if config.v9 else 0.,
        )
        return KinematicRSSM(cfg), TrajectoryPolicy(
            FrozenSonicBase(sonic_base), cfg, trajectory,
            residual_head=config.residual_head, consistency_target=config.consistency_target,
            legacy_absolute=config.legacy_absolute,
        )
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


EXPLORATION_FIELDS = ("exploration", "exploration_rho", "residual_normalization_scale", "step_normalization_scale")


def v1_phases(mode):
    return ("wm", "proposal", "physical") if mode == "physical" else ("wm", "proposal")


def v1_resume_metadata(target, source, fork):
    """Build the expected source contract without relaxing unrelated fields."""
    config = dict(target["config"])
    previous = source["config"].get("train_correction", "physical")
    if previous not in ("physical", "none"):
        raise ValueError("Unknown source correction mode")
    if fork != (previous != config["train_correction"]):
        raise ValueError("Changing --train-correction requires --fork-train-correction and a different mode")
    expected = dict(target, config=config, phases=v1_phases(previous))
    if "train_correction" in source["config"]:
        config["train_correction"] = previous
    else:
        # Original V1 implicitly scheduled physical correction and exported a speed gate.
        config.pop("train_correction")
        expected.pop("deployment")
        expected["deployment_speed"] = "wm_horizontal"
    if "exploration" in config and "exploration" not in source["config"]:
        if (config["exploration"] != "action" or config["exploration_rho"] != .95
                or config["residual_normalization_scale"] != config["residual_limit"]
                or config["step_normalization_scale"] != config["residual_step_limit"]):
            raise ValueError("Legacy V1 requires action noise and original normalization scales")
        for key in EXPLORATION_FIELDS:
            config.pop(key)
        trajectory = dict(target["trajectory"])
        trajectory.pop("residual_normalization_scale")
        trajectory.pop("step_normalization_scale")
        expected["trajectory"] = trajectory
    return expected


def _scalar_metrics(values):
    """One D2H copy for the scalar losses and diagnostic counters."""
    tensors = [v.detach().reshape(()) for v in values.values()]
    return dict(zip(values, torch.stack(tensors).tolist(), strict=True))


class TriViewRunner:
    response = None

    @property
    def v1(self):
        return self.config.architecture == "v1"

    def __init__(self, env, adapter, *, sonic_base, urdf, run_dir, config=TriViewTrainingConfig()):
        config = config.for_num_envs(env.num_envs, dist.get_world_size() if active() else 1)
        self.env, self.adapter, self.config = env, adapter, config
        adapter.event_touchdown = config.event_touchdown
        self.device = env.device
        from triview.training.memory import DeviceMemory
        self.device_memory = DeviceMemory(self.device) if config.bounded_critic and torch.device(self.device).type == "cuda" else None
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
        self.wm_update_id = 0
        if config.episode_replay:
            adapter.schema_id += "-v8-sonic" if config.v8 else "-v7-episode"
        self._wm_kernel_warm = False
        self._actor_kernel_warm = False
        self.layout = adapter.layout
        self.task = adapter.task
        self.physics = adapter.physics
        self.task.register_buffer("action_scale", env.action_scale.detach().clone(), persistent=False)
        from triview.rssm.replay import RSSMReplay

        replay_type = RSSMReplay
        if self.v1:
            from triview.rssm.replay import V1Replay
            from triview.sim.backend.wrench import BodyRecorder

            adapter.record_v1 = True
            env.wrench_recorder = BodyRecorder(
                env, adapter.foot_sensor_ids, adapter.undesired_contact_ids, external_only=config.external_contact
            )
            replay_type = V1Replay
            if config.v10:
                from triview.rssm.replay import DepthReplay
                from triview.sim.terrain.student_depth import StudentDepth
                replay_type = DepthReplay
                adapter.schema_id += "-v10-camera"
                terrain = self.task.grounded_terrain
                terrain.student = StudentDepth(terrain.mesh, self.task.analytic.kinematics.body_names, adapter.urdf)
        elif config.record_wrench or config.direct_wrench or config.wrench_coef:
            from triview.rssm.replay import ContactSourceReplay, WrenchReplay
            from triview.sim.backend.wrench import WrenchRecorder

            env.wrench_recorder = WrenchRecorder(
                env, adapter.foot_sensor_ids, contact_sources=config.contact_sources
            )
            replay_type = ContactSourceReplay if config.contact_sources else WrenchReplay
        if config.external_contact:
            groups = env.wrench_recorder.groups
            adapter.schema_id += "-last-" + groups.table["hash"]
        snapshot = adapter.read()
        self.model, self.policy = build_triview_modules(adapter, sonic_base, config)
        self.model.to(self.device)
        from triview.training.dynamics_graph import wm_branches, wm_parameters
        self.wm_parameters = wm_parameters(self.model)
        if config.v9:
            self.wm_branches = wm_branches(self.model)
        self.policy.to(self.device)
        from triview.sim.task.config import training_contract
        from triview.training.observation_noise import ObservationNoise

        self.training_contract = training_contract()
        noise = self.training_contract["noise"]
        self.noise = ObservationNoise(
            noise["PolicyCfg"], noise["MotionRefG1Cfg"]["motion_anchor_ori_b_mf_nonflat"]
        )
        self.task.observation_noise = self.noise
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
        from triview.training.critic import value_upper_bound

        v_max = (value_upper_bound(env.reward_manager, env.step_dt, ImaginedUpdateConfig.gamma)
                 if config.bounded_critic else None)
        self.critic = ValueCritic(features.shape[-1], v_max=v_max).to(self.device)
        self.kernels = CompactKernels(self.model, self.task, enabled=config.compile)
        # All v1.13 stages run serially on this rank's training stream. WM and
        # response finish backward before another graph runs, paired results
        # are cloned, and no stage interrupts the actor forward/backward pair.
        pool = torch.cuda.graph_pool_handle() if self.device_memory else None
        self.actor_graph = None
        if config.actor_graph and torch.device(self.device).type == "cuda":
            from triview.rssm.actor_graph import ActorGraph

            self.actor_graph = ActorGraph(pool)
        self.response_graph = None
        self.dynamics_graph = None
        if config.wm_graph and not config.compile and torch.device(self.device).type == "cuda":
            from triview.training.dynamics_graph import DynamicsGraph

            self.dynamics_graph = DynamicsGraph(self.model, self.task, pool)
            if config.bounded_critic:
                from triview.training.dynamics_graph import LocalGraph
                self.response_graph = LocalGraph(pool)
        self.modules = {
            "world_model": self.model,
            "policy": self.policy,
            "critic": self.critic,
            "task": self.task,
        }
        adam_options = {"fused": True} if torch.device(self.device).type == "cuda" else {}
        self.optimizers = {
            "world_model": torch.optim.Adam(self.wm_parameters, lr=config.lr, **adam_options),
            "actor": torch.optim.Adam(
                self.policy.actor.parameters(), lr=config.lr * config.actor_lr_scale, betas=(0.9, 0.95), **adam_options
            ),
            "critic": torch.optim.Adam(self.critic.parameters(), lr=config.lr, **adam_options),
        }
        if config.action_value:
            from triview.training.action_value import ValueTraining
            self.value_training = ValueTraining(graph=config.actor_graph, pool=pool)
            self.optimizers["action_value"] = torch.optim.Adam(self.model.sensor.value.parameters(),
                                                               lr=config.lr, **adam_options)
            self.critic.norm.count = self.critic.norm.count.double()
        broadcast_modules((self.model, self.policy, self.critic))
        self.target_critic = self.action_clip = self.value_rng = None
        if config.calibrated:
            from copy import deepcopy
            self.target_critic = deepcopy(self.critic).requires_grad_(False).eval()
            self.modules["target_critic"] = self.target_critic
        if config.dual_response:
            self.action_clip = ActionClip(config.horizon, config.pi_batch, self.device, fixed=config.action_value)
            self.value_rng = torch.Generator(device=self.device).manual_seed(torch.initial_seed() + 71843)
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
        # The checkpoint version encodes both the Actor input layout and the loss reductions.
        self.metadata["config"].pop("legacy_absolute")
        self.metadata["config"].pop("legacy_replay")
        self.metadata["config"].pop("legacy_v7")
        self.metadata["config"].pop("legacy_v8")
        if not config.v11:
            self.metadata["config"].pop("v11")
            if self.v1 and not config.action_value:
                self.metadata["dynamics_config"].pop("stumble_coef")
        if config.v16:
            self.metadata.update(response_prior=True, curriculum="stratified_start_v1",
                                 reward_layout="progress_support_settle_v16")
        else:
            self.metadata["config"].pop("v16")
            self.metadata["dynamics_config"].pop("response_prior", None)
        if not config.v15:
            self.metadata["config"].pop("v15")
        if not config.v13:
            self.metadata["config"].pop("v13")
        if not config.v14:
            self.metadata["config"].pop("v14")
        if config.single_frame:
            from triview.rssm.contact_decoder import V15_LAYOUT
            self.metadata.update(V15_LAYOUT, actor_lr_scale=config.actor_lr_scale)
            self.metadata["config"]["actor_lr_scale"] = config.actor_lr_scale
        else:
            for key in ("actor_hidden_dims", "isolate_contact", "online_rollout_steps", "value_layout"):
                self.metadata["dynamics_config"].pop(key, None)
        if config.external_contact:
            table = env.wrench_recorder.groups.table
            self.metadata["dynamics_config"].pop("contact_pairs")
            self.metadata.update(actor_layout=self.model.config.actor_layout, contact_layout=self.model.config.contact_layout,
                                 group_table=table, group_hash=table["hash"])
        else:
            self.metadata["config"].pop("active_contact_regions")
            for key in ("actor_layout", "contact_layout", "contact_spec"):
                self.metadata["dynamics_config"].pop(key, None)
        if not config.v12:
            self.metadata["config"].pop("v12")
        if not config.action_value:
            self.metadata["dynamics_config"].pop("action_value", None)
            self.metadata["dynamics_config"].pop("contact_pairs", None)
        if not config.v10:
            for key in ("v10", "response_coef", "response_epsilon"):
                self.metadata["config"].pop(key)
            self.metadata["dynamics_config"].pop("student_depth", None)
        if self.v1 and not config.v9:
            self.metadata["dynamics_config"].pop("substeps")
            self.metadata["dynamics_config"].pop("physics_dt")
        if self.v1 and not config.episode_replay:
            self.metadata["dynamics_config"].pop("wm_recursive_coef")
        if not config.real_residual_coef:
            self.metadata["config"].pop("real_residual_coef")
        if not self.v1 and not config.residual_limit:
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
                self.metadata["dynamics_config"].pop(key, None)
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
                self.metadata["dynamics_config"].pop(key, None)
        if self.v1:
            from triview.training.reward_groups import GROUPS, grouped_rewards
            names = self.layout.reward_names
            grouped_rewards(torch.zeros(len(names)), names)
            terms = [env.reward_manager.get_term_cfg(name) for name in GROUPS["smoothness"]]
            self.metadata.update(
                runner_version=6 if self.policy.rollout_regularization else (5 if self.policy.actor.absolute else 4),
                architecture="triview_v1", lineage="triview_v1",
                policy_architecture=config.residual_head, sole_force="body_wrench", contact_calibration="body_event_bce",
                contact_sources=env.wrench_recorder.sources, actor_return="physical",
                wm_loss_reduction="valid_mean", reward_groups=GROUPS,
                smoothness_weights=tuple(t.weight * env.step_dt for t in terms),
                slow_threshold=terms[1].params["max_ref_lin_vel_xy"],
                command="sonic_10x64_term_major_hold_linear_v1", deployment="actor_only",
                trajectory=asdict(self.policy.actor.config),
                phases=v1_phases(self.config.train_correction), reconstruction="pelvis_link_trapezoid_50hz",
                execution=("velocity_offset_difference_v1" if config.exploration == "trajectory"
                           else "project_after_exploration_v1"),
            )
            if config.episode_replay:
                self.metadata.update(runner_version=9 if config.v9 else (8 if config.v8 else 7), rssm_history_mode="episode",
                                     rssm_refilter_steps=V1Replay.refilter_steps)
            if config.v10:
                from triview.rssm.vision import CONTRACT
                version = next(v for v in (16, 15, 14, 13, 12, 11, 10) if getattr(config, f"v{v}"))
                self.metadata.update(runner_version=version, observation=CONTRACT)
            if config.v8:
                self.metadata.update(actor_return="physical_minus_control", sonic_stride=env.sonic_stride,
                                     control_cost_coef=config.real_residual_coef)
            if config.v11:
                self.metadata.update(actor_return="segmented_physical_minus_control",
                                     segmented=SEGMENT_CONTRACT, contact_calibration="last_substep_stumble")
            if config.action_value:
                self.metadata.update(
                    actor_return="full_prefix_physical_minus_control",
                    full_bptt=dict(SEGMENT_CONTRACT, segment_steps=0, clip_rate=0., norm_rate=.01),
                    actor_chunk_size=512,
                    action_value=dict(pairs=32, interval=8, rms=.01, scale_batches=100, weight=1.),
                    contact_calibration="last_normal_impulses",
                    contact_asset=self.task.analytic.kinematics.asset_sha256,
                )
                if config.single_frame:
                    self.metadata["action_value"].update(
                        layout=self.model.config.value_layout, groups=("interaction", "stability"),
                        horizon=32, gamma=.99, bootstrap=False,
                    )
                if config.bounded_critic:
                    self.metadata["full_bptt"].update(real_weight=0., target_rate=0.)
                    self.metadata["critic_contract"] = dict(
                        bootstrap="online", v_max=v_max, loss="mse", labels="imagined_lambda",
                        detach_history=True, epochs=ImaginedUpdateConfig.critic_epochs,
                        minibatches=ImaginedUpdateConfig.critic_minibatches,
                    )
                    print(f"[v1.{version}] critic={self.metadata['critic_contract']}", flush=True)
                if config.external_contact:
                    geometry = self.model.dynamics.impulses.geometry
                    contact_info = (f"regions={config.active_contact_regions} "
                                    f"groups={len(geometry.group_ids)}/{len(table['keys'])} hash={table['hash']}")
                else:
                    contact_info = f"pairs={self.model.config.contact_pairs}"
                print(f"[v1.{self.metadata['runner_version']}] rank={self.rank} wm={config.wm_batch} actor={config.pi_batch*self.world_size} "
                      f"H=32 full BPTT, control={config.real_residual_coef} stumble={config.stumble_coef} "
                      f"response={config.response_coef} {contact_info}",flush=True)
            if self.policy.actor.absolute:
                self.metadata["execution"] = "absolute_" + config.exploration
            else:
                # Keep the original v4 checkpoint contract for quadratic runs.
                self.metadata["config"].pop("residual_head")
                self.metadata["config"].pop("consistency_target")
        else:
            for key in ("residual_head", "consistency_target", *EXPLORATION_FIELDS, "architecture", "train_correction", "correction_delay", "correction_lr", "max_update",
                        "residual_step_limit", "nominal_coef", "continuity_coef", "acceleration_coef"):
                self.metadata["config"].pop(key)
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
            impulse_groups=len(groups.table["keys"]) if config.external_contact else 0,
            region_count=len(self.model.config.regions) if self.v1 else 0,
            rssm_dim=self.model.config.memory_dim if config.episode_replay else 0,
            sonic_stride=env.sonic_stride if config.v8 else 0,
        )
        from math import prod

        row_bytes = env.num_envs * sum(
            prod(shape) * torch.empty((), dtype=dtype).element_size()
            for shape, dtype in replay_type.field_spec(replay_config).values()
        )
        extra_bytes = 0
        if config.v10:
            image_bytes = env.num_envs * 18 * 32 * 4
            row_bytes += image_bytes
            extra_bytes = 32 * image_bytes + 8 * env.num_envs
        effective_steps = min(config.buffer_steps, (config.replay_budget_bytes - extra_bytes) // row_bytes)
        if effective_steps < max(config.warmup_steps, config.wm_window, config.horizon + 10):
            raise ValueError('Replay budget cannot hold warmup/history; increase --replay_budget_gib')
        if config.replay_device == 'device' and torch.device(self.device).type == 'cuda':
            free, _ = torch.cuda.mem_get_info(self.device)
            # Leave room for lazy optimizer states, BPTT, simulation CUDA graphs and compiler workspaces.
            # At the v1.11 reference scale the v1.10 baseline peaked below 17 GiB
            # reserved including simulation tensors and replay. Keep headroom for
            # graphs without rejecting a 200-row buffer over allocator granularity.
            reserve_gib = 11.5 if config.dual_response else 12
            reserve = reserve_gib * 1024**3
            allocated = effective_steps * row_bytes + extra_bytes
            if allocated > free - reserve:
                # Motion and terrain construction may have left unused allocator blocks.
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(self.device)
            if allocated > free - reserve:
                raise ValueError(
                    f'GPU replay needs {allocated/1024**3:.2f} GiB plus {reserve_gib} GiB reserve; '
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
        self.response = None
        if config.v10 and config.response_coef and env.sonic_only is not None:
            from triview.sim.response import ResponseCollector
            self.response = ResponseCollector(self)
            self.metadata["response"] = self.response.contract
        self.base_before = {name: value.clone() for name, value in self.policy.base.state_dict().items()}

    def _height(self, state, physics):
        return self.task.terrain_height(state, self.task.bodies(state, physics))

    @property
    def bootstrap_critic(self):
        return self.critic if self.target_critic is None else self.target_critic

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
        if self.config.v10:
            self.camera_step = torch.zeros(len(frame), dtype=torch.long, device=self.device)
            self.camera_delay = frame.new_zeros(len(frame))
            self.camera_frames = frame.new_zeros(len(frame), 32, 18, 32)
        self.residual_velocity = torch.zeros_like(previous)
        if self.v1:
            from triview.sim.logging.v1 import V1Metrics
            from triview.rssm.trajectory import TrajectoryExploration

            self.v1_metrics = V1Metrics(self)
            self.exploration = None
            if self.config.exploration == "trajectory" and self.config.action_noise:
                self.exploration = TrajectoryExploration(
                    previous, self.config.action_noise, self.config.exploration_rho
                )
        self.policy.set_feedback(self.config.feedback_enabled(self.iteration))

    @torch.no_grad()
    def collect(self, steps):
        rewards = []
        snapshot = self.adapter.read() if steps else None
        feature_metrics = {}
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
            if self.config.v10:
                from triview.rssm import vision
                fresh, first = self.camera_step % 2 == 0, self.camera_step == 0
                self.camera_delay = torch.where(first, torch.rand_like(self.camera_delay), self.camera_delay)
                raw = terrain.student.capture(data.body_link_pos_w, quat_to_mat(data.body_link_quat_w), fresh)
                image = vision.normalize(raw)
                self.camera_frames = vision.push(self.camera_frames, image, fresh, first)
                depth = vision.visible(self.camera_frames, self.camera_delay)
                recorded_sensor = self.history[:, -1]
            else:
                depth = terrain.camera(
                    data.body_link_pos_w[:, terrain.torso], quat_to_mat(data.body_link_quat_w[:, terrain.torso])
                )
                recorded_sensor = pack_sensor(self.history[:, -1], depth)
            belief = self.model.sensor.observe(self.sensor_memory, self.history[:, -1], depth)
            decision_fields = None
            if self.v1:
                from triview.training.physical_rollout import physical_decision, physical_return
                from triview.training.trainer import frozen_parameters

                contexts = None
                if self.policy.feedback:
                    contexts = self.adapter.reference_cache.contexts(
                        self.layout, snapshot.reference_id, snapshot.reference_origin, context,
                        self.config.forecast_steps - 1, self.adapter.foot_ref_ids)
                # Share the Actor's inner graph only for the same local batch.
                shared = self.actor_graph is not None and self.config.pi_batch == self.env.num_envs
                with frozen_parameters(self.model):
                    decision = physical_decision(self.model, self.policy, self.task, self.history, reference,
                                                 belief, state, snapshot.memory, self.residual_velocity,
                                                 snapshot.physics, contexts, self.config.imagination_guard,
                                                 self.actor_graph.physical_score if shared else physical_return)
                if self.config.v8:
                    residual = decision.residual.masked_fill(self.env.sonic_only[:, None], 0.)
                    decision = decision._replace(residual=residual, proposed=residual,
                                                 action=decision.base_action + residual,
                                                 residual_chunk=residual[:, None])
                decision_fields = dict(task_command=reference, base_action=decision.base_action,
                                       proposed_residual=decision.proposed, corrected_residual=decision.residual,
                                       residual_velocity=self.residual_velocity)
                if self.config.v10:
                    decision_fields.update(image=image, camera_step=self.camera_step, delay=self.camera_delay)
                if self.config.episode_replay:
                    decision_fields.update(
                        rssm_h_in=self.sensor_memory.detach(),
                        wm_update_id=torch.full_like(self.collector.episode_ids, self.wm_update_id),
                    )
            else:
                decision = self.policy(self.history, reference, self.model.sensor, belief)
            # This measurement is made after the decision and before the
            # simulator advances. Only the real-history KL branch reads it.
            alignment_contact = contact_features(self.task.mesh_frame(state, snapshot.physics))
            base, residual = decision.base_action, decision.residual
            self.env._wm_residual_limit = self.config.residual_limit
            self.env._wm_log_authority = (residual.detach(), base.detach(), snapshot.valid)
            # Replay keeps the deterministic proposal and the actually applied control separately.
            if self.v1:
                anchor = self.layout.memory(snapshot.memory)["previous_residual"]
                curve = self.policy.actor.trajectory
                if self.exploration is not None:
                    if curve is None:
                        residual = residual + self.exploration.sample_offset()
                    else:
                        center = decision.coefficients if self.policy.feedback else decision.raw_coefficients
                        residual = self.exploration.sample(curve, center, anchor)
            if self.config.exploration == "action":
                residual = residual + self.config.action_noise * torch.randn_like(residual)
                if self.v1 and curve is not None:
                    residual = curve.constrain_execution(residual, anchor)
            if self.config.v8:
                residual = residual.masked_fill(self.env.sonic_only[:, None], 0.)
            action = base + self.policy.residual_scale * residual
            self.env._wm_log_action = action.detach()
            if self.response is not None:
                pending = self.response.begin(self, snapshot, action, depth)
            output = self.collector.collect(
                action, residual, before=snapshot, sensor=recorded_sensor, alignment_contact=alignment_contact,
                decision_fields=decision_fields,
            )
            after, _, terminated, timeout, components = self.adapter.capture
            if self.config.dual_response and collected_step == 0 and (self.iteration == 0 or self.config.sonic_audit_due(self.iteration+1)):
                from triview.training.calibration import feature_error
                feature_metrics = feature_error(self, snapshot)
            if self.response is not None and pending is not None:
                self.response.finish(self, pending, after)
            if not self.v1:
                self._observe_real_transition(snapshot, after, components, terminated, timeout, residual, geometry)
            self.adapter.audit_transition(snapshot, after, components, terminated, timeout)
            # Use exactly the same post-reset observation as the continuity check.
            following = self.collector.last_following
            previous = self.layout.memory(following.memory)["previous_action"]
            next_state = unflatten_state(following.state)
            frame = self.provider.proprio(next_state, previous, physics=following.physics)
            executed = self.layout.memory(after.memory)['previous_action']
            reset = ~(self.collector.last_continuation & snapshot.valid & after.valid & following.valid)
            if self.v1:
                if self.exploration is not None:
                    self.exploration.reset(reset | self.env.sonic_only if self.config.v8 else reset)
                self.residual_velocity = torch.where(reset[:, None], 0., (executed - base - anchor) / self.env.step_dt)
                self.v1_metrics.observe(self, snapshot, decision, anchor, reset)
            if self.config.v10:
                self.camera_step = torch.where(reset, 0, self.camera_step + 1)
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
        if self.v1:
            self.collection_stats = self.v1_metrics.drain()
            self.collection_stats.update(feature_metrics)
            if self.response is not None:
                self.collection_stats.update(self.response.drain())
        if self.replay.size and len(self.adapter.reference_cache.entries) > 1:
            cache = self.adapter.reference_cache
            generations = self.replay.data['reference_id'][: self.replay.size, :, 0].unique().tolist()
            before = len(cache.entries)
            cache.prune(generations)
            if self.device_memory and len(cache.entries) < before:
                self.device_memory.sample("prune", boundary=True)
                if self.actor_graph and self.actor_graph.second is None:
                    self.actor_graph.release_second(retry=True)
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
        measure = cfg.dual_response and (iteration == 0 or cfg.sonic_audit_due(iteration + 1))
        if cfg.external_contact:
            from scripts.diagnostics.contact_v14 import due
            measure = measure or due(iteration)
        from triview.training.timing import StepTimer
        timer = StepTimer(self.device) if cfg.dual_response else None
        for wm_index in range(cfg.wm_updates):
            batch = self.replay.sample_dynamics_batch(cfg.wm_batch, cfg.wm_window, self.device)
            if measure and wm_index == cfg.wm_updates - 1:
                from triview.training.v1_loss import dynamics_loss
                audit_metrics = dynamics_loss(self.model, self.task, batch, batch.mask(), audit=True)[1]
            if timer:
                timer.mark("wm_sample")
            filter_update_id = self.wm_update_id
            opt = self.optimizers["world_model"]
            opt.zero_grad(set_to_none=True)
            if self.dynamics_graph is None:
                wm_losses = compact_multistep_loss(self.model, self.task, batch, self.kernels)
            else:
                # V1 uses valid-step means and needs rank weighting after replay.
                wm_losses = self.dynamics_graph.backward(batch, reuse_metrics=cfg.bounded_critic)
            if timer:
                timer.mark("wm_graph")
            for key, value in wm_losses.items():
                if key.startswith(
                    ("impulse/", "contact/force15/", "contact/stumble", "contact/phase/", "contact/velocity/")
                ):
                    contact_counts[key] = contact_counts.get(key, 0) + value.detach()
            wm_loss = wm_losses["loss"]
            empty, finite = all_rank_flags(wm_losses["valid_transitions"] == 0, torch.isfinite(wm_loss.detach()))
            if empty:
                continue
            if not finite:
                raise FloatingPointError("Nonfinite WM objective on at least one rank")
            if cfg.v9:
                if self.dynamics_graph is None:
                    wm_loss.backward()
                counts = torch.stack((wm_losses["valid_transitions"],) +
                                     (wm_losses["dynamics/valid"],) * (len(self.wm_branches) - 1))
                weight_branch_gradients(self.wm_branches, counts)
                if timer:
                    timer.mark("wm_weight")
                if self.response is not None and self.response.scales is not None:
                    from triview.training.response import merge_gradients
                    response_metrics = merge_gradients(
                        self.model, self.task, self.response.replay.sample(), self.response.scales,
                        cfg.response_coef, audit=measure, graph=self.response_graph,
                        view=self.dynamics_graph.view if self.response_graph else None,
                    )
                    wm_losses.update(response_metrics)
                    response_total = response_metrics["response/loss"] + response_metrics.get("sensor_response/loss", 0.)
                    response_total = response_total + response_metrics.get("impulse_response/loss", 0.)
                    wm_losses["log_loss"] = wm_losses["log_loss"] + cfg.response_coef * response_total
            elif self.dynamics_graph is None:
                sample_weighted_loss(wm_loss, wm_losses["batch_sequences"]).backward()
            elif self.v1 and active():
                weight = sample_weighted_loss(wm_loss.new_ones(()), wm_losses["valid_transitions"])
                for parameter in self.model.parameters():
                    parameter.grad.mul_(weight)
            if timer:
                timer.mark("wm_response")
            if cfg.bounded_critic and self.dynamics_graph is not None:
                average_flat_gradient(self.dynamics_graph.flat_grad)
            else:
                average_gradients(self.wm_parameters)
            if cfg.v9:
                norm = torch.stack([torch.nn.utils.clip_grad_norm_(branch, 1.) for branch in self.wm_branches])
                wm_losses["sensor_grad_norm"], wm_losses["dynamics_grad_norm"] = norm[:2]
                if cfg.single_frame:
                    wm_losses["contact_grad_norm"] = norm[2]
            else:
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            if not torch.isfinite(norm).all():
                raise FloatingPointError("Nonfinite WM gradient")
            opt.step()
            if timer:
                timer.mark("wm_optimizer")
            wm_updates_applied += 1
            self.wm_update_id += 1
            valid_transitions = valid_transitions + wm_losses["valid_transitions"]
        self.model.zero_grad(set_to_none=True)
        metrics = {
            **_scalar_metrics({
                "wm_loss" if key == "log_loss" else "wm_" + key: value
                for key, value in wm_losses.items()
                if key not in ("loss", "valid_transitions", "batch_sequences")
            }),
            "actor_enabled": self.schedule.actor_enabled(iteration),
            "actor_updated": False,
        }
        self.policy.set_feedback(cfg.feedback_enabled(iteration))
        if measure:
            metrics.update({"wm_" + k: float(v) for k, v in audit_metrics.items() if k.endswith("_grad_ratio")})
        if cfg.single_frame:
            metrics["actor_lr"] = self.optimizers["actor"].param_groups[0]["lr"]
            for branch in ("sensor", "dynamics", "contact"):
                metrics[f"wm_{branch}_updates"] = wm_updates_applied
        metrics['lineage'] = self.metadata['lineage']
        metrics['film_enabled'] = self.policy.feedback and not self.v1
        if self.v1:
            metrics.update(self.collection_stats)
            metrics["residual_head"] = cfg.residual_head
            if cfg.episode_replay:
                valid = batch.valid[:, 0]
                for key, value in (("history_length", batch.prefix[2][:, -1]),
                                   ("anchor_age", filter_update_id - batch.anchor_update)):
                    metrics["rssm/" + key] = float(torch.where(valid, value, 0).sum() / valid.sum().clamp_min(1))
            else:
                metrics["consistency_target"] = cfg.consistency_target
            metrics["train_correction"] = cfg.train_correction
            metrics["physical_score_graph"] = self.policy.feedback and self.actor_graph is not None
            metrics["phase"] = "physical" if self.policy.feedback else ("proposal" if metrics["actor_enabled"] else "wm")
        metrics['actor_cuda_graph'] = False
        metrics['wm_graph_capture'] = wm_capturing
        metrics['actor_graph_capture'] = False
        if cfg.external_contact:
            metrics.update(self.env.wrench_recorder.drain_self_contacts())
            keys = sorted(k for k in contact_counts if k.startswith("impulse/"))
            totals = torch.stack([contact_counts[k].float() for k in keys])
            if active():
                dist.all_reduce(totals)
            contact_counts.update(zip(keys, totals.tolist()))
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
        if cfg.bounded_critic:
            # Single-step actor has no nominal target. Free the final WM sample
            # (especially camera stacks) before materialising actor references.
            if self.device_memory:
                self.device_memory.sample("wm")
            batch = None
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
                    sensor_prefix = self.replay.imagination_prefix(actual_history, self.device)
                    history = actual_history["sensor"][..., :93].to(self.device)
                    foot_history = None
                    state = unflatten_state(window["state"][:, 0].to(self.device))
                    geometry = self._height(state, xi)
                    memory = window["memory"][:, 0].to(self.device)
                    contexts = self.adapter.reference_cache.contexts(
                        self.layout,
                        window['reference_id'][:, 0],
                        window['reference_origin'][:, 0],
                        window['context'][:, 0],
                        cfg.horizon + (cfg.forecast_steps - 1 if self.v1 else 0),
                        self.adapter.foot_ref_ids,
                    )
                metrics['imagination_sample_time'] = time.monotonic() - sample_tick
                actor_tick = time.monotonic()
                metrics['actor_first_compiled_update'] = cfg.compile and not self._actor_kernel_warm
                metrics["actor_cuda_graph"] = self.actor_graph is not None
                graph = self.actor_graph
                if graph and cfg.bounded_critic and cfg.pi_batch == 1024 and cfg.horizon == 32 and not measure:
                    graph.prepare_second(self.device, full_history=self.policy.full_history)
                captures_before = graph.capture_count if graph else 0
                real_values = None
                if timer:
                    timer.mark("actor_sample")
                if cfg.dual_response:
                    from triview.training.calibration import sample_calibration
                    samples = {} if cfg.action_value else None
                    if cfg.action_value and self.critic.norm.count.item() == 0:
                        from triview.training.critic import migrate_statistics
                        with torch.no_grad():
                            initial = self.task.critic_features(state,geometry,contexts[0],memory,xi,provider)
                            migrate_statistics(self.critic,self.target_critic,initial,initialize=True)
                    newton, calibration = sample_calibration(self, samples=samples)
                    # v1.13 keeps the independent sensor labels and audit only.
                    if cfg.calibrated:
                        real_values = newton
                    metrics.update({key: value.item() if torch.is_tensor(value) else value
                                    for key, value in calibration.items()})
                    metrics["calibration_time"] = time.monotonic() - actor_tick
                    if cfg.action_value and newton is not None:
                        timer.mark("calibration")
                        metrics.update(self.value_training.update(self, newton, samples, iteration % 8 == 0))
                        timer.mark("action_value")
                        if self.device_memory:
                            self.device_memory.sample("action_value")
                elif cfg.real_value_coef:
                    from triview.rssm.refinement import sample_real_values

                    real_values = sample_real_values(self, cfg.pi_batch, ImaginedUpdateConfig.gamma)
                probe = cfg.single_frame and iteration < 100
                if probe:
                    from triview.training.physical_rollout import initial_belief
                    with torch.no_grad():
                        belief = initial_belief(self.model.sensor, sensor_prefix)
                        base = self.policy.base(history, provider.motion_reference(state, contexts[0], add_noise=False))
                        inputs = self.policy.actor.inputs(self.model.sensor, belief, history[:, -1], base)
                        before = self.policy.actor.predict(inputs)
                    timer.mark("actor_probe")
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
                        None if self.v1 else window["initial_contact"].to(self.device),
                        sensor_prefix,
                        window["residual_velocity"][:, 0].to(self.device) if self.v1 else None,
                    ),
                    contexts,
                    self.optimizers["actor"],
                    self.optimizers["critic"],
                    config=ImaginedUpdateConfig(
                        real_residual_coef=0. if cfg.v8 else cfg.real_residual_coef,
                        control_cost_coef=cfg.real_residual_coef if cfg.v8 else 0.,
                        imagination_guard=cfg.imagination_guard,
                        real_value_coef=REAL_WEIGHT if cfg.calibrated else cfg.real_value_coef,
                        segment_steps=SEGMENT if cfg.v11 else 0,
                        action_clip=self.action_clip,
                        adaptive_value=cfg.adaptive_value,
                        value_state_rms=cfg.value_state_rms,
                        preimpact_coef=cfg.preimpact_coef,
                        critic_huber_delta=cfg.critic_huber_delta,
                    ),
                    kernels=self.kernels,
                    actor_graph=self.actor_graph,
                    real_values=real_values,
                    target_critic=self.target_critic, real_rng=self.value_rng, timings=timer, audit_segments=measure,
                    nominal_batch=batch if self.v1 and cfg.forecast_steps > 1 else None,
                    upper_waist_coef=cfg.upper_waist_coef,
                    flat_identity_coef=cfg.flat_identity_coef,
                )
                if probe:
                    from triview.training.segmented import global_sum
                    with torch.no_grad():
                        change = self.policy.actor.predict(inputs) - before
                        total = global_sum(change.square().sum())
                        metrics["actor/update_rms"] = float((total / (change.numel() * self.world_size)).sqrt())
                    timer.mark("actor_probe")
                if "imagination_trace" in values:
                    metrics["imagination_trace"] = values.pop("imagination_trace").tolist()
                metrics.update(
                    {key: float(value) if torch.is_tensor(value) else value for key, value in values.items()}
                )
                if graph is not None:
                    metrics['actor_graph_capture'] = graph.capture_count > captures_before
                    metrics['actor_second_graph'] = graph.second is not None
                    if graph.admission_free_gib is not None:
                        metrics['actor_second_graph_headroom_at_check_gib'] = graph.admission_free_gib
                metrics['actor_critic_time'] = time.monotonic() - actor_tick
                self._actor_kernel_warm = True
            else:
                metrics.setdefault("actor_skip_reason", "Another rank has no continuous imagined start")
        if timer:
            metrics.update(timer.seconds())
            metrics["memory/peak_allocated_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30 if timer.device.type == "cuda" else 0.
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
            | ({"motion_plan": self.env.motion_bank.plan} if self.config.bounded_critic else {})
            | ({"action_clip": self.action_clip.state_dict(), "value_rng": self.value_rng.get_state()}
               if self.config.dual_response else {})
            | ({"action_value": self.value_training.state_dict()} if self.config.action_value else {})
            | ({"response": self.response.state_dict()} if self.response is not None else {})
            | ({"wm_update_id": self.wm_update_id} if self.config.episode_replay else {})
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

    def resume(self, path, *, fork_objective=False, fork_shank_support=False,
               fork_unified_contact=False, fork_train_correction=False):
        counters = {}
        expected = self.metadata
        if self.v1:
            if fork_objective or fork_shank_support or fork_unified_contact:
                raise ValueError("Legacy forks are incompatible with V1")
            source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["metadata"]
            expected = v1_resume_metadata(self.metadata, source, fork_train_correction)
            if self.response is not None:
                expected["response"] = dict(self.response.contract, scales=source["response"]["scales"],
                                            repeat_rms=source["response"]["repeat_rms"])
        elif fork_train_correction:
            raise ValueError("Training correction forks require V1")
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
        counters.pop("motion_plan", None)  # A training resume starts fresh simulator episodes.
        environment = counters.pop("environment")
        self.adapter.reference_cache.load_state_dict(
            counters.pop("reference_cache"), replay=self.replay if self.config.bounded_critic else None, horizon=self.config.horizon
        )
        logging_state = counters.pop('logging', None)
        if logging_state is not None:
            self.env.telemetry.load_state_dict(logging_state)
        self.env.load_training_state_dict(environment)
        if self.config.episode_replay:
            self.wm_update_id = counters.pop("wm_update_id")
        if self.response is not None:
            self.response.restore(counters.pop("response"), expected["response"])
        if self.config.dual_response:
            self.action_clip.load_state_dict(counters.pop("action_clip"))
            self.value_rng.set_state(counters.pop("value_rng").cpu())
        if self.config.action_value:
            self.value_training.load_state_dict(counters.pop("action_value"))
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

    def learn(self, max_iterations, *, audit_every=0, archive=(), prefetch=False, paired_worker=None):
        if max_iterations <= self.iteration:
            raise ValueError("max_iterations must exceed the checkpoint iteration")
        from triview.sim.logging.metrics import TrainingConsole, write_training_scalars

        console = TrainingConsole(max_iterations, self.config.wm_only_iters)
        writer = SummaryWriter(str(self.run_dir))
        self.adapter.install()
        try:
            if not self.config.v9 and not self.schedule.warmup_complete:
                self.collect(self.config.warmup_steps)
                self.schedule.warmup_complete = True
            with (self.run_dir / "iterations.jsonl").open("a", buffering=1) as stream:
                previous_start = None
                evaluated = False
                while self.iteration < max_iterations:
                    it = self.iteration
                    tick = time.monotonic()
                    if paired_worker:
                        paired_worker.collect(writer)
                    reloaded = False
                    interval = self.config.motion_reload_interval
                    if prefetch and interval:
                        switch = ((it + interval - 1) // interval or 1) * interval
                        if switch < max_iterations and switch - it <= 128:
                            bank = self.env.motion_bank
                            bank.prefetch(bank.generation + 1, torch.initial_seed() + 71849 + switch)
                    if interval and it > 0 and it % interval == 0:
                        if self.device_memory and self.actor_graph:
                            self.actor_graph.release_second(retry=True)
                        if self.device_memory and not self.env.motion_bank.lib.all_motions_loaded:
                            self.adapter.reference_cache.retire(self.replay, self.config.horizon)
                            self.device_memory.sample("before_reload", boundary=True)
                        reloaded = self.env.reload_motions()
                        if reloaded:
                            self.schedule.motion_reloads += 1
                    if evaluated and not reloaded:
                        self.env.reset(torch.arange(self.env.num_envs, device=self.device))
                    if reloaded or evaluated:
                        self.collector.mark_external_reset()
                        self._reset_history()
                        evaluated = False
                    if self.device_memory:
                        free = self.device_memory.sample("before_collect", boundary=reloaded, guard=True)
                        if self.actor_graph and self.actor_graph.second and free < self.device_memory.headroom:
                            self.actor_graph.release_second()
                            self.device_memory.sample("after_graph_release")
                    collection_tick = time.monotonic()
                    motion_reload_time = (
                        collection_tick - tick if interval and it > 0 and it % interval == 0 else 0.0
                    )
                    lr = self.schedule.learning_rate(it)
                    for name, opt in self.optimizers.items():
                        for group in opt.param_groups:
                            group["lr"] = lr * self.config.actor_lr_scale if name == "actor" else lr
                    steps = self.schedule.collect_steps(self.config.warmup_steps if self.config.v9 else None)
                    real_reward = self.collect(steps)
                    collection_time = time.monotonic() - tick
                    if self.device_memory:
                        self.device_memory.sample("collection")
                    learning_tick = time.monotonic()
                    metrics = self.update(it)
                    learning_time = time.monotonic() - learning_tick
                    if self.device_memory:
                        free = self.device_memory.sample("learning")
                        if self.actor_graph and self.actor_graph.second and free < 512 * 2**20:
                            self.actor_graph.release_second()
                            self.device_memory.sample("after_graph_release")
                    self.env.telemetry.elapsed += collection_time + learning_time
                    self.iteration += 1
                    milestone = self.iteration in archive
                    if milestone or self.iteration % self.config.checkpoint_every == 0 or self.iteration == max_iterations:
                        save_tick = time.monotonic()
                        checkpoint = str(self.save())
                        if milestone:
                            folder = self.run_dir / "milestones"
                            folder.mkdir(exist_ok=True)
                            (folder / Path(checkpoint).name).hardlink_to(checkpoint)
                        metrics["time/checkpoint"] = time.monotonic() - save_tick
                    else:
                        checkpoint = None
                    if self.config.external_contact:
                        from scripts.diagnostics import contact_v14
                        if contact_v14.due(it):
                            contact_tick = time.monotonic()
                            metrics.update(contact_v14.audit(self))
                            metrics["time/contact_audit"] = time.monotonic() - contact_tick
                    periodic = audit_every and (it == 0 or self.iteration % audit_every == 0)
                    if self.replay.size >= 32 and (self.config.sonic_audit_due(self.iteration) or periodic):
                        from scripts.diagnostics.audit_v1 import training_audit
                        if self.device_memory and self.actor_graph:
                            self.actor_graph.release_second(retry=True)
                        try:
                            evaluated = self.config.v9 and (
                                self.config.sonic_audit_due(self.iteration) or
                                (interval > 0 and self.iteration % interval == 0)
                            )
                            audit_tick = time.monotonic()
                            deferred = bool(evaluated and paired_worker and checkpoint and
                                            paired_worker.submit(Path(checkpoint), it))
                            metrics.update(training_audit(self, paired=evaluated and not deferred))
                            metrics["audit/paired_async"] = deferred
                            metrics["time/audit"] = time.monotonic() - audit_tick
                            metrics["audit/ok"] = 1
                        except (ValueError, FloatingPointError, AssertionError) as exc:
                            metrics.update({"audit/ok": 0, "audit_error": str(exc)})
                            print(f"[V1-audit] rank={self.rank} iteration={it} failed: {exc}", flush=True)
                        if self.device_memory:
                            self.device_memory.sample("audit", boundary=True)
                    if self.device_memory:
                        metrics.update(self.device_memory.drain())
                        metrics["memory/reference_cache_gib"] = self.adapter.reference_cache.device_bytes() / 2**30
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
            if prefetch:
                self.env.motion_bank.close()
            if paired_worker:
                paired_worker.collect(writer, wait=True)
            writer.close()
