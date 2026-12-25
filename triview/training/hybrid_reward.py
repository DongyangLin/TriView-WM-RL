# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See licenses/rsl_rl/LICENSE for the full license text.

"""Differentiable task rewards + separately learned interaction rewards.

Follows SuperMimic's FK -> analytic reward -> BPTT pattern, with this task's
actual weighting, frame conventions and per-frame orientation targets. No env reads.
"""

from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .kinematics import BodyState, DifferentiableKinematics
from .reward_contract import CONTEXT_FIELDS, MEMORY_FIELDS, RewardInputLayout
from .reward_partition import ANALYTIC_REWARD_TERMS, LEARNED_REWARD_TERMS, component_indices
from .rotations import mat_to_quat, quat_to_mat, so3_log
from .state import PhysicalState
from .device_constants import indices_like, values_like


@dataclass(frozen=True)
class AnalyticTermSpec:
    name: str
    weight: float
    params: dict = field(default_factory=dict)
    body_indices: tuple[int, ...] = ()  # reference-body order, as _get_body_indexes
    joint_indices: tuple[int, ...] = ()


class HybridRewardOutput(NamedTuple):
    total: torch.Tensor
    analytic_components: torch.Tensor  # weighted * dt
    learned_components: torch.Tensor   # ALREADY weighted * dt
    next_memory: torch.Tensor         # predicted observations + exact action history


def aligned_body_rotations(source_rotation, reference_rotations):
    """Match GEAR get_heading_q at the start of the transition (pelvis first)."""
    relative = source_rotation @ reference_rotations[..., 0, :, :].transpose(-1, -2)
    w, x, y, z = mat_to_quat(relative).unbind(-1)
    heading = quat_to_mat(torch.stack((w, torch.zeros_like(x), torch.zeros_like(y), z), -1))
    return heading.unsqueeze(-3) @ reference_rotations


class HybridReward(nn.Module):
    def __init__(self, layout: RewardInputLayout, kinematics: DifferentiableKinematics, *,
                 reference_body_names: tuple[str, ...], terms: tuple[AnalyticTermSpec, ...],
                 step_dt: float, predicted_term_names: tuple[str, ...] = LEARNED_REWARD_TERMS):
        super().__init__()
        if step_dt <= 0:
            raise ValueError("step_dt must be positive")
        self.layout, self.kinematics, self.terms, self.step_dt = layout, kinematics, terms, step_dt
        self.analytic_names = tuple(term.name for term in terms)
        allowed = {
            "track_sonic_anchor_pos_xy": {"std_xy", "maha_coef"},
            "track_sonic_anchor_rel_z": {"std_z", "maha_coef", "sole_offset_local"},
            "track_sonic_anchor_lin_vel_xy": {"std_v", "std_v_lo", "std_v_hi", "ref_speed_lo", "ref_speed_hi", "maha_coef"},
            "track_sonic_anchor_ori": {"std", "maha_coef"},
            "action_rate_l2": set(), "residual_rate_low_ref_vel_xy": {"max_ref_lin_vel_xy"},
            "joint_limit": set(), "anti_shake_ang_vel": {"threshold"}, "foot_ref_stance_gate": set(),
        }
        for term in terms:
            keys = allowed.get(term.name, {"std", "maha_coef", "dead_lo", "dead_hi", "terrain_name"})
            if set(term.params) - keys:
                raise ValueError(f"Unsupported analytic reward parameters: {term.name}")
            if term.params.get("terrain_name", "terrain") != "terrain":
                raise ValueError("Only the audited terrain-level source is supported")
            if (term.name.startswith(("track_sonic_upper_", "track_sonic_lower_")) or term.name == "anti_shake_ang_vel") and not term.body_indices:
                raise ValueError(f"Empty tracked-body selection: {term.name}")
            for key in ("std", "std_xy", "std_z", "std_v"):
                if term.params.get(key) is not None and term.params[key] <= 0:
                    raise ValueError(f"Analytic std must be positive: {term.name}/{key}")
        expected = set(layout.reward_names) & set(ANALYTIC_REWARD_TERMS)
        if set(self.analytic_names) != expected or len(set(self.analytic_names)) != len(terms):
            raise ValueError("Analytic terms do not match the active reward partition")
        self.learned_names = tuple(name for name in layout.reward_names if name in LEARNED_REWARD_TERMS)
        self.predicted_term_names = tuple(predicted_term_names)
        self.learned_indices = component_indices(self.predicted_term_names, self.learned_names)
        self.ref_to_robot = tuple(kinematics.body_names.index(name) for name in reference_body_names)
        self.anchor_index = kinematics.body_names.index("pelvis")
        self.foot_indices = tuple(kinematics.body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link"))
        self.ref_foot_indices = tuple(reference_body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link"))

    def get_extra_state(self):
        return {"layout": asdict(self.layout), "terms": tuple(asdict(term) for term in self.terms), "step_dt": self.step_dt,
                "predicted_term_names": self.predicted_term_names, "ref_to_robot": self.ref_to_robot}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Hybrid reward checkpoint configuration differs from the current task")

    @staticmethod
    def _angle(reference, actual):
        return torch.linalg.vector_norm(so3_log(reference.transpose(-1, -2) @ actual), dim=-1)

    def analytic_from_bodies(self, state: PhysicalState, bodies: BodyState, fields: dict[str, torch.Tensor],
                             action: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        """Also usable with real body snapshots for reward-oracle comparisons."""
        reference, anchor = fields["reference_bodies"], fields["reference_anchor"]
        ref_rotation = quat_to_mat(reference[..., 3:7])
        anchor_rotation = quat_to_mat(anchor[..., 3:7])
        pa, Ra = bodies.position[..., self.anchor_index, :], bodies.rotation[..., self.anchor_index, :, :]
        # Exact get_heading_q(q_robot * inverse(q_ref)), NOT yaw(R_robot)-yaw(R_ref).
        delta = mat_to_quat(Ra @ anchor_rotation.transpose(-1, -2))
        heading = torch.stack((delta[..., 0], torch.zeros_like(delta[..., 0]),
                               torch.zeros_like(delta[..., 0]), delta[..., 3]), -1)
        heading = quat_to_mat(F.normalize(heading, dim=-1))
        ref_pos_aligned = pa.unsqueeze(-2) + (heading.unsqueeze(-3) @ (reference[..., :3]-anchor[..., None, :3]).unsqueeze(-1)).squeeze(-1)
        # Real transitions supply the command cache. In imagination the next
        # command's heading depends on the simulated, not recorded, pelvis.
        ref_orientation_target = (aligned_body_rotations(fields["source_rotation"], ref_rotation)
                                  if "source_rotation" in fields else
                                  quat_to_mat(fields["reference_body_orientation_target"]))
        ref_ids = indices_like(reference, self.ref_to_robot)
        robot_p = bodies.position[..., ref_ids, :]
        robot_R = bodies.rotation[..., ref_ids, :, :]
        robot_v = bodies.linear_velocity[..., ref_ids, :]
        robot_w = bodies.angular_velocity[..., ref_ids, :]
        level = fields["terrain_metadata"][..., 0].clamp(0., 1.)
        values = []
        for term in self.terms:
            name, params, ids = term.name, term.params, term.body_indices
            coefficient = max(float(params.get("maha_coef", 1.0)), 0.)
            if name == "track_sonic_anchor_pos_xy":
                error = (pa[..., :2]-anchor[..., :2]).square().sum(-1)
                value = torch.exp(-coefficient*error/float(params.get("std_xy", .3))**2)
            elif name == "track_sonic_anchor_rel_z":
                offset = values_like(reference, params.get("sole_offset_local", (.035, 0., -.035)))
                sole_robot = bodies.position[..., indices_like(reference, self.foot_indices), :] + (bodies.rotation[..., indices_like(reference, self.foot_indices), :, :] @ offset[..., None]).squeeze(-1)
                sole_ref = reference[..., indices_like(reference, self.ref_foot_indices), :3] + (ref_rotation[..., indices_like(reference, self.ref_foot_indices), :, :] @ offset[..., None]).squeeze(-1)
                error = (pa[..., 2]-sole_robot[..., 2].mean(-1)) - (anchor[..., 2]-sole_ref[..., 2].mean(-1))
                value = torch.exp(-coefficient*(error/float(params.get("std_z", .5))).square())
            elif name == "track_sonic_anchor_lin_vel_xy":
                velocity = anchor[..., 7:9]
                sigma = params.get("std_v")
                if sigma is None:
                    u = ((velocity.norm(dim=-1)-params.get("ref_speed_lo", .25)) /
                         (params.get("ref_speed_hi", .45)-params.get("ref_speed_lo", .25))).clamp(0., 1.)
                    sigma = params.get("std_v_lo", .2)+(params.get("std_v_hi", .5)-params.get("std_v_lo", .2))*u
                error = (bodies.linear_velocity[..., self.anchor_index, :2]-velocity).square().sum(-1)
                value = torch.exp(-coefficient*error/(sigma**2))
                if "progress_history" in fields:
                    from .landing import progress_deficit
                    history = fields["progress_history"]
                    older = history[..., 202:404].unflatten(-1, (101, 2))[..., -10, :]
                    value = value - progress_deficit(anchor[..., :2], pa[..., :2], older,
                        bodies.linear_velocity[..., self.anchor_index, :2] - velocity, history[..., 404] >= 10)
            elif name == "track_sonic_anchor_ori":
                error = self._angle(anchor_rotation, Ra)
                value = torch.exp(-coefficient*(error/float(params.get("std", .4))).square())
            elif name.startswith("track_sonic_"):
                if not ids:
                    raise ValueError(f"Empty tracked-body selection: {name}")
                ids = indices_like(reference, ids)
                if name.endswith("_pos"):
                    error = (ref_pos_aligned[..., ids, :]-robot_p[..., ids, :]).norm(dim=-1).mean(-1)
                elif name.endswith("_ori"):
                    error = self._angle(ref_orientation_target[..., ids, :, :], robot_R[..., ids, :, :]).mean(-1)
                elif name.endswith("_lin_vel"):
                    error = (reference[..., ids, 7:10]-robot_v[..., ids, :]).square().sum(-1).mean(-1)
                else:
                    error = (reference[..., ids, 10:13]-robot_w[..., ids, :]).square().sum(-1).mean(-1)
                if "dead_lo" in params:
                    dead = params["dead_lo"]+(params["dead_hi"]-params["dead_lo"])*level
                    error = F.relu(error-dead)
                if name.endswith(("_lin_vel", "_ang_vel")):
                    value = torch.exp(-coefficient*error/float(params["std"])**2)
                else:
                    value = torch.exp(-coefficient*(error/float(params["std"])).square())
            elif name == "action_rate_l2":
                value = (action-fields["previous_action"]).square().sum(-1)
            elif name == "residual_rate_low_ref_vel_xy":
                gate = anchor[..., 7:9].norm(dim=-1) < params.get("max_ref_lin_vel_xy", .18)
                value = (control-fields["previous_residual"]).square().sum(-1)*gate
            elif name == "joint_limit":
                ids_j = indices_like(reference, term.joint_indices)
                q, limits = state.joint_position[..., ids_j], fields["joint_limits"][..., ids_j, :]
                value = (F.relu(limits[..., 0]-q)+F.relu(q-limits[..., 1])).sum(-1)
            elif name == "anti_shake_ang_vel":
                value = F.relu(robot_w[..., indices_like(reference, ids), :].norm(dim=-1)-params.get("threshold", 1.5)).square().mean(-1)
            elif name == "foot_ref_stance_gate":
                value = (fields["reference_contact"][..., 0] > .5).any(-1).to(action)
            else:
                raise ValueError(f"No analytic implementation for {name}")
            values.append(value*(term.weight*self.step_dt))
        return torch.stack(values, -1) if values else action.new_empty(*action.shape[:-1], 0)

    def forward(self, prediction, context: torch.Tensor, memory: torch.Tensor,
                action: torch.Tensor, control: torch.Tensor) -> HybridRewardOutput:
        fields = self.layout.unpack(context, CONTEXT_FIELDS) | self.layout.unpack(memory, MEMORY_FIELDS)
        bodies = self.kinematics(prediction.state, fields["body_com"])
        analytic = self.analytic_from_bodies(prediction.state, bodies, fields, action, control)
        if (prediction.learned_reward_components.shape[-1] != len(self.predicted_term_names)
                or prediction.reward_term_names != self.predicted_term_names):
            raise ValueError("Learned reward head ordering/width differs from hybrid specification")
        learned = prediction.learned_reward_components[..., self.learned_indices]
        # Known control history is exact; do not let an imagined policy exploit
        # a learned previous-action estimate to evade analytic rate penalties.
        following = self.layout.unpack(prediction.memory, MEMORY_FIELDS)
        following["previous_action"], following["previous_residual"] = action, control
        next_memory = torch.cat([following[name].reshape(*memory.shape[:-1], -1) for name in MEMORY_FIELDS], -1)
        return HybridRewardOutput(analytic.sum(-1)+learned.sum(-1), analytic, learned, next_memory)
