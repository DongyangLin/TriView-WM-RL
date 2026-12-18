"""Tensor-only contact geometry and articulated dynamics for the TriView-RSSM."""

from typing import NamedTuple
from .unified_contact import Manifold, coupled_solver

import torch
from torch import nn
from torch.nn import functional as F

from triview.training.kinematics import BodyState, ContactFrames
from triview.training.state import PhysicalState, select_lanes
from triview.training.rotations import so3_exp


CONTACT_DIM = 40 + 2 * 2 * 4  # nearest witnesses + current/swept lateral envelope


class ContactSet(NamedTuple):
    gap: torch.Tensor  # B, links, candidates
    normal: torch.Tensor  # B, links, candidates, xyz (world)
    point: torch.Tensor
    velocity: torch.Tensor
    valid: torch.Tensor


class MeshFrame(NamedTuple):
    frames: ContactFrames
    bodies: BodyState
    contacts: ContactSet
    valid: torch.Tensor


class AppliedContact(NamedTuple):
    force: torch.Tensor  # B, feet, substeps, xyz
    moment: torch.Tensor  # about each foot origin, in world axes
    normal: torch.Tensor  # before friction
    support: torch.Tensor  # B, feet, substeps
    touch: torch.Tensor  # support or side


def local_vectors(rotation, vectors):
    return (rotation.transpose(-1, -2) @ vectors.unsqueeze(-1)).squeeze(-1)


def side_envelope(contacts, foot_rotation, dt=0.02):
    """Four directional proximities per foot, now and after a local sweep.

    Use the full set, including edge witnesses on tread triangles. A support
    normal pointing straight up has zero lateral importance. Max-pooling
    prevents overlapping collision capsules from inflating the evidence.
    The endpoint is a linear extrapolation, never the next measured pose.
    """
    n = contacts.normal
    vn = (contacts.velocity * n).sum(-1)
    distance = torch.stack((contacts.gap, contacts.gap + dt * vn), -1)
    near = torch.sigmoid((0.008 - distance) / 0.005)
    weight = (1.0 - n[..., 2].square()).clamp_min(0.0) * contacts.valid
    local = n @ foot_rotation[..., :, :2]
    direction = torch.cat((local, -local), -1).relu()
    return ((weight.unsqueeze(-1) * near).unsqueeze(-1) * direction.unsqueeze(-2)).amax(-3).flatten(-3)


def contact_features(frame):
    """Permutation-invariant proximity, normal, lever arm, and relative velocity.

    Separate nearest candidates for tread and side surfaces. Full manifold is
    retained for load distribution. Empty classes have a finite far sentinel.
    """
    f, c = frame.frames, frame.contacts
    gap = c.gap.unflatten(-1, (-1, 2))
    valid = c.valid.unflatten(-1, (-1, 2))
    nearest = torch.where(valid, gap.detach(), 0.1).argmin(-2, keepdim=True)

    def gather(v):
        v = v.unflatten(-2, (-1, 2))
        return v.gather(-3, nearest[..., None].expand(*nearest.shape, 3)).squeeze(-3)

    d = gap.gather(-2, nearest).squeeze(-2)
    n = gather(c.normal)
    r = gather(c.point) - f.position.unsqueeze(-2)
    v = gather(c.velocity)
    rotation = f.rotation.unsqueeze(-3)
    features = torch.cat(
        [
            d[..., None] / 0.04,
            local_vectors(rotation, n),
            local_vectors(rotation, r) / 0.1,
            local_vectors(rotation, v),
        ],
        -1,
    )
    nearest = torch.where(valid.any(-2)[..., None], features, 0.0).flatten(-3)
    return torch.cat((nearest, side_envelope(c, f.rotation)), -1)


def project_loads(frame, parameters, mu, dt=0.02):
    """Resolve learned support/side loads over a dynamic set, not per-probe springs.

    parameters: [B, feet, substeps, 2, 7]. A foot's available load does not
    scale with the number of collision primitives. Gates use a first-order
    sweep over the control interval. Positions and normals are frozen over it.
    """
    f, c = frame.frames, frame.contacts
    steps = parameters.shape[-3]
    times = torch.arange(1, steps + 1, device=mu.device, dtype=mu.dtype) * (dt / steps)
    lever = c.point - f.position.unsqueeze(-2)
    xy = local_vectors(f.rotation.unsqueeze(-3), lever)[..., :2].unflatten(-2, (-1, 2))
    vn = (c.velocity * c.normal).sum(-1)
    gap = (c.gap[..., None, :] + times[:, None] * vn[..., None, :]).unflatten(-1, (-1, 2))
    valid = c.valid.unflatten(-1, (-1, 2)).unsqueeze(-3)
    distance = torch.where(valid, gap, 1.0)
    # The fore/aft and lateral pressure slopes shift the CoP within the
    # convex hull of the observed points. Avoid promoting distant witnesses.
    bias = (xy.unsqueeze(-4) * parameters[..., None, :, 5:7].tanh()).sum(-1)
    spatial = torch.softmax(-distance / 0.008 + 20.0 * bias, dim=-2) * valid
    gate = torch.sigmoid((0.004 - distance) / 0.005) * valid
    weights = spatial * gate
    activation = parameters[..., 0].sigmoid()
    prob = activation * weights.sum(-2)
    magnitude = (350.0 * activation * F.softplus(parameters[..., 1])).unsqueeze(-2) * weights
    n = c.normal.unflatten(-2, (-1, 2)).unsqueeze(-4)
    tangent = (f.rotation[..., None, None, :, :] @ parameters[..., 2:5, None]).squeeze(-1).unsqueeze(-3)
    tangent = tangent - n * (n * tangent).sum(-1, keepdim=True)
    # Smooth projection to ||Ft|| <= mu Fn, including at zero tangent.
    friction = mu.clamp_min(0.0)[:, None, None, None, None, None]
    normal = magnitude[..., None] * n
    force = normal + friction * magnitude[..., None] * tangent * torch.rsqrt(
        1.0 + tangent.square().sum(-1, keepdim=True)
    )
    moment = torch.cross(lever.unflatten(-2, (-1, 2)).unsqueeze(-4), force, dim=-1)
    return AppliedContact(
        force.sum((-3, -2)),
        moment.sum((-3, -2)),
        normal.sum((-3, -2)),
        prob[..., 0],
        1.0 - (1.0 - prob[..., 0]) * (1.0 - prob[..., 1]),
    )


def _skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))


def contact_jacobian(state, frames, joint_mask):
    """Sole twist from world base velocity and canonical joint velocities."""
    lever = frames.position - state.position[:, None]
    dr = frames.position[:, :, None] - frames.hinge_origin[:, None]
    axis = frames.hinge_axis[:, None] * joint_mask[..., None]
    eye = torch.eye(3, device=lever.device, dtype=lever.dtype).expand(*lever.shape[:-1], 3, 3)
    linear = torch.cat((eye, -_skew(lever), torch.cross(axis, dr, dim=-1).mT), -1)
    angular = torch.cat((torch.zeros_like(eye), eye, axis.mT), -1)
    return torch.cat((linear, angular), -2)


def generalized_contact(state, frames, load, joint_mask):
    """J^T W per substep, in [root translation/world spin/joint] order."""
    jac = contact_jacobian(state, frames, joint_mask)
    return (torch.cat((load.force, load.moment), -1) @ jac).sum(1)


def solve_inertia(matrix, rhs=None):
    """SPD articulated inertia + nonnegative damping/contact penalty.

    CUDA inv_ex/solve_ex can select a host-synchronizing LU backend. Factor
    once and use graph-safe batched triangular solves. Never silently use a
    partial factorization for a failed lane.
    """
    if not matrix.is_cuda:
        return torch.linalg.inv_ex(matrix)[0] if rhs is None else torch.linalg.solve_ex(matrix, rhs)[0]
    lower, info = torch.linalg.cholesky_ex(matrix)
    if rhs is None:
        eye = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
        inverse = torch.linalg.solve_triangular(lower, eye.expand_as(matrix), upper=False)
        result = inverse.mT @ inverse
    else:
        y = torch.linalg.solve_triangular(lower, rhs, upper=False)
        result = torch.linalg.solve_triangular(lower.mT, y, upper=True)
    return result.masked_fill((info != 0)[..., None, None], float('nan'))


@torch.no_grad()
def contact_adjoint(mass, jac, frame, friction, body_mass, support=None):
    """Velocity sensitivity for already touching, locally sticking points.

    For a velocity perturbation u, minimize ||v-u||_M^2 + sum_i w_i ||J_i v||^2.
    Use one robot mass of soft constraint per supporting foot, independent of
    probe count. Sliding releases tangential constraints. Assemble via the
    6x6 sole metric, avoiding a dense 3K x 35 contact Jacobian.
    """
    c = frame.contacts
    touching = c.valid & (c.gap <= 0.0)
    weights = touching / touching.sum(-1, keepdim=True).clamp_min(1)
    lever = c.point - frame.frames.position.unsqueeze(-2)
    eye = torch.eye(3, device=mass.device, dtype=mass.dtype).expand(*lever.shape[:-1], 3, 3)
    point = torch.cat((eye, -_skew(lever)), -1)
    nn = c.normal.unsqueeze(-1) * c.normal.unsqueeze(-2)
    slip = c.velocity - (c.velocity * c.normal).sum(-1, keepdim=True) * c.normal
    tangent = friction[:, None, None].clamp(0.0, 1.0) / (1.0 + slip.square().sum(-1) / 0.15**2)
    metric = nn + tangent[..., None, None] * (eye - nn)
    spatial = (point.mT @ metric @ point * weights[..., None, None]).sum(-3)
    penalty = body_mass * (jac.mT @ spatial @ jac).sum(1)
    if support is not None:
        # Freeze the active set. Only constrain normal velocity at a shank
        # witness, leaving tangential sensitivity intact on sliding contacts.
        normal = (support.normal.unsqueeze(-2) @ support.jacobian).squeeze(-2)
        normal = normal * (support.active & (support.gap <= 0.0)).unsqueeze(-1)
        if isinstance(support, Manifold):
            normal = normal[:, 2:]  # sole metric already included above
        penalty = penalty + body_mass * (normal.mT @ normal)
    # Solve for the correction, exactly zero in free flight.
    return solve_inertia(mass + penalty, -penalty)


class ArticulatedStep(nn.Module):
    """Frozen-configuration, implicit-damping G1 dynamics over 4 x 5 ms.

    Local inertial coefficients are recomputed once per control step. The
    adjoint treats M, Coriolis and gravity as constants to avoid retaining
    full-body Jacobians through time. PD, lever arms, resolved forces, state
    integration and the learned generalized residual remain differentiable.
    """

    def __init__(self, kinematics, masses, inertia, *, kp, kd, armature, effort, dt=0.02):
        super().__init__()
        self.dt = dt
        self.steps = 4
        # Rows follow the simulator, columns the SONIC articulation order.
        selected = kinematics.selected
        parent_mask = masses.new_zeros(len(selected), 29)
        for row, link in enumerate(selected):
            while link > 0:
                j = kinematics.indices[link]
                if j >= 0:
                    parent_mask[row, j] = 1.0
                link = kinematics.parents[link]
        children = [selected.index(link) for link in kinematics.moving_links]
        self.register_buffer('joint_child', torch.tensor(children, device=masses.device))
        self.register_buffer('ancestor', parent_mask)
        self.register_buffer('foot_mask', kinematics.contact_joint_mask.clone())
        if len(selected) != masses.numel() or inertia.numel() != len(selected) * 9:
            raise ValueError("Expected per-body masses and local COM inertia matrices")
        inertia = inertia.reshape(len(selected), 3, 3)
        for name, tensor in (
            ('mass', masses.reshape(-1)),
            ('inertia', inertia),
            ('kp', kp),
            ('kd', kd),
            ('armature', armature),
            ('effort', effort),
        ):
            if tensor.shape != (29,) and name not in ('mass', 'inertia'):
                raise ValueError(f"Bad motor parameters: {name}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite {name}")
            self.register_buffer(name, tensor.detach().clone().float())
        if (self.mass < 0.0).any() or (self.armature < 0.0).any() or (self.effort <= 0.0).any():
            raise ValueError("Invalid robot mass, armature or torque bounds")
        self.register_buffer('gravity', masses.new_tensor([0.0, 0.0, -9.81]))
        self.register_buffer('identity', torch.eye(3, device=masses.device, dtype=masses.dtype))

    @torch.no_grad()
    def coefficients(self, state, bodies, frames, com):
        """Return M and gravity minus inertial bias in the world-root convention."""
        R = bodies.rotation
        com_offset = (R @ com[..., None]).squeeze(-1)
        p = (bodies.position - state.position[:, None]) + com_offset
        w, v = bodies.angular_velocity, bodies.linear_velocity
        axis = frames.hinge_axis
        origin = frames.hinge_origin - state.position[:, None]
        axis_velocity = torch.cross(w.index_select(1, self.joint_child), axis, dim=-1)
        joint_velocity = (v - torch.cross(w, com_offset, dim=-1)).index_select(1, self.joint_child)
        hinge = self.ancestor[..., None] * axis[:, None]
        joint_linear = torch.cross(hinge, p[:, :, None] - origin[:, None], dim=-1)
        eye = self.identity.expand(*p.shape[:-1], 3, 3)
        jv = torch.cat((eye, -_skew(p), joint_linear.transpose(-1, -2)), -1)
        jw = torch.cat((torch.zeros_like(eye), eye, hinge.transpose(-1, -2)), -1)
        inertia = R @ self.inertia @ R.transpose(-1, -2)
        weighted = torch.cat((self.mass[:, None, None] * jv, inertia @ jw), -2).flatten(1, 2)
        jac = torch.cat((jv, jw), -2).flatten(1, 2)
        M = jac.transpose(1, 2) @ weighted + torch.diag(F.pad(self.armature, (6, 0)))

        # Jdot v: derivative of each rotating joint axis plus moving origins.
        def accumulate(x):
            return self.ancestor @ (state.joint_velocity[..., None] * x)

        angular = accumulate(axis_velocity)
        linear = (
            torch.cross(w, v, dim=-1)
            - torch.cross(state.angular_velocity, state.linear_velocity, dim=-1)[:, None]
            + torch.cross(angular, p, dim=-1)
            - accumulate(
                torch.cross(axis_velocity, origin, dim=-1) + torch.cross(axis, joint_velocity, dim=-1)
            )
        )
        force = self.mass[:, None] * (self.gravity - linear)
        torque = -(inertia @ angular[..., None]).squeeze(-1) - torch.cross(
            w, (inertia @ w[..., None]).squeeze(-1), dim=-1
        )
        rhs = torch.cat((force, torque), -1).flatten(1)
        return M, (jac.transpose(1, 2) @ rhs[..., None]).squeeze(-1)

    def forward(
        self, state, frame, com, target, load, residual, *, adjoint_friction=None, reaction=None, support=None
    ):
        mass, bias = self.coefficients(state, frame.bodies, frame.frames, com)
        step = self.dt / self.steps
        # One factorization shared across substeps.
        implicit = mass + torch.diag(F.pad(step * self.kd, (6, 0)))
        response = solve_inertia(implicit) * step
        jac = contact_jacobian(state, frame.frames, self.foot_mask)
        contacts = (torch.cat((load.force, load.moment), -1) @ jac).sum(1)
        if reaction is not None:
            contacts = contacts + reaction
        correction = None
        if adjoint_friction is not None:
            correction = contact_adjoint(implicit, jac, frame, adjoint_friction, self.mass.sum(), support)
        if contacts.shape[1] != self.steps:
            raise ValueError("Expected one contact wrench for each of four physics steps")
        p, rotation, v, w, q, qd = state
        speed = torch.cat((v, w, qd), -1)
        unified = isinstance(support, Manifold)
        if unified:
            impulses = []
            resolve = coupled_solver(support, response, step)
            distance = support.gap
        elif support is not None:
            from .shank_support import support_solver

            resolve = support_solver(support, response, step)
            distance = support.gap
        common = bias + residual
        for t in range(self.steps):
            motor = (self.kp * (target - q) - self.kd * speed[:, 6:]).clamp(-self.effort, self.effort)
            rhs = common + contacts[:, t] + F.pad(motor, (6, 0))
            speed = speed + (response @ rhs.unsqueeze(-1)).squeeze(-1)
            if support is not None:
                args = (speed, distance, t) if unified else (speed, distance)
                if correction is None:
                    speed, distance, impulse = resolve(*args)
                else:
                    # The same proximal adjoint handles both feet and shanks.
                    # Avoid differentiating through the hard impact solve twice.
                    with torch.no_grad():
                        constrained, distance, impulse = resolve(*args)
                    speed = constrained + (speed - speed.detach())
                if unified:
                    impulses.append(impulse)
            if correction is not None:
                # Actor-only proxy. Forward states, forces and reward values
                # stay unchanged. WM fitting receives the unmodified gradient.
                speed = speed + (correction @ (speed - speed.detach()).unsqueeze(-1)).squeeze(-1)
            p = p + step * speed[:, :3]
            rotation = so3_exp(step * speed[:, 3:6]) @ rotation
            q = q + step * speed[:, 6:]
        result = PhysicalState(p, rotation, speed[:, :3], speed[:, 3:6], q, speed[:, 6:])
        return (result, torch.stack(impulses, 2)) if unified else result


@torch.no_grad()
def switch_risk(contacts, dt=0.02):
    """Heuristic only. A separated nearest surface may cross within one step.

    Include gravity for an unloaded descending foot. Group by surface type so
    an already supported sole doesn't hide a new riser impact. Never backprop
    through this decision. The actor keeps the immediate contact and action terms.
    """
    gap = torch.where(contacts.valid, contacts.gap, 1.0)
    normal_speed = (contacts.normal * contacts.velocity).sum(-1)
    end = gap + normal_speed * dt - 0.5 * 9.81 * dt**2 * contacts.normal[..., 2]
    closest = gap.unflatten(-1, (-1, 2)).amin(-2)
    approaching = (contacts.valid & (end < gap) & (end < 0.002)).unflatten(-1, (-1, 2)).any(-2)
    return ((closest > 0.001) & approaching).flatten(1).any(-1)


def guard_transition(state, switch):
    """Preserve values but withhold an ill-defined impact Jacobian from the actor."""
    return PhysicalState(*(select_lanes(switch, x.detach(), x) for x in state))


def impact_profile(gap, normal_speed, width, previous_gate=None):
    """Causal arrival impulse plus a sustained load. Inputs have solver time last."""
    gate = torch.sigmoid(-gap / width)
    previous = (
        F.pad(gate[..., :-1], (1, 0))
        if previous_gate is None
        else torch.cat((previous_gate[..., None], gate[..., :-1]), -1)
    )
    arrival = (gate - previous).relu()
    closing = (-normal_speed).clamp(0.0, 6.0)
    # Anchor pressure to the current model state. Within-step extrapolation
    # ignores deceleration on impact, so give it only a quarter of the weight.
    # Limit compression to 25 mm and closing speed to 6 m/s in the response.
    compression = (-gap / 0.01).clamp(0.0, 2.5)
    depth = 0.75 * compression[..., :1] + 0.25 * compression
    return gate * (0.65 + 2.5 * depth) + 0.6 * closing * arrival


def direct_loads(
    c,
    heading,
    parameters,
    dt,
    *,
    surface_normals=False,
    local_side=None,
    impact_timing=False,
    response=impact_profile,
):
    """Per foot and substep: net F, moment at link origin, normal resultant.

    Decode in heading axes. A single swept proximity gate suppresses airborne
    loads. No contact-point weighting, pressure slopes or friction projection.
    """
    raw = parameters.reshape(-1, 2, 4, 8 if surface_normals else 9)
    # The contact solver evaluates the current pose before integrating it.
    start = 0 if local_side is not None else 1
    times = torch.arange(start, start + 4, device=raw.device, dtype=raw.dtype) * (dt / 4.0)
    speed = (c.velocity * c.normal).sum(-1)
    gap = c.gap.unsqueeze(-2) + times[:, None] * speed.unsqueeze(-2)
    masked = torch.where(c.valid.unsqueeze(-2), gap, 1.0)
    distance = masked.amin(-1)
    gate = torch.sigmoid((0.004 - distance) / 0.005)
    world = raw[..., : 6 if surface_normals else 9].unflatten(-1, (-1, 3)) @ heading[:, None, None].mT
    force, moment = world[..., 0, :], world[..., 1, :]

    # Positive initial vertical support, signed horizontal forces and moments.
    def load(v):
        return torch.cat((150.0 * v[..., :2], 200.0 * F.softplus(v[..., 2:])), -1) * gate[..., None]

    force = load(force)
    if surface_normals:
        # One magnitude per surface class. The mesh supplies both directions.
        d, ix = masked.unflatten(-1, (-1, 2)).min(-2)
        axes = c.normal.unflatten(-2, (-1, 2))
        axes = axes.gather(-3, ix[..., None].expand(*ix.shape, 3))
        if local_side is not None or impact_timing:
            vn = speed.unflatten(-1, (-1, 2)).gather(-2, ix)
        if impact_timing:
            support = 200.0 * F.softplus(raw[..., 6]) * torch.sigmoid((0.003 - d[..., 0]) / 0.0025)
            side = 200.0 * F.softplus(raw[..., 7]) * response(d[..., 1], vn[..., 1], 0.002)
        else:
            magnitudes = 200.0 * F.softplus(raw[..., 6:]) * torch.sigmoid((0.004 - d) / 0.005)
            support, side = magnitudes.unbind(-1)
        if local_side is not None:
            features = torch.stack((d[..., 1] / 0.01, vn[..., 1], d[..., 0] / 0.01, vn[..., 0]), -1)
            scale = (3.0 * torch.tanh(local_side(features.clamp(-6.0, 6.0)).squeeze(-1) / 3.0)).exp()
            side = side * scale
        magnitudes = torch.stack((support, side), -1)
        normal = (magnitudes[..., None] * axes).sum(-2)
    else:
        normal = load(world[..., 2, :])

    def probability(magnitude):
        return magnitude / (magnitude + 15.0)

    return AppliedContact(
        force,
        15.0 * moment * gate[..., None],
        normal,
        probability(normal[..., 2].clamp_min(0.0)),
        probability(force.norm(dim=-1)),
    )
