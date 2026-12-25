"""Split Newton contacts by shape before any body, substep or reward reduction."""

import torch
import warp as wp

from triview.training.rotations import quat_to_mat


@wp.kernel(enable_backward=False)
def _accumulate(
    count: wp.array(dtype=int),
    a: wp.array(dtype=int),
    b: wp.array(dtype=int),
    normal: wp.array(dtype=wp.vec3),
    load: wp.array(dtype=wp.spatial_vector),
    pos: wp.array(dtype=wp.vec3),
    world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    body: wp.array(dtype=int),
    origin: wp.array2d(dtype=wp.vec3),
    slot: wp.array(dtype=int),
    step: int,
    wrench: wp.array4d(dtype=float),
    impulse: wp.array2d(dtype=float),
    support: wp.array3d(dtype=float),
    bits: wp.array3d(dtype=wp.uint64),
    internal: wp.array3d(dtype=float),
    stats: wp.array(dtype=float),
    errors: wp.array(dtype=int),
):
    i = wp.tid()
    if i >= count[0] or a[i] < 0 or b[i] < 0:
        return
    if a[i] >= slot.shape[0] or b[i] >= slot.shape[0]:
        wp.atomic_add(errors, 0, 1)
        return
    # -2 denotes a registered external shape, -1 an unmapped shape.
    x = slot[a[i]]
    y = slot[b[i]]
    w = world[i]
    width = wrench.shape[1]
    if x == -2 and y == -2:
        return
    if x == -1 or y == -1 or w < 0 or w >= wrench.shape[0]:
        wp.atomic_add(errors, 0, 1)
        return
    if (x >= 0 and x // width != w) or (y >= 0 and y // width != w):
        wp.atomic_add(errors, 0, 1)
        return
    n = normal[i]
    length = wp.length(n)
    f = wp.spatial_top(load[i])
    if length < 1.0e-6 or not wp.isfinite(length) or not wp.isfinite(wp.length(f)):
        wp.atomic_add(errors, 0, 1)
        return
    n = n / length
    fn = wp.dot(f, n) * n
    if x >= 0 and y >= 0:
        # Audit against the unfiltered Newton sensor, never against WM targets.
        wp.atomic_add(stats, 0, 1.0)
        wp.atomic_add(stats, 1, wp.length(f))
        for k in range(3):
            wp.atomic_add(internal, w, x % width, k, f[k])
            wp.atomic_add(internal, w, y % width, k, -f[k])
            wp.atomic_add(internal, w, x % width, k + 3, fn[k])
            wp.atomic_add(internal, w, y % width, k + 3, -fn[k])
        return

    j = int(x == -2)
    region = wp.max(x, y) % width
    sign = 1.0 - 2.0 * float(j)
    r = pos[i] - origin[w, body[geom[i][j]]]
    moment = wp.cross(r, f) + wp.spatial_bottom(load[i])
    wp.atomic_or(bits, w, region, step, wp.uint64(1))
    for k in range(3):
        wp.atomic_add(wrench, w, region, step, k, sign * f[k])
        wp.atomic_add(wrench, w, region, step, k + 3, sign * moment[k])
        wp.atomic_add(wrench, w, region, step, k + 6, sign * fn[k])
    if step == 3:
        side = wp.abs(n[2]) <= 0.35
        wp.atomic_add(impulse, w, 2 * region + int(side), 0.005 * wp.abs(wp.dot(f, n)))
        if not side:
            for k in range(3):
                wp.atomic_add(support, w, region, k, sign * fn[k])


def group_table(names, shapes):
    from triview.rssm.contact_decoder import table_hash

    table = dict(
        scope="external",
        regions=names,
        keys=[(name, kind) for name in names for kind in ("support", "side")],
        shapes=shapes,
        dt=0.005,
        substep=3,
        side_max_z=0.35,
        unit="N s",
    )
    table["hash"] = table_hash(table)
    return table


def geometry(model, names, slots, worlds):
    from newton import GeoType, ShapeFlags

    width = (model.shape_count - 1) // worlds
    body = model.shape_body.numpy()
    if len(body) != 1 + worlds * width or body[0] >= 0 or (body[1:] < 0).any():
        raise ValueError("Expected a single static mesh followed by robot clones")
    flags = model.shape_flags.numpy()
    types = model.shape_type.numpy()
    scales = model.shape_scale.numpy()
    transforms = torch.from_numpy(model.shape_transform.numpy()[1 : width + 1])
    axes = quat_to_mat(transforms[:, 3:].roll(1, -1))[:, :, 2]
    rows = slots[1:].view(worlds, width).cpu()
    expected = torch.arange(worlds)[:, None] * len(names) + rows[0]
    if not torch.equal(rows, torch.where(rows[0] >= 0, expected, -1)):
        raise ValueError("Inconsistent Newton contact regions across clones")
    shapes = []
    for i, region in enumerate(rows[0].tolist()):
        j = i + 1
        if not flags[j] & int(ShapeFlags.COLLIDE_SHAPES):
            continue
        if region < 0 or model.body_label[body[j]].split("/")[-1] != names[region]:
            raise ValueError("Unmapped collider")
        if types[j] not in (GeoType.CAPSULE, GeoType.SPHERE):
            raise ValueError(f"Unsupported Newton collider on {names[region]}")
        radius, half = map(float, scales[j, :2])
        offset = axes[i] * (half if types[j] == GeoType.CAPSULE else 0.0)
        center = transforms[i, :3]
        shapes.append((i, region, radius, (center - offset).tolist(), (center + offset).tolist()))
    return group_table(names, shapes)


class GroupRecorder:
    """Main and paired worlds use the same shape roles, signs and time convention."""

    def __init__(self, table, slots, worlds, external_shapes):
        self.table = table
        self.slots = slots.clone()
        self.slots[list(external_shapes)] = -2
        n = len(table["regions"])
        self.value = torch.zeros(worlds, 2 * n, device=slots.device)
        self.support = self.value.new_zeros(worlds, n, 3)
        self.bits = self.value.new_zeros(worlds, n, 4, dtype=torch.int64)
        self.internal = self.value.new_zeros(worlds, n, 6)
        self.stats = self.value.new_zeros(2)
        self.errors = slots.new_zeros(1)

    @classmethod
    def from_model(cls, model, mesh_path, names, slots, worlds):
        if model.shape_label[0] != mesh_path:
            raise ValueError("Expected the registered terrain mesh at shape zero")
        return cls(geometry(model, names, slots, worlds), slots, worlds, external_shapes=(0,))

    def record(self, inputs, capacity, step, wrench):
        if step == 0:
            wrench.zero_()
            self.value.zero_()
            self.support.zero_()
            self.bits.zero_()
        self.internal.zero_()
        wp.launch(
            _accumulate,
            dim=capacity,
            inputs=[
                *inputs,
                wp.from_torch(self.slots),
                step,
                wp.from_torch(wrench),
                wp.from_torch(self.value),
                wp.from_torch(self.support),
                wp.from_torch(self.bits, dtype=wp.uint64),
                wp.from_torch(self.internal),
                wp.from_torch(self.stats),
                wp.from_torch(self.errors),
            ],
            stream=wp.stream_from_torch(torch.cuda.current_stream(self.value.device)),
        )

    def check(self):
        if self.errors.item():
            raise RuntimeError("Invalid Newton contact (shape, world, normal or force)")


class ExternalContactData:
    """Reward-facing sensor rows. Native Newton sensors remain untouched."""

    def __init__(self, wrench, count, rows):
        self.rows = rows
        self.history = wrench.new_zeros(len(wrench), 4, count, 2, 3)
        self.net_total_forces_w_history = self.history[..., 0, :]
        self.net_forces_w_history = self.history[:, :3, :, 1, :]
        self.net_total_forces_w = self.net_total_forces_w_history[:, 0]
        self.net_forces_w = self.net_forces_w_history[:, 0]
        self.support_forces_w = torch.zeros_like(self.net_forces_w)
        self.clocks = wrench.new_zeros(len(wrench), count, 4)
        (self.current_contact_time, self.last_contact_time, self.current_air_time, self.last_air_time) = (
            self.clocks.unbind(-1)
        )

    def update(self, wrench, support):
        from triview.training.compact_task import advance_foot_timers

        vectors = wrench.unflatten(-1, (3, 3))[..., ::2, :]
        self.history[:, :, self.rows] = vectors.transpose(1, 2).flip(1)
        self.support_forces_w[:, self.rows] = support
        events = (wrench[..., :3].norm(dim=-1) > 1.0).to(wrench)
        self.clocks[:, self.rows], _ = advance_foot_timers(self.clocks[:, self.rows], events, 0.02, 0.02)

    def reset(self, ids):
        self.history[ids] = 0.0
        self.support_forces_w[ids] = 0.0
        self.clocks[ids] = 0.0
