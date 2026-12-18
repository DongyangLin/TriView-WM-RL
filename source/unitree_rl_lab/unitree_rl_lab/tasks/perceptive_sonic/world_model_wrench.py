"""Training labels at MuJoCo Warp contact time, before integration/reset."""
import torch
import warp as wp


def contact_objects(model, mesh_path):
    """Map scene-global Newton shape IDs to portable, environment-local object IDs."""
    links = [name.rsplit("/", 1)[-1] for name in model.body_label]
    names = ["terrain", *sorted(set(links))]
    if len(names) > 63 or len(set(names)) != len(names):
        raise ValueError("Contact replay needs at most 62 distinct robot links")
    ids = {name: i for i, name in enumerate(names)}
    objects = []
    for body, label in zip(model.shape_body.numpy(), model.shape_label, strict=True):
        if body >= 0:
            objects.append(ids[links[body]])
        elif label == mesh_path:
            objects.append(0)
        else:
            # Never silently count unrelated static geometry as robot contact.
            objects.append(-1)
    if objects.count(0) != 1:
        raise ValueError("Expected exactly one terrain mesh in Newton's shape table")
    return names, objects


@wp.kernel(enable_backward=False)
def _sum_contacts(count: wp.array(dtype=int), a: wp.array(dtype=int), b: wp.array(dtype=int),
                  normal: wp.array(dtype=wp.vec3), load: wp.array(dtype=wp.spatial_vector),
                  pos: wp.array(dtype=wp.vec3), world: wp.array(dtype=int),
                  geom: wp.array(dtype=wp.vec2i), body: wp.array(dtype=int),
                  origin: wp.array2d(dtype=wp.vec3), slot: wp.array(dtype=int),
                  step: int, result: wp.array4d(dtype=float),
                  objects: wp.array(dtype=int), bits: wp.array3d(dtype=wp.uint64),
                  split: wp.array4d(dtype=float), errors: wp.array(dtype=int)):
    i = wp.tid()
    if i >= count[0]:
        return
    if a[i] < 0 or b[i] < 0:
        return
    n = normal[i]
    if wp.abs(wp.dot(n, n) - 1.0) > 1.e-4:
        n = wp.normalize(n)
    for j in range(2):
        index = slot[a[i] if j == 0 else b[i]]
        if index >= 0:
            # Newton reports the force on shape 0 at the MuJoCo midpoint.
            sign = 1.0 - 2.0 * float(j)
            f = sign * wp.spatial_top(load[i])
            r = pos[i] - origin[world[i], body[geom[i][j]]]
            m = wp.cross(r, f) + sign * wp.spatial_bottom(load[i])
            fn = wp.dot(f, n) * n
            source = int(-1)
            if objects:
                other = b[i] if j == 0 else a[i]
                key = objects[other]
                if key < 0 or index // 2 != world[i]:
                    wp.atomic_add(errors, 0, 1)
                else:
                    source = 2
                    if key == 0:
                        source = 0
                    elif slot[other] == (index ^ 1):
                        source = 1
                    # Multiple contacts, including simultaneous support and
                    # inter-foot impact, must not overwrite each other's ID.
                    wp.atomic_or(bits, index // 2, index % 2, step, wp.uint64(1) << wp.uint64(key))
            for k in range(3):
                wp.atomic_add(result, index // 2, index % 2, step, k, f[k])
                wp.atomic_add(result, index // 2, index % 2, step, k + 3, m[k])
                wp.atomic_add(result, index // 2, index % 2, step, k + 6, fn[k])
                if source >= 0:
                    wp.atomic_add(split, index // 2, index % 2, step, source*9+k, f[k])
                    wp.atomic_add(split, index // 2, index % 2, step, source*9+k+3, m[k])
                    wp.atomic_add(split, index // 2, index % 2, step, source*9+k+6, fn[k])


class WrenchRecorder:
    def __init__(self, env, feet, *, contact_sources=False):
        manager = env.sim.physics_manager
        solver, c = manager._solver, manager.get_contacts()
        if env.decimation != 4 or not hasattr(solver, 'mjw_data') or c is None or c.force is None:
            raise RuntimeError("Wrench replay requires four MuJoCo Warp steps and Newton contact forces")
        data = solver.mjw_data
        view = env.native_scene.sensors['contact_forces'].contact_view
        rows = wp.to_torch(view._sensing_shape_to_row).long()
        mapping = rows.new_full((env.num_envs, len(view.sensing_indices)//env.num_envs), -1)
        mapping[:, feet] = torch.arange(env.num_envs*2, device=rows.device).reshape(-1, 2)
        self.slots = torch.where(rows >= 0, mapping.flatten()[rows], -1).int()
        self.inputs = [c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                       c.rigid_contact_normal, c.force, data.contact.pos, data.contact.worldid,
                       data.contact.geom, solver.mjw_model.geom_bodyid, data.xpos, wp.from_torch(self.slots)]
        self.capacity = data.naconmax
        self.value = torch.zeros(env.num_envs, 2, 4, 9, device=rows.device)
        self.output = wp.from_torch(self.value)
        self.sources = None
        self.extra = [None]*4
        if contact_sources:
            names, keys = contact_objects(manager.get_model(), env.geometry_query.mesh_prim_path)
            foot_keys = [set(), set()]
            for slot, key in zip(self.slots.tolist(), keys, strict=True):
                if slot >= 0:
                    foot_keys[slot % 2].add(key)
            if any(len(group) != 1 or min(group) <= 0 for group in foot_keys) or foot_keys[0] == foot_keys[1]:
                raise ValueError("Foot sensors must map to two distinct Newton links")
            self.sources = dict(version=1, groups=["terrain", "foot_pair", "other_body"],
                                object_bits=names, feet=[names[next(iter(group))] for group in foot_keys])
            self.object_bits = torch.zeros(self.value.shape[:-1], dtype=torch.int64, device=rows.device)
            self.by_source = self.value.new_zeros((*self.value.shape[:-1], 3, 9))
            self.errors = torch.zeros(1, device=rows.device, dtype=torch.int32)
            self.extra = [wp.array(keys, dtype=int, device=self.inputs[-1].device),
                          wp.from_torch(self.object_bits, dtype=wp.uint64),
                          wp.from_torch(self.by_source.flatten(-2)), wp.from_torch(self.errors)]
            self.max_split_error = self.value.new_zeros(3)
            self.max_pair_error = self.value.new_zeros(())
        self.sensor = env.scene.sensors['contact_forces']
        self.feet = torch.as_tensor(feet, device=rows.device)
        self.max_error = self.value.new_zeros(2)
        self.samples = 0

    def record(self, step):
        if step == 0:
            self.value.zero_()
            if self.sources:
                self.by_source.zero_()
                self.object_bits.zero_()
        wp.launch(_sum_contacts, dim=self.capacity, inputs=[*self.inputs, step, self.output, *self.extra],
                  stream=wp.stream_from_torch(torch.cuda.current_stream(self.value.device)))
        s = self.sensor.data
        ref = torch.stack((s.net_total_forces_w, s.net_forces_w), 2).index_select(1, self.feet)
        diff = (self.value[:, :, step].reshape(*ref.shape[:2], 3, 3)[:, :, ::2] - ref).abs()
        self.max_error = torch.maximum(self.max_error, diff.amax((0, 1, 3)))
        self.samples += ref.shape[0] * 2
        if self.sources and step == 3:
            error = (self.by_source.sum(-2)-self.value).abs().view(-1, 3, 3)
            self.max_split_error = torch.maximum(self.max_split_error, error.amax((0, 2)))
            balance = self.by_source[..., 1, :3].sum(1).abs().amax()
            self.max_pair_error = torch.maximum(self.max_pair_error, balance)

    def report(self):
        f, n = self.max_error.tolist()
        audit = dict(foot_substeps=self.samples, max_force_error_N=f, max_normal_error_N=n)
        if self.sources:
            if self.errors.item():
                raise RuntimeError(f"Unmapped Newton contact or world mismatch ({self.errors.item()} rows)")
            force, moment, normal = self.max_split_error.tolist()
            audit.update(max_split_force_error_N=force, max_split_moment_error_Nm=moment,
                         max_split_normal_error_N=normal, max_pair_imbalance_N=float(self.max_pair_error))
        return audit
