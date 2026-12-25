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
    width = result.shape[1]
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
                if key < 0 or index // width != world[i]:
                    wp.atomic_add(errors, 0, 1)
                else:
                    source = 2
                    if key == 0:
                        source = 0
                    elif slot[other] == (index ^ 1):
                        source = 1
                    # Multiple contacts, including simultaneous support and
                    # inter-foot impact, must not overwrite each other's ID.
                    wp.atomic_or(bits, index // width, index % width, step, wp.uint64(1) << wp.uint64(key))
            for k in range(3):
                wp.atomic_add(result, index // width, index % width, step, k, f[k])
                wp.atomic_add(result, index // width, index % width, step, k + 3, m[k])
                wp.atomic_add(result, index // width, index % width, step, k + 6, fn[k])
                if split and source >= 0:
                    wp.atomic_add(split, index // width, index % width, step, source*9+k, f[k])
                    wp.atomic_add(split, index // width, index % width, step, source*9+k+3, m[k])
                    wp.atomic_add(split, index // width, index % width, step, source*9+k+6, fn[k])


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
        width = len(feet)
        mapping[:, feet] = torch.arange(env.num_envs * width, device=rows.device).reshape(-1, width)
        self.slots = torch.where(rows >= 0, mapping.flatten()[rows], -1).int()
        self.inputs = [c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                       c.rigid_contact_normal, c.force, data.contact.pos, data.contact.worldid,
                       data.contact.geom, solver.mjw_model.geom_bodyid, data.xpos, wp.from_torch(self.slots)]
        self.capacity = data.naconmax
        self.value = torch.zeros(env.num_envs, width, 4, 9, device=rows.device)
        self.output = wp.from_torch(self.value)
        self.sources = None
        self.by_source = None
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
        if hasattr(self, "groups"):
            from .views import SensorDataView
            self.groups.record(self.inputs[:10], self.capacity, step, self.value)
            if step == 3:
                self.sensor.external.update(self.value, self.groups.support)
            s = SensorDataView(self.sensor.native.data)
        else:
            if step == 0:
                self.value.zero_()
                if self.sources:
                    self.object_bits.zero_()
                if self.by_source is not None:
                    self.by_source.zero_()
            wp.launch(_sum_contacts, dim=self.capacity, inputs=[*self.inputs, step, self.output, *self.extra],
                      stream=wp.stream_from_torch(torch.cuda.current_stream(self.value.device)))
            s = self.sensor.data
        ref = torch.stack((s.net_total_forces_w, s.net_forces_w), 2).index_select(1, self.feet)
        recorded = self.value[:, :, step].reshape(*ref.shape[:2], 3, 3)[:, :, ::2]
        if hasattr(self, "groups"):
            recorded = recorded + self.groups.internal.view_as(ref)
        diff = (recorded - ref).abs()
        self.max_error = torch.maximum(self.max_error, diff.amax((0, 1, 3)))
        self.samples += ref.shape[0] * ref.shape[1]
        if self.by_source is not None and step == 3:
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


def collision_regions(model, rows, count, collision_flag):
    """Resolve each sensor row from actual colliders and verify every clone."""
    shapes = {}
    by_row = {}
    for row, body, flags, label in zip(rows, model.shape_body.numpy(), model.shape_flags.numpy(),
                                       model.shape_label, strict=True):
        if body < 0 or not flags & collision_flag:
            continue
        name = model.body_label[body].rsplit("/", 1)[-1]
        if row < 0 or by_row.setdefault(row % count, name) != name:
            raise ValueError(f"Missing or inconsistent contact sensor for {name}")
        if row < count:
            shapes.setdefault(name, []).append(label.split(name, 1)[-1])
    ids = sorted(by_row)
    names = tuple(by_row[i] for i in ids)
    if len(set(names)) != len(ids) or set(names) != shapes.keys():
        raise ValueError("Expected one sensor per colliding link")
    return ids, names, shapes


def allowed_contact_pairs(env):
    """Resolve G1 self contacts on world zero before constructing the shared decoder."""
    from newton import ShapeFlags
    model = env.sim.physics_manager.get_model()
    shapes = {}
    width = model.body_count // env.num_envs
    for i, (body, flags) in enumerate(zip(model.shape_body.numpy(), model.shape_flags.numpy())):
        if 0 <= body < width and flags & int(ShapeFlags.COLLIDE_SHAPES):
            shapes.setdefault(model.body_label[body].rsplit("/",1)[-1], []).append(i)
    excluded = model.shape_collision_filter_pairs_array()
    pairs = {tuple(row) for row in excluded[excluded[:,0] <= max(max(x) for x in shapes.values())]}
    def allowed(a, b):
        choices = {tuple(sorted((i,j))) not in pairs for i in shapes[a] for j in shapes[b]}
        if len(choices) != 1:
            raise ValueError("Partial per-shape filter needs explicit capsule correspondence")
        return choices.pop()
    from triview.training.kinematics import CONTACT_REGIONS

    slots = []
    for region in CONTACT_REGIONS:
        slots.append(allowed(region.link, region.opposite_shank))
        pair = region.paired_region
        slots.append(pair is not None and allowed(region.link, CONTACT_REGIONS[pair].link))
    return tuple(slots)


class BodyRecorder(WrenchRecorder):
    """Use the same solver-time sign, midpoint and moment convention for every collider."""
    def __init__(self, env, feet, undesired, *, external_only=False):
        from newton import ShapeFlags

        model = env.sim.physics_manager.get_model()
        view = env.native_scene.sensors["contact_forces"].contact_view
        rows = wp.to_torch(view._sensing_shape_to_row).long()
        count = len(view.sensing_indices) // env.num_envs
        ids, self.names, shapes = collision_regions(model, rows.tolist(), count, int(ShapeFlags.COLLIDE_SHAPES))
        width = len(ids)
        self.foot_regions = tuple(ids.index(i) for i in feet)
        self.undesired = tuple(ids.index(i) if i in ids else width for i in undesired)
        super().__init__(env, ids)
        if external_only:
            from .impulse import ExternalContactData, GroupRecorder
            if abs(env.physics_dt - 0.005) > 1.e-9:
                raise ValueError("Expected 200 Hz Newton contact samples")
            self.groups = GroupRecorder.from_model(
                model, env.geometry_query.mesh_prim_path, self.names, self.slots, env.num_envs
            )
            self.self_points = 0
            self.self_load = 0.0
            self.sensor.external = ExternalContactData(self.value, count, self.feet)
            self.object_bits = self.groups.bits
            self.sources = dict(version=3, regions=self.names, shapes=shapes, object_bits=["terrain"],
                                scope="external", frame="destination_pelvis_heading",
                                origin="substep_link_origin", dt=env.physics_dt)
            return
        names, keys = contact_objects(model, env.geometry_query.mesh_prim_path)
        self.sources = dict(version=2, regions=self.names, shapes=shapes, object_bits=[*names, "other_static"],
                            frame="destination_pelvis_heading", origin="substep_link_origin", dt=env.physics_dt)
        self.object_bits = rows.new_zeros(self.value.shape[:-1])
        self.errors = self.slots.new_zeros(1)
        self.extra = [wp.array([k if k >= 0 else len(names) for k in keys], dtype=int,
                               device=self.inputs[-1].device),
                      wp.from_torch(self.object_bits, dtype=wp.uint64), None, wp.from_torch(self.errors)]

    def drain_self_contacts(self):
        self.groups.check()
        points, force = self.groups.stats.tolist()
        self.groups.stats.zero_()
        self.self_points += int(points)
        self.self_load += force
        return {"diagnostics/self_contact_points": int(points),
                "diagnostics/self_contact_mean_force_N": force / max(1, points)}

    def report(self):
        diagnostics = {}
        if hasattr(self, "groups"):
            self.groups.check()
            count, load = self.groups.stats.tolist()
            count += self.self_points
            diagnostics.update(self_contact_points=int(count),
                               self_contact_mean_force_N=(load + self.self_load) / max(1, count))
        elif self.errors.item():
            raise RuntimeError("Cross-world contact in Newton body recorder")
        force, normal = self.max_error.tolist()
        return dict(body_substeps=self.samples, max_force_error_N=force, max_normal_error_N=normal, **diagnostics)
