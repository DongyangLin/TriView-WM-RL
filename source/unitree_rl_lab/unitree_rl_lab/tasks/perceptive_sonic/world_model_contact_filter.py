"""Reject Newton foot contacts with normals unsupported by local terrain."""

import warp as wp

from rsl_rl.world_model_teacher.kinematics import CONTACT_FOOT_LINKS


@wp.kernel(enable_backward=False)
def _reject_terrain_backfaces(
    mesh: wp.uint64,
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    is_foot: wp.array(dtype=wp.int32),
    is_terrain: wp.array(dtype=wp.int32),
    statistics: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return

    # Newton stores normals from shape 0 to 1. A witness on a static
    # shape is in world space, unlike a witness on a robot body.
    if is_terrain[a] != 0 and is_foot[b] != 0:
        outward = normals[i]
        witness = point0[i]
    elif is_terrain[b] != 0 and is_foot[a] != 0:
        outward = -normals[i]
        witness = point1[i]
    else:
        return

    # Ordinary front-face support bypasses the mesh lookup.
    if outward[2] > 0.35:
        return
    wp.atomic_add(statistics, 0, 1)
    hit = wp.mesh_query_point_no_sign(mesh, witness, 0.04)
    if not hit.result:
        return
    face_normal = wp.mesh_eval_face_normal(mesh, hit.face)
    backface = outward[2] < -0.2 and face_normal[2] > 0.35 and wp.dot(outward, face_normal) < 0.0
    # If all incident unit normals have n_z >= m > 0, a normalized positive
    # combination also has n_z >= m. An almost horizontal reaction on a
    # fully upward bevel cannot be supplied by its faces or their crease.
    unsupported = face_normal[2] >= 0.50 and outward[2] + 0.10 < face_normal[2]
    if not backface and not unsupported:
        return

    # At a ledge the nearest triangle can be the tread. Check for an
    # incident side or a compatible face around the nearest surface.
    nearest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    radius = wp.min(0.04, wp.length(witness - nearest) + 0.006)
    nearby = wp.mesh_query_sphere(mesh, witness, radius)
    face = int(0)
    while wp.mesh_query_next(nearby, face):
        nearby_normal = wp.mesh_eval_face_normal(mesh, face)
        if backface and wp.dot(outward, nearby_normal) >= 0.8:
            return
        if not backface and (nearby_normal[2] <= 0.35 or outward[2] + 0.10 >= nearby_normal[2]):
            return

    # Newton's MuJoCo converter ignores negative shape IDs. Preserve the
    # array indices and count so graph capture and contact reporting still work.
    shape0[i] = -1
    shape1[i] = -1
    wp.atomic_add(statistics, 1, 1)


class TerrainContactFilter:
    version = "foot_witness_normal_cone_v2"

    def __init__(self, model, mesh, mesh_path, *, foot_body_names=CONTACT_FOOT_LINKS):
        self.mesh = mesh
        self.device = mesh.points.device
        self.statistics = wp.zeros(2, dtype=wp.int32, device=self.device)
        body_names = [label.rsplit("/", 1)[-1] for label in model.body_label]
        shape_body = model.shape_body.numpy()
        is_foot = [int(body >= 0 and body_names[body] in foot_body_names) for body in shape_body]
        is_terrain = [
            int(body == -1 and label == mesh_path)
            for body, label in zip(shape_body, model.shape_label, strict=True)
        ]
        if not any(is_foot) or sum(is_terrain) != 1:
            raise ValueError(f"Expected Newton foot shapes and one static collision mesh at {mesh_path}")
        self.is_foot = wp.array(is_foot, dtype=wp.int32, device=self.device)
        self.is_terrain = wp.array(is_terrain, dtype=wp.int32, device=self.device)

    def apply(self, contacts):
        wp.launch(
            _reject_terrain_backfaces, dim=contacts.rigid_contact_max, device=self.device,
            inputs=[
                self.mesh.id, contacts.rigid_contact_count,
                contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0, contacts.rigid_contact_point1,
                contacts.rigid_contact_normal, self.is_foot, self.is_terrain, self.statistics,
            ],
        )

    def install(self, pipeline):
        """Run on the native collision stream before the solver sees the contacts."""
        collide = pipeline.collide

        def collide_with_filter(state, contacts, **kwargs):
            result = collide(state, contacts, **kwargs)
            self.apply(contacts)
            return result

        pipeline.collide = collide_with_filter

    def report(self):
        candidates, rejected = self.statistics.numpy().tolist()
        return {"geometry_candidates": candidates, "geometry_contacts_rejected": rejected}
