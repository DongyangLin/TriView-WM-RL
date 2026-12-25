"""Independent Newton worlds for counterfactual 20 ms G1 transitions."""

import torch
import warp as wp

from triview.training.rotations import quat_to_mat
from triview.training.state import PhysicalState
from .contact_filter import TerrainContactFilter
from .wrench import _sum_contacts


class NewtonBranches:
    """Rebuild contacts on a private pipeline. Never step or write the live scene."""

    def __init__(self, env, size):
        from newton import CollisionPipeline

        self.env, self.size = env, size
        manager = self.manager = env.sim.physics_manager
        source = manager.get_model()
        if env.decimation != 4 or env.physics_dt != 0.005 or manager._solver.update_data_interval != 1:
            raise ValueError("Expected four synchronised 5 ms MJWarp substeps")
        builder = manager.create_builder()
        protos = manager._cl_protos
        builder.add_builder(protos["/World/ground"])
        for i in range(size):
            builder.add_world(protos["/World/envs/env_0/Robot"], label_prefix=f"branch_{i}")
        builder.request_contact_attributes(*source.get_requested_contact_attributes())
        model = self.model = builder.finalize(device=source.device)
        model.set_gravity(manager._gravity_vector)
        if (model.body_count, model.shape_count, model.joint_dof_count) != (
            30 * size,
            1 + 32 * size,
            35 * size,
        ):
            raise RuntimeError("Unexpected G1 branch layout")

        def names(m, key, width):
            return [s.split("/")[-1] for s in getattr(m, key)[:width]]

        for key in ("body_label", "joint_label", "shape_label"):
            width = 33 if key == "shape_label" else 30
            if names(model, key, width) != names(source, key, width):
                raise RuntimeError("Newton branch order mismatch: " + key)
        joints = names(model, "joint_label", 30)[1:]
        order = [joints.index(s) for s in env.scene["robot"].joint_names]
        self.public = torch.tensor(order, device=env.device)
        self.native = self.public.argsort()
        for key in (
            "joint_target_ke",
            "joint_target_kd",
            "joint_effort_limit",
            "joint_armature",
            "joint_target_mode",
            "joint_limit_ke",
            "joint_limit_kd",
            "joint_friction",
        ):
            # The training DR contract fixes all PD and joint properties.
            wp.to_torch(getattr(model, key)).view(size, 35).copy_(wp.to_torch(getattr(source, key))[:35])
        wp.to_torch(model.mujoco.geom_priority).zero_()
        solver = self.solver = manager._create_solver(model, manager._cfg.solver_cfg)
        config = manager._collision_cfg
        kwargs = config.to_pipeline_args() if config else dict(broad_phase="explicit")
        kwargs.update(
            rigid_contact_max=solver.get_max_contact_count(),
            deterministic=manager._deterministic_mode != wp.DeterministicMode.NOT_GUARANTEED,
        )
        self.pipeline = CollisionPipeline(model, **kwargs)
        self.contacts = self.pipeline.contacts()
        terrain = env.geometry_query
        self.filter = TerrainContactFilter(model, terrain._mesh, model.shape_label[0])
        self.filter.install(self.pipeline)
        self.state, self.control = model.state(), model.control()
        self.wrench = torch.zeros(size, len(env.wrench_recorder.names), 4, 9, device=env.device)
        slots = env.wrench_recorder.slots[1:33]
        mapping = torch.arange(size, device=env.device)[:, None] * self.wrench.shape[1] + slots
        self.slots = torch.nn.functional.pad(
            torch.where(slots >= 0, mapping, -1).flatten(), (1, 0), value=-1
        ).int()

        if hasattr(env.wrench_recorder, "groups"):
            from .impulse import GroupRecorder
            self.groups = GroupRecorder.from_model(
                model, terrain.mesh_prim_path, env.wrench_recorder.names, self.slots, size
            )
            if self.groups.table["hash"] != env.wrench_recorder.groups.table["hash"]:
                raise ValueError("Branch Newton shapes differ from the live group table")

    def _read(self):
        s = self.state
        pose = wp.to_torch(s.body_q).view(self.size, 30, 7)[:, 0]
        velocity = wp.to_torch(s.body_qd).view(self.size, 30, 6)[:, 0]
        rotation = quat_to_mat(pose[:, 3:].roll(1, -1))
        com = wp.to_torch(self.model.body_com).view(self.size, 30, 3)[:, 0]
        offset = (rotation @ com[..., None]).squeeze(-1)
        linear = velocity[:, :3] - torch.cross(velocity[:, 3:], offset, dim=-1)
        q = wp.to_torch(s.joint_q).view(self.size, 36)[:, -29:]
        v = wp.to_torch(s.joint_qd).view(self.size, 35)[:, -29:]
        return PhysicalState(
            pose[:, :3].clone(),
            rotation,
            linear,
            velocity[:, 3:].clone(),
            q[:, self.public],
            v[:, self.public],
        )

    def _restore(self, ids):
        m = self.manager

        def copy(dst, src, keys):
            for key in keys:
                value = getattr(src, key)
                if value is not None and value.size:
                    data = wp.to_torch(value).reshape(self.env.num_envs, -1)
                    wp.to_torch(getattr(dst, key)).view(self.size, -1).copy_(data[ids])

        copy(self.state, m.backend.state_0, ("body_q", "body_qd", "joint_q", "joint_qd", "body_f"))
        copy(self.control, m.backend.control, ("joint_f", "joint_target_q", "joint_target_qd", "joint_act"))
        copy(
            self.solver.mjw_data,
            m._solver.mjw_data,
            ("qacc_warmstart", "qfrc_applied", "xfrc_applied", "act", "ctrl", "time"),
        )
        # Implicit PD is stateless. G1 DR changes COM and friction. Copy
        # solver-side derived constants too, as in the live DR readback.
        source = m.get_model()
        copy(self.model, source, ("body_com",))
        wp.to_torch(self.model.shape_material_mu)[1:].view(self.size, -1).copy_(
            wp.to_torch(source.shape_material_mu)[1:].view(self.env.num_envs, -1)[ids]
        )
        wp.to_torch(self.model.shape_material_mu)[:1].copy_(wp.to_torch(source.shape_material_mu)[:1])
        live = m._solver.mjw_model
        for key in (
            "body_ipos",
            "body_invweight0",
            "body_inertia",
            "body_iquat",
            "body_mass",
            "geom_friction",
            "geom_solref",
            "dof_invweight0",
            "dof_M0",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
            "dof_armature",
        ):
            value = getattr(live, key, None)
            if isinstance(value, wp.array) and value.ndim >= 2 and value.shape[0] == self.env.num_envs:
                copy(self.solver.mjw_model, live, (key,))

    @torch.no_grad()
    def step(self, ids, actions):
        if len(ids) != self.size or actions.shape != (self.size, 29):
            raise ValueError("Wrong number of isolated Newton slots")
        c, solver, state = self.contacts, self.solver, self.state
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(actions.device))):
            self._restore(ids)
            target = self.env.default_position[ids] + self.env.action_scale * actions
            targets = wp.to_torch(self.control.joint_target_q).view(self.size, -1)[:, -29:]
            targets.copy_(target[:, self.native])
            self.wrench.zero_()
            self.saturated = torch.zeros(self.size, dtype=torch.bool, device=actions.device)
            limit = wp.to_torch(self.model.joint_effort_limit).view(self.size, 35)[:, -29:]
            for substep in range(4):
                self.pipeline.collide(state, c)
                solver.step(state, state, self.control, c, self.env.physics_dt)
                state.clear_forces()
                solver.update_contacts(c, state)
                data = solver.mjw_data
                torque = wp.to_torch(data.qfrc_actuator)[:, -29:]
                self.saturated |= ((limit > 0) & (torque.abs() >= limit - 1.0e-4)).any(-1)
                inputs = [
                    c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                    c.rigid_contact_normal, c.force, data.contact.pos, data.contact.worldid,
                    data.contact.geom, solver.mjw_model.geom_bodyid, data.xpos,
                ]
                if hasattr(self, "groups"):
                    self.groups.record(inputs, data.naconmax, substep, self.wrench)
                else:
                    wp.launch(
                        _sum_contacts, dim=data.naconmax, device=self.model.device,
                        inputs=[*inputs, wp.from_torch(self.slots), substep, wp.from_torch(self.wrench),
                                None, None, None, None],
                    )
            return self._read(), self.wrench[..., :3].norm(dim=-1) > 1.0, targets[:, self.public]
