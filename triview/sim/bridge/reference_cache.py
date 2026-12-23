# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Reference tables keyed by MotionLib generation. No simulated states are cached."""

import torch

from triview.training.reference_context import ReferenceFrames


def _host(value):
    if isinstance(value, tuple):
        # Concatenate on the host. Never allocate a second full bank on the GPU.
        return torch.cat([x.detach().cpu() for x in value], -1)
    return value.detach().cpu()


class ReplayFrames:
    """Keep full checkpoint data on CPU and only the replay's clip spans on device."""

    def __init__(self, data, identities, device, lookahead):
        self.data = data
        self.offsets = data["offsets"].to(device)
        lengths = data["offsets"].diff()
        motion, frame = identities.cpu().unbind(-1)
        start = frame.clamp_min(0).minimum(lengths[motion] - 1)
        end = (frame + lookahead).clamp_min(0).minimum(lengths[motion] - 1)
        lower = lengths.clone().scatter_reduce_(0, motion, start, "amin")
        upper = torch.full_like(lengths, -1).scatter_reduce_(0, motion, end, "amax")
        sizes = (upper - lower + 1).clamp_min(0)
        packed = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
        shift = data["offsets"][:-1] + lower - packed[:-1]
        rows = torch.arange(int(packed[-1])) + torch.repeat_interleave(shift, sizes)
        self.lower, self.upper = lower.to(device), upper.to(device)
        self.shift = shift.to(device)
        self.frames = ReferenceFrames(
            self.offsets, *(data[k].index_select(0, rows).to(device) for k in ("bodies", "joints", "contact"))
        )

    def contexts(self, layout, motion, frame, origin, seed, horizon, skips, feet):
        length = self.offsets[motion + 1] - self.offsets[motion]
        first = frame.clamp_min(0).minimum(length - 1)
        last = (frame + horizon + 9 * skips).clamp_min(0).minimum(length - 1)
        if ((first < self.lower[motion]) | (last > self.upper[motion])).any():
            # A diagnostic may ask for an arbitrary clip or a longer horizon.
            host = ReferenceFrames(**self.data)
            return host.contexts(
                layout,
                motion.cpu(),
                frame.cpu(),
                origin.cpu(),
                seed.cpu(),
                horizon,
                skips,
                torch.as_tensor(feet).cpu(),
            ).to(frame.device)
        return self.frames.contexts(
            layout, motion, frame, origin, seed, horizon, skips, feet, shift=self.shift[motion]
        )


class ReferenceCache:
    def __init__(self, env):
        self.env = env
        self.entries = {}

    @torch.no_grad()
    def register_current(self):
        e, c, bank = self.env, self.env.reference, self.env.motion_bank
        generation = bank.generation if bank is not None else 0
        if generation in self.entries:
            return generation
        if bank is None:
            bodies = torch.cat(
                tuple(
                    c._sequence[k] for k in ("position", "quaternion", "linear_velocity", "angular_velocity")
                ),
                -1,
            )
            joints = torch.cat((c._joint_position, c._joint_velocity), -1)
            offsets = torch.tensor([0, len(bodies)], device=e.device)
        else:
            # MotionLib getters are flat indexing by length_starts[id] + frame.
            # Keep references to the tensors, never to the mutable library object.
            lib = bank.lib
            bodies = (lib.body_pos_w, lib.body_quat_w, lib.body_lin_vel_w, lib.body_ang_vel_w)
            joints = (lib.dof_pos, lib.dof_vel)
            offsets = torch.cat((lib.length_starts, lib.length_starts.new_tensor([len(joints[0])]))).long()
        sidecar = c.reference_contact_events
        contact = torch.stack((sidecar.contact_mask.float(), sidecar.contact_confidence.float()), -1)
        self.entries[generation] = ReferenceFrames(offsets, bodies, joints, contact)
        return generation

    @torch.no_grad()
    def contexts(self, layout, identity, origin, initial, horizon, foot_ids):
        device = self.env.device
        identity, origin, initial = (v.to(device) for v in (identity, origin, initial))
        generations = identity[:, 0].unique().tolist()
        result = None
        for generation in generations:
            if generation not in self.entries:
                raise RuntimeError(f"Missing replay reference generation: {generation}")
            table = self.entries[generation]
            if len(generations) == 1:
                return table.contexts(
                    layout,
                    identity[:, 1],
                    identity[:, 2],
                    origin,
                    initial,
                    horizon,
                    self.env.reference.frame_skips,
                    foot_ids,
                )
            if result is None:
                result = torch.empty(horizon + 1, len(identity), layout.context_dim, device=device)
            use = (identity[:, 0] == generation).nonzero(as_tuple=True)[0]
            result[:, use] = table.contexts(
                layout,
                identity[use, 1],
                identity[use, 2],
                origin[use],
                initial[use],
                horizon,
                self.env.reference.frame_skips,
                foot_ids,
            )
        if result is None:
            return torch.empty(horizon + 1, 0, layout.context_dim, device=device)
        return result

    def prune(self, needed):
        keep = set(needed) | {self.register_current()}
        self.entries = {k: v for k, v in self.entries.items() if k in keep}

    @staticmethod
    def snapshot(table):
        if isinstance(table, ReplayFrames):
            return table.data
        return {k: _host(getattr(table, k)) for k in ("offsets", "bodies", "joints", "contact")}

    def state_dict(self):
        return {g: self.snapshot(v) for g, v in self.entries.items()}

    def retire(self, replay, horizon):
        """Before a reload, compact only generations referenced by the ring."""
        ids = replay.data["reference_id"][: replay.size].reshape(-1, 3).cpu()
        lookahead = max(32, horizon) + 9 * self.env.reference.frame_skips
        for generation, table in list(self.entries.items()):
            use = ids[ids[:, 0] == generation, 1:]
            if not len(use):
                del self.entries[generation]
            elif not isinstance(table, ReplayFrames):
                self.entries[generation] = ReplayFrames(self.snapshot(table), use, self.env.device, lookahead)

    def device_bytes(self):
        # Borrowed MotionLib fields are already accounted for in the motion bank.
        total = 0
        for table in self.entries.values():
            if isinstance(table, ReplayFrames):
                total += sum(x.nbytes for x in (table.lower, table.upper, table.shift))
                table = table.frames
            total += sum(x.nbytes for x in vars(table).values() if torch.is_tensor(x))
        return total

    def load_state_dict(self, state, *, replay=None, horizon=32):
        self.entries = {int(g): ReferenceFrames(**fields) for g, fields in state.items()}
        if self.env.motion_bank is not None:
            self.env.motion_bank.generation = max(self.entries, default=-1) + 1
            self.env._motion_generation = self.env.motion_bank.generation
        if replay is not None:
            self.retire(replay, horizon)
        else:
            self.entries = {
                g: ReferenceFrames(**{k: v.to(self.env.device) for k, v in vars(row).items()})
                for g, row in self.entries.items()
            }
        self.register_current()
