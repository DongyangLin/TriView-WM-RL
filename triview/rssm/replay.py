"""Observation replay and causal history reconstruction for TriView-RSSM."""

import torch
from triview.training.compact_replay import CompactReplay


class RSSMReplay(CompactReplay):
    """Store the noisy sensor sample used to act and reconstruct causal filter inputs."""

    history_fields = ('sensor', 'action', 'episode_step', 'valid')
    training_fields = ()

    @staticmethod
    def field_spec(config):
        from .model import SENSOR_DIM
        from .mechanics import CONTACT_DIM

        # Only the static, network-independent real contact features are
        # cached. Actor and deployment histories cannot access this field.
        return {
            **CompactReplay.field_spec(config),
            'sensor': ((SENSOR_DIM,), torch.float32),
            'alignment_contact': ((CONTACT_DIM,), torch.float32),
        }

    def sample_dynamics_batch(self, batch_size, horizon, device):
        if batch_size < 1 or horizon < 1 or self.size < horizon:
            raise ValueError("Insufficient RSSM replay")
        storage = self.data['valid'].device
        starts = torch.randint(self.size - horizon + 1, (batch_size,), device=storage)
        if self.config.sonic_stride:
            # Sample windows by group, independent of episode lengths and resets.
            n = round(batch_size / self.config.sonic_stride)
            sonic, train = self.group_ids
            envs = torch.cat((sonic[torch.randint(len(sonic), (n,), device=storage)],
                              train[torch.randint(len(train), (batch_size - n,), device=storage)]))
        else:
            envs = torch.randint(self.config.num_envs, (batch_size,), device=storage)
        return self.dynamics_windows(starts, envs, horizon, device)

    def dynamics_windows(self, starts, envs, horizon, device):
        """Same causal prefix for random fitting batches and fixed evaluation windows."""
        storage = self.data['valid'].device
        starts, envs = starts.to(storage), envs.to(storage)
        fields = (
            'state',
            'next_state',
            'action',
            'control',
            'physics',
            'context',
            'memory',
            'reward_components',
            'auxiliary_target',
            'terminated',
            'sensor',
            'alignment_contact',
        )
        fields += self.training_fields
        if "wrench" in self.spec:
            fields += ("wrench",)
        if getattr(self, "shank_allowed", None) is not None:
            fields += ("wrench_by_source", "contact_object_bits")
        window = self.windows(starts, envs, horizon, fields=fields)
        batch = self.to_world_model_batch(window, device, resolve_reference=False)
        for name in self.training_fields:
            setattr(batch, name, window[name].to(device))
        if "wrench" in window:
            batch.wrench = window["wrench"].to(device)
        if "wrench_by_source" in window:
            batch.wrench_by_source = window["wrench_by_source"].to(device)
            batch.shank_valid = ((window["contact_object_bits"] & ~self.shank_allowed) == 0).to(device)
        if self.config.sonic_stride:
            batch.sonic_only = (envs % self.config.sonic_stride == 0).to(device)
        batch.prefix, batch.anchor_update = self.filter_prefix(starts, envs, device)
        return batch

    def imagination_prefix(self, history, device):
        if self.config.rssm_dim:
            return tuple(x.to(device) for x in history["rssm_prefix"])
        return tuple(history[k].to(device) for k in ("sensor", "action", "episode_step"))

    def filter_prefix(self, starts, envs, device, length=None):
        """Return the uninterrupted suffix ending at t, including o_t but not consuming it."""
        storage = self.data["valid"].device
        starts, envs = starts.to(storage), envs.to(storage)
        if length is None:
            length = self.refilter_steps if self.config.rssm_dim else 9
        age = starts[:, None] - torch.arange(length, -1, -1, device=storage)
        rows = (self.ptr - self.size + age.clamp_min(0)) % self.config.steps
        index = (rows, envs[:, None].expand_as(rows))
        step, episode = (self.data[key][index] for key in ('episode_step', 'episode_id'))
        keep = self.data['valid'][index] & (age >= 0)
        keep[:, :-1] &= (
            self.data['continuation'][index][:, :-1]
            & ~self.data['episode_end'][index][:, :-1]
            & (step[:, 1:] == step[:, :-1] + 1)
            & (episode[:, 1:] == episode[:, :-1])
        )
        keep = keep.flip(1).long().cumprod(1).flip(1)

        def safe(key):
            return torch.where(keep[..., None].bool(), self.data[key][index], 0.0).to(device)

        steps = keep.cumsum(1) - keep
        prefix = (safe("sensor"), safe("action"), steps.to(device))
        if not self.config.rssm_dim:
            return prefix, None

        # Left padding must leave the anchor intact, even at the oldest ring row.
        first = rows.gather(1, (length - steps[:, -1])[:, None]).squeeze(1)
        anchor = (first, envs)
        carry = keep[:, -1].bool() & (self.data["episode_step"][anchor] != 0)
        initial = torch.where(carry[:, None], self.data["rssm_h_in"][anchor], 0.)
        return (*prefix, initial.detach().to(device)), self.data["wm_update_id"][anchor].to(device)


class WrenchReplay(RSSMReplay):
    @staticmethod
    def field_spec(config):
        return {**RSSMReplay.field_spec(config), 'wrench': ((2, 4, 9), torch.float32)}


class ContactSourceReplay(WrenchReplay):
    """Per-solver-step labels. Keep these out of sensor history and Actor inputs."""

    @staticmethod
    def field_spec(config):
        return {
            **WrenchReplay.field_spec(config),
            'wrench_by_source': ((2, 4, 3, 9), torch.float32),
            'contact_object_bits': ((2, 4), torch.int64),
        }

    def enable_source_supervision(self, spec):
        """Other-body truth trains the shank only if no unrelated link contributed."""
        if (
            spec["version"] != 1
            or spec["groups"] != ["terrain", "foot_pair", "other_body"]
            or spec["feet"] != ["left_ankle_roll_link", "right_ankle_roll_link"]
            or spec["object_bits"][0] != "terrain"
        ):
            raise ValueError("Incompatible Newton source labels")
        names = spec["object_bits"]
        allowed = [
            1 | (1 << names.index(foot)) | (1 << names.index(side + "_knee_link"))
            for foot, side in zip(reversed(spec["feet"]), ("right", "left"))
        ]
        self.shank_allowed = torch.tensor(allowed, device=self.data["valid"].device)[:, None]

    def contact_windows(self, starts, envs, horizon):
        """Return aligned truth without adding unused tensors to every WM graph replay."""
        return self.windows(
            starts, envs, horizon, fields=('wrench', 'wrench_by_source', 'contact_object_bits', 'context')
        )


class V1Replay(RSSMReplay):
    """Action/control are executed action/residual. Clean 67D truth comes from next_state and xi."""
    def __init__(self, config, *, schema_id):
        super().__init__(config, schema_id=schema_id)
        if config.sonic_stride:
            ids = torch.arange(config.num_envs, device=config.device)
            pure = ids % config.sonic_stride == 0
            self.group_ids = ids[pure], ids[~pure]

    refilter_steps = 32
    training_fields = ("base_action", "task_command", "next_depth", "residual_velocity", "body_contact")
    imagination_fields = (*RSSMReplay.imagination_fields, "residual_velocity")

    def windows(self, starts, envs, horizon, *, fields=None):
        from triview.training.state import select_lanes

        data = super().windows(starts, envs, horizon, fields=fields)
        # Mask before networks/FK. A masked loss alone still permits 0 * NaN
        # in the backward pass after an invalid row or reset.
        data["valid"][:, 1:] &= ~data["episode_end"][:, :-1]
        data["valid"] = data["valid"].long().cumprod(1).bool()
        for key, value in data.items():
            if value.is_floating_point():
                data[key] = select_lanes(data["valid"], value, 0.)
        return data

    @staticmethod
    def field_spec(config):
        widths = dict(base_action=29, proposed_residual=29, corrected_residual=29, residual_velocity=29,
                      next_depth=144)
        spec = {
            **RSSMReplay.field_spec(config),
            **{k: ((width,), torch.float32) for k, width in widths.items()},
            "task_command": ((10, 64), torch.float32),
            "body_contact": ((config.region_count, 15), torch.float32),
            "contact_object_bits": ((config.region_count, 4), torch.int64),
            "timeout": ((), torch.bool),
        }
        if config.rssm_dim:
            spec["rssm_h_in"] = ((config.rssm_dim,), torch.float32)
            spec["wm_update_id"] = ((), torch.int64)
        return spec


class DepthReplay(V1Replay):
    """An independent frame ring retains the visual prefix even at the oldest control row."""

    training_fields = tuple(k for k in V1Replay.training_fields if k != "next_depth")

    @staticmethod
    def field_spec(config):
        spec = V1Replay.field_spec(config)
        del spec["next_depth"]
        if config.impulse_groups:
            spec["last_group_impulse"] = ((config.impulse_groups,), torch.float32)
            spec["last_support_norm"] = ((2,), torch.float32)
        return dict(spec, sensor=((93,), torch.float32), frame_id=((), torch.long),
                    camera_step=((), torch.long), delay=((), torch.float32))

    def __init__(self, config, *, schema_id):
        super().__init__(config, schema_id=schema_id)
        if config.impulse_groups:
            self.training_fields += ("last_group_impulse",)
        self.allocated_bytes += config.num_envs * ((config.steps + 32) * 18 * 32 * 4 + 8)
        if self.allocated_bytes > config.max_bytes:
            raise ValueError("Replay including visual prefix exceeds budget")
        self.frames = torch.zeros(config.steps + 32, config.num_envs, 18, 32, device=config.device)
        self.last = torch.full((config.num_envs,), -1, device=config.device, dtype=torch.long)

    def state_dict(self):
        return dict(super().state_dict(), camera_frames=self.frames.to("cpu", copy=True),
                    camera_last=self.last.to("cpu", copy=True))

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.last.copy_(state["camera_last"])
        self.frames.copy_(state["camera_frames"])

    @torch.no_grad()
    def add(self, transition, *, schema_id):
        values = dict(transition)
        image = values.pop("image").to(self.frames.device)
        fresh = values["camera_step"].to(self.last.device) % 2 == 0
        frame_id = self.last + fresh.long()
        if image.shape != self.frames.shape[1:] or not torch.isfinite(image).all():
            raise ValueError("Invalid camera frame")
        super().add(dict(values, frame_id=frame_id), schema_id=schema_id)
        env = torch.arange(len(self.last), device=self.last.device)
        index = (frame_id % len(self.frames), env)
        self.frames[index] = torch.where(fresh[:, None, None], image, self.frames[index])
        self.last.copy_(frame_id)

    def _index(self, starts, envs):
        return ((self.ptr - self.size + starts.to(self.last.device)) % self.config.steps,
                envs.to(self.last.device))

    def filter_prefix(self, starts, envs, device, length=None):
        prefix, update = super().filter_prefix(starts, envs, device, length)
        index = self._index(starts, envs)
        frame, clock, delay = (self.data[k][index] for k in ("frame_id", "camera_step", "delay"))
        back = torch.arange(31 + prefix[0].shape[1] // 2, -1, -1, device=self.last.device)
        # The oldest real control row needs 31 preceding frames. Never index
        # older slots for padded controls, even when the frame ring has wrapped.
        controls = prefix[2][:, -1].to(clock.device)
        oldest = 31 + (controls + 1 - clock % 2) // 2
        retained = torch.minimum(oldest, clock // 2)
        ids = frame[:, None] - torch.minimum(back, retained[:, None])
        frames = self.frames[ids % len(self.frames), index[1][:, None]]
        return (*prefix, frames.to(device), (clock % 2).to(device), delay.to(device)), update

    def dynamics_windows(self, starts, envs, horizon, device):
        batch = super().dynamics_windows(starts, envs, horizon, device)
        starts, envs = starts.to(self.last.device), envs.to(self.last.device)
        age = starts[:, None] + torch.arange(horizon, device=self.last.device)
        index = self._index(age, envs[:, None])
        frame, clock, delay = (self.data[k][index] for k in ("frame_id", "camera_step", "delay"))
        # A cancelled or reset observation is never a target. The newest row
        # becomes eligible once its actual next camera sample has arrived.
        following = self._index(age + 1, envs[:, None])
        fresh = (clock % 2 == 1) & self.data["continuation"][index] & (age + 1 < self.size)
        fresh &= self.data["episode_id"][following] == self.data["episode_id"][index]
        fresh &= self.data["frame_id"][following] == frame + 1
        batch.depth_valid = fresh.to(device) & batch.mask()
        target = self.frames[(frame + fresh.long()) % len(self.frames), envs[:, None]]
        batch.next_depth = torch.where(batch.depth_valid[..., None], target.flatten(2).to(device), 0.)
        from .vision import indices
        back = 31 - indices(delay)
        ids = frame[..., None] - torch.minimum(back, clock[..., None] // 2)
        stacks = self.frames[ids % len(self.frames), envs[:, None, None]]
        batch.depth_stack = torch.where(batch.mask()[..., None, None, None], stacks.to(device), 0.)
        return batch
