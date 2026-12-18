"""Observation replay and causal history reconstruction for TriView-RSSM."""

import torch
from triview.training.compact_replay import CompactReplay


class RSSMReplay(CompactReplay):
    """Store the exact noisy sensor sample used to act. Never store a stale hidden state."""

    history_fields = ('sensor', 'action', 'episode_step', 'valid')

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
        if "wrench" in self.spec:
            fields += ("wrench",)
        if getattr(self, "shank_allowed", None) is not None:
            fields += ("wrench_by_source", "contact_object_bits")
        window = self.windows(starts, envs, horizon, fields=fields)
        batch = self.to_world_model_batch(window, device, resolve_reference=False)
        if "wrench" in window:
            batch.wrench = window["wrench"].to(device)
        if "wrench_by_source" in window:
            batch.wrench_by_source = window["wrench_by_source"].to(device)
            batch.shank_valid = ((window["contact_object_bits"] & ~self.shank_allowed) == 0).to(device)
        # Up to nine previous transitions. An overwritten or discontinuous
        # prefix is discarded up to its last gap, including the invalid row.
        age = starts[:, None] - torch.arange(9, -1, -1, device=storage)
        rows = (self.ptr - self.size + age.clamp_min(0)) % self.config.steps
        index = (rows, envs[:, None].expand_as(rows))
        step, episode = (self.data[key][index] for key in ('episode_step', 'episode_id'))
        keep = self.data['valid'][index] & (age >= 0)
        keep[:, :-1] &= (
            self.data['continuation'][index][:, :-1]
            & (step[:, 1:] == step[:, :-1] + 1)
            & (episode[:, 1:] == episode[:, :-1])
        )
        keep = keep.flip(1).long().cumprod(1).flip(1)

        def safe(key):
            return torch.where(keep[..., None].bool(), self.data[key][index], 0.0).to(device)

        batch.prefix = (safe('sensor'), safe('action'), (keep.cumsum(1) - keep).to(device))
        return batch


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
