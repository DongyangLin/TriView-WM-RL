# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Collect through a runner-owned adapter; no simulator reads in algorithm code."""

import torch

from .replay import WorldModelReplay
from .reward_contract import CONTEXT_FIELDS


class WorldModelCollector:
    """The step callable must return raw (obs,reward,terminated,truncated,extras).

    The adapter captures rewards/next state BEFORE automatic reset. Collection
    does not invoke or optimize an actor; caller supplies frozen-policy actions.
    """

    def __init__(self, adapter, step, replay: WorldModelReplay):
        self.adapter, self.step, self.replay = adapter, step, replay
        initial = adapter.read()
        if adapter.schema_id != replay.schema_id:
            raise ValueError("Collector/replay schema mismatch")
        if tuple(adapter.layout.reward_names) != tuple(replay.config.reward_term_names):
            raise ValueError("Collector/replay reward component ordering differs")
        self.episode_ids = torch.zeros(initial.state.shape[0], dtype=torch.int64, device=initial.state.device)

    @torch.no_grad()
    def mark_external_reset(self, env_ids=None):
        """Cut replay/history after motion reload or fresh simulator resume.

        Never fabricate a terminal reward/timeout. Preserve the old physical
        endpoint, cut continuation and allocate IDs above restored replay IDs.
        """
        ids = (torch.arange(len(self.episode_ids), device=self.episode_ids.device) if env_ids is None
               else torch.as_tensor(env_ids, device=self.episode_ids.device, dtype=torch.long))
        if self.replay.size:
            storage_device = self.replay.data["episode_id"].device
            storage_ids = ids.to(storage_device)
            rows = (self.replay.ptr-self.replay.size+torch.arange(self.replay.size, device=storage_device)) % self.replay.config.steps
            maxima = self.replay.data["episode_id"][rows][:, storage_ids].amax(0).to(ids.device)
            self.episode_ids[ids] = torch.maximum(self.episode_ids[ids], maxima)
            self.replay.data["continuation"][(self.replay.ptr-1) % self.replay.config.steps, storage_ids] = False
        self.episode_ids[ids] += 1

    @torch.no_grad()
    def collect(self, action: torch.Tensor, residual: torch.Tensor):
        before = self.adapter.read()
        context, memory = self.adapter.layout.pack(before.fields)
        self.adapter.prepare_action(residual)
        self.adapter.capture = None
        output = self.step(action)
        if self.adapter.capture is None:
            raise RuntimeError("No pre-reset transition captured: install adapter before collection")
        after, reward, terminated, timeout, components = self.adapter.capture
        # PaperBaseline1 evaluates rewards BEFORE command_manager.compute.
        # Reference/context must therefore equal action-time references, not
        # the post-step observation's advanced reference or a reset motion.
        valid_rows = before.valid & after.valid
        for name in CONTEXT_FIELDS:
            if not torch.equal(before.fields[name][valid_rows], after.fields[name][valid_rows]):
                raise RuntimeError(f"Reward conditioning changed during physics step: {name}")
        if not torch.allclose(reward, output[1], atol=1e-6, rtol=1e-5):
            raise RuntimeError("Captured reward differs from returned raw environment reward")
        if not torch.equal(terminated, output[2]) or not torch.equal(timeout, output[3]):
            raise RuntimeError("Raw step flags differ from captured flags")
        ended = terminated | timeout
        self.adapter.clear_ended(ended)
        following = self.adapter.read()
        # An interval push occurs AFTER reward in IsaacLab. Its jump must not
        # silently become unmodelled dynamics between adjacent replay steps.
        continuous = torch.isclose(after.state, following.state, atol=1e-6, rtol=1e-5).all(-1) & ~ended
        _, terminal_memory = self.adapter.layout.pack(after.fields)
        _, following_memory = self.adapter.layout.pack(following.fields)
        # Commands advance after reward. For continuing rows the next WM state
        # must include observations at that advanced reference (not old path
        # heights); terminal/intervened rows retain the true captured endpoint.
        next_memory = torch.where(continuous[:, None], following_memory, terminal_memory)
        transition = {
            "state": before.state, "next_state": after.state,
            "height": before.height, "next_height": after.height,
            "context": context, "memory": memory, "next_memory": next_memory,
            # previous_action at post-reward capture is the CURRENT action
            # after environment processing/clipping, rather than attempted input.
            "action": after.fields["previous_action"], "control": residual.detach().clone(),
            "reward": reward, "reward_components": components,
            "terminated": terminated, "episode_end": ended, "valid": before.valid & after.valid,
            "episode_id": self.episode_ids.clone(),
            "episode_step": before.fields["episode_clock"][:, 0].long(),
            "continuation": continuous,
        }
        self.replay.add(transition, schema_id=self.adapter.schema_id)
        self.last_continuation = continuous.clone()
        self.episode_ids.add_((~continuous).long())
        return output
