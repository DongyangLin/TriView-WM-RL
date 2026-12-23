"""Measure device-wide headroom outside graph capture, before Newton needs it."""

import torch

GIB = 1 << 30


class DeviceMemory:
    def __init__(self, device, headroom=2 * GIB):
        self.device = torch.device(device)
        self.headroom = headroom
        self.pinned = 0
        self.metrics = {}

    def sample(self, stage, *, boundary=False, guard=False):
        free, total = torch.cuda.mem_get_info(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        slack = reserved - allocated
        # Not all allocator slack can be released: graph pools and split blocks
        # can pin segments. Measure the actual release and avoid repeated trims.
        if boundary or (guard and free < self.headroom and slack > self.pinned + GIB // 4):
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
            previous = reserved
            reserved = torch.cuda.memory_reserved(self.device)
            self.pinned = reserved - allocated
            free, _ = torch.cuda.mem_get_info(self.device)
            self.metrics["memory/trim_count"] = self.metrics.get("memory/trim_count", 0) + 1
            self.metrics["memory/released_gib"] = (
                self.metrics.get("memory/released_gib", 0.0) + (previous - reserved) / GIB
            )
        self.metrics[f"memory/{stage}_free_gib"] = free / GIB
        self.metrics[f"memory/{stage}_allocated_gib"] = allocated / GIB
        self.metrics.update(
            {
                "memory/device_free_gib": free / GIB,
                "memory/torch_allocated_gib": allocated / GIB,
                "memory/torch_reserved_gib": reserved / GIB,
                "memory/torch_unused_gib": (reserved - allocated) / GIB,
                "memory/non_torch_used_gib": (total - free - reserved) / GIB,
            }
        )
        return free

    def drain(self):
        metrics, self.metrics = self.metrics, {}
        metrics.setdefault("memory/trim_count", 0)
        metrics.setdefault("memory/released_gib", 0.0)
        return metrics
