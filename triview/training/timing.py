"""Stream timings in seconds. Resolve once, after the iteration's final optimizer."""
from time import perf_counter

import torch


class StepTimer:
    def __init__(self, device):
        self.device = torch.device(device)
        self.events = []
        self.mark()

    def mark(self, name=None):
        if self.device.type == "cuda":
            stamp = torch.cuda.Event(enable_timing=True)
            stamp.record(torch.cuda.current_stream(self.device))
        else:
            stamp = perf_counter()
        self.events.append((name, stamp))

    def seconds(self):
        cuda = self.device.type == "cuda"
        if cuda:
            self.events[-1][1].synchronize()
        totals = {}
        previous = self.events[0][1]
        for name, stamp in self.events[1:]:
            if name:
                elapsed = previous.elapsed_time(stamp) / 1000 if cuda else stamp - previous
                totals["time/" + name] = totals.get("time/" + name, 0.) + elapsed
            previous = stamp
        return totals
