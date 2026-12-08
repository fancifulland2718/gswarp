"""Reusable pinned snapshots of two CUDA counts, observed after independent work."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _slots(device, stream):
    return [], []


class CountSnapshot:
    def __init__(self, counts):
        self._slot = None
        self._recorded = False
        self._result = None
        self._source = counts
        stream = torch.cuda.current_stream(counts.device)
        self._free, self._pending = _slots(counts.device.index, stream.cuda_stream)
        for index in range(len(self._pending) - 1, -1, -1):
            entry = self._pending[index]
            if entry[1].query():
                self._pending.pop(index)
                if len(self._free) < 2:
                    self._free.append(entry[:2])
        if self._free:
            self._slot = self._free.pop()
        else:
            self._slot = (torch.empty(2, dtype=torch.int64, pin_memory=True), torch.cuda.Event())
        host, ready = self._slot
        host.copy_(counts, non_blocking=True)
        ready.record(stream)
        self._recorded = True

    def wait(self):
        if self._result is None:
            host, ready = self._slot
            ready.synchronize()
            self._result = tuple(host.tolist())
            if len(self._free) < 2:
                self._free.append(self._slot)
            self._slot = self._source = None
        return self._result

    def __del__(self):
        if self._slot is not None and self._recorded:
            # Failed feature work must not recycle a destination still being
            # written. Reclaim abandoned tickets on a later acquisition, without
            # a blocking destructor or a per-step completion query.
            self._pending.append((*self._slot, self._source))
            self._slot = self._source = None
