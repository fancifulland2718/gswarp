"""Stream-ordered Torch CUDA access to Vulkan scratch shared across a launch batch."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch

from .runtime import ti


class _Pool:
    """Only idle buffers are cached. Active work may exceed the retention budget."""

    def __init__(self, device):
        self.device = device
        self.idle = OrderedDict()
        self.bytes = 0
        self.budget = 2 * 1024**3
        ti.lang.impl.get_runtime().register_runtime_object(self)

    def trim(self, limit):
        while self.idle and self.bytes > limit:
            _, (owner, size) = self.idle.popitem(last=False)
            self.bytes -= size
            owner.close()

    def take(self, key, dtype, shape, size):
        if key in self.idle:
            owner, size = self.idle.pop(key)
            self.bytes -= size
            return owner
        self.trim(self.budget - size)
        return ti.interop.TorchVulkanBuffer(dtype, shape, device=self.device)

    def release(self, leases):
        for key, (owner, size) in leases.items():
            if key in self.idle:
                owner.close()
                continue
            self.idle[key] = owner, size
            self.bytes += size
        self.trim(self.budget)

    @contextmanager
    def temporary_f32(self, shape):
        size = prod(shape) * 4
        key = ("temporary_f32", shape)
        owner = self.take(key, ti.f32, shape, size)
        try:
            yield owner
        finally:
            self.release({key: (owner, size)})

    def _invalidate_runtime(self):
        self.trim(0)


@lru_cache(maxsize=1)
def available_pool(generation, device):
    interop = getattr(ti, "interop", None)
    if interop is None or not hasattr(interop, "TorchVulkanBuffer"):
        return None
    provider = interop.capabilities().get("providers", {}).get("torch_vulkan", {})
    if provider.get("candidate") and provider.get("grouped_access"):
        # Opening checks the physical UUID, CUDA context and exportable handles.
        # Exercise the actual semaphore handoff before selecting this transport.
        try:
            with interop.TorchVulkanBuffer(ti.i32, (1,), device=device) as probe:
                with interop.torch_access((probe,), torch.cuda.current_stream(device)):
                    pass
        except (RuntimeError, ValueError):
            return None
        return _Pool(device)
    return None


@dataclass
class _Binding:
    tensor: torch.Tensor
    owner: object
    upload: bool = False
    written: bool = False


def _transfer(rows, stream, upload):
    if rows:
        with torch.no_grad(), ti.interop.torch_access([row.owner for row in rows], stream) as views:
            for row, view in zip(rows, views):
                dst, src = (view, row.tensor) if upload else (row.tensor, view)
                dst.copy_(src, non_blocking=True)


def submit_batch(commands, device, submit, results, zeroed):
    """Keep intermediate writes in Vulkan until the last command has consumed them."""
    pool = available_pool(ti.lang.impl.runtime_generation(), device)
    if pool is None:
        raise RuntimeError("Torch CUDA and the active Vulkan device cannot share storage")
    rows, leases, launches = {}, {}, []
    counts = Counter()
    stream = torch.cuda.current_stream(device)
    try:
        for kernel, args, outputs, preserve in commands:
            if outputs is None:
                raise ValueError(f"Declare the Torch outputs of {kernel.__name__} for Vulkan sharing")
            native, writes = {}, []
            for i, (arg, param) in enumerate(zip(args, kernel._primal.arguments)):
                if not isinstance(arg, torch.Tensor) or not arg.numel():
                    continue
                if arg.device != device:
                    raise ValueError(f"Expected a tensor on {device}, received {arg.device}")
                annotation = param.annotation
                dtype = annotation.dtype
                if dtype is None:
                    dtype = {torch.int32: ti.i32, torch.uint32: ti.u32, torch.int64: ti.i64}[arg.dtype]
                shape = tuple(arg.shape[:annotation.ndim])
                layout = (str(dtype), shape)
                alias = (arg.data_ptr(), layout)
                if alias not in rows:
                    slot = (layout, counts[layout])
                    counts[layout] += 1
                    owner = pool.take(slot, dtype, shape, arg.nbytes)
                    leases[slot] = owner, arg.nbytes
                    rows[alias] = _Binding(arg, owner)
                row = rows[alias]
                writing = param.name in outputs
                if not row.written and (not writing or param.name in preserve):
                    row.upload = True
                if writing:
                    writes.append(row)
                native[i] = row.owner.ndarray.arr
            for row in writes:
                row.written = True
            launches.append((kernel, args, native))
        # A fresh zero accumulator can be initialized on the Vulkan queue.
        # Keep ordinary read/modify/write arguments on the upload path.
        zeros = {t.data_ptr() for t in zeroed}
        inputs = []
        for (ptr, _), row in rows.items():
            if row.upload:
                if ptr in zeros:
                    ti.lang.impl.get_runtime().prog.fill_int(row.owner.ndarray.arr, 0)
                else:
                    inputs.append(row)
        _transfer(inputs, stream, True)
        for kernel, args, native in launches:
            submit(kernel, args, device, native)
        wanted = None if results is None else {t.data_ptr() for t in results}
        _transfer([row for (ptr, _), row in rows.items() if row.written and (wanted is None or ptr in wanted)],
                  stream, False)
    finally:
        pool.release(leases)
