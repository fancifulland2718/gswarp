"""Stream-ordered Torch CUDA access to Vulkan scratch shared across a launch batch."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from weakref import WeakKeyDictionary, ref

import torch

from .runtime import ti


class SavedRead:
    """Identify a read-only staging copy belonging to one autograd forward."""

    def __init__(self, tensor):
        self.source = ref(tensor)
        self.version = tensor._version

    @classmethod
    def for_tensor(cls, tensor):
        if not tensor.is_contiguous() or tensor.is_inference():
            return None
        hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
        if hooks is None:
            return None
        try:
            if hooks(True) is not None:
                return None
        except TypeError:
            return None
        return cls(tensor)

    def matches(self, tensor):
        return self.source() is tensor and self.version == tensor._version


class _Pool:
    """Only idle buffers are cached. Active work may exceed the retention budget."""

    def __init__(self, device, prefix_view):
        self.device = device
        self.idle = OrderedDict()
        self.bytes = 0
        self.views = WeakKeyDictionary()
        self.saved_reads = WeakKeyDictionary()
        self.view = prefix_view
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

    def allocation_shape(self, shape, size):
        # Only round the leading (point / pair) extent. A compact prefix then
        # preserves every stride and the kernel still sees the exact dimensions.
        if self.view is None or not shape or shape[0] < 65536:
            return shape
        n = shape[0]
        quantum = 1 << (n.bit_length() - 5)
        capacity = (n + quantum - 1) // quantum * quantum
        if capacity * (size // n) > 0x7fffffff:
            return shape
        return (capacity, *shape[1:])

    def binding(self, owner, shape):
        if owner.ndarray.shape == shape:
            return owner.ndarray
        cached = self.views.get(owner)
        if cached is None or cached.shape != shape:
            slices = (slice(shape[0]),) + (slice(None),) * (len(shape) - 1)
            cached = self.view(owner.ndarray, slices=slices)
            self.views[owner] = cached
        return cached

    def lease_tensor(self, tensor, dtype, shape, counts, leases):
        size = tensor.nbytes
        physical = self.allocation_shape(shape, size)
        bucket = (str(dtype), physical)
        slot = bucket, counts[bucket]
        counts[bucket] += 1
        if physical != shape:
            size = size // shape[0] * physical[0]
        owner = self.take(slot, dtype, physical, size)
        leases[slot] = owner, size
        # Every checkout invalidates the previous identity, including read_inputs
        # which overwrites the shared allocation before handing it to Vulkan.
        previous = self.saved_reads.pop(owner, None) if self.saved_reads else None
        return _Binding(tensor, owner, self.binding(owner, shape), previous)

    @contextmanager
    def read_inputs(self, inputs):
        leases, counts = {}, Counter()
        try:
            rows = [self.lease_tensor(t.contiguous(), dtype, (len(t),), counts, leases)
                    for t, dtype in inputs]
            _transfer(rows, torch.cuda.current_stream(self.device), True)
            yield [row.native for row in rows]
        finally:
            self.release(leases)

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
        self.saved_reads.clear()
        self.views.clear()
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
        prefix_view = getattr(getattr(ti, "experimental", None), "ndarray_view", None)
        try:
            with interop.TorchVulkanBuffer(ti.i32, (2,), device=device) as probe:
                if prefix_view is not None:
                    try:
                        prefix_view(probe.ndarray, slices=slice(1))
                    except (RuntimeError, ValueError):
                        prefix_view = None
                with interop.torch_access((probe,), torch.cuda.current_stream(device)):
                    pass
        except (RuntimeError, ValueError):
            return None
        return _Pool(device, prefix_view)
    return None


@dataclass
class _Binding:
    tensor: torch.Tensor
    owner: object
    native: object
    previous: SavedRead | None = None
    upload: bool = False
    written: bool = False


def _transfer(rows, stream, upload):
    if rows:
        with torch.no_grad(), ti.interop.torch_access([row.owner for row in rows], stream) as views:
            for row, view in zip(rows, views):
                if view.shape != row.tensor.shape:
                    view = view[:row.tensor.shape[0]]
                dst, src = (view, row.tensor) if upload else (row.tensor, view)
                dst.copy_(src, non_blocking=True)


def submit_batch(commands, device, submit, results, zeroed, saved_read=None):
    """Keep intermediate writes in Vulkan until the last command has consumed them."""
    pool = available_pool(ti.lang.impl.runtime_generation(), device)
    if pool is None:
        raise RuntimeError("Torch CUDA and the active Vulkan device cannot share storage")
    rows, leases, launches = {}, {}, []
    counts = Counter()
    saved_tensor, token = saved_read or (None, None)
    retained = None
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
                    rows[alias] = pool.lease_tensor(arg, dtype, shape, counts, leases)
                row = rows[alias]
                if arg is saved_tensor:
                    retained = row
                writing = param.name in outputs
                if not row.written and (not writing or param.name in preserve):
                    row.upload = True
                if writing:
                    writes.append(row)
                native[i] = getattr(row.native, "arr", row.native)
            for row in writes:
                row.written = True
            launches.append((kernel, args, native))
        # A fresh zero accumulator can be initialized on the Vulkan queue.
        # Keep ordinary read/modify/write arguments on the upload path.
        zeros = {t.data_ptr() for t in zeroed}
        inputs = []
        for (ptr, _), row in rows.items():
            if row.upload:
                if row is retained and not row.written and row.previous is token:
                    continue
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
        if retained is not None and not retained.written:
            pool.saved_reads[retained.owner] = token
    finally:
        pool.release(leases)
