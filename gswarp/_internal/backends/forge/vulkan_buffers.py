"""Keep intermediate kernel outputs in device-local Vulkan storage until Torch needs them."""

import os
from functools import lru_cache

import torch
from taichi_forge._lib import core

from ...methods.results import RenderStageResult
from .runtime import _cpu, _submit_borrowed, active_arch, launch, launch_batch, ti


def use_device_outputs(device):
    if device.type != "cpu" or active_arch() != ti.vulkan:
        return False
    mode = io_mode()
    if mode not in ("external", "device", "resident"):
        raise ValueError("GSWARP_FORGE_VULKAN_IO must be auto, external, device or resident")
    return mode != "external"


def io_mode():
    mode = os.environ.get("GSWARP_FORGE_VULKAN_IO", "auto")
    return "resident" if mode == "auto" else mode


class DeviceOutputs:
    """A single submission chain. Only its own fresh Torch destinations can be rebound."""

    def __init__(self, parent=None):
        self.program = ti.lang.impl.get_runtime().prog
        self.storage = {}
        self.parent = parent

    def launch(self, kernel, args, outputs, zero=()):
        params = kernel._primal.arguments
        for i in output_indices(kernel, outputs):
            tensor = args[i]
            if tensor.device != _cpu or not tensor.is_contiguous() or not tensor.numel():
                raise ValueError("Vulkan outputs require nonempty contiguous CPU tensors")
            ptr = tensor.data_ptr()
            if ptr in self.storage:
                continue
            annotation = params[i].annotation
            dtype = annotation.dtype
            if dtype is None:
                dtype = {torch.int32: ti.i32, torch.int64: ti.i64}[tensor.dtype]
            array = self.program.create_ndarray(
                getattr(dtype, "tensor_type", dtype), tensor.shape[:annotation.ndim],
                core.Layout.AOS, False, core.DebugInfo(),
            )
            self.storage[ptr] = tensor, array
            if params[i].name in zero:
                # Forge records a Vulkan buffer fill and a buffer barrier on the compute queue.
                self.program.fill_int(array, 0)
        args = tuple(t.contiguous() if isinstance(t, torch.Tensor) else t for t in args)
        storage = self.bindings()
        bindings = {i: storage[t.data_ptr()][1] for i, t in enumerate(args)
                    if isinstance(t, torch.Tensor) and t.numel() and t.data_ptr() in storage}
        _submit_borrowed(kernel, args, _cpu, bindings)

    def bindings(self):
        return self.storage if self.parent is None else self.parent.bindings() | self.storage

    def readback(self, tensors):
        arrays, hosts = [], []
        storage = self.bindings()
        for t in tensors:
            entry = storage.get(t.data_ptr())
            if entry is not None:
                arrays.append(entry[1])
                hosts.append(t.detach().numpy())
        if arrays:
            self.program.copy_ndarrays_to_host(arrays, hosts)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def discard(self, tensor):
        entry = self.storage.pop(tensor.data_ptr(), None)
        if entry is not None:
            self.program.delete_ndarray(entry[1])

    def close(self):
        for _, array in self.storage.values():
            self.program.delete_ndarray(array)
        self.storage.clear()


class VulkanRasterCheckpoint(DeviceOutputs):
    """One forward's allocations. Materialize only on observation or runtime reset."""

    @classmethod
    def for_device(cls, device):
        if device.type != "cpu" or io_mode() != "resident" or active_arch() != ti.vulkan:
            return None
        hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
        keep_graph = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)
        if hooks is None or keep_graph is None:
            return None
        try:
            active_hooks = hooks(True)
        except TypeError:  # Older Torch versions expose a different hook query.
            return None
        if active_hooks is not None:
            return None
        return cls()

    def __init__(self):
        super().__init__()
        ti.lang.impl.get_runtime().register_runtime_object(self)
        self.raster_args = ()
        self.projection = None
        self.projection_args = ()
        self.device_lost = False

    def retain_for_backward(self, tensors):
        """Give private adjoint inputs their own lifetime, without copying them."""
        owner = VulkanRasterCheckpoint()
        for t in tensors:
            ptr = t.data_ptr()
            if ptr in self.storage:
                owner.storage[ptr] = self.storage.pop(ptr)
        self.parent = owner

    def bindings(self):
        if self.device_lost:
            raise RuntimeError("Vulkan device lost while the raster checkpoint was live")
        bindings = super().bindings()
        return self.projection.bindings() | bindings if self.projection is not None else bindings

    def materialize(self, tensors):
        # Drop native copies once host tensors become observable and mutable.
        if self.device_lost:
            raise RuntimeError("Vulkan device lost while the raster checkpoint was live")
        self.readback(tensors)
        for t in tensors:
            self.discard(t)

    def _invalidate_runtime(self):
        # Forge calls this before finalizing the Program. A delayed backward can
        # then consume the CPU checkpoint on a freshly initialized runtime.
        if self.storage and self.program._runtime_has_fatal_fault():
            # Program finalization owns the allocations on a failed device.
            self.device_lost = True
            self.storage.clear()
        else:
            self.materialize([t for t, _ in self.storage.values()])
        self.program = None

    def __del__(self):
        self.close()


class ResidentBins:
    def __init__(self, nx, ny, ids, ranges, count, checkpoint):
        self.grid_x, self.grid_y, self.num_rendered = nx, ny, count
        self.kernel_args = ranges, ids
        self.checkpoint = checkpoint

    @property
    def ranges(self):
        self.checkpoint.materialize(self.kernel_args)
        return self.kernel_args[0]

    @property
    def point_list(self):
        self.checkpoint.materialize(self.kernel_args)
        return self.kernel_args[1]


class DeviceCountBins(ResidentBins):
    """Per-view outputs. The exact count joins the first host observation."""

    def __init__(self, nx, ny, ids, ranges, total, checkpoint, retry):
        self.grid_x, self.grid_y = nx, ny
        self.kernel_args = ranges, ids
        self.total = total
        self.checkpoint = checkpoint
        self._count = None
        self._retry = retry
        self.replacement = None

    def resolve(self, *, observed=False):
        if self._count is None:
            if observed:
                self.checkpoint.discard(self.total)
            else:
                self.checkpoint.materialize((self.total,))
            count = int(self.total[0])
            if count > 2**31 - 1:
                raise OverflowError("tile pair count exceeds int32 indexing")
            if count > self.kernel_args[1].numel():
                self.replacement = self._retry()
                count = self.replacement.num_rendered
            self._count = count
            self._retry = None
        return self.replacement

    @property
    def num_rendered(self):
        self.resolve()
        return self._count

    @property
    def point_list(self):
        replacement = self.resolve()
        if replacement is not None:
            return replacement.point_list
        return super().point_list[:self._count]

    @property
    def ranges(self):
        replacement = self.resolve()
        return replacement.ranges if replacement is not None else super().ranges


class ResidentRenderResult(RenderStageResult):
    def __init__(self, color, depth, alpha, aux, checkpoint):
        self.color, self.depth, self.alpha, self.aux = color, depth, alpha, aux
        self.checkpoint = checkpoint

    @property
    def n_contrib(self):
        last = self.checkpoint.raster_args[2]
        self.checkpoint.materialize((last,))
        return last

    @property
    def backward_interop(self):
        transmittance = self.checkpoint.raster_args[3]
        self.checkpoint.materialize((transmittance,))
        return transmittance


@lru_cache(maxsize=32)
def output_indices(kernel, names):
    indices = {param.name: i for i, param in enumerate(kernel._primal.arguments)}
    return tuple(indices[name] for name in names)


def publish(kernel, *args, outputs, zero=(), retain=(), preserve=()):
    tensors = [args[i] for i in output_indices(kernel, outputs)]
    if not use_device_outputs(tensors[0].device):
        if zero and tensors[0].is_cuda and active_arch() == ti.vulkan:
            zeroed = tuple(args[i] for i in output_indices(kernel, zero))
            launch_batch(((kernel, args, outputs + preserve, zero + preserve),), zeroed=zeroed)
        else:
            launch(kernel, *args, outputs=outputs + preserve, preserve=zero + preserve)
        return
    if retain:
        checkpoint = VulkanRasterCheckpoint.for_device(tensors[0].device)
        if checkpoint is not None:
            checkpoint.launch(kernel, args, outputs, zero)
            checkpoint.materialize([t for name, t in zip(outputs, tensors) if name not in retain])
            return checkpoint
    with DeviceOutputs() as batch:
        batch.launch(kernel, args, outputs, zero)
        batch.readback(tensors)
