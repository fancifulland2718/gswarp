"""Keep intermediate kernel outputs in device-local Vulkan storage until Torch needs them."""

import os
from functools import lru_cache

import torch
from taichi_forge._lib import core

from .runtime import _cpu, _submit_borrowed, active_arch, launch, ti


def use_device_outputs(device):
    if device.type != "cpu" or active_arch() != ti.vulkan:
        return False
    mode = os.environ.get("GSWARP_FORGE_VULKAN_IO", "device")
    if mode not in ("external", "device"):
        raise ValueError("GSWARP_FORGE_VULKAN_IO must be external or device")
    return mode == "device"


class DeviceOutputs:
    """A single submission chain. Only its own fresh Torch destinations can be rebound."""

    def __init__(self):
        self.program = ti.lang.impl.get_runtime().prog
        self.storage = {}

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
        bindings = {
            i: self.storage[t.data_ptr()][1] for i, t in enumerate(args)
            if isinstance(t, torch.Tensor) and t.numel() and t.data_ptr() in self.storage
        }
        _submit_borrowed(kernel, args, _cpu, bindings)

    def readback(self, tensors):
        arrays, hosts = [], []
        for t in tensors:
            entry = self.storage.get(t.data_ptr())
            if entry is not None:
                arrays.append(entry[1])
                hosts.append(t.detach().numpy())
        if arrays:
            self.program.copy_ndarrays_to_host(arrays, hosts)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for _, array in self.storage.values():
            self.program.delete_ndarray(array)
        self.storage.clear()


@lru_cache(maxsize=32)
def output_indices(kernel, names):
    indices = {param.name: i for i, param in enumerate(kernel._primal.arguments)}
    return tuple(indices[name] for name in names)


def publish(kernel, *args, outputs, zero=()):
    tensors = [args[i] for i in output_indices(kernel, outputs)]
    if not use_device_outputs(tensors[0].device):
        launch(kernel, *args)
        return
    with DeviceOutputs() as batch:
        batch.launch(kernel, args, outputs, zero)
        batch.readback(tensors)
