"""Torch-visible buffers and stream ordering for fixed-topology Forge RGB batches."""

from contextlib import contextmanager, nullcontext

import torch

from .runtime import _cuda_storage_device, ti


class VulkanBuffers:
    def __init__(self):
        caps = ti.interop.capabilities().get("providers", {}).get("torch_vulkan", {})
        if not (caps.get("candidate") and caps.get("grouped_access")):
            raise RuntimeError("Vulkan CUDA external memory and grouped semaphore handoffs are required")

    def buffer(self, owners, dtype, shape, device):
        return owners.enter_context(ti.interop.TorchVulkanBuffer(dtype, shape, device=device))

    def access(self, buffers, stream):
        return ti.interop.torch_access(buffers, stream)

    def count(self):
        return ti.ndarray(ti.i64, 1)

    def snapshot(self, sources):
        return ti.interop.readback_batch(sources)

    def submission(self, device, inputs=()):
        return nullcontext()


class _CudaBuffer:
    def __init__(self, dtype, shape, device):
        shape = (shape,) if isinstance(shape, int) else shape
        if dtype != ti.f32:
            shape = (*shape, dtype.n)
        self.ndarray = torch.empty(shape, dtype=torch.float32, device=device)


class _CountSnapshot:
    def __init__(self, sources, host, ready):
        count = len(sources)
        self.values = host[:count]
        self.values.copy_(torch.cat(sources), non_blocking=True)
        ready.record(torch.cuda.current_stream(sources[0].device))
        self.ready = ready

    def wait(self):
        self.ready.synchronize()
        return self.values.split(1)


class CudaBuffers:
    def __init__(self):
        self.device = _cuda_storage_device(ti.lang.impl.runtime_generation())
        self.host_counts = self.ready = None

    def buffer(self, owners, dtype, shape, device):
        return _CudaBuffer(dtype, shape, device)

    def access(self, buffers, stream):
        return nullcontext(tuple(b.ndarray for b in buffers))

    def count(self):
        return torch.empty(1, dtype=torch.int64, device=self.device)

    def snapshot(self, sources):
        # The batch consumes this ticket before issuing another snapshot.
        if self.host_counts is None or len(self.host_counts) < len(sources):
            self.host_counts = torch.empty(len(sources), dtype=torch.int64, pin_memory=True)
            self.ready = torch.cuda.Event()
        return _CountSnapshot(sources, self.host_counts, self.ready)

    @contextmanager
    def submission(self, device, inputs=()):
        if device != self.device:
            raise ValueError(f"Forge CUDA is running on {self.device}, received tensors on {device}")
        caller = torch.cuda.current_stream(device)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("RGB training requires an eager CUDA stream")
        if caller.cuda_stream == 0:
            yield
            return
        # The Forge kernels, sort and scan all use the default stream. Hand off
        # once around the whole batch, including Torch's loss and gradient work.
        default = torch.cuda.default_stream(device)
        default.wait_stream(caller)
        for value in inputs:
            if value is not None:
                value.record_stream(default)
        try:
            with torch.cuda.stream(default):
                yield caller
        finally:
            caller.wait_stream(default)
