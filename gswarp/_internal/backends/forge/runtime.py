"""Bind Torch storage to the selected Forge device and order CUDA streams."""

import os
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from threading import RLock
from uuid import UUID

import torch

from ...api.execution_options import ExecutionTarget
from ..dsl import requested_arch

try:
    import taichi_forge as ti
except ModuleNotFoundError as exc:
    if exc.name != "taichi_forge":
        raise
    raise ImportError("Install gswarp[forge] to use GSWARP_DSL=forge") from exc

_lock = RLock()
_cpu = torch.device("cpu")
_arches = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan}
_arch_names = {arch: name for name, arch in _arches.items()}
# Kernel.reset() replaces compiled_kernels. Keep only Python lookup keys across
# calls, never native contexts, tensor pointers, or execution handles.
_layouts = {}
_last_transport = None


def active_arch():
    return ti.lang.impl.get_runtime().prog.config().arch


def select_execution_arch(device):
    name = requested_arch("forge")
    if name is None:
        prog = ti.lang.impl.get_runtime().prog
        if prog is None:
            name = device.type
        else:
            name = _arch_names.get(prog.config().arch, "")
    name = name.strip().lower()
    if name not in _arches:
        raise ValueError("Forge execution requires cpu, cuda or vulkan")
    return name


@lru_cache(maxsize=1)
def _cuda_storage_device(generation):
    # Resolve once per Forge runtime. Torch ordinals are process-local.
    count = torch.cuda.device_count()
    uuid_query = getattr(getattr(ti, "interop", None), "current_cuda_device_uuid", None)
    if uuid_query is None:
        if count == 1:
            return torch.device("cuda", 0)
        raise RuntimeError("Matching multiple CUDA devices requires the Forge device UUID")
    target = UUID(bytes=uuid_query())
    for index in range(count):
        identity = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        if identity is None and count == 1:
            # Older Torch versions omit the UUID. Only one ordinal is shared.
            return torch.device("cuda", index)
        if identity is not None and UUID(str(identity)) == target:
            return torch.device("cuda", index)
    raise RuntimeError(f"Torch cannot identify Forge CUDA device {target}")


def _ensure_arch(arch):
    if ti.lang.impl.get_runtime().prog is None:
        if arch == ti.cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Forge eager execution does not support CUDA Graph capture")
        ti.init(arch=arch, enable_fallback=False)
    if active_arch() != arch:
        raise RuntimeError("The active Forge runtime uses a different architecture; select one per process")


def _storage_device(arch, source, *, auto_share=True):
    generation = ti.lang.impl.runtime_generation()
    if arch == ti.cuda:
        return _cuda_storage_device(generation)
    if arch == ti.vulkan and source.type == "cuda" and auto_share:
        from .shared_storage import available_pool

        device = source if source.index is not None else torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Forge eager execution does not support CUDA Graph capture")
        if available_pool(generation, device) is not None:
            return device
    return _cpu


def last_transport():
    if _last_transport and _last_transport[0] == ti.lang.impl.runtime_generation():
        return _last_transport[1]
    return None


def resolve_target(source):
    """Resolve the fixed Forge architecture and its directly bindable Torch storage."""
    global _last_transport
    with _lock:
        name = select_execution_arch(source)
        arch = _arches[name]
        _ensure_arch(arch)
        device = _storage_device(arch, source, auto_share=os.getenv("GSWARP_FORGE_VULKAN_IO", "auto") == "auto")
        if arch == ti.vulkan:
            transport = "vulkan_shared" if device.type == "cuda" else "vulkan_host"
        else:
            transport = "cuda_pointer" if arch == ti.cuda else "cpu"
        _last_transport = ti.lang.impl.runtime_generation(), transport
        return ExecutionTarget(name, device)


def bind_target(target):
    return execution_context(target.device, execution_arch=target.arch)


@contextmanager
def execution_context(device, *, execution_arch=None):
    with _lock:
        name = execution_arch if execution_arch is not None else select_execution_arch(device)
        arch = _arches[name]
        _ensure_arch(arch)
        required = _storage_device(arch, device)
        if device != required:
            raise ValueError(
                f"Cannot bind {device} storage directly to Forge {name}; expected {required} at kernel submission"
            )
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Forge eager execution does not support CUDA Graph capture")
            yield name


def launch(kernel, *args, outputs=None, preserve=(), saved_read=None):
    launch_batch(((kernel, args, outputs, preserve),), saved_read=saved_read)


def launch_batch(commands, results=None, *, zeroed=(), saved_read=None, consume=None):
    """Submit dependent kernels together, with one handoff on a non-default stream."""
    bound = [(kernel, tuple(a.contiguous() if isinstance(a, torch.Tensor) else a for a in args), outputs, keep)
             for kernel, args, outputs, keep in commands]
    arch = active_arch()
    if arch == ti.vulkan:
        device = next((a.device for _, args, _, _ in bound for a in args
                       if isinstance(a, torch.Tensor) and a.is_cuda), None)
        if device is not None:
            from .shared_storage import submit_batch

            with _lock:
                submit_batch(bound, device, _submit_borrowed, results, zeroed, saved_read, consume=consume)
            return
    if consume is not None:
        raise ValueError("A native batch consumer requires shared Vulkan storage")
    device = _cuda_storage_device(ti.lang.impl.runtime_generation()) if arch == ti.cuda else _cpu
    caller = torch.cuda.current_stream(device) if arch == ti.cuda else None
    if caller is None or caller.cuda_stream == 0:
        for kernel, args, _, _ in bound:
            _submit_borrowed(kernel, args, device)
        return
    default = torch.cuda.default_stream(device)
    default.wait_stream(caller)
    try:
        for kernel, args, _, _ in bound:
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    arg.record_stream(default)
            _submit_borrowed(kernel, args, device)
    finally:
        caller.wait_stream(default)


def _submit_borrowed(kernel, args, device, native_bindings=None):
    """Bind borrowed Torch buffers and Forge-owned ndarrays in the same launch.

    These void kernels reuse their argument layout and borrow dense tensors.
    When the caller uses a non-default CUDA stream, launch() orders the two
    streams and records borrowed storage with the Torch allocator.
    """
    primal = kernel._primal
    if len(args) != len(primal.arguments):
        raise TypeError(f"{len(primal.arguments)} arguments needed, got {len(args)}")
    layout = _layouts.get(primal)
    if layout is None or layout[0] is not primal.mapper:
        arrays, scalars, templates = [], [], []
        for i, param in enumerate(primal.arguments):
            annotation = param.annotation
            slot = i - len(templates)
            if isinstance(annotation, ti.template):
                templates.append(i)
            elif isinstance(annotation, ti.types.ndarray):
                arrays.append((i, (slot,), annotation.ndim))
            else:
                scalars.append((i, (slot,), annotation))
        layout = primal.mapper, arrays, scalars, templates, {}
        _layouts[primal] = layout
    _, arrays, scalars, templates, keys = layout
    table = primal.compiled_kernels
    # Logical extents are dynamic. Rank, element axes, dtype and template
    # values determine specialization for our dense manual kernels.
    signature = tuple(args[i] for i in templates) + tuple(
        (args[i].dtype, len(args[i].shape), args[i].shape[ndim:]) for i, _, ndim in arrays
    )
    compiled = table.get(keys.get(signature))
    if compiled is None:
        # The Forge AST can retain its first specialization arguments for
        # replay. Supply metadata only for borrowed arrays, including exact
        # shape and strides, so the compiler never owns their storage.
        compile_args = list(args)
        for i, _, _ in arrays:
            arg = args[i]
            if isinstance(arg, torch.Tensor):
                compile_args[i] = torch.empty_strided(arg.shape, arg.stride(), dtype=arg.dtype, device="meta")
        key = primal.ensure_compiled(*compile_args)
        keys[signature] = key
        compiled = primal.compiled_kernels[key]
    context = compiled.make_launch_context()
    for i, slot, ndim in arrays:
        arg = args[i]
        if native_bindings and i in native_bindings:
            binding = native_bindings[i]
            if getattr(binding, "_is_dense_ndarray_view", False):
                context.set_arg_runtime_storage(slot, binding.runtime_argument)
            else:
                context.set_arg_ndarray(slot, getattr(binding, "arr", binding))
            continue
        if not isinstance(arg, torch.Tensor):
            context.set_arg_ndarray(slot, arg.arr)
            continue
        if arg.device != device:
            raise ValueError(f"all Forge NDArray arguments must be on {device}")
        context.set_arg_external_array_with_shape(
            slot, arg.data_ptr(), arg.nbytes, arg.shape[:ndim], 0
        )
    for i, slot, dtype in scalars:
        if dtype == ti.f32:
            context.set_arg_float(slot, float(args[i]))
        elif dtype == ti.i32:
            context.set_arg_int(slot, int(args[i]))
        else:
            raise TypeError(f"Unsupported Forge scalar type {dtype}")
    prog = ti.lang.impl.get_runtime().prog
    prog.compile_and_launch_kernel(prog.config(), prog.get_device_caps(), compiled, context)
