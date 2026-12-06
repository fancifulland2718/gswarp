"""Bind Torch storage to the selected Forge device and order CUDA streams."""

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


def resolve_target(source):
    """Resolve the fixed Forge architecture and its directly bindable Torch storage."""
    with _lock:
        name = select_execution_arch(source)
        arch = _arches[name]
        _ensure_arch(arch)
        device = _cuda_storage_device(ti.lang.impl.runtime_generation()) if arch == ti.cuda else _cpu
        return ExecutionTarget(name, device)


def bind_target(target):
    return execution_context(target.device, execution_arch=target.arch)


@contextmanager
def execution_context(device, *, execution_arch=None):
    with _lock:
        name = execution_arch if execution_arch is not None else select_execution_arch(device)
        arch = _arches[name]
        _ensure_arch(arch)
        required = _cuda_storage_device(ti.lang.impl.runtime_generation()) if arch == ti.cuda else _cpu
        if device != required:
            raise ValueError(
                f"Cannot bind {device} storage directly to Forge {name}; expected {required} at kernel submission"
            )
        with torch.cuda.device(device) if arch == ti.cuda else nullcontext():
            if arch == ti.cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Forge eager execution does not support CUDA Graph capture")
            yield name


def launch(kernel, *args):
    bound = tuple(arg.contiguous() if isinstance(arg, torch.Tensor) else arg for arg in args)
    if active_arch() != ti.cuda:
        # CPU kernels borrow host storage. Vulkan stages external host arrays and
        # completes writeback before returning them to the Torch caller.
        _submit_borrowed(kernel, bound, _cpu)
        return
    device = _cuda_storage_device(ti.lang.impl.runtime_generation())
    caller = torch.cuda.current_stream(device)
    if caller.cuda_stream == 0:
        _submit_borrowed(kernel, bound, device)
        return
    default = torch.cuda.default_stream(device)
    default.wait_stream(caller)
    for arg in bound:
        if isinstance(arg, torch.Tensor):
            arg.record_stream(default)
    try:
        _submit_borrowed(kernel, bound, device)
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
        detached = tuple(arg.detach() if isinstance(arg, torch.Tensor) else arg for arg in args)
        key = primal.ensure_compiled(*detached)
        keys[signature] = key
        compiled = primal.compiled_kernels[key]
    context = compiled.make_launch_context()
    for i, slot, ndim in arrays:
        arg = args[i]
        if native_bindings and i in native_bindings:
            context.set_arg_ndarray(slot, native_bindings[i])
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
