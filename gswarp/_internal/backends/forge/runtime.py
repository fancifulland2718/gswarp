"""Submit one operation on the CUDA primary context's legacy default stream."""

from contextlib import contextmanager
from threading import RLock

import torch

try:
    import taichi_forge as ti
except ModuleNotFoundError as exc:
    if exc.name != "taichi_forge":
        raise
    raise ImportError("Install gswarp[forge] to use GSWARP_DSL=forge") from exc

_lock = RLock()
_device = torch.device("cuda", 0)
# Kernel.reset() replaces compiled_kernels. Keep only Python lookup keys across
# calls, never native contexts, tensor pointers, or execution handles.
_layouts = {}


@contextmanager
def execution_context(device):
    if device.type != "cuda" or device.index != 0:
        raise ValueError("Forge requires cuda:0 (select the physical GPU via CUDA_VISIBLE_DEVICES)")
    with _lock, torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Forge eager execution does not support CUDA Graph capture")
        runtime = ti.lang.impl.get_runtime()
        if runtime.prog is None:
            ti.init(arch=ti.cuda, enable_fallback=False)
        if ti.lang.impl.get_runtime().prog.config().arch != ti.cuda:
            raise RuntimeError("The existing Taichi-Forge runtime must use CUDA")
        yield


def launch(kernel, *args):
    # Stage layout conversions and allocate outputs on the Torch caller stream.
    bound = tuple(arg.contiguous() if isinstance(arg, torch.Tensor) else arg for arg in args)
    caller = torch.cuda.current_stream()
    if caller.cuda_stream == 0:
        _submit_borrowed(kernel, bound)
        return
    default = torch.cuda.default_stream()
    default.wait_stream(caller)
    for arg in bound:
        if isinstance(arg, torch.Tensor):
            arg.record_stream(default)
    try:
        _submit_borrowed(kernel, bound)
    finally:
        caller.wait_stream(default)


def _submit_borrowed(kernel, args):
    """Bind Torch allocations through Forge 0.7.1's external ndarray ABI.

    The eager managed DLPack route retires owners on Program synchronization.
    Our manual, void kernels only borrow dense arrays during this submission.
    Torch stream order and record_stream cover the allocation lifetime.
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
    # values determine specialization for our dense manual CUDA kernels.
    signature = tuple(args[i] for i in templates) + tuple(
        (args[i].dtype, args[i].ndim, args[i].shape[ndim:]) for i, _, ndim in arrays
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
        if arg.device != _device:
            raise ValueError("all Forge NDArray arguments must be on cuda:0")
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
