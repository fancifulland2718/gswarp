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
    bound = tuple(
        arg.detach().contiguous() if isinstance(arg, torch.Tensor) else arg for arg in args
    )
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
    key = primal.ensure_compiled(*args)
    compiled = primal.compiled_kernels[key]
    context = compiled.make_launch_context()
    slot = 0
    for param, arg in zip(primal.arguments, args, strict=True):
        annotation = param.annotation
        if isinstance(annotation, ti.template):
            continue
        if isinstance(arg, torch.Tensor):
            if arg.device != torch.device("cuda", 0):
                raise ValueError("all Forge NDArray arguments must be on cuda:0")
            # ensure_compiled checked element shape and array rank. The vector
            # trailing axis is part of the ABI element type, not an array axis.
            context.set_arg_external_array_with_shape(
                (slot,), arg.data_ptr(), arg.nbytes, arg.shape[: annotation.ndim], 0
            )
        elif annotation == ti.f32:
            context.set_arg_float((slot,), float(arg))
        elif annotation == ti.i32:
            context.set_arg_int((slot,), int(arg))
        else:
            raise TypeError(f"Unsupported Forge launch argument {param.name!r}")
        slot += 1
    prog = ti.lang.impl.get_runtime().prog
    prog.compile_and_launch_kernel(prog.config(), prog.get_device_caps(), compiled, context)
