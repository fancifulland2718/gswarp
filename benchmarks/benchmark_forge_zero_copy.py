"""Compare staged and shared SH forward/backward consumed by Torch CUDA.

Run each arm in a fresh process. This isolates storage transport; it is not a
complete renderer or a training-quality benchmark. Initialization is excluded.
"""
import argparse
import hashlib
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import time

import torch
import taichi_forge as ti

from gswarp._internal.backends.forge import appearance, runtime, shared_storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("staged", "shared"))
    parser.add_argument("--points", type=int, default=1512714)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.with_name(args.output.stem + "-worker-pid.txt").write_text(str(os.getpid()))
    ti.init(arch=ti.vulkan, enable_fallback=False)
    device = torch.device("cuda", 0)
    assert runtime.resolve_target(device).device == device
    n = args.points
    specs = ((ti.math.vec3, (n,)), (ti.f32, (3,)), (ti.math.vec3, (n, 16)),
             (ti.math.vec3, (n,)), (ti.math.vec3, (n,)),
             (ti.math.vec3, (n, 16)), (ti.math.vec3, (n,)))
    shapes = ((n, 3), (3,), (n, 16, 3), (n, 3), (n, 3), (n, 16, 3), (n, 3))
    copied = dict(calls=0, bytes=0)
    original = shared_storage._transfer

    def count(rows, stream, upload):
        copied["calls"] += len(rows)
        copied["bytes"] += sum(row.tensor.nbytes for row in rows)
        return original(rows, stream, upload)

    shared_storage._transfer = count
    preparation_start = time.perf_counter()
    with ExitStack() as stack:
        if args.arm == "shared":
            owners = [stack.enter_context(ti.interop.TorchVulkanBuffer(dtype, shape, device=device))
                      for dtype, shape in specs]
            session = stack.enter_context(ti.interop.torch_access_session(owners))
            tensors = session.tensors
            # Prepare once. The application retains bindings while shape/storage
            # stay fixed; the ordinary gswarp dispatcher reuses their identities.
            prepared = session.prepare(*tensors)
            assert all(view.provider == "torch_vulkan" for view in prepared)
        else:
            tensors = [torch.empty(shape, device=device) for shape in shapes]
        means, camera, sh, raw, grad_rgb, grad_sh, grad_mean = tensors
        means.fill_(0.25)
        camera.zero_()
        sh.fill_(0.1)
        pointers = [x.data_ptr() for x in tensors]

        def step():
            means.add_(1e-4)
            runtime.launch(appearance.evaluate, means, camera, sh, 16, raw, outputs=("raw",))
            torch.mul(raw, 1e-3, out=grad_rgb)
            grad_mean.zero_()
            runtime.launch(appearance.backward, means, camera, sh, 16, raw, grad_rgb,
                           grad_sh, grad_mean, outputs=("g_sh", "g_mean"), preserve=("g_mean",))
            sh.add_(grad_sh, alpha=-1e-3)

        def fence():
            ti.sync()
            torch.cuda.synchronize()

        fence()
        preparation_ms = (time.perf_counter() - preparation_start) * 1000
        start = time.perf_counter()
        step()
        fence()
        first_ms = (time.perf_counter() - start) * 1000
        for _ in range(3):
            step()
        fence()
        copied.update(calls=0, bytes=0)
        before = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot()["synchronization"]
        if args.trace:
            torch.cuda.cudart().cudaProfilerStart()
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(args.steps):
                step()
            fence()
            samples.append((time.perf_counter() - start) * 1000 / args.steps)
        if args.trace:
            torch.cuda.cudart().cudaProfilerStop()
        after = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot()["synchronization"]
        assert pointers == [x.data_ptr() for x in tensors]
        if args.arm == "shared":
            assert copied == dict(calls=0, bytes=0)
        result = dict(arm=args.arm, points=n, steps_per_sample=args.steps,
                      preparation_ms=preparation_ms,
                      first_ms=first_ms, samples_ms=samples, median_ms=statistics.median(samples),
                      copies=copied, sync_before=before, sync_after=after,
                      torch_device=str(torch.cuda.get_device_properties(0)),
                      vulkan=ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"],
                      final_sha256=[hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
                                    for t in (raw, grad_sh, grad_mean, sh)],
                      final=[t.flatten()[:48].cpu().tolist() for t in (raw, grad_sh, grad_mean, sh)])
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("final", "vulkan")}), flush=True)


if __name__ == "__main__":
    main()
