"""Retained Vulkan values must preserve Torch observation and autograd lifetimes."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class ResidentFrameTests(unittest.TestCase):
    def test_resident_frame_lifetime(self):
        env = dict(os.environ, GSWARP_DSL='forge', GSWARP_ARCH='vulkan')
        process = subprocess.run([sys.executable, __file__, '--worker'], env=env,
                                 capture_output=True, text=True, timeout=180)
        if process.returncode == 77:
            self.skipTest('requires matching Torch CUDA and Vulkan external memory')
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)


def check_residency():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from gswarp._internal.backends.forge import runtime, shared_storage, standard, tile_workspace
    from test_forge_cuda import parameters, render, scene, settings

    if not torch.cuda.is_available() or not runtime.ti.lang.misc.is_arch_supported(runtime.ti.vulkan):
        sys.exit(77)
    device = torch.device('cuda', torch.cuda.current_device())
    if runtime.resolve_target(device).device != device or not standard.shared_bins_available():
        sys.exit(77)
    from types import SimpleNamespace
    from gswarp._internal.backends.select import build_method_plan
    from gswarp.methods.baseline_3dgs import METHOD
    custom = build_method_plan(METHOD, standard, stage_overrides={"backward": lambda *a: None})
    with standard.forward_scope(custom, SimpleNamespace(means3d=torch.empty(65536, 3, device=device))) as frame:
        assert frame is None, "custom backward must observe materialized Torch state"
    data = scene(sh=True, count=65536)
    config = settings()._replace(sh_degree=1)
    torch.manual_seed(903)
    weights = None
    observed = []
    original = shared_storage.ResidentFrame.finish

    def finish(frame, result):
        observed.append(frame)
        return original(frame, result)

    def forward(enabled, overflow=False):
        nonlocal weights
        with patch.dict(os.environ, GSWARP_FORGE_RESIDENT_FRAME=str(int(enabled))):
            with patch.object(shared_storage.ResidentFrame, 'finish', finish):
                if overflow == 'deferred':
                    # Real scan-record overflow is observed only after SH has
                    # been submitted. The retry must publish those private values.
                    scan = tile_workspace._shared_coverage_scan
                    with patch.object(tile_workspace, '_shared_coverage_scan',
                                      side_effect=lambda generation, capacity: scan(generation, 1)):
                        radii, outputs = render(data, config)
                elif overflow:
                    with patch.object(standard, 'bin_native_arrays', return_value=None):
                        radii, outputs = render(data, config)
                else:
                    radii, outputs = render(data, config)
        if weights is None:
            weights = [torch.randn_like(t) for t in outputs]
        loss = sum((t * w).sum() for t, w in zip(outputs, weights))
        return radii, outputs, loss

    reference = forward(False)
    ref_grad = torch.autograd.grad(reference[2], parameters(data))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Interleaved graphs and repeated backward may not reuse another frame's values.
        live = [forward(True, overflow=overflow) for overflow in (False, True, 'deferred')]
        assert len(observed) == 3
        for result in reversed(live):
            torch.testing.assert_close(result[0], reference[0], rtol=0, atol=0)
            for got, want in zip(result[1], reference[1]):
                torch.testing.assert_close(got, want, atol=2e-6, rtol=3e-5)
            for retain in (True, False):
                grads = torch.autograd.grad(result[2], parameters(data), retain_graph=retain)
                for got, want in zip(grads, ref_grad):
                    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-4)
    torch.cuda.current_stream().wait_stream(stream)
    observed.clear()
    # Hooks must receive ordinary materialized tensors, so this path declines residency.
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        hooked = forward(True)
    assert not observed
    torch.autograd.grad(hooked[2], parameters(data))
    # Returning independent uses of one logical pool slot must not destroy
    # either allocation or synchronize unfinished CUDA consumers.
    pool = shared_storage.available_pool(runtime.ti.lang.impl.runtime_generation(), device)
    key = ("resident-pool-test", 0)
    ti = runtime.ti
    first = pool.take(key, ti.f32, (8,), 32)
    second = pool.take(key, ti.f32, (8,), 32)
    pool.release({key: (first, 32)})
    pool.release({key: (second, 32)})
    assert pool.take(key, ti.f32, (8,), 32) is second
    assert pool.take(key, ti.f32, (8,), 32) is first
    pool.release({key: (first, 32)})
    pool.release({key: (second, 32)})
    # Reset materializes saved values before destroying their native allocations.
    pending = forward(True)
    assert len(observed) == 1
    pool = observed[0].pool
    runtime.ti.reset()
    assert observed[0].closed and pool.bytes == 0
    grads = torch.autograd.grad(pending[2], parameters(data))
    for got, want in zip(grads, ref_grad):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-4)

    # Actual user mutations retain Torch's normal version-counter protection.
    changed = forward(True)
    with torch.no_grad():
        data["means3D"].add_(0.01)
    try:
        torch.autograd.grad(changed[2], parameters(data))
    except RuntimeError as error:
        assert "modified by an inplace operation" in str(error)
    else:
        raise AssertionError("residency hid a saved-input mutation")


if __name__ == '__main__':
    if '--worker' in sys.argv:
        check_residency()
    else:
        unittest.main()
