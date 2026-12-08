"""Small stage-Graph contracts; run a worker explicitly to select its device."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import weakref


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class StageGraphTests(unittest.TestCase):
    def check_arch(self, arch):
        completed = subprocess.run([sys.executable, __file__, arch], capture_output=True, text=True)
        if completed.returncode == 77:
            self.skipTest(f"{arch} unavailable")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_cpu(self):
        self.check_arch("cpu")

    def test_vulkan(self):
        self.check_arch("vulkan")


def worker(arch):
    import numpy as np
    import taichi_forge as ti

    os.environ.update(GSWARP_FORGE_STAGE_GRAPH="1", GSWARP_DSL="forge", GSWARP_ARCH=arch)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gswarp._internal.backends.forge import runtime, stage_graph

    backend = getattr(ti, arch)
    if not ti.lang.misc.is_arch_supported(backend):
        sys.exit(77)

    def initialize():
        ti.init(arch=backend, enable_fallback=False, cpu_max_num_threads=4, offline_cache=False)

    initialize()

    @ti.kernel
    def shift(src: ti.types.ndarray(ti.f32, ndim=1), dst: ti.types.ndarray(ti.f32, ndim=1), value: ti.f32):
        for i in range(dst.shape[0]):
            dst[i] = src[i] + value

    @ti.kernel
    def scale(src: ti.types.ndarray(ti.f32, ndim=1), dst: ti.types.ndarray(ti.f32, ndim=1), value: ti.f32):
        for i in range(dst.shape[0]):
            dst[i] = src[i] * value

    def launches(source, intermediate, output, add, factor):
        return [(shift, (source, intermediate, add), {}),
                (scale, (intermediate, output, factor), {})]

    def array(values):
        result = ti.ndarray(ti.f32, len(values))
        result.from_numpy(np.asarray(values, dtype=np.float32))
        return result

    rows = []

    def native_case(count, *, offset, alias):
        size = 40
        source_data = np.arange(size, dtype=np.float32)
        source_owner = array(source_data)
        middle_owner = array(np.full(size, -17, np.float32))
        output_owner = middle_owner if alias != "distinct" else array(np.full(size, -17, np.float32))
        source = ti.experimental.ndarray_view(source_owner, slices=slice(offset, offset + count))
        middle = ti.experimental.ndarray_view(middle_owner, slices=slice(3, 3 + count))
        output = middle if alias == "same_object" else ti.experimental.ndarray_view(
            output_owner, slices=slice(3, 3 + count))
        if alias == "same_storage":
            assert output is not middle
        add, factor = float(offset + 1), 2.0
        commands = launches(source, middle, output, add, factor)
        key = stage_graph._description(commands)[0]
        before = stage_graph.statistics()
        assert stage_graph.submit_group(commands)
        ti.sync()
        expected = np.full(size, -17, np.float32)
        expected[3:3 + count] = (source_data[offset:offset + count] + add) * factor
        actual = output_owner.to_numpy()
        np.testing.assert_array_equal(actual, expected)
        # The ordinary kernel route is a second reference, separate from Graph.
        reference_middle = array(np.zeros(count, np.float32))
        reference_output = array(np.zeros(count, np.float32))
        shift(source, reference_middle, add)
        scale(reference_middle, reference_output, factor)
        np.testing.assert_array_equal(actual[3:3 + count], reference_output.to_numpy())
        after = stage_graph.statistics()
        rows.append(dict(count=count, offset=offset, alias=alias,
                         builds=after["builds"] - before["builds"]))
        return key

    # The same topology changes allocation, logical length, offset, and scalar
    # values. Code identity remains stable; no captured old extent is accepted.
    keys = [native_case(n, offset=o, alias="distinct") for n, o in ((7, 1), (19, 5), (7, 2))]
    assert keys[0] == keys[1] == keys[2]
    assert [row["builds"] for row in rows] == [1, 0, 0]
    native_case(13, offset=2, alias="same_object")
    native_case(13, offset=2, alias="same_storage")

    old_cache = stage_graph._cache
    old_graphs = tuple(old_cache.entries.values())
    before_reset = stage_graph.statistics()
    ti.reset()
    assert not old_cache.entries
    for graph in old_graphs:
        try:
            graph.run({})
        except RuntimeError:
            pass
        else:
            raise AssertionError("A Graph from the reset runtime remained executable")
    initialize()
    native_case(11, offset=4, alias="distinct")
    assert stage_graph._cache is not old_cache
    assert stage_graph.statistics()["builds"] == before_reset["builds"] + 1

    interop_rows = []
    if arch == "vulkan":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Vulkan interop test requires Torch CUDA")
        identity = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
        expected_uuid = str(torch.cuda.get_device_properties(0).uuid).replace("-", "").lower()
        assert identity["device_uuid"].replace("-", "").lower() == expected_uuid
        stream = torch.cuda.Stream(device=0)

        def shared_case(session, count, offset):
            source_base, middle_base, output_base = session.tensors
            source_base.copy_(torch.arange(40, device="cuda", dtype=torch.float32))
            output_base.fill_(-17)
            source = source_base[offset:offset + count]
            middle = middle_base[3:3 + count]
            output = output_base[3:3 + count]
            views = session.prepare(source, middle, output)
            refs = tuple(weakref.ref(view) for view in views)
            commands = [(shift, (source, middle, 3.0), {0: views[0], 1: views[1]}),
                        (scale, (middle, output, 2.0), {0: views[1], 1: views[2]})]
            # Prepared views alone confer no queue ownership.
            try:
                stage_graph.submit_group(commands)
            except RuntimeError as error:
                assert "vulkan_access" in str(error), str(error)
            else:
                raise AssertionError("Graph accepted shared storage outside its Vulkan borrow")
            with ti.interop.vulkan_access(views):
                assert stage_graph.submit_group(commands)
            # Consume on the nondefault CUDA stream immediately after handoff.
            # Only the final CPU observation waits; there is no ti.sync here.
            consumed = (output + 5).clone().cpu().numpy()
            expected = (np.arange(offset, offset + count, dtype=np.float32) + 3) * 2 + 5
            np.testing.assert_array_equal(consumed, expected)
            before = stage_graph.statistics()["runs"]
            # Exercise the actual dispatcher: it discovers these shared Torch
            # aliases, borrows once, executes Graph, and returns CUDA ownership.
            runtime.launch_batch(((shift, (source, middle, 4.0), ("dst",), ()),
                                  (scale, (middle, output, 2.0), ("dst",), ())), results=(output,))
            np.testing.assert_array_equal(output.cpu().numpy(),
                                          (np.arange(offset, offset + count, dtype=np.float32) + 4) * 2)
            assert stage_graph.statistics()["runs"] == before + 1
            return refs

        with torch.cuda.stream(stream), ExitStack() as stack:
            owners = [stack.enter_context(ti.interop.TorchVulkanBuffer(ti.f32, (40,), device="cuda:0"))
                      for _ in range(3)]
            session = stack.enter_context(ti.interop.torch_access_session(owners, stream))
            for count, offset in ((7, 1), (19, 5), (7, 2)):
                refs = shared_case(session, count, offset)
                # No explicit gc.collect(): ordinary scoped release must suffice
                # for the next gradient-pool checkout to reuse this storage.
                assert all(ref() is None for ref in refs), "Graph retained a scoped shared view"
                assert not session.has_live_views, "A stale native view would block gradient reuse"
                interop_rows.append(dict(count=count, offset=offset, released_views=len(refs)))
            stream.synchronize()

    result = dict(arch=arch, native_cases=rows, reset_rebuilt=True,
                  interop_cases=interop_rows, statistics=stage_graph.statistics())
    ti.reset()
    assert stage_graph.statistics()["cache_entries"] == 0
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "vulkan"))
    worker(parser.parse_args().arch)
