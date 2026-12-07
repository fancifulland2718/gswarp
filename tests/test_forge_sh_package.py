"""Exercise the standard SH forward definition with a standalone Forge Runtime."""

from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


def produce(root):
    import taichi_forge as ti
    from gswarp._internal.backends.forge import appearance, appearance_forward

    assert appearance.evaluate_split is appearance_forward.evaluate_split
    ti.init(arch=ti.cpu, offline_cache=False)
    ti.aot.export_package(appearance_forward, root / "package", arch="x64", build_cache=None)
    rng = np.random.default_rng(314)
    for n, count in ((31, 16), (83, 4)):
        means, camera, dc, sh = (rng.standard_normal(shape).astype(np.float32)
                                 for shape in ((n, 3), (3,), (n, 3), (n, 15, 3)))
        expected = np.empty((2, n, 3), dtype=np.float32)
        for i in range(2):
            appearance.evaluate_split(means, camera, dc + i, sh, count, expected[i])
        np.savez(root / f"{n}.npz", means=means, camera=camera, dc=dc, sh=sh, expected=expected)


def consume(root):
    from taichi_forge_runtime.aot import Runtime, load_package

    with Runtime("x64") as runtime, load_package(runtime, root / "package") as package:
        module = package.module("gswarp._internal.backends.forge.appearance_forward")
        api = module.ti.graph
        names = ("means", "camera", "dc", "sh", "count", "raw")
        types = ((1, module.vec3), (1, module.ti.f32), (1, module.vec3),
                 (2, module.vec3), (0, module.ti.i32), (1, module.vec3))
        builder = package.graph_builder()
        builder.dispatch(module.evaluate_split, *(
            api.Arg(api.ArgKind.NDARRAY if rank else api.ArgKind.SCALAR, name, dtype, rank)
            for name, (rank, dtype) in zip(names, types)
        ))
        with ExitStack() as resources:
            graph = builder.compile()
            resources.callback(graph.close)
            for n, count in ((31, 16), (83, 4)):
                with np.load(root / f"{n}.npz") as data, ExitStack() as buffers:
                    args = {"count": count}
                    for name, shape, element in (("means", (n,), (3,)), ("camera", (3,), ()),
                                                 ("dc", (n,), (3,)), ("sh", (n, 15), (3,)),
                                                 ("raw", (n,), (3,))):
                        array = runtime.ndarray("f32", shape, element_shape=element)
                        buffers.callback(array.close)
                        args[name] = array
                        if name != "raw":
                            array.write(data[name].tobytes())
                    with graph.prepare(args, mutable_parameters=("count",)) as prepared:
                        prepared.initialize()
                        for i in range(2):
                            args["dc"].write((data["dc"] + i).tobytes())
                            with prepared.submit(values={"count": count}) as ticket:
                                ticket.wait()
                            result = np.frombuffer(args["raw"].read(), np.float32).reshape(n, 3)
                            np.testing.assert_allclose(result, data["expected"][i], rtol=1e-6, atol=1e-6)
                        with prepared.submit(values={"count": 1}) as ticket:
                            ticket.wait()
                        dc_only = np.float32(0.5) + np.float32(0.2820947918) * (data["dc"] + 1)
                        result = np.frombuffer(args["raw"].read(), np.float32).reshape(n, 3)
                        np.testing.assert_allclose(result, dc_only, rtol=1e-6, atol=1e-6)
    assert "gswarp" not in sys.modules and "taichi_forge" not in sys.modules


class ForgeSHPackageTests(unittest.TestCase):
    @unittest.skipUnless(all(find_spec(m) for m in ("taichi_forge", "taichi_forge_build", "taichi_forge_runtime")),
                         "requires the Forge producer and standalone Runtime")
    def test_prepared_forward_consumes_current_arrays(self):
        import taichi_forge as ti

        if not hasattr(ti.aot, "export_package"):
            self.skipTest("requires Forge definition package export")
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ("produce", "consume"):
                subprocess.run([sys.executable, __file__, stage, tmp], check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["produce"]:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        produce(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["consume"]:
        consume(Path(sys.argv[2]))
    else:
        unittest.main()
