"""Time complete foreground seed selection with decoded training masks and host output."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

# The example helpers live in the checkout, outside the installed package.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from examples.fit_multiview import initialize, load_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--provider", choices=("vulkan-spd", "torch-integral"), required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32768, 8192, 131072])
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3, help="Additional calls per size after the first")
    parser.add_argument("--spd-source", type=Path, default=os.getenv("TI_TEST_SPD_SOURCE"))
    parser.add_argument("--glslang", type=Path, default=os.getenv("TI_TEST_SPD_GLSLANG"))
    args = parser.parse_args()
    if args.repeats < 0 or min(args.sizes) < 1 or len(set(args.sizes)) != len(args.sizes):
        parser.error("repeats must be nonnegative and sizes positive and distinct")
    torch.set_num_threads(4)
    views = []
    load_views(args.scene, "train", 100, 192, "cpu", silhouettes=views)
    device_uuid = str(torch.cuda.get_device_properties(0).uuid).replace("-", "")
    info = {"device_uuid": device_uuid, "provider": args.provider, "views": len(views),
            "scene": args.scene.name, "seed": args.seed, "sizes": {}}
    if args.provider == "vulkan-spd":
        if not args.spd_source or not args.glslang:
            parser.error("Vulkan SPD requires its source directory and glslangValidator")
        import taichi_forge as ti
        from gswarp.forge import silhouette_seed_mask
        ti.init(arch=ti.vulkan, enable_fallback=False)
        program = ti.lang.impl.get_runtime().prog
        vk_uuid = json.loads(program._vulkan_runtime_diagnostics()["device_json"])["device_uuid"]
        if vk_uuid != device_uuid:
            raise RuntimeError("Select the same Vulkan and Torch CUDA device")
        info["device_float64"] = bool(program.get_device_caps().get("spirv_has_float64"))
        implementation = silhouette_seed_mask

        def select(points):
            return silhouette_seed_mask(points, views, half_extent=.09, source_path=args.spd_source,
                                        compiler_path=args.glslang)
    else:
        from gswarp._internal.silhouette import integral_seed_mask
        implementation = integral_seed_mask

        def select(points):
            return integral_seed_mask(points, views, half_extent=.09, device="cuda")

    info["selector_source_sha256"] = hashlib.sha256(Path(inspect.getfile(implementation)).read_bytes()).hexdigest()
    for n in args.sizes:
        pts = initialize(n, args.seed)["position"].numpy()
        times = []
        for rep in range(args.repeats + 1):
            start = time.perf_counter_ns()
            mask = select(pts)
            times.append((time.perf_counter_ns() - start) / 1e6)
            if rep == 0:
                expected = mask.copy()
            else:
                np.testing.assert_array_equal(mask, expected)
        ids = np.flatnonzero(mask).astype("<i8")
        info["sizes"][n] = {"first_ms": times[0], "repeat_ms": times[1:], "admitted": len(ids),
                            "all_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                            "capped_ids_sha256": hashlib.sha256(ids[:8192].tobytes()).hexdigest()}
    args.output.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
