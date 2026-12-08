"""CPU execution and exact-neighbor contracts independent of CUDA availability."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class DeviceTests(unittest.TestCase):
    def test_shared_arch_validates_the_selected_dsl(self):
        from gswarp._internal.backends.dsl import requested_arch

        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(requested_arch("forge"))
            self.assertIsNone(requested_arch("warp"))
            with patch.dict("os.environ", GSWARP_ARCH="cpu"):
                self.assertEqual(requested_arch("forge"), "cpu")
                self.assertEqual(requested_arch("warp"), "cpu")
            with patch.dict("os.environ", GSWARP_ARCH="vulkan"):
                self.assertEqual(requested_arch("forge"), "vulkan")
                with self.assertRaisesRegex(ValueError, "warp"):
                    requested_arch("warp")

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_subgroup_sum_requires_fixed_width_and_relative_shuffle(self):
        from gswarp._internal.backends.forge.tiles import select_subgroup_sum
        caps = dict(subgroup_size=32, subgroup_shuffle_relative=True)
        self.assertEqual(select_subgroup_sum("auto", caps), "shuffle")
        self.assertEqual(select_subgroup_sum("arithmetic", caps), "arithmetic")
        for limited in ({}, caps | {"subgroup_size": 64}, caps | {"subgroup_shuffle_relative": False}):
            self.assertEqual(select_subgroup_sum("auto", limited), "arithmetic")
            with self.assertRaisesRegex(ValueError, "32 lanes"):
                select_subgroup_sum("shuffle", limited)
        with self.assertRaises(ValueError):
            select_subgroup_sum("unknown", caps)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA caller")
    def test_warp_cpu_kernels_return_to_cuda_caller(self):
        import warp as wp
        from gswarp import distCUDA2, get_runtime_tuning_report

        points = torch.rand(21, 3)
        with patch.dict("os.environ", GSWARP_DSL="warp", GSWARP_ARCH="cpu"):
            with patch("gswarp._tuning._CANONICAL_DEVICE", None):
                self.assertEqual(get_runtime_tuning_report()["device"], "cpu")
            expected = distCUDA2(points)
            with patch.object(wp, "launch", wraps=wp.launch) as launches:
                actual = distCUDA2(points.cuda())
        self.assertTrue(actual.is_cuda)
        self.assertTrue(launches.call_args_list)
        self.assertTrue(all(str(call.kwargs["device"]) == "cpu" for call in launches.call_args_list))
        torch.testing.assert_close(actual.cpu(), expected)

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_raster_uses_compute_subgroup_and_float_atomic_capabilities(self):
        from gswarp._internal.backends.forge import tiles

        caps = dict(subgroup_basic=True, subgroup_arithmetic=True, workgroup_limit=256, native_f32_atomic_add=False)
        self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, caps), "subgroup")
        self.assertEqual(tiles.select_raster("pixel", tiles.ti.vulkan, caps), "pixel")
        with self.assertRaisesRegex(ValueError, "native Vulkan FP32"):
            tiles.select_raster("subgroup_vote", tiles.ti.vulkan, caps)
        for arch in (tiles.ti.cpu, tiles.ti.cuda):
            with self.assertRaisesRegex(ValueError, "requires Vulkan"):
                tiles.select_raster("subgroup_vote", arch, caps)
        caps["native_f32_atomic_add"] = True
        self.assertEqual(tiles.select_raster("subgroup_vote", tiles.ti.vulkan, caps), "subgroup_vote")
        self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, caps), "pixel")
        self.assertEqual(tiles.select_raster("subgroup", tiles.ti.vulkan, caps), "subgroup")
        for field, value in (("subgroup_basic", False), ("subgroup_arithmetic", False), ("workgroup_limit", 128)):
            limited = dict(caps, native_f32_atomic_add=False) | {field: value}
            self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, limited), "pixel")
            with self.assertRaisesRegex(ValueError, "requires Vulkan compute"):
                tiles.select_raster("subgroup", tiles.ti.vulkan, limited)
            with self.assertRaisesRegex(ValueError, "requires Vulkan compute"):
                tiles.select_raster("subgroup_vote", tiles.ti.vulkan, limited)
        self.assertEqual(tiles.select_raster("auto", tiles.ti.cuda), "warp32")
        self.assertEqual(tiles.select_raster("auto", tiles.ti.cpu), "pixel")

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_raster_profile_requires_matching_device_and_known_workload(self):
        from gswarp._internal.backends.forge import tiles

        cuda = dict(device_name="NVIDIA GeForce RTX 5090", device_compute_capability=120)
        vk = dict(vendor_id=0x10de, device_id=0x2b85, subgroup_size=32, subgroup_basic=True,
                  subgroup_arithmetic=True, workgroup_limit=1024, native_f32_atomic_add=True)
        large, small = (2500, 65536, 260000), (100, 65536, 85000)
        for work, vk_route in (((2170, 132549, 339083), "subgroup"), ((2170, 112165, 310160), "pixel")):
            self.assertEqual(tiles.select_raster("auto", tiles.ti.cuda, cuda, work, with_depth=False), "warp32_subgroup")
            self.assertEqual(tiles.select_raster("auto", tiles.ti.cuda, cuda, work, with_depth=True), "warp32")
            self.assertEqual(tiles.select_raster("warp32", tiles.ti.cuda, cuda, work, with_depth=False), "warp32")
            self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, vk, work, with_depth=False), vk_route)
            self.assertEqual(tiles.select_raster("auto", tiles.ti.cuda, {}, work, with_depth=False), "warp32")
        for arch, caps, grouped, original in (
            (tiles.ti.cuda, cuda, "warp32_subgroup", "warp32"), (tiles.ti.vulkan, vk, "subgroup", "pixel"),
        ):
            for pairs in (983356, 1347618, 2900000):
                work = (2170, 1512714, pairs)
                for depth, expected in ((False, grouped), (True, original)):
                    route = tiles.select_raster("auto", arch, caps, work, with_depth=depth)
                    self.assertEqual(route, expected)
                    self.assertEqual(tiles.select_forward("auto", "auto", route, arch, caps, work, with_depth=depth),
                                     original if depth else "shared")
                    if arch == tiles.ti.vulkan:
                        self.assertEqual(tiles.select_forward("auto", "subgroup_vote", "subgroup_vote", arch,
                                                              caps, work, with_depth=depth),
                                         original if depth else "shared")
        for arch, caps, base, grouped in ((tiles.ti.cuda, cuda, "warp32", "warp32_subgroup"),
                                          (tiles.ti.vulkan, vk, "pixel", "subgroup")):
            for work in (large, (1024, 65536, 180000), (1024, 4096, 12000), (2500, 4096, 17500)):
                self.assertEqual(tiles.select_raster("auto", arch, caps, work), grouped)
            for work in (small, (2500, 65536, None), (2500, 65536, 0), (2500, 65536, 1000)):
                self.assertEqual(tiles.select_raster("auto", arch, caps, work), base)
            self.assertEqual(tiles.select_raster(base, arch, caps, large), base)
        self.assertEqual(tiles.select_raster("auto", tiles.ti.cuda, cuda | {"device_name": "other"}, large), "warp32")
        self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, vk | {"device_id": 0}, large), "pixel")
        self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, vk | {"subgroup_basic": False}, large), "pixel")
        for arch, caps, base in ((tiles.ti.cuda, cuda, "warp32"), (tiles.ti.vulkan, vk, "pixel")):
            self.assertEqual(tiles.select_forward("auto", "auto", base, arch, caps, large), "shared")
            self.assertEqual(tiles.select_forward("auto", "auto", base, arch, caps, (2500, 65536, None)), base)
            self.assertEqual(tiles.select_forward("device", "auto", base, arch, caps, large), base)
            self.assertEqual(tiles.select_forward("auto", base, base, arch, caps, large), base)
        self.assertEqual(tiles.select_forward("auto", "auto", "warp32", tiles.ti.cuda, cuda, small), "warp32")
        with self.assertRaises(ValueError):
            tiles.select_forward("shared", "auto", "pixel", tiles.ti.vulkan, vk | {"workgroup_limit": 128}, large)

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_rgb_training_profiles_keep_depth_device_and_override_boundaries(self):
        from gswarp._internal.backends.forge import tiles

        cuda = dict(device_name="NVIDIA GeForce RTX 5090", device_compute_capability=120)
        vk = dict(vendor_id=0x10de, device_id=0x2b85, subgroup_size=32, subgroup_basic=True,
                  subgroup_arithmetic=True, workgroup_limit=1024, native_f32_atomic_add=True)
        # Exact classes observed in Truck 1..3101 and the four fixed Lego/Chair
        # cameras, not an extrapolated cross-product of count and density.
        classes = ((262144, 256), (262144, 512), (524288, 256), (524288, 512),
                   (1048576, 512), (1048576, 1024))
        for arch, caps, base, grouped in ((tiles.ti.cuda, cuda, "warp32", "warp32_subgroup"),
                                          (tiles.ti.vulkan, vk, "pixel", "subgroup")):
            for points, density in classes:
                work = (2500, points, 2500 * density)
                with self.subTest(arch=arch, points=points, density=density):
                    self.assertEqual(tiles.select_raster("auto", arch, caps, work, with_depth=False), grouped)
                    self.assertEqual(tiles.select_forward("auto", "auto", grouped, arch, caps, work,
                                                          with_depth=False), "shared")
                    self.assertEqual(tiles.select_raster("auto", arch, caps, work, with_depth=True), base)
                    self.assertEqual(tiles.select_forward("auto", "auto", base, arch, caps, work), base)
                    self.assertEqual(tiles.select_raster(base, arch, caps, work, with_depth=False), base)
                    self.assertEqual(tiles.select_forward("auto", base, base, arch, caps, work,
                                                          with_depth=False), base)
                    for forward, expected in (("device", base), ("pixel", "pixel"), ("shared", "shared")):
                        self.assertEqual(tiles.select_forward(forward, "auto", grouped, arch, caps, work,
                                                              with_depth=False), expected)
                    other = caps | ({"device_compute_capability": 89} if arch == tiles.ti.cuda
                                    else {"device_id": 0})
                    self.assertEqual(tiles.select_raster("auto", arch, other, work, with_depth=False), base)
                    self.assertEqual(tiles.select_forward("auto", "auto", base, arch, other, work,
                                                          with_depth=False), base)
            # Neighboring count/density buckets were not measured for this route.
            for work in ((2500, 524289, 2500 * 256), (2500, 262144, 2500 * 1024),
                         (2500, 524288, 2500 * 1024), (2500, 1048576, 2500 * 2048)):
                self.assertEqual(tiles.select_raster("auto", arch, caps, work, with_depth=False), base)
                self.assertEqual(tiles.select_forward("auto", "auto", base, arch, caps, work,
                                                      with_depth=False), base)
        work = (2500, 299570, 811395)
        for field, value in (("subgroup_basic", False), ("subgroup_arithmetic", False), ("workgroup_limit", 128)):
            self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, vk | {field: value}, work,
                                                 with_depth=False), "pixel")
        self.assertEqual(tiles.select_forward("auto", "auto", "pixel", tiles.ti.vulkan,
                                              vk | {"workgroup_limit": 128}, work, with_depth=False), "pixel")

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_rgb_training_route_reselects_after_growth_pruning_and_missing_count(self):
        from gswarp._internal.backends.forge import tiles

        cuda = dict(device_name="NVIDIA GeForce RTX 5090", device_compute_capability=120)
        vk = dict(vendor_id=0x10de, device_id=0x2b85, subgroup_size=32, subgroup_basic=True,
                  subgroup_arithmetic=True, workgroup_limit=1024, native_f32_atomic_add=True)
        # Exercise both sides of a count boundary, an unqualified density hole,
        # and a prune back to the fixed-scene class. No device values are read.
        sequence = (
            ((2170, 131073, 2170 * 256), True),
            ((2170, 262144, 2170 * 512), True),
            ((2170, 262145, 2170 * 256), True),
            ((2170, 524288, 2170 * 512), True),
            ((2170, 524289, 2170 * 256), False),
            ((2170, 524289, 2170 * 512), True),
            ((2170, 1048576, 2170 * 1024), True),
            ((2170, 1048577, 2170 * 1024), True),
            ((2500, 299570, 811395), True),
            ((2500, 299570, None), False),
            ((2500, 299570, 0), False),
            ((2500, 299570, 811395), True),
        )
        for arch, base, grouped in ((tiles.ti.cuda, "warp32", "warp32_subgroup"),
                                    (tiles.ti.vulkan, "pixel", "subgroup")):
            with (patch.dict("os.environ", GSWARP_FORGE_RASTER="auto", GSWARP_FORGE_FORWARD="auto"),
                  patch.object(tiles, "active_arch", return_value=arch),
                  patch.object(tiles, "_cuda_raster_caps", return_value=cuda),
                  patch.object(tiles, "_vulkan_raster_caps", return_value=vk),
                  patch.object(tiles.ti.lang.impl, "runtime_generation", return_value=41),
                  patch.object(tiles, "_last_selection", None), patch.object(tiles, "_last_forward", None)):
                for work, qualified in (*sequence, *reversed(sequence)):
                    expected = ("shared", grouped) if qualified else (base, base)
                    self.assertEqual(tiles._raster_selection(work, with_depth=False), expected)
                    report = tiles.last_raster_selection()
                    self.assertEqual(report["forward"], expected[0])
                    self.assertEqual(report["route"], expected[1])
                    self.assertEqual(report["gaussians"], work[1])
                    self.assertEqual(report["pairs"], work[2])
                    self.assertEqual(report["source"], "measured_workload" if qualified else "device_default")
                self.assertEqual(tiles._raster_selection(sequence[-1][0], with_depth=True), (base, base))

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_vulkan_sort_requires_provider_and_uses_key_width_threshold(self):
        from gswarp._internal.backends.forge import tiles

        with patch.object(tiles.ti.lang.impl, "get_runtime") as runtime, patch.object(
            tiles, "vulkan_raster_caps", return_value={"vendor_id": 0, "device_id": 0}
        ):
            prog = runtime.return_value.prog
            prog.config.return_value.arch = tiles.ti.vulkan
            prog.vulkan_radix_sort_available.return_value = True
            with patch.dict("os.environ", clear=True):
                self.assertTrue(tiles.use_native_tile_sort(1, packed=True))
                prog.vulkan_radix_sort_available.return_value = False
                self.assertFalse(tiles.use_native_tile_sort(1, packed=True))
                prog.vulkan_radix_sort_available.return_value = True
            with patch.dict("os.environ", GSWARP_FORGE_VULKAN_SORT="auto"):
                for packed, start in (
                    (True, tiles.NATIVE_PACKED_MIN_PAIRS),
                    (False, tiles.NATIVE_ORDERED_MIN_PAIRS),
                ):
                    self.assertFalse(tiles.use_native_tile_sort(start - 1, packed=packed))
                    self.assertTrue(tiles.use_native_tile_sort(start, packed=packed))
                with patch.object(tiles, "vulkan_raster_caps", return_value=dict(vendor_id=0x10DE, device_id=0x2B85)):
                    for packed, start in ((True, 32768), (False, 98304)):
                        self.assertFalse(tiles.use_native_tile_sort(start - 1, packed=packed))
                        self.assertTrue(tiles.use_native_tile_sort(start, packed=packed))
                prog.vulkan_radix_sort_available.return_value = False
                self.assertFalse(tiles.use_native_tile_sort(1_000_000, packed=True))
            with (
                patch.dict("os.environ", GSWARP_FORGE_VULKAN_SORT="native"),
                self.assertRaisesRegex(RuntimeError, "unavailable"),
            ):
                tiles.use_native_tile_sort(128, packed=False)

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_host_tile_sort_preserves_emission_order_and_empty_ranges(self):
        from gswarp._internal.backends.forge.tiles import host_ordered_ids

        count = 1031
        positions = torch.arange(count, dtype=torch.int32)
        for keys in (positions.remainder(3) * 70, torch.full_like(positions, 140)):
            ids = positions.flip(0).remainder(57)
            ranges = torch.zeros(144, 2, dtype=torch.int32)
            sorted_ids = host_ordered_ids(keys, ids, ranges)
            order = keys.argsort(stable=True)
            self.assertTrue(torch.equal(sorted_ids, ids[order]))
            start = 0
            for tile, interval in enumerate(ranges.tolist()):
                length = int((keys == tile).sum())
                expected = [start, start + length] if length else [0, 0]
                self.assertEqual(interval, expected)
                start += length

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_full_cpu_operator_pair(self):
        script = Path(__file__).resolve().parents[1] / "benchmarks" / "dsl_devices.py"
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "cpu.json"
            run = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--devices",
                    "warp-cpu",
                    "forge-cpu",
                    "--repeats",
                    "1",
                    "--output",
                    str(report),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            devices = json.loads(report.read_text())["devices"]
            self.assertEqual(devices["warp-cpu"]["active_device"], "cpu")
            self.assertIn(devices["forge-cpu"]["active_device"], ("x64", "arm64"))
            self.assertEqual(devices["forge-cpu"]["operator_execution"]["surfel"], {"provider": "torch", "device": "cpu"})
            self.assertEqual(devices["forge-cpu"]["errors"]["flow"]["ids"]["mismatches"], 0)

    def test_legacy_warp_cpu_sort_runs_without_cuda_context(self):
        from gswarp._internal.backends.warp import capabilities

        with (
            patch.object(capabilities, "_LEGACY_CUDA_UTILS", True),
            patch.object(capabilities, "current_execution_context", side_effect=AssertionError),
            patch.object(torch.cuda, "current_stream", side_effect=AssertionError),
        ):
            self.assertFalse(capabilities.needs_torch_cuda_utils(torch.device("cpu")))

    def test_warp_cpu_knn_oracle(self):
        from gswarp import distCUDA2

        points = torch.randn(109, 6, generator=torch.Generator().manual_seed(24))[:, ::2]
        points[::5] = points[1].clone()
        distances = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
        distances.fill_diagonal_(float("inf"))
        expected = distances.topk(3, largest=False).values.square().mean(1)
        with patch.dict("os.environ", GSWARP_DSL="warp"):
            torch.testing.assert_close(distCUDA2(points), expected)
