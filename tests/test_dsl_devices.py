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
    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_raster_uses_compute_subgroup_and_float_atomic_capabilities(self):
        from gswarp._internal.backends.forge import tiles

        caps = dict(subgroup_basic=True, subgroup_arithmetic=True, workgroup_limit=256, native_f32_atomic_add=False)
        self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, caps), "subgroup")
        self.assertEqual(tiles.select_raster("pixel", tiles.ti.vulkan, caps), "pixel")
        caps["native_f32_atomic_add"] = True
        self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, caps), "pixel")
        self.assertEqual(tiles.select_raster("subgroup", tiles.ti.vulkan, caps), "subgroup")
        for field, value in (("subgroup_basic", False), ("subgroup_arithmetic", False), ("workgroup_limit", 128)):
            limited = dict(caps, native_f32_atomic_add=False) | {field: value}
            self.assertEqual(tiles.select_raster("auto", tiles.ti.vulkan, limited), "pixel")
            with self.assertRaisesRegex(ValueError, "requires Vulkan compute"):
                tiles.select_raster("subgroup", tiles.ti.vulkan, limited)
        self.assertEqual(tiles.select_raster("auto", tiles.ti.cuda), "warp32")
        self.assertEqual(tiles.select_raster("auto", tiles.ti.cpu), "pixel")

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_vulkan_sort_requires_provider_and_uses_key_width_threshold(self):
        from gswarp._internal.backends.forge import tiles

        with patch.object(tiles.ti.lang.impl, "get_runtime") as runtime, patch.object(
            tiles, "vulkan_raster_caps", return_value={"vendor_id": 0, "device_id": 0}
        ):
            prog = runtime.return_value.prog
            prog.config.return_value.arch = tiles.ti.vulkan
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
            self.assertEqual(devices["forge-cpu"]["errors"]["flow"]["ids"]["mismatches"], 0)

    def test_warp_cpu_knn_oracle(self):
        from gswarp import distCUDA2

        points = torch.randn(109, 6, generator=torch.Generator().manual_seed(24))[:, ::2]
        points[::5] = points[1].clone()
        distances = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
        distances.fill_diagonal_(float("inf"))
        expected = distances.topk(3, largest=False).values.square().mean(1)
        with patch.dict("os.environ", GSWARP_DSL="warp"):
            torch.testing.assert_close(distCUDA2(points), expected)
