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
