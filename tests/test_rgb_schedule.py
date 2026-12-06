"""Workload classification, RGB candidate admission and nonblocking calibration."""
import unittest
from unittest.mock import Mock, patch

import torch

from gswarp._tuning import raster_workload_class
from gswarp._internal.backends.warp import rgb_schedule as policy


class RgbScheduleTests(unittest.TestCase):
    def test_class_boundaries(self):
        self.assertIsNone(raster_workload_class((64, 4096, None)))
        self.assertIsNone(raster_workload_class((0, 4096, 0)))
        self.assertEqual(raster_workload_class((65, 1025, 65 * 128)), (128, 2048, 128))
        self.assertEqual(raster_workload_class((65, 1025, 65 * 128 + 1)), (128, 2048, 256))

    def test_paired_cost_and_pending_events(self):
        for ratio, wins, winner in ((0.8, 8, 128), (0.98, 8, 32), (0.8, 5, 32)):
            trial = policy._Trial()
            self.assertEqual([trial.next_launch(None)[0] for _ in range(2)], [32, 128])
            for i, block in enumerate(policy._SAMPLE_ORDER):
                selected, ticket, source = trial.next_launch(None)
                self.assertEqual((selected, source), (block, "sampling"))
                start, end, cmd = Mock(), Mock(), Mock()
                start.elapsed_time.return_value = (1 if block == 32 else ratio if i // 2 < wins else 1.2)
                with patch.object(torch.cuda, "Event", side_effect=[start, end]):
                    ticket[0].launch_sample(cmd, None)
                cmd.launch.assert_called_once_with()
            end.query.return_value = False
            self.assertEqual(trial.next_launch(None), (32, None, "awaiting_events"))
            start.elapsed_time.assert_not_called()
            end.query.return_value = True
            self.assertEqual(trial.next_launch(None), (winner, None, "calibrated"))
            self.assertFalse(trial.events)
            self.assertEqual(trial.faster, wins)

    def test_capture_and_disabled_calls_do_not_prime_candidate(self):
        device = torch.device("cuda:3")
        args = (device, 4096, 131072, 4096 * 256)
        self.addCleanup(policy.clear_rgb_selection, device)
        with (
            patch.object(policy, "_has_measured_profile", return_value=True),
            patch.object(policy, "current_execution_context", return_value=Mock()),
            patch.object(torch.cuda, "device"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        ):
            self.assertEqual(policy.select_rgb_launch(*args, enabled=True), (32, None))
            self.assertEqual(policy.last_rgb_adjoint(device)["source"], "capture_default")
            self.assertEqual(policy.select_rgb_launch(*args, enabled=False), (32, None))
            self.assertEqual(policy.last_rgb_adjoint(device)["source"], "disabled")
            self.assertFalse(policy._trials[str(device)])
        policy.clear_rgb_selection(device)
        self.assertIsNone(policy.last_rgb_adjoint(device))
