"""Regression checks for the wall-clock boundaries of the Truck benchmark."""

import unittest

from benchmarks.estimate_training_schedule import PHASES, previous_update, projection, rates, stratify


class TrainingScheduleEstimateTests(unittest.TestCase):
    def test_previous_update_and_single_terminal_callback(self):
        self.assertEqual(previous_update(600), "ordinary")
        self.assertEqual(previous_update(601), "density")
        self.assertEqual(previous_update(3001), "density_reset")
        self.assertEqual(previous_update(14901), "density")
        self.assertEqual(previous_update(15001), "ordinary")

        # Change the ordinary rate at each boundary so dropping a phase is observable.
        regular = {lo: 0.01 + lo / 100000 for lo, _, _ in PHASES}
        premium = {"ordinary": 0.0, "density": 0.1, "density_reset": 1.0}
        intervals = {
            i: regular[lo] + premium[previous_update(i)]
            for lo, hi, _ in PHASES
            for i in range(max(2, lo), hi + 1)
        }
        archive = dict(wall=intervals, points=[100] * 30000, prefix=17, suffix=13)
        phases = stratify(archive)
        self.assertEqual(sum(p["steps"] for p in phases), 29999)
        self.assertEqual(sum(len(times) for p in phases for times in p["events"].values()), 144)
        projected = projection(archive, phases)
        self.assertAlmostEqual(projected["minutes_30k"], (30 + sum(intervals.values())) / 60)
        self.assertAlmostEqual(
            projected["minutes_50k"] - projected["minutes_30k"], 20000 * regular[22000] / 60
        )

    def test_consecutive_blocks_use_matching_cameras(self):
        report = dict(
            ordinary_steps=True,
            consecutive=True,
            block_count=1,
            views=["a", "b"],
            rows=[
                dict(lo=1, mode=m, block=0, view=i, wall_ms=5) for m in ("cuda", "gswarp") for i in range(2)
            ],
            queued_blocks=[
                dict(lo=1, mode=m, block=0, order=[0, 1], steps=2, wall_ms=t)
                for m, t in (("cuda", 60), ("gswarp", 90))
            ],
        )
        self.assertAlmostEqual(rates(report)[1]["ratio"], 1.5)
        report["queued_blocks"][1]["order"].reverse()
        with self.assertRaises(ValueError):
            rates(report)
