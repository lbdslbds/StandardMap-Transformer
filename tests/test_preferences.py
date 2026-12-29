import unittest
from itertools import product

import numpy as np

from scripts.export_preferences import contrasts
from scripts.export_resources import matched_sessions
from scripts.records import selected_records
from scripts.run_preferences import RATES, TARGETS, WINDOWS, aligned_views, choose, jobs_for
from scripts.run_scaling import LEARNED


class PreferenceTests(unittest.TestCase):
    def test_different_windows_use_same_forecast_origin_and_supervised_targets(self):
        trajectory = np.arange(2 * 120 * 2).reshape(2, 120, 2)
        for window in WINDOWS:
            cropped = aligned_views(trajectory, window)
            self.assertEqual(cropped.shape[1] - window, TARGETS)
            np.testing.assert_array_equal(cropped[:, window - 1], trajectory[:, 31])
            np.testing.assert_array_equal(cropped[:, window:], trajectory[:, 32:])
        with self.assertRaises(ValueError):
            aligned_views(trajectory[:, 1:], 8)

    def test_frozen_rules_distinguish_optimal_validation_and_compute(self):
        grid = [
            {
                "k": "1.5",
                "model": "mlp",
                "window": str(w),
                "lr": str(rate),
                "projection_macs": w * 500,
                "rollout_rmse_mean": 1 / w + abs(rate - 0.008),
            }
            for w, rate in product(WINDOWS, RATES)
        ]
        plan = choose(grid)
        choices = {r["policy"]: (int(r["window"]), float(r["lr"])) for r in plan}
        self.assertEqual(choices["fixed"], (8, 0.002))
        self.assertEqual(choices["rate"], (8, 0.008))
        self.assertEqual(choices["mac_limited"], (8, 0.008))
        self.assertEqual(choices["joint"], (32, 0.008))
        jobs = jobs_for(1.5, ["mlp"], plan)
        self.assertEqual(len(jobs), 3)
        test = [
            {
                "k": "1.5",
                "seed": str(s),
                "model": m,
                "window": str(w),
                "lr": str(rate),
                "rollout_rmse": 0.3 if w == 32 else 0.1,
            }
            for (m, w, rate), s in product(jobs, (911, 912))
        ]
        selected = selected_records(test, plan)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(contrasts(selected)), 3)
        self.assertEqual(
            next(r for r in contrasts(selected) if r["policy"] == "joint")["losses"], 2
        )

    def test_timing_repeats_use_only_same_fully_covered_seeds(self):
        runs = [
            {
                "k": "1.5",
                "budget": "2s",
                "seed": s,
                "model": m,
                "rollout_rmse": i,
                "valid_steps": 1,
                "epochs": 2,
                "elapsed": 1.5,
            }
            for s in ("601", "602")
            for i, m in enumerate(LEARNED)
        ]
        repeat = [{**r, "rollout_rmse": 17 - r["rollout_rmse"]} for r in runs[:-1]]
        results, by_model = matched_sessions(runs, repeat)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["paired"], 1)
        self.assertAlmostEqual(results[0]["spearman_rmse"], -1)
        self.assertEqual(len(by_model), len(LEARNED))
