import unittest
from itertools import product

from scripts.calibration_stability import analyze


class CalibrationStabilityTests(unittest.TestCase):
    def test_one_seed_can_change_eligibility_and_the_selected_window(self):
        key = dict(model="ssm", budget="4s", k="1.5")
        rows = []
        for seed, window, rate in product(range(4), (1, 8, 32), (0.0005, 0.002, 0.008)):
            eligible = window != 32 or rate != 0.002 or seed != 0
            loss = 1 / window + (rate != 0.002)
            rows.append(
                {
                    **key,
                    "seed": seed,
                    "window": window,
                    "lr": rate,
                    "projection_macs": window * 40,
                    "status": "ok" if eligible else "no_epoch",
                    "rollout_rmse": loss if eligible else "",
                }
            )
        plans = [{**key, "window": 8, "lr": 0.002, "validation_rmse": 1 / 8, "candidates": 8}]
        (summary,), details = analyze(rows, plans)
        self.assertEqual(summary["same_lr"], 4)
        self.assertEqual(summary["matches"], 3)
        self.assertEqual(summary["same_window"], 3)
        self.assertAlmostEqual(summary["runner_up_gap"], 1 - 1 / 8)
        self.assertEqual([d["window"] for d in details], [32, 8, 8, 8])
        with self.assertRaises(ValueError):
            analyze(rows[:35], plans)
        with self.assertRaises(ValueError):
            analyze(rows, [{**plans[0], "window": 32}])
