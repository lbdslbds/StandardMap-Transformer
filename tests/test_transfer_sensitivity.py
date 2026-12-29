import unittest
from statistics import correlation, fmean

import numpy as np

from scripts.observed_data import STATIONS
from scripts.transfer_protocol import BUDGETS, CASES, REPEATS
from scripts.transfer_sensitivity import compare, correlations, indexed, summarize


def grid(cases):
    return [
        {
            "task": task,
            "seed": config[2] + i,
            "model": f"m{j}" if j else "linear",
            "budget": cap,
            "status": "ok",
            "one_step_mse": j,
            "rollout_rmse": 10 - j if task in STATIONS else j,
            "valid_steps": 10 - j,
            "elapsed": 10 - j,
        }
        for task, config in cases.items()
        for i in range(REPEATS)
        for j in range(10)
        for cap in BUDGETS
    ]


class TransferSensitivityTests(unittest.TestCase):
    def test_completeness_includes_linear_and_preserves_unrelated_periods(self):
        sim, obs = grid(CASES), grid(STATIONS)
        for sample, task, seed in [(sim, "harper", 1501), (obs, "tide", 2305)]:
            row = next(
                x for x in sample if x["task"] == task and x["seed"] == seed and x["budget"] == "4s"
            )
            self.assertEqual(row["model"], "linear")
            row["status"] = "no_epoch"
        results = list(compare(sim, obs, draws=40))
        self.assertEqual(len(results), 18)
        for r in results:
            station = r["study"] == "measured"
            lost = r["budget"] == "4s"
            reverse = station and r["metric"] == "rollout_rmse"
            self.assertEqual(r["source_repeats"], 12 - (lost and not station))
            self.assertEqual(r["target_repeats"], 12 - lost)
            self.assertEqual(r["without_9_target_repeats"], 12 - lost - (not station))
            for key in ("mean_spearman", "mean_low", "mean_high", "without_9_spearman"):
                self.assertAlmostEqual(r[key], -1 if reverse else 1)
            for key in ("difference", "difference_low", "difference_high"):
                self.assertAlmostEqual(r[key], -2 if reverse else 2)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            indexed(sim[:-1], CASES)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            indexed([*sim, sim[-1]], CASES)

    def test_paired_draws_keep_linked_rank_reversals_and_actual_interruption_index(self):
        # All tasks reverse ordering together in repeat 9. A paired resample
        # must stay perfectly aligned even if it draws that repeat many times.
        values = np.array([[1, 2, 3], [4, 2, 1], [1, 2, 3]], dtype=float)
        src = np.stack([values] * 3)
        speed = np.ones_like(src) * [1, 2, 3]
        target = np.stack([values] * 2)
        paired = summarize(src, speed, target, [7, 9, 12], True, draws=100)
        self.assertAlmostEqual(paired["mean_low"], 1)
        self.assertAlmostEqual(paired["without_9_speed_spearman"], 1)
        separate = summarize(src, speed, target, [7, 9, 12], False, draws=100)
        self.assertLess(separate["mean_low"], 0)
        self.assertEqual(separate["without_9_target_repeats"], 3)
        self.assertLess(separate["without_9_speed_spearman"], 1)
        self.assertEqual(separate, summarize(src, speed, target, [7, 9, 12], False, draws=100))
        with self.assertRaisesRegex(ValueError, "misaligned"):
            summarize(src, speed, target[:, :2], [7, 9, 12], True)

    def test_each_draw_recomputes_tied_mean_ranks_before_correlating(self):
        rng = np.random.default_rng(21)
        src = rng.integers(1, 5, (3, 5, 9))
        speed = rng.integers(1, 5, (3, 5, 9))
        dst = rng.integers(1, 5, (6, 4, 9))
        a = np.array([[2, 2, 0, 1, 4], [0, 4, 3, 1, 1]])
        b = np.array([[0, 1, 0, 2], [1, 2, 2, 3]])
        for source, actual in zip((src, speed), correlations(src, speed, dst, a, b), strict=True):
            for i, (left, right) in enumerate(zip(a, b, strict=True)):
                positions = []
                for matrix in source:
                    totals = list(matrix[left].sum(0))
                    positions.append(
                        [sum(x < v for x in totals) + (1 + totals.count(v)) / 2 for v in totals]
                    )
                avg = [fmean(row) for row in zip(*positions, strict=True)]
                for j, matrix in enumerate(dst):
                    expected = correlation(avg, list(matrix[right].sum(0)), method="ranked")
                    self.assertAlmostEqual(actual[j, i], expected)
