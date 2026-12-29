"""Adversarial checks of the validation-only resource planner."""

import unittest

from scripts.deployment import Goal, evaluate, latency_sensitivity


def grid():
    rows, latency = [], []
    # A quick training run with costly inference and a slow training run with cheap inference.
    for name, train, ms, val, memory in (("mlp", 1, 100, 0.4, 1), ("gru", 3, 10, 0.45, 8)):
        latency.append(
            dict(
                model=name,
                parameters=18,
                device="xpu",
                horizon=50,
                batch=128,
                size="p18",
                p50_ms=ms,
            )
        )
        for seed in (1, 2, 3):
            rows.append(
                dict(
                    k=0.2,
                    model=name,
                    seed=seed,
                    parameters=18,
                    budget=18,
                    factor=1,
                    epochs=2,
                    train_seconds=train,
                    train_forward_gmacs=train * 2,
                    update_peak_mib=memory,
                    val_rollout_rmse=val,
                    rollout_rmse=val + seed / 20,
                    valid_steps=10,
                )
            )
    return rows, latency


class DeploymentTests(unittest.TestCase):
    def test_workload_can_change_the_cheapest_plan(self):
        rows, prices = grid()
        low, _, low_plans = evaluate(rows, prices, Goal(0.2, 0.5, paths=128))
        high, _, high_plans = evaluate(rows, prices, Goal(0.2, 0.5, paths=12800))
        self.assertEqual([p["model"] for p in low_plans if p["chosen"]], ["mlp"])
        self.assertEqual([p["model"] for p in high_plans if p["chosen"]], ["gru"])
        self.assertAlmostEqual(low[-1]["total_s_mean"], 1.1)
        self.assertAlmostEqual(high[-1]["total_s_mean"], 4.0)
        self.assertEqual((low[-1]["hits"], high[-1]["hits"]), (2, 1))

    def test_holding_out_also_hides_timing_and_validation(self):
        rows, prices = grid()
        goal = Goal(0.2, 0.5, paths=128)
        _, before, _ = evaluate(rows, prices, goal)
        for row in rows:
            row["rollout_rmse"] = 10
            if row["seed"] == 1 and row["model"] == "mlp":
                row.update(train_seconds=900, val_rollout_rmse=11)
        _, after, _ = evaluate(rows, prices, goal)

        def pick(items):
            return next(r for r in items if r["seed"] == 1 and r["chosen"])

        self.assertEqual(pick(after)["model"], pick(before)["model"])
        self.assertAlmostEqual(pick(after)["expected_total_s"], 1.1)
        self.assertAlmostEqual(pick(after)["total_s"], 900.1)
        self.assertEqual(pick(after)["hit"], 0)

    def test_all_seeds_rule_and_no_plan(self):
        rows, prices = grid()
        for row in rows:
            if row["seed"] == 1:
                row["val_rollout_rmse"] = 0.51
        permissive = evaluate(rows, prices, Goal(0.2, 0.5))[0][-1]
        strict, _, plans = evaluate(rows, prices, Goal(0.2, 0.5, rule="all"))
        self.assertEqual(permissive["runs"], 3)
        self.assertEqual(strict[-1]["runs"], 1)
        self.assertFalse(any(row["chosen"] for row in plans))
        totals, held, _ = evaluate(rows, prices, Goal(0.2, 0.1))
        self.assertTrue(all(r["status"] == "no_candidate" and r["hit"] is None for r in held))
        self.assertTrue(all(s["runs"] == 0 and s["total_s_mean"] is None for s in totals))

    def test_combined_limits(self):
        rows, prices = grid()
        for limits in (dict(max_gmacs=2), dict(max_update_mib=1)):
            summary, _, _ = evaluate(rows, prices, Goal(0.2, 0.5, **limits))
            self.assertEqual(next(r for r in summary if r["model"] == "mlp")["selected"], 3)
        summary, _, _ = evaluate(rows, prices, Goal(0.2, 0.5, max_batch_ms=10, max_update_mib=1))
        self.assertEqual(summary[-1]["runs"], 0)

    def test_reprice_without_changing_accuracy(self):
        rows, prices = grid()
        trials = [{**p, "trial": i} for i in (1, 2, 3) for p in prices]
        trials[0]["p50_ms"] = 1
        plans = latency_sensitivity(rows, trials, Goal(0.2, 0.5))
        self.assertEqual([r["model"] for r in plans], ["mlp", "gru", "gru"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            latency_sensitivity(rows, [*trials, trials[0]], Goal(0.2, 0.5))

    def test_invalid_inputs(self):
        for goal in (dict(paths=3), dict(max_gmacs=float("inf")), dict(max_batch_ms=-1)):
            with self.assertRaises(ValueError):
                Goal(0.2, 0.5, **goal)
        rows, prices = grid()
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            evaluate(rows[1:], prices, Goal(0.2, 0.5))
        prices[0]["parameters"] = 99
        with self.assertRaisesRegex(ValueError, "Parameter mismatch"):
            evaluate(rows, prices, Goal(0.2, 0.5))
