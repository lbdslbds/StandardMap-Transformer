import itertools
import unittest

import numpy as np

from scripts.dashboard import number_or_text
from scripts.export_resources import choose_settings, scaling_effects, selected_summary
from scripts.run_scaling import BUDGETS, EPOCHS, SEEDS
from scripts.screening import evaluate
from scripts.stats import paired_effect, pareto_front, ranks, spearman, summarize, transfer
from scripts.time_selection import hold_out, replay


class StudyTests(unittest.TestCase):
    def test_search_charges_training_paths_once_and_reserves_final_fit(self):
        rows = [
            dict(
                k=1.5,
                model="mlp",
                budget=BUDGETS[0],
                seed=seed,
                factor=factor,
                epochs=epoch,
                val_rollout_rmse=1 / epoch + 1 / factor,
                train_seconds=epoch,
                train_forward_gmacs=5 * epoch,
                single_ms=1,
                rollout_rmse=3,
                one_step_mse=1,
                valid_steps=5,
            )
            for seed, factor, epoch in itertools.product(range(3), (1, 8), (1, 2))
        ]
        # No cherry-picking one of two equally expensive settings to fit the cap.
        with self.assertRaisesRegex(ValueError, "No complete"):
            choose_settings(rows, total_gmacs=24)
        with self.assertRaises(ValueError):
            choose_settings(rows, 10, total_gmacs=100)
        early = choose_settings(rows, total_gmacs=49)
        late = choose_settings(rows, total_gmacs=50)
        for picks, n in ((early, 1), (late, 2)):
            self.assertEqual(len(picks), 3)
            for pick in picks:
                self.assertEqual(pick["candidates"], n * 2)
                self.assertEqual(pick["calibration_gmacs"], 20 * n)
                self.assertEqual(pick["total_forward_gmacs"], 25 * n)
                self.assertEqual(pick["total_train_seconds"], 5 * n)
                self.assertEqual(pick["epochs"], n)
                self.assertEqual(pick["factor"], 8)
        self.assertEqual(selected_summary(late)[0]["total_forward_gmacs_mean"], 50)

    def test_identical_noninteger_costs_have_zero_deviation(self):
        rows = [{"seed": s, "cost": 0.1} for s in range(6)]
        (entry,) = summarize(rows, (), ("cost",))
        self.assertEqual(entry["cost_std"], 0.0)

    def test_interactions_at_equal_updates_remove_a_pure_optimization_effect(self):
        rows = []
        for seed, budget, factor in itertools.product(SEEDS, BUDGETS, (1, 8)):
            for epochs in EPOCHS[factor]:
                updates = 6 * epochs * factor
                # No true dataset effect. Training longer helps the large model more.
                error = 1 - updates * (2 if budget == BUDGETS[1] else 1) / 4096
                rows.append(
                    {
                        "k": 1.5,
                        "model": "mlp",
                        "budget": budget,
                        "factor": factor,
                        "seed": seed,
                        "epochs": epochs,
                        "rollout_rmse": error,
                        "one_step_mse": error,
                        "valid_steps": 1 - error,
                    }
                )
        effects = [r for r in scaling_effects(rows) if r["metric"] == "rollout_rmse"]
        matched = [r for r in effects if r["comparison"] == "interaction_equal_updates"]
        self.assertEqual({r["matched_updates"] for r in matched}, {96, 192, 384, 768})
        self.assertTrue(all(r["delta"] == 0 and r["ties"] == len(SEEDS) for r in matched))
        same_epochs = [r for r in effects if r["comparison"] == "data_parameter_interaction"]
        self.assertEqual({r["epochs"] for r in same_epochs}, {2, 8, 16})
        self.assertTrue(all(r["delta"] < 0 for r in same_epochs))

    def test_time_selection_never_switches_to_a_more_convenient_held_out_path(self):
        rows = []
        for seed, name, budget, epoch in itertools.product(
            [1, 2, 3], ["ssm", "mlp"], BUDGETS, [2, 16]
        ):
            # Only the held-out seed is slow on the more accurate large model.
            large = budget == BUDGETS[1]
            slow = seed == 1 and large and name == "ssm"
            rows.append(
                {
                    "k": 1.5,
                    "model": name,
                    "budget": budget,
                    "factor": 1,
                    "seed": seed,
                    "epochs": epoch,
                    "val_rollout_rmse": (50 if slow else 1 if large else 2) / epoch,
                    "rollout_rmse": 100 if slow else 1,
                    "one_step_mse": 1,
                    "valid_steps": 3,
                    "train_seconds": epoch * (1 if slow else 0.25),
                    "train_forward_gmacs": 20,
                    "single_ms": 0.5,
                }
            )
        ssm = [r for r in rows if r["model"] == "ssm"]
        result = hold_out(ssm, 1, 4)
        self.assertEqual(result["budget"], BUDGETS[1])
        self.assertEqual(result["planned_epochs"], 16)
        self.assertEqual(result["status"], "earlier")
        self.assertEqual(result["epochs"], 2)
        self.assertEqual(result["rollout_rmse"], 100)
        self.assertEqual(hold_out(ssm, 1, 1)["status"], "no_checkpoint")
        self.assertEqual(hold_out(ssm, 1, 0.1)["status"], "no_candidate")
        summary, attempts = replay(rows, BUDGETS[1], limits=(0.1, 1, 4))
        self.assertEqual([r["runs"] for r in summary], [0, 0, 2, 2, 3, 3])
        self.assertEqual(len(attempts), 18)
        self.assertTrue(
            all(float(r["train_seconds"]) <= r["limit_seconds"] for r in attempts if r["epochs"])
        )

    def test_screening_measures_misses_without_revising_the_source_shortlist(self):
        names = ["a", "b", "c", "linear"]
        source = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
        rows = [{"model": name, "seed": 101, "rollout_rmse": 4 - i} for i, name in enumerate(names)]
        result = evaluate(names, source, rows)
        self.assertEqual(result["source_candidates"], "a b c")
        self.assertEqual(result["covers_best"], 0)
        self.assertEqual(result["overlap"], 2)
        self.assertAlmostEqual(result["spearman"], -1)
        self.assertAlmostEqual(result["shortlist_best_gap"], 1)
        self.assertAlmostEqual(result["random_shortlist_expected_gap"], 0.25)
        self.assertIsNone(evaluate(names, source, rows[:-1]))
        with self.assertRaisesRegex(ValueError, "reused"):
            evaluate(names, source, [{**row, "seed": 107} for row in rows])

    def test_dashboard_keeps_tiny_free_rotor_errors(self):
        self.assertEqual(number_or_text("3.1415926e-14"), 3.1415926e-14)
        self.assertIsNone(number_or_text(""))
        self.assertEqual(number_or_text("0.0"), 0)
        self.assertIs(number_or_text("False"), False)

    def test_ties_and_bootstrap_retain_whole_model_orderings(self):
        np.testing.assert_array_equal(ranks([5, 5, 3, 7]), [2.5, 2.5, 1, 4])
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1)
        with self.assertRaises(ValueError):
            spearman([1, 1, 1], [3, 2, 1])
        src = np.tile([2, 1, 4, 3], (3, 6, 1))
        dst = np.tile([3, 4, 1, 2], (5, 1))
        stats, _, _ = transfer(src, dst, repeats=100)
        for value in stats.values():
            self.assertAlmostEqual(value, -1)
        change = paired_effect(np.ones(6), repeats=30)
        self.assertEqual(change["negative"], 0)
        self.assertEqual(change["seed_bootstrap_low"], 1)

    def test_pareto_keeps_true_ties_and_removes_equal_cost_worse_points(self):
        rows = [
            {"time": t, "error": e} for t, e in [(1, 5), (1, 5), (1, 6), (2, 5), (2, 4), (3, 8)]
        ]
        self.assertEqual(
            pareto_front(rows, "time", "error"), [True, True, False, False, True, False]
        )

    def test_setting_choice_cannot_use_held_out_validation_or_test_scores(self):
        data = []
        small, large = BUDGETS
        for seed, budget in itertools.product((1, 2, 3), BUDGETS):
            data.append(
                {
                    "k": 1.5,
                    "model": "mlp",
                    "factor": 8 if budget == large else 1,
                    "epochs": 16,
                    "seed": seed,
                    "budget": budget,
                    "val_rollout_rmse": (0.0 if seed == 1 else 1.0)
                    if budget == small
                    else (9.0 if seed == 1 else 0.5),
                    "rollout_rmse": 0.01 if budget == small else 8.0,
                    "train_seconds": 1.0,
                    "train_forward_gmacs": 64.0 if budget == small else 80.0,
                    "single_ms": 1.0,
                    "valid_steps": 5,
                    "one_step_mse": 0.1,
                }
            )
        selections = choose_settings(data)
        self.assertEqual([r["budget"] for r in selections], [large, small, small])
        self.assertEqual(selections[0]["rollout_rmse"], 8.0)
        summary = selected_summary(selections)[0]
        self.assertEqual(summary["large_picks"], 1)
        self.assertEqual(summary["extra_data_picks"], 1)
        self.assertEqual(summary["candidates"], 2)
        capped = choose_settings(data, max_gmacs=64)
        self.assertEqual([r["budget"] for r in capped], [small] * 3)
        self.assertEqual(selected_summary(capped)[0]["candidates"], 1)
        with self.assertRaisesRegex(ValueError, "No configuration"):
            choose_settings(data, max_gmacs=63)
        with self.assertRaises(ValueError):
            summarize(data, ("k", "model"), ("rollout_rmse",))

    def test_summary_treats_whole_training_seeds_as_units(self):
        rows = [
            {"model": "ssm", "seed": seed, "metric": value} for seed, value in enumerate((1, 2, 3))
        ]
        out = summarize(rows, ("model",), ("metric",))[0]
        self.assertEqual(out["runs"], 3)
        self.assertAlmostEqual(out["metric_std"], np.sqrt(2 / 3))
