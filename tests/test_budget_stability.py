import copy
import unittest

from scripts.budget_stability import STUDIES, compare
from scripts.transfer_protocol import BUDGETS, SOURCES


def sample():
    records = {}
    for study, tasks in STUDIES.items():
        rows = []
        for task, (_, _, first, _) in tasks.items():
            for index in range(12):
                for model in range(10):
                    for cap in BUDGETS:
                        correct = task in SOURCES or index < 6
                        value = model if correct else 10 - model
                        rows.append(
                            {
                                "task": task,
                                "budget": cap,
                                "seed": first + index,
                                "model": f"m{model}" if model else "linear",
                                "status": "ok",
                                "elapsed": (index + 1) * (model + 1) if cap == "16ep" else 2,
                                "epochs": 12 - index,
                                "one_step_mse": value,
                                "rollout_rmse": value + 1,
                                "valid_steps": 50 - value,
                            }
                        )
        records[study] = rows
    return records


class RuntimeTests(unittest.TestCase):
    def test_runtime_groups_ignore_accuracy_and_compare_opposite_rankings(self):
        data = sample()
        times, correlations = compare(data)
        self.assertEqual(len(times), 24)
        self.assertEqual(len(correlations), 216)
        for r in times:
            self.assertEqual(r["half"], "faster" if r["repeat"] <= 6 else "slower")
        for r in correlations:
            self.assertEqual(r["source_runs"], 6)
            self.assertEqual(r["target_runs"], 6)
            self.assertAlmostEqual(r["spearman"], 1 if r["target_half"] == "faster" else -1)
        changed = copy.deepcopy(data)
        for rows in changed.values():
            for r in rows:
                r["one_step_mse"] = 100 - r["one_step_mse"]
        self.assertEqual(times, compare(changed)[0])

    def test_common_source_folds_for_both_time_and_epoch_comparison(self):
        data = sample()
        trial = next(
            r
            for r in data["simulated"]
            if r["task"] == SOURCES[1] and r["budget"] == "8s" and r["model"] == "linear"
        )
        trial.update(status="no_epoch", epochs=0)
        _, correlations = compare(data)
        for r in correlations:
            self.assertEqual(r["source_runs"], 5 if r["source_half"] == "faster" else 6)
            self.assertEqual(r["target_runs"], 6)

    def test_reject_missing_fixed_cost_measurement(self):
        data = sample()
        data["measured"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete timing"):
            compare(data)
