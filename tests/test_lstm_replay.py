import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.replay_lstm import LSTM_EVAL, apply_replays, check_trace, validate_scores


class ReplayTests(unittest.TestCase):
    def test_loss_and_selected_epoch_must_match_the_saved_training(self):
        records = [{"epochs": "2", "best_epoch": "1", "budget": "4s"}]
        history = [
            {"epochs": "1", "train_loss": ".13", "val_loss": ".15"},
            {"epochs": "2", "train_loss": ".1", "val_loss": ".18"},
        ]
        losses = [(0.13, 0.15), (0.1, 0.18)]
        self.assertEqual(check_trace(records, history, losses)["max_train_loss_delta"], 0)
        for bad in (losses[:1], [(0.12, 0.15), losses[1]], [losses[0], (0.1, float("nan"))]):
            with self.assertRaises(ValueError):
                check_trace(records, history, bad)
        with self.assertRaisesRegex(ValueError, "selected epoch"):
            check_trace([dict(records[0], best_epoch="2")], history, losses)

    def test_agreement_is_required_with_both_original_and_cpu(self):
        old = dict(
            task="tide",
            seed="2301",
            budget="4s",
            one_step_mse=0.004,
            rollout_rmse=3.8,
            valid_steps=0.2,
        )
        scores = dict(
            native_one_step_mse=0.004,
            native_rollout_rmse=3.8,
            native_valid_steps=0.2,
            guarded_one_step_mse=0.004,
            guarded_first_max_error=1e-6,
            guarded_rollout_rmse=0.4,
            guarded_valid_steps=7,
            cpu_one_step_mse=0.004,
            cpu_rollout_rmse=0.400001,
            cpu_valid_steps=7,
        )
        validate_scores(old, scores)
        for field in (
            "guarded_one_step_mse",
            "native_valid_steps",
            "guarded_first_max_error",
            "cpu_valid_steps",
            "cpu_rollout_rmse",
            "cpu_one_step_mse",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_scores(old, {**scores, field: 10})

    def test_replay_changes_only_univariate_lstm_rollouts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / "settings.json"
            config.write_text(json.dumps({"tasks": ["tide"]}), encoding="utf-8")
            row = dict(
                task="tide",
                seed="2301",
                features="1",
                model="lstm",
                elapsed="3.8",
                one_step_mse=".005",
                rollout_rmse="3.8",
                valid_steps="0.2",
            )
            raw = [row.copy(), dict(row, model="gru"), dict(row, features="4", task="standard_15")]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                apply_replays(root, raw)
            scores = [{"guarded_rollout_rmse": 0.4, "guarded_valid_steps": 7}]
            with (
                patch("scripts.replay_lstm.REPEATS", 1),
                patch("scripts.replay_lstm.validate_bundle", return_value=scores),
            ):
                self.assertEqual(apply_replays(root, raw), scores)
            self.assertEqual(
                raw[0], dict(row, rollout_rmse="0.4", valid_steps="7", rollout_source="replay")
            )
            for entry in raw[1:]:
                self.assertEqual(entry["rollout_source"], "direct")
                self.assertEqual(entry["rollout_rmse"], "3.8")
            config.write_text(json.dumps({"univariate_lstm_eval": LSTM_EVAL}), encoding="utf-8")
            fresh = [row.copy()]
            self.assertEqual(apply_replays(root, fresh), [])
            self.assertEqual(fresh, [dict(row, rollout_source="direct")])
