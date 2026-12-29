import math
import unittest

import torch

from scripts.scale_long import HORIZONS, OFFSET, check_case
from standard_map.long_horizon import score_horizons


class LongHorizonTests(unittest.TestCase):
    def test_scale_replay_rejects_changed_test_seeds_and_missing_blocks(self):
        cfg = dict(
            models=["mlp"],
            seeds=[501],
            k=1.5,
            train_multiplier=8,
            train_count=1224,
            parameter_budget=233782,
        )
        identity = dict(
            model="mlp",
            k=1.5,
            factor=8,
            train_count=1224,
            updates=768,
            seed=501,
            test_seed=501 + OFFSET,
            test_trajectories=128,
            budget=233782,
        )
        target = torch.zeros(128, 500, 2)
        errors, valid = score_horizons(target + 0.1, target, HORIZONS, [0.3])
        rows = [{**identity, **e, **v} for e, v in zip(errors, valid, strict=True)]
        check_case(rows, cfg)
        for key, bad in (
            ("test_seed", 501),
            ("updates", 1536),
            ("block_start", 501),
            ("block_rmse", 3),
            ("valid_steps", -1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_case([*rows[:-1], {**rows[-1], key: bad}], cfg)
        with self.assertRaises(ValueError):
            check_case(rows[1:], cfg)

    def test_blocks_separate_late_errors_from_prefix_and_first_failures(self):
        actual = torch.zeros(2, 4, 2)
        pred = actual.clone()
        pred[0, 1] = 0.4
        pred[1, 2:] = 1.0
        scores, span = score_horizons(pred, actual, [2, 4], [0.3, 0.5])
        self.assertAlmostEqual(scores[0]["rollout_rmse"], 0.2, places=6)
        self.assertAlmostEqual(scores[1]["block_rmse"], math.sqrt(0.5), places=6)
        self.assertAlmostEqual(scores[1]["rollout_rmse"], math.sqrt(2.16 / 8), places=6)
        self.assertEqual(scores[1]["block_start"], 3)
        self.assertEqual([row["valid_steps"] for row in span], [1.5, 2, 1.5, 3])
        self.assertEqual([row["valid_through_horizon"] for row in span], [0.5, 1, 0, 0.5])

    def test_swapping_forecasts_breaks_tracking_but_preserves_the_ensemble(self):
        actual = torch.tensor([[[0.0, 0.0]], [[math.pi, math.pi]]])
        scores, _ = score_horizons(actual.flip(0), actual, [1], [0.3])
        self.assertEqual(scores[0]["block_moment_gap"], 0)
        self.assertAlmostEqual(scores[0]["block_cosine"], -1)
        self.assertAlmostEqual(scores[0]["block_rmse"], math.pi, places=6)
        with self.assertRaises(ValueError):
            score_horizons(actual, actual, [2], [0.3])
