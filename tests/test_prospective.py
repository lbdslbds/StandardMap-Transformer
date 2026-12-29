import itertools
import math
import unittest

import numpy as np
import torch

from scripts.diagnose_transfer import diagnose
from scripts.held_out_systems import SEEDS, data, delayed, henon_step, rossler_rhs
from scripts.run_lorenz import rk4
from scripts.run_scaling import LEARNED
from scripts.shortlist import SOURCE, compare, plans
from standard_map.compute import projection_macs
from standard_map.models import build_backbone


class ProspectiveTests(unittest.TestCase):
    def test_original_intervals_and_spread_across_trajectories(self):
        actual = torch.tensor([-1.0, 1.0]).reshape(2, 1, 1).expand(2, 50, 1)
        prediction = actual.clone()
        prediction[:, 5:10] = 0
        prediction[:, 10:] = 0.5
        runs = diagnose(prediction, actual)
        self.assertEqual([r["start"] for r in runs], [1, 2, 6, 11, 21])
        self.assertAlmostEqual(runs[2]["rollout_rmse"], math.sqrt(0.5))
        self.assertEqual(runs[2]["block_rmse"], 1)
        self.assertEqual(runs[-1]["valid_steps"], 5)
        self.assertEqual(runs[-1]["target_spread"], 1)
        self.assertEqual(runs[-1]["prediction_rms"], 0.5)
        self.assertEqual(runs[-1]["prediction_spread"], 0)
        with self.assertRaises(ValueError):
            diagnose(prediction, actual[:, :-1])
        prediction[0, 35] = torch.inf
        with self.assertRaises(FloatingPointError):
            diagnose(prediction, actual)

    def test_map_and_flow(self):
        np.testing.assert_allclose(henon_step(np.array([1.0, 0.3])), [-0.1, 0.3])
        np.testing.assert_allclose(rossler_rhs(np.array([1.0, 2.0, 3.0])), [-5, 1.4, -13.9])
        x = (5.7 - math.sqrt(5.7**2 - 4 * 0.2 * 0.2)) / 2
        fixed = np.array([x, -x / 0.2, x / 0.2])
        np.testing.assert_allclose(rk4(fixed, 0.01, rossler_rhs), fixed, atol=1e-13)

    def test_delay_ring_and_second_stage(self):
        start = np.array([[0.8], [1.0]])
        sample = delayed(start, 400, 0, stride=1)
        # Reference computes the entire grid, independently of the circular buffer.
        u = [0.8] * 171
        for _ in range(400):
            first = 0.2 * u[-171] / (1 + u[-171] ** 10) - 0.1 * u[-1]
            second = 0.2 * u[-170] / (1 + u[-170] ** 10) - 0.1 * (u[-1] + 0.1 * first)
            u.append(u[-1] + 0.05 * (first + second))
        np.testing.assert_allclose(sample[0, :, 0], u[171:], rtol=1e-12)
        np.testing.assert_allclose(sample[1, :, 0], 1.0)
        np.testing.assert_allclose(delayed(start, 4, 20), sample[:, 39:100:20])
        with self.assertRaises(ValueError):
            delayed(start, 1, 0, dt=0.3)

    def test_independent_splits_and_training_standardization(self):
        for name in SEEDS:
            with self.subTest(name=name):
                a = data(name, 42, 5, 2, 3, 10, burn=4)
                b = data(name, 42, 5, 6, 4, 10, burn=4)
                np.testing.assert_allclose(a[0].mean(axis=(0, 1)), 0, atol=1e-12)
                np.testing.assert_allclose(a[0].std(axis=(0, 1)), 1)
                for i in range(3):
                    np.testing.assert_allclose(a[i], b[i][: len(a[i])])
                np.testing.assert_allclose(a[-2:], b[-2:])

    def test_all_models_accept_each_feature_count(self):
        for name, features in itertools.product(LEARNED, (1, 2, 3)):
            with self.subTest(name=name, features=features):
                model = build_backbone(name, 8, 8, 1, 2, 0.05, features)
                output = model(torch.randn(4, 8, features))
                self.assertEqual(output.shape, (4, features))
                self.assertTrue(torch.isfinite(output).all())
                cost = projection_macs(name, 8, 8, 1, features=features)
                self.assertGreater(cost, 0)
                if name == "linear":
                    self.assertEqual(cost, 8 * features**2)

    def test_decide_before_testing_and_charge_all_candidates(self):
        rows = {
            n: dict(val_rollout_rmse=i, projection_macs=i + 1)
            for i, n in enumerate(sorted(LEARNED))
        }
        table = plans(rows)
        self.assertEqual(len(table), 121)
        scored = {
            n: dict(
                **r,
                rollout_rmse=10 - r["val_rollout_rmse"],
                valid_steps=5,
                train_seconds=3,
                validation_seconds=1,
                train_forward_gmacs=r["projection_macs"],
            )
            for n, r in rows.items()
        }
        self.assertEqual(table, plans(scored))
        report = {r["model"]: r for r in compare(table, scored)}
        self.assertEqual(report["all"]["chosen"], sorted(rows)[0])
        self.assertEqual(report["all"]["rollout_rmse"], 10)
        self.assertEqual(report["all"]["train_seconds"], 30)
        self.assertEqual(report["standard_map"]["chosen"], min(SOURCE))
        self.assertEqual(report["random"]["combinations"], 120)
        self.assertEqual(report["random"]["train_seconds"], 9)
        cap = sum(rows[m]["projection_macs"] for m in SOURCE)
        self.assertLessEqual(report["random_capped"]["train_forward_gmacs"], cap)
        self.assertEqual(
            report["random_capped"]["combinations"],
            sum(r["projection_macs"] <= cap for r in table if len(r["candidates"].split()) == 3),
        )

    def test_ties_use_id_and_do_not_read_testing_or_runtime(self):
        rows = {n: dict(val_rollout_rmse=0.5, projection_macs=4) for n in LEARNED}
        for row in plans(rows):
            self.assertEqual(row["chosen"], min(row["candidates"].split()))
        with self.assertRaises(ValueError):
            plans({})
