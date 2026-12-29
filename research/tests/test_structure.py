import unittest

import numpy as np

from scripts.structure import fit_k, score, single_precision
from standard_map.data import generate_standard_map_data, simulate


class StructuralControlTests(unittest.TestCase):
    def test_train_only_fit_recovers_large_signed_periodic_kicks(self):
        for k in (-5, 0, 0.2, 1.5, 7):
            with self.subTest(k=k):
                states = generate_standard_map_data(k, 48, 96, seed=42)
                estimate, gap = fit_k(states.astype(np.float32))
                self.assertLess(abs(k) * gap, np.pi)
                self.assertAlmostEqual(estimate, k, places=5)
                # The seven initial states before the first predictor input's final
                # state must not add any training targets to the regression.
                states[:, :7] = 0.0
                self.assertEqual(fit_k(states.astype(np.float32))[0], estimate)
        with self.assertRaises(ValueError):
            fit_k(np.ones((4, 96, 2)))
        with self.assertRaises(ValueError):
            fit_k(np.ones((2, 8, 2)))

    def test_single_precision_updates_do_not_mutate_the_initial_state(self):
        start = np.array([[1.5, 0.1], [5.0, 6.0]])
        before = start.copy()
        pred = single_precision(start, 0.7, 3)
        self.assertEqual(pred.dtype, np.float32)
        np.testing.assert_allclose(pred, simulate(start, 0.7, 3)[:, 1:], atol=3e-6)
        np.testing.assert_array_equal(start, before)

    def test_circular_threshold_and_censoring(self):
        truth = np.zeros((2, 500, 2))
        pred = truth + 2 * np.pi
        pred[0, 50] += 0.5
        first, last = score(pred, truth)
        self.assertEqual(first["valid_through_horizon"], 1)
        self.assertEqual(last["valid_through_horizon"], 0.5)
        self.assertEqual(last["valid_steps"], 275)
        self.assertAlmostEqual(last["rollout_rmse"], 0.5 / np.sqrt(1000))
