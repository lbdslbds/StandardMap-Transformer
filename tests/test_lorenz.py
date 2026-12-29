import math
import unittest

import numpy as np
import torch

from scripts.run_lorenz import make_data, rhs, rk4
from scripts.run_scaling import LEARNED
from standard_map.models import build_backbone


class LorenzTests(unittest.TestCase):
    def test_equilibria_and_vector_field(self):
        root = math.sqrt(72)
        fixed = np.array([[0, 0, 0], [root, root, 27], [-root, -root, 27]])
        np.testing.assert_allclose(rk4(fixed), fixed, atol=1e-12)
        np.testing.assert_allclose(rhs(np.ones(3)), [0, 26, -5 / 3])

    def test_short_interval_converges_under_step_halving(self):
        def integrate(n):
            x = np.array([-5.0, 0.1, 24.3])
            for _ in range(n):
                x = rk4(x, 0.1 / n)
            return x

        coarse, fine, reference = (integrate(n) for n in (10, 20, 40))
        self.assertLess(np.linalg.norm(fine - reference), np.linalg.norm(coarse - fine) / 10)

    def test_only_training_statistics_are_used(self):
        a, b, c, mean, std = make_data(4, train=4, validation=2, test=3, steps=10, burn=20)
        self.assertEqual([len(a), len(b), len(c)], [4, 2, 3])
        np.testing.assert_allclose(a.mean((0, 1)), 0, atol=1e-12)
        np.testing.assert_allclose(a.std((0, 1)), 1)
        train, _, test, m, s = make_data(4, train=4, validation=7, test=9, steps=10, burn=20)
        for original, expanded in zip((a, c, mean, std), (train, test[:3], m, s), strict=True):
            np.testing.assert_allclose(original, expanded)

    def test_all_learned_models_accept_nonperiodic_feature_vectors(self):
        inputs = torch.randn(4, 8, 3)
        for name in LEARNED:
            with self.subTest(model=name):
                model = build_backbone(name, 8, 8, 1, 2, 0.0, 3)
                y = model(inputs)
                self.assertEqual(y.shape, (4, 3))
                self.assertTrue(torch.isfinite(y).all())
