import math
import unittest

import numpy as np
import torch
from torch import nn

from standard_map.data import generate_standard_map_data, simulate
from standard_map.evaluation import (
    circular_error,
    evaluate,
    finite_time_lyapunov,
    mean_pearson,
    predict_future_trajectory,
    rollout,
    valid_prefix,
)
from standard_map.models import build_model, decode, encode


class EvaluationTests(unittest.TestCase):
    def test_reference_systems_match_spectrum_and_finite_differences(self):
        exponent = finite_time_lyapunov(np.ones((2, 90)), 1, system="cat")
        np.testing.assert_allclose(exponent, math.log((3 + math.sqrt(5)) / 2))
        initial = np.array([1.2, 0.3])
        steps = 6
        path = simulate(initial, 1.5, steps, system="harper")
        actual = finite_time_lyapunov(
            path[None, :-1, 1], 1.5, system="harper", next_actions=path[None, 1:, 0]
        )
        offsets = np.eye(2) * 1e-6
        plus = simulate(initial + offsets, 1.5, steps, system="harper")
        minus = simulate(initial - offsets, 1.5, steps, system="harper")
        jacobian = (plus[:, -1] - minus[:, -1]) / 2e-6
        np.testing.assert_allclose(actual, np.log(np.linalg.norm(jacobian, 2)) / steps, rtol=1e-6)
        with self.assertRaises(ValueError):
            finite_time_lyapunov(np.ones((1, 5)), 1.5, system="harper")

    def test_periodic_error_in_both_coordinates(self):
        original = torch.tensor([[0.02, math.tau - 0.02], [2.0, 3.0]], dtype=torch.float64)
        shifted = original + torch.tensor(
            [[math.tau - 0.04, -math.tau + 0.04], [4 * math.tau, -5 * math.tau]],
            dtype=torch.float64,
        )
        expected = torch.tensor([[-0.04, 0.04], [0, 0]], dtype=torch.float64)
        torch.testing.assert_close(circular_error(shifted, original), expected)
        torch.testing.assert_close(circular_error(decode(encode(shifted)), original), expected)

    def test_rollout_is_autoregressive_for_every_trajectory(self):
        class AddOne(nn.Module):
            def forward(self, history):
                return history[:, -1] + 1

        initial = torch.tensor([[[0.0, 1.0], [2, 3]], [[6.0, 7.0], [10, 11]]])
        future = rollout(AddOne(), initial, 3)
        expected = initial[:, -1:] + torch.arange(1, 4).view(1, 3, 1)
        torch.testing.assert_close(future, expected)
        np.testing.assert_array_equal(
            predict_future_trajectory(AddOne(), initial[1].numpy(), 3, "cpu", 2),
            expected[1].numpy(),
        )
        self.assertEqual(rollout(AddOne(), initial, 0).shape, (2, 0, 2))

    def test_integrable_limit_is_solved_by_free_rotor(self):
        test = torch.tensor(generate_standard_map_data(0, 20, 30, 67), dtype=torch.float32)
        for observation in ("full", "angle"):
            model = build_model("drift", 5, 8, 1, 2, 0, observation)
            result, curve, _, details = evaluate(model, test, 5, 25, 7, torch.device("cpu"))
            self.assertLess(result["one_step_mse"], 1e-11)
            self.assertLess(result["rollout_rmse"], 2e-4)
            self.assertEqual(result["valid_steps"], 25)
            self.assertEqual(details["valid_steps"], [25] * 20)
            self.assertEqual(len(curve), 25)
        with self.assertRaises(ValueError):
            evaluate(model, test, 5, 26, 7, torch.device("cpu"))

    def test_closed_form_drift_mse(self):
        k = 1.5
        test = torch.tensor(generate_standard_map_data(k, 11, 16, 35), dtype=torch.float32)
        model = build_model("drift", 3, 8, 1, 2, 0)
        result, curve, prediction, detail = evaluate(model, test, 3, 6, 13, torch.device("cpu"))
        # For |K| < pi, both wrapped one-step errors equal -K sin(theta_t).
        expected = (k * test[:, 2:-1, 1].sin()).square().mean().item()
        self.assertAlmostEqual(result["one_step_mse"], expected, places=5)
        self.assertAlmostEqual(result["rollout_rmse"], np.sqrt(np.mean(curve**2)), places=5)
        self.assertAlmostEqual(
            result["rollout_rmse"], np.sqrt(np.mean(np.square(detail["rmse"]))), places=5
        )
        self.assertEqual(prediction.shape, (6, 2))

    def test_valid_time_stops_at_first_threshold_crossing(self):
        errors = torch.tensor([[0.1, 0.3, 0.31, 0.01], [1, 0, 0, 0], [0.1, 0, 0, 0]])
        squared = errors.unsqueeze(2).expand(-1, -1, 2).square()
        self.assertEqual(valid_prefix(squared, 0.3).tolist(), [2, 0, 4])
        self.assertEqual(mean_pearson(torch.ones_like(squared), squared), [None, None])

    def test_ftle_matches_exact_shear_and_independent_matrix_product(self):
        n = 15
        angles = np.linspace(0, 1, n).reshape(1, -1)
        shear = np.arcsinh(n / 2) / n
        np.testing.assert_allclose(finite_time_lyapunov(angles, 0), [shear])
        k = 1.5
        path = simulate([2.0, 0.2], k, n)
        matrix = np.eye(2)
        for theta in path[:-1, 1]:
            c = k * np.cos(theta)
            matrix = np.array([[1, c], [1, 1 + c]]) @ matrix
        expected = np.log(np.linalg.norm(matrix, 2)) / n
        np.testing.assert_allclose(finite_time_lyapunov(path[None, :-1, 1], k), [expected])
        self.assertTrue(np.isfinite(finite_time_lyapunov(np.zeros((1, 2000)), 7)).all())
