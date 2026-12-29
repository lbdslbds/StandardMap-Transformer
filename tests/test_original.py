"""Protect the original experiment's behavior when using the shared helpers."""

import unittest

import numpy as np
import torch

import standard_map_transformer as sm
from visualize_standard_map import standard_map_optimized


class OriginalExperimentTests(unittest.TestCase):
    def test_original_samples_and_window_order(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        data = sm.generate_standard_map_data(0.2, 2, 8, seed=42)
        # v0.0.1 uses the global NumPy stream, including for subsequent plot selection.
        np.testing.assert_allclose(
            data[:, 0], [[2.292355883475, 1.982684737656], [4.483064529209, 1.961361413955]]
        )
        self.assertAlmostEqual(np.random.random(), 0.15601864044243652)
        x, y = sm.prepare_data(data, 4)
        self.assertEqual(x.shape, (8, 4, 2))
        np.testing.assert_array_equal(x[4], data[1, :4])
        np.testing.assert_array_equal(y, data[:, 4:].reshape(-1, 2))

    def test_original_model_rolls_forward_on_raw_coordinates(self):
        model = sm.TransformerModel(2, 16, 2, 1, 32, dropout=0).eval()
        history = np.arange(8, dtype=np.float32).reshape(4, 2) / 2
        actual = sm.predict_future_trajectory(model, history, 3, "cpu", 4)
        with torch.no_grad():
            sequence = torch.from_numpy(history).unsqueeze(0)
            for _ in range(3):
                prediction = model(sequence[:, -4:])
                sequence = torch.cat((sequence, prediction.unsqueeze(1)), dim=1)
        np.testing.assert_allclose(actual, sequence[0, 4:].numpy(), rtol=1e-5, atol=1e-6)

    def test_phase_plot_keeps_initial_point_and_coordinate_order(self):
        action, angle = standard_map_optimized(1.0, np.pi / 2, 1.5, 1)
        np.testing.assert_allclose(action, [1.0, 2.5])
        np.testing.assert_allclose(angle, [np.pi / 2, np.pi / 2 + 2.5])
