import math
import unittest

import numpy as np
import torch

from standard_map.data import generate_standard_map_data, make_splits, prepare_data, simulate
from standard_map.training import WindowBatches
from visualize_standard_map import standard_map_optimized


class DataTests(unittest.TestCase):
    def test_larger_training_split_keeps_the_original_prefix_and_holdouts(self):
        args = (1.5, 10, 6, 20, 101)
        train, val, test = make_splits(*args)
        expanded, same_val, same_test = make_splits(*args, train_multiplier=8)
        self.assertEqual(len(expanded), 8 * len(train))
        np.testing.assert_array_equal(expanded[: len(train)], train)
        np.testing.assert_array_equal(same_val, val)
        np.testing.assert_array_equal(same_test, test)
        all_paths = np.concatenate((expanded, same_val, same_test))
        self.assertEqual(len(np.unique(all_paths[:, 0], axis=0)), len(all_paths))

    def test_comparison_systems_use_their_own_kick_and_drift(self):
        initial = np.array([[1.4, 1.8], [5.8, 4.0]])
        cat = simulate(initial, 1, 1, system="cat")
        np.testing.assert_allclose(cat[:, 1], (initial @ [[1, 1], [1, 2]]) % math.tau)
        harper = simulate(initial, 1.5, 1, system="harper")
        p = (initial[:, 0] + 1.5 * np.sin(initial[:, 1])) % math.tau
        q = (initial[:, 1] - 1.5 * np.sin(p)) % math.tau
        np.testing.assert_allclose(harper[:, 1], np.stack([p, q], axis=1))
        with self.assertRaises(ValueError):
            simulate(initial, 0.2, 1, system="cat")

    def test_kick_then_drift_and_both_wrap(self):
        path = simulate([math.tau - 0.1, math.pi / 2], 0.3, 1)
        np.testing.assert_allclose(path[1], [0.2, math.pi / 2 + 0.2])
        self.assertEqual(simulate([1, 2], 1, 0).shape, (1, 2))
        data = generate_standard_map_data(5, 16, 100, 12)
        self.assertTrue(np.all((0 <= data) & (data < math.tau)))

    def test_scalar_and_batched_simulation_agree(self):
        initial = np.array([[1.2, 0.7], [0.5, 4.1]])
        paths = simulate(initial, 1.5, 8)
        for start, path in zip(initial, paths, strict=True):
            action, angle = standard_map_optimized(*start, 1.5, 8)
            np.testing.assert_allclose(path, np.column_stack((action, angle)))
            np.testing.assert_array_equal(path[0], start)

    def test_trajectory_split_is_disjoint_and_test_size_independent_of_training(self):
        train, val, test = make_splits(0.2, 10, 6, 20, 123)
        self.assertEqual((len(train), len(val), len(test)), (8, 2, 6))
        self.assertEqual(len(np.unique(np.vstack((train, val, test))[:, 0], axis=0)), 16)
        np.testing.assert_array_equal(test, make_splits(0.2, 20, 6, 20, 123)[2])
        np.testing.assert_array_equal(train, make_splits(0.2, 10, 6, 20, 123)[0])
        self.assertFalse(np.array_equal(test, make_splits(0.2, 10, 6, 20, 124)[2]))

    def test_windows_do_not_join_trajectories_or_skip_final_target(self):
        values = np.arange(12).reshape(2, 6, 1)
        x, y = prepare_data(values, 3)
        self.assertEqual(x.shape, (6, 3, 1))
        np.testing.assert_array_equal(y[:, 0], [3, 4, 5, 9, 10, 11])
        batches = WindowBatches(torch.tensor(values), 3, 4)
        self.assertEqual(len(batches), 2)
        batches_x, batches_y = zip(*batches, strict=True)
        np.testing.assert_array_equal(torch.cat(batches_x), x)
        np.testing.assert_array_equal(torch.cat(batches_y), y)
        self.assertEqual(prepare_data(values, 6)[0].shape, (0, 6, 1))
        with self.assertRaises(ValueError):
            WindowBatches(torch.tensor(values), 6, 4)

    def test_shuffle_is_independent_of_network_rng_and_changes_per_epoch(self):
        data = torch.arange(35).view(5, 7, 1)
        first = WindowBatches(data, 2, 7, shuffle_seed=17)
        second = WindowBatches(data, 2, 7, shuffle_seed=17)
        order = torch.cat([y for _, y in first])
        torch.rand(51)
        self.assertTrue(torch.equal(order, torch.cat([y for _, y in second])))
        self.assertFalse(torch.equal(order, torch.cat([y for _, y in first])))
        self.assertEqual(len(torch.unique(order)), 25)
