import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.export_compute_transfer import audit_history, permutation_test
from scripts.run_compute_transfer import main, model_specs, prepare
from scripts.run_scaling import LEARNED
from scripts.transfer_protocol import CASES, PARAMETERS, SOURCES, common_seeds, schedule
from standard_map.models import build_backbone


class ComputeTransferTests(unittest.TestCase):
    def test_history_rejects_late_selection_nonfinite_losses_and_extra_epochs(self):
        rows = [
            dict(
                epochs=i,
                elapsed=i / 2,
                train_loss=0.3,
                val_loss=max(9 - i, 0),
                best_epoch=min(9, i),
            )
            for i in range(1, 18)
        ]
        self.assertEqual(audit_history(rows, "8s")[-1], 8.5)
        for bad in (
            rows[:-1],
            [*rows, dict(rows[-1], epochs=18, elapsed=9)],
            [*rows[:9], dict(rows[9], best_epoch=10), *rows[10:]],
            [dict(rows[0], train_loss="nan"), *rows[1:]],
            [dict(rows[0], elapsed=1), *rows[1:]],
            [*rows[:-1], dict(rows[-1], val_loss="inf")],
        ):
            with self.assertRaisesRegex(ValueError, "check-trace"):
                audit_history(bad, "check-trace")

    def test_new_seeds_pair_the_three_source_conditions_only(self):
        order = list(schedule(CASES, LEARNED, 12))
        self.assertEqual(order, list(schedule(CASES, LEARNED, 12)))
        self.assertEqual(len(order), 108)
        seeds = {k: set() for k in CASES}
        for task, seed, _, models in order:
            seeds[task].add(seed)
            self.assertCountEqual(models, LEARNED)
        for task in CASES:
            self.assertEqual(len(seeds[task]), 12)
            for other in CASES:
                if task == other or (task in SOURCES and other in SOURCES):
                    self.assertEqual(seeds[task], seeds[other])
                else:
                    self.assertFalse(seeds[task] & seeds[other])

    def test_budget_matches_the_actual_backbone_for_every_input_dimension(self):
        for f in range(1, 5):
            for name in LEARNED:
                with self.subTest(name=name, features=f):
                    cfg, metadata = model_specs(name, f, PARAMETERS)

                    def count(config, name=name):
                        with torch.device("meta"):
                            net = build_backbone(name, **config)
                        return sum(p.numel() for p in net.parameters() if p.requires_grad)

                    self.assertEqual(count(cfg), metadata["parameters"])
                    if name == "linear":
                        self.assertEqual(metadata["parameters"], (8 * f + 1) * f)
                        continue
                    distance = abs(metadata["parameters"] - PARAMETERS)
                    self.assertLess(distance / PARAMETERS, 0.1)
                    multiple = 2 if name == "transformer" else 1
                    for offset in (-multiple, multiple):
                        alt = count({**cfg, "hidden": cfg["hidden"] + offset})
                        self.assertLessEqual(distance, abs(alt - PARAMETERS))

    def test_target_misses_do_not_filter_the_source_and_vice_versa(self):
        rows = [
            {
                "budget": cap,
                "model": m,
                "task": t,
                "seed": seed,
                "status": "no_epoch" if (cap, m, t, seed) == ("4s", "mlp", SOURCES[1], 5) else "ok",
            }
            for cap in ("4s", "8s")
            for m in ("mlp", "ssm")
            for t in (*SOURCES, "henon")
            for seed in (5, 6)
        ]
        accepted = common_seeds(rows)
        for t in SOURCES:
            self.assertEqual(accepted[t, "4s"], {6})
            self.assertEqual(accepted[t, "8s"], {5, 6})
        self.assertEqual(accepted["henon", "4s"], {5, 6})

    def test_joint_permutation_preserves_target_dependence_and_ties(self):
        x = np.array([1, 2, 3, 4], dtype=float)
        same = permutation_test(x, [x, x, x])
        self.assertEqual(same["permutations"], math.factorial(len(x)))
        self.assertEqual(same["extreme"], 2)
        self.assertAlmostEqual(same["mean_spearman"], 1.0)
        opposite = permutation_test(x, [x, -x])
        self.assertEqual(opposite["p_two_sided"], 1)
        tied = np.array([1, 1, 2, 2])
        self.assertEqual(permutation_test(tied, [tied])["extreme"], 8)
        with self.assertRaises(ValueError):
            permutation_test(x, [np.ones(4)])

    def test_same_split_sizes_with_euclidean_and_circular_targets(self):
        for task, n, d in (("standard_15", 4, 2), ("cat", 4, 2), ("henon", 2, 2)):
            x, y, z = prepare(task, 321, "cpu")
            self.assertEqual(x.shape, (153, 96, n))
            self.assertEqual(y.shape, (39, 96, n))
            self.assertEqual(z.shape, (128, 96, d))
            if n == 4:
                torch.testing.assert_close(
                    x[..., :2] ** 2 + x[..., 2:] ** 2, torch.ones_like(x[..., :2])
                )
            else:
                torch.testing.assert_close(x.mean((0, 1)), torch.zeros(n), rtol=0, atol=1e-6)

    def test_do_not_mix_station_and_simulated_tasks(self):
        from contextlib import redirect_stderr
        from io import StringIO

        with self.assertRaisesRegex(ValueError, "separately"):
            list(schedule(["tide", "henon"], LEARNED, 1))
        for flags in (["--observed", "--tasks", "henon"], ["--tasks", "temperature"]):
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(flags)

    def test_default_station_run_checks_the_frozen_plan_before_any_fit(self):
        from contextlib import chdir, redirect_stderr
        from io import StringIO
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            patch("scripts.run_compute_transfer.fingerprints", return_value={}),
            redirect_stderr(StringIO()) as stream,
            self.assertRaises(SystemExit),
        ):
            main(["--observed", "--device", "cpu"])
        self.assertIn("scripts.observed_policy", stream.getvalue())

    def test_observed_tasks_reuse_fixed_chronology_and_match_one_channel(self):
        from scripts.observed_data import STATIONS

        jobs = list(schedule(STATIONS, LEARNED, 12))
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len({seed for _, seed, _, _ in jobs}), 36)
        for task in STATIONS:
            first = prepare(task, 2101, "cpu")
            later = prepare(task, 2105, "cpu")
            for x, y, n in zip(first, later, (153, 39, 128), strict=True):
                self.assertEqual(x.shape, (n, 96, 1))
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            self.assertAlmostEqual(float(first[0].mean()), 0, places=6)
            self.assertAlmostEqual(float(first[0].std(correction=0)), 1, places=6)
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "--observed",
                "--device",
                "cpu",
                "--models",
                "mlp",
                "--repeats",
                "1",
                "--epochs",
                "1",
                "--limits",
                "1e-9",
                "--output-dir",
                tmp,
            ]
            main(args)
            for task, (_, _, seed, _) in STATIONS.items():
                file = Path(tmp) / f"{task}-{seed}.csv"
                with file.open(encoding="utf-8") as stream:
                    missed, trained = csv.DictReader(stream)
                self.assertEqual(missed["status"], "no_epoch")
                self.assertEqual(trained["features"], "1")
                self.assertEqual(trained["updates"], "27")
                self.assertTrue(math.isfinite(float(trained["one_step_mse"])))

    def test_cpu_end_to_end_retains_missed_deadlines_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "--device",
                "cpu",
                "--tasks",
                "standard_02",
                "henon",
                "--models",
                "mlp",
                "--epochs",
                "1",
                "--repeats",
                "2",
                "--parameter-budget",
                "800",
                "--limits",
                "1e-9",
                "--output-dir",
                tmp,
            ]
            main([*args, "--repeat-index", "1"])
            files = list(Path(tmp).glob("*.csv"))
            self.assertEqual(len(files), 2)
            before = {p: p.stat().st_mtime_ns for p in files}
            for file in files:
                with file.open(encoding="utf-8") as stream:
                    miss, trained = list(csv.DictReader(stream))
                self.assertEqual(
                    (miss["status"], miss["epochs"], miss["one_step_mse"]), ("no_epoch", "0", "")
                )
                self.assertEqual(trained["updates"], "27")
                self.assertEqual(trained["status"], "ok")
                self.assertTrue(math.isfinite(float(trained["rollout_rmse"])))
            main([*args, "--repeat-index", "2"])
            self.assertEqual(len(list(Path(tmp).glob("*.csv"))), 4)
            main(args)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in files})
