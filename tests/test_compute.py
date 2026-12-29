import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from scripts.run_profiles import profile_configs
from scripts.run_rollout_cost import reduce_trials, timings
from scripts.run_rollout_quality import SCORES, join_times, paired_metrics
from scripts.run_scaling import BUDGETS, LEARNED, STRENGTHS, settings
from scripts.run_scaling import planned_cases as scale_cases
from scripts.run_timed import planned_cases as timed_cases
from scripts.run_timed import select_snapshots, timed_summary
from standard_map.benchmark import all_pairs
from standard_map.compute import benchmark_model, projection_macs
from standard_map.models import MODEL_NAMES, build_backbone, build_model
from standard_map.training import best_validation_epoch, train_model


class ComputeTests(unittest.TestCase):
    def test_paired_rollouts_keep_device_and_batch_disagreement_separate(self):
        truth = torch.zeros(2, 4, 2)
        xpu = truth.clone()
        xpu[1, 1] = 0.4
        xpu[1, 3] = torch.pi * 2 - 0.1
        cpu_single = truth[:1] + 0.2
        results = paired_metrics(truth, {"cpu": (truth, cpu_single), "xpu": (xpu, xpu[:1])})
        self.assertEqual(results["cpu_valid_steps"], 4)
        self.assertEqual(results["xpu_valid_steps"], 2.5)
        self.assertEqual(results["first_step_gap"], 0)
        self.assertAlmostEqual(results["xpu_rmse"], (0.17 / 8) ** 0.5, places=6)
        self.assertEqual(results["between_devices"], results["xpu_rmse"])
        self.assertAlmostEqual(results["cpu_batch_gap"], 0.2)
        self.assertEqual(results["xpu_batch_gap"], 0)
        with self.assertRaises(ValueError):
            paired_metrics(truth, {"cpu": (truth, truth), "xpu": (xpu, xpu[:1])})

    def test_error_and_tracking_frontiers_can_disagree(self):
        raw, times = [], []
        for i, name in enumerate(("mlp", "ssm")):
            key = {"size": "width64", "model": name, "horizon": "50"}
            for trial in (1, 2, 3):
                raw.append({**key, "seed": trial, **dict.fromkeys(SCORES, i + 1.0)})
            for d in ("cpu", "xpu"):
                times.append({**key, "device": d, "batch": "128", "p50_ms": 10 + i})
        first, second = join_times(raw, times)
        self.assertTrue(first["cpu_rmse_frontier"])
        self.assertFalse(second["cpu_rmse_frontier"])
        self.assertTrue(second["xpu_valid_steps_frontier"])
        with self.assertRaises(ValueError):
            join_times(raw[:-1], times)

    def test_custom_time_caps_compare_only_shared_seeds_and_keep_misses(self):
        def row(model, seed, score):
            return dict(
                budget="1s",
                model=model,
                seed=seed,
                rollout_rmse=score,
                epochs=2,
                updates=4,
                elapsed=0.7,
                valid_steps=5,
                one_step_mse=0.1,
                train_windows=190,
                train_forward_gmacs=0.01,
            )

        records = [row("mlp", 1, 0.1), row("mlp", 2, 0.2), row("gru", 2, 0.3)]
        specs = {"mlp": {"hidden": 15}, "gru": {"hidden": 10}}
        result = timed_summary(records, list(specs), ["1s", "0.5s"], [1, 2], specs)
        self.assertEqual([r["paired"] for r in result], [1, 1, 0, 0])
        self.assertEqual([r["available"] for r in result], [2, 1, 0, 0])
        self.assertEqual([r["rollout_rmse_mean"] for r in result], [0.2, 0.3, None, None])
        with self.assertRaises(ValueError):
            timed_summary([*records, records[0]], list(specs), ["1s"], [1, 2], specs)

    def test_whole_forecast_uses_one_call_per_repeat_not_one_per_step(self):
        model = build_model("persistence", 8, 8, 1, 2, 0)
        shape = (2, 8, 2)
        sample = torch.rand(*shape)
        with patch("scripts.run_rollout_cost.rollout", return_value=None) as forecast:
            timing = timings(model, sample, 1, 50, torch.device("cpu"), 3)
        self.assertEqual(forecast.call_count, 4)
        _, prefix, steps = forecast.call_args.args
        self.assertEqual(prefix.shape, (1, 8, 2))
        self.assertEqual(steps, 50)
        self.assertGreater(timing["paths_per_second"], 0)
        with self.assertRaises(ValueError):
            timings(model, sample, 3, 50, torch.device("cpu"), 1)

    def test_forecast_cost_summary_keeps_trial_variation(self):
        raw = [
            dict(
                device="cpu",
                trial=i,
                size="width64",
                model="linear",
                batch=128,
                horizon=500,
                parameters=132,
                projection_macs=128,
                peak_mib=None,
                p50_ms=t,
                paths_per_second=128000 / t,
            )
            for i, t in enumerate((12, 20, 11), 1)
        ]
        (row,) = reduce_trials(raw)
        self.assertEqual(row["p50_ms"], 12)
        self.assertEqual(row["max_trial_ms"], 20)
        self.assertAlmostEqual(row["batch_forward_gmacs"], 0.008192)
        with self.assertRaises(ValueError):
            reduce_trials(raw[:2])
        with self.assertRaises(ValueError):
            reduce_trials([*raw[:2], raw[0]])

    def test_selection_and_lr_are_aligned_even_if_early_diagnostic_is_better(self):
        model = torch.nn.Linear(1, 1, bias=False)
        validation = [0.01, 0.02, 3.0, 1.0, 0.001, 2.0, 0.03]
        val_losses = iter(validation)
        rounds = iter(range(1, 8))
        scheduler = Mock()
        checkpoints = dict.fromkeys((2, 5, 6))

        def losses(net, batches, criterion, device, optimizer=None):
            if optimizer is None:
                return next(val_losses)
            with torch.no_grad():
                net.weight.fill_(next(rounds))
            return 1.0

        with patch("standard_map.training._epoch", side_effect=losses):
            train_model(
                model,
                [],
                [],
                None,
                object(),
                scheduler,
                7,
                "cpu",
                quiet=True,
                checkpoints=checkpoints,
                selection_interval=3,
            )
        self.assertEqual([c.args[0] for c in scheduler.step.call_args_list], [3.0, 2.0])
        self.assertEqual(model.weight.item(), 6)
        self.assertEqual([r["weight"].item() for r in checkpoints.values()], [1, 3, 6])
        for limit in checkpoints:
            self.assertEqual(
                best_validation_epoch(validation[:limit], 3), checkpoints[limit]["weight"].item()
            )
        self.assertEqual(best_validation_epoch(validation, 1), 5)
        with self.assertRaises(ValueError):
            best_validation_epoch(validation, 0)

    def test_shuffling_never_changes_coverage_or_resume_order(self):
        options = SimpleNamespace(
            seeds=[10, 11],
            k=STRENGTHS,
            budgets=BUDGETS,
            models=LEARNED,
            device="cpu",
            factors=[1, 8],
        )
        schedule = list(timed_cases(options))
        self.assertEqual(schedule, list(timed_cases(options)))
        self.assertEqual(len({(s, k) for s, k, _ in schedule}), 6)
        for _, _, models in schedule:
            self.assertCountEqual(models, LEARNED)
        self.assertGreater(len({tuple(m) for s, k, m in schedule}), 1)
        jobs = list(scale_cases(options))
        self.assertEqual(len(jobs), 24)

        # The CLI's default output directory includes a timestamp. run_case replaces it.
        def identities(jobs):
            return [(j.k, j.seeds, j.train_multiplier, j.parameter_budget, j.models) for j in jobs]

        self.assertEqual(identities(jobs), identities(scale_cases(options)))
        for job in jobs:
            names = (
                set(LEARNED) if job.parameter_budget == BUDGETS[0] else set(LEARNED) - {"linear"}
            )
            self.assertCountEqual(job.models, names)
        self.assertEqual(sum(len(job.models) for job in jobs), 228)

    def test_elapsed_limits_never_use_incomplete_epochs_or_later_snapshots(self):
        stream = [
            (1, 2.0, 0.9, 1, "first"),
            (2, 1.0, 0.4, 2, "second"),
            (3, 1.2, 0.6, 2, "second"),
            (4, 0.8, 0.2, 4, "outside"),
        ]
        clock = iter([0.0, 0.2, 0.5, 0.6, 1.5]).__next__
        picked, trace = select_snapshots(
            stream, [0.1, 0.4, 0.5, 1.0], 2, torch.device("cpu"), clock
        )
        self.assertNotIn("0.1s", picked)
        self.assertEqual(picked["0.4s"][1], "first")
        self.assertEqual(picked["0.5s"], picked["2ep"])
        self.assertEqual(picked["1s"][0]["epochs"], 3)
        self.assertEqual(picked["1s"][1], "second")
        self.assertEqual(len(trace), 4)

    def test_all_pairs_use_each_learned_pair_once_and_ignore_controls(self):
        names = ["cfc", "mlp", "ltc", "transformer", "persistence"]
        rows = [
            {"model": name, "seed": s, "rollout_rmse": i + s / 10}
            for i, name in enumerate(names)
            for s in range(3)
        ]
        results = all_pairs(rows)
        self.assertEqual(len(results), 6)
        self.assertEqual(len({frozenset((r["model"], r["reference"])) for r in results}), 6)
        for row in results:
            self.assertNotIn("persistence", (row["model"], row["reference"]))
            self.assertEqual(row["wins"] + row["losses"], 3)
            self.assertEqual(
                row["rmse_delta"], names.index(row["model"]) - names.index(row["reference"])
            )

    def test_projection_counts_follow_the_layers_called_in_every_backbone(self):
        # Count weights per output position from actual calls. Unlike projection_macs,
        # this does not encode the number of gates, hidden dimensions or stacked cells.
        def measure(model, sequence):
            count = 0
            attention_outputs = {
                layer.out_proj
                for layer in model.modules()
                if isinstance(layer, torch.nn.MultiheadAttention)
            }

            def record(layer, inputs, output):
                nonlocal count
                if isinstance(layer, torch.nn.MultiheadAttention):
                    batch, steps, width = inputs[0].shape
                    count += (
                        batch
                        * steps
                        * (
                            layer.in_proj_weight.numel()
                            + layer.out_proj.weight.numel()
                            + 2 * steps * width
                        )
                    )
                elif isinstance(layer, (torch.nn.GRU, torch.nn.LSTM)):
                    batch, steps, _ = inputs[0].shape
                    count += (
                        batch
                        * steps
                        * sum(
                            p.numel()
                            for name, p in layer.named_parameters()
                            if name.startswith("weight")
                        )
                    )
                elif isinstance(layer, torch.nn.Conv1d):
                    count += output.size(0) * output.size(-1) * layer.weight.numel()
                elif isinstance(layer, torch.nn.Linear) and layer not in attention_outputs:
                    count += output.numel() * layer.in_features

            handles = [layer.register_forward_hook(record) for layer in model.modules()]
            try:
                with torch.no_grad():
                    model.train()(sequence)
            finally:
                for handle in handles:
                    handle.remove()
            return count // len(sequence)

        for name in LEARNED:
            for features, window, layers in ((1, 1, 1), (2, 8, 1), (3, 8, 2), (4, 32, 2)):
                with self.subTest(model=name, features=features, window=window, layers=layers):
                    net = build_backbone(name, window, 8, layers, 2, 0.0, features)
                    observed = measure(net, torch.ones(2, window, features))
                    self.assertEqual(
                        observed, projection_macs(name, window, 8, layers, features=features)
                    )

    def test_analytical_projection_counts_and_actual_model_sizes(self):
        self.assertEqual(projection_macs("mlp", 8, 64, 1), 32 * 64 + 64 * 64 + 64 * 4)
        self.assertEqual(projection_macs("ltc", 8, 64, 1), 16 * 68 * 64 + 64 * 4)
        self.assertEqual(projection_macs("transformer", 8, 94, 2), 1742008)
        configs = list(profile_configs())
        self.assertEqual(len(configs), len(MODEL_NAMES) + 18)
        for size, name, cfg in configs:
            with self.subTest(size=size, model=name):
                cost = projection_macs(name, cfg["window"], cfg["hidden"], cfg["layers"])
                self.assertGreaterEqual(cost, 0)
                if size.startswith("p"):
                    with torch.device("meta"):
                        model = build_model(name, **cfg)
                    actual = sum(p.numel() for p in model.parameters())
                    self.assertLess(abs(actual / int(size[1:]) - 1), 0.03)

    def test_cpu_measurement_and_scaling_schedule(self):
        cfg = dict(window=3, hidden=8, layers=1, heads=2, dropout=0.0)
        rows = benchmark_model("mlp", cfg, torch.ones(128, 4, 2), torch.device("cpu"), 2, 1)
        self.assertEqual([r["operation"] for r in rows], ["predict", "predict", "train"])
        self.assertTrue(all(r["mean_ms"] > 0 and r["peak_mib"] is None for r in rows))
        small = settings(1.5, 501, 18698, 1, "cpu", ("linear", "mlp"))
        large = settings(1.5, 501, 233782, 8, "cpu", ("linear", "mlp"))
        self.assertEqual(small.models, ["linear", "mlp"])
        self.assertEqual(large.models, ["mlp"])
        self.assertEqual(small.batch_size, large.batch_size)
        self.assertEqual(small.epochs * 6, 768)
        self.assertEqual(large.epochs * 48, 768)
        self.assertEqual(
            set(small.checkpoint_epochs) & {*large.checkpoint_epochs, large.epochs}, {2, 8, 16}
        )
        self.assertEqual(small.batch_size * 6, 153 * 88)
        self.assertEqual(large.batch_size * 48, 1224 * 88)
        self.assertEqual(small.selection_interval * 6, large.selection_interval * 48)
        self.assertEqual(small.selection_interval * 6, 48)
