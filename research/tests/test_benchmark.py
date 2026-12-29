import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from standard_map.benchmark import adjust_holm, paired_tests, rank_agreement
from standard_map.cli import main, parse_args, resolve_device
from standard_map.models import build_model
from standard_map.report import sensitivity, write_report
from standard_map.retest import retest
from standard_map.training import train_model


class BenchmarkTests(unittest.TestCase):
    def test_sensitivity_quartiles_are_within_seed_and_exclude_constant_stretch(self):
        rows = [
            {"model": "mlp", "seed": seed, "ftle": start + t, "valid_steps": 9 - t}
            for seed, start in ((1, 0), (2, 10))
            for t in reversed(range(8))
        ]
        self.assertEqual(sensitivity(rows)["mlp"], [8.5, 2.5])
        self.assertEqual(sensitivity([{**row, "ftle": 1} for row in rows]), {})

    def test_paired_test_pairs_seed_keys_and_excludes_ties(self):
        rows = [{"model": "transformer", "seed": i, "rollout_rmse": float(i)} for i in range(5)] + [
            {"model": "ltc", "seed": i, "rollout_rmse": float(i) - (i > 0)}
            for i in reversed(range(5))
        ]
        result = paired_tests(rows)[0]
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (4, 0, 1))
        self.assertAlmostEqual(result["rmse_delta"], -0.8)
        self.assertAlmostEqual(result["p_sign"], 2 / 16)
        tests = [{"p_sign": p} for p in (0.04, 0.01, 0.03, 0.8)]
        adjust_holm(tests)
        self.assertEqual([r["p_holm"] for r in tests], [0.09, 0.04, 0.09, 0.8])

    def test_rank_consistency_excludes_fixed_controls_and_handles_ties(self):
        rows = [
            {"model": model, "seed": seed, "score": score}
            for seed, values in [(1, [1, 2, 2, 4]), (2, [2, 1, 1, 4])]
            for model, score in zip(("mlp", "cfc", "ltc", "persistence"), values, strict=True)
        ]
        self.assertAlmostEqual(rank_agreement(rows, "score"), -1.0)
        self.assertIsNone(rank_agreement(rows[:4], "score"))

    def test_loss_weights_samples_and_best_checkpoint_is_restored(self):
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

        # Flip the objective for the second epoch so its validation loss increases.
        class FlipTarget:
            step = 0

            def __iter__(self):
                self.step += 1
                yield torch.ones(1, 1), torch.tensor([[1.0 if self.step == 1 else -1.0]])

        val = [(torch.zeros(2, 1), torch.zeros(2, 1)), (torch.ones(1, 1), torch.ones(1, 1))]
        _, losses = train_model(
            model, FlipTarget(), val, nn.MSELoss(), optimizer, None, 2, "cpu", quiet=True
        )
        # Gradient norm clipping limits the first SGD step to 0.5.
        self.assertAlmostEqual(losses[0], 0.5**2 / 3, places=5)
        self.assertGreater(losses[1], losses[0])
        self.assertAlmostEqual(model.weight.item(), 0.5, places=5)

    def test_device_resolution_and_invalid_cli_options(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.xpu.is_available", return_value=True),
        ):
            self.assertEqual(resolve_device("auto").type, "xpu")
        with patch("torch.xpu.is_available", return_value=False), self.assertRaises(ValueError):
            resolve_device("xpu")
        for options in (
            "--steps 4 --window 3 --horizon 2",
            "--trajectories 1",
            "--seeds 2 2",
            "--lr nan",
            "--dropout 1",
            "--heads 3",
            "--models all mlp",
            "--k inf",
            "--system cat --k 2",
            "--system harper --observation angle",
            "--train-multiplier 0",
            "--epochs 3 --checkpoint-epochs 3",
            "--epochs 3 --checkpoint-epochs 2 1",
            "--threshold 0",
            "--models cfc cfc",
            "--observation angle angle",
            "--epochs 0",
            "--parameter-budget 0",
            "--hidden 24 --parameter-budget 500",
        ):
            with (
                self.subTest(options=options),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(options.split())

    def test_intermediate_budget_matches_shorter_run_and_leaves_final_weights_intact(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            options = (
                "--models mlp --train-multiplier 2 --trajectories 6 --test-trajectories 4 "
                "--steps 10 --window 3 --horizon 4 --hidden 8 --batch-size 9 --device cpu "
                "--seed 1 --threads 1 --save-models --quiet --no-plots --system harper"
            ).split()
            main(
                [
                    *options,
                    "--output-dir",
                    str(out / "long"),
                    "--epochs",
                    "4",
                    "--checkpoint-epochs",
                    "2",
                ]
            )
            main([*options, "--output-dir", str(out / "short"), "--epochs", "2"])
            with (out / "long" / "budgets.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["updates"]) for r in rows], [14, 28])
            # 8 trajectories × 7 targets = 56, so the last update uses only 2 samples.
            self.assertEqual([int(r["train_windows"]) for r in rows], [112, 224])
            self.assertEqual([int(r["projection_macs"]) for r in rows], [192, 192])
            self.assertEqual(
                [float(r["train_forward_gmacs"]) for r in rows], [112 * 192 / 1e9, 224 * 192 / 1e9]
            )
            for row, folder in zip(rows, ("short", "long"), strict=True):
                replay = retest(out / folder, torch.device("cpu"), offset=0)[0]
                self.assertEqual(replay["system"], "harper")
                for key in ("rollout_rmse", "one_step_mse", "valid_steps"):
                    self.assertAlmostEqual(replay[key], float(row[key]))

    def test_cpu_sweep_outputs_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            options = (
                "--models drift cfc transformer --epochs 2 --trajectories 6 --test-trajectories 4 "
                "--steps 10 --window 3 --horizon 4 --layers 1 --hidden 8 --heads 2 "
                "--batch-size 9 --device cpu --seeds 1 2 --threads 1 --save-models "
                "--k 0 1.5 --observation full angle --quiet --no-plots"
            ).split()
            main([*options, "--output-dir", tmp])

            def read(path):
                with path.open(encoding="utf-8", newline="") as stream:
                    return list(csv.DictReader(stream))

            self.assertEqual(len(read(out / "benchmark.csv")), 12)
            self.assertEqual(len(read(out / "paired.csv")), 8)
            self.assertEqual(len(read(out / "rank_agreement.csv")), 4)
            report = out / "report.html"
            write_report([out], report)
            contents = report.read_text(encoding="utf-8")
            self.assertNotIn("__DATA__", contents)
            payload = json.loads(contents.split('id="payload">')[1].split("</script>")[0])
            self.assertEqual(len(payload), 4)
            self.assertEqual(len(payload[0]["models"]), 3)
            self.assertEqual(len(payload[0]["models"][0]["curve"]), 4)
            for item in payload[0]["models"]:
                fixed = item["id"] == "drift"
                self.assertEqual(item["updates"], 0 if fixed else 8)
                self.assertEqual(item["windows"], 0 if fixed else 56)
                self.assertEqual(item["gmacs"] == 0, fixed)
            for record in read(out / "benchmark.csv"):
                self.assertEqual(
                    float(record["train_forward_gmacs"]),
                    int(record["projection_macs"]) * int(record["train_windows"]) / 1e9,
                )
            folder = out / "k-1.5-angle"
            replay = retest(folder, torch.device("cpu"), offset=0)
            for saved, recomputed in zip(read(folder / "metrics.csv"), replay, strict=True):
                self.assertAlmostEqual(float(saved["rollout_rmse"]), recomputed["rollout_rmse"])
                self.assertAlmostEqual(float(saved["one_step_mse"]), recomputed["one_step_mse"])
            new = retest(folder, torch.device("cpu"), offset=100, test_count=5)
            self.assertEqual(new[0]["test_seed"], 101)
            self.assertNotEqual(replay[0]["rollout_rmse"], new[0]["rollout_rmse"])
            for folder in out.glob("k-*"):
                self.assertEqual(len(read(folder / "metrics.csv")), 6)
                self.assertEqual(len(read(folder / "history.csv")), 8)
                self.assertEqual(len(read(folder / "trajectories.csv")), 24)
                self.assertEqual(len(read(folder / "horizon.csv")), 24)
                self.assertFalse(list(folder.glob("*.png")))
                self.assertEqual(
                    json.loads((folder / "config.json").read_text(encoding="utf-8"))["device"],
                    "cpu",
                )
                checkpoint = torch.load(folder / "cfc-1.pt", weights_only=True, map_location="cpu")
                restored = build_model(checkpoint["model"], **checkpoint["config"])
                restored.load_state_dict(checkpoint["state_dict"])
                self.assertEqual(restored(torch.ones(2, 3, 2)).shape, (2, 2))

    def test_cpu_model_order_does_not_change_scores(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            common = (
                "--device cpu --threads 1 --epochs 2 --window 2 --steps 9 --horizon 4 "
                "--trajectories 8 --test-trajectories 5 --batch-size 8 --hidden 8 --layers 1 --no-plots"
            ).split()
            results = []
            for i, order in enumerate([["gru", "mlp"], ["mlp", "gru"]]):
                folder = Path(tmp) / str(i)
                main([*common, "--models", *order, "--output-dir", str(folder)])
                with (folder / "metrics.csv").open(encoding="utf-8", newline="") as stream:
                    results.append(
                        {
                            r["model"]: (r["one_step_mse"], r["rollout_rmse"])
                            for r in csv.DictReader(stream)
                        }
                    )
            self.assertEqual(*results)
