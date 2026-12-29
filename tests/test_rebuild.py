import tempfile
import unittest
from contextlib import chdir, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts import rebuild
from scripts.dashboard import static_summary


class RebuildTests(unittest.TestCase):
    def test_stage_omits_published_files_and_only_copies_needed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src, work = base / "inputs", base / "work"
            for name in rebuild.EXPERIMENTS:
                (src / "results" / name).mkdir(parents=True)
            keep = [
                "results/prospective/system/weights.pt",
                "results/scaling/case/completed.txt",
                "results/rollout-cost/trial-1.csv",
                "results/rollout-quality/settings.json",
                "results/observed/plan/shortlist.csv",
                "results/compute-transfer/lstm-replay/mackey_glass-2001.pt",
                "results/observed/lstm-replay/temperature-2101.pt",
                "data/observed/manifest.csv",
            ]
            ignore = [
                "results/scaling/case/model.pt",
                "results/rollout-cost/rollout_cost.csv",
                "results/rollout-quality/rollout_quality_seeds.csv",
                "results/observed/incomplete.progress",
                "results/observed/other.pt",
                "docs/results/observed.csv",
            ]
            for name in keep + ignore:
                item = src / name
                item.parent.mkdir(exist_ok=True, parents=True)
                item.write_text(name, encoding="utf-8")
            rebuild.stage(src, work)
            for name in keep:
                self.assertEqual((work / name).read_text(encoding="utf-8"), name)
            for name in ignore:
                self.assertFalse((work / name).exists())
            self.assertFalse((work / "docs").exists())

    def test_failed_build_and_occupied_destination_leave_existing_files_intact(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            prior = Path("docs/results/observed.csv")
            prior.parent.mkdir(parents=True)
            prior.write_text("previous", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "full archive"):
                rebuild.main(["--publish"])
            with (
                patch.object(rebuild, "stage"),
                patch.object(rebuild, "rebuild", side_effect=ValueError("inconsistent input")),
            ):
                with self.assertRaisesRegex(ValueError, "inconsistent input"):
                    rebuild.main(["--publish"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                rebuild.main(["--output-dir", "docs/results"])
            self.assertEqual(prior.read_text(encoding="utf-8"), "previous")

    def test_noscript_summary_uses_reported_results_and_handles_missing_pairs(self):
        first = {
            "status": "ok",
            "mean_spearman": 0.79012,
            "speed_mean_spearman": -0.3,
            "p_two_sided": 0.000246,
        }
        content = static_summary(
            {"compute_transfer_test": [first], "observed_test": [{"status": "incomplete"}]}
        )
        self.assertIn("0.790", content)
        self.assertIn("-0.300", content)
        self.assertIn("0.00025", content)
        self.assertIn("配对种子不足", content)
        self.assertIn("observed_test.csv", content)
