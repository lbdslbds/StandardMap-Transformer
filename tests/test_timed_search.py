import tempfile
import unittest
from itertools import product
from pathlib import Path

from scripts.checkpoints import collect_jobs
from scripts.export_timed_search import comparisons, match
from scripts.records import timed_policies
from scripts.run_timed import select_snapshots
from scripts.run_timed_search import make_plan, scheduled_jobs


class DeadlineSearchTests(unittest.TestCase):
    def test_resume_after_a_completed_fit_and_validate_snapshot_order(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "block.csv"
            jobs = [[{"position": i, "budget": cap} for cap in ("2s", "8s")] for i in (1, 2, 3)]
            ran = []

            def fit(position):
                ran.append(position)
                if ran == [1, 2]:
                    raise InterruptedError
                return [{**r, "metric": 1.5} for r in jobs[position - 1]]

            with self.assertRaises(InterruptedError):
                collect_jobs(output, jobs, fit)
            self.assertFalse(output.exists())
            self.assertTrue(output.with_suffix(".progress").exists())
            with self.assertRaises(ValueError):
                collect_jobs(output, [jobs[0][::-1], *jobs[1:]], fit)
            results = collect_jobs(output, jobs, fit)
            self.assertEqual(len(results), 6)
            self.assertEqual(collect_jobs(output, jobs, fit), results)
            self.assertEqual(ran, [1, 2, 2, 3])
            self.assertFalse(output.with_suffix(".progress").exists())
            with self.assertRaises(ValueError):
                collect_jobs(output, jobs[:-1], fit)

    def test_stream_without_epoch_control_stops_at_first_overshoot(self):
        stream = iter((e, 0.0, 0.0, e, {"step": e}) for e in range(1, 5))
        ticks = iter([0.0, 1.0, 2.0, 4.1])
        import torch

        selected, trace = select_snapshots(
            stream, [0.5, 2.0, 4.0], None, torch.device("cpu"), lambda: next(ticks)
        )
        self.assertEqual(set(selected), {"2s", "4s"})
        self.assertEqual(selected["4s"][1]["step"], 2)
        self.assertEqual(len(trace), 3)
        self.assertEqual(next(stream)[0], 4)

    def test_calibration_excludes_incomplete_trials_even_with_good_scores(self):
        raw = [
            {
                "k": "1.5",
                "model": "cfc",
                "window": str(w),
                "lr": "0.002",
                "budget": cap,
                "seed": s,
                "projection_macs": str(2 * w),
                "status": "no_epoch" if cap == "2s" and s == 1 and w != 1 else "ok",
                "rollout_rmse": str(1 / w),
            }
            for w, cap, s in product([1, 8, 32], ["2s", "4s", "8s"], [1, 2])
        ]
        plan = make_plan(raw)
        self.assertEqual([r["window"] for r in plan], ["1", "32", "32"])
        jobs = dict(scheduled_jobs(1.5, ["cfc"], [2, 4, 8], plan))
        self.assertEqual(jobs["cfc", 32, 0.002], [4, 8])
        self.assertEqual(jobs["cfc", 8, 0.002], [2, 4, 8])
        self.assertEqual(jobs["cfc", 1, 0.002], [2])
        fallback = make_plan([{**r, "status": "no_epoch"} for r in raw])
        self.assertTrue(all(r["candidates"] == "0" and r["window"] == "8" for r in fallback))
        with self.assertRaises(ValueError):
            make_plan(raw[1:])

    def test_common_seeds_and_exact_reuse_of_one_default(self):
        plan = [
            {"k": "5.0", "budget": "2s", "model": m, "window": w, "lr": "0.002"}
            for m, w in (("mlp", "8"), ("lstm", "1"))
        ]
        test = [
            {
                **row,
                "seed": s,
                "status": "no_epoch" if s == 2 and row["window"] == "1" else "ok",
                "rollout_rmse": 0.1 if row["window"] == "1" else 0.3,
            }
            for row in [*plan, {**plan[-1], "window": "8"}]
            for s in (1, 2, 3)
        ]
        uses = list(timed_policies(test, plan))
        self.assertEqual(len(uses), 12)
        coverage, kept = match(uses)
        self.assertEqual({r["paired"] for r in coverage}, {2})
        self.assertEqual({r["seed"] for r in kept}, {1, 3})
        among, within = comparisons(kept)
        self.assertEqual(len(among), 1)
        self.assertEqual(len(within), 2)
        pairs = {r["architecture"]: r for r in within}
        self.assertEqual(pairs["mlp"]["ties"], 2)
        self.assertEqual(pairs["lstm"]["wins"], 2)
        self.assertEqual(pairs["lstm"]["p_holm"], 1)
        with self.assertRaises(ValueError):
            list(timed_policies(test[:-3], plan))
