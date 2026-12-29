"""Chronology, fixed validation membership and training-only normalization."""

import csv
import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean, pstdev

from scripts.observed_data import (
    SPLITS,
    STATIONS,
    load,
    read_discharge,
    read_temperature,
    read_tide,
    select_blocks,
    standardized,
)
from scripts.observed_policy import decisions, evaluate, frozen, shortlist
from scripts.transfer_protocol import SOURCES


def source_grid():
    return [
        {
            "task": task,
            "model": f"m{i}",
            "seed": seed,
            "budget": cap,
            "status": "ok",
            "one_step_mse": i if i < 2 else 2,
            "elapsed": 10 - i,
        }
        for task in SOURCES
        for seed in (1, 2, 3)
        for i in range(9)
        for cap in ("8s", "16ep")
    ]


class ObservationTests(unittest.TestCase):
    def test_published_stations_and_scaling(self):
        for task in STATIONS:
            raw, meta = load(task)
            self.assertEqual({k: len(v) for k, v in raw.items()}, SPLITS)
            self.assertLess(meta["train_end"], meta["validation_start"])
            self.assertLess(meta["validation_end"], meta["test_start"])
            train, validation, test = standardized(task)
            values = [x[0] for row in train for x in row]
            self.assertEqual(len(values), 14688)
            self.assertAlmostEqual(fmean(values), 0)
            self.assertAlmostEqual(pstdev(values), 1)
            for name, part in (("validation", validation), ("test", test)):
                self.assertEqual(len(part), len(raw[name]))
                original = part[-1][-1][0] * meta["train_std"] + meta["train_mean"]
                self.assertAlmostEqual(original, raw[name][-1][-1])

    def test_fixed_intervals_skip_gaps_without_splicing(self):
        start, step = datetime(2022, 1, 1), timedelta(days=1)
        data = [(start + i * step, float(i)) for i in range(9) if i != 4]
        grid = select_blocks(reversed(data), start + 9 * step, step, size=3, count=2)
        self.assertEqual(grid, [(start, [0, 1, 2]), (start + 6 * step, [6, 7, 8])])
        with self.assertRaisesRegex(ValueError, "Only 2"):
            select_blocks(data, start + 9 * step, step, size=3, count=3)
        for extra in (data[0], (start + 4 * step, math.nan)):
            with self.assertRaisesRegex(ValueError, "Duplicate or nonfinite"):
                select_blocks([*data, extra], start + 9 * step, step, size=3, count=2)

    def test_station_flags_and_month_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Leap year February. Drop day 2 (quality flag) and day 3 (missing).
            line = "USW00094728202002TMAX" + "  105  0" + "  300 I0" + "-9999   " + "  111  0" * 28
            (base / "USW00094728.dly").write_text(line + "\n", encoding="ascii")
            temperatures = list(read_temperature(base))
            self.assertEqual(temperatures[0], (datetime(2020, 2, 1), 10.5))
            self.assertEqual(len(temperatures), 27)
            self.assertEqual(temperatures[-1], (datetime(2020, 2, 29), 11.1))
            for year in range(2020, 2024):
                (base / f"9414290-{year}.csv").write_text(
                    "Date Time, Water Level, Sigma, I, L \n"
                    f"{year}-01-01 00:00,-1,0.1,0,0\n"
                    f"{year}-01-01 01:00,4,0.1,1,0\n"
                    f"{year}-01-01 02:00,2,0.1,0,1\n"
                    f"{year}-01-01 03:00,,,0,0\n",
                    encoding="ascii",
                )
            self.assertEqual([v for _, v in read_tide(base)], [-1] * 4)
            for year in range(1900, 2025, 25):
                with (base / f"delaware-{year}.csv").open("w", encoding="ascii", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            "monitoring_location_id",
                            "parameter_code",
                            "statistic_id",
                            "unit_of_measure",
                            "time",
                            "approval_status",
                            "qualifier",
                            "value",
                        ]
                    )
                    for day, (status, note) in enumerate(
                        [("Approved", ""), ("Provisional", ""), ("Approved", "ESTIMATED")], 1
                    ):
                        writer.writerow(
                            [
                                "USGS-01463500",
                                "00060",
                                "00003",
                                "ft^3/s",
                                f"{year}-01-0{day}",
                                status,
                                note,
                                day * 10,
                            ]
                        )
            self.assertEqual([v for _, v in read_discharge(base)], [10] * 5)

    def test_plan_uses_validation_only_and_safe_ties(self):
        plan = shortlist(source_grid())
        self.assertEqual([r["model"] for r in plan if r["standard_map"]], ["m0", "m1", "m2"])
        self.assertEqual([r["model"] for r in plan if r["fast"]], ["m6", "m7", "m8"])
        val = {f"m{i}": 0 if i > 0 else 1 for i in range(9)}
        chosen = decisions(plan, val)
        self.assertEqual(chosen["standard_map"], ["m1"])
        self.assertEqual(chosen["fast"], ["m6"])
        self.assertEqual(chosen["all"], ["m1"])
        self.assertEqual(len(chosen["random"]), 84)
        rows = [
            dict(
                task="tide",
                seed=2202,
                model=m,
                budget="8s",
                val_loss=v,
                one_step_mse=0,
                rollout_rmse=1,
                valid_steps=40,
                one_step_rmse_native=1,
                rollout_rmse_native=3,
            )
            for m, v in val.items()
        ]
        rows[1]["one_step_mse"] = 99
        results = evaluate(plan, rows)
        self.assertEqual(results[0]["chosen"], "m1")
        self.assertEqual(results[0]["one_step_mse"], 99)
        self.assertEqual([r["training_cap_s"] for r in results], [24, 24, 24, 72])
        with self.assertRaises(ValueError):
            decisions(plan, {"m1": 1})

    def test_frozen_source_does_not_silently_change(self):
        records = source_grid()
        records[0]["status"] = "no_epoch"
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "frozen.csv"
            plan = frozen(records, create=True, table=table)
            self.assertTrue(all(p["source_seeds"] == 2 for p in plan))
            self.assertEqual(plan, frozen(records, table=table))
            for row in records:
                if row["model"] == "m1":
                    row["one_step_mse"] = 99
            with self.assertRaisesRegex(ValueError, "Frozen"):
                frozen(records, create=True, table=table)

    def test_shortlist_rejects_partial_target_contaminated_or_nonfinite_inputs(self):
        source = source_grid()
        for bad in (
            source[:-1],
            source[1:] + [source[-1]],
            [*source, dict(source[0], task="tide")],
            [dict(source[0], one_step_mse=math.nan), *source[1:]],
            [source[0], dict(source[1], elapsed=math.inf), *source[2:]],
        ):
            with self.assertRaises(ValueError):
                shortlist(bad)
        with self.assertRaisesRegex(ValueError, "validation loss"):
            decisions(shortlist(source), {f"m{i}": math.nan if i == 0 else 0 for i in range(9)})
