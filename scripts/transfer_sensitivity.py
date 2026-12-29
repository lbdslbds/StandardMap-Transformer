"""Compare source quality with source speed using paired, whole-repeat resampling."""

import csv
from pathlib import Path

import numpy as np

from .observed_data import STATIONS
from .stats import ranks, spearman
from .transfer_protocol import BUDGETS, CASES, METRICS, REPEATS, SOURCES, TARGETS

ROOT = Path("docs/results")
PAUSED_REPEAT = 9
DRAWS = 4000


def indexed(rows, cases):
    """Index complete grids, retaining missed deadlines so the pairing is explicit."""
    models = sorted({r["model"] for r in rows})
    if len(models) != 10 or "linear" not in models:
        raise ValueError("Expected nine networks and one linear control")
    records = {}
    for row in rows:
        task, model, budget = row["task"], row["model"], row["budget"]
        repeat = int(row["seed"]) - cases[task][2] + 1
        key = task, repeat, model, budget
        if key in records or not 1 <= repeat <= REPEATS or budget not in BUDGETS:
            raise ValueError(f"Unexpected or duplicate measurement at {key}")
        if row["status"] not in ("ok", "no_epoch") or (budget == "16ep" and row["status"] != "ok"):
            raise ValueError(f"Invalid training status at {key}")
        records[key] = row
    if len(records) != len(cases) * REPEATS * len(models) * len(BUDGETS):
        raise ValueError("Incomplete measurement grid")
    return records, models


def complete_ids(records, models, tasks, budget):
    return [
        i
        for i in range(1, REPEATS + 1)
        if all(records[t, i, m, budget]["status"] == "ok" for t in tasks for m in models)
    ]


def cube(records, tasks, ids, models, budget, metric):
    arr = np.asarray(
        [[[float(records[t, i, m, budget][metric]) for m in models] for i in ids] for t in tasks]
    )
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite {metric}")
    return -arr if metric == "valid_steps" else arr


def correlations(source, speed, target, a, b):
    """a, b index whole repeats. Broadcast a single source ordering across all targets."""
    quality = ranks(source[:, a].mean(axis=-2)).mean(axis=0)
    runtime = ranks(speed[:, a].mean(axis=-2)).mean(axis=0)
    outcome = target[:, b].mean(axis=-2)
    return spearman(quality, outcome), spearman(runtime, outcome)


def summarize(source, speed, target, ids, paired, draws=DRAWS):
    """Compare both rules on identical draws, preserving within-period dependencies."""
    n, m = source.shape[1], target.shape[1]
    if n != len(ids) or (paired and n != m) or min(n, m) < 2:
        raise ValueError("Too few or misaligned complete repeats")
    a, b = np.arange(n), np.arange(m)
    quality, runtime = correlations(source, speed, target, a, b)
    leave = (quality.sum() - quality) / (len(quality) - 1)
    rng = np.random.default_rng(884031)
    src = rng.integers(n, size=(draws, n))
    dst = src if paired else rng.integers(m, size=(draws, m))
    boot, fast = correlations(source, speed, target, src, dst)
    boot, fast = boot.mean(axis=0), fast.mean(axis=0)
    low, high = np.quantile(boot, [0.025, 0.975])
    lower, upper = np.quantile(boot - fast, [0.025, 0.975])
    keep = a[np.asarray(ids) != PAUSED_REPEAT]
    other = keep if paired else b
    reduced = reduced_speed = None
    if len(keep) >= 2:
        x, y = correlations(source, speed, target, keep, other)
        reduced, reduced_speed = x.mean(), y.mean()
    return {
        "source_repeats": n,
        "target_repeats": m,
        "mean_spearman": quality.mean(),
        "speed_mean_spearman": runtime.mean(),
        "difference": (quality - runtime).mean(),
        "draws": draws,
        "mean_low": low,
        "mean_high": high,
        "difference_low": lower,
        "difference_high": upper,
        "without_9_source_repeats": len(keep),
        "without_9_target_repeats": len(other),
        "without_9_spearman": reduced,
        "without_9_speed_spearman": reduced_speed,
        "leave_one_target_out_min": leave.min(),
        "leave_one_target_out_max": leave.max(),
    }


def compare(simulated, measured, draws=DRAWS):
    sim, names = indexed(simulated, CASES)
    obs, station_names = indexed(measured, STATIONS)
    if names != station_names:
        raise ValueError("Different architecture pools")
    networks = [m for m in names if m != "linear"]
    for study, tasks, target in (("simulated", TARGETS, sim), ("measured", STATIONS, obs)):
        paired = study == "simulated"
        for budget in BUDGETS:
            ids = complete_ids(sim, names, CASES if paired else SOURCES, budget)
            other = ids if paired else complete_ids(obs, names, tasks, budget)
            speed = cube(sim, SOURCES, ids, networks, "16ep", "elapsed")
            for metric in METRICS:
                source = cube(sim, SOURCES, ids, networks, budget, metric)
                destination = cube(target, tasks, other, networks, budget, metric)
                yield {
                    "study": study,
                    "budget": budget,
                    "metric": metric,
                    "targets": len(tasks),
                    **summarize(source, speed, destination, ids, paired, draws),
                }


def main():
    def read(prefix):
        with (ROOT / f"{prefix}_seeds.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    rows = list(compare(read("compute_transfer"), read("observed")))
    with (ROOT / "transfer_sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Resampled {len(rows)} conditions using {DRAWS:,} whole-repeat draws each.")


if __name__ == "__main__":
    main()
