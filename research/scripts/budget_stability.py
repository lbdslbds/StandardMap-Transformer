"""Sensitivity to variation in the runtime of a fixed number of optimizer updates."""

import csv
from itertools import product
from pathlib import Path
from statistics import correlation, fmean, median

from .observed_data import STATIONS
from .records import grouped
from .transfer_protocol import CASES, METRICS, REPEATS, SOURCES, TARGETS, common_seeds

ROOT = Path("docs/results")
HALVES = ("faster", "slower")
STUDIES = {"simulated": CASES, "measured": STATIONS}


def partition(records, study):
    """No prediction score participates in determining a faster or slower repeat."""
    tasks = STUDIES[study]
    times = [r for r in records if r["budget"] == "16ep"]
    cells = grouped(times, ("task", "model"))
    expected = set(range(1, REPEATS + 1))
    ratios = {index: [] for index in expected}
    if len(cells) != 10 * len(tasks):
        raise ValueError(f"Incomplete workload: {study}")
    for (task, model), sample in cells.items():
        first = tasks[task][2]
        values = {int(r["seed"]) - first + 1: float(r["elapsed"]) for r in sample}
        if len(sample) != REPEATS or values.keys() != expected or min(values.values()) <= 0:
            raise ValueError(f"Incomplete timing for {task} {model}")
        center = median(values.values())
        for index, seconds in values.items():
            ratios[index].append(seconds / center)
    order = sorted(expected, key=lambda i: (median(ratios[i]), i))
    summaries = []
    for i in sorted(expected):
        batch = [r for r in records if int(r["seed"]) - tasks[r["task"]][2] + 1 == i]
        eight = [r for r in batch if r["budget"] == "8s" and r["model"] != "linear"]
        summaries.append(
            {
                "study": study,
                "repeat": i,
                "half": HALVES[int(i not in order[: REPEATS // 2])],
                "fits": len(ratios[i]),
                "relative_time": median(ratios[i]),
                "median_16ep_s": median(
                    float(r["elapsed"]) for r in batch if r["budget"] == "16ep"
                ),
                "mean_net_epochs_8s": fmean(int(r["epochs"]) for r in eight),
                "net_misses_8s": sum(r["status"] != "ok" for r in eight),
            }
        )
    return summaries


def mean_positions(rows, metric):
    """Return tied ranks of mean scores for the nine networks, sorted by name."""
    cells = grouped(rows, ("model",))
    sign = -1 if metric == "valid_steps" else 1
    numbers = [sign * fmean(float(r[metric]) for r in cells[key]) for key in sorted(cells)]
    if len(numbers) != 9 or len(set(numbers)) == 1:
        raise ValueError("Expected nine networks with a defined ranking")
    return [1 + sum(x < v for x in numbers) + (numbers.count(v) - 1) / 2 for v in numbers]


def compare(raw):
    timings = [r for study, rows in raw.items() for r in partition(rows, study)]
    halves = {(r["study"], r["repeat"]): r["half"] for r in timings}
    data = {}
    for study, records in raw.items():
        # Both 8s and 16ep are compared on the same 8s-complete seed set.
        eligible = common_seeds(records)
        for row in records:
            task = row["task"]
            if row["seed"] not in eligible[task, "8s"] or row["model"] == "linear":
                continue
            repeat = int(row["seed"]) - STUDIES[study][task][2] + 1
            key = task, halves[study, repeat], row["budget"]
            data.setdefault(key, []).append(row)
    results = []
    for target in (*TARGETS, *STATIONS):
        for src, dst, limit, metric in product(HALVES, HALVES, ("8s", "16ep"), METRICS):
            groups = [data.get((task, src, limit), []) for task in SOURCES]
            actual = data.get((target, dst, limit), [])
            n, m = len(groups[0]) // 9, len(actual) // 9
            row = {
                "target": target,
                "source_half": src,
                "target_half": dst,
                "budget": limit,
                "metric": metric,
                "source_runs": n,
                "target_runs": m,
                "spearman": None,
            }
            if n >= 2 and m >= 2:
                ranks = [mean_positions(g, metric) for g in groups]
                score = [fmean(q) for q in zip(*ranks, strict=True)]
                other = mean_positions(actual, metric)
                row["spearman"] = correlation(score, other, method="ranked")
            results.append(row)
    return timings, results


def main():
    def read(name):
        with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    times, relations = compare(
        {"simulated": read("compute_transfer_seeds"), "measured": read("observed_seeds")}
    )
    for name, rows in (("runtime_repeats", times), ("runtime_correlations", relations)):
        with (ROOT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Checked {len(times)} measurement periods and {len(relations)} paired correlations.")


if __name__ == "__main__":
    main()
