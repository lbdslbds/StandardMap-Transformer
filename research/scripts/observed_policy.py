"""Freeze candidates using only the three Standard Map runs, then select by validation."""

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import fmean

from .records import grouped
from .transfer_protocol import SOURCES, common_seeds

ROOT = Path("docs/results")
TABLE = Path("results/observed/plan/shortlist.csv")
NATIVE = ("one_step_rmse_native", "rollout_rmse_native")
POLICIES = ("standard_map", "fast", "random", "all")


def source_runs():
    with (ROOT / "compute_transfer_seeds.csv").open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["task"] in SOURCES]


def shortlist(records):
    """Equal weight per K. Break ties at the shortlist boundary by architecture ID."""
    if {r["task"] for r in records} != set(SOURCES):
        raise ValueError("Expected only the three source conditions")
    for budget in ("8s", "16ep"):
        grid = [r for r in records if r["budget"] == budget]
        keys = {(r["task"], r["seed"], r["model"]) for r in grid}
        expected = (
            len(SOURCES) * len({r["seed"] for r in records}) * len({r["model"] for r in records})
        )
        if len(keys) != expected or len(grid) != expected:
            raise ValueError(f"Missing or duplicated source measurement at {budget}")
        if any(
            r["status"] not in ("ok", "no_epoch") or (budget == "16ep" and r["status"] != "ok")
            for r in grid
        ):
            raise ValueError(f"Invalid source status at {budget}")
    ids = common_seeds(records)[SOURCES[0], "8s"]
    if len(ids) < 2:
        raise ValueError("Too few paired source seeds for the 8-second plan")
    data = grouped(
        [r for r in records if r["seed"] in ids and r["model"] != "linear"],
        ("task", "model", "budget"),
    )
    names = sorted({name for _, name, _ in data})
    if len(names) != 9:
        raise ValueError("Expected nine adjustable architectures")

    def ranking(budget, metric):
        positions = {m: [] for m in names}
        for k in SOURCES:
            scores = {}
            for m in names:
                rows = data[k, m, budget]
                if len(rows) != len(ids) or {r["seed"] for r in rows} != ids:
                    raise ValueError(f"Missing or duplicated source measurement: {k}, {m}")
                values = [float(r[metric]) for r in rows]
                if not all(0 <= x < math.inf for x in values):
                    raise ValueError(f"Invalid source measurement at {k}, {m}, {budget}")
                scores[m] = fmean(values)
            for m, v in scores.items():
                positions[m].append(
                    1
                    + sum(x < v for x in scores.values())
                    + (sum(x == v for x in scores.values()) - 1) / 2
                )
        return {m: fmean(x) for m, x in positions.items()}

    quality = ranking("8s", "one_step_mse")
    speed = ranking("16ep", "elapsed")
    chosen = sorted(names, key=lambda m: (quality[m], m))[:3]
    fast = sorted(names, key=lambda m: (speed[m], m))[:3]
    return [
        {
            "model": m,
            "source_seeds": len(ids),
            "source_mean_rank": quality[m],
            "source_speed_rank": speed[m],
            "standard_map": int(m in chosen),
            "fast": int(m in fast),
        }
        for m in names
    ]


def frozen(records, create=False, table=TABLE):
    plan = shortlist(records)
    if create and not table.exists():
        table.parent.mkdir(parents=True, exist_ok=True)
        with table.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(plan[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(plan)
    with table.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    if saved != [{k: str(v) for k, v in r.items()} for r in plan]:
        raise ValueError("Frozen station shortlist differs from source records")
    return plan


def decisions(plan, validation):
    """The caller supplies validation scores only, never target test error or elapsed time."""
    names = sorted(r["model"] for r in plan)
    if names != sorted(validation) or len(names) != 9:
        raise ValueError("Incomplete target validation scores")
    if not all(0 <= x < math.inf for x in validation.values()):
        raise ValueError("Invalid target validation loss")
    short = [r["model"] for r in plan if r["standard_map"]]
    fast = [r["model"] for r in plan if r["fast"]]
    if len(short) != 3 or len(fast) != 3:
        raise ValueError("Each shortlist must contain three networks")
    options = {
        "standard_map": [short],
        "fast": [fast],
        "random": combinations(names, 3),
        "all": [names],
    }
    return {
        policy: [min(subset, key=lambda m: (validation[m], m)) for subset in sets]
        for policy, sets in options.items()
    }


def evaluate(plan, usable):
    tests = [
        r
        for r in usable
        if r["task"] not in SOURCES and r["model"] != "linear" and r["budget"] == "8s"
    ]
    rows = []
    for (task, seed), group in grouped(tests, ("task", "seed")).items():
        picked = decisions(plan, {r["model"]: float(r["val_loss"]) for r in group})
        by_name = {r["model"]: r for r in group}
        for policy in POLICIES:
            names = picked[policy]
            rows.append(
                {
                    "task": task,
                    "seed": seed,
                    "policy": policy,
                    "sets": len(names),
                    "chosen": names[0] if len(names) == 1 else "",
                    "training_cap_s": 72 if policy == "all" else 24,
                    **{
                        key: fmean(float(by_name[m][key]) for m in names)
                        for key in ("one_step_mse", "rollout_rmse", "valid_steps", *NATIVE)
                    },
                }
            )
    return rows


if __name__ == "__main__":
    for row in frozen(source_runs(), create=True):
        print(row)
