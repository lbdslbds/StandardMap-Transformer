"""Post-hoc sensitivity of window/rate choices to leaving out one calibration seed."""

import csv
import math
from pathlib import Path
from statistics import fmean

from .records import grouped

ROOT = Path("docs/results")
KEYS = ("k", "model", "budget")
DEFAULT = (8, 0.002)


def setting(row):
    return int(row["window"]), float(row["lr"])


def candidates(rows, omitted=None):
    """Reapply the original eligibility and tie rules on the remaining validation runs."""
    kept = [r for r in rows if r["seed"] != omitted]
    ids = {r["seed"] for r in kept}
    options = []
    for _, group in grouped(kept, ("window", "lr")).items():
        if len(group) != len(ids) or {r["seed"] for r in group} != ids:
            raise ValueError("Missing or duplicated calibration run")
        if all(r.get("status", "ok") == "ok" for r in group):
            options.append(
                (
                    fmean(float(r["rollout_rmse"]) for r in group),
                    int(group[0]["projection_macs"]),
                    *setting(group[0]),
                )
            )
    return sorted(options)


def analyze(rows, plans):
    """No target or held-out test scores are inputs to this calculation."""
    records, details = [], []
    grids = grouped(rows, KEYS)
    for plan in plans:
        key = tuple(plan[f] for f in KEYS)
        grid = grids.pop(key)
        seeds = sorted({r["seed"] for r in grid})
        if len(seeds) != 4 or len(grid) != 36:
            raise ValueError(f"Expected four complete grids: {key}")
        options = candidates(grid)
        best = setting(plan)
        selected = options[0][-2:] if options else DEFAULT
        if selected != best or int(plan["candidates"]) != len(options):
            raise ValueError(f"Frozen choice differs at {key}")
        if options and not math.isclose(
            float(plan["validation_rmse"]), options[0][0], rel_tol=1e-12
        ):
            raise ValueError(f"Different validation score at {key}")
        chosen = []
        for seed in seeds:
            pool = candidates(grid, omitted=seed)
            w, lr = pool[0][-2:] if pool else DEFAULT
            chosen.append((w, lr))
            details.append(
                {
                    **dict(zip(KEYS, key, strict=True)),
                    "omitted_seed": seed,
                    "window": w,
                    "lr": lr,
                    "candidates": len(pool),
                    "matches": int((w, lr) == best),
                }
            )
        records.append(
            {
                **dict(zip(KEYS, key, strict=True)),
                "window": best[0],
                "lr": best[1],
                "candidates": len(options),
                "runner_up_gap": options[1][0] - options[0][0] if len(options) > 1 else "",
                "same_window": sum(w == best[0] for w, _ in chosen),
                "same_lr": sum(lr == best[1] for _, lr in chosen),
                "matches": chosen.count(best),
            }
        )
    if grids:
        raise ValueError("Some calibration grids have no matching plan")
    return records, details


def calculate(read):
    rows = [{**r, "budget": "16ep"} for r in read("preference_calibration")]
    plans = [{**r, "budget": "16ep"} for r in read("preference_plan") if r["policy"] == "joint"]
    return analyze(rows + read("timed_search_calibration"), plans + read("timed_search_plan"))


def main():
    def read(name):
        with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    stats, details = calculate(read)
    for name, rows in (("preference_stability", stats), ("preference_omissions", details)):
        with (ROOT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        f"Checked {len(stats)} frozen settings against {len(details)} leave-one-seed-out choices."
    )


if __name__ == "__main__":
    main()
