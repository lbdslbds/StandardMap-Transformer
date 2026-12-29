"""Find the cheapest measured training plan that meets a 50-step validation target.

This is an offline replay of the published grid. No PyTorch or hardware is required.
"""

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import fmean

from .records import grouped

ROOT = Path("docs/results")
TARGETS = {0.2: (0.8, 0.5), 1.5: (1.3, 1.2), 5.0: (1.75, 1.71)}
WORKLOADS = (
    ("cpu", 1, 1),
    ("cpu", 1, 12800),
    ("xpu", 1, 12800),
    ("cpu", 128, 12800),
    ("xpu", 128, 12800),
    ("xpu", 128, 1280000),
)
RULES = ("mean", "all")
FIELDS = (
    "budget",
    "factor",
    "epochs",
    "parameters",
    "train_forward_gmacs",
    "update_peak_mib",
    "val_mean",
    "val_max",
    "expected_train_s",
    "batch_ms",
    "inference_s",
    "expected_total_s",
)
MEASURES = ("train_s", "inference_s", "total_s", "rollout_rmse", "valid_steps")


@dataclass(frozen=True)
class Goal:
    k: float
    max_rmse: float
    device: str = "xpu"
    batch: int = 128
    paths: int = 12800
    rule: str = "mean"
    max_gmacs: float | None = None
    max_update_mib: float | None = None
    max_batch_ms: float | None = None

    def __post_init__(self):
        if self.k not in TARGETS or self.device not in ("cpu", "xpu") or self.rule not in RULES:
            raise ValueError("Select a measured K, device and validation rule.")
        if self.batch not in (1, 128) or self.paths < 1 or self.paths % self.batch:
            raise ValueError("The path count must be a positive multiple of batch size (1 or 128).")
        for v in (self.max_rmse, self.max_gmacs, self.max_update_mib, self.max_batch_ms):
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError("Limits must be finite and nonnegative.")


def cases():
    for k, targets in TARGETS.items():
        for target, workload, rule in product(targets, WORKLOADS, RULES):
            yield Goal(k, target, *workload, rule)


def rank(plan):
    return (
        plan["expected_total_s"],
        plan["val_mean"],
        plan["train_forward_gmacs"],
        plan["model"],
        plan["budget"],
        plan["factor"],
        plan["epochs"],
    )


def choose(rows, latency, goal):
    """Accept calibration rows only. Selection never reads any test score."""
    options = []
    for (model, budget, factor, epochs), runs in grouped(
        rows, ("model", "budget", "factor", "epochs")
    ).items():
        raw = runs[0]
        size = "width64" if model == "linear" else "p" + str(budget)
        profile = latency[model, size]
        params = int(raw["parameters"])
        if int(profile["parameters"]) != params:
            raise ValueError(f"Parameter mismatch for {model}, {size}")
        ms = float(profile["p50_ms"])
        macs = float(raw["train_forward_gmacs"])
        mib = float(raw["update_peak_mib"])
        limits = ((ms, goal.max_batch_ms), (macs, goal.max_gmacs), (mib, goal.max_update_mib))
        if any(bound is not None and value > bound for value, bound in limits):
            continue
        losses = [float(r["val_rollout_rmse"]) for r in runs]
        avg = fmean(losses)
        if (avg if goal.rule == "mean" else max(losses)) > goal.max_rmse:
            continue
        training = fmean(float(r["train_seconds"]) for r in runs)
        inference = ms * (goal.paths // goal.batch) / 1000
        options.append(
            {
                "model": model,
                "budget": int(budget),
                "factor": int(factor),
                "epochs": int(epochs),
                "parameters": params,
                "train_forward_gmacs": macs,
                "update_peak_mib": mib,
                "val_mean": avg,
                "val_max": max(losses),
                "expected_train_s": training,
                "batch_ms": ms,
                "inference_s": inference,
                "expected_total_s": training + inference,
            }
        )
    return min(options, key=rank) if options else None, len(options)


def summary(goal, model, rows):
    valid = [r for r in rows if r["status"] == "planned"]
    return {
        **asdict(goal),
        "model": model,
        "folds": len(rows),
        "runs": len(valid),
        "hits": sum(r["hit"] for r in valid),
        "selected": sum(r["chosen"] for r in valid),
        **{key + "_mean": fmean(r[key] for r in valid) if valid else None for key in MEASURES},
    }


def evaluate(scores, prices, goal):
    """Freeze each fold's ten plans and their winner before looking up the held-out records."""
    data = [r for r in scores if float(r["k"]) == goal.k]
    seeds = sorted({int(r["seed"]) for r in data})
    if len(seeds) < 2:
        raise ValueError("Need at least two seeds for a held-out evaluation.")
    for key, rows in grouped(data, ("model", "budget", "factor", "epochs")).items():
        if sorted(int(r["seed"]) for r in rows) != seeds:
            raise ValueError(f"Missing or duplicate seed in {key}")
    latency = {
        (r["model"], r["size"]): r
        for r in prices
        if r["device"] == goal.device and int(r["horizon"]) == 50 and int(r["batch"]) == goal.batch
    }
    trials, policy, full = [], [], []
    groups = grouped(data, ("model",))
    for seed in [*seeds, None]:
        plans = []
        for (model,), rows in sorted(groups.items()):
            calibration = [r for r in rows if int(r["seed"]) != seed]
            plan, n = choose(calibration, latency, goal)
            plans.append(
                {
                    **asdict(goal),
                    "model": model,
                    "seed": seed,
                    "eligible": n,
                    "status": "planned" if plan else "no_candidate",
                    **(plan or dict.fromkeys(FIELDS)),
                }
            )
        best = min((r for r in plans if r["eligible"]), key=rank, default=None)
        for row in plans:
            row["chosen"] = int(row is best)
        if seed is None:
            # A usable recommendation using all validation seeds, never used for scoring.
            full = plans
            break
        for row in plans:
            row.update(train_s=None, total_s=None, rollout_rmse=None, valid_steps=None, hit=None)
            if row["eligible"]:
                (held,) = (
                    s
                    for s in groups[row["model"],]
                    if int(s["seed"]) == seed
                    and all(int(s[k]) == row[k] for k in ("budget", "factor", "epochs"))
                )
                seconds = float(held["train_seconds"])
                loss = float(held["rollout_rmse"])
                row.update(
                    train_s=seconds,
                    total_s=seconds + row["inference_s"],
                    rollout_rmse=loss,
                    valid_steps=float(held["valid_steps"]),
                    hit=int(loss <= goal.max_rmse),
                )
            trials.append(row)
        policy.append(best or {"status": "no_candidate"})
    stats = [summary(goal, m, batch) for (m,), batch in grouped(trials, ("model",)).items()]
    stats.append(summary(goal, "choice", policy))
    return stats, trials, full


def latency_sensitivity(scores, measurements, goal):
    """Reprice all six-seed validation plans with each measured inference trial separately."""
    data = [r for r in scores if float(r["k"]) == goal.k]
    prices = [
        r
        for r in measurements
        if r["device"] == goal.device and int(r["horizon"]) == 50 and int(r["batch"]) == goal.batch
    ]
    records = []
    trials = grouped(prices, ("trial",))
    if set(int(t) for (t,) in trials) != {1, 2, 3}:
        raise ValueError("Need three matching inference trials")
    for (trial,), rows in sorted(trials.items()):
        rates = {(r["model"], r["size"]): r for r in rows}
        if len(rates) != len(rows):
            raise ValueError(f"Duplicate measurement in trial {trial}")
        plan, n = choose(data, rates, goal)
        records.append(
            {
                **asdict(goal),
                "trial": trial,
                "eligible": n,
                "model": plan["model"] if plan else "",
                **(plan or dict.fromkeys(FIELDS)),
            }
        )
    return records


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(folder, outputs):
    for name, rows in zip(
        ("deployment", "deployment_seeds", "deployment_plans", "deployment_latency"),
        outputs,
        strict=True,
    ):
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def display(stats, plans, sensitivity):
    print("XPU training and 50-step test RMSE. Inference cost uses profiled batch medians.")
    print(
        "Models          params  data   epochs    val     fit_s   infer_s   total_s  plans   hits"
    )
    by_model = {r["model"]: r for r in stats}
    for r in sorted(plans, key=lambda r: r["expected_total_s"] if r["eligible"] else math.inf):
        name = r["model"]
        row = by_model[name]
        prefix = ("* " if r["chosen"] else "  ") + f"{name:<12}"
        if r["eligible"]:
            info = (
                f"{r['parameters']:>8}   {r['factor']}x   {r['epochs']:>5}  {r['val_mean']:.4f} "
                f"{r['expected_train_s']:>9.2f} {r['inference_s']:>9.2f} {r['expected_total_s']:>9.2f}"
            )
        else:
            info = f"{'no qualifying plan':^59}"
        print(f"{prefix}{info}   {row['runs']}/{row['folds']}    {row['hits']}/{row['folds']}")
    policy = by_model["choice"]
    print("* Cheapest plan on all validation seeds. Plans/hits are out-of-fold counts.")
    print(
        f"Cross-architecture choice: {policy['runs']}/{policy['folds']} plans, "
        f"{policy['hits']}/{policy['folds']} held-out hits."
    )
    print(
        "Repricing on inference trials 1-3:",
        ", ".join(
            f"{r['model']} ({r['parameters']} parameters)" if r["model"] else "no plan"
            for r in sensitivity
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Regenerate all published scenarios")
    parser.add_argument("--k", type=float, choices=TARGETS)
    parser.add_argument("--max-rmse", type=float, help="50-step circular RMSE in radians")
    parser.add_argument(
        "--rule", choices=RULES, help="Require the mean or all validation scores to pass"
    )
    parser.add_argument(
        "--device", choices=("cpu", "xpu"), help="Inference only. Training uses XPU."
    )
    parser.add_argument("--batch", type=int, choices=(1, 128))
    parser.add_argument(
        "--paths", type=int, help="Number of 50-step trajectories, in whole batches"
    )
    parser.add_argument("--max-gmacs", type=float, help="Single training run, main forward MACs")
    parser.add_argument("--max-update-mib", type=float, help="Measured 2,244-window update peak")
    parser.add_argument("--max-batch-ms", type=float, help="Median latency of a 50-step batch")
    parser.add_argument("--output-dir", type=Path, help="New folder for CSVs of a custom scenario")
    args = vars(parser.parse_args(argv))
    publish = args.pop("publish")
    out = args.pop("output_dir")
    options = {k: v for k, v in args.items() if v is not None}
    if publish:
        if options or out:
            parser.error("--publish does not accept overrides")
        goals, out = cases(), ROOT
    else:
        if "k" not in options or "max_rmse" not in options:
            parser.error("provide --k and --max-rmse, or use --publish")
        try:
            goals = [Goal(**options)]
        except ValueError as error:
            parser.error(str(error))
        if out:
            out.mkdir(parents=True, exist_ok=False)
    scores, prices = read("scaling_seeds"), read("rollout_cost")
    trials = read("rollout_cost_trials")
    outputs = ([], [], [], [])
    for goal in goals:
        results = (*evaluate(scores, prices, goal), latency_sensitivity(scores, trials, goal))
        for target, batch in zip(outputs, results, strict=True):
            target.extend(batch)
        if not publish:
            display(results[0], results[2], results[3])
    if out:
        save(out, outputs)
        print("Saved", *(len(part) for part in outputs), "records to", out)


if __name__ == "__main__":
    main()
