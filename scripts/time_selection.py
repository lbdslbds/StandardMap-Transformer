"""Retrospective selection of an architecture's scale and data volume under real time caps."""

from statistics import fmean, median, pstdev

from .records import grouped

LIMITS = (8, 32, 128, 512)
FIELDS = (
    "train_seconds",
    "train_forward_gmacs",
    "single_ms",
    "rollout_rmse",
    "one_step_mse",
    "valid_steps",
)


def hold_out(group, seed, limit):
    """Pick the configuration before looking at the held-out timing or any test data."""
    choices = []
    for key, batch in grouped(group, ("budget", "factor", "epochs")).items():
        others = [r for r in batch if int(r["seed"]) != seed]
        times = [float(r["train_seconds"]) for r in others]
        if max(times) <= limit:
            scores = [float(r["val_rollout_rmse"]) for r in others]
            choices.append((fmean(scores), fmean(times), key, max(times)))
    result = {
        "seed": seed,
        "candidates": len(choices),
        "status": "no_candidate",
        "budget": None,
        "factor": None,
        "planned_epochs": None,
        "calibration_val_rmse": None,
        "calibration_max_seconds": None,
        "epochs": None,
        **dict.fromkeys(FIELDS),
    }
    if not choices:
        return result
    loss, _, (budget, factor, plan), worst = min(choices, key=lambda row: row[:2])
    result.update(
        budget=budget,
        factor=factor,
        planned_epochs=plan,
        calibration_val_rmse=loss,
        calibration_max_seconds=worst,
    )
    # Replay only the chosen training path. Never use a later epoch or a different path.
    feasible = [
        r
        for r in group
        if int(r["seed"]) == seed
        and r["budget"] == budget
        and r["factor"] == factor
        and int(r["epochs"]) <= int(plan)
        and float(r["train_seconds"]) <= limit
    ]
    if not feasible:
        result["status"] = "no_checkpoint"
        return result
    held = max(feasible, key=lambda row: int(row["epochs"]))
    result.update(
        status="as_planned" if int(held["epochs"]) == int(plan) else "earlier",
        epochs=held["epochs"],
        **{k: held[k] for k in FIELDS},
    )
    return result


def replay(rows, large_budget, limits=LIMITS):
    attempts, summary = [], []
    for (k,), data in grouped(rows, ("k",)).items():
        seeds = sorted({int(r["seed"]) for r in data})
        architectures = grouped(data, ("model",))
        for limit in limits:
            by_model = {}
            for (name,), group in architectures.items():
                identity = {"k": k, "limit_seconds": limit, "model": name}
                selected = [{**identity, **hold_out(group, seed, limit)} for seed in seeds]
                attempts.extend(selected)
                by_model[name] = selected
            common = set.intersection(
                *[
                    {r["seed"] for r in batch if r["epochs"] is not None}
                    for batch in by_model.values()
                ]
            )
            for name, batch in by_model.items():
                valid = [r for r in batch if r["seed"] in common]
                row = {
                    "k": k,
                    "limit_seconds": limit,
                    "model": name,
                    "runs": len(valid),
                    "attempts": len(batch),
                    **{
                        state: sum(r["status"] == state for r in batch)
                        for state in ("as_planned", "earlier", "no_checkpoint", "no_candidate")
                    },
                    "candidates": fmean(r["candidates"] for r in batch),
                    "large_picks": sum(int(r["budget"]) == large_budget for r in valid)
                    if valid and name != "linear"
                    else None,
                    "extra_data_picks": sum(int(r["factor"]) == 8 for r in valid)
                    if valid
                    else None,
                    "median_epochs": median(int(r["epochs"]) for r in valid) if valid else None,
                }
                for metric in FIELDS:
                    values = [float(r[metric]) for r in valid]
                    row[metric + "_mean"] = fmean(values) if values else None
                    row[metric + "_std"] = pstdev(values) if values else None
                summary.append(row)
    return summary, attempts
