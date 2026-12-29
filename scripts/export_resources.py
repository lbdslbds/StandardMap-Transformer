"""Audit and summarize throughput, equal-time comparisons and the scaling experiment."""

import json
from itertools import product

import numpy as np

from standard_map.benchmark import adjust_holm, all_pairs, rank_agreement
from standard_map.models import MODEL_NAMES
from standard_map.report import read_rows

from .export_study import DEST, ROOT, STRENGTHS, audit, save
from .records import grouped
from .run_scaling import BATCH_SIZE, BUDGETS, EPOCHS, LEARNED, MATCHED_EPOCHS, SHARED_EPOCHS
from .run_scaling import SEEDS as SCALE_SEEDS
from .run_timed import LIMITS
from .run_timed import SEEDS as TIMED_SEEDS
from .stats import paired_effect, pareto_front, spearman, summarize
from .time_selection import replay

SCORES = ("one_step_mse", "rollout_rmse", "valid_steps")
CAPS = (*[f"{value:g}s" for value in LIMITS], "16ep")
# Shared ceilings on forward projections across the full capacity × dataset grid.
# At 64 GMAC every model has at least one 96-update option in the small tier.
GMAC_LIMITS = (64, 512, 4096)
# Retrospective cost of five validation seeds for every candidate plus one final fit.
SEARCH_LIMITS = (1024, 8192, 65536)
SEARCH_COSTS = (
    "calibration_gmacs",
    "calibration_seconds",
    "total_forward_gmacs",
    "total_train_seconds",
)


def profiles(prefix=""):
    root = ROOT / (prefix + "profiles")
    meta = json.loads((root / "profile.json").read_text(encoding="utf-8"))
    tests = read_rows(root / "profiles.csv")
    groups = grouped(tests, ("size", "model", "operation", "batch"))
    tasks = len(meta["train_batches"])
    assert len(groups) == 2 * len(MODEL_NAMES) + tasks * len(LEARNED) + 2 * (2 + tasks) * (
        len(LEARNED) - 1
    )
    rows = []
    for _, trials in sorted(groups.items()):
        assert len(trials) == meta["trials"] and {int(t["trial"]) for t in trials} == set(
            range(1, meta["trials"] + 1)
        )
        row = {
            name: trials[0][name]
            for name in (
                "size",
                "model",
                "operation",
                "batch",
                "parameters",
                "hidden",
                "projection_macs",
            )
        }
        for name in row:
            assert len({item[name] for item in trials}) == 1
        for metric in ("p50_ms", "p90_ms", "mean_ms", "samples_per_second"):
            values = np.array([float(r[metric]) for r in trials])
            assert np.isfinite(values).all() and np.all(values > 0)
            row[metric] = float(np.median(values))
            if metric == "p50_ms":
                row["min_trial_p50_ms"], row["max_trial_p50_ms"] = min(values), max(values)
        peaks = [float(r["peak_mib"]) for r in trials if r["peak_mib"]]
        row["peak_mib"] = max(peaks) if peaks else None
        rows.append(row)
    save(prefix + "profile_trials.csv", tests)
    save(prefix + "profiles.csv", rows)
    return rows


def audit_time_case(case, k, seed):
    rows = read_rows(case / "scores.csv")
    history = grouped(read_rows(case / "history.csv"), ("model",))
    seen = {(r["model"], r["budget"]) for r in rows}
    expected = {
        (model, cap)
        for model, cap in product(LEARNED, CAPS)
        if cap == "16ep" or float(history[model,][0]["elapsed"]) <= float(cap[:-1])
    }
    assert seen == expected and len(rows) == len(expected), (case, expected - seen)
    for row in rows:
        assert float(row["k"]) == k and int(row["seed"]) == seed
        records = history[row["model"],]
        budget = row["budget"]
        if budget == "16ep":
            n = 16
        else:
            limit = float(budget[:-1])
            n = sum(float(r["elapsed"]) <= limit for r in records)
            assert n and n < len(records)
        assert int(row["epochs"]) == n and int(row["updates"]) == 27 * n
        assert float(records[n - 1]["elapsed"]) == float(row["elapsed"])
        best = np.argmin([float(r["val_loss"]) for r in records[:n]])
        assert int(row["best_epoch"]) == best + 1
        assert float(row["val_loss"]) == float(records[best]["val_loss"])
    return rows


def timed(profile_rows, prefix=""):
    data, tests, consistency, coverage, complete = [], [], [], [], []
    for k, seed in product(STRENGTHS, TIMED_SEEDS):
        data.extend(audit_time_case(ROOT / (prefix + "timed") / f"k-{k}-s{seed}", k, seed))
    groups = grouped(data, ("k", "budget"))
    for k, cap in product(map(str, STRENGTHS), CAPS):
        values = groups[k, cap]
        available = {name: {r["seed"] for r in values if r["model"] == name} for name in LEARNED}
        common = set.intersection(*available.values())
        for model, seeds in available.items():
            coverage.append(
                {
                    "k": k,
                    "budget": cap,
                    "model": model,
                    "available": len(seeds),
                    "paired": len(common),
                    "attempts": len(TIMED_SEEDS),
                }
            )
        if not common:
            continue
        paired = [r for r in values if r["seed"] in common]
        complete.extend(paired)
        scores = [{**row, **{m: float(row[m]) for m in SCORES}} for row in paired]
        tests.extend({"k": k, "budget": cap, **r} for r in all_pairs(scores))
        consistency.append(
            {"k": k, "budget": cap, **{m: rank_agreement(scores, m) for m in SCORES}}
        )
    # Keep the planned family size even if a device is too slow for the shortest cap.
    planned = len(STRENGTHS) * len(CAPS) * len(LEARNED) * (len(LEARNED) - 1) // 2
    adjust_holm(tests + [{"p_sign": 1.0} for _ in range(planned - len(tests))])
    summary = summarize(
        complete, ("k", "budget", "model"), ("epochs", "updates", "elapsed", "best_epoch", *SCORES)
    )
    latency = {
        r["model"]: r["p50_ms"]
        for r in profile_rows
        if r["size"] == "width64" and r["batch"] == "1"
    }
    for group in grouped(summary, ("k", "budget")).values():
        for r in group:
            r["single_ms"] = latency[r["model"]]
        for field in ("elapsed_mean", "single_ms"):
            flags = pareto_front(group, field, "rollout_rmse_mean")
            for r, flag in zip(group, flags, strict=True):
                # Epoch completion granularity under a cap is not a training speed comparison.
                r[field + "_frontier"] = (
                    flag if field == "single_ms" or r["budget"] == "16ep" else None
                )
    save(prefix + "timed_seeds.csv", data)
    save(prefix + "timed_coverage.csv", coverage)
    save(prefix + "timed.csv", summary)
    # Sensitivity check: require the same seeds across all budgets, including the
    # shortest. This can exclude unusually slow periods even from the epoch control.
    balanced = []
    for group in grouped(complete, ("k", "seed")).values():
        if len(group) == len(CAPS) * len(LEARNED):
            balanced.extend(group)
    if balanced:
        save(
            prefix + "timed_common.csv",
            summarize(
                balanced, ("k", "budget", "model"), ("epochs", "updates", "elapsed", *SCORES)
            ),
        )
    save(prefix + "timed_pairwise.csv", tests)
    save(prefix + "timed_rank_agreement.csv", consistency)
    return summary


def matched_sessions(first, second):
    """Compare the same training seeds twice, without counting them as new repeats."""
    cases = [grouped(table, ("k", "budget", "seed")) for table in (first, second)]
    summaries, scores = [], []
    for k, cap in product(map(str, STRENGTHS), CAPS):
        common = [
            (k, cap, str(seed))
            for seed in TIMED_SEEDS
            if all(len(table[k, cap, str(seed)]) == len(LEARNED) for table in cases)
        ]
        if not common:
            continue
        values = []
        for table in cases:
            batch = [r for case in common for r in table[case]]
            by_model = grouped(batch, ("model",))
            values.append(
                {
                    model: {
                        field: np.mean([float(r[field]) for r in by_model[model,]])
                        for field in ("rollout_rmse", "valid_steps", "epochs", "elapsed")
                    }
                    for model in LEARNED
                }
            )
        identity = {"k": k, "budget": cap, "paired": len(common)}
        a, b = [[d[m]["rollout_rmse"] for m in LEARNED] for d in values]
        summaries.append(
            {
                **identity,
                "spearman_rmse": float(spearman(a, b)),
                "first_lowest": LEARNED[np.argmin(a)],
                "repeat_lowest": LEARNED[np.argmin(b)],
            }
        )
        for model in LEARNED:
            scores.append(
                {
                    **identity,
                    "model": model,
                    **{
                        tag + "_" + key: score
                        for tag, session in zip(("first", "repeat"), values, strict=True)
                        for key, score in session[model].items()
                    },
                }
            )
    return summaries, scores


def replication():
    for name, file in (("timed", "timing.json"), ("profiles", "profile.json")):
        configs = []
        for prefix in ("", "repeat_"):
            cfg = json.loads((ROOT / (prefix + name) / file).read_text(encoding="utf-8"))
            cfg.pop("output_dir")
            configs.append(cfg)
        assert configs[0] == configs[1], f"Session settings changed in {name}"
    timed(profiles("repeat_"), "repeat_")
    summary, scores = matched_sessions(
        read_rows(DEST / "timed_seeds.csv"), read_rows(DEST / "repeat_timed_seeds.csv")
    )
    save("timed_replication.csv", summary)
    save("timed_replication_models.csv", scores)


def scale_case(root, k, seed, budget, factor):
    case = root / f"k-{k}-p{budget}-x{factor}-s{seed}"
    path = case / (case / "completed.txt").read_text(encoding="utf-8").strip()
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert cfg["parameter_budget"] == budget and cfg["seeds"] == [seed] and cfg["k"] == k
    assert (
        cfg["train_count"] == 153 * factor
        and cfg["validation_count"] == 39
        and cfg["test_trajectories"] == 128
    )
    assert cfg["layers"] == 2 and cfg["heads"] == 2 and cfg["window"] == 8
    final, _ = audit(path)
    by_model = {r["model"]: r for r in final}
    records = read_rows(path / "budgets.csv")
    history = grouped(read_rows(path / "history.csv"), ("model",))
    names = set(LEARNED) if budget == BUDGETS[0] else set(LEARNED) - {"linear"}
    assert cfg["batch_size"] == BATCH_SIZE
    assert cfg["selection_interval"] * 6 * factor == 48
    epochs = EPOCHS[factor]
    expected = set(product(names, epochs))
    assert (
        len(records) == len(expected)
        and {(r["model"], int(r["epochs"])) for r in records} == expected
    )
    for row in records:
        name, limit = row["model"], int(row["epochs"])
        series = history[name,][:limit]
        assert int(row["seed"]) == seed
        assert int(row["updates"]) == limit * 6 * factor
        assert float(row["train_seconds"]) == float(series[-1]["checkpoint_seconds"]) > 0
        eligible = [r for r in series if int(r["epoch"]) * factor % 8 == 0] or series
        assert int(row["selection_rounds"]) == len(eligible)
        best = min(eligible, key=lambda r: float(r["val_loss"]))
        assert int(row["best_epoch"]) == int(best["epoch"])
        assert float(row["val_loss"]) == float(best["val_loss"])
        if limit == epochs[-1]:
            for metric in SCORES:
                assert row[metric] == by_model[name][metric]
        if name != "linear":
            assert abs(int(row["parameters"]) / budget - 1) < 0.03
        yield {
            "k": k,
            "budget": budget if name != "linear" else 0,
            "factor": factor,
            "train_count": 153 * factor,
            **{
                key: row[key]
                for key in (
                    "model",
                    "seed",
                    "parameters",
                    "hidden",
                    "epochs",
                    "updates",
                    "selection_rounds",
                    "best_epoch",
                    "train_seconds",
                    "val_loss",
                    "val_rollout_rmse",
                    *SCORES,
                )
            },
        }


def scaling_effects(rows):
    effects = []
    for (k, model), group in grouped(rows, ("k", "model")).items():
        for metric in SCORES:
            cells = {
                (r["budget"], r["factor"], int(r["epochs"]), int(r["seed"])): float(r[metric])
                for r in group
            }

            def values(budget, factor, epoch, cells=cells):
                return np.array([cells[budget, factor, epoch, seed] for seed in SCALE_SEEDS])

            def compare(
                kind, budget, factor, epochs, delta, updates=None, k=k, model=model, metric=metric
            ):
                effects.append(
                    {
                        "k": k,
                        "model": model,
                        "metric": metric,
                        "comparison": kind,
                        "budget": budget,
                        "factor": factor,
                        "epochs": epochs,
                        "matched_updates": updates,
                        **paired_effect(delta),
                    }
                )

            for budget in (0,) if model == "linear" else BUDGETS:
                for epochs in SHARED_EPOCHS:
                    compare(
                        "more_data",
                        budget,
                        None,
                        epochs,
                        values(budget, 8, epochs) - values(budget, 1, epochs),
                    )
                for factor in (1, 8):
                    compare(
                        "more_epochs",
                        budget,
                        factor,
                        "16-8",
                        values(budget, factor, 16) - values(budget, factor, 8),
                    )
                for short, long in MATCHED_EPOCHS:
                    compare(
                        "more_data_equal_updates",
                        budget,
                        None,
                        f"{short}-{long}",
                        values(budget, 8, short) - values(budget, 1, long),
                        updates=long * 6,
                    )
            if model == "linear":
                continue
            small, large = BUDGETS
            for epochs in SHARED_EPOCHS:
                gains = []
                for factor in (1, 8):
                    delta = values(large, factor, epochs) - values(small, factor, epochs)
                    gains.append(delta)
                    compare("more_parameters", None, factor, epochs, delta)
                compare("data_parameter_interaction", None, None, epochs, gains[1] - gains[0])
            for short, long in MATCHED_EPOCHS:
                gains = []
                for factor, epochs in ((1, long), (8, short)):
                    delta = values(large, factor, epochs) - values(small, factor, epochs)
                    gains.append(delta)
                    compare("more_parameters_equal_updates", None, factor, epochs, delta, long * 6)
                compare(
                    "interaction_equal_updates",
                    None,
                    None,
                    f"{short}-{long}",
                    gains[1] - gains[0],
                    long * 6,
                )
    return effects


def search_grid(group, limit):
    """Raise a common cost ceiling, always including whole ties and reserving a final fit.

    Epoch checkpoints on one trajectory of optimization share the cost of the longest run.
    The ceiling depends on model shape and number of updates only, never on a score.
    """
    repeats = len({row["seed"] for row in group}) - 1
    if repeats < 1:
        raise ValueError("Search requires a separate calibration seed")
    paths = {}
    feasible = []
    for (cost,), level in sorted(grouped(group, ("train_forward_gmacs",)).items()):
        for row in level:
            paths[row["budget"], row["factor"]] = cost
        if repeats * sum(paths.values()) + cost > limit:
            break
        feasible.extend(level)
    if not feasible:
        raise ValueError(f"No complete calibration and final fit within {limit} GMAC")
    return feasible


def charge_search(group, held):
    paths = grouped([r for r in group if r["seed"] != held["seed"]], ("seed", "budget", "factor"))
    last = [max(path, key=lambda r: int(r["epochs"])) for path in paths.values()]
    macs = sum(r["train_forward_gmacs"] for r in last)
    seconds = sum(float(r["train_seconds"]) for r in last)
    return {
        "calibration_gmacs": macs,
        "calibration_seconds": seconds,
        "total_forward_gmacs": macs + held["train_forward_gmacs"],
        "total_train_seconds": seconds + float(held["train_seconds"]),
    }


def choose_settings(rows, max_gmacs=None, *, total_gmacs=None):
    """For each held-out seed choose a size, data volume and duration using other seeds' validation trajectories."""
    selections = []
    if max_gmacs is not None and total_gmacs is not None:
        raise ValueError("Specify one budget definition at a time")
    for (k, model), group in grouped(rows, ("k", "model")).items():
        if total_gmacs is not None:
            group = search_grid(group, total_gmacs)
        if max_gmacs is not None:
            group = [r for r in group if float(r["train_forward_gmacs"]) <= max_gmacs]
            if not group:
                raise ValueError(f"No configuration for {model} within {max_gmacs} GMAC")
        choices = grouped(group, ("budget", "factor", "epochs"))
        for seed in sorted({int(row["seed"]) for row in group}):
            candidates = []
            for records in choices.values():
                others = [r for r in records if int(r["seed"]) != seed]
                (held,) = [r for r in records if int(r["seed"]) == seed]
                val = np.mean([float(r["val_rollout_rmse"]) for r in others])
                seconds = np.mean([float(r["train_seconds"]) for r in others])
                candidates.append((val, seconds, held))
            val, seconds, held = min(candidates, key=lambda x: x[:2])
            selections.append(
                {
                    "k": k,
                    "model": model,
                    "seed": seed,
                    "selection_val_rmse": val,
                    "selection_seconds": seconds,
                    "candidates": len(candidates),
                    **(charge_search(group, held) if total_gmacs is not None else {}),
                    **{
                        name: held[name]
                        for name in (
                            "budget",
                            "factor",
                            "epochs",
                            "train_seconds",
                            "train_forward_gmacs",
                            "single_ms",
                            *SCORES,
                        )
                    },
                }
            )
    return selections


def selected_summary(selections):
    groups = grouped(selections, ("k", "model"))
    extra = SEARCH_COSTS if "total_forward_gmacs" in selections[0] else ()
    result = summarize(
        selections,
        ("k", "model"),
        ("train_seconds", "train_forward_gmacs", "single_ms", *SCORES, *extra),
    )
    for row in result:
        records = groups[row["k"], row["model"]]
        (row["candidates"],) = {int(r["candidates"]) for r in records}
        row["large_picks"] = (
            sum(r["budget"] == BUDGETS[1] for r in records) if row["model"] != "linear" else None
        )
        row["extra_data_picks"] = sum(r["factor"] == 8 for r in records)
        row["median_epochs"] = np.median([int(r["epochs"]) for r in records])
    return result


def add_costs(rows, profile_rows):
    measured = {(r["size"], r["model"], int(r["batch"])): r for r in profile_rows}
    for row in rows:
        size = f"p{row['budget']}" if int(row["budget"]) else "width64"
        prediction = measured[size, row["model"], 1]
        update = measured[size, row["model"], BATCH_SIZE]
        assert int(prediction["parameters"]) == int(row["parameters"])
        row["single_ms"] = prediction["p50_ms"]
        row["update_peak_mib"] = update["peak_mib"]
        row["train_forward_gmacs"] = (
            int(row["updates"]) * BATCH_SIZE * int(update["projection_macs"]) / 1e9
        )


def scaling(profile_rows):
    data = []
    for k, seed, factor, budget in product(STRENGTHS, SCALE_SEEDS, (1, 8), BUDGETS):
        data.extend(scale_case(ROOT / "scaling", k, seed, budget, factor))
    summary = summarize(
        data,
        (
            "k",
            "model",
            "budget",
            "parameters",
            "hidden",
            "factor",
            "train_count",
            "epochs",
            "updates",
            "selection_rounds",
        ),
        ("train_seconds", "best_epoch", "val_loss", "val_rollout_rmse", *SCORES),
    )
    assert all(r["runs"] == len(SCALE_SEEDS) for r in summary)
    add_costs(data, profile_rows)
    add_costs(summary, profile_rows)
    for group in grouped(summary, ("k",)).values():
        for cost in ("train_seconds_mean", "single_ms", "train_forward_gmacs"):
            flags = pareto_front(group, cost, "rollout_rmse_mean")
            for row, flag in zip(group, flags, strict=True):
                row[cost + "_frontier"] = flag
    save("scaling_seeds.csv", data)
    save("scaling.csv", summary)
    save("scaling_effects.csv", scaling_effects(data))
    selections = choose_settings(data)
    save("selected_seeds.csv", selections)
    save("selected.csv", selected_summary(selections))
    capped, capped_seeds = [], []
    for limit in GMAC_LIMITS:
        selections = choose_settings(data, max_gmacs=limit)
        capped_seeds.extend({"limit_gmacs": limit, **r} for r in selections)
        capped.extend({"limit_gmacs": limit, **r} for r in selected_summary(selections))
    save("capped_seeds.csv", capped_seeds)
    save("capped.csv", capped)
    search, costs = [], []
    for limit in SEARCH_LIMITS:
        choices = choose_settings(data, total_gmacs=limit)
        assert all(r["total_forward_gmacs"] <= limit for r in choices)
        costs.extend({"limit_total_gmacs": limit, **r} for r in choices)
        search.extend({"limit_total_gmacs": limit, **r} for r in selected_summary(choices))
    save("search_seeds.csv", costs)
    save("search.csv", search)
    time_choices, attempts = replay(data, BUDGETS[1])
    save("time_selected.csv", time_choices)
    save("time_attempts.csv", attempts)
    return summary


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    profile_rows = profiles()
    timed(profile_rows)
    replication()
    scaling(profile_rows)


if __name__ == "__main__":
    main()
