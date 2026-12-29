"""Independently check the published CSVs. Only the Python standard library is needed."""

import csv
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import correlation, fmean, median, pstdev

HERE = Path("docs/results")
METRICS = ("one_step_mse", "rollout_rmse", "valid_steps")


def require(condition, detail):
    if not condition:
        raise ValueError(f"Inconsistent published results: {detail}")


def read(name, count=None):
    with (HERE / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(rows and (count is None or len(rows) == count), (name, len(rows), count))
    for i, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), (name, i))
        require(not {"nan", "inf", "-inf"}.intersection(row.values()), (name, i))
    return rows


def groups(rows, *fields):
    indexed = defaultdict(list)
    for row in rows:
        indexed[tuple(row[f] for f in fields)].append(row)
    return indexed


def close(actual, expected, reason):
    require(
        math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-15),
        (reason, actual, expected),
    )


def verify_means(name, raw, *keys):
    """Recompute every mean and population deviation from the per-seed table."""
    indexed = groups(raw, *keys)
    for row in read(name, len(indexed)):
        identity = tuple(row[f] for f in keys)
        batch = indexed.pop(identity)
        require(len({r["seed"] for r in batch}) == len(batch) == int(row["runs"]), identity)
        for key in row:
            if key.endswith("_mean"):
                field = key.removesuffix("_mean")
                values = [float(r[field]) for r in batch]
                close(row[key], fmean(values), (name, identity, key))
                close(row[field + "_std"], pstdev(values), (name, identity, field))
    require(not indexed, name)


def verify_pairs(name, scores, keys, family_size, reference=None, published=None):
    """Recompute paired signs, exact tails and the full Holm family."""
    deltas = {}
    for identity, cases in groups(scores, *keys).items():
        by_model = {
            m: {r["seed"]: float(r["rollout_rmse"]) for r in rows}
            for (m,), rows in groups(cases, "model").items()
        }
        models = sorted(set(by_model) - {"persistence", "drift"})
        pairs = (
            [(m, reference) for m in by_model if m != reference]
            if reference
            else combinations(models, 2)
        )
        for left, right in pairs:
            a, b = by_model[left], by_model[right]
            require(a.keys() == b.keys(), (name, identity))
            if len(a) > 1:
                deltas[(*identity, left, right)] = [a[s] - b[s] for s in a]
    rows = read(name, len(deltas)) if published is None else published
    require(len(rows) == len(deltas), name)
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: float(r["p_sign"]))):
        key = tuple(row[f] for f in (*keys, "model", "reference"))
        values = deltas.pop(key)
        wins = sum(d < 0 for d in values)
        losses = sum(d > 0 for d in values)
        n = wins + losses
        require(
            (wins, losses, len(values) - n)
            == tuple(int(row[f]) for f in ("wins", "losses", "ties")),
            key,
        )
        close(row["rmse_delta"], fmean(values), key)
        tail = sum(math.comb(n, j) for j in range(min(wins, losses) + 1))
        probability = min(1.0, 2 * tail / 2**n)
        previous = max(previous, min(1.0, probability * (family_size - i)))
        close(row["p_sign"], probability, key)
        close(row["p_holm"], previous, key)
    require(not deltas, name)


def position(scores, m):
    below = sum(v < scores[m] for v in scores.values())
    ties = sum(v == scores[m] for v in scores.values())
    return below + (ties + 1) / 2


def transfer_rankings(models, source, measured, metric):
    sign = -1 if metric == "valid_steps" else 1

    def means(batch):
        return sign * fmean(float(row[metric]) for row in batch)

    conditions = [{m: means(source[k, m]) for m in models} for k in ("0.2", "1.5", "5.0")]
    observed = {m: means(measured[m,]) for m in models}
    a = {m: fmean(position(s, m) for s in conditions) for m in models}
    b = {m: position(observed, m) for m in models}
    rho = correlation(list(a.values()), list(b.values()), method="ranked")
    return a, b, rho


def verify_transfer(prefix, targets):
    """Reconstruct both ranks from raw seed means rather than trusting published ranks."""
    source = groups([r for r in read("seeds") if int(r["parameters"])], "k", "model")
    names = sorted({m for _, m in source})
    ranks = groups(read(prefix + "transfer_ranks", 90), "system", "metric")
    for r in read(prefix + "transfer", 9):
        key = system, metric = r["system"], r["metric"]
        values = ranks.pop(key)
        measured = groups(targets[system], "model")
        src, dst, rho = transfer_rankings(names, source, measured, metric)
        require(sorted(v["model"] for v in values) == names, key)
        for v in values:
            close(v["source_mean_rank"], src[v["model"]], key)
            close(v["target_rank"], dst[v["model"]], key)
        close(r["spearman"], rho, key)
        leave = [
            transfer_rankings([m for m in names if m != skip], source, measured, metric)[2]
            for skip in names
        ]
        close(r["leave_one_model_out_min"], min(leave), key)
        close(r["leave_one_model_out_max"], max(leave), key)
    require(not ranks, prefix)


def primary():
    samples = read("seeds", 432)
    verify_means("benchmark", samples, "k", "model")
    verify_pairs("paired", samples, ("k",), 33, reference="transformer")
    verify_pairs("pairwise", samples, ("k",), 135)
    auxiliary = groups(read("auxiliary_seeds", 534), "study")
    for study in ("observations", "matched", "controls", "reversal"):
        keys = ("model",) if study == "matched" else ("k", "observation", "model")
        verify_means(study, auxiliary[study,], *keys)
    verify_means("lorenz", read("lorenz_seeds", 120), "model")
    verify_transfer(
        "",
        {
            "harper": auxiliary["harper",],
            "cat": auxiliary["cat",],
            "lorenz63": read("lorenz_seeds"),
        },
    )
    print("Verified primary experiments, all paired comparisons and transfer correlations.")


def dynamics():
    scan = read("difficulty_seeds", 864)
    verify_means("difficulty", scan, "k", "model")
    shared = groups(read("seeds"), "k", "model", "seed")
    reused = 0
    for key, batch in groups(scan, "k", "model", "seed").items():
        if key in shared:
            for metric in METRICS:
                close(batch[0][metric], shared[key][0][metric], key)
            reused += 1
    require(reused == 216, "overlap of main and K scan")
    errors = read("long_error_seeds", 432 * 9)
    times = read("long_survival_seeds", 432 * 9 * 3)
    verify_means("long_errors", errors, "k", "model", "horizon")
    verify_means("long_survival", times, "k", "model", "horizon", "threshold")
    for key, rows in groups(times, "k", "model", "seed", "threshold").items():
        ordered = sorted(rows, key=lambda r: int(r["horizon"]))
        valid = [float(r["valid_steps"]) for r in ordered]
        survival = [float(r["valid_through_horizon"]) for r in ordered]
        require(len(ordered) == 9 and valid == sorted(valid), key)
        require(
            1 >= survival[0] and survival == sorted(survival, reverse=True) and survival[-1] >= 0,
            key,
        )
        for r in ordered:
            require(int(r["test_seed"]) == int(r["seed"]) + 10000, key)
            require(0 <= float(r["valid_steps"]) <= int(r["horizon"]), key)
    print("Verified K scan, common seeds and all long forecast averages.")


def forecast_costs():
    raw = read("rollout_cost_trials", 720)
    by_trial = groups(raw, "device", "trial", "position")
    require(
        len(by_trial) == 180 and all(len(v) == 4 for v in by_trial.values()), "forecast trial order"
    )
    runs = groups(raw, "size", "model", "batch", "horizon", "device")
    shape = {(r["size"], r["model"]): r for r in read("profiles") if r["batch"] == "1"}
    for row in read("rollout_cost", 240):
        key = tuple(row[k] for k in ("size", "model", "batch", "horizon", "device"))
        size, model, batch, horizon, device = key
        expected = shape[size, model]
        count, steps = int(batch), int(horizon)
        require(count in (1, 128) and steps in (50, 500) and device in ("xpu", "cpu"), key)
        cases = runs.pop(key)
        require(len(cases) == 3 and {r["trial"] for r in cases} == {"1", "2", "3"}, key)
        for r in cases:
            require(row["parameters"] == r["parameters"] == expected["parameters"], key)
            require(r["projection_macs"] == expected["projection_macs"], key)
            require(40000 + int(r["trial"]) == int(r["input_seed"]), key)
            if int(r["parameters"]):
                require(
                    int(r["weight_seed"]) == (100 if size == "width64" else 500) + int(r["trial"]),
                    key,
                )
            require(float(r["mean_ms"]) > 0 and float(r["p50_ms"]) > 0, key)
            close(r["paths_per_second"], count * 1000 / float(r["mean_ms"]), key)
        close(
            row["batch_forward_gmacs"], count * steps * int(expected["projection_macs"]) / 1e9, key
        )
        close(row["paths_per_second"], median(float(r["paths_per_second"]) for r in cases), key)
        medians = [float(r["p50_ms"]) for r in cases]
        for field, func in (("p50_ms", median), ("min_trial_ms", min), ("max_trial_ms", max)):
            close(row[field], func(medians), key)
        if device == "xpu":
            close(row["peak_mib"], max(float(r["peak_mib"]) for r in cases), key)
        else:
            require(row["peak_mib"] == "" and all(not r["peak_mib"] for r in cases), key)
    require(not runs, "missing forecast timings")
    print("Verified CPU and XPU timings for all 240 complete forecast configurations.")


def forecast_quality():
    keys = ("size", "model", "horizon")
    raw = read("rollout_quality_seeds", 180)
    times = groups([r for r in read("rollout_cost") if r["batch"] == "128"], *keys, "device")
    for key, rows in groups(raw, "size", "model", "trial").items():
        require({int(r["horizon"]) for r in rows} == {50, 500} and len(rows) == 2, key)
        first, last = sorted(rows, key=lambda r: int(r["horizon"]))
        close(first["first_step_gap"], last["first_step_gap"], key)
        for device in ("cpu", "xpu"):
            field = f"{device}_valid_steps"
            require(
                0 <= float(first[field]) <= 50 and float(first[field]) <= float(last[field]) <= 500,
                key,
            )
        for r in rows:
            t = int(r["trial"])
            weight = str((100 if r["size"] == "width64" else 500) + t)
            require(t in (1, 2, 3) and int(r["seed"]) == t + 40000, key)
            require(
                r["weight_seed"] == ("" if r["model"] in ("persistence", "drift") else weight), key
            )
            # RMS circular distance is a metric. Cross-device distance bounds the score change.
            require(
                abs(float(r["cpu_rmse"]) - float(r["xpu_rmse"]))
                <= float(r["between_devices"]) + 1e-12,
                key,
            )
            for f in (
                "cpu_rmse",
                "xpu_rmse",
                "first_step_gap",
                "between_devices",
                "cpu_batch_gap",
                "xpu_batch_gap",
                "single_between_devices",
            ):
                require(0 <= float(r[f]) <= math.pi, key)
    verify_means("rollout_quality", raw, *keys)
    summary = read("rollout_quality", 60)
    for key, batch in groups(summary, "size", "horizon").items():
        for r in batch:
            for device in ("cpu", "xpu"):
                (timer,) = times.pop((*(r[k] for k in keys), device))
                wall = f"{device}_ms"
                close(r[wall], timer["p50_ms"], key)
                for metric, sign in (("rmse", 1), ("valid_steps", -1)):
                    field = f"{device}_{metric}_mean"
                    cost, error = float(r[wall]), sign * float(r[field])
                    dominated = any(
                        float(t[wall]) <= cost
                        and sign * float(t[field]) <= error
                        and (float(t[wall]) < cost or sign * float(t[field]) < error)
                        for t in batch
                    )
                    require(r[f"{device}_{metric}_frontier"] == str(not dominated), key)
    require(not times, "unmatched sequence costs")
    print("Verified 60 matched CPU and XPU accuracy, latency and tracking comparisons.")


def structure():
    raw = read("structure_seeds", 720)
    verify_means("structure", raw, "k", "control", "horizon")
    for (k, seed), batch in groups(raw, "k", "seed").items():
        require(len(batch) == 8 and len({r["estimated_k"] for r in batch}) == 1, (k, seed))
        require(abs(float(batch[0]["estimated_k"]) - float(k)) < 1e-7, (k, seed))
        require(float(k) * float(batch[0]["max_sine_gap"]) < math.pi, (k, seed))
        for r in batch:
            require(int(r["test_seed"]) == int(seed) + 10000 and r["test_count"] == "256", r)
            require(int(r["horizon"]) in (50, 500), r)
            require(0 <= float(r["valid_through_horizon"]) <= 1, r)
            require(float(r["valid_steps"]) <= int(r["horizon"]), r)
    print("Verified the 12-K physics-informed control and fitted strengths.")


def hardware(prefix=""):
    fields = ("size", "model", "operation", "batch")
    trials = groups(read(prefix + "profile_trials", 348), *fields)
    costs = {}
    for row in read(prefix + "profiles", 116):
        key = tuple(row[f] for f in fields)
        runs = trials.pop(key)
        require(len(runs) == 3 and {r["trial"] for r in runs} == {"1", "2", "3"}, key)
        for sample in runs:
            for field in ("parameters", "hidden", "projection_macs"):
                require(sample[field] == row[field], (key, field))
            require(0 < float(sample["p50_ms"]) <= float(sample["p90_ms"]) < math.inf, sample)
            require(0 < float(sample["mean_ms"]) < math.inf, sample)
            throughput = 1000 * int(sample["batch"]) / float(sample["mean_ms"])
            close(sample["samples_per_second"], throughput, key)
        p50 = [float(r["p50_ms"]) for r in runs]
        close(row["min_trial_p50_ms"], min(p50), key)
        close(row["max_trial_p50_ms"], max(p50), key)
        for metric in ("p50_ms", "p90_ms", "mean_ms", "samples_per_second"):
            close(row[metric], median(float(r[metric]) for r in runs), key)
        require(all(bool(r["peak_mib"]) == bool(row["peak_mib"]) for r in runs), key)
        if row["peak_mib"]:
            require(all(0 <= float(r["peak_mib"]) < math.inf for r in runs), key)
            close(row["peak_mib"], max(float(r["peak_mib"]) for r in runs), key)
        if row["batch"] == "2244":
            costs[row["model"], row["parameters"]] = int(row["projection_macs"])
    require(not trials, "unmatched hardware trials")
    return costs


def timing(prefix=""):
    raw = read(prefix + "timed_seeds")
    matched = []
    coverage = groups(read(prefix + "timed_coverage", 120), "k", "budget")
    for key, records in groups(raw, "k", "budget").items():
        by_model = groups(records, "model")
        available = [{r["seed"] for r in batch} for batch in by_model.values()]
        common = set.intersection(*available) if len(available) == 10 else set()
        for row in coverage[key]:
            require(int(row["available"]) == len(by_model[row["model"],]), key)
            require(int(row["paired"]) == len(common), key)
        for row in records:
            if row["budget"] == "16ep":
                require(int(row["epochs"]) == 16, key)
            else:
                require(0 < float(row["elapsed"]) <= float(row["budget"][:-1]), key)
            require(int(row["updates"]) == 27 * int(row["epochs"]), key)
            if row["seed"] in common:
                matched.append(row)
    verify_means(prefix + "timed", matched, "k", "budget", "model")
    balanced = [
        row for batch in groups(raw, "k", "seed").values() if len(batch) == 40 for row in batch
    ]
    if balanced:
        verify_means(prefix + "timed_common", balanced, "k", "budget", "model")
    verify_pairs(prefix + "timed_pairwise", matched, ("k", "budget"), 540)
    print("Verified timing coverage, caps, seed means and Holm-adjusted comparisons.")


def repeated_measurements():
    observed = groups(read("timed_replication_models"), "k", "budget")
    raw = [
        groups(read(prefix + "timed_seeds"), "k", "budget", "seed") for prefix in ("", "repeat_")
    ]
    for r in read("timed_replication", len(observed)):
        key = (r["k"], r["budget"])
        common = {
            (*key, str(seed))
            for seed in range(601, 617)
            if all(len(t[(*key, str(seed))]) == 10 for t in raw)
        }
        require(len(common) == int(r["paired"]), key)
        first, second = [], []
        for row in observed[key]:
            for table, tag, out in zip(raw, ("first", "repeat"), (first, second), strict=True):
                vals = [
                    float(v["rollout_rmse"])
                    for c in common
                    for v in table[c]
                    if v["model"] == row["model"]
                ]
                require(len(vals) == len(common), key)
                close(row[tag + "_rollout_rmse"], fmean(vals), key)
                out.append(float(row[tag + "_rollout_rmse"]))
        close(r["spearman_rmse"], correlation(first, second, method="ranked"), key)
    print("Verified paired cross-session rankings.")


def preferences():
    calibrate = read("preference_calibration", 1080)
    tests = read("preference_test")
    require({int(r["seed"]) for r in calibrate} == set(range(901, 905)), "calibration seeds")
    require({int(r["seed"]) for r in tests} == set(range(911, 923)), "preference test seeds")
    keys = ("k", "model", "window", "lr")
    verify_means("preference_grid", calibrate, *keys)
    grid = groups(read("preference_grid", 270), "k", "model")
    held = groups(tests, *keys)
    used, results = set(), []
    for row in read("preference_plan", 120):
        key = row["k"], row["model"]
        choices = grid[key]
        fixed = [r for r in choices if int(r["window"]) == 8 and float(r["lr"]) == 0.002]
        require(len(fixed) == 1, key)
        limit = int(fixed[0]["projection_macs"])
        candidates = {
            "fixed": fixed,
            "rate": [r for r in choices if int(r["window"]) == 8],
            "mac_limited": [r for r in choices if int(r["projection_macs"]) <= limit],
            "joint": choices,
        }[row["policy"]]
        require(len(candidates) == int(row["candidates"]), key)
        best = min(
            candidates,
            key=lambda r: (
                float(r["rollout_rmse_mean"]),
                int(r["projection_macs"]),
                int(r["window"]),
                float(r["lr"]),
            ),
        )
        chosen = tuple(row[f] for f in keys)
        require(chosen == tuple(best[f] for f in keys), key)
        close(row["validation_rmse"], best["rollout_rmse_mean"], key)
        used.add(chosen)
        require(len(held[chosen]) == 12, chosen)
        for record in held[chosen]:
            require(record["phase"] == "test" and int(record["updates"]) == 432, chosen)
            results.append({**record, "policy": row["policy"]})
    require(used == set(held), "test only frozen choices")
    verify_means("preferences", results, "k", "model", "policy")

    def rename(rows):
        return [{**r, "architecture": r["model"], "model": r["policy"]} for r in rows]

    verify_pairs(
        "preference_paired",
        rename(results),
        ("k", "architecture"),
        90,
        reference="fixed",
        published=rename(read("preference_paired", 90)),
    )
    print("Verified independent calibration, frozen preferences and held-out comparisons.")


def timed_search():
    calibration = read("timed_search_calibration", 3240)
    tests = read("timed_search_test")
    keys = ("k", "model", "budget")
    setting = ("window", "lr")
    for trial, seeds in ((calibration, range(1301, 1305)), (tests, range(1311, 1327))):
        for job, rows in groups(trial, "k", "seed", "position").items():
            require(len({r["budget"] for r in rows}) == len(rows), job)
            require(len(groups(rows, "model", *setting, "job_seconds", "first_epoch_s")) == 1, job)
            previous = 0
            for r in sorted(rows, key=lambda row: float(row["budget"][:-1])):
                cap = float(r["budget"][:-1])
                n = int(r["epochs"])
                require(0 <= previous <= n and int(r["updates"]) == n * 27, job)
                previous = n
                require(0 < cap < float(r["next_epoch_s"]) <= float(r["job_seconds"]), job)
                close(r["train_forward_gmacs"], n * 153 * 88 * int(r["projection_macs"]) / 1e9, job)
                if n:
                    require(r["status"] == "ok" and 0 < int(r["best_epoch"]) <= n, job)
                    require(0 < float(r["first_epoch_s"]) <= float(r["elapsed"]) <= cap, job)
                else:
                    require(
                        r["status"] == "no_epoch" and r["first_epoch_s"] == r["next_epoch_s"], job
                    )
                    require(not any(r[f] for f in ("elapsed", "best_epoch", *METRICS)), job)
        for key, rows in groups(trial, *keys, *setting).items():
            require(sorted(int(r["seed"]) for r in rows) == list(seeds), key)
    grid, held = groups(calibration, *keys), groups(tests, *keys, *setting)
    used, results = set(), []
    for plan in read("timed_search_plan", 90):
        key = tuple(plan[f] for f in keys)
        entries = groups(grid.pop(key), *setting)
        require(
            set(entries)
            == {(w, lr) for w in ("1", "8", "32") for lr in ("0.0005", "0.002", "0.008")},
            key,
        )
        options = [
            (
                fmean(float(r["rollout_rmse"]) for r in rows),
                int(rows[0]["projection_macs"]),
                int(w),
                float(lr),
            )
            for (w, lr), rows in entries.items()
            if all(r["status"] == "ok" for r in rows)
        ]
        require(len(options) == int(plan["candidates"]), key)
        w, lr = 8, 0.002
        if options:
            error, _, w, lr = min(options)
            close(plan["validation_rmse"], error, key)
        else:
            require(not plan["validation_rmse"], key)
        require((w, lr) == (int(plan["window"]), float(plan["lr"])), key)
        for policy, history, rate in (("fixed", "8", "0.002"), ("tuned", str(w), str(lr))):
            identity = (*key, history, rate)
            require(len(held[identity]) == 16, identity)
            used.add(identity)
            results.extend({**r, "policy": policy} for r in held[identity])
    require(not grid and used == set(held), "timed search coverage")
    valid = [
        r
        for rows in groups(results, "k", "budget", "seed").values()
        if len(rows) == 20 and all(r["status"] == "ok" for r in rows)
        for r in rows
    ]
    all_rows, paired = groups(results, *keys, "policy"), groups(valid, *keys, "policy")
    for r in read("timed_search_coverage", 180):
        identity = tuple(r[f] for f in (*keys, "policy"))
        records = all_rows.pop(identity)
        require(len(records) == int(r["attempts"]) == 16, identity)
        require(sum(s["status"] == "ok" for s in records) == int(r["available"]), identity)
        require(len(paired[identity]) == int(r["paired"]), identity)
    require(not all_rows, "all timed policies")
    verify_means("timed_search", valid, *keys, "policy", *setting)
    recovery = [
        {**r, "phase": phase}
        for r in valid
        if int(r["seed"]) not in (1318, 1325)
        for phase in ("without_restarts", "earlier" if int(r["seed"]) < 1318 else "later")
    ]
    verify_means("timed_search_recovery", recovery, *keys, "policy", "phase")
    verify_pairs(
        "timed_search_pairwise", [r for r in valid if r["policy"] == "tuned"], ("k", "budget"), 405
    )
    verify_pairs(
        "timed_search_paired",
        [{**r, "architecture": r["model"], "model": r["policy"]} for r in valid],
        ("k", "budget", "architecture"),
        90,
        reference="fixed",
    )
    print("Verified timing-specific search, frozen plans, coverage and both comparison families.")


def check_shortlist():
    from .records import screening_targets

    main = [r for r in read("seeds") if 107 <= int(r["seed"]) <= 112 and int(r["parameters"])]
    names = sorted({r["model"] for r in main})
    require(len(main) == 180 and len(names) == 10, "training samples for shortlist")
    source = groups(main, "k", "model")

    def source_ranks(models):
        conditions = [
            {m: fmean(float(r["rollout_rmse"]) for r in source[k, m]) for m in models}
            for k in ("0.2", "1.5", "5.0")
        ]
        return {m: fmean(position(s, m) for s in conditions) for m in models}

    ranks = source_ranks(names)
    nonlinear = source_ranks([m for m in names if m != "linear"])
    candidates = sorted(names, key=ranks.get)[:3]
    require(set(candidates) == {"mlp", "ssm", "kan"}, candidates)

    def check(r, raw):
        by_model = {m: [x for x in raw if x["model"] == m] for m in names}
        common = set.intersection(*[{x["seed"] for x in batch} for batch in by_model.values()])
        require(common.isdisjoint({str(i) for i in range(107, 113)}), "reused source")
        require(len(common) == int(r["target_seeds"]) > 0, r)
        scores = {}
        for m, batch in by_model.items():
            items = [x for x in batch if x["seed"] in common]
            require(len(items) == len(common), (m, r))
            scores[m] = fmean(float(x["rollout_rmse"]) for x in items)
        leaders = sorted(names, key=scores.get)[:3]
        require(r["target_leaders"].split() == leaders, r)
        require(r["source_candidates"].split() == candidates, r)
        require(int(r["overlap"]) == len(set(candidates) & set(leaders)), r)
        best = min(scores.values())
        gap = min(scores[m] for m in candidates) - best
        require(int(r["covers_best"]) == int(gap == 0), r)
        close(r["target_best_rmse"], best, r)
        close(r["source_winner_target_rank"], position(scores, candidates[0]), r)
        close(r["source_winner_gap"], scores[candidates[0]] - best, r)
        close(r["shortlist_best_gap"], gap, r)
        random_gap = fmean(
            min(scores[m] for m in subset) - best for subset in combinations(names, 3)
        )
        close(r["random_shortlist_expected_gap"], random_gap, r)
        for field, order in (("spearman", ranks), ("rho_without_linear", nonlinear)):
            rho = correlation(list(order.values()), [scores[m] for m in order], method="ranked")
            close(r[field], rho, r)

    deadlines = {
        (r["k"], r["budget"], r["policy"])
        for r in read("timed_search_coverage", 180)
        if int(r["paired"]) > 0
    }
    observed = groups(read("screening", 105 + len(deadlines)), "study", "k", "budget")
    for study, k, limit, data in screening_targets(read):
        (r,) = observed.pop((study, k, limit))
        check(r, data)
    require(not observed, "all screening cases checked")
    prospective_samples = groups(read("prospective_seeds"), "system")
    for r in read("prospective_screening", 3):
        check(r, prospective_samples.pop((r["system"],)))
    require(not prospective_samples, "all prospective cases checked")
    print(
        f"Verified frozen rankings, exact random baselines and coverage on {108 + len(deadlines)} targets."
    )


def prospective():
    names = sorted({r["model"] for r in read("seeds") if int(r["parameters"])})
    require(len(names) == 10, names)
    systems = {"henon": (1001, 2), "rossler": (1101, 3), "mackey_glass": (1201, 1)}
    expected = {(s, str(seed)) for s, (a, _) in systems.items() for seed in range(a, a + 16)}
    source = ("kan", "mlp", "ssm")
    fast = ("kan", "linear", "mlp")
    raw = read("prospective_seeds", 480)
    all_plans = groups(read("prospective_plans", 48 * 121), "system", "seed")
    log = read("prospective_decisions", 48 * 5)
    decisions = groups(log, "system", "seed")
    samples = groups(raw, "system", "seed")
    require(set(samples) == set(all_plans) == set(decisions) == expected, "prospective seeds")
    for key, data in samples.items():
        observed = {x["model"]: x for x in data}
        require(len(data) == 10 and sorted(observed) == names, key)
        for x in data:
            require(int(x["features"]) == systems[key[0]][1] and x["updates"] == "432", key)
            close(x["train_forward_gmacs"], int(x["projection_macs"]) * 215424 / 1e9, key)
        macs = {m: int(x["projection_macs"]) for m, x in observed.items()}
        cap = sum(macs[m] for m in source)
        triples = list(combinations(names, 3))
        pools = {
            "standard_map": [source],
            "fast": [fast],
            "all": [tuple(names)],
            "random": triples,
            "random_capped": [p for p in triples if sum(macs[m] for m in p) <= cap],
        }
        winners = {}
        for row in all_plans[key]:
            members = tuple(row["candidates"].split())
            cost = sum(macs[m] for m in members)
            require(cost == int(row["projection_macs"]), key)
            require((cost <= cap) == bool(int(row["within_limit"])), key)
            winner = min(members, key=lambda m: (float(observed[m]["val_rollout_rmse"]), m))
            require(winner == row["chosen"], key)
            winners[members] = winner
        require(set(winners) == {*triples, tuple(names)}, key)
        anchor = float(observed[winners[source]]["rollout_rmse"])
        for decision in decisions[key]:
            cases = pools.pop(decision["model"])
            require(int(decision["combinations"]) == len(cases), key)
            require(decision["chosen"] == (winners[cases[0]] if len(cases) == 1 else ""), key)
            for f in ("rollout_rmse", "valid_steps"):
                close(decision[f], fmean(float(observed[winners[p]][f]) for p in cases), key)
            for f in ("train_seconds", "train_forward_gmacs", "validation_seconds"):
                costs = [sum(float(observed[m][f]) for m in p) for p in cases]
                close(decision[f], fmean(costs), key)
            values = [float(observed[winners[p]]["rollout_rmse"]) for p in cases]
            close(decision["source_wins_fraction"], fmean(anchor < x for x in values), key)
            close(decision["source_ties_fraction"], fmean(anchor == x for x in values), key)
        require(not pools, key)
    verify_means("prospective_models", raw, "system", "model")
    verify_transfer("prospective_", {s: [r for r in raw if r["system"] == s] for s in systems})
    verify_means("prospective_policies", log, "system", "model")
    verify_pairs("prospective_paired", log, ("system",), 12, reference="standard_map")
    print("Verified 480 held-out fits, 5,808 validation-only decisions and 12 comparisons.")


def verify_effects(raw):
    """Recalculate changes and their signs directly from each of the training seeds."""
    sampled = groups(raw, "k", "model", "seed", "budget", "factor", "epochs")
    identity = (
        "k",
        "model",
        "metric",
        "comparison",
        "budget",
        "factor",
        "epochs",
        "matched_updates",
    )
    effects = groups(read("scaling_effects", 3240), *identity)
    require(len(effects) == 3240, "repeated scaling contrasts")

    def contrast(row, seed):
        kind = row["comparison"]
        updates = int(row["matched_updates"] or 0)
        require(kind.endswith("_equal_updates") == bool(updates), row)

        def score(size, data, epoch=None):
            if epoch is None:
                epoch = updates // (6 * int(data)) if updates else int(row["epochs"])
            label = (row["k"], row["model"], str(seed), size, data, str(epoch))
            (sample,) = sampled[label]
            if updates:
                require(int(sample["updates"]) == updates, label)
            return float(sample[row["metric"]])

        def increase_size(data):
            return score("233782", data) - score("18698", data)

        if kind == "more_epochs":
            return score(row["budget"], row["factor"], 16) - score(row["budget"], row["factor"], 8)
        if kind in ("more_data", "more_data_equal_updates"):
            return score(row["budget"], "8") - score(row["budget"], "1")
        if kind in ("more_parameters", "more_parameters_equal_updates"):
            return increase_size(row["factor"])
        require(kind in ("data_parameter_interaction", "interaction_equal_updates"), kind)
        return increase_size("8") - increase_size("1")

    for key, (row,) in effects.items():
        changes = [contrast(row, seed) for seed in range(501, 507)]
        require(int(row["runs"]) == len(changes) and row["metric"] in METRICS, key)
        close(row["delta"], fmean(changes), key)
        require(int(row["negative"]) == sum(x < 0 for x in changes), key)
        require(int(row["positive"]) == sum(x > 0 for x in changes), key)
        require(int(row["ties"]) == changes.count(0), key)
        low, high = float(row["seed_bootstrap_low"]), float(row["seed_bootstrap_high"])
        require(min(changes) - 1e-12 <= low <= high <= max(changes) + 1e-12, key)
    print("Verified paired changes and interaction signs in all 3,240 scaling comparisons.")


def audit_search(pool, pick):
    """Rebuild the most expensive feasible prefix, counting each calibration path once."""
    limit = float(pick["limit_total_gmacs"])
    chosen = []
    for cutoff in sorted({float(r["train_forward_gmacs"]) for r in pool}, reverse=True):
        options = [r for r in pool if float(r["train_forward_gmacs"]) <= cutoff]
        others = [r for r in options if r["seed"] != pick["seed"]]
        paths = groups(others, "budget", "factor", "seed")
        final = [max(v, key=lambda s: float(s["train_seconds"])) for v in paths.values()]
        cost = sum(float(x["train_forward_gmacs"]) for x in final)
        if cost + cutoff <= limit:
            chosen = options
            break
    require(chosen, pick)
    elapsed = sum(float(r["train_seconds"]) for r in final)
    close(pick["calibration_gmacs"], cost, pick)
    close(pick["calibration_seconds"], elapsed, pick)
    close(pick["total_forward_gmacs"], cost + float(pick["train_forward_gmacs"]), pick)
    close(pick["total_train_seconds"], elapsed + float(pick["train_seconds"]), pick)
    require(float(pick["total_forward_gmacs"]) <= limit, pick)
    return chosen


def transfer_paths():
    scores = read("prospective_seeds", 480)
    paths = read("transfer_paths_seeds", 48 * 12 * 5)
    verify_means("transfer_paths", paths, "system", "model", "start", "horizon")
    base = groups(scores, "system", "seed", "model")
    measurements = groups(paths, "system", "seed", "model")
    expected = set(base) | {
        (s, seed, name) for s, seed, _ in base for name in ("train_mean", "persistence")
    }
    require(set(measurements) == expected, "held-out trajectory coverage")
    for key, runs in measurements.items():
        values = sorted(runs, key=lambda r: int(r["horizon"]))
        require([int(r["horizon"]) for r in values] == [1, 5, 10, 20, 50], key)
        start, total, valid = 0, 0.0, 0.0
        for record in values:
            end = int(record["horizon"])
            require(int(record["start"]) == start + 1, key)
            total += (end - start) * float(record["block_rmse"]) ** 2
            close(record["rollout_rmse"], math.sqrt(total / end), key)
            require(valid <= float(record["valid_steps"]) <= valid + end - start, key)
            valid = float(record["valid_steps"])
            for f in ("prediction", "target"):
                require(0 <= float(record[f + "_spread"]) <= float(record[f + "_rms"]) + 1e-12, key)
            if key[-1] == "train_mean":
                close(record["block_rmse"], record["target_rms"], key)
                close(record["prediction_rms"], 0, key)
            if key[-1] == "persistence":
                close(record["prediction_rms"], values[0]["prediction_rms"], key)
                close(record["prediction_spread"], values[0]["prediction_spread"], key)
            start = end
        if key in base:
            (source,) = base[key]
            for field in ("rollout_rmse", "valid_steps"):
                close(values[-1][field], source[field], key)
    for key, batch in groups(paths, "system", "seed", "horizon").items():
        for field in ("target_rms", "target_spread"):
            require(len({r[field] for r in batch}) == 1, key)
    print("Verified trajectory diagnostics against all 480 original 50-step test scores.")


def verify_lstm_replay(prefix, raw):
    """A historical XPU fix may change only single-channel LSTM rollout metrics."""
    require(all(r["rollout_source"] in ("direct", "replay") for r in raw), "rollout source")
    flagged = [r for r in raw if r["rollout_source"] == "replay"]
    if not flagged:
        return
    expected = [r for r in raw if r["model"] == "lstm" and r["features"] == "1"]
    require(flagged == expected and len(flagged) == (108 if prefix == "observed" else 36), prefix)
    fields = ("task", "seed", "model", "budget", "best_epoch")
    audit = groups(read(prefix + "_lstm_replay", len(flagged)), *fields)
    for batch in groups(flagged, "task", "seed").values():
        stop = max(int(s["epochs"]) for s in batch)
        for r in batch:
            key = tuple(r[f] for f in fields)
            (entry,) = audit.pop(key)
            require(int(entry["epochs_replayed"]) == stop, key)
            close(entry["recorded_val_loss"], r["val_loss"], key)
            require(
                math.isclose(
                    float(entry["cpu_val_loss"]), float(r["val_loss"]), rel_tol=2e-5, abs_tol=1e-9
                ),
                key,
            )
            require(0 <= float(entry["guarded_first_max_error"]) < 1e-4, key)
            for field in ("max_train_loss_delta", "max_val_loss_delta", "native_first_max_error"):
                require(0 <= float(entry[field]) < math.inf, key)
            for metric in METRICS:
                original = float(entry["recorded_" + metric])
                native = float(entry["native_" + metric])
                guarded = float(entry["guarded_" + metric])
                cpu = float(entry["cpu_" + metric])
                require(all(0 <= x < math.inf for x in (original, native, guarded, cpu)), key)
                require(math.isclose(native, original, rel_tol=1e-5, abs_tol=1e-9), key)
                if metric == "one_step_mse":
                    require(original == float(r[metric]) and guarded == native, key)
                else:
                    require(float(r[metric]) == guarded, key)
                if metric == "valid_steps":
                    require(abs(guarded - cpu) <= 1 / 128, key)
                else:
                    require(math.isclose(guarded, cpu, rel_tol=2e-4, abs_tol=1e-6), key)
    require(not audit, "unexpected LSTM corrections")
    print(f"Verified {len(flagged)} {prefix} LSTM checkpoint replays against CPU.")


def compute_transfer(*, observed=False):
    from .observed_data import STATIONS
    from .transfer_protocol import BUDGETS, CASES, REPEATS, SOURCES, TARGETS, schedule

    cases = STATIONS if observed else CASES
    targets = tuple(STATIONS) if observed else TARGETS
    prefix = "observed" if observed else "compute_transfer"
    fits = len(cases) * 120
    raw = read(prefix + "_seeds", fits * 3)
    verify_lstm_replay(prefix, raw)
    order = list(dict.fromkeys(r["model"] for r in read("seeds") if int(r["parameters"])))
    names = sorted(order)
    require(len(order) == 10, "ten trained models in the source experiment")
    records = groups(raw, "task", "budget", "model")
    tracked = groups(read(prefix + "_coverage", len(cases) * 30), "task", "budget", "model")
    require(len(records) == len(tracked) and set(records) == set(tracked), "coverage")
    fit = groups(raw, "task", "seed", "model")
    require(len(fit) == fits, "expected one fit per task, seed and architecture")
    for task, seed, position, jobs in schedule(cases, order, REPEATS):
        for i, name in enumerate(jobs, 1):
            key = task, str(seed), name
            require(key in fit, key)
            require(
                all(
                    (int(r["task_position"]), int(r["position"])) == (position, i) for r in fit[key]
                ),
                key,
            )
    for key, batch in fit.items():
        require({r["budget"] for r in batch} == set(BUDGETS) and len(batch) == 3, key)
        require(0 < float(batch[0]["path_peak_mib"]) < math.inf, key)
        require(0 < float(batch[0]["job_seconds"]) < math.inf, key)
        for f in (
            "parameters",
            "features",
            "projection_macs",
            "job_seconds",
            "first_epoch_s",
            "position",
            "hidden",
            "path_peak_mib",
        ):
            require(len({r[f] for r in batch}) == 1, key)
        timed = sorted((r for r in batch if r["budget"].endswith("s")), key=lambda r: r["budget"])
        require(int(timed[0]["epochs"]) <= int(timed[1]["epochs"]), key)
        completed = sorted(
            (r for r in batch if r["status"] == "ok"), key=lambda r: int(r["epochs"])
        )
        for earlier, later in zip(completed, completed[1:], strict=False):
            require(float(earlier["elapsed"]) <= float(later["elapsed"]), key)
            require(float(earlier["val_loss"]) >= float(later["val_loss"]), key)
            if earlier["epochs"] == later["epochs"]:
                require(earlier["elapsed"] == later["elapsed"], key)
            if earlier["best_epoch"] == later["best_epoch"]:
                require(all(earlier[f] == later[f] for f in ("val_loss", *METRICS)), key)
            else:
                require(int(later["best_epoch"]) > int(earlier["epochs"]), key)
                require(float(later["val_loss"]) < float(earlier["val_loss"]), key)
    ready = {}
    for task, (_, _, start, features) in cases.items():
        for cap in BUDGETS:
            expected = set(range(start, start + 12))
            complete = expected.copy()
            for m in names:
                key = task, cap, m
                trials = records[key]
                require(len(trials) == 12 and {int(r["seed"]) for r in trials} == expected, key)
                (summary,) = tracked[key]
                require(int(summary["attempts"]) == 12, key)
                ok = {int(r["seed"]) for r in trials if r["status"] == "ok"}
                require(len(ok) == int(summary["available"]), key)
                complete.intersection_update(ok)
                for r in trials:
                    n = int(r["epochs"])
                    require(int(r["features"]) == features and n >= 0, key)
                    require(int(r["updates"]) == n * 27, key)
                    close(
                        r["train_forward_gmacs"], int(r["projection_macs"]) * 13464 * n / 1e9, key
                    )
                    if m == "linear":
                        require(int(r["parameters"]) == (8 * features + 1) * features, key)
                    else:
                        require(abs(int(r["parameters"]) / 18698 - 1) < 0.1, key)
                    if cap == "16ep":
                        require(n == 16 and not r["next_epoch_s"], key)
                    else:
                        limit = float(cap[:-1])
                        require(limit < float(r["next_epoch_s"]) <= float(r["job_seconds"]), key)
                        require(float(r["elapsed"] or 0) <= limit, key)
                    if n:
                        require(r["status"] == "ok" and 1 <= int(r["best_epoch"]) <= n, key)
                        require(
                            0
                            < float(r["first_epoch_s"])
                            <= float(r["elapsed"])
                            <= float(r["job_seconds"]),
                            key,
                        )
                        require(
                            all(0 <= float(r[f]) < math.inf for f in ("val_loss", *METRICS)), key
                        )
                        require(0 <= float(r["valid_steps"]) <= 50, key)
                    else:
                        require(r["status"] == "no_epoch" and not r["elapsed"], key)
                        require(not any(r[f] for f in ("best_epoch", "val_loss", *METRICS)), key)
                        require(r["next_epoch_s"] == r["first_epoch_s"], key)
            ready[task, cap] = complete
    if observed:
        source = [r for r in read("compute_transfer_seeds", 3240) if r["task"] in SOURCES]
        records.update(groups(source, "task", "budget", "model"))
        for s in SOURCES:
            for b in BUDGETS:
                ready[s, b] = set.intersection(
                    *[
                        {int(r["seed"]) for r in records[s, b, m] if r["status"] == "ok"}
                        for m in names
                    ]
                )
    usable = []
    for cap in BUDGETS:
        paired = set.intersection(*(ready[s, cap] for s in SOURCES))
        for task in SOURCES:
            ready[task, cap] = paired
        for task in cases:
            ids = ready[task, cap]
            for m in names:
                key = task, cap, m
                require(int(tracked[key][0]["paired"]) == len(ids), key)
                usable.extend(r for r in records[key] if int(r["seed"]) in ids)
    verify_means(
        prefix,
        usable,
        "task",
        "budget",
        "model",
        "features",
        "hidden",
        "parameters",
        "projection_macs",
    )
    keys = ("task", "budget", "metric", "models")
    correlations = groups(read(prefix + "_correlations"), *keys)
    rankings = groups(read(prefix + "_ranks"), *keys)
    main = {}
    for cap in BUDGETS:
        shared = ready[SOURCES[0], cap]
        if len(shared) < 2:
            continue
        source = {
            (k, m): [r for r in records[s, cap, m] if int(r["seed"]) in shared]
            for s, k in zip(SOURCES, ("0.2", "1.5", "5.0"), strict=True)
            for m in names
        }
        speed = {
            (k, m): [r for r in records[s, "16ep", m] if int(r["seed"]) in shared]
            for s, k in zip(SOURCES, ("0.2", "1.5", "5.0"), strict=True)
            for m in names
        }
        for task in targets:
            ids = ready[task, cap]
            if len(ids) < 2:
                continue
            measured = {
                (m,): [r for r in records[task, cap, m] if int(r["seed"]) in ids] for m in names
            }
            for models in (names, [m for m in names if m != "linear"]):
                seconds, _, _ = transfer_rankings(models, speed, measured, "elapsed")
                for field in METRICS:
                    key = task, cap, field, str(len(models))
                    (r,) = correlations.pop(key)
                    require(
                        (int(r["source_seeds"]), int(r["target_seeds"])) == (len(shared), len(ids)),
                        key,
                    )
                    src, dst, rho = transfer_rankings(models, source, measured, field)
                    speed_rho = correlation(
                        list(seconds.values()), list(dst.values()), method="ranked"
                    )
                    close(r["spearman"], rho, key)
                    close(r["speed_spearman"], speed_rho, key)
                    leave = [
                        transfer_rankings(
                            [m for m in models if m != skip], source, measured, field
                        )[2]
                        for skip in models
                    ]
                    close(r["leave_one_model_out_min"], min(leave), key)
                    close(r["leave_one_model_out_max"], max(leave), key)
                    positions = rankings.pop(key)
                    require(sorted(v["model"] for v in positions) == models, key)
                    for row in positions:
                        m = row["model"]
                        close(row["source_mean_rank"], src[m], key)
                        close(row["source_speed_rank"], seconds[m], key)
                        close(row["target_rank"], dst[m], key)
                    if cap == "8s" and field == "one_step_mse" and len(models) == 9:
                        main[task] = src, dst, rho, speed_rho
    require(not correlations and not rankings, "unexpected matched transfer conditions")
    verify_primary_permutation(main, prefix, len(targets))
    if observed:
        verify_stations(raw, usable, main, len(ready[SOURCES[0], "8s"]))
    print(f"Verified {fits:,} {prefix} fits, paired seeds, ranks and the primary permutation test.")


def verify_primary_permutation(main, prefix, target_count):
    from itertools import permutations

    (test,) = read(prefix + "_test", 1)
    require((test["budget"], test["metric"], test["models"]) == ("8s", "one_step_mse", "9"), test)
    require(int(test["targets"]) == len(main), test)
    if len(main) < target_count:
        require(test["status"] == "incomplete", test)
        return
    require(test["status"] == "ok", test)
    mean = fmean(rho for _, _, rho, _ in main.values())
    close(test["mean_spearman"], mean, test)
    close(test["speed_mean_spearman"], fmean(speed for _, _, _, speed in main.values()), test)

    def normalized_ranks(values):
        centered = [position(values, m) - 5 for m in sorted(values)]
        norm = math.hypot(*centered)
        return [x / norm for x in centered]

    src = normalized_ranks(next(iter(main.values()))[0])
    targets = [normalized_ranks(dst) for _, dst, _, _ in main.values()]
    joint = [fmean(column) for column in zip(*targets, strict=True)]
    close(math.sumprod(src, joint), mean, test)
    extreme = sum(
        abs(math.sumprod(order, joint)) + 1e-12 >= abs(mean) for order in permutations(src)
    )
    require(
        int(test["permutations"]) == math.factorial(9) and int(test["extreme"]) == extreme, test
    )
    close(test["p_two_sided"], extreme / math.factorial(9), test)


def verify_stations(raw, usable, main, source_seeds):
    """Independently reproduce the simple forecasters, unit conversions and model decisions."""
    from .observed_data import STATIONS, load

    baseline = groups(read("observed_controls", 9), "task", "model")
    scales = {}
    for task in STATIONS:
        pieces, meta = load(task)
        train = [v for row in pieces["train"] for v in row]
        avg, scale = fmean(train), pstdev(train)
        require(len(train) == 14688 and len(pieces["test"]) == 128, task)
        close(avg, meta["train_mean"], task)
        close(scale, meta["train_std"], task)
        scales[task] = scale
        for name in ("train_mean", "persistence", "window_mean"):

            def step(history, kind=name):
                if kind == "train_mean":
                    return 0.0
                if kind == "persistence":
                    return history[-1]
                return fmean(history[-8:])

            one, roll, valid = [], [], []
            for values in pieces["test"]:
                seq = [(v - avg) / scale for v in values]
                one.extend((step(seq[i - 8 : i]) - seq[i]) ** 2 for i in range(8, 96))
                history = seq[:8]
                first = 50
                for j in range(50):
                    history.append(step(history))
                    error = history[-1] - seq[8 + j]
                    roll.append(error**2)
                    if abs(error) > 0.3:
                        first = min(first, j)
                valid.append(first)
            require(len(one) == 11264 and len(roll) == 6400, (task, name))
            (entry,) = baseline.pop((task, name))
            close(entry["one_step_mse"], fmean(one), entry)
            close(entry["rollout_rmse"], math.sqrt(fmean(roll)), entry)
            close(entry["valid_steps"], fmean(valid), entry)
    require(not baseline, "extra station baselines")
    native = ("one_step_rmse_native", "rollout_rmse_native")
    for row in raw + read("observed_controls"):
        std = scales[row["task"]]
        if row.get("status") == "no_epoch":
            require(not any(row[k] for k in native), row)
        else:
            close(row[native[0]], std * math.sqrt(float(row["one_step_mse"])), row)
            close(row[native[1]], std * float(row["rollout_rmse"]), row)
    plan = read("observed_source", 9)
    networks = sorted({r["model"] for r in raw} - {"linear"})
    require(sorted(r["model"] for r in plan) == networks and len(networks) == 9, "station models")
    checked = [
        r
        for r in read("compute_transfer_ranks")
        if r["budget"] == "8s" and r["models"] == "9" and r["metric"] == "one_step_mse"
    ]
    for row in plan:
        name = row["model"]
        require(int(row["source_seeds"]) == source_seeds, row)
        refs = [r for r in checked if r["model"] == name]
        require(bool(refs), name)
        for ref in refs:
            for field in ("source_mean_rank", "source_speed_rank"):
                close(row[field], ref[field], row)
        for src, _, _, _ in main.values():
            close(row["source_mean_rank"], src[name], name)
    pools = {}
    for key, metric in (("standard_map", "source_mean_rank"), ("fast", "source_speed_rank")):
        subset = sorted(plan, key=lambda r: (float(r[metric]), r["model"]))[:3]
        pools[key] = [tuple(r["model"] for r in subset)]
        for row in plan:
            require(int(row[key]) == int(row in subset), (key, row))
    pools["random"] = list(combinations(networks, 3))
    pools["all"] = [tuple(networks)]
    by_seed = groups(
        [r for r in usable if r["model"] in networks and r["budget"] == "8s"], "task", "seed"
    )
    choices = read("observed_choices", len(by_seed) * 4)
    indexed = groups(choices, "task", "seed", "policy")
    for key, rows in by_seed.items():
        by_model = {r["model"]: r for r in rows}
        for policy, sets in pools.items():
            (actual,) = indexed.pop((*key, policy))
            selected = [
                sorted(pool, key=lambda m: (float(by_model[m]["val_loss"]), m))[0] for pool in sets
            ]
            require(actual["chosen"] == (selected[0] if len(sets) == 1 else ""), actual)
            require(
                int(actual["training_cap_s"]) == 8 * len(sets[0])
                and int(actual["sets"]) == len(sets),
                actual,
            )
            for metric in (*METRICS, *native):
                close(actual[metric], fmean(float(by_model[m][metric]) for m in selected), actual)
    require(not indexed, "unexpected station choices")
    verify_means("observed_policies", choices, "task", "policy", "sets", "training_cap_s")
    print(f"Verified 9 station controls, 92,160 observations and {len(choices)} decisions.")


def calibration_stability():
    fixed = [{**r, "budget": "16ep"} for r in read("preference_calibration")]
    grids = groups(fixed + read("timed_search_calibration"), "k", "model", "budget")
    records = groups(read("preference_omissions", 480), "k", "model", "budget")
    for r in read("preference_stability", 120):
        key = r["k"], r["model"], r["budget"]
        grid = grids.pop(key)
        decisions = records.pop(key)
        require(
            len(decisions) == 4
            and {d["omitted_seed"] for d in decisions} == {g["seed"] for g in grid},
            key,
        )
        chosen = []
        for current in [r, *decisions]:
            costs = []
            for (w, lr), collection in groups(grid, "window", "lr").items():
                values = [g for g in collection if g["seed"] != current.get("omitted_seed")]
                if all(g["rollout_rmse"] for g in values):
                    costs.append(
                        (
                            fmean(float(g["rollout_rmse"]) for g in values),
                            int(values[0]["projection_macs"]),
                            int(w),
                            float(lr),
                        )
                    )
            costs.sort()
            require(int(current["candidates"]) == len(costs), key)
            expected = costs[0][2:] if costs else (8, 0.002)
            require(expected == (int(current["window"]), float(current["lr"])), key)
            if current is r:
                if len(costs) >= 2:
                    close(r["runner_up_gap"], costs[1][0] - costs[0][0], key)
                else:
                    require(not r["runner_up_gap"], key)
            else:
                require(int(current["matches"]) == int(chosen[0] == expected), key)
            chosen.append(expected)
        best, *others = chosen
        require(int(r["matches"]) == others.count(best), key)
        require(int(r["same_window"]) == sum(w == best[0] for w, _ in others), key)
        require(int(r["same_lr"]) == sum(lr == best[1] for _, lr in others), key)
    require(not grids and not records, "all choices accounted for")
    print("Verified all 480 calibration seed omissions and validation margins.")


def deployment():
    """Check the calibrated cost minima, the six hidden tests and the six-seed plans."""
    data = groups(read("scaling_seeds", 3420), "k", "model")
    rates = {
        (r["device"], r["batch"], r["size"], r["model"]): r
        for r in read("rollout_cost", 240)
        if r["horizon"] == "50"
    }
    fields = ("k", "max_rmse", "device", "batch", "paths", "rule")
    trials = read("deployment_seeds", 4320)
    plans = read("deployment_plans", 720)
    totals = read("deployment", 792)
    profiled = read("deployment_latency", 216)
    rates_by_trial = {
        (r["device"], r["batch"], r["size"], r["model"], r["trial"]): float(r["p50_ms"])
        for r in read("rollout_cost_trials", 720)
        if r["horizon"] == "50"
    }
    scenarios = groups(profiled, *fields, "trial")
    for r in trials + plans + totals + profiled:
        require(not (r["max_gmacs"] or r["max_update_mib"] or r["max_batch_ms"]), r["model"])
    results = groups(totals, *fields, "model")
    all_rows = groups(trials + plans, *fields, "seed")
    goals = {
        (k, limit, device, batch, paths, rule)
        for k, limits in (
            ("0.2", ("0.8", "0.5")),
            ("1.5", ("1.3", "1.2")),
            ("5.0", ("1.75", "1.71")),
        )
        for limit in limits
        for device, batch, paths in (
            ("cpu", "1", "1"),
            ("cpu", "1", "12800"),
            ("xpu", "1", "12800"),
            ("cpu", "128", "12800"),
            ("xpu", "128", "12800"),
            ("xpu", "128", "1280000"),
        )
        for rule in ("mean", "all")
    }
    seeds = {str(i) for i in range(501, 507)}
    models = {name for _, name in data}
    metrics = ("train_s", "inference_s", "total_s", "rollout_rmse", "valid_steps")
    plan_fields = (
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
    for goal in sorted(goals):
        k, target, device, batch, paths, rule = goal
        tested = defaultdict(list)
        alternative_costs = {trial: [] for trial in ("1", "2", "3")}
        for seed in sorted(seeds | {""}):
            identity = (*goal, seed)
            rows = all_rows.pop(identity)
            require(len(rows) == 10 and {r["model"] for r in rows} == models, identity)
            choices = {}
            for row in rows:
                model = row["model"]
                options = []
                for (budget, factor, epochs), runs in groups(
                    data[k, model], "budget", "factor", "epochs"
                ).items():
                    cal = [r for r in runs if r["seed"] != seed]
                    losses = [float(r["val_rollout_rmse"]) for r in cal]
                    if (max(losses) if rule == "all" else fmean(losses)) > float(target):
                        continue
                    sample = cal[0]
                    size = "width64" if model == "linear" else f"p{budget}"
                    price = rates[device, batch, size, model]
                    require(price["parameters"] == sample["parameters"], (identity, model))
                    elapsed = fmean(float(r["train_seconds"]) for r in cal)
                    inference = float(price["p50_ms"]) * (int(paths) // int(batch)) / 1000
                    key = (
                        elapsed + inference,
                        fmean(losses),
                        float(sample["train_forward_gmacs"]),
                        model,
                        int(budget),
                        int(factor),
                        int(epochs),
                    )
                    expected = (
                        budget,
                        factor,
                        epochs,
                        price["parameters"],
                        sample["train_forward_gmacs"],
                        sample["update_peak_mib"],
                        fmean(losses),
                        max(losses),
                        elapsed,
                        price["p50_ms"],
                        inference,
                        elapsed + inference,
                    )
                    options.append((key, expected, runs))
                    if not seed:
                        for trial, variations in alternative_costs.items():
                            ms = rates_by_trial[device, batch, size, model, trial]
                            cost = ms * (int(paths) // int(batch)) / 1000
                            variations.append(
                                (
                                    (elapsed + cost, *key[1:]),
                                    (*expected[:-3], ms, cost, elapsed + cost),
                                )
                            )
                require(int(row["eligible"]) == len(options), (identity, model))
                if not options:
                    require(
                        row["status"] == "no_candidate"
                        and all(not row.get(f) for f in (*plan_fields, *metrics, "hit")),
                        (identity, model),
                    )
                    continue
                key, expected, runs = min(options, key=lambda t: t[0])
                choices[model] = key
                require(row["status"] == "planned", identity)
                for name, value in zip(plan_fields, expected, strict=True):
                    close(row[name], value, (identity, model, name))
                if seed:
                    (held,) = [s for s in runs if s["seed"] == seed]
                    t = float(held["train_seconds"])
                    for name, value in (
                        ("train_s", t),
                        ("total_s", t + expected[-2]),
                        ("rollout_rmse", held["rollout_rmse"]),
                        ("valid_steps", held["valid_steps"]),
                        ("hit", int(float(held["rollout_rmse"]) <= float(target))),
                    ):
                        close(row[name], value, (identity, model, name))
                    tested[model].append(row)
            cheapest = min(choices, key=choices.get, default=None)
            for row in rows:
                require(int(row["chosen"]) == int(row["model"] == cheapest), identity)
                if seed and row["chosen"] == "1":
                    tested["choice"].append(row)
        for trial, variations in alternative_costs.items():
            (pick,) = scenarios.pop((*goal, trial))
            require(int(pick["eligible"]) == len(variations), (goal, trial))
            if not variations:
                require(not pick["model"] and all(not pick[f] for f in plan_fields), (goal, trial))
                continue
            minimum, expected = min(variations, key=lambda v: v[0])
            require(pick["model"] == minimum[3], (goal, trial))
            for name, value in zip(plan_fields, expected, strict=True):
                close(pick[name], value, (goal, trial, name))
        for name in models | {"choice"}:
            (total,) = results.pop((*goal, name))
            values = tested[name]
            require(int(total["folds"]) == 6 and int(total["runs"]) == len(values), (goal, name))
            close(total["selected"], sum(int(s["chosen"]) for s in values), (goal, name))
            close(total["hits"], sum(int(s["hit"]) for s in values), (goal, name))
            for field in metrics:
                if values:
                    close(
                        total[field + "_mean"], fmean(float(s[field]) for s in values), (goal, name)
                    )
                else:
                    require(not total[field + "_mean"], (goal, name))
    require(not (all_rows or results or scenarios), "unexpected deployment entries")
    print(
        f"Deployment: {len(goals)} scenarios, {len(trials)} fold checks and {len(plans)} full plans."
    )


def scaling():
    costs = hardware()
    raw = read("scaling_seeds", 3420)
    verify_effects(raw)
    settings = ("budget", "factor", "epochs")
    verify_means("scaling", raw, "k", "model", *settings)
    for r in raw:
        updates = int(r["epochs"]) * 6 * int(r["factor"])
        require(updates == int(r["updates"]), "scale updates")
        rounds = updates // 48 if updates >= 48 else int(r["epochs"])
        require(int(r["selection_rounds"]) == rounds, "weight selection opportunities")
        if updates >= 48:
            require(int(r["best_epoch"]) * int(r["factor"]) % 8 == 0, "selected off schedule")
        macs = costs[r["model"], r["parameters"]]
        close(r["train_forward_gmacs"], updates * 2244 * macs / 1e9, "scale GMAC")
    pool = groups(raw, "k", "model")
    for name, repeats in (("selected", 1), ("capped", 3), ("search", 3)):
        picks = read(name + "_seeds", 180 * repeats)
        keys = ("k", "model")
        if repeats > 1:
            keys += ("limit_total_gmacs" if name == "search" else "limit_gmacs",)
        verify_means(name, picks, *keys)
        for pick in picks:
            key = pick["k"], pick["model"]
            limit = float(pick.get("limit_gmacs", "inf"))
            candidates = [r for r in pool[key] if float(r["train_forward_gmacs"]) <= limit]
            if name == "search":
                candidates = audit_search(pool[key], pick)
            options = groups(candidates, *settings)
            require(len(options) == int(pick["candidates"]), key)
            scores = {}
            for config, rows in options.items():
                others = [r for r in rows if r["seed"] != pick["seed"]]
                require(len(others) == 5, key)
                scores[config] = (
                    fmean(float(r["val_rollout_rmse"]) for r in others),
                    fmean(float(r["train_seconds"]) for r in others),
                )
            best = min(scores, key=scores.get)
            require(best == tuple(pick[f] for f in settings), (name, key, pick["seed"]))
            close(pick["selection_val_rmse"], scores[best][0], key)
            (test,) = [r for r in options[best] if r["seed"] == pick["seed"]]
            for metric in (*METRICS, "train_forward_gmacs", "train_seconds", "single_ms"):
                close(pick[metric], test[metric], key)
    verify_time_selections(raw)
    print("Verified hardware profiles, update counts, GMACs and all held-out selections.")


def scale_long():
    raw = read("scale_long_seeds", 684 * 9)
    fields = ("k", "model", "budget", "factor")
    verify_means("scale_long", raw, *fields, "horizon")
    trained = {
        tuple(r[key] for key in (*fields, "seed")): r
        for r in read("scaling_seeds")
        if int(r["updates"]) == 768
    }
    replays = groups(raw, *fields, "seed")
    require(set(replays) == set(trained), "coverage of matched-update models")
    for key, batch in replays.items():
        require(len(batch) == 9, key)
        for r in batch:
            require(int(r["test_seed"]) == int(r["seed"]) + 30000, key)
            require(int(r["test_trajectories"]) == 128 and float(r["threshold"]) == 0.3, key)
            for f in ("best_epoch", "parameters", "train_count", "updates"):
                require(r[f] == trained[key][f], (key, f))
    print("Verified new initial conditions and 500-step replays of all 684 scaled models.")


def verify_time_selections(raw):
    source = groups(raw, "k", "model")
    attempts = read("time_attempts", 720)
    present = defaultdict(set)
    for r in attempts:
        key = r["k"], r["model"]
        seed, limit = r["seed"], float(r["limit_seconds"])
        choices = groups(source[key], "budget", "factor", "epochs")
        feasible = {}
        for config, samples in choices.items():
            others = [s for s in samples if s["seed"] != seed]
            if all(float(s["train_seconds"]) <= limit for s in others):
                feasible[config] = (
                    fmean(float(s["val_rollout_rmse"]) for s in others),
                    fmean(float(s["train_seconds"]) for s in others),
                )
        require(len(feasible) == int(r["candidates"]), key)
        if not feasible:
            require(r["status"] == "no_candidate" and not r["epochs"], key)
            continue
        budget, factor, epochs = min(feasible, key=feasible.get)
        require((budget, factor, epochs) == (r["budget"], r["factor"], r["planned_epochs"]), key)
        allowed = [
            s
            for s in source[key]
            if s["seed"] == seed
            and s["budget"] == budget
            and s["factor"] == factor
            and int(s["epochs"]) <= int(epochs)
            and float(s["train_seconds"]) <= limit
        ]
        if not allowed:
            require(r["status"] == "no_checkpoint" and not r["epochs"], key)
            continue
        actual = max(allowed, key=lambda s: int(s["epochs"]))
        require(r["status"] == ("as_planned" if actual["epochs"] == epochs else "earlier"), key)
        for field in ("epochs", "train_seconds", *METRICS):
            close(r[field], actual[field], key)
        present[r["k"], r["limit_seconds"], seed].add(r["model"])
    paired = groups(
        [r for r in attempts if len(present[r["k"], r["limit_seconds"], r["seed"]]) == 10],
        "k",
        "limit_seconds",
        "model",
    )
    for r in read("time_selected", 120):
        key = r["k"], r["limit_seconds"], r["model"]
        cases = paired[key]
        require(len(cases) == int(r["runs"]), key)
        if cases:
            for metric in (*METRICS, "train_seconds"):
                close(r[metric + "_mean"], fmean(float(s[metric]) for s in cases), key)


def runtime_stability():
    from .observed_data import STATIONS
    from .transfer_protocol import CASES, SOURCES, TARGETS

    times = groups(read("runtime_repeats", 24), "study", "repeat")
    outcomes = groups(
        read("runtime_correlations", 216),
        "target",
        "source_half",
        "target_half",
        "budget",
        "metric",
    )
    records, complete, assignment = {}, {}, {}
    names = sorted(
        {r["model"] for r in read("seeds") if int(r["parameters"]) and r["model"] != "linear"}
    )
    for study, cases, table in (
        ("simulated", CASES, "compute_transfer"),
        ("measured", STATIONS, "observed"),
    ):
        rows = read(table + "_seeds")
        for row in rows:
            row["rep"] = int(row["seed"]) % 100
        paired = groups(
            [r for r in rows if r["budget"] == "8s" and r["status"] == "ok"], "task", "rep"
        )
        for task in cases:
            complete[task] = {rep for rep in range(1, 13) if len(paired[task, rep]) == 10}
        records.update(groups(rows, "task", "budget", "model"))
        elapsed = {
            (task, model): median(float(r["elapsed"]) for r in batch)
            for (task, cap, model), batch in records.items()
            if cap == "16ep" and task in cases
        }
        relative = {}
        for (index,), batch in groups(rows, "rep").items():
            (actual,) = times.pop((study, str(index)))
            base = [r for r in batch if r["budget"] == "16ep"]
            eight = [r for r in batch if r["budget"] == "8s" and r["model"] in names]
            ratios = [float(r["elapsed"]) / elapsed[r["task"], r["model"]] for r in base]
            relative[index] = median(ratios)
            close(actual["relative_time"], relative[index], actual)
            close(actual["median_16ep_s"], median(float(r["elapsed"]) for r in base), actual)
            close(actual["mean_net_epochs_8s"], fmean(int(r["epochs"]) for r in eight), actual)
            close(actual["net_misses_8s"], sum(not int(r["epochs"]) for r in eight), actual)
            close(actual["fits"], len(base), actual)
            assignment[study, index] = actual["half"]
        for i, rep in enumerate(sorted(relative, key=lambda j: (relative[j], j))):
            require(assignment[study, rep] == ("faster" if i < 6 else "slower"), (study, rep))
    paired = set.intersection(*(complete[k] for k in SOURCES))
    for task in (*TARGETS, *STATIONS):
        target_study = "measured" if task in STATIONS else "simulated"
        for src in ("faster", "slower"):
            src_ids = {i for i in paired if assignment["simulated", i] == src}
            for dst in ("faster", "slower"):
                ids = {i for i in complete[task] if assignment[target_study, i] == dst}
                for cap in ("8s", "16ep"):
                    source = {
                        (str(CASES[s][1]), m): [
                            r for r in records[s, cap, m] if r["rep"] in src_ids
                        ]
                        for s in SOURCES
                        for m in names
                    }
                    target = {
                        (m,): [r for r in records[task, cap, m] if r["rep"] in ids] for m in names
                    }
                    for metric in METRICS:
                        key = task, src, dst, cap, metric
                        (result,) = outcomes.pop(key)
                        close(result["source_runs"], len(src_ids), key)
                        close(result["target_runs"], len(ids), key)
                        if min(len(src_ids), len(ids)) >= 2:
                            rho = transfer_rankings(names, source, target, metric)[2]
                            close(result["spearman"], rho, key)
                        else:
                            require(not result["spearman"], key)
    require(not times and not outcomes, "unexpected runtime comparison")
    print("Verified 24 timing groups and 216 rank correlations by runtime.")


def transfer_sensitivity():
    """Recompute full, interruption-excluded and leave-one-target-out summaries."""
    from .observed_data import STATIONS
    from .transfer_protocol import BUDGETS, CASES, SOURCES, TARGETS

    raw = read("compute_transfer_seeds", 3240) + read("observed_seeds", 1080)
    models = sorted({r["model"] for r in raw} - {"linear"})
    cases = CASES | STATIONS
    for row in raw:
        row["rep"] = int(row["seed"]) - cases[row["task"]][2] + 1
    data = groups(raw, "task", "budget", "model")
    incomplete = {(r["task"], r["budget"], r["rep"]) for r in raw if r["status"] != "ok"}
    results = groups(read("transfer_sensitivity", 18), "study", "budget", "metric")

    def shared(tasks, cap):
        return {i for i in range(1, 13) if all((t, cap, i) not in incomplete for t in tasks)}

    def correlations(targets, cap, metric, left, right):
        def source(budget):
            return {
                (str(CASES[s][1]), m): [r for r in data[s, budget, m] if r["rep"] in left]
                for s in SOURCES
                for m in models
            }

        scores, speed = source(cap), source("16ep")
        quality, runtime = [], []
        for t in targets:
            target = {(m,): [r for r in data[t, cap, m] if r["rep"] in right] for m in models}
            _, actual, rho = transfer_rankings(models, scores, target, metric)
            seconds, _, _ = transfer_rankings(models, speed, target, "elapsed")
            quality.append(rho)
            runtime.append(
                correlation(list(seconds.values()), list(actual.values()), method="ranked")
            )
        return quality, runtime

    for study, targets in (("simulated", TARGETS), ("measured", STATIONS)):
        for cap in BUDGETS:
            left = shared(CASES if study == "simulated" else SOURCES, cap)
            right = left if study == "simulated" else shared(STATIONS, cap)
            reduced = left - {9}
            kept = reduced if study == "simulated" else right
            for metric in METRICS:
                (row,) = results.pop((study, cap, metric))
                require(int(row["targets"]) == len(targets) and int(row["draws"]) == 4000, row)
                for prefix, src, dst in (("", left, right), ("without_9_", reduced, kept)):
                    require(int(row[prefix + "source_repeats"]) == len(src), row)
                    require(int(row[prefix + "target_repeats"]) == len(dst), row)
                a, b = correlations(targets, cap, metric, left, right)
                close(row["mean_spearman"], fmean(a), row)
                close(row["speed_mean_spearman"], fmean(b), row)
                close(row["difference"], fmean(a) - fmean(b), row)
                leave = [fmean(group) for group in combinations(a, len(targets) - 1)]
                close(row["leave_one_target_out_min"], min(leave), row)
                close(row["leave_one_target_out_max"], max(leave), row)
                for key, bound in (("mean", 1), ("difference", 2)):
                    low, high = float(row[key + "_low"]), float(row[key + "_high"])
                    require(-bound - 1e-12 <= low <= high <= bound + 1e-12, row)
                if len(reduced) >= 2:
                    a, b = correlations(targets, cap, metric, reduced, kept)
                    close(row["without_9_spearman"], fmean(a), row)
                    close(row["without_9_speed_spearman"], fmean(b), row)
                else:
                    require(
                        not row["without_9_spearman"] and not row["without_9_speed_spearman"], row
                    )
    require(not results, "extra transfer sensitivity conditions")
    print("Verified 18 paired speed comparisons and their interruption and target checks.")


def training_inventory():
    """Count a fitted model once per run, even when it contributes several time checkpoints."""
    from collections import Counter

    tracks = [
        ("seeds", 360, ("k",)),
        ("auxiliary_seeds", 462, ("study", "k", "observation")),
        ("lorenz_seeds", 120, ()),
        ("difficulty_seeds", 540, ("k",)),
        ("timed_seeds", 480, ("k",)),
        ("repeat_timed_seeds", 480, ("k",)),
        ("scaling_seeds", 684, ("k", "budget", "factor")),
        ("preference_calibration", 1080, ("k", "window", "lr")),
        ("preference_test", 852, ("k", "window", "lr")),
        ("prospective_seeds", 480, ("system",)),
        ("timed_search_calibration", 1080, ("k", "window", "lr")),
        ("timed_search_test", 1184, ("k", "window", "lr")),
        ("compute_transfer_seeds", 1080, ("task",)),
        ("observed_seeds", 360, ("task",)),
    ]
    by_model = Counter()
    for table, count, parts in tracks:
        jobs = {
            (r["model"], r["seed"], *(r[p] for p in parts))
            for r in read(table)
            if r["model"] not in ("persistence", "drift")
            and not (table == "difficulty_seeds" and float(r["k"]) in (0.2, 1.5, 5.0))
        }
        require(len(jobs) == count, (table, len(jobs), count))
        by_model.update(m for m, *_ in jobs)
    require(by_model.total() == 9242 and len(by_model) == 10, "training inventory")
    print(f"Verified {by_model.total():,} completed fits, excluding warmups and replays.")
    print("Fits by architecture:", ", ".join(f"{m} {n}" for m, n in sorted(by_model.items())))


def main():
    primary()
    dynamics()
    structure()
    forecast_costs()
    forecast_quality()
    timing()
    timing("repeat_")
    hardware("repeat_")
    repeated_measurements()
    scaling()
    deployment()
    scale_long()
    preferences()
    timed_search()
    calibration_stability()
    prospective()
    transfer_paths()
    compute_transfer()
    compute_transfer(observed=True)
    check_shortlist()
    training_inventory()
    runtime_stability()
    transfer_sensitivity()


if __name__ == "__main__":
    main()
