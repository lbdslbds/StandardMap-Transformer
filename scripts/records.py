"""Shared, standard-library-only joins for the compact research tables."""

from collections import defaultdict


def grouped(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def selected_records(tests, plan):
    """Expand shared evaluations by policy without counting duplicate fits as extra seeds."""
    index = grouped(tests, ("k", "model", "window", "lr"))
    rows = []
    for item in plan:
        key = tuple(item[name] for name in ("k", "model", "window", "lr"))
        batch = index[key]
        if not batch:
            raise ValueError(f"Missing test of frozen choice {key}")
        rows.extend(
            {**r, "policy": item["policy"], "candidates": item["candidates"]} for r in batch
        )
    return rows


def timed_policies(attempts, plan):
    """Retain both uses of a shared trial. Never drop a missing epoch silently."""
    by_job = grouped(attempts, ("k", "model", "budget", "window", "lr"))
    used = set()
    for choice in plan:
        key = choice["k"], choice["model"], choice["budget"]
        for policy, setting in (
            ("fixed", ("8", "0.002")),
            ("tuned", (choice["window"], choice["lr"])),
        ):
            job = (*key, *setting)
            if job not in by_job:
                raise ValueError(f"Missing deadline experiment {job}")
            used.add(job)
            for record in by_job[job]:
                yield {**record, "policy": policy}
    if used != set(by_job):
        raise ValueError("Unexpected test of a setting not in the frozen plan")


def screening_targets(read):
    """Use the same ten models and keep only the paired trials when scoring each target."""
    scan = read("difficulty_seeds")
    for (k,), group in grouped(scan, ("k",)).items():
        if float(k) not in (0.2, 1.5, 5.0):
            yield "new_k", k, "16ep", group
    for (name,), group in grouped(read("auxiliary_seeds"), ("study",)).items():
        if name in ("harper", "cat"):
            yield name, group[0]["k"], "16ep", group
    yield "lorenz63", "", "16ep", read("lorenz_seeds")
    for (k, cap), group in grouped(read("timed_seeds"), ("k", "budget")).items():
        yield "timed", k, cap, group
    for (k, cap), group in grouped(read("repeat_timed_seeds"), ("k", "budget")).items():
        yield "repeat_timed", k, cap, group
    for (k,), group in grouped(read("selected_seeds"), ("k",)).items():
        yield "tuned", k, "open", group
    for (k, cap), group in grouped(read("capped_seeds"), ("k", "limit_gmacs")).items():
        yield "tuned", k, f"{cap} GMAC", group
    for (k, cap), group in grouped(read("search_seeds"), ("k", "limit_total_gmacs")).items():
        yield "search", k, f"{cap} GMAC", group
    measured = [r for r in read("time_attempts") if r["epochs"]]
    for (k, cap), group in grouped(measured, ("k", "limit_seconds")).items():
        yield "time_tuned", k, f"{cap}s", group
    policies = selected_records(read("preference_test"), read("preference_plan"))
    for (k, rule), group in grouped(policies, ("k", "policy")).items():
        yield "preferences", k, rule, group
    # At each horizon re-use only the linear model with the same data volume.
    replay = [r for r in read("scale_long_seeds") if r["horizon"] in ("50", "500")]
    for (k, factor, horizon), group in grouped(replay, ("k", "factor", "horizon")).items():
        for budget in ("18698", "233782"):
            target = [r for r in group if r["budget"] == budget or r["model"] == "linear"]
            yield f"scale_{horizon}", k, f"p{budget} x{factor}", target
    timed = list(timed_policies(read("timed_search_test"), read("timed_search_plan")))
    paired = [
        r
        for rows in grouped(timed, ("k", "budget", "seed")).values()
        if len(rows) == 20 and all(r["status"] == "ok" for r in rows)
        for r in rows
    ]
    for (k, budget, policy), group in grouped(paired, ("k", "budget", "policy")).items():
        yield f"deadline_{policy}", k, budget, group
