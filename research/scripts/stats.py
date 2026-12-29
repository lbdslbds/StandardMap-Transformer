"""Reductions shared by the offline research reports. Sampling units are whole seeds."""

from itertools import combinations

import numpy as np

from .records import grouped


def summarize(rows, keys, metrics):
    """Seed means and population deviations for user-selected metrics."""
    records = []
    for group, values in grouped(rows, keys).items():
        row = dict(zip(keys, group, strict=True))
        row["runs"] = len(values)
        if "seed" in values[0] and len({v["seed"] for v in values}) != len(values):
            raise ValueError(f"Repeated seed in {group}")
        for metric in metrics:
            column = np.asarray([float(v[metric]) for v in values])
            if not np.isfinite(column).all():
                raise ValueError(f"Non-finite {metric} in {group}")
            row[metric + "_mean"] = float(column.mean())
            # Center before reduction so a constant cost has exactly zero spread,
            # even if the floating-point sum divided by n differs by one ulp.
            row[metric + "_std"] = float((column - column[0]).std())
        records.append(row)
    return records


def ranks(values):
    """One-based midranks over the final axis, accounting for ties."""
    x = np.asarray(values)
    a, b = x[..., :, None], x[..., None, :]
    return 0.5 + (a > b).sum(-1) + 0.5 * (a == b).sum(-1)


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    a -= a.mean(-1, keepdims=True)
    b -= b.mean(-1, keepdims=True)
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(denom == 0):
        raise ValueError("Undefined rank correlation for a constant ordering")
    return (a * b).sum(-1) / denom


def score_matrix(rows, names, metric):
    """Return seed × model scores in sorted seed order."""
    keys = {(int(r["seed"]), r["model"]): float(r[metric]) for r in rows}
    seeds = sorted({int(r["seed"]) for r in rows})
    if len(keys) != len(rows):
        raise ValueError("Duplicate model/seed pairs")
    matrix = np.array([[keys[s, name] for name in names] for s in seeds])
    return seeds, -matrix if metric == "valid_steps" else matrix


def transfer(source, target, repeats=4000, seed=19):
    """Compare mean ranks across source K with ranks on an independently fitted target.

    Source is [K, seed, model], target is [seed, model]. Resample complete paired
    seeds within source and independently resample target seeds.
    """
    if source.ndim != 3 or target.ndim != 2 or source.shape[-1] != target.shape[-1]:
        raise ValueError("Incompatible source and target matrices")
    source_rank = ranks(source.mean(1)).mean(0)
    target_rank = ranks(target.mean(0))
    rng = np.random.default_rng(seed)
    draws_a = rng.integers(source.shape[1], size=(repeats, source.shape[1]))
    draws_b = rng.integers(len(target), size=(repeats, len(target)))
    boot_a = ranks(source[:, draws_a].mean(2)).mean(0)
    boot_b = ranks(target[draws_b].mean(1))
    distribution = spearman(boot_a, boot_b)
    low, high = np.quantile(distribution, [0.025, 0.975])
    without = []
    for index in range(target.shape[-1]):
        a = np.delete(source, index, axis=-1)
        b = np.delete(target, index, axis=-1)
        without.append(float(spearman(ranks(a.mean(1)).mean(0), b.mean(0))))
    result = {
        "spearman": float(spearman(source_rank, target_rank)),
        "seed_bootstrap_low": low,
        "seed_bootstrap_high": high,
        "leave_one_model_out_min": min(without),
        "leave_one_model_out_max": max(without),
    }
    return result, source_rank, target_rank


def paired_effect(values, seed=123, repeats=4000):
    """Mean paired change, direction counts and a percentile interval across seeds."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    distribution = rng.choice(values, (repeats, len(values))).mean(-1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return {
        "runs": len(values),
        "delta": values.mean(),
        "negative": int((values < 0).sum()),
        "positive": int((values > 0).sum()),
        "ties": int((values == 0).sum()),
        "seed_bootstrap_low": low,
        "seed_bootstrap_high": high,
    }


def pareto_front(rows, cost, error):
    """Minimize both lookup fields and retain all ties on the frontier."""
    dominated = set()
    for i, j in combinations(range(len(rows)), 2):
        for a, b in ((i, j), (j, i)):
            x, y = rows[a], rows[b]
            if (
                x[cost] <= y[cost]
                and x[error] <= y[error]
                and (x[cost] < y[cost] or x[error] < y[error])
            ):
                dominated.add(b)
    return [i not in dominated for i in range(len(rows))]
