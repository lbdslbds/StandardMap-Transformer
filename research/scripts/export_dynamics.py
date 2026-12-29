"""Verify the K scan and long forecasts, then export paired plot-ready summaries."""

from itertools import product

import numpy as np

from standard_map.data import make_splits, simulate
from standard_map.models import MODEL_NAMES
from standard_map.report import read_rows, write_report

from .export_study import DEST, ROOT, STRENGTHS, audit, save
from .records import grouped
from .stats import spearman, summarize

SCAN = (0.0, 0.2, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0)
HORIZONS = (1, 5, 10, 25, 50, 100, 200, 400, 500)
THRESHOLDS = (0.1, 0.3, 0.5)


def long_study():
    errors = read_rows(ROOT / "long4" / "errors.csv")
    survival = read_rows(ROOT / "long4" / "survival.csv")
    keys = ("k", "seed", "model")
    groups = grouped(errors, keys)
    times = grouped(survival, keys)
    expected = set(product(map(str, STRENGTHS), map(str, range(101, 113)), MODEL_NAMES))
    assert set(groups) == set(times) == expected
    for row in errors + survival:
        assert int(row["seed"]) + 10000 == int(row["test_seed"])
        assert int(row["test_trajectories"]) == 256
    for key, rows in groups.items():
        assert tuple(int(r["horizon"]) for r in rows) == HORIZONS
        start, energy = 0, 0
        for row, end in zip(rows, HORIZONS, strict=True):
            assert int(row["block_start"]) == start + 1
            energy += (end - start) * float(row["block_rmse"]) ** 2
            np.testing.assert_allclose(np.sqrt(energy / end), float(row["rollout_rmse"]), atol=2e-6)
            assert abs(float(row["block_cosine"])) <= 1 and 0 <= float(row["block_moment_gap"]) <= 2
            start = end
        time_rows = times[key]
        assert [(int(r["horizon"]), float(r["threshold"])) for r in time_rows] == list(
            product(HORIZONS, THRESHOLDS)
        )
        for metric in ("valid_steps", "valid_through_horizon"):
            z = np.array([float(r[metric]) for r in time_rows]).reshape(len(HORIZONS), -1)
            assert (z >= 0).all() and (np.diff(z, axis=1) >= 0).all()
            if metric == "valid_steps":
                assert (np.diff(z, axis=0) >= 0).all() and (z <= np.array(HORIZONS)[:, None]).all()
            else:
                assert (np.diff(z, axis=0) <= 0).all() and (z <= 1).all()
    checks = []
    for k in STRENGTHS:
        fresh = read_rows(ROOT / "audit" / f"cpu-k{str(k).replace('.', '')}-fresh.csv")
        for row in fresh:
            key = str(k), row["seed"], row["model"]
            err = next(r for r in groups[key] if int(r["horizon"]) == 50)
            span = next(
                r for r in times[key] if int(r["horizon"]) == 50 and float(r["threshold"]) == 0.3
            )
            checks.append(
                {
                    "k": k,
                    "seed": row["seed"],
                    "model": row["model"],
                    "rmse_abs_delta": abs(float(err["rollout_rmse"]) - float(row["rollout_rmse"])),
                    "valid_abs_delta": abs(float(span["valid_steps"]) - float(row["valid_steps"])),
                }
            )
    print(
        "50-step replay differences",
        {key: max(r[key] for r in checks) for key in ("rmse_abs_delta", "valid_abs_delta")},
    )
    results = summarize(
        errors,
        ("k", "model", "horizon", "block_start"),
        ("rollout_rmse", "block_rmse", "block_cosine", "block_moment_gap"),
    )
    valid = summarize(
        survival, ("k", "model", "horizon", "threshold"), ("valid_steps", "valid_through_horizon")
    )
    save("long_error_seeds.csv", errors)
    save("long_survival_seeds.csv", survival)
    save("long_errors.csv", results)
    save("long_survival.csv", valid)
    save("long_replay.csv", checks)
    return results, valid


def perturbation_study():
    """Run the true equations with a known error only in the final observed state."""
    levels = np.array([0.0001, 0.001, 0.01])
    rows = []
    for k, seed in product(SCAN, range(101, 107)):
        test = make_splits(k, 2, 128, 96, seed)[2]
        initial = test[:, 7]
        directions = np.random.default_rng(20000 + seed).uniform(0, 2 * np.pi, len(initial))
        delta = np.stack([np.cos(directions), np.sin(directions)], axis=-1) * np.sqrt(2)
        shifted = (initial + levels[:, None, None] * delta) % (2 * np.pi)
        pred = simulate(shifted, k, 50)[:, :, 1:]
        truth = test[:, 8:58]
        error = (pred - truth + np.pi) % (2 * np.pi) - np.pi
        square = np.square(error).mean(-1)
        valid = (square <= 0.3**2).cumprod(-1).sum(-1)
        for i, level in enumerate(levels):
            rows.append(
                {
                    "k": k,
                    "seed": seed,
                    "initial_rms": level,
                    "valid_steps": valid[i].mean(),
                    "rollout_rmse": np.sqrt(square[i].mean()),
                }
            )
    results = summarize(rows, ("k", "initial_rms"), ("valid_steps", "rollout_rmse"))
    save("perturbation.csv", results)
    return results


def sensitivity_bins():
    """Use within-seed quantile groups to avoid putting different initial states in each model's bins."""
    rows = []
    for k in STRENGTHS:
        paths = read_rows(ROOT / "main" / f"k-{k}-full" / "trajectories.csv")
        for (seed, name), values in grouped(paths, ("seed", "model")).items():
            ordered = sorted(values, key=lambda r: float(r["ftle"]))
            assert len(ordered) == 128
            for i in range(8):
                batch = ordered[16 * i : 16 * (i + 1)]
                rows.append(
                    {
                        "k": k,
                        "model": name,
                        "seed": seed,
                        "octile": i + 1,
                        "valid_steps": np.mean([int(r["valid_steps"]) for r in batch]),
                        "ftle": np.mean([float(r["ftle"]) for r in batch]),
                    }
                )
    bins = summarize(rows, ("k", "model", "octile"), ("valid_steps", "ftle"))
    save("sensitivity_octiles.csv", bins)
    return bins


def scan_study():
    scores, rates = [], []
    for k in SCAN:
        folder = ROOT / ("main" if k in STRENGTHS else "k-sweep") / f"k-{k}-full"
        rows, _ = audit(folder)
        case = [row for row in rows if int(row["seed"]) <= 106]
        assert len(case) == 6 * len(MODEL_NAMES)
        for row in case:
            scores.append(
                {
                    "k": k,
                    **{
                        key: row[key]
                        for key in (
                            "seed",
                            "model",
                            "one_step_mse",
                            "rollout_rmse",
                            "valid_steps",
                            "valid_through_horizon",
                        )
                    },
                }
            )
        # Count each FTLE once, not once per predicted trajectory and architecture.
        paths = read_rows(folder / "trajectories.csv")
        for seed in range(101, 107):
            rates_k = np.array(
                [
                    float(r["ftle"])
                    for r in paths
                    if r["model"] == "drift" and int(r["seed"]) == seed
                ]
            )
            assert len(rates_k) == 128
            rates.append(
                {
                    "k": k,
                    "seed": seed,
                    "mean_ftle": rates_k.mean(),
                    "median_ftle": np.median(rates_k),
                }
            )
    table = summarize(
        scores,
        ("k", "model"),
        ("one_step_mse", "rollout_rmse", "valid_steps", "valid_through_horizon"),
    )
    ftle = summarize(rates, ("k",), ("mean_ftle", "median_ftle"))
    by_k = np.array([r["mean_ftle_mean"] for r in ftle])
    reference = [r["valid_steps_mean"] for r in perturbation_study() if r["initial_rms"] == 0.001]
    association = []
    for name in MODEL_NAMES:
        subset = [row for row in table if row["model"] == name]
        assert tuple(r["k"] for r in subset) == SCAN
        for metric in ("one_step_mse", "rollout_rmse", "valid_steps"):
            values = [row[metric + "_mean"] for row in subset]
            association.append(
                {
                    "model": name,
                    "metric": metric,
                    "rho_vs_k": spearman(values, SCAN),
                    "rho_vs_mean_ftle": spearman(values, by_k),
                    "rho_vs_perturbed_valid_steps": spearman(values, reference),
                }
            )
    save("difficulty.csv", table)
    save("difficulty_seeds.csv", scores)
    save("difficulty_ftle.csv", ftle)
    save("difficulty_correlation.csv", association)
    return table, ftle


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    long_study()
    sensitivity_bins()
    scan_study()
    reports = [
        ROOT / name
        for name in ("main", "k-sweep", "observations", "matched", "reversal", "harper", "cat")
    ]
    write_report(reports, DEST / "report.html", link_to_study=True)


if __name__ == "__main__":
    main()
