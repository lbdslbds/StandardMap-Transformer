"""Physics-informed control for the 500-step forecast. Excluded from architecture rankings."""

import csv
from pathlib import Path

import numpy as np

from standard_map.data import make_splits, simulate

from .stats import summarize

STRENGTHS = (0, 0.2, 0.5, 0.9, 1.0, 1.1, 1.5, 2, 3, 4, 5, 7)
HORIZONS = (50, 500)
METRICS = ("rollout_rmse", "valid_steps", "valid_through_horizon")
WINDOW = 8
TAU = 2 * np.pi


def fit_k(train):
    """Fit only the kick strength using the same 88 training transitions as the networks.

    Sorting by sin(theta) makes the unknown phase increments a line modulo tau.
    If consecutive true increments differ by less than pi, unwrapping leaves one
    constant multiple of tau that cancels when centering the regression.
    """
    states = np.asarray(train, dtype=np.float64)
    if states.ndim != 3 or states.shape[-1] != 2 or states.shape[1] <= WINDOW:
        raise ValueError("Need full states and at least one target after the initial history")
    x = np.sin(states[:, WINDOW - 1 : -1, 1]).ravel()
    y = np.diff(states[:, WINDOW - 1 :, 0], axis=1).ravel()
    order = np.argsort(x)
    x = x[order]
    y = np.unwrap(y[order])
    centered = x - x.mean()
    variance = np.sum(centered**2)
    if not np.isfinite(variance) or variance <= 0 or np.ptp(x) == 0:
        raise ValueError("Kick strength is not identifiable on a constant input")
    slope = np.sum(centered * (y - y.mean())) / variance
    if not np.isfinite(slope):
        raise ValueError("Nonfinite estimate")
    return float(slope), float(np.diff(x).max())


def single_precision(initial, estimate, horizon):
    state = np.array(initial, dtype=np.float32)
    estimate = np.float32(estimate)
    period = np.float32(TAU)
    result = np.empty((len(state), horizon, 2), dtype=np.float32)
    for step in range(horizon):
        state[:, 0] = (state[:, 0] + estimate * np.sin(state[:, 1])) % period
        state[:, 1] = (state[:, 1] + state[:, 0]) % period
        result[:, step] = state
    return result


def score(pred, truth, threshold=0.3):
    error = (pred.astype(np.float64) - truth + np.pi) % TAU - np.pi
    mse = np.mean(error**2, axis=-1)
    if not np.isfinite(mse).all():
        raise FloatingPointError("Invalid structural forecast")
    valid = (mse <= threshold**2).cumprod(axis=1).sum(axis=1)
    for horizon in HORIZONS:
        yield {
            "horizon": horizon,
            "rollout_rmse": np.sqrt(mse[:, :horizon].mean()),
            "valid_steps": np.minimum(valid, horizon).mean(),
            "valid_through_horizon": (valid >= horizon).mean(),
        }


def run_case(k, seed):
    train = make_splits(k, 192, 1, 96, seed)[0]
    estimate, gap = fit_k(train.astype(np.float32))
    length = HORIZONS[-1]
    test = make_splits(k, 2, 256, WINDOW + length, seed + 10000)[2]
    truth = test[:, WINDOW:]
    initial = test[:, WINDOW - 1]
    rounded = initial.astype(np.float32).astype(np.float64)
    # Full precision and the true K just repeat the simulator. Check indexing, do not rank it.
    np.testing.assert_array_equal(simulate(initial, k, length)[:, 1:], truth)
    cases = {
        "fitted_fp32": single_precision(rounded, estimate, length),
        "fitted_fp64": simulate(rounded, estimate, length)[:, 1:],
        "known_rounded": simulate(rounded, k, length)[:, 1:],
        "fitted_precise_input": simulate(initial, estimate, length)[:, 1:],
    }
    for label, predictions in cases.items():
        for record in score(predictions, truth):
            yield {
                "k": k,
                "seed": seed,
                "test_seed": seed + 10000,
                "test_count": len(test),
                "estimated_k": estimate,
                "max_sine_gap": gap,
                "control": label,
                **record,
            }


def main():
    rows = [
        row
        for k in STRENGTHS
        for seed in range(101, 113 if k in (0.2, 1.5, 5.0) else 107)
        for row in run_case(float(k), seed)
    ]
    summary = summarize(rows, ("k", "control", "horizon"), METRICS)
    for name, items in (("structure_seeds", rows), ("structure", summary)):
        path = Path("docs/results") / f"{name}.csv"
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    print(
        f"Structural controls: {len(rows)} scores. Largest |fitted K - true K| = "
        f"{max(abs(r['estimated_k'] - r['k']) for r in rows):.3g}"
    )


if __name__ == "__main__":
    main()
