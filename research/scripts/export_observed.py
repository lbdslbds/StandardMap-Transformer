"""Audit the station trials and evaluate the previously frozen Standard Map rankings."""

import json
import math
from pathlib import Path

import numpy as np

from .export_compute_transfer import audit_attempts, comparisons, counts_and_scores, require
from .export_study import save
from .observed_data import STATIONS, fingerprints, load, standardized
from .observed_policy import NATIVE, evaluate, frozen, source_runs
from .replay_lstm import apply_replays
from .stats import summarize
from .transfer_protocol import METRICS


def native(scores, scale):
    return {
        "one_step_rmse_native": math.sqrt(float(scores["one_step_mse"])) * scale,
        "rollout_rmse_native": float(scores["rollout_rmse"]) * scale,
    }


def controls(task, scale):
    """Three independent low-cost controls using the same 8 observed values and no future input."""
    test = np.asarray(standardized(task)[2], dtype=np.float64)[:, :, 0]
    samples = np.lib.stride_tricks.sliding_window_view(test, 9, axis=1)
    rows = []
    for name, step in (
        ("train_mean", lambda x: np.zeros(x.shape[:-1])),
        ("persistence", lambda x: x[..., -1]),
        ("window_mean", lambda x: x.mean(-1)),
    ):
        error = step(samples[:, :, :-1]) - samples[:, :, -1]
        history = test[:, :8].copy()
        differences = []
        for i in range(50):
            predicted = step(history)
            differences.append(predicted - test[:, 8 + i])
            history = np.column_stack([history[:, 1:], predicted])
        diff = np.stack(differences, 1)
        scores = {
            "task": task,
            "model": name,
            "one_step_mse": np.square(error).mean(),
            "rollout_rmse": np.sqrt(np.square(diff).mean()),
            "valid_steps": np.cumprod(np.abs(diff) <= 0.3, axis=1).sum(1).mean(),
        }
        rows.append({**scores, **native(scores, scale)})
    return rows


def main():
    root = Path("results/observed")
    source = source_runs()
    plan = frozen(source)
    raw = audit_attempts(
        root,
        cases=STATIONS,
        extra={"station_files": fingerprints(), "station_shortlist": plan},
    )
    previous = json.loads(
        Path("results/compute-transfer/settings.json").read_text(encoding="utf-8")
    )
    current = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    for field in (
        "torch",
        "torch_disable_native_jit",
        "threads",
        "numpy",
        "python",
        "device_name",
        "device",
    ):
        require(previous[field] == current[field], field)
    audited = apply_replays(root, raw)
    scales = {task: load(task)[1]["train_std"] for task in STATIONS}
    for row in raw:
        row.update(
            native(row, scales[row["task"]]) if row["status"] == "ok" else dict.fromkeys(NATIVE, "")
        )
    shared, coverage, usable, stats = counts_and_scores(raw, extra_metrics=NATIVE)
    accepted, _, source_rows, _ = counts_and_scores(source)
    shared.update(accepted)
    relations, positions, test = comparisons([*source_rows, *usable], shared, target_tasks=STATIONS)
    choices = evaluate(plan, usable)
    decisions = summarize(
        choices, ("task", "policy", "sets", "training_cap_s"), (*METRICS, *NATIVE)
    )
    baseline = [r for task in STATIONS for r in controls(task, scales[task])]
    if audited:
        save("observed_lstm_replay.csv", audited)
    for suffix, rows in (
        ("_source", plan),
        ("_seeds", raw),
        ("_coverage", coverage),
        ("", stats),
        ("_controls", baseline),
        ("_correlations", relations),
        ("_ranks", positions),
        ("_test", test),
        ("_choices", choices),
        ("_policies", decisions),
    ):
        if rows:
            save(f"observed{suffix}.csv", rows)
    print(
        f"Audited {len(raw)} station checkpoints, {len(relations)} rank correlations, "
        f"{len(choices)} policy scores."
    )
    print(test[0])


if __name__ == "__main__":
    main()
