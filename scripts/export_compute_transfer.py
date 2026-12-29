"""Audit the time and capacity matched transfer study, including its primary label test."""

import json
import math
from itertools import batched, permutations
from pathlib import Path

import numpy as np

from standard_map.report import read_rows

from .export_study import save
from .records import grouped
from .replay_lstm import apply_replays
from .run_compute_transfer import MODEL, SIZES, STEPS, TRAIN, model_specs
from .run_scaling import LEARNED
from .stats import ranks, score_matrix, spearman, summarize, transfer
from .transfer_protocol import (
    BUDGETS,
    CASES,
    EPOCHS,
    LIMITS,
    METRICS,
    PARAMETERS,
    REPEATS,
    SOURCES,
    TARGETS,
    common_seeds,
    schedule,
)


def require(check, key):
    if not check:
        raise ValueError(f"Inconsistent compute-transfer experiment at {key}")


def audit_history(trace, key):
    """Reconstruct checkpoint eligibility from every epoch, including the first overrun."""
    elapsed, best_loss, best_epoch = 0.0, math.inf, 0
    times = []
    for epoch, row in enumerate(trace, 1):
        duration = float(row["elapsed"])
        loss = float(row["val_loss"])
        training = float(row["train_loss"])
        where = (key, epoch)
        require(int(row["epochs"]) == epoch and elapsed < duration < math.inf, where)
        require(0 <= loss < math.inf and 0 <= training < math.inf, where)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
        require(int(row["best_epoch"]) == best_epoch, where)
        elapsed = duration
        times.append(duration)
    require(len(times) >= EPOCHS and elapsed > max(LIMITS), key)
    require(len(times) == EPOCHS or times[-2] <= max(LIMITS), key)
    return times


def audit_attempts(root, *, cases=CASES, extra=None):
    config = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    expected = {
        **TRAIN,
        "models": list(LEARNED),
        "tasks": list(cases),
        "cases": {task: list(spec) for task, spec in cases.items()},
        "splits": list(SIZES),
        "steps": STEPS,
        "model": MODEL,
        "limits": list(LIMITS),
        "budgets": list(BUDGETS),
        "epochs": EPOCHS,
        "parameter_budget": PARAMETERS,
        "repeats": REPEATS,
        "device": "xpu",
        "torch_disable_native_jit": "1",
        "threads": 4,
        **(extra or {}),
    }
    for field, value in expected.items():
        require(config[field] == value, field)
    specs = {
        (m, f): model_specs(m, f, PARAMETERS)[1]
        for m in LEARNED
        for f in {value[3] for value in cases.values()}
    }
    raw = []
    for task, seed, position, jobs in schedule(cases, LEARNED, REPEATS):
        block = f"{task}-{seed}"
        table = read_rows(root / f"{block}.csv")
        require(len(table) == len(jobs) * len(BUDGETS), block)
        by_model = grouped(table, ("model",))
        for i, name in enumerate(jobs, 1):
            key = f"{block}-{name}"
            entries = by_model[name,]
            require([r["budget"] for r in entries] == list(BUDGETS), key)
            trace = read_rows(root / "history" / f"{key}.csv")
            durations = audit_history(trace, key)
            for field in ("path_peak_mib", "job_seconds"):
                require(len({r[field] for r in entries}) == 1, (key, field))
            selected_scores = {}
            fields = {
                "task": task,
                "seed": seed,
                "task_position": position,
                "position": i,
                **specs[name, cases[task][3]],
            }
            for entry in entries:
                require(all(entry[f] == str(value) for f, value in fields.items()), key)
                cap = entry["budget"]
                n = EPOCHS if cap.endswith("ep") else sum(t <= float(cap[:-1]) for t in durations)
                require(int(entry["epochs"]) == n and int(entry["updates"]) == n * 27, key)
                require(float(entry["first_epoch_s"]) == durations[0], key)
                require(durations[-1] <= float(entry["job_seconds"]) < math.inf, key)
                require(0 < float(entry["path_peak_mib"]) < math.inf, key)
                work = int(entry["projection_macs"]) * SIZES[0] * (STEPS - TRAIN["window"]) * n
                require(math.isclose(float(entry["train_forward_gmacs"]), work / 1e9), key)
                if cap.endswith("s"):
                    require(float(entry["next_epoch_s"]) == durations[n], key)
                else:
                    require(not entry["next_epoch_s"], key)
                require(entry["status"] == ("ok" if n else "no_epoch"), key)
                if n:
                    best = min(trace[:n], key=lambda r: float(r["val_loss"]))
                    require(entry["best_epoch"] == best["epochs"], key)
                    require(entry["val_loss"] == best["val_loss"], key)
                    require(float(entry["elapsed"]) == durations[n - 1], key)
                    scores = tuple(float(entry[f]) for f in METRICS)
                    require(all(0 <= value < math.inf for value in scores), key)
                    require(float(entry["valid_steps"]) <= TRAIN["horizon"], key)
                    require(selected_scores.setdefault(best["epochs"], scores) == scores, key)
                else:
                    require(
                        not any(entry[f] for f in ("elapsed", "best_epoch", "val_loss", *METRICS)),
                        key,
                    )
        raw.extend(table)
    return raw


def counts_and_scores(attempts, *, extra_metrics=()):
    shared = common_seeds(attempts)
    coverage, usable = [], []
    keys = ("task", "budget", "model")
    for (task, cap, model), rows in grouped(attempts, keys).items():
        ids = shared[task, cap]
        coverage.append(
            {
                "task": task,
                "budget": cap,
                "model": model,
                "attempts": len(rows),
                "available": sum(r["status"] == "ok" for r in rows),
                "paired": len(ids),
            }
        )
        usable.extend(r for r in rows if r["seed"] in ids)
    stats = summarize(
        usable,
        (*keys, "features", "hidden", "parameters", "projection_macs"),
        (
            *METRICS,
            "epochs",
            "updates",
            "elapsed",
            "train_forward_gmacs",
            "path_peak_mib",
            *extra_metrics,
        ),
    )
    return shared, coverage, usable, stats


def permutation_test(source, targets):
    """Permute architecture labels jointly across targets, including the identity."""

    def unit(values):
        a = ranks(values)
        a -= a.mean(-1, keepdims=True)
        norm = np.linalg.norm(a, axis=-1, keepdims=True)
        if np.any(norm == 0):
            raise ValueError("Constant rankings are undefined")
        return a / norm

    a = unit(source)
    b = unit(np.array(targets)).mean(0)
    observed = float(a @ b)
    extreme = total = 0
    # Every draw compares the same relabeling with all targets.
    for batch in batched(permutations(range(len(a))), 4096, strict=False):
        values = a[np.asarray(batch)] @ b
        extreme += int((np.abs(values) >= abs(observed) - 1e-12).sum())
        total += len(values)
    return {
        "mean_spearman": observed,
        "permutations": total,
        "extreme": extreme,
        "p_two_sided": extreme / total,
    }


def comparisons(usable, shared, *, target_tasks=TARGETS):
    scores = grouped(usable, ("task", "budget"))
    comparison, positions = [], []
    primary = {}
    for include_linear in (False, True):
        names = sorted(name for name in LEARNED if include_linear or name != "linear")
        for budget in BUDGETS:
            ids = shared[SOURCES[0], budget]
            if len(ids) < 2:
                continue

            def batch(task, cap=budget, candidates=names):
                return [r for r in scores[task, cap] if r["model"] in candidates]

            # Rank the source's mean seconds at 16 epochs on the same calibration seeds.
            speed = ranks(
                np.array(
                    [
                        score_matrix(
                            [r for r in batch(s, "16ep") if r["seed"] in ids], names, "elapsed"
                        )[1].mean(0)
                        for s in SOURCES
                    ]
                )
            ).mean(0)
            for metric in METRICS:
                source = np.array([score_matrix(batch(s), names, metric)[1] for s in SOURCES])
                for task in target_tasks:
                    target_ids = shared[task, budget]
                    if len(target_ids) < 2:
                        continue
                    target = score_matrix(batch(task), names, metric)[1]
                    stats, src, dst = transfer(source, target)
                    identity = {
                        "task": task,
                        "budget": budget,
                        "metric": metric,
                        "models": len(names),
                    }
                    comparison.append(
                        {
                            **identity,
                            "source_seeds": len(ids),
                            "target_seeds": len(target_ids),
                            **stats,
                            "speed_spearman": float(spearman(speed, dst)),
                        }
                    )
                    for i, name in enumerate(names):
                        positions.append(
                            {
                                **identity,
                                "model": name,
                                "source_mean_rank": src[i],
                                "source_speed_rank": speed[i],
                                "target_rank": dst[i],
                            }
                        )
                    if not include_linear and budget == "8s" and metric == "one_step_mse":
                        primary[task] = src, dst, speed
    test = {"budget": "8s", "metric": "one_step_mse", "models": 9, "targets": len(primary)}
    if len(primary) == len(target_tasks):
        src, _, speed = primary[next(iter(target_tasks))]
        targets = [primary[t][1] for t in target_tasks]
        test.update(permutation_test(src, targets))
        test["speed_mean_spearman"] = float(np.mean([spearman(speed, dst) for dst in targets]))
        test["status"] = "ok"
    else:
        test["status"] = "incomplete"
    return comparison, positions, [test]


def main():
    root = Path("results/compute-transfer")
    raw = audit_attempts(root)
    audited = apply_replays(root, raw)
    shared, coverage, usable, stats = counts_and_scores(raw)
    correlations, positions, test = comparisons(usable, shared)
    if audited:
        save("compute_transfer_lstm_replay.csv", audited)
    for name, rows in (
        ("_seeds", raw),
        ("_coverage", coverage),
        ("", stats),
        ("_correlations", correlations),
        ("_ranks", positions),
        ("_test", test),
    ):
        save(f"compute_transfer{name}.csv", rows)
    print(f"Audited {len(raw)} snapshots and {len(correlations)} rank correlations.")
    print(test[0])


if __name__ == "__main__":
    main()
