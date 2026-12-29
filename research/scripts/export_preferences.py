"""Audit the held-out history and learning-rate study and compare its four policies."""

import json
from itertools import product

from standard_map.benchmark import adjust_holm, paired_tests
from standard_map.report import read_rows

from .export_study import ROOT, save
from .records import grouped, selected_records
from .run_preferences import (
    CALIBRATION,
    EVALUATION,
    FIXED,
    POLICIES,
    RATES,
    SCORES,
    SETTINGS,
    TARGETS,
    WINDOWS,
    calibration_grid,
    choose,
    jobs_for,
)
from .run_scaling import LEARNED, STRENGTHS
from .stats import summarize

CONTEXT = ("k", "model", "policy")


def contrasts(records):
    pairs = []
    for (k, model), group in grouped(records, ("k", "model")).items():
        scores = [
            dict(model=r["policy"], seed=r["seed"], rollout_rmse=float(r["rollout_rmse"]))
            for r in group
        ]
        for pair in paired_tests(scores, "fixed"):
            policy = pair.pop("model")
            pairs.append({"k": k, "model": model, "policy": policy, **pair})
    adjust_holm(pairs)
    return pairs


def load_phase(root, phase, seeds, plan=None):
    records = []
    for k, seed in product(STRENGTHS, seeds):
        cases = read_rows(root / f"{phase}-k{k}-s{seed}.csv")
        expected = jobs_for(k, LEARNED, plan)
        assert len(cases) == len(expected)
        assert {(r["model"], int(r["window"]), float(r["lr"])) for r in cases} == set(expected)
        for row in cases:
            assert row["phase"] == phase and int(row["seed"]) == seed and float(row["k"]) == k
            assert int(row["updates"]) == 432 and 1 <= int(row["best_epoch"]) <= 16
            assert float(row["train_seconds"]) > 0
            assert (
                float(row["train_forward_gmacs"])
                == int(row["projection_macs"]) * 153 * TARGETS * 16 / 1e9
            )
        records.extend(cases)
    return records


def main():
    root = ROOT / "preferences-16ep"
    cfg = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    assert cfg["epochs"] == 16 and cfg["targets"] == TARGETS and cfg["test"] == 128
    assert tuple(cfg["windows"]) == WINDOWS and tuple(cfg["rates"]) == RATES
    assert cfg["calibration_seeds"] == list(CALIBRATION) and cfg["test_seeds"] == list(EVALUATION)
    assert set(CALIBRATION).isdisjoint(EVALUATION)
    calibration = load_phase(root, "calibration", CALIBRATION)
    grid = calibration_grid(calibration)
    plan = read_rows(root / "plan.csv")
    assert len(plan) == len(STRENGTHS) * len(LEARNED) * len(POLICIES)
    lookup = {tuple(r[k] for k in CONTEXT): r for r in plan}
    for r in choose(grid):
        frozen = lookup[tuple(r[k] for k in CONTEXT)]
        assert r["window"] == frozen["window"] and r["lr"] == frozen["lr"]
        assert r["validation_rmse"] == float(frozen["validation_rmse"])
        if r["policy"] == "fixed":
            assert (int(r["window"]), float(r["lr"])) == FIXED
    tests = load_phase(root, "test", EVALUATION, plan)
    selected = selected_records(tests, plan)
    summary = summarize(selected, (*SETTINGS, "policy", "candidates"), ("train_seconds", *SCORES))
    assert all(r["runs"] == len(EVALUATION) for r in summary)
    pairs = contrasts(selected)
    assert len(pairs) == 90
    save("preference_calibration.csv", calibration)
    save("preference_grid.csv", grid)
    save("preference_plan.csv", plan)
    save("preference_test.csv", tests)
    save("preferences.csv", summary)
    save("preference_paired.csv", pairs)
    print(
        f"Frozen plan checked: {len(calibration)} validation fits, {len(tests)} distinct test fits and {len(pairs)} contrasts"
    )


if __name__ == "__main__":
    main()
