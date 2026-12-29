"""Check the frozen choices and summarize the held-out systems without refitting."""

import json
from statistics import median

import numpy as np

from standard_map.benchmark import adjust_holm, paired_tests
from standard_map.compute import projection_macs
from standard_map.report import read_rows

from .export_study import ROOT, save, transfer_tables
from .held_out_systems import BOUNDS, SEEDS
from .records import grouped
from .run_prospective import CONFIG
from .run_scaling import LEARNED
from .screening import evaluate, read, source_ranking
from .shortlist import FAST, SOURCE, compare, plans
from .stats import ranks, summarize

MODEL_METRICS = (
    "one_step_mse",
    "rollout_rmse",
    "valid_steps",
    "val_rollout_rmse",
    "train_seconds",
    "validation_seconds",
    "train_forward_gmacs",
    "max_abs_zscore",
)
POLICY_METRICS = (
    "rollout_rmse",
    "valid_steps",
    "train_seconds",
    "validation_seconds",
    "train_forward_gmacs",
    "source_wins_fraction",
    "source_ties_fraction",
)


def verify_shortlists():
    names, source = source_ranking(read("seeds"))
    order = np.argsort(ranks(source).mean(0), kind="stable")
    assert tuple(sorted(names[i] for i in order[:3])) == SOURCE
    costs = [
        (median(float(r["elapsed"]) for r in batch if r["budget"] == "16ep"), name)
        for (name,), batch in grouped(read("timed_seeds"), ("model",)).items()
    ]
    assert tuple(sorted(name for _, name in sorted(costs)[:3])) == FAST
    return names, source


def audit_case(root, system, seed):
    path = root / f"{system}-{seed}"
    rows = read_rows(path / "metrics.csv")
    records = {r["model"]: r for r in rows}
    assert len(rows) == 10 and set(records) == set(LEARNED)
    validation = read_rows(path / "validation.csv")
    assert len(validation) == 10 and {r["model"] for r in validation} == set(LEARNED)
    history = grouped(read_rows(path / "history.csv"), ("model",))
    features = len(BOUNDS[system][0])
    transform = read_rows(path / "normalization.csv")
    assert len(transform) == features and all(float(r["std"]) > 0 for r in transform)
    for checkpoint in validation:
        name = checkpoint["model"]
        r = records[name]
        assert r["system"] == system and int(r["seed"]) == seed
        assert all(r[k] == value for k, value in checkpoint.items())
        assert int(r["features"]) == features and int(r["updates"]) == 432
        assert all(np.isfinite(float(r[f])) for f in MODEL_METRICS)
        assert 0 <= float(r["valid_steps"]) <= 50
        assert float(r["train_seconds"]) > 0 and float(r["validation_seconds"]) > 0
        macs = projection_macs(name, 8, 64, 1, features=features)
        assert int(r["projection_macs"]) == macs
        np.testing.assert_allclose(float(r["train_forward_gmacs"]), macs * 215424 / 1e9)
        trace = history[name,]
        assert [int(row["epoch"]) for row in trace] == list(range(1, 17))
        best = min(trace, key=lambda row: float(row["val_loss"]))
        assert r["best_epoch"] == best["epoch"] and r["val_loss"] == best["val_loss"]
    decisions = read_rows(path / "plans.csv")
    expected = plans({r["model"]: r for r in validation})
    assert decisions == [{k: str(v) for k, v in plan.items()} for plan in expected]
    key = {"system": system, "seed": seed}
    outcomes = [{**key, **r} for r in compare(decisions, records)]
    return rows, outcomes, [{**key, **r} for r in decisions], [{**key, **r} for r in transform]


def main():
    names, source = verify_shortlists()
    root = ROOT / "prospective"
    meta = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    assert all(meta[k] == v for k, v in CONFIG.items())
    assert meta["device"] == "cpu" and meta["threads"] == 4
    assert (meta["train"], meta["validation"], meta["test"], meta["steps"]) == (153, 39, 128, 96)
    raw, policies, decision_log, transforms, tests, checks = [], [], [], [], [], []
    for system, seeds in SEEDS.items():
        for seed in seeds:
            result = audit_case(root, system, seed)
            for store, batch in zip((raw, policies, decision_log, transforms), result, strict=True):
                store.extend(batch)
        target = [r for r in raw if r["system"] == system]
        checks.append({"system": system, **evaluate(names, source, target)})
        choices = [r for r in policies if r["system"] == system]
        for row in paired_tests(choices, "standard_map"):
            tests.append({"system": system, **row})
    assert len(tests) == 12
    adjust_holm(tests)
    save("prospective_seeds.csv", raw)
    save("prospective_normalization.csv", transforms)
    save("prospective_plans.csv", decision_log)
    save("prospective_decisions.csv", policies)
    save("prospective_paired.csv", tests)
    save("prospective_screening.csv", checks)
    # Supplemental ranking diagnostics. Use all 12 source seeds, as in export_study.
    # These rankings do not change the six-seed shortlist or any frozen decision.
    primary = [{**r, "k": float(r["k"])} for r in read("seeds") if r["model"] in LEARNED]
    targets = {s: [r for r in raw if r["system"] == s] for s in SEEDS}
    comparisons, positions = transfer_tables(primary, targets, expected_seeds=16)
    save("prospective_transfer.csv", comparisons)
    save("prospective_transfer_ranks.csv", positions)
    for tag, rows, fields in (
        ("models", raw, MODEL_METRICS),
        ("policies", policies, POLICY_METRICS),
    ):
        summary = summarize(rows, ("system", "model"), fields)
        by_key = grouped(rows, ("system", "model"))
        for r in summary:
            for f in (
                ("features", "parameters", "projection_macs")
                if tag == "models"
                else ("combinations",)
            ):
                (r[f],) = {s[f] for s in by_key[r["system"], r["model"]]}
        save(f"prospective_{tag}.csv", summary)
    print(
        f"Verified {len(raw)} models, {len(decision_log)} frozen decisions and {len(tests)} comparisons."
    )


if __name__ == "__main__":
    main()
