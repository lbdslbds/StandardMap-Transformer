"""Export the time-specific search from frozen plans and independent timed fits."""

import json
from itertools import product

from standard_map.benchmark import adjust_holm, all_pairs, paired_tests
from standard_map.report import read_rows

from .export_study import ROOT, save
from .records import grouped, timed_policies
from .run_preferences import SCORES
from .run_scaling import LEARNED, STRENGTHS
from .run_timed import LIMITS
from .run_timed_search import CALIBRATION, EVALUATION, make_plan, scheduled_jobs
from .stats import summarize

KEY = ("k", "budget", "model", "policy")
CONDITIONS = len(STRENGTHS) * len(LIMITS)
# Keep the seeds that crossed a process restart in the primary analysis.
RESTARTS = (1318, 1325)


def load_attempts(root, phase, seeds, plan=None):
    attempts = []
    for k, seed in product(STRENGTHS, seeds):
        rows = read_rows(root / f"{phase}-k{k}-s{seed}.csv")
        jobs = scheduled_jobs(k, LEARNED, LIMITS, plan)
        expected = {(*job, f"{cap:g}s") for job, caps in jobs for cap in caps}
        assert len(rows) == len(expected)
        for r in rows:
            assert float(r["k"]) == k and int(r["seed"]) == seed
            expected.remove((r["model"], int(r["window"]), float(r["lr"]), r["budget"]))
            limit = float(r["budget"][:-1])
            assert limit < float(r["next_epoch_s"]) <= float(r["job_seconds"])
            if r["status"] == "ok":
                assert 0 < float(r["first_epoch_s"]) <= float(r["elapsed"]) <= limit
                assert 0 < int(r["best_epoch"]) <= int(r["epochs"])
            else:
                assert r["status"] == "no_epoch" and not r["rollout_rmse"]
                assert r["first_epoch_s"] == r["next_epoch_s"]
            assert int(r["updates"]) == 27 * int(r["epochs"])
        attempts.extend(rows)
    return attempts


def match(rows):
    """Use exactly the same complete seeds across architectures and both policies."""
    coverage, valid = [], []
    for (k, budget), trials in grouped(rows, ("k", "budget")).items():
        groups = grouped(trials, ("model", "policy"))
        ready = {
            key: {r["seed"] for r in attempts if r["status"] == "ok"}
            for key, attempts in groups.items()
        }
        common = set.intersection(*ready.values())
        valid.extend(r for r in trials if r["seed"] in common)
        for (model, policy), ids in ready.items():
            coverage.append(
                {
                    "k": k,
                    "budget": budget,
                    "model": model,
                    "policy": policy,
                    "attempts": len(groups[model, policy]),
                    "available": len(ids),
                    "paired": len(common),
                }
            )
    return coverage, valid


def comparisons(rows):
    """Compare tuned models with one another and each tuned model with its own default."""
    among, paired = [], []
    for (k, budget), group in grouped(rows, ("k", "budget")).items():
        scores = [{**r, "rollout_rmse": float(r["rollout_rmse"])} for r in group]
        tuned = [r for r in scores if r["policy"] == "tuned"]
        among.extend({"k": k, "budget": budget, **p} for p in all_pairs(tuned))
        for (name,), records in grouped(scores, ("model",)).items():
            policies = [{**r, "model": r["policy"]} for r in records]
            for p in paired_tests(policies, "fixed"):
                paired.append({"k": k, "budget": budget, "architecture": name, **p})
    n = len(LEARNED)
    for family, planned in ((among, n * (n - 1) // 2), (paired, n)):
        adjust_holm(family + [{"p_sign": 1.0} for _ in range(CONDITIONS * planned - len(family))])
    return among, paired


def recovery_summary(paired):
    result = []
    for phase, include in (
        ("without_restarts", lambda seed: seed not in RESTARTS),
        ("earlier", lambda seed: seed < min(RESTARTS)),
        ("later", lambda seed: seed > min(RESTARTS) and seed not in RESTARTS),
    ):
        subset = [r for r in paired if include(int(r["seed"]))]
        stats = summarize(
            subset, KEY, ("rollout_rmse", "epochs", "updates", "elapsed", "train_forward_gmacs")
        )
        result.extend({"phase": phase, **r} for r in stats)
    return result


def main():
    root = ROOT / "timed-search"
    settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    assert settings["limits"] == list(LIMITS)
    assert settings["calibration_seeds"] == list(CALIBRATION)
    assert settings["test_seeds"] == list(EVALUATION)
    calibration = load_attempts(root, "calibration", CALIBRATION)
    plan = read_rows(root / "plan.csv")
    assert make_plan(calibration) == plan and len(plan) == CONDITIONS * len(LEARNED)
    test = load_attempts(root, "test", EVALUATION, plan)
    expanded = list(timed_policies(test, plan))
    assert len(expanded) == len(EVALUATION) * len(plan) * 2
    coverage, valid = match(expanded)
    among, paired = comparisons(valid)
    summary = summarize(
        valid,
        (*KEY, "window", "lr"),
        ("epochs", "updates", "elapsed", "best_epoch", "train_forward_gmacs", *SCORES),
    )
    for name, rows in (
        ("calibration", calibration),
        ("plan", plan),
        ("test", test),
        ("coverage", coverage),
        ("pairwise", among),
        ("paired", paired),
        ("recovery", recovery_summary(valid)),
    ):
        save(f"timed_search_{name}.csv", rows)
    save("timed_search.csv", summary)
    jobs = len(grouped(test, ("k", "seed", "position")))
    print(
        f"Verified {len(plan)} time-specific choices, {jobs} independent fits and "
        f"{len(among)} between-model and {len(paired)} within-model comparisons."
    )


if __name__ == "__main__":
    main()
