"""Run paired conditions and assess reproducibility across independent seeds."""

import math
from argparse import Namespace
from itertools import combinations, product

import numpy as np

from .data import SYSTEMS
from .experiment import _write_csv, run, summarize
from .models import CONTROLS


def paired_tests(rows: list[dict], reference_model: str = "transformer") -> list[dict]:
    """Two-sided exact sign tests on per-seed rollout RMSE relative to one reference."""
    reference = {r["seed"]: r["rollout_rmse"] for r in rows if r["model"] == reference_model}
    if len(reference) < 2:
        return []
    comparisons = []
    for name in dict.fromkeys(row["model"] for row in rows):
        if name == reference_model:
            continue
        deltas = np.array(
            [row["rollout_rmse"] - reference[row["seed"]] for row in rows if row["model"] == name]
        )
        wins, losses = int((deltas < 0).sum()), int((deltas > 0).sum())
        n = wins + losses
        tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
        comparisons.append(
            {
                "model": name,
                "reference": reference_model,
                "rmse_delta": float(deltas.mean()),
                "wins": wins,
                "losses": losses,
                "ties": len(deltas) - n,
                "p_sign": min(1.0, 2 * tail / 2**n),
            }
        )
    return comparisons


def all_pairs(rows: list[dict]) -> list[dict]:
    """One comparison per unordered pair of trainable models on identical seeds."""
    names = sorted({r["model"] for r in rows if r["model"] not in CONTROLS})
    comparisons = []
    for i, reference in enumerate(names[1:], 1):
        available = [r for r in rows if r["model"] in names[: i + 1]]
        comparisons.extend(paired_tests(available, reference))
    return comparisons


def adjust_holm(tests: list[dict]) -> None:
    """Control the family-wise error rate across all comparisons in this invocation."""
    previous = 0.0
    for i, row in enumerate(sorted(tests, key=lambda r: r["p_sign"])):
        previous = max(previous, min(1.0, (len(tests) - i) * row["p_sign"]))
        row["p_holm"] = previous


def rank_agreement(rows: list[dict], metric: str) -> float | None:
    """Mean pairwise Spearman correlation between seeds, excluding fixed controls."""
    learned = [r for r in rows if r["model"] not in CONTROLS]
    names = sorted({r["model"] for r in learned})
    if len(names) < 2:
        return None
    samples = {(r["seed"], r["model"]): r[metric] for r in learned}
    ranks = []
    for seed in sorted({r["seed"] for r in learned}):
        values = np.array([samples[seed, name] for name in names])
        # Midranks for ties. A completely tied run has no defined correlation.
        diff = values[:, None] - values[None, :]
        rank = (diff > 0).sum(axis=1) + 0.5 * (diff == 0).sum(axis=1)
        centered = rank - rank.mean()
        norm = np.linalg.norm(centered)
        if norm > 0:
            ranks.append(centered / norm)
    pairs = [float(a @ b) for a, b in combinations(ranks, 2)]
    return float(np.mean(pairs)) if pairs else None


def run_suite(args) -> None:
    """Fit each condition from scratch. Matching seeds reuse the same initial states."""
    summaries, tests, pairwise, agreement = [], [], [], []
    multi = len(args.k) * len(args.observation) > 1
    for k, observation in product(args.k, args.observation):
        condition = {"system": args.system, "k": k, "observation": observation}
        folder = args.output_dir / f"k-{k}-{observation}" if multi else args.output_dir
        print(f"\n{SYSTEMS[args.system]} | K = {k:g} | observation = {observation}")
        rows = run(Namespace(**{**vars(args), **condition, "output_dir": folder}))
        summaries.extend({**condition, **r} for r in summarize(rows))
        tests.extend({**condition, **r} for r in paired_tests(rows))
        pairwise.extend({**condition, **r} for r in all_pairs(rows))
        if len(args.seeds) > 1:
            agreement.append(
                {
                    **condition,
                    "seeds": len(args.seeds),
                    **{
                        key: rank_agreement(rows, key)
                        for key in ("one_step_mse", "rollout_rmse", "valid_steps")
                    },
                }
            )
    adjust_holm(tests)
    adjust_holm(pairwise)
    if multi:
        _write_csv(args.output_dir / "benchmark.csv", summaries)
    _write_csv(args.output_dir / "paired.csv", tests)
    _write_csv(args.output_dir / "pairwise.csv", pairwise)
    _write_csv(args.output_dir / "rank_agreement.csv", agreement)
    if not args.no_plots:
        from .report import write_report

        write_report([args.output_dir], args.output_dir / "report.html")
