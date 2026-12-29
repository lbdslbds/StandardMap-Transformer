"""Check a fixed Standard Map shortlist on disjoint seeds, costs and dynamical systems."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from .records import grouped, screening_targets
from .stats import ranks, score_matrix, spearman

HERE = Path("docs/results")
SOURCE_SEEDS = tuple(range(107, 113))
METRIC = "rollout_rmse"


def read(table):
    with (HERE / f"{table}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_ranking(rows):
    """Use exactly six source seeds, none of which are used in the K scan."""
    selected = [r for r in rows if int(r["seed"]) in SOURCE_SEEDS and int(r["parameters"])]
    names = sorted({r["model"] for r in selected})
    matrices = []
    for group in grouped(selected, ("k",)).values():
        seeds, scores = score_matrix(group, names, METRIC)
        if tuple(seeds) != SOURCE_SEEDS:
            raise ValueError("Incomplete source")
        matrices.append(scores.mean(0))
    if len(matrices) != 3 or len(names) != 10:
        raise ValueError("Expected three K values and ten trainable models")
    return names, np.array(matrices)


def evaluate(names, source, rows, n=3):
    """Do not use any target scores to select candidates. Ties break by model id."""
    common = set.intersection(*[{int(r["seed"]) for r in rows if r["model"] == m} for m in names])
    if set(SOURCE_SEEDS).intersection(common):
        raise ValueError("A source seed was reused on the target")
    if not common:
        return None
    target = [r for r in rows if r["model"] in names and int(r["seed"]) in common]
    _, values = score_matrix(target, names, METRIC)
    mean = values.mean(0)
    rank = ranks(source).mean(0)
    order = np.argsort(rank, kind="stable")
    best = np.argsort(mean, kind="stable")
    shortlist = order[:n]
    floor = mean.min()
    random = [min(mean[i] for i in pool) - floor for pool in combinations(range(len(names)), n)]
    mask = np.array([name != "linear" for name in names])
    return {
        "target_seeds": len(common),
        "spearman": float(spearman(rank, mean)),
        "rho_without_linear": float(spearman(ranks(source[:, mask]).mean(0), mean[mask])),
        "source_candidates": " ".join(names[i] for i in shortlist),
        "target_leaders": " ".join(names[i] for i in best[:n]),
        "target_best_rmse": floor,
        "source_winner_target_rank": ranks(mean)[order[0]],
        "source_winner_gap": mean[order[0]] - floor,
        "covers_best": int(mean[shortlist].min() == floor),
        "overlap": len(set(shortlist).intersection(best[:n])),
        "shortlist_best_gap": mean[shortlist].min() - floor,
        "random_shortlist_expected_gap": np.mean(random),
    }


def main():
    models, source = source_ranking(read("seeds"))
    results = []
    for name, k, cap, rows in screening_targets(read):
        summary = evaluate(models, source, rows)
        if summary:
            results.append({"study": name, "k": k, "budget": cap, **summary})
    with (HERE / "screening.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Evaluated the same three candidates in {len(results)} target conditions")


if __name__ == "__main__":
    main()
