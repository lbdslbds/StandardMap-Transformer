"""Frozen candidate sets. Decisions never depend on test errors or target runtime."""

from itertools import combinations
from statistics import fmean

SOURCE = ("kan", "mlp", "ssm")
FAST = ("kan", "linear", "mlp")
POLICIES = ("standard_map", "fast", "random", "random_capped", "all")


def plans(validation):
    """Make the decision for every triple, along with eligibility under the MAC budget."""
    names = sorted(validation)
    if len(names) != 10 or not set(SOURCE + FAST).issubset(names):
        raise ValueError("Expected the ten architectures from the protocol")
    limit = sum(int(validation[n]["projection_macs"]) for n in SOURCE)
    subsets = [*combinations(names, 3), tuple(names)]
    out = []
    for pool in subsets:
        macs = sum(int(validation[n]["projection_macs"]) for n in pool)
        chosen = min(pool, key=lambda n: (float(validation[n]["val_rollout_rmse"]), n))
        out.append(
            {
                "candidates": " ".join(pool),
                "chosen": chosen,
                "projection_macs": macs,
                "within_limit": int(macs <= limit),
            }
        )
    return out


def compare(decisions, scores):
    """Evaluate only *previously frozen* decisions, averaging over candidate sets per seed."""
    fixed = {tuple(r["candidates"].split()): r for r in decisions}
    triples = [r for subset, r in fixed.items() if len(subset) == 3]
    policies = {
        "standard_map": [fixed[SOURCE]],
        "fast": [fixed[FAST]],
        "random": triples,
        "random_capped": [r for r in triples if int(r["within_limit"])],
        "all": [fixed[tuple(sorted(scores))]],
    }
    anchor = float(scores[fixed[SOURCE]["chosen"]]["rollout_rmse"])
    rows = []
    for name, cases in policies.items():
        chosen = [scores[r["chosen"]] for r in cases]
        losses = [float(r["rollout_rmse"]) for r in chosen]
        item = {
            "model": name,
            "combinations": len(cases),
            "chosen": cases[0]["chosen"] if len(cases) == 1 else "",
            "rollout_rmse": fmean(losses),
            "valid_steps": fmean(float(r["valid_steps"]) for r in chosen),
            "source_wins_fraction": fmean(anchor < v for v in losses),
            "source_ties_fraction": fmean(anchor == v for v in losses),
        }
        for metric in ("train_forward_gmacs", "train_seconds", "validation_seconds"):
            item[metric] = fmean(
                sum(float(scores[m][metric]) for m in r["candidates"].split()) for r in cases
            )
        rows.append(item)
    return rows
